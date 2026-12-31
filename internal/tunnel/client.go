// Package tunnel implements the node side of flock.tunnel.v1.TunnelService:
// the persistent, node-initiated session over which the coordinator pushes
// dispatches, challenges and model assignments (SPEC §3: nodes dial out,
// never listen).
package tunnel

import (
	"context"
	"crypto/ed25519"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"math/rand"
	"sync"
	"time"

	rt "github.com/teraflock/flockd/internal/runtime"
	"google.golang.org/protobuf/proto"

	tunnelv1 "github.com/teraflock/proto/gen/go/flock/tunnel/v1"
	typesv1 "github.com/teraflock/proto/gen/go/flock/types/v1"
	"google.golang.org/grpc"
)

// Engine runs inference for dispatches and challenges. Satisfied by the
// daemon's engine wrapper around runtime.Instance.
type Engine interface {
	Complete(ctx context.Context, req rt.CompletionRequest) (rt.TokenStream, error)
}

// Admitter gates work through the governor. *governor.Governor satisfies it.
type Admitter interface {
	Admit(ctx context.Context, id string) (context.Context, func(), error)
}

// alwaysAdmit is used when no governor is wired (tests).
type alwaysAdmit struct{}

func (alwaysAdmit) Admit(ctx context.Context, _ string) (context.Context, func(), error) {
	c, cancel := context.WithCancel(ctx)
	return c, cancel, nil
}

// Options configures the Client.
type Options struct {
	Dialer Dialer
	Addr   string
	NodeID string
	// CoordinatorPubKey is the Ed25519 dispatch-signing key pinned at
	// enrollment. Required: dispatches with bad signatures are dropped.
	CoordinatorPubKey ed25519.PublicKey

	Engine Engine
	Admit  Admitter
	// Heartbeat returns a fresh heartbeat message (telemetry assembly).
	Heartbeat func() *tunnelv1.Heartbeat
	// Hello returns the session-open message (capability, models, budget).
	Hello func() *tunnelv1.Hello
	// Budget returns the operator's ResourceBudget as it stands now, for
	// SendBudget (a live settings change). May be nil: then SendBudget is
	// a no-op. The Hello's budget is expected to come from the same
	// source.
	Budget func() *typesv1.ResourceBudget
	// OnModelAssignment is invoked for coordinator model placement pushes.
	OnModelAssignment func(ctx context.Context, ma *tunnelv1.ModelAssignment)
	// OnConfigUpdate observes coordinator ConfigUpdates after the client
	// has applied what it owns (heartbeat cadence, concurrency cap).
	OnConfigUpdate func(cu *tunnelv1.ConfigUpdate)
	// OnEarnings observes each EarningsSnapshot after the client has
	// cached it (Earnings). May be nil.
	OnEarnings func(es *tunnelv1.EarningsSnapshot)
	// Releases receives the coordinator's release channel
	// (ConfigUpdate.latest_version / minimum_version / release_url) as the
	// authoritative version source. *update.Checker satisfies it. May be
	// nil.
	Releases ReleaseSink
	// MaxConcurrent is the operator's dispatch concurrency ceiling
	// (budget.max_concurrent). The coordinator may lower the effective cap
	// with ConfigUpdate.max_concurrent_requests, never raise it. 0 = no cap.
	MaxConcurrent int

	// MediaProgressInterval is how long a speech or image dispatch that
	// has sent no data may stay silent before the node says it is still
	// working. The contract is a progress chunk at least every 10 seconds
	// (proto design note 2026-11-30-media-output); 0 is
	// rt.MediaProgressInterval, half of that.
	MediaProgressInterval time.Duration

	HeartbeatInterval time.Duration
	ReconnectMin      time.Duration
	ReconnectMax      time.Duration
	Log               *slog.Logger
}

// ReleaseSink is fed the coordinator's release channel. Empty strings
// mean "unknown" and must not clear a previously known value.
type ReleaseSink interface {
	ApplyMesh(latest, minimum, url string)
}

// Client maintains the session and handles pushed work.
type Client struct {
	o Options

	mu       sync.Mutex
	inflight map[string]context.CancelFunc
	draining bool
	sessions int // completed handshakes, for tests/telemetry
	// cur is the live session's send side (nil between sessions).
	cur *sessionStream
	// coordCap is the coordinator's concurrency cap (0 = none).
	coordCap int
	// hbSet delivers a new heartbeat interval to the running loop.
	hbSet chan time.Duration
	// earnings is the newest ledger snapshot the coordinator pushed and
	// when it arrived; kept across reconnects (the figure does not
	// become wrong because the tunnel blipped — only stale).
	earnings EarningsState
	// sentBudget is the budget the coordinator last heard on the live
	// session (the Hello's, or the last BudgetUpdate); SendBudget skips
	// a budget equal to it.
	sentBudget *typesv1.ResourceBudget
}

// EarningsState is the last EarningsSnapshot pushed by the coordinator
// (the operator account's ledger position, docs#24) and the local time it
// arrived, which is what its freshness is judged from: the snapshot's own
// as_of is the coordinator's clock.
type EarningsState struct {
	Snapshot   *tunnelv1.EarningsSnapshot
	ReceivedAt time.Time
}

// Fresh reports whether the snapshot is younger than two push intervals
// at now — the daemon shows ledger figures only while that holds and
// falls back to its labelled estimate otherwise.
func (e EarningsState) Fresh(now time.Time) bool {
	if e.Snapshot == nil {
		return false
	}
	interval := time.Duration(e.Snapshot.GetPushIntervalSeconds()) * time.Second
	if interval <= 0 {
		interval = 5 * time.Minute
	}
	return now.Sub(e.ReceivedAt) < 2*interval
}

// Earnings returns the last ledger snapshot; ok is false before the first
// one arrives (a fresh enrollment, or a coordinator that predates it).
func (c *Client) Earnings() (EarningsState, bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.earnings, c.earnings.Snapshot != nil
}

// NewClient validates options and builds a client.
func NewClient(o Options) (*Client, error) {
	if o.Dialer == nil || o.Addr == "" {
		return nil, errors.New("tunnel: dialer and addr are required")
	}
	if o.Engine == nil {
		return nil, errors.New("tunnel: engine is required")
	}
	if len(o.CoordinatorPubKey) != ed25519.PublicKeySize {
		return nil, errors.New("tunnel: pinned coordinator pubkey is required")
	}
	if o.Admit == nil {
		o.Admit = alwaysAdmit{}
	}
	if o.Log == nil {
		o.Log = slog.Default()
	}
	if o.HeartbeatInterval <= 0 {
		o.HeartbeatInterval = 5 * time.Second
	}
	if o.MediaProgressInterval <= 0 {
		o.MediaProgressInterval = rt.MediaProgressInterval
	}
	if o.ReconnectMin <= 0 {
		o.ReconnectMin = time.Second
	}
	if o.ReconnectMax <= 0 {
		o.ReconnectMax = 2 * time.Minute
	}
	return &Client{o: o, inflight: map[string]context.CancelFunc{}, hbSet: make(chan time.Duration, 1)}, nil
}

// SendModelState pushes a ModelStateUpdate on the live session (model
// assignment progress). Errors when no session is up.
func (c *Client) SendModelState(m *typesv1.ModelState) error {
	c.mu.Lock()
	ss := c.cur
	c.mu.Unlock()
	if ss == nil {
		return errors.New("tunnel: no session")
	}
	return ss.send(&tunnelv1.NodeMessage{Msg: &tunnelv1.NodeMessage_ModelState{
		ModelState: &tunnelv1.ModelStateUpdate{Model: m},
	}})
}

// SendBudget pushes a BudgetUpdate carrying Options.Budget() on the live
// session, so the coordinator's capacity view follows a settings change
// (max_disk_mb, max_ram_mb, the serve policy) without a reconnect (proto
// design note 2026-11-01). Nothing is sent when the budget equals the one
// the coordinator already has for this session, or between sessions (the
// next Hello carries the live values anyway). Coordinators that predate
// the message drop it.
func (c *Client) SendBudget() error {
	if c.o.Budget == nil {
		return nil
	}
	b := c.o.Budget()
	c.mu.Lock()
	ss := c.cur
	same := proto.Equal(b, c.sentBudget)
	if ss != nil && !same {
		c.sentBudget = proto.Clone(b).(*typesv1.ResourceBudget)
	}
	c.mu.Unlock()
	if ss == nil {
		return errors.New("tunnel: no session")
	}
	if same {
		return nil
	}
	return ss.send(&tunnelv1.NodeMessage{Msg: &tunnelv1.NodeMessage_BudgetUpdate{
		BudgetUpdate: &tunnelv1.BudgetUpdate{Budget: b},
	}})
}

// SetMaxConcurrent changes the operator's dispatch concurrency ceiling on
// a running client (budget.max_concurrent edited through the limits API).
// It applies to the next dispatch; the coordinator learns the new ceiling
// from the next session's Hello, or from SendBudget.
func (c *Client) SetMaxConcurrent(n int) {
	c.mu.Lock()
	c.o.MaxConcurrent = n
	c.mu.Unlock()
}

// EffectiveMaxConcurrent is min(operator cap, coordinator cap), 0 = none.
func (c *Client) EffectiveMaxConcurrent() int {
	c.mu.Lock()
	defer c.mu.Unlock()
	return effectiveCap(c.o.MaxConcurrent, c.coordCap)
}

func effectiveCap(operator, coordinator int) int {
	switch {
	case operator <= 0:
		return coordinator
	case coordinator <= 0:
		return operator
	default:
		return min(operator, coordinator)
	}
}

// Sessions returns the number of successful handshakes (reconnect tests).
func (c *Client) Sessions() int {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.sessions
}

// Run keeps the session alive until ctx is cancelled, reconnecting with
// jittered exponential backoff.
func (c *Client) Run(ctx context.Context) {
	backoff := c.o.ReconnectMin
	for {
		start := time.Now()
		err := c.runSession(ctx)
		if ctx.Err() != nil {
			return
		}
		if time.Since(start) > 30*time.Second {
			backoff = c.o.ReconnectMin // session was healthy: reset
		}
		sleep := jitter(backoff)
		c.o.Log.Warn("tunnel session ended; reconnecting", "err", err, "backoff", sleep)
		select {
		case <-ctx.Done():
			return
		case <-time.After(sleep):
		}
		backoff = min(backoff*2, c.o.ReconnectMax)
	}
}

// jitter returns d +/- 30%.
func jitter(d time.Duration) time.Duration {
	f := 0.7 + 0.6*rand.Float64() //nolint:gosec // backoff jitter, not crypto
	return time.Duration(float64(d) * f)
}

// sessionStream is the mutex-guarded send side of the bidi stream. Send
// and CloseSend are not safe to call concurrently on a gRPC stream, so
// both go through the same lock, and nothing is sent after the close.
type sessionStream struct {
	mu     sync.Mutex
	s      grpc.BidiStreamingClient[tunnelv1.NodeMessage, tunnelv1.CoordinatorMessage]
	closed bool
}

var errSessionClosed = errors.New("tunnel: session send side closed")

func (ss *sessionStream) send(m *tunnelv1.NodeMessage) error {
	ss.mu.Lock()
	defer ss.mu.Unlock()
	if ss.closed {
		return errSessionClosed
	}
	return ss.s.Send(m)
}

func (ss *sessionStream) closeSend() error {
	ss.mu.Lock()
	defer ss.mu.Unlock()
	if ss.closed {
		return nil
	}
	ss.closed = true
	return ss.s.CloseSend()
}

func (c *Client) runSession(ctx context.Context) error {
	conn, err := c.o.Dialer.Dial(ctx, c.o.Addr)
	if err != nil {
		return err
	}
	defer conn.Close()

	sctx, cancel := context.WithCancel(ctx)
	defer cancel()

	stream, err := tunnelv1.NewTunnelServiceClient(conn).Session(sctx)
	if err != nil {
		return fmt.Errorf("tunnel: open session: %w", err)
	}
	ss := &sessionStream{s: stream}

	hello := &tunnelv1.Hello{NodeId: c.o.NodeID}
	if c.o.Hello != nil {
		hello = c.o.Hello()
	}
	if err := ss.send(&tunnelv1.NodeMessage{Msg: &tunnelv1.NodeMessage_Hello{Hello: hello}}); err != nil {
		return fmt.Errorf("tunnel: send hello: %w", err)
	}

	first, err := stream.Recv()
	if err != nil {
		return fmt.Errorf("tunnel: await hello ack: %w", err)
	}
	ack := first.GetHelloAck()
	if ack == nil {
		return fmt.Errorf("tunnel: first coordinator message was not HelloAck")
	}
	c.mu.Lock()
	c.sessions++
	c.draining = false
	c.cur = ss
	c.sentBudget = hello.GetBudget()
	c.mu.Unlock()
	defer func() {
		c.mu.Lock()
		if c.cur == ss {
			c.cur = nil
		}
		c.mu.Unlock()
	}()
	c.o.Log.Info("tunnel session established", "session_id", ack.GetSessionId())

	hbInterval := c.o.HeartbeatInterval
	if s := ack.GetHeartbeatIntervalSeconds(); s > 0 {
		hbInterval = time.Duration(s) * time.Second
	}
	go c.heartbeatLoop(sctx, ss, hbInterval)

	// Graceful Goodbye on shutdown (SPEC A5.1).
	go func() {
		<-ctx.Done()
		c.mu.Lock()
		ids := make([]string, 0, len(c.inflight))
		for id := range c.inflight {
			ids = append(ids, id)
		}
		c.mu.Unlock()
		_ = ss.send(&tunnelv1.NodeMessage{Msg: &tunnelv1.NodeMessage_Goodbye{
			Goodbye: &tunnelv1.Goodbye{Reason: "shutdown", InflightRequestIds: ids},
		}})
		_ = ss.closeSend()
	}()

	for {
		msg, err := stream.Recv()
		if err != nil {
			if errors.Is(err, io.EOF) || ctx.Err() != nil {
				return nil
			}
			return fmt.Errorf("tunnel: recv: %w", err)
		}
		c.handle(sctx, ss, msg)
	}
}

func (c *Client) heartbeatLoop(ctx context.Context, ss *sessionStream, interval time.Duration) {
	t := time.NewTicker(interval)
	defer t.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case d := <-c.hbSet:
			// ConfigUpdate changed the cadence: applies now, not next session.
			t.Reset(d)
			continue
		case <-t.C:
			hb := &tunnelv1.Heartbeat{}
			if c.o.Heartbeat != nil {
				hb = c.o.Heartbeat()
			}
			if err := ss.send(&tunnelv1.NodeMessage{Msg: &tunnelv1.NodeMessage_Heartbeat{Heartbeat: hb}}); err != nil {
				return
			}
		}
	}
}

func (c *Client) handle(ctx context.Context, ss *sessionStream, msg *tunnelv1.CoordinatorMessage) {
	switch m := msg.GetMsg().(type) {
	case *tunnelv1.CoordinatorMessage_Dispatch:
		c.handleDispatch(ctx, ss, m.Dispatch)
	case *tunnelv1.CoordinatorMessage_Cancel:
		c.handleCancel(m.Cancel)
	case *tunnelv1.CoordinatorMessage_Challenge:
		go c.handleChallenge(ctx, ss, m.Challenge)
	case *tunnelv1.CoordinatorMessage_ModelAssignment:
		if c.o.OnModelAssignment != nil {
			go c.o.OnModelAssignment(ctx, m.ModelAssignment)
		}
	case *tunnelv1.CoordinatorMessage_Drain:
		c.o.Log.Info("coordinator requested drain", "reason", m.Drain.GetReason())
		c.mu.Lock()
		c.draining = true
		c.mu.Unlock()
	case *tunnelv1.CoordinatorMessage_Config:
		c.applyConfig(m.Config)
	case *tunnelv1.CoordinatorMessage_Earnings:
		c.applyEarnings(m.Earnings)
	case *tunnelv1.CoordinatorMessage_HelloAck:
		// Duplicate ack: ignore.
	case nil:
		// Forward compatibility: a oneof member this build does not know
		// (a newer coordinator) is kept in the message's unknown fields
		// and GetMsg() is nil. Dropped, session intact — this is what lets
		// the coordinator add messages without a flag day for daemons.
		c.o.Log.Debug("ignoring unknown coordinator message")
	}
}

// applyEarnings caches a pushed ledger snapshot for the local API.
func (c *Client) applyEarnings(es *tunnelv1.EarningsSnapshot) {
	c.mu.Lock()
	c.earnings = EarningsState{Snapshot: es, ReceivedAt: time.Now()}
	c.mu.Unlock()
	c.o.Log.Debug("earnings snapshot received", "available", es.GetAvailableCredits(),
		"escrow", es.GetEscrowCredits(), "lifetime", es.GetLifetimePayoutCredits())
	if c.o.OnEarnings != nil {
		c.o.OnEarnings(es)
	}
}

// applyConfig applies a ConfigUpdate mid-session: heartbeat cadence to
// the running loop, the concurrency cap as a ceiling the coordinator may
// lower but not raise above the operator's budget, and the release
// channel to the update checker (the mesh knows the minimum it drains
// below; status.update.below_minimum flips immediately).
func (c *Client) applyConfig(cu *tunnelv1.ConfigUpdate) {
	if c.o.Releases != nil && (cu.GetLatestVersion() != "" || cu.GetMinimumVersion() != "") {
		c.o.Releases.ApplyMesh(cu.GetLatestVersion(), cu.GetMinimumVersion(), cu.GetReleaseUrl())
	}
	if s := cu.GetHeartbeatIntervalSeconds(); s > 0 {
		d := time.Duration(s) * time.Second
		select {
		case c.hbSet <- d:
		default:
			// An older value is still queued; replace it with the latest.
			select {
			case <-c.hbSet:
			default:
			}
			c.hbSet <- d
		}
	}
	c.mu.Lock()
	c.coordCap = int(cu.GetMaxConcurrentRequests())
	eff := effectiveCap(c.o.MaxConcurrent, c.coordCap)
	c.mu.Unlock()
	c.o.Log.Info("config update applied", "heartbeat_s", cu.GetHeartbeatIntervalSeconds(),
		"max_concurrent", cu.GetMaxConcurrentRequests(), "effective_max_concurrent", eff)
	if c.o.OnConfigUpdate != nil {
		c.o.OnConfigUpdate(cu)
	}
}

// RejectModelNotReady is the DispatchAck reason for a model this node
// cannot serve the request on right now; the coordinator treats it as
// routing information (control-plane coordinator/inflight.go).
const RejectModelNotReady = "model-not-ready"

func (*Client) reject(ss *sessionStream, id, reason string) {
	_ = ss.send(&tunnelv1.NodeMessage{Msg: &tunnelv1.NodeMessage_DispatchAck{
		DispatchAck: &tunnelv1.DispatchAck{RequestId: id, Accepted: false, RejectReason: reason},
	}})
}

func (c *Client) handleDispatch(ctx context.Context, ss *sessionStream, d *tunnelv1.DispatchRequest) {
	id := d.GetRequestId()
	// Verify the coordinator signature before anything else (SPEC §6).
	if err := VerifyDispatch(c.o.CoordinatorPubKey, d); err != nil {
		c.o.Log.Error("rejecting dispatch with invalid signature", "request_id", id)
		c.reject(ss, id, "bad-signature")
		return
	}
	// The coordinator sends an image only where the node reported image
	// input, so this is a race with an unload or a reload: the instance
	// that reported it is gone. Declined as a model that is not ready,
	// which is what it is, before anything is admitted.
	if it, ok := c.o.Engine.(ImageTaker); ok && carriesImages(d) && !it.TakesImages(d.GetModelId()) {
		c.reject(ss, id, RejectModelNotReady)
		return
	}
	// The same for tools and a response format: they are sent only where
	// the node reported ModelState.tools for the model, so an instance
	// that does not serve them is one that was swapped since. It is never
	// answered in prose with the tools dropped.
	if ts, ok := c.o.Engine.(ToolServer); ok && carriesTools(d) && !ts.ServesTools(d.GetModelId()) {
		c.reject(ss, id, RejectModelNotReady)
		return
	}
	c.mu.Lock()
	draining := c.draining
	over := false
	if capN := effectiveCap(c.o.MaxConcurrent, c.coordCap); capN > 0 && len(c.inflight) >= capN {
		over = true
	}
	c.mu.Unlock()
	if draining {
		c.reject(ss, id, "draining")
		return
	}
	if over {
		c.reject(ss, id, "over-capacity")
		return
	}
	reqCtx, release, err := c.o.Admit.Admit(ctx, id)
	if err != nil {
		c.reject(ss, id, "yielded")
		return
	}
	if dl := d.GetDeadline(); dl != nil {
		var cancel context.CancelFunc
		reqCtx, cancel = context.WithDeadline(reqCtx, dl.AsTime())
		prev := release
		release = func() { cancel(); prev() }
	}

	c.mu.Lock()
	rc, rcCancel := context.WithCancel(reqCtx)
	c.inflight[id] = rcCancel
	c.mu.Unlock()

	_ = ss.send(&tunnelv1.NodeMessage{Msg: &tunnelv1.NodeMessage_DispatchAck{
		DispatchAck: &tunnelv1.DispatchAck{RequestId: id, Accepted: true},
	}})

	go func() {
		defer func() {
			c.mu.Lock()
			delete(c.inflight, id)
			c.mu.Unlock()
			rcCancel()
			release()
		}()
		c.runDispatch(rc, ss, d)
	}()
}

func (c *Client) runDispatch(ctx context.Context, ss *sessionStream, d *tunnelv1.DispatchRequest) {
	id := d.GetRequestId()
	req := toRuntimeRequest(d)

	if req.Kind == rt.KindDecision {
		c.runDecision(ctx, ss, req)
		return
	}
	if req.Kind == rt.KindSpeech || req.Kind == rt.KindImage {
		c.runMedia(ctx, ss, req)
		return
	}

	stream, err := c.o.Engine.Complete(ctx, req)
	if err != nil {
		if req.Kind == rt.KindEmbedding {
			// An embedding dispatch is answered by an EmbeddingResult and
			// nothing else: the coordinator ignores a TokenChunk for it
			// and would wait out its timeout. invalid_input marks an
			// input the runtime refused (longer than the model's
			// context): the request's fault, the same on every node, so
			// the coordinator neither retries it nor charges this node.
			_ = ss.send(&tunnelv1.NodeMessage{Msg: &tunnelv1.NodeMessage_EmbeddingResult{
				EmbeddingResult: &tunnelv1.EmbeddingResult{RequestId: id, Error: err.Error(), InvalidInput: rt.IsInvalidInput(err)},
			}})
			return
		}
		c.sendError(ss, d, err)
		return
	}
	defer stream.Close()

	if req.Kind == rt.KindEmbedding {
		c.relayEmbedding(ss, id, stream)
		return
	}

	for {
		chunk, rerr := stream.Recv()
		if rerr != nil {
			if errors.Is(rerr, io.EOF) {
				return
			}
			c.sendError(ss, d, rerr)
			return
		}
		tc := &tunnelv1.TokenChunk{
			RequestId:    id,
			Delta:        chunk.Delta,
			Reasoning:    chunk.Reasoning, // chain-of-thought, billed like delta
			TokenCount:   uint32(chunk.TokenCount),
			Done:         chunk.Done,
			FinishReason: finishToProto(chunk.FinishReason),
			Error:        chunk.Err,
			ToolCalls:    toolCallsToProto(chunk.ToolCalls),
			// A refusal the runtime told only once the stream was open.
			InvalidRequest: chunk.Err != "" && chunk.InvalidInput,
		}
		// The final count on the done chunk; before that, the count so
		// far when the runtime gives one, so the coordinator can close
		// out an answer its time limit cuts off.
		if u := usageOn(chunk); u != nil {
			tc.Usage = &typesv1.Usage{
				PromptTokens:     uint32(u.PromptTokens),
				CompletionTokens: uint32(u.CompletionTokens),
			}
		}
		if err := ss.send(&tunnelv1.NodeMessage{Msg: &tunnelv1.NodeMessage_TokenChunk{TokenChunk: tc}}); err != nil {
			return // session died; reconnect loop takes over
		}
	}
}

// usageOn is the usage a chunk goes out with: the final one when it has
// it, else the running one on a chunk that is not done.
func usageOn(chunk rt.Chunk) *rt.Usage {
	if chunk.Usage != nil {
		return chunk.Usage
	}
	if !chunk.Done {
		return chunk.Running
	}
	return nil
}

func (*Client) relayEmbedding(ss *sessionStream, id string, stream rt.TokenStream) {
	res := &tunnelv1.EmbeddingResult{RequestId: id}
	for {
		chunk, err := stream.Recv()
		if err != nil {
			break
		}
		if chunk.Err != "" {
			res.Error = chunk.Err
		}
		for _, vec := range chunk.Embeddings {
			res.Dims = uint32(len(vec))
			res.Embeddings = append(res.Embeddings, vec...)
		}
		if chunk.Usage != nil {
			res.Usage = &typesv1.Usage{PromptTokens: uint32(chunk.Usage.PromptTokens)}
		}
	}
	_ = ss.send(&tunnelv1.NodeMessage{Msg: &tunnelv1.NodeMessage_EmbeddingResult{EmbeddingResult: res}})
}

func (*Client) sendError(ss *sessionStream, d *tunnelv1.DispatchRequest, err error) {
	finish := tunnelv1.TokenChunk{
		RequestId:    d.GetRequestId(),
		Done:         true,
		FinishReason: typesv1.FinishReason_FINISH_REASON_ERROR,
		Error:        err.Error(),
		// The request's own fault, the same on every node: a schema the
		// runtime cannot compile (its "JSON schema error"), or a tool
		// request no node could serve as sent. The coordinator does not
		// retry it elsewhere or hold it against this node, and the
		// customer gets 400 (proto design note 2026-12-31). Chat only:
		// the other kinds report it in their own result messages.
		InvalidRequest: rt.IsInvalidInput(err),
	}
	if errors.Is(err, context.Canceled) {
		finish.FinishReason = typesv1.FinishReason_FINISH_REASON_CANCELLED
		finish.Error = ""
	}
	_ = ss.send(&tunnelv1.NodeMessage{Msg: &tunnelv1.NodeMessage_TokenChunk{TokenChunk: &finish}})
}

func (c *Client) handleCancel(cr *tunnelv1.CancelRequest) {
	c.mu.Lock()
	cancel, ok := c.inflight[cr.GetRequestId()]
	c.mu.Unlock()
	if ok {
		c.o.Log.Info("cancelling dispatch", "request_id", cr.GetRequestId(), "reason", cr.GetReason())
		cancel()
	}
}

// handleChallenge runs a fingerprint probe: fixed-seed greedy decode whose
// output hash the coordinator compares against the private expected set
// (SPEC §2.2).
//
// The probe runs on the model the coordinator names (Challenge.model_id):
// the expected output is that model's, so a node serving several models
// must not answer with its default one. An empty model_id is the node's
// default model, as before the field was honoured.
//
// A probe the node could not run — the model is not loaded, the governor
// has yielded, the runtime failed — is NOT answered. The coordinator
// judges every text ChallengeResponse by its hash, and the hash of an
// empty or partial output is a mismatch: an instant ban for a node that
// honestly did not have the model in memory. The wire has no "could not
// run" for a text challenge, so silence is the least harmful answer: the
// coordinator's wait times out and counts one failed dispatch (a
// reputation dip that only converges on a ban if it keeps happening),
// exactly what an empty decision probe costs. (Decision probes do answer,
// with no answers: the coordinator reads that as could-not-run.)
func (c *Client) handleChallenge(ctx context.Context, ss *sessionStream, ch *tunnelv1.Challenge) {
	if ch.GetDecision() != nil {
		c.decisionChallenge(ctx, ss, ch)
		return
	}
	req := rt.CompletionRequest{
		ID:     "challenge-" + ch.GetChallengeId(),
		Model:  ch.GetModelId(), // "" = node default
		Origin: "challenge",
		Kind:   rt.KindCompletion,
		Prompt: ch.GetPrompt(),
		Params: paramsFromProto(ch.GetParams()),
	}
	start := time.Now()
	stream, err := c.o.Engine.Complete(ctx, req)
	var (
		text  string
		usage rt.Usage
	)
	if err == nil {
		text, usage, _, err = rt.Drain(stream)
	}
	if err != nil {
		c.o.Log.Warn("fingerprint challenge could not run; not answering (an empty answer would be judged a wrong fingerprint)",
			"challenge_id", ch.GetChallengeId(), "model", ch.GetModelId(), "err", err)
		return
	}
	sum := sha256.Sum256([]byte(text))
	resp := &tunnelv1.ChallengeResponse{
		ChallengeId:      ch.GetChallengeId(),
		Output:           text,
		OutputSha256:     hex.EncodeToString(sum[:]),
		CompletionTokens: uint32(usage.CompletionTokens),
	}
	if el := time.Since(start).Seconds(); el > 0 {
		resp.TokensPerSec = float64(usage.CompletionTokens) / el
	}
	_ = ss.send(&tunnelv1.NodeMessage{Msg: &tunnelv1.NodeMessage_ChallengeResponse{ChallengeResponse: resp}})
}

func toRuntimeRequest(d *tunnelv1.DispatchRequest) rt.CompletionRequest {
	req := rt.CompletionRequest{
		ID:     d.GetRequestId(),
		Model:  d.GetModelId(),
		Params: paramsFromProto(d.GetParams()),
		Origin: "mesh",
	}
	switch d.GetKind() {
	case typesv1.RequestKind_REQUEST_KIND_COMPLETION:
		req.Kind = rt.KindCompletion
		req.Prompt = d.GetPrompt()
	case typesv1.RequestKind_REQUEST_KIND_EMBEDDING:
		req.Kind = rt.KindEmbedding
		req.EmbeddingInput = d.GetEmbeddingInput()
	case typesv1.RequestKind_REQUEST_KIND_DECISION:
		req.Kind = rt.KindDecision
		req.Decision = decisionInputFromProto(d.GetDecision())
	case typesv1.RequestKind_REQUEST_KIND_SPEECH:
		req.Kind = rt.KindSpeech
		req.Speech = speechFromProto(d.GetSpeech())
	case typesv1.RequestKind_REQUEST_KIND_IMAGE:
		req.Kind = rt.KindImage
		req.Image = imageFromProto(d.GetImage())
	default:
		req.Kind = rt.KindChat
		for _, m := range d.GetMessages() {
			req.Messages = append(req.Messages, messageFromProto(m))
		}
		req.Tools = toolsFromProto(d.GetTools())
		req.ResponseFormat = responseFormatFromProto(d.GetResponseFormat())
	}
	return req
}

// messageFromProto converts one wire message. A text-only message is its
// content; one that carries an image keeps its parts in order (proto
// design note 2026-11-29), and content stays the joined text.
func messageFromProto(m *typesv1.ChatMessage) rt.Message {
	out := rt.Message{Role: m.GetRole(), Content: m.GetContent(), ToolCallID: m.GetToolCallId()}
	for _, c := range m.GetToolCalls() {
		out.ToolCalls = append(out.ToolCalls, rt.ToolCall{ID: c.GetId(), Name: c.GetName(), ArgumentsJSON: c.GetArgumentsJson()})
	}
	for _, p := range m.GetParts() {
		if img := p.GetImage(); img != nil {
			out.Parts = append(out.Parts, rt.ContentPart{Image: &rt.Image{Data: img.GetData(), MIME: img.GetMime()}})
			continue
		}
		out.Parts = append(out.Parts, rt.ContentPart{Text: p.GetText()})
	}
	return out
}

// carriesImages reports whether a dispatch has an image part.
func carriesImages(d *tunnelv1.DispatchRequest) bool {
	for _, m := range d.GetMessages() {
		for _, p := range m.GetParts() {
			if p.GetImage() != nil {
				return true
			}
		}
	}
	return false
}

// ImageTaker is implemented by an Engine that knows whether a loaded
// model takes image input. One that does not implement it is sent
// whatever arrives.
type ImageTaker interface {
	TakesImages(model string) bool
}

func paramsFromProto(p *typesv1.GenerationParams) rt.GenerationParams {
	return rt.GenerationParams{
		Seed:             p.GetSeed(),
		Temperature:      p.GetTemperature(),
		TopP:             p.GetTopP(),
		MaxTokens:        int(p.GetMaxTokens()),
		Stop:             p.GetStop(),
		FrequencyPenalty: p.GetFrequencyPenalty(),
		PresencePenalty:  p.GetPresencePenalty(),
		ReasoningEffort:  reasoningEffortFromProto(p.GetReasoningEffort()),
	}
}

// reasoningEffortFromProto is the dispatch's reasoning effort. The gateway
// normalizes it, so anything unknown here is from a newer control plane:
// it is served at the model's default, not refused.
func reasoningEffortFromProto(s string) string {
	effort, _ := rt.NormalizeReasoningEffort(s)
	return effort
}

func finishToProto(s string) typesv1.FinishReason {
	switch s {
	case "stop":
		return typesv1.FinishReason_FINISH_REASON_STOP
	case "length":
		return typesv1.FinishReason_FINISH_REASON_LENGTH
	case rt.FinishToolCalls:
		return typesv1.FinishReason_FINISH_REASON_TOOL_CALLS
	case "cancelled":
		return typesv1.FinishReason_FINISH_REASON_CANCELLED
	case "error":
		return typesv1.FinishReason_FINISH_REASON_ERROR
	case "":
		return typesv1.FinishReason_FINISH_REASON_UNSPECIFIED
	default:
		return typesv1.FinishReason_FINISH_REASON_STOP
	}
}
