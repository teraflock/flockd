// Package engine routes completion requests to loaded runtime Instances,
// applying governor admission and telemetry accounting. It is the single
// serving funnel shared by the local OpenAI API and the tunnel dispatcher.
package engine

import (
	"context"
	"errors"
	"fmt"
	"io"
	"sync"
	"sync/atomic"
	"time"

	"github.com/teraflock/flockd/internal/governor"
	"github.com/teraflock/flockd/internal/live"
	rt "github.com/teraflock/flockd/internal/runtime"
	"github.com/teraflock/flockd/internal/telemetry"
)

// payoutMicroPerToken is the standalone-mode simulated payout: 55
// micro-credits per completion token (~= the "small" class node rate from
// SPEC §7 at 1 credit = $0.000001). Real payouts come from the ledger.
const payoutMicroPerToken = 55

// ErrModelNotFound is returned for unknown model ids.
var ErrModelNotFound = errors.New("engine: model not loaded")

// ErrDecisionModel is returned when a chat, completion or embedding
// request names a decision model. The catalog flag decides, not what the
// weights could do: a decision model is served by /v1/systemone only.
var ErrDecisionModel = errors.New("engine: decision model")

// DecisionModelError is the error for a generation or embedding request
// aimed at decision model id. It wraps ErrDecisionModel and reads exactly
// like the gateway's refusal.
func DecisionModelError(id string) error {
	return &decisionModelError{id: id}
}

type decisionModelError struct{ id string }

func (e *decisionModelError) Error() string {
	return fmt.Sprintf("model %q is a decision model: use POST /v1/systemone", e.id)
}

func (*decisionModelError) Unwrap() error { return ErrDecisionModel }

// ErrWrongKind is returned when a request is not of the kind its model
// is served for, where a media kind is involved: a chat, completion,
// embedding or decision request that names a speech or image model, or a
// speech or image request that names any other model. As for a decision
// model, the catalog decides, and the error reads exactly like the
// gateway's refusal: it names the endpoint that serves the model.
var ErrWrongKind = errors.New("engine: model does not serve this kind of request")

// WrongKindError is the error for a request aimed at model id, which is
// served for something else (served: rt.ServedChat, rt.ServedSpeech, ...).
// It wraps ErrWrongKind.
func WrongKindError(id, served string) error {
	return &wrongKindError{id: id, served: served}
}

type wrongKindError struct{ id, served string }

func (e *wrongKindError) Error() string {
	article := "a"
	if e.served == rt.ServedEmbedding || e.served == rt.ServedImage {
		article = "an"
	}
	return fmt.Sprintf("model %q is %s %s model: use POST %s", e.id, article, e.served, rt.EndpointFor(e.served))
}

func (*wrongKindError) Unwrap() error { return ErrWrongKind }

// ErrNotChatModel is returned by SetDefault for a decision or embedding
// model: the default answers chat requests that name no model, so only a
// chat model can be it.
var ErrNotChatModel = errors.New("engine: not a chat model")

type notChatError struct{ msg string }

func (e *notChatError) Error() string { return e.msg }
func (*notChatError) Unwrap() error   { return ErrNotChatModel }

// chatModel reports whether a model can be the default.
func chatModel(spec rt.ModelSpec) bool { return spec.ServedKind() == rt.ServedChat }

// ErrBusy is returned by UnregisterIdle when the model has requests in
// flight (or waiting in admission) and so must not be unloaded.
var ErrBusy = errors.New("engine: model busy")

// Admitter gates requests (usually *governor.Governor).
type Admitter interface {
	Admit(ctx context.Context, id string) (context.Context, func(), error)
}

// ModelEntry pairs a loaded instance with its metadata.
type ModelEntry struct {
	Spec     rt.ModelSpec
	Instance rt.Instance
	// LoadedAt is when the instance was registered.
	LoadedAt time.Time

	// inflight counts requests between lookup (under e.mu) and stream
	// end — including ones still waiting in governor admission — so that
	// UnregisterIdle, which reads it under e.mu, cannot race a request
	// that has already been routed to this instance.
	inflight atomic.Int64
	lastUsed atomic.Int64 // unix nanos of the most recent request start
	// gate holds one token per request running on the runtime: at most
	// slots at once (the instance's --parallel). nil = ungated. A request
	// beyond that waits here, in the engine, instead of inside the
	// runtime's own queue: there it is visible as demand, and it moves to
	// the new instance when the model is resized (Replace).
	gate  chan struct{}
	slots int
	// gone is closed when this entry stops being the model's instance
	// (replaced or unregistered): waiters at the gate re-route.
	gone chan struct{}
	// load counts running + waiting requests for the model id; it is
	// shared by the entries that succeed each other under Replace.
	load *loadCounter
	// served is set once a request has started on this instance. It is
	// not derived from lastUsed > LoadedAt: on a coarse clock (Windows,
	// ~15 ms) a request can start in the same tick the model was loaded.
	served atomic.Bool
}

// loadCounter is a model's demand: requests running on its runtime plus
// requests waiting for a slot, and the peak since the last Demand call.
type loadCounter struct {
	cur, peak atomic.Int64
}

func (l *loadCounter) add(n int64) {
	v := l.cur.Add(n)
	for {
		p := l.peak.Load()
		if v <= p || l.peak.CompareAndSwap(p, v) {
			return
		}
	}
}

// Usage is the per-model activity view idle unload and memory admission
// read: when it last started serving a request (LoadedAt if never) and
// how many requests it is serving right now.
type Usage struct {
	LastUsed time.Time
	Inflight int
	// Served reports whether any request has started on the model since
	// it was loaded; LastUsed is then that request's start, set before
	// the request reaches the runtime, so a busy model always has it.
	Served bool
}

// Engine implements tunnel.Engine and backs localapi.
type Engine struct {
	admit Admitter
	stats *telemetry.Stats
	touch func(modelID string) // models.Manager LRU recency hook, may be nil
	// reqs is the live view: requests in flight and recently finished.
	reqs *live.Tracker

	mu        sync.RWMutex
	models    map[string]*ModelEntry
	defaultID string
}

// New builds an Engine. admit may be nil (no gating), stats may be nil.
func New(admit Admitter, stats *telemetry.Stats, touch func(string)) *Engine {
	if stats == nil {
		stats = telemetry.NewStats()
	}
	return &Engine{
		admit:  admit,
		stats:  stats,
		touch:  touch,
		reqs:   live.New(0),
		models: map[string]*ModelEntry{},
	}
}

// Requests is the live request tracker: what is running on the runtimes
// right now and what ran recently (GET /api/v1/requests). Set its Events
// hub before serving to get request_started / request_finished events.
func (e *Engine) Requests() *live.Tracker { return e.reqs }

// kindName is the live-view name of a request kind.
func kindName(k rt.Kind) string {
	switch k {
	case rt.KindCompletion:
		return live.KindCompletion
	case rt.KindEmbedding:
		return live.KindEmbedding
	case rt.KindDecision:
		return live.KindDecision
	case rt.KindSpeech:
		return live.KindSpeech
	case rt.KindImage:
		return live.KindImage
	default:
		return live.KindChat
	}
}

// outcomeOf is the live-view outcome of a request that ended with err.
func outcomeOf(err error) string {
	switch {
	case err == nil:
		return live.OutcomeOK
	case rt.IsInvalidInput(err):
		return live.OutcomeInvalidInput
	case errors.Is(err, context.Canceled), errors.Is(err, context.DeadlineExceeded):
		return live.OutcomeCancelled
	default:
		return live.OutcomeError
	}
}

// Register adds a loaded model; the first chat model registered becomes
// the default. A decision or embedding model never does: the default is
// what answers a chat request that names no model, and with only such
// models loaded there is simply no default.
func (e *Engine) Register(spec rt.ModelSpec, inst rt.Instance) {
	e.RegisterSlots(spec, inst, 0)
}

// RegisterSlots is Register for an instance that serves at most slots
// requests at once (llama-server --parallel): the engine runs that many
// on it and holds the rest at the gate. slots <= 0 = ungated.
func (e *Engine) RegisterSlots(spec rt.ModelSpec, inst rt.Instance, slots int) {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.models[spec.ID] = newEntry(spec, inst, slots, &loadCounter{})
	if e.defaultID == "" && chatModel(spec) {
		e.defaultID = spec.ID
	}
}

func newEntry(spec rt.ModelSpec, inst rt.Instance, slots int, load *loadCounter) *ModelEntry {
	entry := &ModelEntry{Spec: spec, Instance: inst, LoadedAt: time.Now(), gone: make(chan struct{}), load: load}
	if slots > 0 {
		entry.slots, entry.gate = slots, make(chan struct{}, slots)
	}
	entry.lastUsed.Store(entry.LoadedAt.UnixNano())
	return entry
}

// Replace swaps a loaded model's instance for another (a resize: same
// model, different slot count) without a moment in which the model is
// not loaded. Requests running on the old instance finish there; requests
// waiting for a slot, and every later one, go to the new instance. The
// default model stays the default. It returns the old entry, which the
// caller shuts down once Draining reports it idle; nil when the model was
// not loaded (inst is then not registered).
func (e *Engine) Replace(spec rt.ModelSpec, inst rt.Instance, slots int) *ModelEntry {
	e.mu.Lock()
	defer e.mu.Unlock()
	old, ok := e.models[spec.ID]
	if !ok {
		return nil
	}
	entry := newEntry(spec, inst, slots, old.load)
	entry.LoadedAt = old.LoadedAt
	entry.lastUsed.Store(old.lastUsed.Load())
	entry.served.Store(old.served.Load())
	e.models[spec.ID] = entry
	close(old.gone)
	return old
}

// Draining reports how many requests still hold a replaced or
// unregistered entry.
func (m *ModelEntry) Draining() int { return int(m.inflight.Load()) }

// Slots is the entry's concurrency gate (0 = ungated).
func (m *ModelEntry) Slots() int { return m.slots }

// Demand reports a loaded model's load: requests running plus waiting
// right now, and the peak of that since the previous call (which resets
// it). It is what slot scaling follows.
func (e *Engine) Demand(id string) (now, peak int, ok bool) {
	e.mu.RLock()
	m, ok := e.models[id]
	e.mu.RUnlock()
	if !ok {
		return 0, 0, false
	}
	cur := m.load.cur.Load()
	p := m.load.peak.Swap(cur)
	return int(cur), int(max(p, cur)), true
}

// Unregister removes a model (eviction); callers shut the instance down.
// Requests in flight on it fail when the instance goes away — use
// UnregisterIdle when that is not acceptable.
func (e *Engine) Unregister(id string) *ModelEntry {
	e.mu.Lock()
	defer e.mu.Unlock()
	entry := e.models[id]
	e.removeLocked(id)
	return entry
}

// UnregisterIdle removes a model only if nothing is in flight on it. The
// in-flight check and the removal happen under the same lock the request
// path takes to route to the model, so a request cannot slip in between:
// after this returns, either the model is gone and no request holds it,
// or ErrBusy says a request does. Daemon-initiated unloads (memory
// admission, idle unload) use this; the operator's explicit unload keeps
// Unregister's forced semantics.
func (e *Engine) UnregisterIdle(id string) (*ModelEntry, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	entry, ok := e.models[id]
	if !ok {
		return nil, fmt.Errorf("%w: %q", ErrModelNotFound, id)
	}
	if n := entry.inflight.Load(); n > 0 {
		return nil, fmt.Errorf("%w: %q has %d request(s) in flight", ErrBusy, id, n)
	}
	e.removeLocked(id)
	return entry, nil
}

func (e *Engine) removeLocked(id string) {
	if m, ok := e.models[id]; ok {
		close(m.gone) // waiters at its gate re-route (and find it gone)
	}
	delete(e.models, id)
	if e.defaultID == id {
		// The longest-loaded chat model takes over; none = no default.
		e.defaultID = ""
		var oldest time.Time
		for mid, m := range e.models {
			if !chatModel(m.Spec) {
				continue
			}
			if e.defaultID == "" || m.LoadedAt.Before(oldest) || (m.LoadedAt.Equal(oldest) && mid < e.defaultID) {
				e.defaultID, oldest = mid, m.LoadedAt
			}
		}
	}
}

// SetDefault names the model used when a request omits one. The model must
// be loaded — a default pointing at nothing would turn every bare request
// into a 404.
func (e *Engine) SetDefault(id string) error {
	e.mu.Lock()
	defer e.mu.Unlock()
	m, ok := e.models[id]
	if !ok {
		return fmt.Errorf("%w: %q", ErrModelNotFound, id)
	}
	switch {
	case m.Spec.Decision:
		return &notChatError{fmt.Sprintf("%q is a decision model (served by /v1/systemone) and cannot be the default: the default answers chat requests that name no model", id)}
	case m.Spec.Embeddings:
		return &notChatError{fmt.Sprintf("%q is an embedding model and cannot be the default: the default answers chat requests that name no model", id)}
	case m.Spec.Speech != nil:
		return &notChatError{fmt.Sprintf("%q is a speech model (served by /v1/audio/speech) and cannot be the default: the default answers chat requests that name no model", id)}
	case m.Spec.Image != nil:
		return &notChatError{fmt.Sprintf("%q is an image model (served by /v1/images/generations) and cannot be the default: the default answers chat requests that name no model", id)}
	}
	e.defaultID = id
	return nil
}

// DefaultModel returns the fallback model id.
func (e *Engine) DefaultModel() string {
	e.mu.RLock()
	defer e.mu.RUnlock()
	return e.defaultID
}

// Models lists loaded entries.
func (e *Engine) Models() []*ModelEntry {
	e.mu.RLock()
	defer e.mu.RUnlock()
	out := make([]*ModelEntry, 0, len(e.models))
	for _, m := range e.models {
		out = append(out, m)
	}
	return out
}

// Stats exposes the telemetry accumulator.
func (e *Engine) Stats() *telemetry.Stats { return e.stats }

// Usage reports a loaded model's last request time and in-flight count.
func (e *Engine) Usage(id string) (Usage, bool) {
	e.mu.RLock()
	m, ok := e.models[id]
	e.mu.RUnlock()
	if !ok {
		return Usage{}, false
	}
	return Usage{LastUsed: time.Unix(0, m.lastUsed.Load()), Inflight: int(m.inflight.Load()), Served: m.served.Load()}, true
}

func (e *Engine) lookup(model string) (*ModelEntry, error) {
	e.mu.RLock()
	defer e.mu.RUnlock()
	id := model
	if id == "" {
		id = e.defaultID
	}
	m, ok := e.models[id]
	if !ok {
		return nil, notFound(id)
	}
	return m, nil
}

// notFound is ErrModelNotFound for id; an empty id means the request named
// no model and there is no default to fall back on.
func notFound(id string) error {
	if id == "" {
		return fmt.Errorf("%w: the request names no model and no default chat model is loaded", ErrModelNotFound)
	}
	return fmt.Errorf("%w: %q", ErrModelNotFound, id)
}

// acquire is lookup plus the in-flight increment, both under the read
// lock, so an UnregisterIdle that observes inflight == 0 is guaranteed no
// request has been routed to the entry (see ModelEntry.inflight).
// TakesImages reports whether the loaded instance of model takes image
// input ("" = the default model). False when it is not loaded.
func (e *Engine) TakesImages(model string) bool {
	e.mu.RLock()
	defer e.mu.RUnlock()
	if model == "" {
		model = e.defaultID
	}
	m, ok := e.models[model]
	return ok && rt.TakesImages(m.Instance)
}

// ServesTools reports whether the loaded instance of model serves tool
// calling and structured output ("" = the default model). False when it
// is not loaded.
func (e *Engine) ServesTools(model string) bool {
	e.mu.RLock()
	defer e.mu.RUnlock()
	if model == "" {
		model = e.defaultID
	}
	m, ok := e.models[model]
	return ok && rt.ServesTools(m.Instance)
}

func (e *Engine) acquire(model string) (*ModelEntry, error) {
	e.mu.RLock()
	defer e.mu.RUnlock()
	id := model
	if id == "" {
		id = e.defaultID
	}
	m, ok := e.models[id]
	if !ok {
		return nil, notFound(id)
	}
	m.inflight.Add(1)
	return m, nil
}

// enter takes a slot on the entry's instance, waiting at the gate while
// all are busy. If the entry is replaced meanwhile (a resize) the request
// moves to the model's new instance; if the model is unloaded, or ctx
// ends, it fails. It returns the entry the slot was taken on. The caller
// already holds entry (inflight) and passes it on to the returned one.
func (e *Engine) enter(ctx context.Context, entry *ModelEntry) (*ModelEntry, error) {
	for {
		if entry.gate == nil {
			return entry, nil
		}
		// A replaced entry takes no new requests, even with a slot free:
		// its instance is on its way out.
		select {
		case <-entry.gone:
			entry.inflight.Add(-1)
			next, err := e.acquire(entry.Spec.ID)
			if err != nil {
				return nil, err
			}
			entry = next
			continue
		default:
		}
		select {
		case entry.gate <- struct{}{}:
			// Replaced between the check and the slot: give it back and
			// follow the model.
			select {
			case <-entry.gone:
				<-entry.gate
				continue
			default:
			}
			return entry, nil
		case <-entry.gone:
			entry.inflight.Add(-1)
			next, err := e.acquire(entry.Spec.ID)
			if err != nil {
				return nil, err
			}
			entry = next
		case <-ctx.Done():
			entry.inflight.Add(-1)
			return nil, ctx.Err()
		}
	}
}

// leave returns the slot taken by enter.
func (m *ModelEntry) leave() {
	if m.gate != nil {
		<-m.gate
	}
}

// Complete runs one request through admission, the runtime, and telemetry.
func (e *Engine) Complete(ctx context.Context, req rt.CompletionRequest) (rt.TokenStream, error) {
	entry, err := e.acquire(req.Model)
	if err != nil {
		return nil, err
	}
	// A decision model answers typed decisions and nothing else. Refused
	// here, before admission and the runtime, so the local API and the
	// tunnel both get one clear error instead of whatever the runtime
	// makes of a chat request (llama-server: a 500 about logits).
	if entry.Spec.Decision && req.Kind != rt.KindDecision {
		entry.inflight.Add(-1)
		return nil, DecisionModelError(entry.Spec.ID)
	}
	// A speech or image model answers its own kind and nothing else, and
	// no other model answers a speech or image request: refused here for
	// the same reason, naming the endpoint that does serve the model.
	if media := entry.Spec.MediaKind(); media != req.Kind && (media != 0 || req.Kind == rt.KindSpeech || req.Kind == rt.KindImage) {
		entry.inflight.Add(-1)
		return nil, WrongKindError(entry.Spec.ID, entry.Spec.ServedKind())
	}
	// An image for an instance that has no projector would be dropped by
	// the runtime and answered from the text alone. Refused here, for
	// the local API and the tunnel alike.
	if rt.HasImages(req.Messages) && !rt.TakesImages(entry.Instance) {
		entry.inflight.Add(-1)
		return nil, rt.ErrNoImageInput
	}
	// From here the request is demand on the model: running or waiting.
	load := entry.load
	load.add(1)

	release := func() {}
	runCtx := ctx
	if e.admit != nil {
		var admitted context.Context
		admitted, release, err = e.admit.Admit(ctx, req.ID)
		if err != nil {
			entry.inflight.Add(-1)
			load.add(-1)
			return nil, err
		}
		runCtx = admitted
	}

	// A slot on the runtime; waits here while the model's slots are all
	// busy, and follows the model to its new instance across a resize.
	if entry, err = e.enter(runCtx, entry); err != nil {
		load.add(-1)
		release()
		return nil, err
	}

	if e.touch != nil {
		e.touch(entry.Spec.ID)
	}
	entry.lastUsed.Store(time.Now().UnixNano())
	entry.served.Store(true)
	e.stats.RequestStarted()

	// Tracked from here: the request has passed admission and is about to
	// use the runtime. What was refused before this point did no work.
	h := e.reqs.Start(entry.Spec.ID, kindName(req.Kind), req.Origin)
	stream, err := entry.Instance.Complete(runCtx, req)
	if err != nil {
		h.Finish(outcomeOf(err), 0, 0)
		entry.leave()
		entry.inflight.Add(-1)
		load.add(-1)
		e.stats.RequestFinished()
		release()
		return nil, err
	}
	return &meteredStream{inner: stream, eng: e, entry: entry, release: release, live: h, outcome: live.OutcomeCancelled}, nil
}

// Health proxies the default (or named) instance health.
func (e *Engine) Health(ctx context.Context, model string) (rt.Stats, error) {
	entry, err := e.lookup(model)
	if err != nil {
		return rt.Stats{}, err
	}
	return entry.Instance.Health(ctx)
}

// meteredStream instruments token flow and releases admission exactly once
// when the stream ends (EOF, error, or Close).
type meteredStream struct {
	inner   rt.TokenStream
	eng     *Engine
	entry   *ModelEntry
	release func()
	once    sync.Once
	usage   rt.Usage
	// live is the request's row in the live view. outcome is what it ends
	// as: "cancelled" until the stream says otherwise — a stream closed
	// before its final chunk was abandoned by the caller.
	live     *live.Handle
	outcome  string
	gotUsage bool
}

func (s *meteredStream) finish() {
	s.once.Do(func() {
		completion := -1 // no usage chunk: the streamed count stands
		if s.gotUsage {
			completion = s.usage.CompletionTokens
		}
		s.live.Finish(s.outcome, s.usage.PromptTokens, completion)
		s.entry.leave()
		s.entry.load.add(-1)
		s.entry.inflight.Add(-1)
		s.eng.stats.RequestFinished()
		s.eng.stats.RecordRequest(s.usage.CompletionTokens, int64(s.usage.CompletionTokens)*payoutMicroPerToken)
		s.release()
	})
}

func (s *meteredStream) Recv() (rt.Chunk, error) {
	c, err := s.inner.Recv()
	if err != nil {
		if errors.Is(err, io.EOF) {
			s.finish()
		} else {
			s.outcome = outcomeOf(err)
		}
		return c, err
	}
	if c.TokenCount > 0 {
		s.eng.stats.RecordTokens(c.TokenCount)
		s.live.AddTokens(c.TokenCount)
	}
	if c.Usage != nil {
		s.usage, s.gotUsage = *c.Usage, true
	}
	switch {
	case c.Err != "" && c.InvalidInput:
		// A media request's refusal arrives in the stream (rt.Chunk).
		s.outcome = live.OutcomeInvalidInput
	case c.Err != "" || c.FinishReason == "error":
		s.outcome = live.OutcomeError
	case c.FinishReason == "cancelled":
		s.outcome = live.OutcomeCancelled
	case c.Done:
		s.outcome = live.OutcomeOK
	}
	return c, nil
}

func (s *meteredStream) Close() error {
	err := s.inner.Close()
	s.finish()
	return err
}

var _ rt.TokenStream = (*meteredStream)(nil)
var _ Admitter = (*governor.Governor)(nil)
