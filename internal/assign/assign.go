// Package assign executes the coordinator's ModelAssignment pushes on the
// operator's terms (SPEC §4.1, §4.4; plan 05).
//
// The mesh may fill this node with models — download, load, and later
// evict what it placed — but only inside the operator's consent:
//
//   - the [models] mesh_managed switch (default on; off = decline all),
//   - max_disk_mb (a placement that cannot fit even after evicting other
//     mesh-placed models is declined, never forced),
//   - pin (never evicted) and exclude (never assigned),
//   - and the operator's own models, which the mesh cannot evict at all
//     (cache entries carry an origin; only "mesh" ones are the mesh's).
//
// Every decision is reported back over the tunnel as a ModelState:
// "assigned" (accepted, queued), "downloading", "ready", "cached" (on
// disk, not loaded: the memory budget is full, the model went idle, or
// the coordinator only *staged* it), "declined" (policy), "failed"
// (error), "evicted". The coordinator uses declined / failed to back off,
// counts cached as a warm candidate that costs a load rather than a live
// replica (it re-sends the assignment when demand returns, and the node
// then loads without downloading), and the heartbeat carries
// assigned/downloading so placement knows a replica is on its way. A
// placement is never declined for memory alone: the artifact is fetched
// inside max_disk_mb and reported cached.
//
// ModelAssignment.stage is the download-only half of assign: same consent
// rules, same disk budget, same assigned → downloading progression, but
// the terminal state is cached and the runtime is never started. An
// assign for a model that is already on disk still loads it.
//
// Every ModelState the daemon sends carries origin: "operator" for models
// the operator installed (app/CLI/config, or adopted from the model dir),
// "mesh" for coordinator placements — including ones not on disk yet or
// already evicted, which can only be the mesh's.
//
// Every placement also says why (proto design note 2026-11-01): the
// coordinator names the pass that produced it (ModelAssignment.placements:
// floor, demand, warm, stage) and the daemon keeps that on the pending
// record, the activity row and, once the artifact is on disk, the cache
// entry, so the operator can tell "placed by the mesh floor" from
// "requested by a customer". A declined or failed report carries the
// daemon's reason back (ModelState.reason) so the coordinator's node page
// shows the cause instead of just the verdict.
package assign

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"slices"
	"sync"
	"time"

	tunnelv1 "github.com/teraflock/proto/gen/go/flock/tunnel/v1"
	typesv1 "github.com/teraflock/proto/gen/go/flock/types/v1"

	"github.com/teraflock/flockd/internal/activity"
	"github.com/teraflock/flockd/internal/engine"
	"github.com/teraflock/flockd/internal/events"
	"github.com/teraflock/flockd/internal/modelops"
	"github.com/teraflock/flockd/internal/models"
	rt "github.com/teraflock/flockd/internal/runtime"
)

// States reported to the coordinator and shown in the local API.
const (
	StateAssigned    = "assigned"
	StateDownloading = "downloading"
	StateReady       = "ready"
	StateCached      = "cached"
	StateDeclined    = "declined"
	StateFailed      = "failed"
	StateEvicted     = "evicted"
)

// Placement reasons, as the local API and the activity feed spell them:
// the short names of tunnel PlacementReason.
const (
	ReasonFloor  = "floor"
	ReasonDemand = "demand"
	ReasonWarm   = "warm"
	ReasonStage  = "stage"
)

// ReasonName maps a wire PlacementReason to its short name ("" for
// unspecified or a value this build does not know).
func ReasonName(r tunnelv1.PlacementReason) string {
	switch r {
	case tunnelv1.PlacementReason_PLACEMENT_REASON_FLOOR:
		return ReasonFloor
	case tunnelv1.PlacementReason_PLACEMENT_REASON_DEMAND:
		return ReasonDemand
	case tunnelv1.PlacementReason_PLACEMENT_REASON_WARM:
		return ReasonWarm
	case tunnelv1.PlacementReason_PLACEMENT_REASON_STAGE:
		return ReasonStage
	}
	return ""
}

// DescribeReason is the operator's sentence for a placement reason ("" for
// none): what the activity feed appends to a placement row.
func DescribeReason(reason string) string {
	switch reason {
	case ReasonFloor:
		return "the mesh floor keeps a copy of this model warm somewhere"
	case ReasonDemand:
		return "customers are requesting this model"
	case ReasonWarm:
		return "a customer's request found no node holding this model"
	case ReasonStage:
		return "the mesh floor is staging it ahead of demand (download only)"
	}
	return ""
}

// failedRetention keeps a failed/declined record visible in the local API
// (and out of the heartbeat) before it is forgotten.
const failedRetention = 10 * time.Minute

// batteryPoll is how often a queued download re-checks power (a var so
// tests can shorten it).
var batteryPoll = 30 * time.Second

// Policy is the operator's standing consent, read fresh per decision so a
// dashboard toggle applies to the next assignment without a restart.
type Policy struct {
	MeshManaged bool
	Exclude     []string
	Pinned      []string
}

// Pending is one assignment the node is working on or has concluded.
type Pending struct {
	ID    string    `json:"id"`
	State string    `json:"state"`
	Since time.Time `json:"since"`
	// Error is the failure or refusal reason (failed/declined only).
	Error string `json:"error,omitempty"`
	// Stage marks a download-only placement (ModelAssignment.stage): it
	// ends cached, never loaded. An assign for the same model while the
	// download runs upgrades it.
	Stage bool `json:"stage,omitempty"`
	// Reason is why the mesh asked for the model (floor, demand, warm,
	// stage); empty from a coordinator that predates placement reasons.
	Reason string `json:"reason,omitempty"`
}

// Service applies assignments. Nil Ops (mock runtime) declines everything
// with a clear reason so the coordinator backs off instead of retrying.
type Service struct {
	Ops *modelops.Service
	Mgr *models.Manager
	Eng *engine.Engine
	// OnBattery reports power state; downloads wait while true.
	OnBattery func() bool
	// Policy returns the current consent. Required.
	Policy func() Policy
	// Events receives model_assignment events. May be nil.
	Events *events.Hub
	// Activity receives assignment / declined rows. May be nil.
	Activity *activity.Ring
	Log      *slog.Logger

	mu      sync.Mutex
	pending map[string]*Pending
	// placed is the placement reason per model the mesh asked for in
	// this process, kept while the record is pending or concluded; the
	// durable copy lives on the cache entry once the artifact is on disk.
	placed   map[string]string
	queue    []string // ids in StateAssigned, FIFO
	wake     chan struct{}
	reporter func(*typesv1.ModelState) error
	running  bool
}

// SetReporter installs the tunnel send used for ModelStateUpdate messages
// (swapped on every (re)connect). Reports while disconnected are dropped;
// the next Hello/heartbeat carries the live states anyway.
func (s *Service) SetReporter(fn func(*typesv1.ModelState) error) {
	s.mu.Lock()
	s.reporter = fn
	s.mu.Unlock()
}

// Run starts the worker; returns when ctx ends.
func (s *Service) Run(ctx context.Context) {
	s.mu.Lock()
	if s.running {
		s.mu.Unlock()
		return
	}
	s.running = true
	if s.wake == nil {
		s.wake = make(chan struct{}, 1)
	}
	s.mu.Unlock()
	for {
		select {
		case <-ctx.Done():
			return
		case <-s.wake:
		case <-time.After(time.Minute):
			s.expire()
		}
		for {
			id, ok := s.next()
			if !ok {
				break
			}
			s.process(ctx, id)
		}
	}
}

// Apply handles one ModelAssignment: evictions first (they free the disk
// the assignments need), then admission of each assignment and each
// staged download under the policy. Idempotent: a repeated push for a
// model already ready or in flight is acknowledged, not restarted.
func (s *Service) Apply(ctx context.Context, ma *tunnelv1.ModelAssignment) {
	for _, id := range ma.GetEvictModelIds() {
		s.evict(ctx, id)
	}
	reasons := map[string]string{}
	for _, p := range ma.GetPlacements() {
		if r := ReasonName(p.GetReason()); r != "" {
			reasons[p.GetModelId()] = r
		}
	}
	for _, spec := range ma.GetAssign() {
		s.admit(ctx, spec, false, reasons[spec.GetId()])
	}
	for _, spec := range ma.GetStage() {
		s.admit(ctx, spec, true, reasons[spec.GetId()])
	}
	s.kick()
}

func (s *Service) admit(ctx context.Context, spec *typesv1.ModelSpec, stage bool, reason string) {
	id := spec.GetId()
	if err := models.ValidateID(id); err != nil {
		s.conclude(id, StateDeclined, "invalid model id")
		return
	}
	s.setPlacement(id, reason)
	if s.loaded(id) {
		// Loaded satisfies a stage too: it is on disk and then some.
		s.report(s.readyState(id))
		return
	}
	s.mu.Lock()
	if p, ok := s.pending[id]; ok && (p.State == StateAssigned || p.State == StateDownloading) {
		if p.Stage && !stage {
			p.Stage = false // an assign supersedes a stage in flight
		}
		if reason != "" {
			p.Reason = reason
		}
		s.mu.Unlock()
		return // already on it
	}
	s.mu.Unlock()

	pol := s.Policy()
	switch {
	case s.Ops == nil:
		s.conclude(id, StateDeclined, "runtime has no model store (mock runtime)")
		return
	case !pol.MeshManaged:
		s.conclude(id, StateDeclined, "mesh-managed models are off on this node")
		return
	case slices.Contains(pol.Exclude, id):
		s.conclude(id, StateDeclined, "model is in models.exclude")
		return
	}
	// A miss refetches the catalog once (rate-limited): the coordinator
	// may be placing a model promoted after this node last fetched it.
	entry, ok, err := s.Ops.Lookup(ctx, id)
	if err != nil {
		s.conclude(id, StateFailed, "catalog unavailable: "+err.Error())
		return
	}
	if !ok {
		s.conclude(id, StateDeclined, "model not in this node's catalog")
		return
	}
	if want := spec.GetSha256(); want != "" && entry.SHA256 != want {
		// The coordinator and this node disagree on what the artifact is.
		// Refusing is the hash-pinning story (SPEC §6) doing its job.
		s.conclude(id, StateFailed, "catalog sha256 differs from the coordinator's")
		return
	}
	// A decision model on a runtime build that predates decision support
	// can never load: refuse up front, with the reason, instead of
	// downloading an artifact llama-server will not recognise. Either
	// side saying `decision` counts — this node's catalog may predate the
	// field.
	check := entry
	check.Decision = entry.Decision || spec.GetDecision()
	// A speech or image model can only be loaded from this node's own
	// description of it (voices, sizes, the files by role): a catalog
	// that still lists the id as a plain model would hand its file to
	// llama-server.
	if k := spec.GetKind(); (k == typesv1.ModelKind_MODEL_KIND_SPEECH || k == typesv1.ModelKind_MODEL_KIND_IMAGE) && !entry.Media() {
		s.conclude(id, StateDeclined, "this node's catalog does not describe the model as a speech or image model")
		return
	}
	if err := s.Ops.CheckRuntime(ctx, check); err != nil {
		switch {
		// The node cannot serve the model and retrying will not change
		// that: a runtime build that is too old, a runtime family this
		// node does not have, a kind its family does not serve, a
		// catalog entry this daemon cannot read. Declined, with the
		// reason, so the coordinator places it elsewhere.
		case errors.Is(err, rt.ErrRuntimeTooOld), errors.Is(err, rt.ErrNoRuntimeFamily),
			errors.Is(err, rt.ErrUnsupportedModel), errors.Is(err, models.ErrUnusableEntry):
			s.conclude(id, StateDeclined, err.Error())
		default:
			s.conclude(id, StateFailed, "runtime unavailable: "+err.Error())
		}
		return
	}
	onDisk := s.Mgr != nil && s.Mgr.Has(id)
	if stage && onDisk {
		// Nothing to do: already what the coordinator asked for.
		s.report(&typesv1.ModelState{ModelId: id, State: StateCached, Reason: reason})
		s.Activity.Record(activity.KindAssignment, activity.ActorMesh, id, "mesh staged "+id+" (already on disk)", DescribeReason(reason))
		return
	}
	s.mu.Lock()
	if s.pending == nil {
		s.pending = map[string]*Pending{}
	}
	s.pending[id] = &Pending{ID: id, State: StateAssigned, Since: time.Now(), Stage: stage, Reason: reason}
	s.queue = append(s.queue, id)
	s.mu.Unlock()
	s.report(&typesv1.ModelState{ModelId: id, State: StateAssigned, Reason: reason})
	s.publish(id, StateAssigned, "")
	switch {
	case stage:
		s.Activity.Record(activity.KindAssignment, activity.ActorMesh, id,
			fmt.Sprintf("mesh staged %s (%.1f GB to download, not loaded)", id, float64(entry.SizeBytes)/(1<<30)), DescribeReason(reason))
	case onDisk:
		s.Activity.Record(activity.KindAssignment, activity.ActorMesh, id, "mesh asked to load "+id+" (already on disk)", DescribeReason(reason))
	default:
		s.Activity.Record(activity.KindAssignment, activity.ActorMesh, id,
			fmt.Sprintf("mesh assigned %s (%.1f GB to download)", id, float64(entry.SizeBytes)/(1<<30)), DescribeReason(reason))
	}
}

// setPlacement remembers why the mesh asked for id: in memory for the
// pending record, and on the cache entry when the artifact is already
// there (a warm of a cached copy). An empty reason (old coordinator)
// leaves whatever was known.
func (s *Service) setPlacement(id, reason string) {
	if reason == "" {
		return
	}
	s.mu.Lock()
	if s.placed == nil {
		s.placed = map[string]string{}
	}
	s.placed[id] = reason
	s.mu.Unlock()
	if s.Mgr != nil && s.Mgr.Has(id) {
		s.Mgr.SetPlacement(id, reason)
	}
}

// PlacementReason is why the mesh asked for id, as last told: the pending
// record's reason, else what the cache entry remembers from an earlier
// session ("" when unknown or never placed).
func (s *Service) PlacementReason(id string) string {
	s.mu.Lock()
	r := s.placed[id]
	s.mu.Unlock()
	if r == "" && s.Mgr != nil {
		r = s.Mgr.Placement(id)
	}
	return r
}

// placement is the in-process reason for id ("" when none).
func (s *Service) placement(id string) string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.placed[id]
}

// landed records the placement reason on the cache entry once the
// artifact is on disk, so it outlives this process.
func (s *Service) landed(id string) {
	if r := s.placement(id); r != "" && s.Mgr != nil {
		s.Mgr.SetPlacement(id, r)
	}
}

// evict drops a mesh-placed model; anything else is the operator's and is
// left alone (logged, not reported — the coordinator sees it stay ready).
func (s *Service) evict(ctx context.Context, id string) {
	if s.Mgr == nil || s.Ops == nil {
		return
	}
	s.mu.Lock()
	if p, ok := s.pending[id]; ok && (p.State == StateAssigned || p.State == StateDownloading) {
		// Cancel a queued/in-flight placement; the worker sees the state.
		p.State = StateEvicted
		p.Since = time.Now()
		s.queue = slices.DeleteFunc(s.queue, func(q string) bool { return q == id })
		s.mu.Unlock()
		if s.Ops.Downloading(id) {
			s.Ops.CancelDownload(id)
		}
		s.forgetPlacement(id)
		s.report(&typesv1.ModelState{ModelId: id, State: StateEvicted})
		return
	}
	s.mu.Unlock()
	origin := s.Mgr.Origin(id)
	if origin == "" && !s.loaded(id) {
		return // nothing here
	}
	if origin != models.OriginMesh {
		s.log().Warn("ignoring mesh eviction of an operator-owned model", "model", id)
		return
	}
	if s.pinned(id) {
		s.log().Warn("ignoring mesh eviction of a pinned model", "model", id)
		return
	}
	// Unload and delete in one step: the model must not be reported
	// `cached` between leaving memory and leaving disk.
	if err := s.Ops.Remove(ctx, id); err != nil {
		s.log().Warn("evict: remove failed", "model", id, "err", err)
		return
	}
	s.forgetPlacement(id)
	s.log().Info("model evicted on mesh request", "model", id)
	s.publish(id, StateEvicted, "")
	s.report(&typesv1.ModelState{ModelId: id, State: StateEvicted})
	s.Activity.Record(activity.KindEvicted, activity.ActorMesh, id, "mesh evicted "+id, "")
}

// Unloaded is the modelops OnUnloaded hook: a model that left memory but
// is still on disk is reported `cached` so the coordinator knows it can
// be warmed with a load, not a download. Operator and mesh models alike —
// both are legitimately serveable — as long as the policy would let the
// mesh load it (Cacheable).
func (s *Service) Unloaded(id string) {
	if !s.Cacheable(id) {
		return
	}
	s.report(&typesv1.ModelState{ModelId: id, State: StateCached})
	s.publish(id, StateCached, "")
}

// Cacheable reports whether id should be advertised to the coordinator as
// `cached`: complete on disk, and loadable by a mesh assignment under the
// operator's policy (mesh-managed on, not excluded, a real model store).
// Advertising a model the node would only decline invites assignments
// that go nowhere.
func (s *Service) Cacheable(id string) bool {
	if s.Ops == nil || s.Mgr == nil || !s.Mgr.Has(id) {
		return false
	}
	pol := s.Policy()
	return pol.MeshManaged && !slices.Contains(pol.Exclude, id)
}

// process runs one queued assignment to ready/failed/declined.
func (s *Service) process(ctx context.Context, id string) {
	// Wait for AC power: a multi-GB download is exactly what the operator
	// does not want on battery, whatever their serve policy says.
	for s.OnBattery != nil && s.OnBattery() {
		if !s.stillQueued(id) {
			return
		}
		s.log().Info("assignment waiting for AC power", "model", id)
		select {
		case <-ctx.Done():
			return
		case <-time.After(batteryPoll):
		}
	}
	if !s.setState(id, StateDownloading) {
		return // evicted while waiting
	}
	onDisk := s.Mgr != nil && s.Mgr.Has(id)
	reason := s.placement(id)
	if !onDisk {
		// Already cached: straight to the load, no download phase to report.
		s.report(&typesv1.ModelState{ModelId: id, State: StateDownloading, Reason: reason})
		s.publish(id, StateDownloading, "")
	}
	if s.staged(id) {
		s.log().Info("mesh stage: fetching, not loading", "model", id)
		if err := s.Ops.Fetch(ctx, id, models.OriginMesh); err != nil {
			s.fetchFailed(id, err)
			return
		}
		if s.evictedThenRemove(ctx, id) {
			return
		}
		if s.staged(id) {
			s.mu.Lock()
			delete(s.pending, id)
			s.mu.Unlock()
			s.landed(id)
			s.report(&typesv1.ModelState{ModelId: id, State: StateCached, Reason: reason})
			s.publish(id, StateCached, "staged")
			s.Activity.Record(activity.KindAssignment, activity.ActorMesh, id, id+" staged: on disk, not loaded", "staged")
			s.log().Info("mesh stage complete", "model", id)
			return
		}
		// Upgraded to a full assignment while the download ran: load it.
	}
	s.log().Info("mesh assignment: fetching and loading", "model", id, "on_disk", onDisk)

	_, err := s.Ops.LoadInstanceOrigin(ctx, id, models.OriginMesh)
	if err != nil {
		if ctx.Err() != nil {
			return
		}
		if !s.stillActive(id) {
			return // evicted mid-download; already reported
		}
		switch {
		case errors.Is(err, models.ErrOverBudget):
			s.conclude(id, StateDeclined, "does not fit in max_disk_mb")
		case errors.Is(err, models.ErrNoArtifact):
			// The catalog names nothing to fetch (a spec shape this daemon
			// cannot read): a clear reason, so the coordinator backs off.
			s.conclude(id, StateFailed, models.ErrNoArtifact.Error())
		case errors.Is(err, modelops.ErrOverMemory):
			// On disk, not in memory: a warm candidate, not a refusal.
			s.mu.Lock()
			delete(s.pending, id)
			s.mu.Unlock()
			s.landed(id)
			s.log().Info("mesh assignment cached: over memory budget", "model", id, "err", err)
			s.report(&typesv1.ModelState{ModelId: id, State: StateCached})
			s.publish(id, StateCached, "over_memory")
			s.Activity.Record(activity.KindAssignment, activity.ActorMesh, id, id+" is on disk but not loaded: memory budget is full", "over_memory")
		default:
			s.conclude(id, StateFailed, err.Error())
		}
		return
	}
	if s.evictedThenRemove(ctx, id) {
		return
	}
	s.mu.Lock()
	delete(s.pending, id)
	s.mu.Unlock()
	s.landed(id)
	s.report(s.readyState(id))
	s.publish(id, StateReady, "")
	s.log().Info("mesh assignment ready", "model", id)
}

// evictedThenRemove handles a placement the coordinator withdrew while
// its download ran: honour that rather than announce a replica (or a
// cached copy) nobody wants. Reports true when it did.
func (s *Service) evictedThenRemove(ctx context.Context, id string) bool {
	s.mu.Lock()
	evicted := s.pending[id] != nil && s.pending[id].State == StateEvicted
	if evicted {
		delete(s.pending, id)
	}
	s.mu.Unlock()
	if !evicted {
		return false
	}
	if err := s.Ops.Remove(ctx, id); err != nil {
		s.log().Warn("post-evict remove failed", "model", id, "err", err)
	}
	return true
}

// fetchFailed concludes a staged download that did not complete.
func (s *Service) fetchFailed(id string, err error) {
	if !s.stillActive(id) {
		return // evicted mid-download; already reported
	}
	switch {
	case errors.Is(err, models.ErrOverBudget):
		s.conclude(id, StateDeclined, "does not fit in max_disk_mb")
	case errors.Is(err, models.ErrNoArtifact):
		s.conclude(id, StateFailed, models.ErrNoArtifact.Error())
	default:
		s.conclude(id, StateFailed, err.Error())
	}
}

// conclude records a terminal failure/refusal, reports it once — with the
// reason, so the coordinator's node page shows the cause and not just the
// verdict — and keeps it visible locally for failedRetention.
func (s *Service) conclude(id, state, reason string) {
	s.mu.Lock()
	if s.pending == nil {
		s.pending = map[string]*Pending{}
	}
	s.pending[id] = &Pending{ID: id, State: state, Since: time.Now(), Error: reason, Reason: s.placed[id]}
	s.queue = slices.DeleteFunc(s.queue, func(q string) bool { return q == id })
	s.mu.Unlock()
	s.log().Warn("mesh assignment not applied", "model", id, "state", state, "reason", reason)
	s.report(&typesv1.ModelState{ModelId: id, State: state, Reason: reason})
	s.publish(id, state, reason)
	kind := activity.KindDeclined
	if state == StateFailed {
		kind = activity.KindDownloadFailed
	}
	s.Activity.Record(kind, activity.ActorMesh, id, "mesh placement of "+id+" "+state, reason)
}

// States returns the in-flight assignments for Hello/heartbeat model lists
// (assigned + downloading only, staged ones included; failures/refusals
// are one-shot reports, otherwise the coordinator would read every
// heartbeat as a fresh one).
func (s *Service) States() []*typesv1.ModelState {
	s.mu.Lock()
	var out []*typesv1.ModelState
	for _, p := range s.pending {
		if p.State == StateAssigned || p.State == StateDownloading {
			out = append(out, &typesv1.ModelState{ModelId: p.ID, State: p.State, Reason: p.Reason})
		}
	}
	s.mu.Unlock()
	for _, m := range out {
		m.Origin = s.Origin(m.ModelId)
	}
	return out
}

// ModelStates is the model list for Hello and heartbeats: loaded models
// are `ready`; complete artifacts on disk that are not loaded
// (idle-unloaded, never admitted for memory, or only staged) are `cached`
// — warm candidates the coordinator can light up with a load instead of
// a download — provided the policy would let a mesh assignment load them
// (Cacheable); plus in-flight placements (assigned/downloading), so the
// coordinator counts a replica that is on its way and does not push the
// same assignment again next round. Every entry carries origin.
func (s *Service) ModelStates() []*typesv1.ModelState {
	var out []*typesv1.ModelState
	loaded := map[string]bool{}
	if s.Eng != nil {
		for _, m := range s.Eng.Models() {
			loaded[m.Spec.ID] = true
			out = append(out, &typesv1.ModelState{ModelId: m.Spec.ID, State: StateReady, Origin: s.Origin(m.Spec.ID),
				ImageInput: rt.TakesImages(m.Instance), Tools: rt.ServesTools(m.Instance)})
		}
	}
	if s.Mgr != nil {
		for _, i := range s.Mgr.List() {
			if !loaded[i.ID] && i.State == models.StateReady && s.Cacheable(i.ID) {
				out = append(out, &typesv1.ModelState{ModelId: i.ID, State: StateCached, Origin: s.Origin(i.ID)})
			}
		}
	}
	return append(out, s.States()...)
}

// readyState is the report for a model that is loaded and serving,
// with whether its instance takes image input and whether it serves tool
// calling and structured output: the coordinator sends a request that
// carries an image, tools or a response format only to a node that says
// so (proto design notes 2026-11-29 and 2026-12-31).
func (s *Service) readyState(id string) *typesv1.ModelState {
	st := &typesv1.ModelState{ModelId: id, State: StateReady}
	if s.Eng != nil {
		st.ImageInput = s.Eng.TakesImages(id)
		st.Tools = s.Eng.ServesTools(id)
	}
	return st
}

// Origin is who owns a model as far as the coordinator is concerned: the
// cache's record ("operator" or "mesh") when the artifact is indexed;
// otherwise "operator" for something loaded outside the store (file://
// artifacts, the mock runtime) and "mesh" for a placement that is not on
// disk — queued, declined, or already evicted — which only the mesh
// could have asked for.
func (s *Service) Origin(id string) string {
	if s.Mgr != nil {
		if o := s.Mgr.Origin(id); o != "" {
			return o
		}
	}
	if s.loaded(id) {
		return models.OriginOperator
	}
	return models.OriginMesh
}

// Pending returns every tracked assignment (local API), sorted by id.
func (s *Service) Pending() []Pending {
	s.mu.Lock()
	defer s.mu.Unlock()
	out := make([]Pending, 0, len(s.pending))
	for _, p := range s.pending {
		out = append(out, *p)
	}
	slices.SortFunc(out, func(a, b Pending) int {
		if a.ID < b.ID {
			return -1
		}
		if a.ID > b.ID {
			return 1
		}
		return 0
	})
	return out
}

// Get returns one tracked assignment.
func (s *Service) Get(id string) (Pending, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	p, ok := s.pending[id]
	if !ok {
		return Pending{}, false
	}
	return *p, true
}

// ---- internals ----

func (s *Service) kick() {
	s.mu.Lock()
	if s.wake == nil {
		s.wake = make(chan struct{}, 1)
	}
	w := s.wake
	s.mu.Unlock()
	select {
	case w <- struct{}{}:
	default:
	}
}

func (s *Service) next() (string, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if len(s.queue) == 0 {
		return "", false
	}
	id := s.queue[0]
	s.queue = s.queue[1:]
	return id, true
}

func (s *Service) stillQueued(id string) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	p, ok := s.pending[id]
	return ok && p.State == StateAssigned
}

func (s *Service) stillActive(id string) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	p, ok := s.pending[id]
	return ok && (p.State == StateAssigned || p.State == StateDownloading)
}

// staged reports whether an in-flight placement is download-only.
func (s *Service) staged(id string) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	p, ok := s.pending[id]
	return ok && p.Stage && (p.State == StateAssigned || p.State == StateDownloading)
}

func (s *Service) setState(id, state string) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	p, ok := s.pending[id]
	if !ok || p.State == StateEvicted {
		return false
	}
	p.State = state
	p.Since = time.Now()
	return true
}

// expire forgets concluded records after failedRetention.
func (s *Service) expire() {
	s.mu.Lock()
	defer s.mu.Unlock()
	for id, p := range s.pending {
		switch p.State {
		case StateFailed, StateDeclined, StateEvicted:
			if time.Since(p.Since) > failedRetention {
				delete(s.pending, id)
				delete(s.placed, id)
			}
		}
	}
}

// pinned checks both the config pin list and the live cache pin flag.
func (s *Service) pinned(id string) bool {
	if slices.Contains(s.Policy().Pinned, id) {
		return true
	}
	for _, i := range s.Mgr.List() {
		if i.ID == id && i.Pinned {
			return true
		}
	}
	return false
}

func (s *Service) loaded(id string) bool {
	if s.Eng == nil {
		return false
	}
	for _, m := range s.Eng.Models() {
		if m.Spec.ID == id {
			return true
		}
	}
	return false
}

func (s *Service) report(m *typesv1.ModelState) {
	s.mu.Lock()
	fn := s.reporter
	s.mu.Unlock()
	if fn == nil {
		return
	}
	if m.Origin == "" {
		m.Origin = s.Origin(m.GetModelId())
	}
	if err := fn(m); err != nil {
		s.log().Debug("model state report dropped", "model", m.GetModelId(), "state", m.GetState(), "err", err)
	}
}

// forgetPlacement drops the in-process placement reason (the cache entry
// goes with the artifact).
func (s *Service) forgetPlacement(id string) {
	s.mu.Lock()
	delete(s.placed, id)
	s.mu.Unlock()
}

func (s *Service) publish(id, state, errText string) {
	if s.Events == nil {
		return
	}
	s.Events.Publish("model_assignment", map[string]string{"model": id, "state": state, "error": errText, "reason": s.placement(id)})
}

func (s *Service) log() *slog.Logger {
	if s.Log != nil {
		return s.Log
	}
	return slog.Default()
}

// Describe renders a pending record for logs/UI.
func (p Pending) Describe() string {
	if p.Error != "" {
		return fmt.Sprintf("%s (%s)", p.State, p.Error)
	}
	return p.State
}
