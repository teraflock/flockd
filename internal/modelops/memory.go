package modelops

import (
	"context"
	"errors"
	"fmt"
	"sort"
	"time"

	"github.com/teraflock/flockd/internal/activity"
	"github.com/teraflock/flockd/internal/engine"
	"github.com/teraflock/flockd/internal/memory"
	"github.com/teraflock/flockd/internal/models"
	rt "github.com/teraflock/flockd/internal/runtime"
)

// ErrOverMemory means a load does not fit the memory budget even after
// unloading every idle instance admission is allowed to touch. The assign
// service reports it to the coordinator as `cached` (the artifact stays on
// disk, loadable when demand returns); the local API returns it to the
// operator as an error.
var ErrOverMemory = errors.New("modelops: over memory budget")

// housekeepInterval is how often the idle-unload / measurement loop runs
// (a var for tests).
var housekeepInterval = 30 * time.Second

// loadInfo is what admission knows about one loaded model.
type loadInfo struct {
	Origin     string
	EstimateMB int64 // pre-load prediction (memory.EstimateMB)
	MeasuredMB int64 // last runtime footprint sample; 0 = not yet measured
	// PeakMB is the highest footprint sample of this load. Admission
	// charges it, not the latest sample: mmap'd weights leave the process's
	// resident size when the model idles or memory is short, and come back
	// in full with the next request. Charging the latest sample let a node
	// load models into room that the idle ones still needed.
	PeakMB   int64
	LoadedAt time.Time
	// VRAMSeq is the VRAM sample sequence at load time. A model loaded
	// since the last card read (VRAMSeq == current sequence) is charged at
	// its estimate on top of the sample; clocks are too coarse on some
	// platforms (Windows ~15 ms) to compare timestamps for this.
	VRAMSeq uint64
	// Limits is the plan limits the layout was planned under, and Slots /
	// CtxPerSlot the layout itself (--parallel, --ctx-size / parallel).
	Limits            PlanLimits
	Slots, CtxPerSlot int
	// Spec and Plan are what a resize needs to start the model again with
	// another slot count: the runtime spec and the plan input (no budget).
	Spec rt.ModelSpec
	Plan memory.PlanInput
	// Scalable: slots follow demand (chat and embedding models).
	Scalable bool
	// Fixed: the layout does not depend on the plan limits at all (a
	// speech or image model), so a change of limits never makes it stale.
	Fixed bool
	// Scaling state (scale.go): when demand first reached the slot count
	// (zero = not saturated), since when the peak has fit in half the
	// slots and the highest peak in that stretch, and the last resize or
	// failed attempt.
	SatSince  time.Time
	SatPeak   int
	LowSince  time.Time
	LowPeak   int
	Resized   time.Time
	Attempted time.Time
}

// MemorySnapshot is the /api/v1/status memory view and the heartbeat's
// ram_used_mb / vram_used_mb source.
type MemorySnapshot struct {
	// UsedMB is what admission charges against BudgetMB: the sum of
	// per-model footprints, or on a discrete GPU with a VRAM sample the
	// card's measured usage (plus estimates for loads newer than it).
	UsedMB   int64
	BudgetMB int64
	TotalMB  int64
	// HostMB is the runtimes' host-side footprint (measured where the
	// platform supports it, else the estimate) — the heartbeat's
	// ram_used_mb. Equal to UsedMB on unified memory.
	HostMB int64
	// VRAMMB is the last card sample (nvidia-smi, or amdgpu sysfs /
	// rocm-smi; discrete GPUs); VRAMMeasured is false when no sample
	// exists and callers fall back to UsedMB.
	VRAMMB       int64
	VRAMMeasured bool
	// Models is the per-model footprint (measured when available, else the
	// estimate) for every loaded model.
	Models map[string]int64
}

// MemoryBudgetMB is the live budget for loaded models: the configured
// budget.max_ram_mb, or the auto derivation from hardware when it is 0.
// 0 means no hardware profile and no configured budget: admission is off.
func (s *Service) MemoryBudgetMB() int64 {
	return memory.BudgetMB(s.memBudget.Load(), s.Hardware, s.Budget.MaxVRAMPercent)
}

// SetMemoryBudgetMB changes the configured budget live (0 = auto). Nothing
// is unloaded immediately; the next load and the idle loop apply it.
func (s *Service) SetMemoryBudgetMB(mb int64) { s.memBudget.Store(max(mb, 0)) }

// ConfiguredMemoryBudgetMB returns the raw configured value (0 = auto).
func (s *Service) ConfiguredMemoryBudgetMB() int64 { return s.memBudget.Load() }

// IdleUnload is the live idle-unload threshold (0 = never).
func (s *Service) IdleUnload() time.Duration { return time.Duration(s.idleUnload.Load()) }

// SetIdleUnload changes the threshold live.
func (s *Service) SetIdleUnload(d time.Duration) { s.idleUnload.Store(int64(max(d, 0))) }

// Memory reports the current accounting.
func (s *Service) Memory() MemorySnapshot {
	snap := MemorySnapshot{BudgetMB: s.MemoryBudgetMB(), Models: map[string]int64{}}
	if s.Hardware != nil {
		snap.TotalMB = int64(s.Hardware.GetRamTotalMb())
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	for _, m := range s.Eng.Models() {
		mb := s.footprintLocked(m.Spec.ID)
		snap.Models[m.Spec.ID] = mb
		snap.HostMB += s.hostFootprintLocked(m.Spec.ID)
	}
	snap.UsedMB = s.usedLocked()
	if !s.vramSampledAt.IsZero() {
		snap.VRAMMB, snap.VRAMMeasured = s.vramUsedMB, true
	}
	return snap
}

// footprintLocked is a loaded model's current charge against the budget:
// the highest measured footprint of this load once one exists (PeakMB:
// what the model needs when it is answering, not what it holds while
// idle), else the pre-load estimate. On
// discrete GPUs the host-side measurement misses VRAM, so the per-model
// figure stays the estimate; the card-wide VRAM sample replaces the sum
// in usedLocked instead.
//
// A speech or image model (Fixed) is never charged less than it declares:
// the declared figure is its peak, and what the process holds between
// two requests (or after the supervisor restarted it) is a fraction of
// that. A measurement only ever raises its charge.
func (s *Service) footprintLocked(id string) int64 {
	li, ok := s.loads[id]
	if !ok {
		return 0
	}
	if li.PeakMB > 0 && !memory.Discrete(s.Hardware) {
		if li.Fixed {
			return max(li.PeakMB, li.EstimateMB)
		}
		return li.PeakMB
	}
	return li.EstimateMB
}

// hostFootprintLocked is the runtime process's host memory (measured when
// available, else the estimate), whatever the GPU kind.
func (s *Service) hostFootprintLocked(id string) int64 {
	li, ok := s.loads[id]
	if !ok {
		return 0
	}
	if li.MeasuredMB > 0 {
		return li.MeasuredMB
	}
	return li.EstimateMB
}

// usedLocked is the total charged against the budget. On a discrete GPU
// with a VRAM sample it is the card's measured usage plus the estimate of
// every model loaded since that sample (the card has not been re-read
// yet), and never less than the models it saw are charged when one of
// them is a speech or image model; otherwise the sum of per-model
// footprints. A model unloaded since
// the sample still counts until the card is read again: at the next tick,
// or by admission when a load does not fit.
func (s *Service) usedLocked() int64 {
	var used int64
	if memory.Discrete(s.Hardware) && !s.vramSampledAt.IsZero() {
		// sampled: what the models the sample saw are charged, and whether
		// one of them is a speech or image model. The card was read at
		// one moment, and such a model's use swings between almost
		// nothing and its declared peak: with one loaded, the card counts
		// as holding at least what its models are charged, however little
		// it held when it was read.
		var sampled int64
		fixed := false
		for _, m := range s.Eng.Models() {
			li, ok := s.loads[m.Spec.ID]
			switch {
			case !ok:
			case li.VRAMSeq == s.vramSampleSeq:
				used += li.EstimateMB
			default:
				sampled += li.EstimateMB
				fixed = fixed || li.Fixed
			}
		}
		card := s.vramUsedMB
		if fixed {
			card = max(card, sampled)
		}
		return card + used + s.drainingMB
	}
	for _, m := range s.Eng.Models() {
		used += s.footprintLocked(m.Spec.ID)
	}
	// Instances replaced by a resize, still finishing their requests.
	return used + s.drainingMB
}

func (s *Service) usedMB() int64 {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.usedLocked()
}

// vramSampler returns the VRAM sampler for this node's hardware, building
// the default one on first use.
func (s *Service) vramSampler() *memory.VRAMSampler {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.VRAM == nil {
		s.VRAM = memory.NewVRAMSampler(s.Hardware, s.Log)
	}
	return s.VRAM
}

// admit makes room for a load of estimateMB: unloads idle instances (mesh
// placed before the operator's own, least recently used first; never the
// default model, never one with requests in flight), and fails with
// ErrOverMemory when that is not enough. Callers hold admitMu.
//
// asDefault marks a load of the operator's chosen default (LoadDefault).
// Then the engine's current default is not protected: it is a stand-in or
// the default being replaced, and it makes room like any other idle model.
//
// canBeDefault says whether the model could become the node's default (a
// chat model) or never can (a speech or image model). The escape hatch
// below, which loads the default over budget rather than leave the node
// with nothing to serve, is for a model that can be the default; for one
// that cannot, the budget is simply the budget.
func (s *Service) admit(ctx context.Context, id string, estimateMB int64, asDefault, canBeDefault bool) error {
	budget := s.MemoryBudgetMB()
	if budget <= 0 {
		return nil // no budget known: nothing to enforce
	}
	if s.usedMB()+estimateMB <= budget {
		return nil
	}
	// Over budget by the last figure. On a discrete GPU that figure is a
	// card sample up to a housekeeping tick old, so what was unloaded since
	// still counts: read the card again before anything has to go, and
	// after everything that does.
	s.sampleVRAM(ctx)
	used := s.usedMB()
	if used+estimateMB <= budget {
		return nil
	}
	// First resort: idle models that grew with demand give their extra
	// slots back (flockd#54). Unloading whole models comes after.
	if s.shrinkForRoom(ctx, id) {
		s.sampleVRAM(ctx)
		if used = s.usedMB(); used+estimateMB <= budget {
			return nil
		}
	}
	def := s.Eng.DefaultModel()
	protected := def
	if asDefault {
		protected = ""
	}
	type cand struct {
		id       string
		mesh     bool
		standIn  bool
		lastUsed time.Time
	}
	var cands []cand
	var idleMB int64 // what the candidates are charged
	s.mu.Lock()
	for _, m := range s.Eng.Models() {
		mid := m.Spec.ID
		if mid == id || (protected != "" && mid == protected) {
			continue
		}
		u, ok := s.Eng.Usage(mid)
		if !ok || u.Inflight > 0 {
			continue
		}
		idleMB += s.footprintLocked(mid)
		li := s.loads[mid]
		cands = append(cands, cand{id: mid, mesh: li != nil && li.Origin == models.OriginMesh, standIn: mid == def, lastUsed: u.LastUsed})
	}
	s.mu.Unlock()
	// If the load would not fit with every idle model gone, none of them
	// goes: it would fail all the same, and take models customers use down
	// with it. The default loads whatever the budget says (below), and gets
	// all the room there is.
	loadsAnyway := canBeDefault && (asDefault || def == "" || id == def)
	if !loadsAnyway && used-idleMB+estimateMB > budget {
		return fmt.Errorf("%w: %s needs ~%d MB, %d of %d MB in use and unloading the idle models (~%d MB) would not make enough room",
			ErrOverMemory, id, estimateMB, used, budget, idleMB)
	}
	sort.Slice(cands, func(i, j int) bool {
		if cands[i].standIn != cands[j].standIn {
			return cands[j].standIn // the model answering bare requests goes last
		}
		if cands[i].mesh != cands[j].mesh {
			return cands[i].mesh // mesh-placed go first
		}
		return cands[i].lastUsed.Before(cands[j].lastUsed)
	})
	for _, c := range cands {
		if used+estimateMB <= budget {
			break
		}
		s.log().Info("unloading idle model to make room", "model", c.id, "for", id,
			"need_mb", estimateMB, "used_mb", used, "budget_mb", budget)
		err := s.unload(ctx, c.id, unloadOpts{actor: activity.ActorDaemon, idleOnly: true,
			reason: fmt.Sprintf("memory pressure: making room for %s", id)})
		if err != nil {
			// ErrBusy: a request arrived between the candidate scan and
			// here; the model stays and the next candidate is tried.
			s.log().Warn("admission unload skipped", "model", c.id, "err", err)
			continue
		}
		s.sampleVRAM(ctx)
		used = s.usedMB()
	}
	if used+estimateMB > budget {
		if asDefault {
			// Read again: unloading a stand-in default above leaves the
			// engine with another chat model as its default, or with none.
			def = s.Eng.DefaultModel()
		}
		if canBeDefault && (id == def || def == "") {
			// The default model (or the first load, which becomes it):
			// the operator picked this model and the daemon cannot serve
			// without it; refusing here would make the process exit at
			// startup and launchd/systemd restart it forever. Load anyway
			// and let the measured footprint tell the real story.
			s.log().Warn("default model exceeds the memory budget; loading it anyway",
				"model", id, "need_mb", estimateMB, "used_mb", used, "budget_mb", budget)
			return nil
		}
		return fmt.Errorf("%w: %s needs ~%d MB, %d of %d MB in use and nothing idle to unload", ErrOverMemory, id, estimateMB, used, budget)
	}
	return nil
}

// Measure samples every loaded runtime's footprint and replaces the
// estimates. Cheap on macOS/Linux/Windows (one syscall / one procfs read
// per process, inside Instance.Health). On a discrete GPU it also takes
// one sample of used VRAM (nvidia-smi, or amdgpu sysfs / rocm-smi; 3 s
// timeout; a failure keeps the previous figure or the estimates).
func (s *Service) Measure(ctx context.Context) {
	for _, m := range s.Eng.Models() {
		hctx, cancel := context.WithTimeout(ctx, 3*time.Second)
		st, err := m.Instance.Health(hctx)
		cancel()
		if err != nil || st.MemUsedMB <= 0 {
			continue
		}
		s.mu.Lock()
		if li, ok := s.loads[m.Spec.ID]; ok {
			li.MeasuredMB = st.MemUsedMB
			li.PeakMB = max(li.PeakMB, st.MemUsedMB)
		}
		s.mu.Unlock()
	}
	s.sampleVRAM(ctx)
}

// sampleVRAM reads the card's used memory now; a no-op without a discrete
// GPU. Besides the housekeeping tick, admission calls it when a load does
// not fit, where a figure from before the last unload is worse than the
// one call it costs. A failed read keeps the previous figure.
func (s *Service) sampleVRAM(ctx context.Context) {
	if !memory.Discrete(s.Hardware) {
		return
	}
	at := time.Now()
	if mb, ok := s.vramSampler().Sample(ctx); ok {
		s.mu.Lock()
		s.vramUsedMB, s.vramSampledAt = mb, at
		s.vramSampleSeq++
		s.mu.Unlock()
	}
}

// IdleSince reports when a loaded model last served a request, if it is
// idle right now (no requests in flight).
func (s *Service) IdleSince(id string) (time.Time, bool) {
	u, ok := s.Eng.Usage(id)
	if !ok || u.Inflight > 0 {
		return time.Time{}, false
	}
	return u.LastUsed, true
}

// UnloadIdle unloads every non-default model idle for longer than the
// threshold. Returns the ids unloaded.
func (s *Service) UnloadIdle(ctx context.Context) []string {
	threshold := s.IdleUnload()
	if threshold <= 0 {
		return nil
	}
	def := s.Eng.DefaultModel()
	var out []string
	for _, m := range s.Eng.Models() {
		id := m.Spec.ID
		if id == def {
			continue
		}
		since, idle := s.IdleSince(id)
		if !idle || time.Since(since) < threshold {
			continue
		}
		err := s.unload(ctx, id, unloadOpts{actor: activity.ActorDaemon, idleOnly: true,
			reason: "idle for " + time.Since(since).Round(time.Second).String()})
		if err != nil {
			if errors.Is(err, engine.ErrBusy) {
				continue // a request arrived since the idle check
			}
			s.log().Warn("idle unload failed", "model", id, "err", err)
			continue
		}
		out = append(out, id)
	}
	return out
}

// RunHousekeeping measures footprints and applies idle unload every
// housekeepInterval until ctx ends.
func (s *Service) RunHousekeeping(ctx context.Context) {
	t := time.NewTicker(housekeepInterval)
	defer t.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-t.C:
			s.Measure(ctx)
			s.UnloadIdle(ctx)
		}
	}
}
