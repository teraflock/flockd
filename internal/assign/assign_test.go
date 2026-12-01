package assign

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	tunnelv1 "github.com/teraflock/proto/gen/go/flock/tunnel/v1"
	typesv1 "github.com/teraflock/proto/gen/go/flock/types/v1"

	"github.com/teraflock/flockd/internal/engine"
	"github.com/teraflock/flockd/internal/modelops"
	"github.com/teraflock/flockd/internal/models"
	rt "github.com/teraflock/flockd/internal/runtime"
)

func quietLog() *slog.Logger { return slog.New(slog.NewTextHandler(io.Discard, nil)) }

func shaOf(b []byte) string {
	s := sha256.Sum256(b)
	return hex.EncodeToString(s[:])
}

// reports captures ModelState reports in order.
type reports struct {
	mu   sync.Mutex
	list []*typesv1.ModelState
}

func (r *reports) add(m *typesv1.ModelState) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.list = append(r.list, m)
	return nil
}

func (r *reports) states(id string) []string {
	r.mu.Lock()
	defer r.mu.Unlock()
	var out []string
	for _, m := range r.list {
		if m.GetModelId() == id {
			out = append(out, m.GetState())
		}
	}
	return out
}

type harness struct {
	svc     *Service
	ops     *modelops.Service
	eng     *engine.Engine
	rep     *reports
	policy  Policy
	battery bool
	mu      sync.Mutex
	blobs   map[string][]byte
	cancel  context.CancelFunc
}

// newHarness serves a catalog of the given models (id → blob) and wires a
// mock-runtime modelops behind an assign.Service with the worker running.
func newHarness(t *testing.T, maxDiskMB int64, blobs map[string][]byte) *harness {
	t.Helper()
	return newHarnessMem(t, maxDiskMB, blobs, nil)
}

// newHarnessMem is newHarness with per-model min_ram_mb catalog values so
// memory admission can be driven by the test.
func newHarnessMem(t *testing.T, maxDiskMB int64, blobs map[string][]byte, minRAM map[string]int64) *harness {
	t.Helper()
	h := &harness{rep: &reports{}, blobs: blobs, policy: Policy{MeshManaged: true}}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		id := filepath.Base(r.URL.Path)
		if b, ok := blobs[id]; ok {
			_, _ = w.Write(b)
			return
		}
		http.NotFound(w, r)
	}))
	t.Cleanup(srv.Close)

	dir := t.TempDir()
	cat := "models:\n"
	for id, b := range blobs {
		cat += fmt.Sprintf("  - id: %s\n    sha256: %s\n    artifact_url: %s/%s\n    size_bytes: %d\n", id, shaOf(b), srv.URL, id, len(b))
		if mb, ok := minRAM[id]; ok {
			cat += fmt.Sprintf("    min_ram_mb: %d\n", mb)
		}
	}
	catPath := filepath.Join(dir, "catalog.yaml")
	if err := os.WriteFile(catPath, []byte(cat), 0o600); err != nil {
		t.Fatal(err)
	}
	mgr, err := models.NewManager(filepath.Join(dir, "models"), maxDiskMB, quietLog())
	if err != nil {
		t.Fatal(err)
	}
	h.eng = engine.New(nil, nil, nil)
	h.ops = &modelops.Service{
		Mgr: mgr, Eng: h.eng, Loader: rt.NewMockRuntime(0),
		Budget: rt.ResourceBudget{MaxConcurrent: 2}, Log: quietLog(), ManifestPath: catPath,
	}
	h.svc = &Service{
		Ops: h.ops, Mgr: mgr, Eng: h.eng, Log: quietLog(),
		OnBattery: func() bool { h.mu.Lock(); defer h.mu.Unlock(); return h.battery },
		Policy:    func() Policy { h.mu.Lock(); defer h.mu.Unlock(); return h.policy },
	}
	h.svc.SetReporter(h.rep.add)
	ctx, cancel := context.WithCancel(context.Background())
	h.cancel = cancel
	done := make(chan struct{})
	go func() {
		defer close(done)
		h.svc.Run(ctx)
	}()
	// Stop the worker and wait for it: a test may end with a placement
	// still polling for AC power, and package-level knobs (batteryPoll)
	// are restored by later cleanups.
	t.Cleanup(func() {
		cancel()
		<-done
	})
	return h
}

func (h *harness) spec(id string) *typesv1.ModelSpec {
	return &typesv1.ModelSpec{Id: id, Sha256: shaOf(h.blobs[id]), SizeBytes: uint64(len(h.blobs[id]))}
}

func (h *harness) loaded(id string) bool {
	for _, m := range h.eng.Models() {
		if m.Spec.ID == id {
			return true
		}
	}
	return false
}

func waitFor(t *testing.T, what string, cond func() bool) {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		if cond() {
			return
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatalf("timed out waiting for %s", what)
}

func assignMsg(specs ...*typesv1.ModelSpec) *tunnelv1.ModelAssignment {
	return &tunnelv1.ModelAssignment{Assign: specs}
}

func TestAssignmentDownloadsLoadsAndReports(t *testing.T) {
	h := newHarness(t, 0, map[string][]byte{"tiny": []byte("gguf tiny")})
	h.svc.Apply(context.Background(), assignMsg(h.spec("tiny")))
	waitFor(t, "model loaded", func() bool { return h.loaded("tiny") })
	waitFor(t, "ready report", func() bool {
		st := h.rep.states("tiny")
		return len(st) > 0 && st[len(st)-1] == StateReady
	})
	if got := h.rep.states("tiny"); fmt.Sprint(got) != "[assigned downloading ready]" {
		t.Fatalf("reports = %v", got)
	}
	if o := h.svc.Mgr.Origin("tiny"); o != models.OriginMesh {
		t.Fatalf("origin = %q, want mesh", o)
	}
	if len(h.svc.Pending()) != 0 {
		t.Fatalf("pending after ready: %+v", h.svc.Pending())
	}
	// Idempotent: a repeated push just re-acknowledges ready.
	h.svc.Apply(context.Background(), assignMsg(h.spec("tiny")))
	waitFor(t, "second ready ack", func() bool { return len(h.rep.states("tiny")) == 4 })
	if st := h.rep.states("tiny"); st[3] != StateReady {
		t.Fatalf("repeat push reports = %v", st)
	}
}

func TestAssignmentDeclinedByPolicy(t *testing.T) {
	h := newHarness(t, 0, map[string][]byte{"a": []byte("a"), "b": []byte("b")})
	h.mu.Lock()
	h.policy = Policy{MeshManaged: false}
	h.mu.Unlock()
	h.svc.Apply(context.Background(), assignMsg(h.spec("a")))
	waitFor(t, "declined", func() bool { return len(h.rep.states("a")) == 1 })
	if st := h.rep.states("a"); st[0] != StateDeclined {
		t.Fatalf("mesh_managed=false: %v", st)
	}
	p, _ := h.svc.Get("a")
	if p.Error == "" {
		t.Fatal("declined without a reason")
	}

	h.mu.Lock()
	h.policy = Policy{MeshManaged: true, Exclude: []string{"b"}}
	h.mu.Unlock()
	h.svc.Apply(context.Background(), assignMsg(h.spec("b")))
	waitFor(t, "excluded declined", func() bool { return len(h.rep.states("b")) == 1 })
	if st := h.rep.states("b"); st[0] != StateDeclined {
		t.Fatalf("exclude: %v", st)
	}
	// Not in the heartbeat: declines are one-shot reports.
	if len(h.svc.States()) != 0 {
		t.Fatalf("States() = %v, want none", h.svc.States())
	}
	if h.loaded("a") || h.loaded("b") {
		t.Fatal("declined model was loaded")
	}
}

func TestAssignmentUnknownAndShaMismatch(t *testing.T) {
	h := newHarness(t, 0, map[string][]byte{"a": []byte("a")})
	h.svc.Apply(context.Background(), &tunnelv1.ModelAssignment{Assign: []*typesv1.ModelSpec{
		{Id: "nope", Sha256: "00"},
		{Id: "a", Sha256: "deadbeef"},
	}})
	waitFor(t, "both concluded", func() bool { return len(h.rep.states("nope")) == 1 && len(h.rep.states("a")) == 1 })
	if h.rep.states("nope")[0] != StateDeclined {
		t.Fatalf("unknown model: %v", h.rep.states("nope"))
	}
	if h.rep.states("a")[0] != StateFailed {
		t.Fatalf("sha mismatch: %v (must refuse, hash pinning)", h.rep.states("a"))
	}
}

func TestEvictionOnlyTouchesMeshPlacedModels(t *testing.T) {
	h := newHarness(t, 0, map[string][]byte{"mine": []byte("mine"), "theirs": []byte("theirs")})
	// The operator installs "mine" themselves; the mesh places "theirs".
	if err := h.ops.Load(context.Background(), "mine"); err != nil {
		t.Fatal(err)
	}
	h.svc.Apply(context.Background(), assignMsg(h.spec("theirs")))
	waitFor(t, "theirs loaded", func() bool { return h.loaded("theirs") })

	h.svc.Apply(context.Background(), &tunnelv1.ModelAssignment{EvictModelIds: []string{"mine", "theirs"}})
	waitFor(t, "theirs evicted", func() bool { return !h.loaded("theirs") })
	if !h.loaded("mine") || h.svc.Mgr.Origin("mine") != models.OriginOperator {
		t.Fatal("mesh eviction touched the operator's model")
	}
	if h.svc.Mgr.Origin("theirs") != "" {
		t.Fatal("evicted model still cached")
	}
	if st := h.rep.states("theirs"); st[len(st)-1] != StateEvicted {
		t.Fatalf("no evicted report: %v", st)
	}
	if len(h.rep.states("mine")) != 0 {
		t.Fatalf("operator model produced reports: %v", h.rep.states("mine"))
	}
}

func TestBudgetDeclinesWithoutEvictingOperatorModels(t *testing.T) {
	// Two different files: the same bytes under two ids are one file on
	// disk (a hard link), which costs no room and is not declined.
	big, other := make([]byte, 3*1024*1024), bytes.Repeat([]byte{1}, 3*1024*1024)
	h := newHarness(t, 4, map[string][]byte{"mine": big, "theirs": other}) // 4 MB budget
	if err := h.ops.Load(context.Background(), "mine"); err != nil {
		t.Fatal(err)
	}
	h.svc.Apply(context.Background(), assignMsg(h.spec("theirs")))
	waitFor(t, "declined", func() bool {
		st := h.rep.states("theirs")
		return len(st) > 0 && st[len(st)-1] == StateDeclined
	})
	if !h.loaded("mine") {
		t.Fatal("budget pressure evicted the operator's model")
	}
	p, _ := h.svc.Get("theirs")
	if p.Error == "" {
		t.Fatalf("declined without reason: %+v", p)
	}
}

func TestDownloadsWaitForACPower(t *testing.T) {
	old := batteryPoll
	batteryPoll = 20 * time.Millisecond
	t.Cleanup(func() { batteryPoll = old })

	h := newHarness(t, 0, map[string][]byte{"a": []byte("a")})
	h.mu.Lock()
	h.battery = true
	h.mu.Unlock()
	h.svc.Apply(context.Background(), assignMsg(h.spec("a")))
	time.Sleep(100 * time.Millisecond)
	if st := h.rep.states("a"); fmt.Sprint(st) != "[assigned]" {
		t.Fatalf("on battery, reports = %v (must stay assigned)", st)
	}
	if got := h.svc.States(); len(got) != 1 || got[0].GetState() != StateAssigned {
		t.Fatalf("heartbeat states = %v", got)
	}
	h.mu.Lock()
	h.battery = false
	h.mu.Unlock()
	waitFor(t, "loaded on AC", func() bool { return h.loaded("a") })
}

func TestMockRuntimeDeclines(t *testing.T) {
	svc := &Service{Log: quietLog(), Policy: func() Policy { return Policy{MeshManaged: true} }}
	rep := &reports{}
	svc.SetReporter(rep.add)
	svc.Apply(context.Background(), assignMsg(&typesv1.ModelSpec{Id: "x"}))
	if st := rep.states("x"); fmt.Sprint(st) != "[declined]" {
		t.Fatalf("reports = %v", st)
	}
}

func TestOverMemoryReportsCachedThenLoadsOnResend(t *testing.T) {
	h := newHarnessMem(t, 0, map[string][]byte{"mine": []byte("mine"), "theirs": []byte("theirs")},
		map[string]int64{"mine": 800, "theirs": 800})
	h.ops.SetMemoryBudgetMB(1000)
	if err := h.ops.Load(context.Background(), "mine"); err != nil { // default: never evicted
		t.Fatal(err)
	}
	h.svc.Apply(context.Background(), assignMsg(h.spec("theirs")))
	waitFor(t, "cached report", func() bool {
		st := h.rep.states("theirs")
		return len(st) > 0 && st[len(st)-1] == StateCached
	})
	if got := h.rep.states("theirs"); fmt.Sprint(got) != "[assigned downloading cached]" {
		t.Fatalf("reports = %v", got)
	}
	if h.loaded("theirs") {
		t.Fatal("over-memory placement was loaded")
	}
	if !h.svc.Mgr.Has("theirs") {
		t.Fatal("cached placement is not on disk")
	}
	if len(h.svc.Pending()) != 0 || len(h.svc.States()) != 0 {
		t.Fatalf("cached placement still pending: %+v / %v", h.svc.Pending(), h.svc.States())
	}

	// Demand returns: the coordinator re-sends; there is room now, and the
	// node loads from disk with no download phase.
	h.ops.SetMemoryBudgetMB(2000)
	h.svc.Apply(context.Background(), assignMsg(h.spec("theirs")))
	waitFor(t, "loaded on resend", func() bool { return h.loaded("theirs") })
	waitFor(t, "ready report", func() bool {
		st := h.rep.states("theirs")
		return st[len(st)-1] == StateReady
	})
	if got := h.rep.states("theirs"); fmt.Sprint(got) != "[assigned downloading cached assigned ready]" {
		t.Fatalf("resend reports = %v (no second downloading: it was on disk)", got)
	}

	// Leaving memory while staying on disk is reported cached.
	if err := h.ops.Unload(context.Background(), "theirs"); err != nil {
		t.Fatal(err)
	}
	h.svc.Unloaded("theirs")
	if got := h.rep.states("theirs"); got[len(got)-1] != StateCached {
		t.Fatalf("after unload: %v", got)
	}
	h.svc.Unloaded("never-here")
	if st := h.rep.states("never-here"); len(st) != 0 {
		t.Fatalf("unknown model reported: %v", st)
	}
}

func TestCachedRespectsPolicyAndEvictionNeverSaysCached(t *testing.T) {
	h := newHarness(t, 0, map[string][]byte{"mine": []byte("mine"), "theirs": []byte("theirs")})
	if err := h.ops.Load(context.Background(), "mine"); err != nil {
		t.Fatal(err)
	}
	if err := h.ops.Unload(context.Background(), "mine"); err != nil {
		t.Fatal(err)
	}
	if !h.svc.Cacheable("mine") {
		t.Fatal("on-disk operator model under mesh_managed=true is not cacheable")
	}
	h.svc.Unloaded("mine")
	if got := h.rep.states("mine"); fmt.Sprint(got) != "[cached]" {
		t.Fatalf("reports = %v", got)
	}
	// Excluded: the mesh could only be declined, so it is not advertised.
	h.mu.Lock()
	h.policy = Policy{MeshManaged: true, Exclude: []string{"mine"}}
	h.mu.Unlock()
	if h.svc.Cacheable("mine") {
		t.Fatal("excluded model reported cacheable")
	}
	h.svc.Unloaded("mine")
	h.mu.Lock()
	h.policy = Policy{MeshManaged: false}
	h.mu.Unlock()
	if h.svc.Cacheable("mine") {
		t.Fatal("mesh_managed=false model reported cacheable")
	}
	h.svc.Unloaded("mine")
	if got := h.rep.states("mine"); fmt.Sprint(got) != "[cached]" {
		t.Fatalf("policy-blocked unloads reported: %v", got)
	}

	// A mesh eviction of a loaded placement goes straight to evicted —
	// never a `cached` in between that would tell the coordinator the
	// model is warm right before it is deleted.
	h.mu.Lock()
	h.policy = Policy{MeshManaged: true}
	h.mu.Unlock()
	h.svc.Apply(context.Background(), assignMsg(h.spec("theirs")))
	waitFor(t, "theirs loaded", func() bool { return h.loaded("theirs") })
	h.svc.Apply(context.Background(), &tunnelv1.ModelAssignment{EvictModelIds: []string{"theirs"}})
	waitFor(t, "theirs evicted", func() bool { return !h.loaded("theirs") })
	if got := h.rep.states("theirs"); fmt.Sprint(got) != "[assigned downloading ready evicted]" {
		t.Fatalf("eviction reports = %v", got)
	}
}

func (r *reports) origins(id string) []string {
	r.mu.Lock()
	defer r.mu.Unlock()
	var out []string
	for _, m := range r.list {
		if m.GetModelId() == id {
			out = append(out, m.GetOrigin())
		}
	}
	return out
}

func stageMsg(specs ...*typesv1.ModelSpec) *tunnelv1.ModelAssignment {
	return &tunnelv1.ModelAssignment{Stage: specs}
}

// A staged placement downloads inside the disk budget and ends `cached`;
// the runtime is never started. A later assign loads from disk.
func TestStageDownloadsReportsCachedNeverLoads(t *testing.T) {
	h := newHarness(t, 0, map[string][]byte{"s": []byte("gguf staged")})
	h.svc.Apply(context.Background(), stageMsg(h.spec("s")))
	waitFor(t, "cached report", func() bool {
		st := h.rep.states("s")
		return len(st) > 0 && st[len(st)-1] == StateCached
	})
	if got := h.rep.states("s"); fmt.Sprint(got) != "[assigned downloading cached]" {
		t.Fatalf("reports = %v", got)
	}
	if h.loaded("s") {
		t.Fatal("staged model was loaded")
	}
	if !h.svc.Mgr.Has("s") || h.svc.Mgr.Origin("s") != models.OriginMesh {
		t.Fatalf("staged model on disk = %v, origin = %q", h.svc.Mgr.Has("s"), h.svc.Mgr.Origin("s"))
	}
	if len(h.svc.Pending()) != 0 || len(h.svc.States()) != 0 {
		t.Fatalf("staged model still pending: %+v", h.svc.Pending())
	}
	// Re-staging something already on disk is a single cached ack.
	h.svc.Apply(context.Background(), stageMsg(h.spec("s")))
	waitFor(t, "re-stage ack", func() bool { return len(h.rep.states("s")) == 4 })
	if st := h.rep.states("s"); st[3] != StateCached {
		t.Fatalf("re-stage reports = %v", st)
	}
	// It shows up as a cached candidate in Hello/heartbeats.
	var cached bool
	for _, m := range h.svc.ModelStates() {
		if m.GetModelId() == "s" && m.GetState() == StateCached && m.GetOrigin() == models.OriginMesh {
			cached = true
		}
	}
	if !cached {
		t.Fatalf("ModelStates() = %v, want s cached/mesh", h.svc.ModelStates())
	}
	// An assign for the staged model loads it: no download phase.
	h.svc.Apply(context.Background(), assignMsg(h.spec("s")))
	waitFor(t, "loaded", func() bool { return h.loaded("s") })
	waitFor(t, "ready report", func() bool {
		st := h.rep.states("s")
		return st[len(st)-1] == StateReady
	})
	if got := h.rep.states("s"); fmt.Sprint(got) != "[assigned downloading cached cached assigned ready]" {
		t.Fatalf("assign-after-stage reports = %v", got)
	}
	// Staging a loaded model is answered with ready.
	h.svc.Apply(context.Background(), stageMsg(h.spec("s")))
	waitFor(t, "stage of loaded ack", func() bool { return len(h.rep.states("s")) == 7 })
	if st := h.rep.states("s"); st[6] != StateReady {
		t.Fatalf("stage of a loaded model reported %v", st)
	}
}

func TestStageFollowsAssignConsentRules(t *testing.T) {
	h := newHarness(t, 0, map[string][]byte{"a": []byte("a"), "b": []byte("b")})
	h.mu.Lock()
	h.policy = Policy{MeshManaged: false}
	h.mu.Unlock()
	h.svc.Apply(context.Background(), stageMsg(h.spec("a")))
	waitFor(t, "declined", func() bool { return len(h.rep.states("a")) == 1 })
	if st := h.rep.states("a"); st[0] != StateDeclined {
		t.Fatalf("mesh_managed=false: %v", st)
	}
	h.mu.Lock()
	h.policy = Policy{MeshManaged: true, Exclude: []string{"b"}}
	h.mu.Unlock()
	h.svc.Apply(context.Background(), stageMsg(h.spec("b")))
	waitFor(t, "excluded declined", func() bool { return len(h.rep.states("b")) == 1 })
	if st := h.rep.states("b"); st[0] != StateDeclined {
		t.Fatalf("exclude: %v", st)
	}
	if h.svc.Mgr.Has("a") || h.svc.Mgr.Has("b") {
		t.Fatal("declined stage downloaded anyway")
	}

	// The disk budget applies and never evicts the operator's models.
	big, other := make([]byte, 3*1024*1024), bytes.Repeat([]byte{1}, 3*1024*1024)
	h2 := newHarness(t, 4, map[string][]byte{"mine": big, "theirs": other})
	if err := h2.ops.Load(context.Background(), "mine"); err != nil {
		t.Fatal(err)
	}
	h2.svc.Apply(context.Background(), stageMsg(h2.spec("theirs")))
	waitFor(t, "budget declined", func() bool {
		st := h2.rep.states("theirs")
		return len(st) > 0 && st[len(st)-1] == StateDeclined
	})
	if p, _ := h2.svc.Get("theirs"); p.Error != "does not fit in max_disk_mb" {
		t.Fatalf("reason = %q", p.Error)
	}
	if !h2.loaded("mine") || !h2.svc.Mgr.Has("mine") {
		t.Fatal("stage evicted the operator's model")
	}
}

// An assign arriving while a stage of the same model is queued upgrades it:
// the download ends in a load, not a cached report.
func TestAssignUpgradesStageInFlight(t *testing.T) {
	old := batteryPoll
	batteryPoll = 20 * time.Millisecond
	t.Cleanup(func() { batteryPoll = old })
	h := newHarness(t, 0, map[string][]byte{"a": []byte("a")})
	h.mu.Lock()
	h.battery = true // holds the queue
	h.mu.Unlock()
	h.svc.Apply(context.Background(), stageMsg(h.spec("a")))
	if p, ok := h.svc.Get("a"); !ok || !p.Stage {
		t.Fatalf("pending = %+v", p)
	}
	h.svc.Apply(context.Background(), assignMsg(h.spec("a")))
	if p, _ := h.svc.Get("a"); p.Stage {
		t.Fatal("assign did not upgrade the staged placement")
	}
	h.mu.Lock()
	h.battery = false
	h.mu.Unlock()
	waitFor(t, "loaded", func() bool { return h.loaded("a") })
	waitFor(t, "ready", func() bool {
		st := h.rep.states("a")
		return st[len(st)-1] == StateReady
	})
	if got := h.rep.states("a"); fmt.Sprint(got) != "[assigned downloading ready]" {
		t.Fatalf("reports = %v", got)
	}
	// The reverse never downgrades: a stage while an assign is queued.
	h.mu.Lock()
	h.battery = true
	h.mu.Unlock()
	h.svc.Apply(context.Background(), assignMsg(h.spec("a")))
	if err := h.ops.Unload(context.Background(), "a"); err != nil {
		t.Fatal(err)
	}
	h.svc.Apply(context.Background(), assignMsg(h.spec("a")))
	h.svc.Apply(context.Background(), stageMsg(h.spec("a")))
	if p, ok := h.svc.Get("a"); !ok || p.Stage {
		t.Fatalf("stage downgraded a queued assign: %+v (ok=%v)", p, ok)
	}
}

// Every ModelState the node sends carries origin: mesh for placements
// (on disk or not), operator for what the operator installed — even when
// the coordinator re-sends an assignment for it.
func TestReportsAndModelStatesCarryOrigin(t *testing.T) {
	old := batteryPoll // set before the worker starts: it reads the var
	batteryPoll = 20 * time.Millisecond
	t.Cleanup(func() { batteryPoll = old })
	h := newHarnessMem(t, 0, map[string][]byte{"mine": []byte("mine"), "theirs": []byte("theirs"), "nope": []byte("nope")},
		map[string]int64{"mine": 800, "theirs": 800})
	if err := h.ops.Load(context.Background(), "mine"); err != nil {
		t.Fatal(err)
	}
	h.svc.Apply(context.Background(), assignMsg(h.spec("theirs"), h.spec("mine")))
	waitFor(t, "theirs ready", func() bool {
		st := h.rep.states("theirs")
		return len(st) > 0 && st[len(st)-1] == StateReady
	})
	for _, o := range h.rep.origins("theirs") {
		if o != models.OriginMesh {
			t.Fatalf("mesh placement origins = %v", h.rep.origins("theirs"))
		}
	}
	if got := h.rep.origins("mine"); fmt.Sprint(got) != "[operator]" {
		t.Fatalf("re-sent operator model origins = %v", got)
	}
	// Not in the catalog: declined, and it can only be the mesh's.
	h.mu.Lock()
	h.policy = Policy{MeshManaged: true, Exclude: []string{"nope"}}
	h.mu.Unlock()
	h.svc.Apply(context.Background(), assignMsg(h.spec("nope")))
	waitFor(t, "declined", func() bool { return len(h.rep.states("nope")) == 1 })
	if got := h.rep.origins("nope"); fmt.Sprint(got) != "[mesh]" {
		t.Fatalf("declined origins = %v", got)
	}

	// Hello/heartbeat list: loaded and cached entries carry origin too.
	if err := h.ops.Unload(context.Background(), "theirs"); err != nil {
		t.Fatal(err)
	}
	h.svc.Unloaded("theirs")
	if got := h.rep.origins("theirs"); got[len(got)-1] != models.OriginMesh {
		t.Fatalf("unloaded report origin = %q", got[len(got)-1])
	}
	want := map[string]string{"mine": "ready/operator", "theirs": "cached/mesh"}
	got := map[string]string{}
	for _, m := range h.svc.ModelStates() {
		got[m.GetModelId()] = m.GetState() + "/" + m.GetOrigin()
	}
	if fmt.Sprint(got) != fmt.Sprint(want) {
		t.Fatalf("ModelStates() = %v, want %v", got, want)
	}
	// Evicted: gone from disk, still reported as the mesh's.
	h.svc.Apply(context.Background(), &tunnelv1.ModelAssignment{EvictModelIds: []string{"theirs"}})
	waitFor(t, "evicted", func() bool {
		st := h.rep.states("theirs")
		return st[len(st)-1] == StateEvicted
	})
	if got := h.rep.origins("theirs"); got[len(got)-1] != models.OriginMesh {
		t.Fatalf("evicted report origin = %q", got[len(got)-1])
	}
	// A queued placement in the heartbeat is the mesh's.
	h.mu.Lock()
	h.battery = true
	h.mu.Unlock()
	h.svc.Apply(context.Background(), assignMsg(h.spec("theirs")))
	if st := h.svc.States(); len(st) != 1 || st[0].GetOrigin() != models.OriginMesh || st[0].GetState() != StateAssigned {
		t.Fatalf("queued States() = %v", st)
	}
}

// oldRuntime is a loader whose build predates decision support, the way
// the llama.cpp adapter answers on the b9892 pin.
type oldRuntime struct{ *rt.MockRuntime }

func (oldRuntime) SupportsModel(_ context.Context, m rt.ModelSpec) error {
	if m.Decision {
		return fmt.Errorf("%w: %s is a decision model and needs llama.cpp b11382 or newer, this node runs llamacpp-b9892-4", rt.ErrRuntimeTooOld, m.ID)
	}
	return nil
}

// A decision model placed on a node whose runtime build predates decision
// support is refused up front — declined with the reason, nothing
// downloaded — while other models are placed as usual.
func TestDecisionAssignmentRefusedOnOldRuntime(t *testing.T) {
	h := newHarness(t, 0, map[string][]byte{"laya": []byte("gguf laya"), "chat": []byte("gguf chat")})
	h.ops.Loader = oldRuntime{rt.NewMockRuntime(0)}

	// The coordinator's spec says decision; this node's catalog file has
	// no such field (it predates it). Either side is enough.
	spec := h.spec("laya")
	spec.Decision = true
	h.svc.Apply(context.Background(), assignMsg(spec, h.spec("chat")))

	waitFor(t, "chat ready", func() bool { return h.loaded("chat") })
	waitFor(t, "laya declined", func() bool { return len(h.rep.states("laya")) == 1 })
	if st := h.rep.states("laya"); st[0] != StateDeclined {
		t.Fatalf("laya reports = %v, want declined", st)
	}
	p, ok := h.svc.Get("laya")
	if !ok || !strings.Contains(p.Error, "b11382") || !strings.Contains(p.Error, "llamacpp-b9892-4") {
		t.Fatalf("declined reason = %+v", p)
	}
	if h.svc.Mgr.Has("laya") || h.loaded("laya") {
		t.Fatal("refused decision model was downloaded or loaded")
	}
	// A stage (download only) is refused the same way.
	h.svc.Apply(context.Background(), &tunnelv1.ModelAssignment{Stage: []*typesv1.ModelSpec{spec}})
	waitFor(t, "stage declined", func() bool { return len(h.rep.states("laya")) == 2 })
	if st := h.rep.states("laya"); st[1] != StateDeclined || h.svc.Mgr.Has("laya") {
		t.Fatalf("stage reports = %v", st)
	}
}

// mediaCatalogHarness is a node whose catalog holds a speech model of a
// family it runs ("fake"), an image model of one it does not ("sdcpp"),
// and a plain chat model.
func mediaCatalogHarness(t *testing.T) *harness {
	t.Helper()
	h := newHarness(t, 0, map[string][]byte{"chat": []byte("gguf chat")})
	blobs := map[string][]byte{
		"kokoro-v1.0.onnx": []byte("onnx weights"), "voices-v1.0.bin": []byte("voices"),
		"flux.safetensors": []byte("diffusion weights"), "ae.safetensors": []byte("vae"),
	}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if b, ok := blobs[filepath.Base(r.URL.Path)]; ok {
			_, _ = w.Write(b)
			return
		}
		http.NotFound(w, r)
	}))
	t.Cleanup(srv.Close)
	pin := func(name string) string {
		return fmt.Sprintf("%s/%s, sha256: %s, size_bytes: %d", srv.URL, name, shaOf(blobs[name]), len(blobs[name]))
	}
	raw, err := os.ReadFile(h.ops.ManifestPath)
	if err != nil {
		t.Fatal(err)
	}
	cat := string(raw) +
		"  - {id: voice, kind: speech, runtime: fake, artifact_url: " + pin("kokoro-v1.0.onnx") + ",\n" +
		"     speech: {voices: [af_heart], formats: [wav], sample_rate: 24000},\n" +
		"     files: [{role: voices, url: " + pin("voices-v1.0.bin") + "}]}\n" +
		"  - {id: flux, kind: image, runtime: sdcpp, artifact_url: " + pin("flux.safetensors") + ",\n" +
		"     image: {sizes: [\"512x512\"], default_size: \"512x512\", steps: 4, formats: [png]},\n" +
		"     files: [{role: vae, url: " + pin("ae.safetensors") + "}]}\n"
	if err := os.WriteFile(h.ops.ManifestPath, []byte(cat), 0o600); err != nil {
		t.Fatal(err)
	}
	h.blobs["voice"], h.blobs["flux"] = blobs["kokoro-v1.0.onnx"], blobs["flux.safetensors"]
	reg := rt.NewRegistry()
	reg.Register(rt.FamilyLlamaCpp, rt.NewMockRuntime(0))
	reg.Register("fake", rt.NewMockRuntime(0))
	h.ops.Loader = reg
	return h
}

// A model is placed only where its runtime family runs: an assignment
// for a family this node does not have is declined with a reason that
// names the family, and nothing is downloaded for it. A model of a
// family the node has is fetched with its files by role and loaded.
func TestAssignmentForAFamilyTheNodeDoesNotHaveIsDeclined(t *testing.T) {
	h := mediaCatalogHarness(t)
	voice, flux := h.spec("voice"), h.spec("flux")
	voice.Kind, voice.Runtime = typesv1.ModelKind_MODEL_KIND_SPEECH, "fake"
	flux.Kind, flux.Runtime = typesv1.ModelKind_MODEL_KIND_IMAGE, "sdcpp"
	h.svc.Apply(context.Background(), assignMsg(flux, voice))

	waitFor(t, "flux declined", func() bool { return len(h.rep.states("flux")) == 1 })
	if st := h.rep.states("flux"); st[0] != StateDeclined {
		t.Fatalf("flux reports = %v, want declined", st)
	}
	p, ok := h.svc.Get("flux")
	if !ok || !strings.Contains(p.Error, `"sdcpp"`) || !strings.Contains(p.Error, "fake") {
		t.Fatalf("declined reason = %+v, want the family and what the node runs", p)
	}
	h.rep.mu.Lock()
	reason := h.rep.list[0].GetReason()
	h.rep.mu.Unlock()
	if !strings.Contains(reason, "sdcpp") {
		t.Errorf("reason reported to the coordinator = %q", reason)
	}
	if h.svc.Mgr.Has("flux") {
		t.Fatal("a model the node cannot run was downloaded")
	}

	waitFor(t, "voice ready", func() bool { return h.loaded("voice") })
	for _, m := range h.eng.Models() {
		if m.Spec.ID == "voice" && (m.Spec.Speech == nil || m.Spec.FilePath("voices") == "") {
			t.Errorf("voice loaded without its description or its voices file: %+v", m.Spec)
		}
	}
	// A stage of the unservable model is declined the same way.
	h.svc.Apply(context.Background(), &tunnelv1.ModelAssignment{Stage: []*typesv1.ModelSpec{flux}})
	waitFor(t, "stage declined", func() bool { return len(h.rep.states("flux")) == 2 })
	if st := h.rep.states("flux"); st[1] != StateDeclined || h.svc.Mgr.Has("flux") {
		t.Fatalf("stage reports = %v", st)
	}
}

// The coordinator says a model is a speech model; this node's catalog
// still lists the id as a plain model (it predates the media fields).
// Loading it would hand a non-GGUF file to llama-server: declined.
func TestMediaAssignmentNeedsTheNodesOwnDescription(t *testing.T) {
	h := newHarness(t, 0, map[string][]byte{"voice": []byte("onnx weights")})
	spec := h.spec("voice")
	spec.Kind = typesv1.ModelKind_MODEL_KIND_SPEECH
	h.svc.Apply(context.Background(), assignMsg(spec))
	waitFor(t, "voice declined", func() bool { return len(h.rep.states("voice")) == 1 })
	p, _ := h.svc.Get("voice")
	if st := h.rep.states("voice"); st[0] != StateDeclined || !strings.Contains(p.Error, "catalog") {
		t.Fatalf("reports = %v, reason %q", st, p.Error)
	}
	if h.svc.Mgr.Has("voice") || h.loaded("voice") {
		t.Fatal("the model was downloaded or loaded")
	}
}
