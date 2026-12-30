package modelops

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"sort"
	"sync/atomic"
	"testing"
	"time"

	"github.com/teraflock/flockd/internal/engine"
	"github.com/teraflock/flockd/internal/memory"
	"github.com/teraflock/flockd/internal/models"
	rt "github.com/teraflock/flockd/internal/runtime"
	typesv1 "github.com/teraflock/proto/gen/go/flock/types/v1"
)

// memHarness serves a catalog whose entries carry min_ram_mb so the
// footprint estimate is controlled by the test, not by file sizes.
func memHarness(t *testing.T, minRAM map[string]int64, tps float64) (*Service, *engine.Engine) {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte("gguf " + filepath.Base(r.URL.Path)))
	}))
	t.Cleanup(srv.Close)
	dir := t.TempDir()
	ids := make([]string, 0, len(minRAM))
	for id := range minRAM {
		ids = append(ids, id)
	}
	sort.Strings(ids)
	cat := "models:\n"
	for _, id := range ids {
		blob := []byte("gguf " + id)
		cat += fmt.Sprintf("  - id: %s\n    sha256: %s\n    artifact_url: %s/%s\n    size_bytes: %d\n    min_ram_mb: %d\n",
			id, shaOf(blob), srv.URL, id, len(blob), minRAM[id])
	}
	catPath := filepath.Join(dir, "catalog.yaml")
	if err := os.WriteFile(catPath, []byte(cat), 0o600); err != nil {
		t.Fatal(err)
	}
	mgr, err := models.NewManager(filepath.Join(dir, "models"), 0, quietLog())
	if err != nil {
		t.Fatal(err)
	}
	eng := engine.New(nil, nil, nil)
	return &Service{
		Mgr: mgr, Eng: eng, Loader: rt.NewMockRuntime(tps),
		Budget: rt.ResourceBudget{MaxConcurrent: 2}, Log: quietLog(), ManifestPath: catPath,
	}, eng
}

func loadedIDs(eng *engine.Engine) []string {
	var out []string
	for _, m := range eng.Models() {
		out = append(out, m.Spec.ID)
	}
	sort.Strings(out)
	return out
}

func TestAdmissionEvictsIdleMeshFirstNeverDefault(t *testing.T) {
	svc, eng := memHarness(t, map[string]int64{
		"def": 1000, "op": 2000, "mesh": 2000, "n": 2000, "p": 3000, "q": 5000,
	}, 0)
	svc.SetMemoryBudgetMB(5000)
	ctx := context.Background()

	if err := svc.Load(ctx, "def"); err != nil { // first loaded = default
		t.Fatal(err)
	}
	if err := svc.Load(ctx, "op"); err != nil {
		t.Fatal(err)
	}
	time.Sleep(5 * time.Millisecond) // op is older than mesh in LRU terms
	if _, err := svc.LoadInstanceOrigin(ctx, "mesh", models.OriginMesh); err != nil {
		t.Fatal(err)
	}
	if m := svc.Memory(); m.UsedMB != 5000 || m.BudgetMB != 5000 || m.Models["mesh"] != 2000 {
		t.Fatalf("memory = %+v", m)
	}

	// n needs 2000: the mesh-placed model goes first even though the
	// operator's is least recently used.
	if err := svc.Load(ctx, "n"); err != nil {
		t.Fatal(err)
	}
	if got := loadedIDs(eng); fmt.Sprint(got) != "[def n op]" {
		t.Fatalf("after n: loaded = %v", got)
	}
	if !svc.Mgr.Has("mesh") {
		t.Fatal("admission unload deleted the artifact; it must stay cached")
	}

	// p needs 3000: two operator models go (LRU order), the default never.
	if err := svc.Load(ctx, "p"); err != nil {
		t.Fatal(err)
	}
	if got := loadedIDs(eng); fmt.Sprint(got) != "[def p]" {
		t.Fatalf("after p: loaded = %v", got)
	}

	// q needs 5000: even with p gone, def (1000) + q exceeds the budget, so
	// p is not unloaded for nothing (flockd#79).
	err := svc.Load(ctx, "q")
	if !errors.Is(err, ErrOverMemory) {
		t.Fatalf("err = %v, want ErrOverMemory", err)
	}
	if got := loadedIDs(eng); fmt.Sprint(got) != "[def p]" {
		t.Fatalf("after q: loaded = %v (nothing may go for a load that cannot fit)", got)
	}
	if !svc.Mgr.Has("q") {
		t.Fatal("over-memory load must leave the artifact on disk (cached)")
	}
	if eng.DefaultModel() != "def" {
		t.Fatalf("default = %q", eng.DefaultModel())
	}
}

func TestAdmissionNeverUnloadsInflight(t *testing.T) {
	svc, eng := memHarness(t, map[string]int64{"def": 1000, "busy": 2000, "n": 2000}, 5)
	svc.SetMemoryBudgetMB(3000)
	ctx := context.Background()
	if err := svc.Load(ctx, "def"); err != nil {
		t.Fatal(err)
	}
	if err := svc.Load(ctx, "busy"); err != nil {
		t.Fatal(err)
	}
	stream, err := eng.Complete(ctx, rt.CompletionRequest{ID: "r", Model: "busy", Kind: rt.KindChat,
		Messages: []rt.Message{{Role: "user", Content: "x"}}, Params: rt.GenerationParams{Seed: 1, MaxTokens: 1000}})
	if err != nil {
		t.Fatal(err)
	}
	if err := svc.Load(ctx, "n"); !errors.Is(err, ErrOverMemory) {
		t.Fatalf("load with the only candidate in flight: %v, want ErrOverMemory", err)
	}
	if _, ok := svc.IdleSince("busy"); ok {
		t.Fatal("busy model reported idle")
	}
	_ = stream.Close()
	if err := svc.Load(ctx, "n"); err != nil {
		t.Fatalf("after the request ended: %v", err)
	}
	if got := loadedIDs(eng); fmt.Sprint(got) != "[def n]" {
		t.Fatalf("loaded = %v", got)
	}
}

func TestNoBudgetMeansNoAdmission(t *testing.T) {
	svc, eng := memHarness(t, map[string]int64{"a": 100000, "b": 100000}, 0)
	for _, id := range []string{"a", "b"} {
		if err := svc.Load(context.Background(), id); err != nil {
			t.Fatal(err)
		}
	}
	if len(eng.Models()) != 2 {
		t.Fatal("unbounded budget should load everything")
	}
}

func TestIdleUnloadSparesDefaultAndReportsCached(t *testing.T) {
	svc, eng := memHarness(t, map[string]int64{"def": 100, "idle": 100}, 0)
	var unloaded []string
	svc.OnUnloaded = func(id string) { unloaded = append(unloaded, id) }
	ctx := context.Background()
	if err := svc.Load(ctx, "def"); err != nil {
		t.Fatal(err)
	}
	if _, err := svc.LoadInstanceOrigin(ctx, "idle", models.OriginMesh); err != nil {
		t.Fatal(err)
	}
	if got := svc.UnloadIdle(ctx); len(got) != 0 {
		t.Fatalf("idle unload off (0) unloaded %v", got)
	}
	svc.SetIdleUnload(30 * time.Millisecond)
	if got := svc.UnloadIdle(ctx); len(got) != 0 {
		t.Fatalf("freshly loaded model unloaded: %v", got)
	}
	since, ok := svc.IdleSince("idle")
	if !ok || since.IsZero() {
		t.Fatal("idle_since missing for an idle model")
	}
	time.Sleep(60 * time.Millisecond)
	if got := svc.UnloadIdle(ctx); fmt.Sprint(got) != "[idle]" {
		t.Fatalf("UnloadIdle = %v", got)
	}
	if got := loadedIDs(eng); fmt.Sprint(got) != "[def]" {
		t.Fatalf("loaded = %v (default is exempt)", got)
	}
	if fmt.Sprint(unloaded) != "[idle]" {
		t.Fatalf("OnUnloaded = %v", unloaded)
	}
	if !svc.Mgr.Has("idle") {
		t.Fatal("idle unload removed the artifact")
	}
	// A request keeps the default fresh; the loop is what the daemon runs.
	old := housekeepInterval
	housekeepInterval = 10 * time.Millisecond
	t.Cleanup(func() { housekeepInterval = old })
	if err := svc.Load(ctx, "idle"); err != nil {
		t.Fatal(err)
	}
	lctx, cancel := context.WithCancel(ctx)
	defer cancel()
	go svc.RunHousekeeping(lctx)
	deadline := time.Now().Add(2 * time.Second)
	for len(eng.Models()) != 1 && time.Now().Before(deadline) {
		time.Sleep(5 * time.Millisecond)
	}
	if got := loadedIDs(eng); fmt.Sprint(got) != "[def]" {
		t.Fatalf("housekeeping loop: loaded = %v", got)
	}
}

func TestMeasureReplacesEstimate(t *testing.T) {
	svc, _ := memHarness(t, map[string]int64{"a": 4000}, 0)
	if err := svc.Load(context.Background(), "a"); err != nil {
		t.Fatal(err)
	}
	if m := svc.Memory(); m.Models["a"] != 4000 {
		t.Fatalf("before measure: %+v", m)
	}
	svc.Measure(context.Background()) // mock runtime reports 512 MB
	if m := svc.Memory(); m.Models["a"] != 512 || m.UsedMB != 512 {
		t.Fatalf("after measure: %+v", m)
	}
}

func TestIdleUnloadSkipsBusyModel(t *testing.T) {
	svc, eng := memHarness(t, map[string]int64{"def": 100, "busy": 100}, 5)
	ctx := context.Background()
	for _, id := range []string{"def", "busy"} {
		if err := svc.Load(ctx, id); err != nil {
			t.Fatal(err)
		}
	}
	svc.SetIdleUnload(time.Nanosecond)
	stream, err := eng.Complete(ctx, rt.CompletionRequest{ID: "r", Model: "busy", Kind: rt.KindChat,
		Messages: []rt.Message{{Role: "user", Content: "x"}}, Params: rt.GenerationParams{Seed: 1, MaxTokens: 1000}})
	if err != nil {
		t.Fatal(err)
	}
	time.Sleep(2 * time.Millisecond)
	if got := svc.UnloadIdle(ctx); len(got) != 0 {
		t.Fatalf("idle unload took a model with a request in flight: %v", got)
	}
	if got := loadedIDs(eng); fmt.Sprint(got) != "[busy def]" {
		t.Fatalf("loaded = %v", got)
	}
	_ = stream.Close()
	time.Sleep(2 * time.Millisecond)
	if got := svc.UnloadIdle(ctx); fmt.Sprint(got) != "[busy]" {
		t.Fatalf("after the request: UnloadIdle = %v", got)
	}
}

func TestAdmissionOrderUsesStoreOrigin(t *testing.T) {
	svc, eng := memHarness(t, map[string]int64{"def": 1000, "op": 2000, "mesh": 2000, "n": 2000}, 0)
	svc.SetMemoryBudgetMB(5000)
	ctx := context.Background()
	if err := svc.Load(ctx, "def"); err != nil {
		t.Fatal(err)
	}
	// The operator installs op; the coordinator later re-sends it (a load
	// with mesh origin of a model the store already marks operator).
	if err := svc.Load(ctx, "op"); err != nil {
		t.Fatal(err)
	}
	if err := svc.Unload(ctx, "op"); err != nil {
		t.Fatal(err)
	}
	if _, err := svc.LoadInstanceOrigin(ctx, "op", models.OriginMesh); err != nil {
		t.Fatal(err)
	}
	time.Sleep(5 * time.Millisecond) // op is the LRU-older of the two
	if _, err := svc.LoadInstanceOrigin(ctx, "mesh", models.OriginMesh); err != nil {
		t.Fatal(err)
	}
	if svc.Mgr.Origin("op") != models.OriginOperator || svc.Mgr.Origin("mesh") != models.OriginMesh {
		t.Fatalf("store origins: op=%s mesh=%s", svc.Mgr.Origin("op"), svc.Mgr.Origin("mesh"))
	}
	// n needs 2000: the genuinely mesh-placed model must go, not the
	// operator's own just because a re-send loaded it.
	if err := svc.Load(ctx, "n"); err != nil {
		t.Fatal(err)
	}
	if got := loadedIDs(eng); fmt.Sprint(got) != "[def n op]" {
		t.Fatalf("loaded = %v, want the operator's model kept", got)
	}
}

func TestRemoveUnloadsWithoutCachedReport(t *testing.T) {
	svc, eng := memHarness(t, map[string]int64{"def": 100, "gone": 100}, 0)
	var unloaded []string
	svc.OnUnloaded = func(id string) { unloaded = append(unloaded, id) }
	ctx := context.Background()
	for _, id := range []string{"def", "gone"} {
		if err := svc.Load(ctx, id); err != nil {
			t.Fatal(err)
		}
	}
	if err := svc.Remove(ctx, "gone"); err != nil {
		t.Fatal(err)
	}
	if got := loadedIDs(eng); fmt.Sprint(got) != "[def]" {
		t.Fatalf("loaded = %v", got)
	}
	if svc.Mgr.Has("gone") {
		t.Fatal("removed model still on disk")
	}
	if len(unloaded) != 0 {
		t.Fatalf("Remove reported %v as unloaded (would be `cached` to the coordinator)", unloaded)
	}
	// Not loaded is fine; not cached is the store's error.
	if err := svc.Remove(ctx, "gone"); err == nil {
		t.Fatal("second Remove succeeded")
	}
}

// gateLoader blocks Load until released, so a test can observe the window
// between the store handing out a path and the engine registering.
type gateLoader struct {
	Loader
	entered chan struct{}
	release chan struct{}
}

func (g *gateLoader) Load(ctx context.Context, m rt.ModelSpec, res rt.ResourceBudget) (rt.Instance, error) {
	g.entered <- struct{}{}
	<-g.release
	return g.Loader.Load(ctx, m, res)
}

func TestLoadingIsVisibleWhileTheRuntimeStarts(t *testing.T) {
	svc, _ := memHarness(t, map[string]int64{"slow": 100}, 0)
	gate := &gateLoader{Loader: svc.Loader, entered: make(chan struct{}, 1), release: make(chan struct{})}
	svc.Loader = gate
	if svc.Loading("slow") {
		t.Fatal("loading before any load")
	}
	done := make(chan error, 1)
	go func() { done <- svc.Load(context.Background(), "slow") }()
	<-gate.entered
	if !svc.Loading("slow") {
		t.Fatal("Loading false while the runtime starts (retention could evict the file)")
	}
	close(gate.release)
	if err := <-done; err != nil {
		t.Fatal(err)
	}
	if svc.Loading("slow") {
		t.Fatal("Loading true after the load finished")
	}
}

// The operator's default model loads even when its estimate does not fit
// the budget: refusing would exit the daemon at startup and leave launchd
// or systemd restarting it forever. Anything else still gets ErrOverMemory.
func TestDefaultModelLoadsPastBudget(t *testing.T) {
	svc, eng := memHarness(t, map[string]int64{"big": 4000, "other": 4000}, 5)
	svc.SetMemoryBudgetMB(3000)
	ctx := context.Background()
	// First load becomes the default (nothing else is loaded yet).
	if err := svc.Load(ctx, "big"); err != nil {
		t.Fatalf("default model refused: %v", err)
	}
	if eng.DefaultModel() != "big" {
		t.Fatalf("default = %q", eng.DefaultModel())
	}
	if got := loadedIDs(eng); fmt.Sprint(got) != "[big]" {
		t.Fatalf("loaded = %v", got)
	}
	if err := svc.Load(ctx, "other"); !errors.Is(err, ErrOverMemory) {
		t.Fatalf("non-default over budget: %v, want ErrOverMemory", err)
	}
}

// On a discrete NVIDIA GPU the nvidia-smi sample, not the host footprint
// or the sum of estimates, is what admission charges; loads newer than
// the sample add their estimate until the next tick.
func TestDiscreteAdmissionUsesVRAMSample(t *testing.T) {
	svc, eng := memHarness(t, map[string]int64{"a": 4000, "b": 4000}, 0)
	svc.Hardware = &typesv1.CapabilityProfile{RamTotalMb: 32768, Gpus: []*typesv1.GpuInfo{{Vendor: "nvidia", VramMb: 24576}}}
	svc.SetMemoryBudgetMB(10000)
	vram := int64(9000)
	svc.VRAM = memory.NewVRAMSampler(svc.Hardware, quietLog())
	svc.VRAM.Query = func(context.Context) (int64, error) { return vram, nil }

	if err := svc.Load(context.Background(), "a"); err != nil { // default: never evicted
		t.Fatal(err)
	}
	if m := svc.Memory(); m.UsedMB != 4000 || m.VRAMMeasured {
		t.Fatalf("before any sample: %+v", m)
	}
	svc.Measure(context.Background())
	m := svc.Memory()
	if m.UsedMB != 9000 || !m.VRAMMeasured || m.VRAMMB != 9000 {
		t.Fatalf("after sample: %+v", m)
	}
	if m.HostMB != 512 { // the mock runtime's host footprint, not VRAM
		t.Fatalf("host footprint = %d, want the measured 512", m.HostMB)
	}
	// 9000 measured + 4000 estimate > 10000: over budget, nothing idle to
	// unload (a is the default).
	if err := svc.Load(context.Background(), "b"); !errors.Is(err, ErrOverMemory) {
		t.Fatalf("load b with 9000 MB of VRAM in use: %v", err)
	}
	// The card frees up: the next tick admits b, charged at its estimate
	// on top of the sample until the card is read again.
	vram = 2000
	svc.Measure(context.Background())
	if err := svc.Load(context.Background(), "b"); err != nil {
		t.Fatal(err)
	}
	if got := loadedIDs(eng); fmt.Sprint(got) != "[a b]" {
		t.Fatalf("loaded = %v", got)
	}
	if m := svc.Memory(); m.UsedMB != 6000 {
		t.Fatalf("after loading b: used = %d, want 2000 sample + 4000 estimate", m.UsedMB)
	}
}

// cardHarness is a node with a discrete GPU whose card really holds actual
// MB for each loaded model, plus other (another program's). The default
// model is "def".
func cardHarness(t *testing.T, estimate, actual map[string]int64, budget int64, other *int64) (*Service, *engine.Engine) {
	t.Helper()
	svc, eng := memHarness(t, estimate, 0)
	svc.Hardware = &typesv1.CapabilityProfile{RamTotalMb: 32768, Gpus: []*typesv1.GpuInfo{{Vendor: "nvidia", VramMb: 24576}}}
	svc.SetMemoryBudgetMB(budget)
	svc.VRAM = memory.NewVRAMSampler(svc.Hardware, quietLog())
	svc.VRAM.Query = func(context.Context) (int64, error) {
		used := *other
		for _, m := range eng.Models() {
			used += actual[m.Spec.ID]
		}
		return used, nil
	}
	return svc, eng
}

func loadAll(t *testing.T, svc *Service, ids ...string) {
	t.Helper()
	for _, id := range ids {
		if _, err := svc.LoadInstanceOrigin(context.Background(), id, models.OriginMesh); err != nil {
			t.Fatalf("load %s: %v", id, err)
		}
		time.Sleep(2 * time.Millisecond) // a clear least-recently-used order
	}
}

// The card is read once per tick, so an unload did not lower the figure
// admission went by: it unloaded every idle model, one after another, and
// then refused the load anyway (flockd#79).
func TestDiscreteAdmissionUnloadsOnlyWhatItNeeds(t *testing.T) {
	mb := map[string]int64{"def": 4000, "old": 3000, "mid": 2000, "embed": 1000, "new": 4000}
	var other int64
	svc, eng := cardHarness(t, mb, mb, 11000, &other)
	loadAll(t, svc, "def", "old", "mid", "embed")
	svc.Measure(context.Background()) // the tick: 10000 MB on the card
	if err := svc.Load(context.Background(), "new"); err != nil {
		t.Fatalf("load with an idle model of 3000 MB to give up: %v", err)
	}
	if got := loadedIDs(eng); fmt.Sprint(got) != "[def embed mid new]" {
		t.Fatalf("loaded = %v; only the least recently used model had to go", got)
	}
}

// Memory that was freed since the tick (a model evicted a moment ago,
// another program that ended) is there to use: nothing has to go for it.
func TestDiscreteAdmissionSeesMemoryFreedSinceTheTick(t *testing.T) {
	mb := map[string]int64{"def": 4000, "embed": 1000, "new": 4000}
	other := int64(5000)
	svc, eng := cardHarness(t, mb, mb, 11000, &other)
	loadAll(t, svc, "def", "embed")
	svc.Measure(context.Background())
	other = 0
	if err := svc.Load(context.Background(), "new"); err != nil {
		t.Fatal(err)
	}
	if got := loadedIDs(eng); fmt.Sprint(got) != "[def embed new]" {
		t.Fatalf("loaded = %v; there was room without unloading anything", got)
	}
}

// A load that would not fit with every idle model gone leaves them alone.
func TestDiscreteAdmissionUnloadsNothingForALoadThatCannotFit(t *testing.T) {
	mb := map[string]int64{"def": 4000, "a": 2000, "b": 1000, "huge": 8000}
	var other int64
	svc, eng := cardHarness(t, mb, mb, 11000, &other)
	loadAll(t, svc, "def", "a", "b")
	svc.Measure(context.Background())
	if err := svc.Load(context.Background(), "huge"); !errors.Is(err, ErrOverMemory) {
		t.Fatalf("err = %v, want ErrOverMemory", err)
	}
	if got := loadedIDs(eng); fmt.Sprint(got) != "[a b def]" {
		t.Fatalf("loaded = %v; nothing may go for a load that cannot fit", got)
	}
}

// The same when it is another program that fills the card.
func TestDiscreteAdmissionUnloadsNothingWhenAnotherProgramHasTheCard(t *testing.T) {
	mb := map[string]int64{"def": 2000, "a": 1000, "new": 3000}
	other := int64(6500)
	svc, eng := cardHarness(t, mb, mb, 11000, &other)
	loadAll(t, svc, "def", "a")
	svc.Measure(context.Background())
	if err := svc.Load(context.Background(), "new"); !errors.Is(err, ErrOverMemory) {
		t.Fatalf("err = %v, want ErrOverMemory", err)
	}
	if got := loadedIDs(eng); fmt.Sprint(got) != "[a def]" {
		t.Fatalf("loaded = %v; nothing may go for a load that cannot fit", got)
	}
}

// What a model is charged is an estimate, and the card has the last word.
// Here the default is charged more than it holds, so the models that
// stay seem to leave no room; the card says there is, once "a" is gone.
func TestDiscreteAdmissionTriesALoadTheCardHasRoomFor(t *testing.T) {
	estimate := map[string]int64{"def": 6000, "a": 3000, "new": 6000}
	actual := map[string]int64{"def": 4000, "a": 3000, "new": 6000}
	var other int64
	svc, eng := cardHarness(t, estimate, actual, 11000, &other)
	loadAll(t, svc, "def", "a")
	if err := svc.Load(context.Background(), "new"); err != nil {
		t.Fatal(err)
	}
	if got := loadedIDs(eng); fmt.Sprint(got) != "[def new]" {
		t.Fatalf("loaded = %v", got)
	}
}

// The operator's default loads over budget, and still gets all the room
// the idle models can give.
func TestDiscreteDefaultStillGetsAllTheRoom(t *testing.T) {
	mb := map[string]int64{"stand-in": 2000, "a": 2000, "big": 12000}
	var other int64
	svc, eng := cardHarness(t, mb, mb, 11000, &other)
	loadAll(t, svc, "stand-in", "a")
	svc.Measure(context.Background())
	if _, err := svc.LoadDefault(context.Background(), "big"); err != nil {
		t.Fatalf("default model refused: %v", err)
	}
	if got := loadedIDs(eng); fmt.Sprint(got) != "[big]" {
		t.Fatalf("loaded = %v; the default is over budget, every idle model makes room", got)
	}
}

// swingFootprint is an instance whose measured footprint is whatever the
// test last stored: a model whose mmap'd weights are resident while it
// answers and gone from the process's resident size once it idles.
type swingFootprint struct {
	rt.Instance
	mb *atomic.Int64
}

func (i swingFootprint) Health(ctx context.Context) (rt.Stats, error) {
	st, err := i.Instance.Health(ctx)
	st.MemUsedMB = i.mb.Load()
	return st, err
}

type swingRuntime struct {
	rt.Runtime
	mb *atomic.Int64
}

func (r swingRuntime) Load(ctx context.Context, m rt.ModelSpec, res rt.ResourceBudget) (rt.Instance, error) {
	inst, err := r.Runtime.Load(ctx, m, res)
	if err != nil {
		return nil, err
	}
	return swingFootprint{inst, r.mb}, nil
}

// A model is charged the highest footprint measured for its load, not the
// latest. On 2026-12-28 an M3 Max with a 48 GB budget measured two idle
// 35B models at 1.5 and 2.4 GB (their mmap'd weights had left the resident
// size), admitted a third model beside them, and then timed out on every
// request once all three were asked to answer.
func TestAdmissionChargesThePeakFootprint(t *testing.T) {
	ctx := context.Background()
	svc, eng := memHarness(t, map[string]int64{"big": 30000, "other": 24000}, 0)
	var mb atomic.Int64
	svc.Loader = swingRuntime{svc.Loader.(rt.Runtime), &mb}
	svc.SetMemoryBudgetMB(48000)

	if err := svc.Load(ctx, "big"); err != nil { // the default: never evicted
		t.Fatal(err)
	}
	mb.Store(21000) // answering: the weights are resident
	svc.Measure(ctx)
	if got := svc.Memory().Models["big"]; got != 21000 {
		t.Fatalf("while answering: charged %d MB, want the measured 21000", got)
	}
	mb.Store(1500) // idle: the kernel dropped the mapped pages
	svc.Measure(ctx)
	m := svc.Memory()
	if m.Models["big"] != 21000 || m.UsedMB != 21000 {
		t.Fatalf("idle at 1500 MB: charged %d MB, %d used; want the peak 21000", m.Models["big"], m.UsedMB)
	}
	if m.HostMB != 1500 {
		t.Errorf("host footprint = %d MB, want the latest sample 1500", m.HostMB)
	}

	// 21000 + 24000 fits in 48000; a second copy of that would not.
	if err := svc.Load(ctx, "other"); err != nil {
		t.Fatalf("load other beside a model charged 21000 of 48000 MB: %v", err)
	}
	mb.Store(24000)
	svc.Measure(ctx)
	mb.Store(1500)
	svc.Measure(ctx)
	if used := svc.Memory().UsedMB; used != 48000 {
		t.Fatalf("two idle models with peaks of 24000 MB each: %d MB used, want 48000", used)
	}
	if got := fmt.Sprint(loadedIDs(eng)); got != "[big other]" {
		t.Fatalf("loaded = %s", got)
	}
}

// A reload starts from the estimate again: the peak belongs to the load
// that measured it.
func TestPeakFootprintDoesNotOutliveTheLoad(t *testing.T) {
	ctx := context.Background()
	svc, _ := memHarness(t, map[string]int64{"def": 100, "a": 4000}, 0)
	var mb atomic.Int64
	svc.Loader = swingRuntime{svc.Loader.(rt.Runtime), &mb}
	for _, id := range []string{"def", "a"} {
		if err := svc.Load(ctx, id); err != nil {
			t.Fatal(err)
		}
	}
	mb.Store(9000)
	svc.Measure(ctx)
	if got := svc.Memory().Models["a"]; got != 9000 {
		t.Fatalf("charged %d MB, want 9000", got)
	}
	if err := svc.Unload(ctx, "a"); err != nil {
		t.Fatal(err)
	}
	if err := svc.Load(ctx, "a"); err != nil {
		t.Fatal(err)
	}
	if got := svc.Memory().Models["a"]; got != 4000 {
		t.Fatalf("after a reload: charged %d MB, want the estimate 4000", got)
	}
}
