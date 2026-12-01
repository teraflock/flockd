package modelops

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"github.com/teraflock/flockd/internal/engine"
	"github.com/teraflock/flockd/internal/models"
	rt "github.com/teraflock/flockd/internal/runtime"
	typesv1 "github.com/teraflock/proto/gen/go/flock/types/v1"
)

// recordingRuntime is a runtime family that remembers what it was asked
// to load.
type recordingRuntime struct {
	*rt.MockRuntime
	mu    sync.Mutex
	specs []rt.ModelSpec
	res   []rt.ResourceBudget
}

func (r *recordingRuntime) Load(ctx context.Context, m rt.ModelSpec, res rt.ResourceBudget) (rt.Instance, error) {
	r.mu.Lock()
	r.specs, r.res = append(r.specs, m), append(r.res, res)
	r.mu.Unlock()
	return r.MockRuntime.Load(ctx, m, res)
}

func (r *recordingRuntime) loads() int {
	r.mu.Lock()
	defer r.mu.Unlock()
	return len(r.specs)
}

// mediaHarness serves a catalog with a chat model, a speech model and an
// image model (and entries that cannot be served), on a node that runs
// llama.cpp and a "fake" media family.
func mediaHarness(t *testing.T) (*Service, *engine.Engine, *recordingRuntime) {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte("file " + filepath.Base(r.URL.Path)))
	}))
	t.Cleanup(srv.Close)
	file := func(name string) string {
		blob := []byte("file " + name)
		return fmt.Sprintf("url: %s/%s, sha256: %s, size_bytes: %d", srv.URL, name, shaOf(blob), len(blob))
	}
	artifact := func(name string) string {
		blob := []byte("file " + name)
		return fmt.Sprintf("    sha256: %s\n    artifact_url: %s/%s\n    size_bytes: %d\n", shaOf(blob), srv.URL, name, len(blob))
	}
	cat := "models:\n" +
		"  - id: chat\n" + artifact("chat") + "    min_ram_mb: 3000\n" +
		"  - id: voice\n    kind: speech\n    runtime: fake\n" + artifact("kokoro-v1.0.onnx") +
		"    min_ram_mb: 600\n    min_vram_mb: 500\n    context_length: 0\n" +
		"    speech: {voices: [af_heart, am_adam], formats: [wav, pcm], sample_rate: 24000}\n" +
		"    files:\n      - {role: voices, " + file("voices-v1.0.bin") + "}\n" +
		"  - id: flux\n    kind: image\n    runtime: fake\n" + artifact("flux1-schnell.safetensors") +
		"    min_ram_mb: 9000\n    min_vram_mb: 8000\n" +
		"    image: {sizes: [\"512x512\", \"1024x1024\"], default_size: \"1024x1024\", steps: 4, guidance: 1.0, formats: [png, jpeg]}\n" +
		"    files:\n      - {role: vae, " + file("ae.safetensors") + "}\n      - {role: text_encoder, " + file("clip_l.safetensors") + "}\n" +
		"  - id: elsewhere\n    kind: image\n    runtime: nowhere\n" + artifact("elsewhere.safetensors") +
		"    image: {sizes: [\"512x512\"], default_size: \"512x512\", steps: 4, formats: [png]}\n" +
		"  - id: future\n    kind: video\n" + artifact("future.bin") +
		"  - id: undeclared\n    kind: speech\n    runtime: fake\n" + artifact("undeclared.onnx") +
		"    speech: {voices: [a], formats: [wav], sample_rate: 24000}\n"

	dir := t.TempDir()
	catPath := filepath.Join(dir, "catalog.yaml")
	if err := os.WriteFile(catPath, []byte(cat), 0o600); err != nil {
		t.Fatal(err)
	}
	mgr, err := models.NewManager(filepath.Join(dir, "models"), 0, quietLog())
	if err != nil {
		t.Fatal(err)
	}
	fake := &recordingRuntime{MockRuntime: rt.NewMockRuntime(0)}
	reg := rt.NewRegistry()
	reg.Register(rt.FamilyLlamaCpp, rt.NewMockRuntime(0))
	reg.Register("fake", fake)
	eng := engine.New(nil, nil, nil)
	return &Service{
		Mgr: mgr, Eng: eng, Loader: reg,
		Budget: rt.ResourceBudget{MaxConcurrent: 8}, Log: quietLog(), ManifestPath: catPath,
	}, eng, fake
}

// A speech model is loaded by its family's adapter with everything the
// catalog says about it: what it offers, its main file under the upstream
// name, its files by role. It is charged the footprint the catalog
// declares, runs one request at a time and has no context.
func TestMediaModelLoadsWithItsFamilyAndDeclaredFootprint(t *testing.T) {
	svc, eng, fake := mediaHarness(t)
	svc.SetMemoryBudgetMB(20000)
	ctx := context.Background()
	if err := svc.Load(ctx, "voice"); err != nil {
		t.Fatal(err)
	}
	if fake.loads() != 1 {
		t.Fatalf("the fake family loaded %d models, want 1", fake.loads())
	}
	spec, res := fake.specs[0], fake.res[0]
	if spec.ID != "voice" || spec.Runtime != "fake" || spec.Speech == nil || spec.Image != nil ||
		strings.Join(spec.Speech.Voices, ",") != "af_heart,am_adam" || spec.Speech.SampleRate != 24000 {
		t.Fatalf("spec handed to the family: %+v (speech %+v)", spec, spec.Speech)
	}
	if filepath.Base(spec.Path) != "kokoro-v1.0.onnx" {
		t.Errorf("main artifact %s, want its upstream name", spec.Path)
	}
	voices := spec.FilePath("voices")
	if filepath.Base(voices) != "voices-v1.0.bin" || filepath.Dir(voices) != filepath.Dir(spec.Path) {
		t.Errorf("voices file %q, want it beside the main artifact", voices)
	}
	if _, err := os.Stat(voices); err != nil {
		t.Errorf("voices file is not on disk: %v", err)
	}
	if res.Slots != 1 || res.ContextTokens != 0 {
		t.Errorf("budget handed to the family: slots %d, context %d; want 1 and none", res.Slots, res.ContextTokens)
	}

	// 600: the larger of min_ram_mb and min_vram_mb, on a node that is
	// not a discrete-GPU one. The 21-byte file plays no part.
	if m := svc.Memory(); m.Models["voice"] != 600 || m.UsedMB != 600 {
		t.Errorf("memory = %+v, want the declared 600 MB", m)
	}
	if l := svc.Layouts()["voice"]; l.Slots != 1 || l.CtxPerSlot != 0 || l.Stale {
		t.Errorf("layout %+v", l)
	}
	for _, m := range eng.Models() {
		if m.Spec.ID == "voice" && m.Slots() != 1 {
			t.Errorf("engine runs %d requests at once on a media model, want 1", m.Slots())
		}
	}
	// A media model is never the node's default.
	if eng.DefaultModel() != "" {
		t.Errorf("default model = %q", eng.DefaultModel())
	}
}

// On a discrete GPU the budget is VRAM, so the declared VRAM is charged.
func TestMediaFootprintOnADiscreteGPU(t *testing.T) {
	svc, _, _ := mediaHarness(t)
	svc.Hardware = &typesv1.CapabilityProfile{RamTotalMb: 64000, Gpus: []*typesv1.GpuInfo{{Vendor: "nvidia", VramMb: 24000}}}
	if err := svc.Load(context.Background(), "flux"); err != nil {
		t.Fatal(err)
	}
	if got := svc.Memory().Models["flux"]; got != 8000 {
		t.Errorf("charged %d MB, want the declared 8000 MB of VRAM", got)
	}
}

// A model that does not fit is refused by admission from the declared
// figure, with its files kept; idle models make room for one that fits.
func TestMediaAdmission(t *testing.T) {
	svc, eng, _ := mediaHarness(t)
	svc.SetMemoryBudgetMB(5000)
	ctx := context.Background()
	if err := svc.Load(ctx, "flux"); !errors.Is(err, ErrOverMemory) {
		t.Fatalf("a 9000 MB model in a 5000 MB budget: err = %v, want ErrOverMemory", err)
	}
	if !svc.Mgr.Has("flux") {
		t.Error("the model's files were not kept after admission refused the load")
	}

	svc.SetMemoryBudgetMB(9500)
	if err := svc.Load(ctx, "voice"); err != nil { // 600
		t.Fatal(err)
	}
	if err := svc.Load(ctx, "flux"); err != nil { // 9000: voice must go
		t.Fatal(err)
	}
	if got := fmt.Sprint(loadedIDs(eng)); got != "[flux]" {
		t.Errorf("loaded = %s, want the idle speech model unloaded for the image model", got)
	}
}

// A media model with no declared footprint is charged its files, never
// nothing.
func TestMediaModelWithoutADeclaredFootprint(t *testing.T) {
	svc, _, _ := mediaHarness(t)
	if err := svc.Load(context.Background(), "undeclared"); err != nil {
		t.Fatal(err)
	}
	if got := svc.Memory().Models["undeclared"]; got != 1 {
		t.Errorf("charged %d MB, want the 1 MB floor of a tiny undeclared model", got)
	}
}

// Changing the slot and context limits restarts chat models to apply
// them; a media model's layout does not depend on them, so it is left
// running.
func TestPlanLimitsDoNotReloadMediaModels(t *testing.T) {
	svc, _, fake := mediaHarness(t)
	ctx := context.Background()
	for _, id := range []string{"chat", "voice"} {
		if err := svc.Load(ctx, id); err != nil {
			t.Fatal(err)
		}
	}
	svc.SetPlanLimits(PlanLimits{MaxConcurrent: 4, MaxContext: 4096, MinContext: 1024})
	layouts := svc.Layouts()
	if !layouts["chat"].Stale || layouts["voice"].Stale {
		t.Fatalf("stale: chat %v, voice %v; want only the chat model", layouts["chat"].Stale, layouts["voice"].Stale)
	}
	reloaded, _ := svc.ReloadStale(ctx)
	if fmt.Sprint(reloaded) != "[chat]" || fake.loads() != 1 {
		t.Errorf("reloaded %v, media family loads %d; want only chat reloaded", reloaded, fake.loads())
	}
}

// What this node cannot serve is refused before anything is downloaded:
// a family it does not run, and an entry of a kind this daemon does not
// know.
func TestUnservableMediaModelsAreRefusedBeforeDownload(t *testing.T) {
	svc, _, _ := mediaHarness(t)
	ctx := context.Background()
	err := svc.Load(ctx, "elsewhere")
	if !errors.Is(err, rt.ErrNoRuntimeFamily) || !strings.Contains(err.Error(), `"nowhere"`) {
		t.Errorf("a family this node does not have: err = %v", err)
	}
	err = svc.Load(ctx, "future")
	if !errors.Is(err, models.ErrUnusableEntry) || !strings.Contains(err.Error(), "video") {
		t.Errorf("a kind this daemon does not know: err = %v", err)
	}
	for _, id := range []string{"elsewhere", "future"} {
		if svc.Mgr.Has(id) {
			t.Errorf("%s was downloaded", id)
		}
	}
}
