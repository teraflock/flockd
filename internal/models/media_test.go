package models

import (
	"bytes"
	"context"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	typesv1 "github.com/teraflock/proto/gen/go/flock/types/v1"
)

// The catalog as the models repo emits it for the two media kinds (proto
// design note 2026-11-30-media-output), next to an entry from before the
// fields existed.
const mediaCatalogYAML = `
models:
  - id: llama-3.2-3b-instruct-q4_k_m
    sha256: aaaa
    artifact_url: https://example.test/llama.gguf
  - id: kokoro-82m-fp32
    quant: FP32
    kind: speech
    sha256: bbbb
    artifact_url: https://example.test/kokoro/kokoro-v1.0.onnx
    size_bytes: 1000
    min_ram_mb: 600
    min_vram_mb: 500
    speech:
      voices: [af_heart, af_bella, am_adam]
      formats: [wav, pcm]
      sample_rate: 24000
      price_per_mchar: 0.65   # USD, fractional: the daemon does not bill and must not trip on it
    files:
      - {role: voices, url: "https://example.test/kokoro/voices-v1.0.bin", sha256: cccc, size_bytes: 200}
  - id: flux.1-schnell-q4_0
    quant: Q4_0
    kind: image
    runtime: sdcpp
    sha256: dddd
    artifact_url: https://example.test/flux/flux1-schnell-q4_0.gguf
    size_bytes: 5000
    min_ram_mb: 9000
    min_vram_mb: 8000
    image:
      sizes: ["512x512", "1024x1024"]
      default_size: "1024x1024"
      steps: 4
      guidance: 1.0
      distilled_guidance: 3.5
      formats: [png, jpeg]
      price_per_megapixel: 0.0035
    files:
      - {role: vae, url: "https://example.test/flux/ae.safetensors", sha256: eeee, size_bytes: 300}
      - {role: clip_l, url: "https://example.test/flux/clip_l.safetensors", sha256: ffff, size_bytes: 400}
`

func mediaCatalog(t *testing.T) *Catalog {
	t.Helper()
	cat, err := ParseCatalog([]byte(mediaCatalogYAML))
	if err != nil {
		t.Fatal(err)
	}
	return cat
}

func TestCatalogMediaFields(t *testing.T) {
	cat := mediaCatalog(t)
	chat, _ := cat.Find("llama-3.2-3b-instruct-q4_k_m")
	voice, _ := cat.Find("kokoro-82m-fp32")
	img, _ := cat.Find("flux.1-schnell-q4_0")

	if chat.ServedKind() != KindChat || chat.RuntimeFamily() != "llamacpp" || chat.Media() || chat.Usable() != nil {
		t.Errorf("an entry from before the fields: kind %q runtime %q usable %v", chat.ServedKind(), chat.RuntimeFamily(), chat.Usable())
	}
	if voice.ServedKind() != KindSpeech || voice.RuntimeFamily() != "llamacpp" || !voice.Media() || voice.Usable() != nil {
		t.Errorf("speech entry (no runtime named: llama.cpp serves it): kind %q runtime %q usable %v", voice.ServedKind(), voice.RuntimeFamily(), voice.Usable())
	}
	sm := voice.SpeechModel()
	if sm == nil || strings.Join(sm.Voices, ",") != "af_heart,af_bella,am_adam" || strings.Join(sm.Formats, ",") != "wav,pcm" || sm.SampleRate != 24000 {
		t.Errorf("speech model %+v", sm)
	}
	if voice.ImageModel() != nil || chat.SpeechModel() != nil {
		t.Error("a model has the description of a kind it is not")
	}
	im := img.ImageModel()
	if im == nil || strings.Join(im.Sizes, ",") != "512x512,1024x1024" || im.DefaultSize != "1024x1024" || im.Steps != 4 || im.Guidance != 1 || im.DistilledGuidance != 3.5 || strings.Join(im.Formats, ",") != "png,jpeg" {
		t.Errorf("image model %+v", im)
	}

	// The wire spec carries the kind, the family and the files by role.
	spec := img.Spec()
	if spec.GetKind() != typesv1.ModelKind_MODEL_KIND_IMAGE || spec.GetRuntime() != "sdcpp" || len(spec.GetFiles()) != 2 {
		t.Fatalf("spec kind %v runtime %q files %d", spec.GetKind(), spec.GetRuntime(), len(spec.GetFiles()))
	}
	if f := spec.GetFiles()[1]; f.GetRole() != "clip_l" || f.GetUrl() != "https://example.test/flux/clip_l.safetensors" || f.GetSha256() != "ffff" || f.GetSizeBytes() != 400 {
		t.Errorf("file %+v", f)
	}
	if chat.Spec().GetKind() != typesv1.ModelKind_MODEL_KIND_CHAT || chat.Spec().GetRuntime() != "" {
		t.Errorf("chat spec kind %v runtime %q", chat.Spec().GetKind(), chat.Spec().GetRuntime())
	}
	if k := (CatalogModel{ID: "e", Embeddings: true}).Spec().GetKind(); k != typesv1.ModelKind_MODEL_KIND_EMBEDDING {
		t.Errorf("an embeddings entry without kind: %v", k)
	}
	if k := (CatalogModel{ID: "d", Decision: true}).Spec().GetKind(); k != typesv1.ModelKind_MODEL_KIND_DECISION {
		t.Errorf("a decision entry without kind: %v", k)
	}
}

// An entry the daemon cannot serve as written stays in the catalog (one
// too-new entry must not cost the node every other model) and says why
// when asked.
func TestCatalogEntryUsable(t *testing.T) {
	cat := mediaCatalog(t)
	voice, _ := cat.Find("kokoro-82m-fp32")
	img, _ := cat.Find("flux.1-schnell-q4_0")
	edit := func(m CatalogModel, f func(*CatalogModel)) CatalogModel {
		if m.Speech != nil {
			s := *m.Speech
			m.Speech = &s
		}
		if m.Image != nil {
			im := *m.Image
			m.Image = &im
		}
		m.Files = append([]CatalogFile(nil), m.Files...)
		f(&m)
		return m
	}
	for name, tc := range map[string]struct {
		m    CatalogModel
		want string
	}{
		"a kind from a newer catalog":  {CatalogModel{ID: "v", SHA256: "x", Kind: "video"}, `"video" is not known`},
		"speech without its block":     {edit(voice, func(m *CatalogModel) { m.Speech = nil }), "speech block"},
		"speech block on a chat model": {edit(voice, func(m *CatalogModel) { m.Kind = "chat" }), "speech block"},
		"speech with no voices":        {edit(voice, func(m *CatalogModel) { m.Speech.Voices = nil }), "voices"},
		"speech with no sample rate":   {edit(voice, func(m *CatalogModel) { m.Speech.SampleRate = 0 }), "sample_rate"},
		"an unknown audio format":      {edit(voice, func(m *CatalogModel) { m.Speech.Formats = []string{"aiff"} }), `"aiff"`},
		"image without its block":      {edit(img, func(m *CatalogModel) { m.Image = nil }), "image block"},
		"a size that is not WxH":       {edit(img, func(m *CatalogModel) { m.Image.Sizes = []string{"big"} }), `"big"`},
		"a default not in the sizes":   {edit(img, func(m *CatalogModel) { m.Image.DefaultSize = "768x768" }), "default_size"},
		"an unknown image format":      {edit(img, func(m *CatalogModel) { m.Image.Formats = []string{"webp"} }), `"webp"`},
		"image with no steps":          {edit(img, func(m *CatalogModel) { m.Image.Steps = 0 }), "steps"},
		"a file without a role":        {edit(img, func(m *CatalogModel) { m.Files[0].Role = "" }), "role"},
		"two files with one role":      {edit(img, func(m *CatalogModel) { m.Files[1].Role = "vae" }), `"vae"`},
		"speech flagged embeddings":    {edit(voice, func(m *CatalogModel) { m.Embeddings = true }), "neither"},
		"kind against the flags":       {CatalogModel{ID: "e", SHA256: "x", Kind: "embedding"}, "disagree"},
	} {
		err := tc.m.Usable()
		if !errors.Is(err, ErrUnusableEntry) || !strings.Contains(err.Error(), tc.want) {
			t.Errorf("%s: err = %v, want ErrUnusableEntry mentioning %s", name, err, tc.want)
		}
	}
	// The catalog itself still parses with such an entry in it.
	if _, err := ParseCatalog([]byte("models:\n  - {id: v, sha256: x, kind: video}\n  - {id: c, sha256: y}\n")); err != nil {
		t.Errorf("a catalog with a too-new entry: %v", err)
	}
}

// mediaFixture is a speech or image model served from srvURL: a main file
// that is not a GGUF and further files by role, each with its real hash.
func mediaFixture(id, srvURL string, kind typesv1.ModelKind, main string, roles map[string]string, blobs map[string][]byte) *typesv1.ModelSpec {
	blob := []byte("weights of " + main)
	blobs[main] = blob
	spec := &typesv1.ModelSpec{Id: id, Kind: kind, Runtime: "fake", ArtifactUrl: srvURL + "/" + main, Sha256: shaOf(blob), SizeBytes: uint64(len(blob))}
	for _, role := range []string{"voices", "vae", "clip_l", "t5xxl"} {
		name, ok := roles[role]
		if !ok {
			continue
		}
		b := bytes.Repeat([]byte(role), 50)
		blobs[name] = b
		spec.Files = append(spec.Files, &typesv1.ArtifactFile{Role: role, Url: srvURL + "/" + name, Sha256: shaOf(b), SizeBytes: uint64(len(b))})
	}
	return spec
}

// A media model is stored under its upstream file names in its own
// directory, every file verified against its own hash, the files by role
// handed to the runtime, and all of it counted on disk.
func TestMediaModelIsStoredByUpstreamNamesWithItsFiles(t *testing.T) {
	blobs := map[string][]byte{}
	srv := artifactServer(t, blobs)
	defer srv.Close()
	spec := mediaFixture("flux.1-schnell-q4_0", srv.URL, typesv1.ModelKind_MODEL_KIND_IMAGE, "flux1-schnell.safetensors",
		map[string]string{"vae": "ae.safetensors", "clip_l": "clip_l.safetensors", "t5xxl": "t5xxl_fp16.safetensors"}, blobs)

	dir := t.TempDir()
	m, err := NewManager(dir, 0, quietLog())
	if err != nil {
		t.Fatal(err)
	}
	a, err := m.EnsureArtifact(context.Background(), spec, OriginOperator)
	if err != nil {
		t.Fatal(err)
	}
	home := filepath.Join(dir, "flux.1-schnell-q4_0")
	if a.Path != filepath.Join(home, "flux1-schnell.safetensors") {
		t.Fatalf("main artifact at %s, want its upstream name under %s", a.Path, home)
	}
	want := []ArtifactFile{
		{Role: "vae", Path: filepath.Join(home, "ae.safetensors")},
		{Role: "clip_l", Path: filepath.Join(home, "clip_l.safetensors")},
		{Role: "t5xxl", Path: filepath.Join(home, "t5xxl_fp16.safetensors")},
	}
	if len(a.Files) != len(want) {
		t.Fatalf("files %+v, want %+v", a.Files, want)
	}
	for n, f := range want {
		if a.Files[n] != f {
			t.Errorf("file %d = %+v, want %+v", n, a.Files[n], f)
		}
	}
	for name, blob := range blobs {
		got, err := os.ReadFile(filepath.Join(home, name))
		if err != nil || !bytes.Equal(got, blob) {
			t.Fatalf("%s: %v / content mismatch", name, err)
		}
	}
	if a.MmprojPath != "" {
		t.Errorf("mmproj %q on a model that has none", a.MmprojPath)
	}
	// Disk accounting covers the files by role, not just the main one.
	if a.SizeBytes != totalOf(blobs) {
		t.Errorf("SizeBytes = %d, want %d", a.SizeBytes, totalOf(blobs))
	}
	if st := m.Stats(); st.ModelsBytes != totalOf(blobs) {
		t.Errorf("Stats.ModelsBytes = %d, want %d", st.ModelsBytes, totalOf(blobs))
	}
	rows := m.List()
	if len(rows) != 1 || rows[0].State != StateReady || rows[0].PartsTotal != 4 || rows[0].PartsDone != 4 || rows[0].SizeBytes != totalOf(blobs) || rows[0].Path != a.Path {
		t.Fatalf("List = %+v", rows)
	}
	if err := m.Verify("flux.1-schnell-q4_0"); err != nil {
		t.Fatal(err)
	}

	// A new process finds it all again from models.json, without a fetch.
	srv.Close()
	m2, err := NewManager(dir, 0, quietLog())
	if err != nil {
		t.Fatal(err)
	}
	a2, err := m2.EnsureArtifact(context.Background(), spec, OriginOperator)
	if err != nil || a2.Path != a.Path || len(a2.Files) != 3 || a2.Files[2] != want[2] {
		t.Fatalf("cache hit: %+v, %v", a2, err)
	}
	// Removing it removes every file.
	if err := m2.Remove("flux.1-schnell-q4_0"); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(home); !os.IsNotExist(err) {
		t.Errorf("the model's directory is still there: %v", err)
	}
}

// A speech model with one file and no files by role still lives under its
// upstream name: an .onnx is not stored as <id>.gguf.
func TestSingleFileMediaModelKeepsItsName(t *testing.T) {
	blobs := map[string][]byte{}
	srv := artifactServer(t, blobs)
	defer srv.Close()
	spec := mediaFixture("kokoro-82m-fp32", srv.URL, typesv1.ModelKind_MODEL_KIND_SPEECH, "kokoro-v1.0.onnx", nil, blobs)
	dir := t.TempDir()
	m, _ := NewManager(dir, 0, quietLog())
	a, err := m.EnsureArtifact(context.Background(), spec, OriginOperator)
	if err != nil {
		t.Fatal(err)
	}
	if want := filepath.Join(dir, "kokoro-82m-fp32", "kokoro-v1.0.onnx"); a.Path != want {
		t.Fatalf("Path = %s, want %s", a.Path, want)
	}
	if _, err := os.Stat(filepath.Join(dir, "kokoro-82m-fp32.gguf")); err == nil {
		t.Error("a non-GGUF artifact was stored as <id>.gguf")
	}
}

// A file by role that does not match its hash is refused like any other
// file: nothing of the model is reported ready.
func TestMediaFileWithAWrongHashIsRefused(t *testing.T) {
	blobs := map[string][]byte{}
	srv := artifactServer(t, blobs)
	defer srv.Close()
	spec := mediaFixture("kokoro-82m-fp32", srv.URL, typesv1.ModelKind_MODEL_KIND_SPEECH, "kokoro-v1.0.onnx",
		map[string]string{"voices": "voices-v1.0.bin"}, blobs)
	spec.Files[0].Sha256 = shaOf([]byte("some other voices file"))

	m, _ := NewManager(t.TempDir(), 0, quietLog())
	m.DownloadMaxAttempts = 1
	_, err := m.EnsureArtifact(context.Background(), spec, OriginOperator)
	if err == nil || !strings.Contains(err.Error(), "sha256") {
		t.Fatalf("err = %v, want a sha256 mismatch", err)
	}
	if m.Has("kokoro-82m-fp32") {
		t.Error("a model with an unverified file is reported on disk")
	}
}

// The disk budget is asked for the whole set, files by role included: a
// model whose main file fits and whose files do not is not fetched.
func TestMediaFilesCountAgainstTheDiskBudget(t *testing.T) {
	blobs := map[string][]byte{}
	srv := artifactServer(t, blobs)
	defer srv.Close()
	spec := mediaFixture("flux", srv.URL, typesv1.ModelKind_MODEL_KIND_IMAGE, "flux.safetensors", map[string]string{"vae": "ae.safetensors"}, blobs)
	// Sizes in MB so a 1 MB budget can tell them apart: the main file
	// fits, main plus VAE does not.
	spec.SizeBytes = 900 << 10
	spec.Files[0].SizeBytes = 900 << 10

	m, _ := NewManager(t.TempDir(), 1, quietLog())
	_, err := m.EnsureArtifact(context.Background(), spec, OriginOperator)
	if !errors.Is(err, ErrOverBudget) {
		t.Fatalf("err = %v, want ErrOverBudget for main + files over the budget", err)
	}
}

// A media model whose files were copied into the model directory by hand
// is adopted only as the whole verified set, like a sharded model.
func TestReconcileAdoptsAMediaModel(t *testing.T) {
	blobs := map[string][]byte{}
	spec := mediaFixture("kokoro-82m-fp32", "https://example.test/kokoro", typesv1.ModelKind_MODEL_KIND_SPEECH, "kokoro-v1.0.onnx",
		map[string]string{"voices": "voices-v1.0.bin"}, blobs)
	cat := &Catalog{Models: []CatalogModel{{
		ID: "kokoro-82m-fp32", Kind: "speech", Runtime: "fake", SHA256: spec.GetSha256(), ArtifactURL: spec.GetArtifactUrl(), SizeBytes: spec.GetSizeBytes(),
		Speech: &CatalogSpeech{Voices: []string{"af_heart"}, Formats: []string{"wav"}, SampleRate: 24000},
		Files:  []CatalogFile{{Role: "voices", URL: spec.GetFiles()[0].GetUrl(), SHA256: spec.GetFiles()[0].GetSha256(), SizeBytes: spec.GetFiles()[0].GetSizeBytes()}},
	}}}

	dir := t.TempDir()
	home := filepath.Join(dir, "kokoro-82m-fp32")
	if err := os.MkdirAll(home, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(home, "kokoro-v1.0.onnx"), blobs["kokoro-v1.0.onnx"], 0o644); err != nil {
		t.Fatal(err)
	}
	m, _ := NewManager(dir, 0, quietLog())
	if got := m.Reconcile(cat); len(got) != 0 {
		t.Fatalf("adopted %v with the voices file missing", got)
	}
	if err := os.WriteFile(filepath.Join(home, "voices-v1.0.bin"), blobs["voices-v1.0.bin"], 0o644); err != nil {
		t.Fatal(err)
	}
	if got := m.Reconcile(cat); len(got) != 1 || got[0] != "kokoro-82m-fp32" {
		t.Fatalf("adopted %v, want the model once all its files verify", got)
	}
	a, err := m.EnsureArtifact(context.Background(), spec, OriginOperator)
	if err != nil || len(a.Files) != 1 || a.Files[0].Role != "voices" {
		t.Fatalf("after adoption: %+v, %v", a, err)
	}
}

// A model the operator already has on disk (file:// URLs) is served in
// place, its files by role included.
func TestLocalMediaModel(t *testing.T) {
	src := t.TempDir()
	main, voices := filepath.Join(src, "kokoro-v1.0.onnx"), filepath.Join(src, "voices-v1.0.bin")
	_ = os.WriteFile(main, []byte("onnx"), 0o644)
	_ = os.WriteFile(voices, []byte("voices"), 0o644)
	spec := &typesv1.ModelSpec{Id: "my-kokoro", Kind: typesv1.ModelKind_MODEL_KIND_SPEECH,
		ArtifactUrl: LocalArtifactURL(main), Sha256: shaOf([]byte("onnx")),
		Files: []*typesv1.ArtifactFile{{Role: "voices", Url: LocalArtifactURL(voices), Sha256: shaOf([]byte("voices"))}}}
	m, _ := NewManager(t.TempDir(), 0, quietLog())
	a, err := m.EnsureArtifact(context.Background(), spec, OriginOperator)
	if err != nil {
		t.Fatal(err)
	}
	if a.Path != main || len(a.Files) != 1 || a.Files[0] != (ArtifactFile{Role: "voices", Path: voices}) || a.SizeBytes != 10 {
		t.Fatalf("artifact %+v", a)
	}
	spec.Files[0].Sha256 = shaOf([]byte("other"))
	if _, err := m.EnsureArtifact(context.Background(), spec, OriginOperator); err == nil {
		t.Error("a local file by role with the wrong hash was served")
	}
}

// Two models that pin the same file (the first image models share one
// text encoder) hold it once: the second model's copy is a link to the
// first one's, nothing is downloaded for it, and removing either model
// leaves the other whole.
func TestModelsShareAFileTheyBothPin(t *testing.T) {
	blobs := map[string][]byte{}
	var fetched sync.Map
	inner := artifactServer(t, blobs)
	defer inner.Close()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n, _ := fetched.LoadOrStore(r.URL.Path, new(atomic.Int32))
		n.(*atomic.Int32).Add(1)
		resp, err := http.Get(inner.URL + "/" + filepath.Base(r.URL.Path))
		if err != nil {
			w.WriteHeader(http.StatusBadGateway)
			return
		}
		defer resp.Body.Close()
		w.WriteHeader(resp.StatusCode)
		_, _ = io.Copy(w, resp.Body)
	}))
	defer srv.Close()

	klein := mediaFixture("flux.2-klein", srv.URL+"/klein", typesv1.ModelKind_MODEL_KIND_IMAGE, "klein.gguf", map[string]string{"vae": "vae.safetensors"}, blobs)
	zimage := mediaFixture("z-image-turbo", srv.URL+"/zimage", typesv1.ModelKind_MODEL_KIND_IMAGE, "zimage.gguf", map[string]string{"vae": "zvae.safetensors"}, blobs)
	// The shared text encoder: one file, served at one URL, pinned by both.
	llm := bytes.Repeat([]byte("qwen3-4b "), 400)
	blobs["Qwen3-4B-Q4_K_M.gguf"] = llm
	shared := func() *typesv1.ArtifactFile {
		return &typesv1.ArtifactFile{Role: "llm", Url: srv.URL + "/shared/Qwen3-4B-Q4_K_M.gguf", Sha256: shaOf(llm), SizeBytes: uint64(len(llm))}
	}
	klein.Files, zimage.Files = append(klein.Files, shared()), append(zimage.Files, shared())

	dir := t.TempDir()
	m, _ := NewManager(dir, 0, quietLog())
	if !m.canLink() {
		t.Skip("this filesystem does not take hard links: the file is downloaded twice, as it should be")
	}
	if _, err := m.EnsureArtifact(context.Background(), klein, OriginMesh); err != nil {
		t.Fatal(err)
	}
	a, err := m.EnsureArtifact(context.Background(), zimage, OriginMesh)
	if err != nil {
		t.Fatal(err)
	}
	n, _ := fetched.Load("/shared/Qwen3-4B-Q4_K_M.gguf")
	if got := n.(*atomic.Int32).Load(); got != 1 {
		t.Errorf("the shared file was downloaded %d times, want once", got)
	}
	first := filepath.Join(dir, "flux.2-klein", "Qwen3-4B-Q4_K_M.gguf")
	second := filepath.Join(dir, "z-image-turbo", "Qwen3-4B-Q4_K_M.gguf")
	if len(a.Files) != 2 || a.Files[1] != (ArtifactFile{Role: "llm", Path: second}) {
		t.Fatalf("second model's files: %+v", a.Files)
	}
	fa, errA := os.Stat(first)
	fb, errB := os.Stat(second)
	if errA != nil || errB != nil || !os.SameFile(fa, fb) {
		t.Fatalf("the two models do not hold the same file on disk (%v, %v)", errA, errB)
	}
	if err := m.Verify("z-image-turbo"); err != nil {
		t.Fatalf("the second model does not verify: %v", err)
	}
	// Removing the first model leaves the second whole.
	if err := m.Remove("flux.2-klein"); err != nil {
		t.Fatal(err)
	}
	if got, err := os.ReadFile(second); err != nil || !bytes.Equal(got, llm) {
		t.Fatalf("after removing the first model the shared file is gone from the second: %v", err)
	}
	if err := m.Verify("z-image-turbo"); err != nil {
		t.Fatal(err)
	}
}

// The catalog can change what a file is for without changing the file (a
// text encoder first listed under the wrong role). The model on disk is
// then brought in line: the runtime is handed the file under its new
// role, and nothing is downloaded again.
func TestMediaFileRoleFollowsTheCatalog(t *testing.T) {
	blobs := map[string][]byte{}
	srv := artifactServer(t, blobs)
	spec := mediaFixture("flux", srv.URL, typesv1.ModelKind_MODEL_KIND_IMAGE, "flux.safetensors", map[string]string{"clip_l": "encoder.safetensors"}, blobs)
	m, _ := NewManager(t.TempDir(), 0, quietLog())
	a, err := m.EnsureArtifact(context.Background(), spec, OriginOperator)
	if err != nil || len(a.Files) != 1 || a.Files[0].Role != "clip_l" {
		t.Fatalf("first fetch: %+v, %v", a, err)
	}
	srv.Close() // anything fetched from here on fails

	spec.Files[0].Role = "t5xxl"
	b, err := m.EnsureArtifact(context.Background(), spec, OriginOperator)
	if err != nil {
		t.Fatal(err)
	}
	if len(b.Files) != 1 || b.Files[0].Role != "t5xxl" || b.Files[0].Path != a.Files[0].Path || b.Path != a.Path {
		t.Fatalf("after the catalog changed the role: %+v, want the same file as t5xxl", b)
	}
	if _, err := os.Stat(b.Files[0].Path); err != nil {
		t.Fatal(err)
	}
}

// A file the second model would share with the first costs no disk, so
// no room is made for it: under a budget that holds both models once the
// encoder is shared, fetching the second must not evict the first.
func TestSharedFileIsNotCountedAgainstTheDiskBudget(t *testing.T) {
	blobs := map[string][]byte{}
	srv := artifactServer(t, blobs)
	defer srv.Close()
	klein := mediaFixture("flux.2-klein", srv.URL, typesv1.ModelKind_MODEL_KIND_IMAGE, "klein.gguf", map[string]string{"vae": "vae.safetensors"}, blobs)
	zimage := mediaFixture("z-image-turbo", srv.URL, typesv1.ModelKind_MODEL_KIND_IMAGE, "zimage.gguf", map[string]string{"vae": "zvae.safetensors"}, blobs)
	llm := bytes.Repeat([]byte("q"), 3<<20)
	blobs["Qwen3-4B-Q4_K_M.gguf"] = llm
	shared := func() *typesv1.ArtifactFile {
		return &typesv1.ArtifactFile{Role: "llm", Url: srv.URL + "/Qwen3-4B-Q4_K_M.gguf", Sha256: shaOf(llm), SizeBytes: uint64(len(llm))}
	}
	klein.Files, zimage.Files = append(klein.Files, shared()), append(zimage.Files, shared())

	dir := t.TempDir()
	m, _ := NewManager(dir, 5, quietLog()) // 5 MB: the 3 MB encoder once, not twice
	if !m.canLink() {
		t.Skip("this filesystem does not take hard links")
	}
	if _, err := m.EnsureArtifact(context.Background(), klein, OriginMesh); err != nil {
		t.Fatal(err)
	}
	if _, err := m.EnsureArtifact(context.Background(), zimage, OriginMesh); err != nil {
		t.Fatalf("the second model, whose large file is already here: %v", err)
	}
	if !m.Has("flux.2-klein") || !m.Has("z-image-turbo") {
		t.Errorf("first model kept: %v, second model here: %v; want both", m.Has("flux.2-klein"), m.Has("z-image-turbo"))
	}
	// A file nobody holds still needs its room: a third model with a
	// 3 MB file of its own does not fit beside the two.
	other := mediaFixture("big", srv.URL, typesv1.ModelKind_MODEL_KIND_IMAGE, "big.gguf", nil, blobs)
	own := bytes.Repeat([]byte("z"), 3<<20)
	blobs["own.gguf"] = own
	other.Files = append(other.Files, &typesv1.ArtifactFile{Role: "llm", Url: srv.URL + "/own.gguf", Sha256: shaOf(own), SizeBytes: uint64(len(own))})
	m.IsLoaded = func(string) bool { return true } // nothing may be evicted
	if _, err := m.EnsureArtifact(context.Background(), other, OriginMesh); err == nil {
		t.Error("a model with 3 MB of its own fit into a full 5 MB budget")
	}
}

// publishedCatalogJSON is the flat catalog as the models repo emits it
// (tools/validate -emit-flat): token models under `models`, speech and
// image models under `media_models`, same entry shape, no prices.
const publishedCatalogJSON = `{
  "models": [
    {"id": "qwen3-8b-q4_k_m", "display_name": "Qwen3 8B", "family": "qwen3", "params_b": 8, "quant": "Q4_K_M",
     "sha256": "aaaa", "min_vram_mb": 6000, "min_ram_mb": 8000, "license": "Apache-2.0",
     "artifact_url": "https://example.test/qwen3-8b-q4_k_m.gguf", "size_bytes": 5000, "payout_class": "s",
     "context_length": 32768, "embeddings": false, "decision": false}
  ],
  "media_models": [
    {"id": "kokoro-82m-f32", "display_name": "Kokoro 82M", "family": "kokoro", "params_b": 0.082, "quant": "F32",
     "sha256": "bbbb", "min_vram_mb": 820, "min_ram_mb": 820, "license": "Apache-2.0",
     "artifact_url": "https://example.test/Kokoro-82M-F32.gguf", "size_bytes": 100, "payout_class": "nano",
     "context_length": 0, "embeddings": false, "decision": false,
     "mmproj": {"url": "https://example.test/mmproj-Kokoro-82M-F16.gguf", "sha256": "cccc", "size_bytes": 200},
     "kind": "speech",
     "speech": {"voices": ["af_heart", "bm_george"], "formats": ["wav", "pcm"], "sample_rate": 24000}},
    {"id": "flux.2-klein-4b-q4_0", "display_name": "FLUX.2 klein 4B", "family": "flux2", "params_b": 4, "quant": "Q4_0",
     "sha256": "dddd", "min_vram_mb": 8000, "min_ram_mb": 9000, "license": "Apache-2.0",
     "artifact_url": "https://example.test/flux-2-klein-4b-Q4_0.gguf", "size_bytes": 5000, "payout_class": "m",
     "context_length": 0, "embeddings": false, "decision": false,
     "kind": "image", "runtime": "sdcpp",
     "files": [{"role": "vae", "url": "https://example.test/flux2_ae.safetensors", "sha256": "eeee", "size_bytes": 300},
               {"role": "llm", "url": "https://example.test/Qwen3-4B-Q4_K_M.gguf", "sha256": "ffff", "size_bytes": 400}],
     "image": {"sizes": ["512x512", "1024x1024"], "default_size": "1024x1024", "steps": 4, "guidance": 1,
               "distilled_guidance": 3.5, "formats": ["png", "jpeg"]}},
    {"id": "qwen3-8b-q4_k_m", "kind": "speech", "sha256": "9999"},
    {"id": "nameless-kind", "sha256": "8888", "artifact_url": "https://example.test/x.gguf"}
  ]
}`

// The published catalog keeps speech and image models under
// `media_models`, where a daemon from before media output does not look.
// This daemon reads both keys into one list.
func TestCatalogReadsMediaModels(t *testing.T) {
	cat, err := ParseCatalog([]byte(publishedCatalogJSON))
	if err != nil {
		t.Fatal(err)
	}
	var ids []string
	for _, m := range cat.Models {
		ids = append(ids, m.ID)
	}
	// The two entries that must not be taken are not: an id `models`
	// already has, and an entry with no kind (a chat model, as far as
	// anything could tell).
	if got := strings.Join(ids, " "); got != "qwen3-8b-q4_k_m kokoro-82m-f32 flux.2-klein-4b-q4_0" || cat.MediaModels != nil {
		t.Fatalf("models = %s (media_models left: %d)", got, len(cat.MediaModels))
	}
	chat, _ := cat.Find("qwen3-8b-q4_k_m")
	if chat.ServedKind() != KindChat || chat.SHA256 != "aaaa" {
		t.Errorf("the chat model: kind %q sha %q", chat.ServedKind(), chat.SHA256)
	}
	voice, _ := cat.Find("kokoro-82m-f32")
	sm := voice.SpeechModel()
	if voice.ServedKind() != KindSpeech || voice.RuntimeFamily() != "llamacpp" || voice.Usable() != nil ||
		sm == nil || strings.Join(sm.Voices, ",") != "af_heart,bm_george" || strings.Join(sm.Formats, ",") != "wav,pcm" || sm.SampleRate != 24000 {
		t.Errorf("the speech model: kind %q runtime %q usable %v speech %+v", voice.ServedKind(), voice.RuntimeFamily(), voice.Usable(), sm)
	}
	if spec := voice.Spec(); spec.GetMmproj().GetSha256() != "cccc" || len(spec.GetFiles()) != 0 || spec.GetKind() != typesv1.ModelKind_MODEL_KIND_SPEECH {
		t.Errorf("the speech model on the wire: %+v", spec)
	}
	img, _ := cat.Find("flux.2-klein-4b-q4_0")
	im := img.ImageModel()
	if img.ServedKind() != KindImage || img.RuntimeFamily() != "sdcpp" || img.Usable() != nil ||
		im == nil || im.DefaultSize != "1024x1024" || im.Steps != 4 || im.Guidance != 1 || im.DistilledGuidance != 3.5 {
		t.Errorf("the image model: kind %q runtime %q usable %v image %+v", img.ServedKind(), img.RuntimeFamily(), img.Usable(), im)
	}
	if files := img.Spec().GetFiles(); len(files) != 2 || files[0].GetRole() != "vae" || files[1].GetRole() != "llm" || files[1].GetSha256() != "ffff" {
		t.Errorf("the image model's files: %+v", files)
	}

	// A catalog with no media models has no such key, and reads as before.
	plain, err := ParseCatalog([]byte(`{"models":[{"id":"a","sha256":"1"}]}`))
	if err != nil || len(plain.Models) != 1 {
		t.Fatalf("a catalog without media_models: %v, %+v", err, plain)
	}
	// An entry under media_models is held to the same rules as any other.
	if _, err := ParseCatalog([]byte(`{"models":[],"media_models":[{"id":"x","kind":"speech"}]}`)); err == nil {
		t.Error("a media entry without a sha256 was accepted")
	}
}

// A speech or image entry found under `models` (a hand-written catalog,
// a mirror that merged the two lists) is the model its kind says, not a
// chat model; and listed under both keys it is there once.
func TestMediaEntryUnderModelsIsStillAMediaModel(t *testing.T) {
	cat, err := ParseCatalog([]byte(`{
	  "models": [
	    {"id": "kokoro-82m-f32", "sha256": "bbbb", "artifact_url": "https://example.test/Kokoro-82M-F32.gguf", "size_bytes": 100,
	     "min_ram_mb": 820, "kind": "speech", "mmproj": {"url": "https://example.test/mmproj.gguf", "sha256": "cccc", "size_bytes": 200},
	     "speech": {"voices": ["af_heart"], "formats": ["wav", "pcm"], "sample_rate": 24000}}
	  ],
	  "media_models": [
	    {"id": "kokoro-82m-f32", "sha256": "other", "kind": "speech",
	     "speech": {"voices": ["someone_else"], "formats": ["wav"], "sample_rate": 24000}}
	  ]
	}`))
	if err != nil {
		t.Fatal(err)
	}
	if len(cat.Models) != 1 {
		t.Fatalf("%d entries, want the model once", len(cat.Models))
	}
	voice := cat.Models[0]
	if voice.ServedKind() != KindSpeech || !voice.Media() || voice.Usable() != nil || voice.SHA256 != "bbbb" || voice.SpeechModel() == nil {
		t.Errorf("kind %q media %v usable %v sha %q", voice.ServedKind(), voice.Media(), voice.Usable(), voice.SHA256)
	}
}
