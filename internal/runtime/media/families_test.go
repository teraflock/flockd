package media

import (
	"archive/tar"
	"bytes"
	"compress/gzip"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"testing"
	"time"

	rt "github.com/teraflock/flockd/internal/runtime"
	"github.com/teraflock/flockd/internal/runtime/llamacpp"
)

// The two families the daemon knows are registered, marked provisional,
// and their command lines carry every file of the model: the main
// artifact and each file by role. Flag names are the spikes' to confirm
// and are not pinned here.
func TestProvisionalFamilies(t *testing.T) {
	if got := Families(); !slices.Equal(got, []string{"kokoro", "sdcpp"}) {
		t.Fatalf("families = %v", got)
	}
	voice := rt.ModelSpec{ID: "kokoro-82m", Path: "/m/kokoro.onnx", Speech: &rt.SpeechModel{},
		Files: []rt.ModelFile{{Role: RoleVoices, Path: "/m/voices.bin"}}}
	img := rt.ModelSpec{ID: "flux", Path: "/m/flux.safetensors", Image: &rt.ImageModel{}, Files: []rt.ModelFile{
		{Role: RoleVAE, Path: "/m/ae.safetensors"}, {Role: RoleTextEncoder, Path: "/m/clip_l.safetensors"},
		{Role: RoleTextEncoder2, Path: "/m/t5xxl.safetensors"}}}

	for family, m := range map[string]rt.ModelSpec{"kokoro": voice, "sdcpp": img} {
		d, ok := Lookup(family)
		if !ok || !d.Provisional || d.Family != family || d.Binary == "" {
			t.Fatalf("%s: %+v, known=%v", family, d, ok)
		}
		if !d.serves(m.MediaKind()) || len(d.Kinds) != 1 {
			t.Errorf("%s serves %v", family, d.Kinds)
		}
		args, err := d.Args(Launch{Model: m, Host: "127.0.0.1", Port: 4321})
		if err != nil {
			t.Fatal(err)
		}
		for _, want := range append([]string{m.Path, "127.0.0.1", "4321"}, paths(m.Files)...) {
			if !slices.Contains(args, want) {
				t.Errorf("%s: args %v do not carry %s", family, args, want)
			}
		}
		// A model without the files the runtime needs is refused, naming
		// the role.
		bare := m
		bare.Files = nil
		if _, err := d.Args(Launch{Model: bare, Host: "127.0.0.1", Port: 1}); err == nil || !strings.Contains(err.Error(), "role") {
			t.Errorf("%s without its files: err = %v", family, err)
		}
	}
	if _, ok := Lookup("llamacpp"); ok {
		t.Error("llama.cpp is not a media family")
	}
}

func paths(files []rt.ModelFile) []string {
	out := make([]string, len(files))
	for n, f := range files {
		out[n] = f.Path
	}
	return out
}

// sd.cpp's generation settings travel inside the prompt; the settings a
// plain OpenAI body would carry are gone from it.
func TestStableDiffusionCppBody(t *testing.T) {
	d, _ := Lookup("sdcpp")
	body := map[string]any{"prompt": "a boat", "seed": uint64(7), "steps": 4, "guidance": 1.0, "negative_prompt": "blurry", "size": "64x64"}
	d.Image.Body(body, rt.ModelSpec{}, &rt.ImageRequest{Prompt: "a boat", NegativePrompt: "blurry", Seed: 7, Steps: 4, Guidance: 1})
	prompt, _ := body["prompt"].(string)
	rest, ok := strings.CutPrefix(prompt, "a boat<sd_cpp_extra_args>")
	raw, closed := strings.CutSuffix(rest, "</sd_cpp_extra_args>")
	var extra map[string]any
	if !ok || !closed || json.Unmarshal([]byte(raw), &extra) != nil {
		t.Fatalf("prompt = %q", prompt)
	}
	if extra["seed"] != 7.0 || extra["steps"] != 4.0 || extra["cfg_scale"] != 1.0 || extra["negative_prompt"] != "blurry" {
		t.Errorf("extra args %v", extra)
	}
	if _, ok := body["seed"]; ok || body["size"] != "64x64" {
		t.Errorf("body %v", body)
	}
}

// The family's runtime is fetched lazily: saying whether a model can be
// served reads the manifest only, and the build is downloaded, verified
// and unpacked by the first load.
func TestRuntimeIsFetchedByTheFirstLoad(t *testing.T) {
	var tarball bytes.Buffer
	gz := gzip.NewWriter(&tarball)
	tw := tar.NewWriter(gz)
	script := []byte("#!/bin/sh\nexit 1\n") // unpacks and starts; it is not a server
	name := "fake-media"
	if runtime.GOOS == "windows" {
		name += ".exe"
	}
	_ = tw.WriteHeader(&tar.Header{Name: "fake-media-1/" + name, Mode: 0o755, Size: int64(len(script))})
	_, _ = tw.Write(script)
	_ = tw.Close()
	_ = gz.Close()
	sum := sha256.Sum256(tarball.Bytes())

	downloads := 0
	mux := http.NewServeMux()
	srv := httptest.NewServer(mux)
	defer srv.Close()
	man, _ := json.Marshal(llamacpp.ArtifactManifest{RuntimeBuildID: "fake-1", Artifacts: []llamacpp.Artifact{{
		OS: runtime.GOOS, Arch: runtime.GOARCH, Accel: "cpu", URL: srv.URL + "/runtimes/fake/build.tar.gz", SHA256: hex.EncodeToString(sum[:]),
	}}})
	mux.HandleFunc("/runtimes/fake/manifest.json", func(w http.ResponseWriter, _ *http.Request) { _, _ = w.Write(man) })
	mux.HandleFunc("/runtimes/fake/build.tar.gz", func(w http.ResponseWriter, _ *http.Request) {
		downloads++
		_, _ = w.Write(tarball.Bytes())
	})

	cache := t.TempDir()
	d := fakeFamily()
	d.StartTimeout = 300 * time.Millisecond
	a := &Adapter{Desc: d, Log: quietLog(), Accels: []string{"cpu"},
		Fetcher: &llamacpp.Fetcher{Family: "fake", Binary: "fake-media", ManifestURL: srv.URL + "/runtimes/fake/manifest.json", CacheDir: cache}}
	m := speechModel(t)

	if id, err := a.Resolve(context.Background()); err != nil || id != "fake-1" {
		t.Fatalf("Resolve = %q, %v", id, err)
	}
	if err := a.SupportsModel(context.Background(), m); err != nil {
		t.Fatal(err)
	}
	if downloads != 0 {
		t.Fatalf("the runtime was downloaded %d times before any model was loaded", downloads)
	}
	// The fixture binary is not a server, so the load itself fails; what
	// matters here is that it fetched and unpacked the family's build.
	if _, err := a.Load(context.Background(), m, rt.ResourceBudget{}); err == nil {
		t.Fatal("a shell script served a model")
	}
	if downloads != 1 {
		t.Errorf("downloads = %d after the first load, want 1", downloads)
	}
	if _, err := os.Stat(filepath.Join(cache, "fake", "fake-1", name)); err != nil {
		t.Errorf("the build was not unpacked under the family's directory: %v", err)
	}
}
