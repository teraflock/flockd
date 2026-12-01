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

// The families the daemon knows are registered under the names the
// catalog uses. kokoro is still provisional and says so; its command line
// carries the model and its voices file (flag names are its spike's to
// confirm and are not pinned here).
func TestKnownFamilies(t *testing.T) {
	if got := Families(); !slices.Equal(got, []string{"kokoro", "sdcpp"}) {
		t.Fatalf("families = %v", got)
	}
	if _, ok := Lookup("llamacpp"); ok {
		t.Error("llama.cpp is not a media family")
	}
	k, _ := Lookup("kokoro")
	sd, _ := Lookup("sdcpp")
	if !k.Provisional || sd.Provisional {
		t.Errorf("provisional: kokoro %v (want true: its spike has not reported), sdcpp %v", k.Provisional, sd.Provisional)
	}
	if !k.serves(rt.KindSpeech) || k.serves(rt.KindImage) || !sd.serves(rt.KindImage) || sd.serves(rt.KindSpeech) {
		t.Errorf("kinds: kokoro %v, sdcpp %v", k.Kinds, sd.Kinds)
	}

	voice := rt.ModelSpec{ID: "kokoro-82m", Path: "/m/kokoro.onnx", Speech: &rt.SpeechModel{},
		Files: []rt.ModelFile{{Role: RoleVoices, Path: "/m/voices.bin"}}}
	args, err := k.Args(Launch{Model: voice, Host: "127.0.0.1", Port: 4321})
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{"/m/kokoro.onnx", "/m/voices.bin", "127.0.0.1", "4321"} {
		if !slices.Contains(args, want) {
			t.Errorf("kokoro args %v do not carry %s", args, want)
		}
	}
	voice.Files = nil
	if _, err := k.Args(Launch{Model: voice, Host: "127.0.0.1", Port: 1}); err == nil || !strings.Contains(err.Error(), "voices") {
		t.Errorf("kokoro without its voices file: err = %v", err)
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
