package llamacpp

import (
	"archive/tar"
	"bytes"
	"compress/gzip"
	"context"
	"crypto/ecdsa"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	rt "github.com/teraflock/flockd/internal/runtime"
)

// The Fetcher for a runtime family other than llama.cpp: the same
// manifest, sha256 and signature flow, with the family's own binary name,
// sidecars and cache directory. No such manifest is published yet, so
// these run against fixtures built here.

// familyTarball is a tarball shaped like a family's build: the server
// binary, a library it links, its licence, and things that must not be
// unpacked.
func familyTarball(t *testing.T, binary string, files map[string]string) []byte {
	t.Helper()
	var buf bytes.Buffer
	gz := gzip.NewWriter(&buf)
	tw := tar.NewWriter(gz)
	for name, body := range files {
		if err := tw.WriteHeader(&tar.Header{Name: binary + "-test/" + name, Mode: 0o755, Size: int64(len(body))}); err != nil {
			t.Fatal(err)
		}
		if _, err := tw.Write([]byte(body)); err != nil {
			t.Fatal(err)
		}
	}
	if err := tw.Close(); err != nil {
		t.Fatal(err)
	}
	if err := gz.Close(); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}

// serveFamily publishes tarball under runtimes/<family>/manifest.json,
// the layout the hosted manifests use, signed with key when it is set.
func serveFamily(t *testing.T, family, buildID string, tarball []byte, sha string, key *ecdsa.PrivateKey) (manifestURL string, downloads *int) {
	t.Helper()
	mux := http.NewServeMux()
	srv := httptest.NewServer(mux)
	t.Cleanup(srv.Close)
	base := "/runtimes/" + family
	art := Artifact{OS: runtime.GOOS, Arch: runtime.GOARCH, Accel: "cpu", URL: srv.URL + base + "/build.tar.gz", SHA256: sha, Size: int64(len(tarball))}
	if key != nil {
		art.CosignSignatureURL = art.URL + ".sig"
	}
	manJSON, err := json.Marshal(ArtifactManifest{RuntimeBuildID: buildID, Artifacts: []Artifact{art}})
	if err != nil {
		t.Fatal(err)
	}
	n := 0
	mux.HandleFunc(base+"/manifest.json", func(w http.ResponseWriter, _ *http.Request) { _, _ = w.Write(manJSON) })
	mux.HandleFunc(base+"/build.tar.gz", func(w http.ResponseWriter, _ *http.Request) {
		n++
		_, _ = w.Write(tarball)
	})
	if key != nil {
		manSig, artSig := signBlob(t, key, manJSON), signBlob(t, key, tarball)
		mux.HandleFunc(base+"/manifest.json.sig", func(w http.ResponseWriter, _ *http.Request) { _, _ = w.Write(manSig) })
		mux.HandleFunc(base+"/build.tar.gz.sig", func(w http.ResponseWriter, _ *http.Request) { _, _ = w.Write(artSig) })
	}
	return srv.URL + base + "/manifest.json", &n
}

func sha256Hex(b []byte) string {
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:])
}

func TestFamilyFetcherUnpacksItsOwnBinaryAndSidecars(t *testing.T) {
	tarball := familyTarball(t, "koko", map[string]string{
		exeName("koko"):          "#!/bin/sh\necho fake koko\n",
		"libonnxruntime.so.1.20": "lib",
		"LICENSE-APACHE":         "Apache-2.0",
		"BUILDINFO":              "tag=test\n",
		"README.md":              "not unpacked",
		exeName("llama-server"):  "another family's binary",
		"libsomething-else.so":   "not a sidecar of this family",
	})
	manifestURL, downloads := serveFamily(t, "kokoro", "kokoro-0.1-1", tarball, sha256Hex(tarball), nil)
	if !strings.HasSuffix(manifestURL, "/runtimes/kokoro/manifest.json") {
		t.Fatalf("fixture manifest URL %s", manifestURL)
	}

	cache := t.TempDir()
	f := &Fetcher{Family: "kokoro", Binary: "koko", Sidecars: []string{"libonnxruntime*"}, ManifestURL: manifestURL, CacheDir: cache}
	sel, err := f.EnsureSelection(context.Background(), "metal", "cpu")
	if err != nil {
		t.Fatal(err)
	}
	// Under the family's own directory, so a build id can never collide
	// with a llama.cpp one.
	dir := filepath.Join(cache, "kokoro", "kokoro-0.1-1")
	if sel.Path != filepath.Join(dir, exeName("koko")) || sel.BuildID != "kokoro-0.1-1" || sel.Accel != "cpu" {
		t.Fatalf("selection %+v, want the binary in %s", sel, dir)
	}
	for name, want := range map[string]bool{
		exeName("koko"): true, "libonnxruntime.so.1.20": true, "LICENSE-APACHE": true, "BUILDINFO": true,
		"README.md": false, exeName("llama-server"): false, "libsomething-else.so": false,
	} {
		_, err := os.Stat(filepath.Join(dir, name))
		if (err == nil) != want {
			t.Errorf("%s: unpacked = %v, want %v", name, err == nil, want)
		}
	}
	if fi, _ := os.Stat(sel.Path); runtime.GOOS != "windows" && fi.Mode().Perm()&0o111 == 0 {
		t.Error("the binary is not executable")
	}

	// A second resolution reuses the verified extract.
	if _, err := f.EnsureSelection(context.Background(), "cpu"); err != nil {
		t.Fatal(err)
	}
	if *downloads != 1 {
		t.Errorf("tarball downloaded %d times, want 1", *downloads)
	}
	// Resolve is the read-only half: it finds the cached build.
	if got, err := f.Resolve(context.Background(), "cpu"); err != nil || got.Path != sel.Path {
		t.Errorf("Resolve = %+v, %v", got, err)
	}
}

// Resolve says which build a family would run without fetching it: the
// daemon advertises a family from the manifest alone and downloads its
// runtime the first time a model of the family is loaded.
func TestFamilyFetcherResolvesWithoutDownloading(t *testing.T) {
	tarball := familyTarball(t, "koko", map[string]string{exeName("koko"): "x"})
	manifestURL, downloads := serveFamily(t, "kokoro", "kokoro-0.1-1", tarball, sha256Hex(tarball), nil)
	f := &Fetcher{Family: "kokoro", Binary: "koko", ManifestURL: manifestURL, CacheDir: t.TempDir()}
	sel, err := f.Resolve(context.Background(), "cpu")
	if err != nil {
		t.Fatal(err)
	}
	if sel.BuildID != "kokoro-0.1-1" || sel.Path != "" || *downloads != 0 {
		t.Errorf("Resolve = %+v after %d downloads, want the build id, no path and no download", sel, *downloads)
	}
}

func TestFamilyFetcherRefusesAWrongHash(t *testing.T) {
	tarball := familyTarball(t, "sd-server", map[string]string{exeName("sd-server"): "x"})
	wrong := sha256Hex([]byte("some other tarball"))
	manifestURL, _ := serveFamily(t, "sdcpp", "sdcpp-1-1", tarball, wrong, nil)
	cache := t.TempDir()
	f := &Fetcher{Family: "sdcpp", Binary: "sd-server", ManifestURL: manifestURL, CacheDir: cache}
	_, err := f.EnsureSelection(context.Background(), "cpu")
	if err == nil || !strings.Contains(err.Error(), "sha256 mismatch") || !strings.HasPrefix(err.Error(), "sdcpp: ") {
		t.Fatalf("err = %v, want the family's sha256 mismatch", err)
	}
	if _, err := os.Stat(filepath.Join(cache, "sdcpp", "sdcpp-1-1", exeName("sd-server"))); err == nil {
		t.Fatal("a binary whose tarball failed its hash was unpacked")
	}
}

// The signature policy is the llama.cpp one: under require_signature an
// unsigned family build is refused, and a signed one verifies against the
// pinned key and is stamped as such.
func TestFamilyFetcherSignaturePolicy(t *testing.T) {
	tarball := familyTarball(t, "koko", map[string]string{exeName("koko"): "x"})
	priv, keyPEM := newTestKey(t)

	unsigned, _ := serveFamily(t, "kokoro", "kokoro-0.1-1", tarball, sha256Hex(tarball), nil)
	f := &Fetcher{Family: "kokoro", Binary: "koko", ManifestURL: unsigned, CacheDir: t.TempDir(), SigningKeyPEM: keyPEM, RequireSignature: true}
	if _, err := f.EnsureSelection(context.Background(), "cpu"); err == nil || !strings.HasPrefix(err.Error(), "kokoro: ") {
		t.Fatalf("unsigned build under require_signature: err = %v, want a refusal naming the family", err)
	}

	signed, _ := serveFamily(t, "kokoro", "kokoro-0.1-1", tarball, sha256Hex(tarball), priv)
	cache := t.TempDir()
	f = &Fetcher{Family: "kokoro", Binary: "koko", ManifestURL: signed, CacheDir: cache, SigningKeyPEM: keyPEM, RequireSignature: true}
	if _, err := f.EnsureSelection(context.Background(), "cpu"); err != nil {
		t.Fatalf("signed build: %v", err)
	}
	if got := readTrustStamp(filepath.Join(cache, "kokoro", "kokoro-0.1-1")); got != trustCosign {
		t.Errorf("trust stamp = %q, want %q", got, trustCosign)
	}
}

// A tarball without the family's binary is not a build of that family.
func TestFamilyFetcherNeedsItsBinary(t *testing.T) {
	tarball := familyTarball(t, "koko", map[string]string{exeName("llama-server"): "x"})
	manifestURL, _ := serveFamily(t, "kokoro", "kokoro-0.1-1", tarball, sha256Hex(tarball), nil)
	f := &Fetcher{Family: "kokoro", Binary: "koko", ManifestURL: manifestURL, CacheDir: t.TempDir()}
	if _, err := f.EnsureSelection(context.Background(), "cpu"); err == nil || !strings.Contains(err.Error(), "no "+exeName("koko")) {
		t.Fatalf("err = %v, want \"tarball contains no koko\"", err)
	}
}

func TestFamilyFetcherLocalBinaryAndNothingConfigured(t *testing.T) {
	bin := filepath.Join(t.TempDir(), "my-koko")
	if err := os.WriteFile(bin, []byte("x"), 0o755); err != nil {
		t.Fatal(err)
	}
	sel, err := (&Fetcher{Family: "kokoro", Binary: "koko", BinaryPath: bin}).EnsureSelection(context.Background(), "cpu")
	if err != nil || sel.Path != bin || sel.BuildID != "local-binary" {
		t.Fatalf("local binary: %+v, %v", sel, err)
	}
	_, err = (&Fetcher{Family: "kokoro", Binary: "koko", BinaryPath: bin + "-gone"}).EnsureSelection(context.Background(), "cpu")
	if err == nil || !strings.Contains(err.Error(), "runtime.families.kokoro.binary_path") {
		t.Fatalf("missing local binary: err = %v, want the config key", err)
	}
	_, err = (&Fetcher{Family: "kokoro", Binary: "koko"}).EnsureSelection(context.Background(), "cpu")
	if err == nil || !strings.Contains(err.Error(), "runtime.families.kokoro.artifact_manifest_url") {
		t.Fatalf("nothing configured: err = %v, want both config keys", err)
	}
}

// A manifest with no build for this platform is ErrNoBuild for a family
// too, worded for the family.
func TestFamilyFetcherNoBuildForThisPlatform(t *testing.T) {
	man, _ := json.Marshal(ArtifactManifest{RuntimeBuildID: "sdcpp-1-1", Artifacts: []Artifact{{OS: "plan9", Arch: "mips", Accel: "cpu", URL: "http://127.0.0.1:1/x", SHA256: "x"}}})
	mux := http.NewServeMux()
	mux.HandleFunc("/manifest.json", func(w http.ResponseWriter, _ *http.Request) { _, _ = w.Write(man) })
	srv := httptest.NewServer(mux)
	defer srv.Close()
	_, err := (&Fetcher{Family: "sdcpp", Binary: "sd-server", ManifestURL: srv.URL + "/manifest.json"}).Resolve(context.Background(), "cpu")
	if !errors.Is(err, ErrNoBuild) || !strings.HasPrefix(err.Error(), "sdcpp: ") {
		t.Fatalf("err = %v, want ErrNoBuild worded for sdcpp", err)
	}
}

// A speech or image model whose catalog entry names no runtime (or names
// llama.cpp) is refused by the llama.cpp adapter itself, before anything
// is downloaded and whatever the build: llama-server cannot load it.
func TestLlamaCppDoesNotServeMediaModels(t *testing.T) {
	a := &Adapter{Fetcher: &Fetcher{BinaryPath: os.Args[0]}}
	for _, m := range []rt.ModelSpec{rt.MockSpeechSpec(), rt.MockImageSpec()} {
		err := a.SupportsModel(context.Background(), m)
		if !errors.Is(err, rt.ErrUnsupportedModel) || !strings.Contains(err.Error(), "llama.cpp does not serve") {
			t.Errorf("SupportsModel(%s) = %v", m.ID, err)
		}
		if _, err := a.Load(context.Background(), m, rt.ResourceBudget{}); !errors.Is(err, rt.ErrUnsupportedModel) {
			t.Errorf("Load(%s) = %v", m.ID, err)
		}
	}
	if err := a.SupportsModel(context.Background(), rt.ModelSpec{ID: "chat"}); err != nil {
		t.Errorf("a chat model: %v", err)
	}
}
