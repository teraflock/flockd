package models

import (
	"bytes"
	"context"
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

// countingServer serves blobs and counts requests per file name. fail,
// when set, names a file it answers 500 for.
type countingServer struct {
	*httptest.Server
	mu   sync.Mutex
	hits map[string]int
	fail atomic.Value // string
}

func newCountingServer(t *testing.T, blobs map[string][]byte) *countingServer {
	t.Helper()
	cs := &countingServer{hits: map[string]int{}}
	cs.fail.Store("")
	cs.Server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		name := strings.TrimPrefix(r.URL.Path, "/")
		cs.mu.Lock()
		cs.hits[name]++
		cs.mu.Unlock()
		if cs.fail.Load().(string) == name {
			http.Error(w, "upstream is down", http.StatusInternalServerError)
			return
		}
		blob, ok := blobs[name]
		if !ok {
			http.NotFound(w, r)
			return
		}
		_, _ = w.Write(blob)
	}))
	t.Cleanup(cs.Close)
	return cs
}

func (cs *countingServer) fetched(name string) int {
	cs.mu.Lock()
	defer cs.mu.Unlock()
	return cs.hits[name]
}

// visionSpecs is one model as the catalog had it (one file, text only)
// and as it is after its projector is catalogued: same id, same sha256.
func visionSpecs(srvURL string, blobs map[string][]byte) (textOnly, withProjector *typesv1.ModelSpec) {
	weights := bytes.Repeat([]byte("w"), 9000)
	projector := []byte("projector weights")
	blobs["Qwen-VL-Q4_K_M.gguf"] = weights
	blobs["mmproj-Qwen-VL-F16.gguf"] = projector
	textOnly = &typesv1.ModelSpec{Id: "qwen-vl-q4_k_m", ArtifactUrl: srvURL + "/Qwen-VL-Q4_K_M.gguf",
		Sha256: shaOf(weights), SizeBytes: uint64(len(weights))}
	withProjector = &typesv1.ModelSpec{Id: textOnly.Id, ArtifactUrl: textOnly.ArtifactUrl,
		Sha256: textOnly.Sha256, SizeBytes: textOnly.SizeBytes,
		Mmproj: &typesv1.ArtifactPart{Url: srvURL + "/mmproj-Qwen-VL-F16.gguf", Sha256: shaOf(projector), SizeBytes: uint64(len(projector))}}
	return textOnly, withProjector
}

// A node holds a vision-language model that was catalogued text only, as
// one file. The catalog then pins its projector. The node fetches the
// projector and nothing else: the weights it already verified are moved
// into the new layout, not downloaded again, and the entry keeps its
// owner and its pin.
func TestACataloguedProjectorIsFetchedWithoutTheWeights(t *testing.T) {
	blobs := map[string][]byte{}
	srv := newCountingServer(t, blobs)
	textOnly, withProjector := visionSpecs(srv.URL, blobs)
	dir := t.TempDir()
	m, err := NewManager(dir, 0, quietLog())
	if err != nil {
		t.Fatal(err)
	}
	before, err := m.EnsureArtifact(context.Background(), textOnly, OriginMesh)
	if err != nil || before.MmprojPath != "" || before.Path != filepath.Join(dir, "qwen-vl-q4_k_m.gguf") {
		t.Fatalf("text-only artifact: %+v %v", before, err)
	}
	if err := m.Pin("qwen-vl-q4_k_m", true); err != nil {
		t.Fatal(err)
	}

	after, err := m.EnsureArtifact(context.Background(), withProjector, OriginMesh)
	if err != nil {
		t.Fatal(err)
	}
	wantDir := filepath.Join(dir, "qwen-vl-q4_k_m")
	if after.Path != filepath.Join(wantDir, "Qwen-VL-Q4_K_M.gguf") || after.MmprojPath != filepath.Join(wantDir, "mmproj-Qwen-VL-F16.gguf") {
		t.Fatalf("artifact after the catalog change: %+v", after)
	}
	if n := srv.fetched("Qwen-VL-Q4_K_M.gguf"); n != 1 {
		t.Fatalf("the weights were fetched %d times; they were already on disk", n)
	}
	if n := srv.fetched("mmproj-Qwen-VL-F16.gguf"); n != 1 {
		t.Fatalf("the projector was fetched %d times, want once", n)
	}
	for path, want := range map[string][]byte{after.Path: blobs["Qwen-VL-Q4_K_M.gguf"], after.MmprojPath: blobs["mmproj-Qwen-VL-F16.gguf"]} {
		if got, err := os.ReadFile(path); err != nil || !bytes.Equal(got, want) {
			t.Fatalf("%s: %v", path, err)
		}
	}
	if _, err := os.Stat(before.Path); !os.IsNotExist(err) {
		t.Fatalf("the old single file is still there: %v", err)
	}
	if m.Origin("qwen-vl-q4_k_m") != OriginMesh {
		t.Errorf("origin = %q, want mesh", m.Origin("qwen-vl-q4_k_m"))
	}
	rows := m.List()
	if len(rows) != 1 || rows[0].State != StateReady || !rows[0].Pinned ||
		rows[0].SizeBytes != int64(len(blobs["Qwen-VL-Q4_K_M.gguf"])+len(blobs["mmproj-Qwen-VL-F16.gguf"])) {
		t.Fatalf("entry after: %+v", rows)
	}
	if err := m.Verify("qwen-vl-q4_k_m"); err != nil {
		t.Fatalf("Verify after the move: %v", err)
	}

	// The next load is an ordinary cache hit, and so is the next start.
	again, err := m.EnsureArtifact(context.Background(), withProjector, OriginMesh)
	if err != nil || again.Path != after.Path || again.MmprojPath != after.MmprojPath {
		t.Fatalf("second ensure: %+v %v", again, err)
	}
	m2, err := NewManager(dir, 0, quietLog())
	if err != nil {
		t.Fatal(err)
	}
	restarted, err := m2.EnsureArtifact(context.Background(), withProjector, OriginMesh)
	if err != nil || restarted.MmprojPath != after.MmprojPath {
		t.Fatalf("after a restart: %+v %v", restarted, err)
	}
	if srv.fetched("Qwen-VL-Q4_K_M.gguf") != 1 || srv.fetched("mmproj-Qwen-VL-F16.gguf") != 1 {
		t.Fatal("a cache hit fetched something")
	}
}

// If the projector cannot be fetched the node keeps what it had: the
// model still loads, text only, from the file that was there. It is not
// left without a model because the catalog gained a file. The next load
// tries again and succeeds.
func TestAProjectorThatCannotBeFetchedLeavesTheModelServable(t *testing.T) {
	blobs := map[string][]byte{}
	srv := newCountingServer(t, blobs)
	textOnly, withProjector := visionSpecs(srv.URL, blobs)
	dir := t.TempDir()
	m, err := NewManager(dir, 0, quietLog())
	if err != nil {
		t.Fatal(err)
	}
	m.DownloadMaxAttempts = 1
	before, err := m.EnsureArtifact(context.Background(), textOnly, OriginOperator)
	if err != nil {
		t.Fatal(err)
	}

	srv.fail.Store("mmproj-Qwen-VL-F16.gguf")
	got, err := m.EnsureArtifact(context.Background(), withProjector, OriginOperator)
	if err != nil {
		t.Fatalf("a failed projector fetch failed the load: %v", err)
	}
	if got.Path != before.Path || got.MmprojPath != "" {
		t.Fatalf("artifact after a failed fetch: %+v, want the old file and no projector", got)
	}
	if b, err := os.ReadFile(before.Path); err != nil || !bytes.Equal(b, blobs["Qwen-VL-Q4_K_M.gguf"]) {
		t.Fatalf("the weights were disturbed: %v", err)
	}
	if rows := m.List(); len(rows) != 1 || rows[0].State != StateReady {
		t.Fatalf("entry after a failed fetch: %+v", rows)
	}

	srv.fail.Store("")
	got, err = m.EnsureArtifact(context.Background(), withProjector, OriginOperator)
	if err != nil || got.MmprojPath == "" {
		t.Fatalf("retry: %+v %v", got, err)
	}
	if n := srv.fetched("Qwen-VL-Q4_K_M.gguf"); n != 1 {
		t.Fatalf("the weights were fetched %d times", n)
	}
}

// The other direction: the catalog drops a projector. The weights move
// back to the single-file layout and the projector is removed.
func TestADroppedProjectorGoesBackToOneFile(t *testing.T) {
	blobs := map[string][]byte{}
	srv := newCountingServer(t, blobs)
	textOnly, withProjector := visionSpecs(srv.URL, blobs)
	dir := t.TempDir()
	m, err := NewManager(dir, 0, quietLog())
	if err != nil {
		t.Fatal(err)
	}
	if _, err := m.EnsureArtifact(context.Background(), withProjector, OriginOperator); err != nil {
		t.Fatal(err)
	}
	got, err := m.EnsureArtifact(context.Background(), textOnly, OriginOperator)
	if err != nil || got.MmprojPath != "" || got.Path != filepath.Join(dir, "qwen-vl-q4_k_m.gguf") {
		t.Fatalf("artifact: %+v %v", got, err)
	}
	if _, err := os.Stat(filepath.Join(dir, "qwen-vl-q4_k_m")); !os.IsNotExist(err) {
		t.Fatalf("the model directory is still there: %v", err)
	}
	if n := srv.fetched("Qwen-VL-Q4_K_M.gguf"); n != 1 {
		t.Fatalf("the weights were fetched %d times", n)
	}
	if err := m.Verify("qwen-vl-q4_k_m"); err != nil {
		t.Fatal(err)
	}
}
