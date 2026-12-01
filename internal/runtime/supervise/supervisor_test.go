package supervise

import (
	"context"
	"fmt"
	"log/slog"
	"net"
	"net/http"
	"os"
	"strconv"
	"testing"
	"time"
)

// TestMain doubles as the fake llama-server child process: when re-exec'd
// with FLOCKD_FAKE_LLAMA_PORT set, it serves /health on that port until
// killed (the standard helper-process pattern).
func TestMain(m *testing.M) {
	if port := os.Getenv("FLOCKD_FAKE_LLAMA_PORT"); port != "" {
		runFakeLlamaChild(port)
		return
	}
	if port := os.Getenv("FLOCKD_JOB_PARENT_PORT"); port != "" {
		runJobParentHelper(port)
		return
	}
	os.Exit(m.Run())
}

func runFakeLlamaChild(port string) {
	mux := http.NewServeMux()
	mux.HandleFunc("/health", func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte(`{"status":"ok"}`))
	})
	mux.HandleFunc("/die", func(_ http.ResponseWriter, _ *http.Request) {
		os.Exit(3)
	})
	l, err := net.Listen("tcp", "127.0.0.1:"+port)
	if err != nil {
		os.Exit(1)
	}
	_ = http.Serve(l, mux) //nolint:gosec // test helper
	os.Exit(0)
}

// newTestSupervisor re-execs the test binary as the supervised child.
func newTestSupervisor(t *testing.T) (*Supervisor, string) {
	t.Helper()
	port, err := EphemeralPort()
	if err != nil {
		t.Fatal(err)
	}
	url := fmt.Sprintf("http://127.0.0.1:%d", port)
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	s := New(Options{Name: "llama-server", Prefix: "llamacpp", Bin: exe, URL: url, Log: slog.New(slog.NewTextHandler(os.Stderr, &slog.HandlerOptions{Level: slog.LevelWarn}))})
	s.backoffMin = 50 * time.Millisecond
	// exec.Cmd env is inherited from the parent; set the trigger var here
	// and clean it up after.
	t.Setenv("FLOCKD_FAKE_LLAMA_PORT", strconv.Itoa(port))
	return s, url
}

func TestSupervisorStartHealthStop(t *testing.T) {
	s, _ := newTestSupervisor(t)
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	if err := s.Start(ctx); err != nil {
		t.Fatal(err)
	}
	if err := s.CheckHealth(ctx); err != nil {
		t.Fatalf("health after start: %v", err)
	}
	s.Stop(ctx)
	select {
	case <-s.done:
	case <-time.After(10 * time.Second):
		t.Fatal("supervisor loop did not exit after stop")
	}
	if err := s.CheckHealth(context.Background()); err == nil {
		t.Fatal("child still serving after stop")
	}
}

func TestSupervisorRestartsOnCrash(t *testing.T) {
	s, url := newTestSupervisor(t)
	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
	defer cancel()
	if err := s.Start(ctx); err != nil {
		t.Fatal(err)
	}
	defer s.Stop(context.Background())

	// Ask the child to crash itself.
	_, _ = http.Get(url + "/die")

	deadline := time.Now().Add(30 * time.Second)
	for {
		if s.restarts.Load() >= 1 && s.CheckHealth(ctx) == nil {
			return // restarted and healthy again
		}
		if time.Now().After(deadline) {
			t.Fatalf("child not restarted: restarts=%d", s.restarts.Load())
		}
		time.Sleep(100 * time.Millisecond)
	}
}
