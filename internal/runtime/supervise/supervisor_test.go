package supervise

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"net"
	"net/http"
	"os"
	"strconv"
	"strings"
	"sync/atomic"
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

// Stopping right after a crash-restart, while the loop is still waiting
// for the new child to answer, must not cost the whole grace period: the
// loop used to keep polling the child Stop had just killed until the
// start timeout, so Stop gave up waiting for it after six seconds.
func TestStopIsPromptWhileARestartIsSettling(t *testing.T) {
	s, url := newTestSupervisor(t)
	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
	defer cancel()
	// After the crash the restarted child is never "healthy" for the loop,
	// as it is in the first quarter second after any respawn.
	var crashed atomic.Bool
	s.healthyFn = func(ctx context.Context) error {
		if crashed.Load() {
			return fmt.Errorf("not yet")
		}
		return s.CheckHealth(ctx)
	}
	if err := s.Start(ctx); err != nil {
		t.Fatal(err)
	}
	crashed.Store(true)
	_, _ = http.Get(url + "/die")
	deadline := time.Now().Add(30 * time.Second)
	for s.Restarts() < 1 {
		if time.Now().After(deadline) {
			t.Fatal("child not restarted")
		}
		time.Sleep(20 * time.Millisecond)
	}
	start := time.Now()
	s.Stop(context.Background())
	if took := time.Since(start); took > 3*time.Second {
		t.Fatalf("Stop took %s", took)
	}
	select {
	case <-s.done:
	case <-time.After(3 * time.Second):
		t.Fatal("supervise loop still running after Stop")
	}
}

// A child that never became healthy has no loop to reap it: Start's own
// clean-up must not wait out the grace period for a process that is
// already gone, and the error names the child.
func TestStartFailureIsPromptAndNamesTheChild(t *testing.T) {
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	// No FLOCKD_FAKE_LLAMA_PORT: the child is the test binary asked to run
	// no tests, which exits at once and never serves /health.
	s := New(Options{Name: "llama-server", Prefix: "llamacpp", Bin: exe, Args: []string{"-test.run=^$"},
		URL: "http://127.0.0.1:1", StartTimeout: 30 * time.Second,
		Log: slog.New(slog.NewTextHandler(os.Stderr, &slog.HandlerOptions{Level: slog.LevelError}))})
	start := time.Now()
	err = s.Start(context.Background())
	// The child is gone long before the 30 s it was given: the start says
	// so at once instead of polling a dead port.
	if err == nil || !errors.Is(err, ErrExited) || !strings.HasPrefix(err.Error(), "llamacpp: llama-server never became healthy: it exited") {
		t.Fatalf("err = %v", err)
	}
	if took := time.Since(start); took > 4*time.Second {
		t.Fatalf("a failed start took %s", took)
	}
	if !strings.Contains(s.Tail(), "no tests to run") && !strings.Contains(s.Tail(), "PASS") {
		t.Errorf("the child's output was not kept: %q", s.Tail())
	}
}

// Kill ends the running child and the loop starts a fresh one.
func TestKillRestartsTheChild(t *testing.T) {
	s, _ := newTestSupervisor(t)
	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
	defer cancel()
	if err := s.Start(ctx); err != nil {
		t.Fatal(err)
	}
	defer s.Stop(context.Background())
	first := s.PID()
	s.Kill()
	deadline := time.Now().Add(30 * time.Second)
	for s.Restarts() < 1 || s.PID() == first || s.CheckHealth(ctx) != nil {
		if time.Now().After(deadline) {
			t.Fatalf("no fresh healthy child: restarts=%d pid %d (was %d)", s.Restarts(), s.PID(), first)
		}
		time.Sleep(50 * time.Millisecond)
	}
}

// A child that stays up and never answers is given its whole start
// timeout, and no more.
func TestStartTimesOutOnAChildThatNeverAnswers(t *testing.T) {
	s, _ := newTestSupervisor(t)
	s.startTimeout = 400 * time.Millisecond
	s.healthyFn = func(context.Context) error { return fmt.Errorf("not yet") }
	start := time.Now()
	err := s.Start(context.Background())
	if err == nil || err.Error() != "llamacpp: llama-server never became healthy: health check timed out after 400ms" {
		t.Fatalf("err = %v", err)
	}
	if took := time.Since(start); took < 400*time.Millisecond || took > 5*time.Second {
		t.Fatalf("the start took %s", took)
	}
	if s.PID() != 0 && s.CheckHealth(context.Background()) == nil {
		t.Error("the child still serves after a failed start")
	}
}

// A health check that knows waiting cannot help (another process answers
// on the port) ends the start at once, with its reason.
func TestFatalHealthErrorEndsTheStart(t *testing.T) {
	s, _ := newTestSupervisor(t)
	s.startTimeout = 30 * time.Second
	notOurs := errors.New("another process answers on the port")
	s.healthyFn = func(context.Context) error { return Fatal(notOurs) }
	start := time.Now()
	err := s.Start(context.Background())
	if !errors.Is(err, notOurs) {
		t.Fatalf("err = %v, want the check's own reason", err)
	}
	if took := time.Since(start); took > 4*time.Second {
		t.Fatalf("the start took %s", took)
	}
}
