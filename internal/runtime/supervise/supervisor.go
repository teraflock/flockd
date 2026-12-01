// Package supervise keeps one runtime server child process alive: start,
// health-gate, restart with exponential backoff on crash, graceful stop.
// It began as the llama.cpp adapter's supervisor and is shared by every
// runtime family the daemon runs as a subprocess (SPEC §A1.3: subprocess,
// never cgo): a runtime crash never takes the daemon down.
package supervise

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"net"
	"net/http"
	"os"
	"os/exec"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

// Options describes the child to supervise.
type Options struct {
	// Name is the child as logs and errors call it ("llama-server").
	Name string
	// Prefix opens every error ("llamacpp").
	Prefix string
	Bin    string
	Args   []string
	// Env is added to the daemon's environment for the child; nil = the
	// daemon's environment as it is.
	Env []string
	// URL is the child's base address (http://127.0.0.1:<port>).
	URL string
	// Health reports whether the child is ready to serve. Nil = GET
	// URL/health answers 200.
	Health func(ctx context.Context) error
	// StartTimeout bounds the wait for the first healthy answer, and for
	// each one after a restart. 0 = 120 s.
	StartTimeout time.Duration
	Log          *slog.Logger
}

// Supervisor owns one child process.
type Supervisor struct {
	name         string
	prefix       string
	bin          string
	args         []string
	env          []string
	url          string // http://127.0.0.1:<port>
	log          *slog.Logger
	client       *http.Client
	startTimeout time.Duration

	restarts   atomic.Int64
	healthyFn  func(ctx context.Context) error
	backoffMin time.Duration
	backoffMax time.Duration
	// tail keeps the child's last output lines: a runtime that dies while
	// starting says why on stderr, and that is what a failed load reports.
	tail outputTail

	mu    sync.Mutex
	cmd   *exec.Cmd
	guard *childGuard // ties every child's lifetime to ours (Windows job object)
	// exited is closed when the current child has exited, and exitErr is
	// then what Wait returned. One goroutine per child waits for it, so
	// a start can see its child die instead of polling a dead port until
	// the timeout.
	exited  chan struct{}
	exitErr error
	stopped bool
	// supervised: the run loop is running, and closes done when it ends.
	supervised bool
	done       chan struct{} // closed when the run loop exits
	// halt is closed by Stop: it ends the loop's backoff sleep and its
	// wait for a restarted child, which would otherwise poll a child Stop
	// has just killed until the start timeout.
	halt     chan struct{}
	haltOnce sync.Once
}

// New builds a supervisor; nothing runs until Start.
func New(o Options) *Supervisor {
	if o.Log == nil {
		o.Log = slog.Default()
	}
	if o.Name == "" {
		o.Name = "runtime"
	}
	if o.Prefix == "" {
		o.Prefix = "supervise"
	}
	if o.StartTimeout <= 0 {
		o.StartTimeout = 120 * time.Second
	}
	s := &Supervisor{
		name:         o.Name,
		prefix:       o.Prefix,
		bin:          o.Bin,
		args:         o.Args,
		env:          o.Env,
		url:          o.URL,
		log:          o.Log,
		client:       &http.Client{Timeout: 5 * time.Second},
		startTimeout: o.StartTimeout,
		backoffMin:   time.Second,
		backoffMax:   30 * time.Second,
		done:         make(chan struct{}),
		halt:         make(chan struct{}),
	}
	s.healthyFn = o.Health
	if s.healthyFn == nil {
		s.healthyFn = s.CheckHealth
	}
	return s
}

// Start launches the child and blocks until it reports healthy (or ctx ends).
// It then keeps supervising in the background.
func (s *Supervisor) Start(ctx context.Context) error {
	if err := s.spawn(); err != nil {
		return err
	}
	if err := s.waitHealthy(ctx, s.startTimeout); err != nil {
		s.abandon()
		return fmt.Errorf("%s: %s never became healthy: %w", s.prefix, s.name, err)
	}
	s.mu.Lock()
	s.supervised = true
	s.mu.Unlock()
	go s.superviseLoop()
	return nil
}

func (s *Supervisor) spawn() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.stopped {
		return fmt.Errorf("%s: supervisor stopped", s.prefix)
	}
	// The child's lifetime belongs to Stop() (SIGTERM, grace, SIGKILL) and
	// the supervise loop, not to any caller's context — a cancellable
	// context here would SIGKILL the runtime the moment the request that
	// happened to spawn it ended. Background is deliberate.
	cmd := exec.CommandContext(context.Background(), s.bin, s.args...) //nolint:gosec // pinned, SHA-verified binary
	if len(s.env) > 0 {
		cmd.Env = append(os.Environ(), s.env...)
	}
	out := childWriter{s: s}
	cmd.Stdout = out
	cmd.Stderr = out
	cmd.SysProcAttr = childSysProcAttr()
	if err := cmd.Start(); err != nil {
		return fmt.Errorf("%s: start %s: %w", s.prefix, s.name, err)
	}
	s.cmd = cmd
	// One guard per supervisor, created on first spawn and closed by
	// Stop(); a respawned child joins the same job. Failure is a warning:
	// the guard is a safety net for daemon crashes, not the stop path.
	if s.guard == nil {
		g, err := newChildGuard()
		if err != nil {
			s.log.Warn(s.name+" child guard unavailable; an orphan may survive a daemon crash", "err", err)
		}
		s.guard = g
	}
	if err := s.guard.adopt(cmd); err != nil {
		s.log.Warn(s.name+" not adopted by child guard", "pid", cmd.Process.Pid, "err", err)
	}
	s.log.Info(s.name+" started", "pid", cmd.Process.Pid, "url", s.url)
	// Wait only after the guard has adopted the child: on Windows adopt
	// uses the process handle, which Wait releases when the child exits.
	exited := make(chan struct{})
	s.exited, s.exitErr = exited, nil
	go func() {
		err := cmd.Wait()
		s.mu.Lock()
		if s.exited == exited {
			s.exitErr = err
		}
		s.mu.Unlock()
		close(exited)
	}()
	return nil
}

func (s *Supervisor) superviseLoop() {
	defer close(s.done)
	backoff := s.backoffMin
	for {
		s.mu.Lock()
		cmd, exited, stopped := s.cmd, s.exited, s.stopped
		s.mu.Unlock()
		if stopped || cmd == nil {
			return
		}

		started := time.Now()
		<-exited

		s.mu.Lock()
		stopped = s.stopped
		err := s.exitErr
		s.mu.Unlock()
		if stopped {
			return
		}

		s.log.Warn(s.name+" exited unexpectedly, restarting", "err", err, "uptime", time.Since(started))
		if time.Since(started) > time.Minute {
			backoff = s.backoffMin // healthy for a while: reset backoff
		}
		select {
		case <-time.After(backoff):
		case <-s.halt:
			return
		}
		backoff = min(backoff*2, s.backoffMax)

		if err := s.spawn(); err != nil {
			s.log.Error(s.name+" respawn failed", "err", err)
			return
		}
		s.restarts.Add(1)
		if err := s.waitHealthy(context.Background(), s.startTimeout); err != nil && !errors.Is(err, errStopped) {
			s.log.Error("restarted "+s.name+" unhealthy", "err", err)
		}
	}
}

func (s *Supervisor) waitHealthy(ctx context.Context, timeout time.Duration) error {
	deadline := time.Now().Add(timeout)
	s.mu.Lock()
	exited := s.exited
	s.mu.Unlock()
	for {
		err := s.healthyFn(ctx)
		if err == nil {
			return nil
		}
		// A check that says waiting cannot help ends the wait.
		var fatal *FatalError
		if errors.As(err, &fatal) {
			return fatal.Err
		}
		if time.Now().After(deadline) {
			return fmt.Errorf("health check timed out after %s", timeout)
		}
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-s.halt:
			return errStopped
		case <-exited:
			// The child is gone: no port will ever answer. (A server
			// that cannot bind its port may say so and exit 0.)
			s.mu.Lock()
			exitErr := s.exitErr
			s.mu.Unlock()
			return &ExitedError{Err: exitErr}
		case <-time.After(250 * time.Millisecond):
		}
	}
}

// ErrExited is why a start failed when the child exited before it was
// healthy. Test with errors.Is; the error itself is an *ExitedError.
var ErrExited = errors.New("it exited")

// ExitedError is a child that exited before it was healthy. Err is what
// Wait returned: nil for a child that exited with status 0, as a server
// does that could not bind its port and did not think it worth an error.
type ExitedError struct{ Err error }

func (e *ExitedError) Error() string {
	if e.Err == nil {
		return "it exited with status 0"
	}
	return "it exited: " + e.Err.Error()
}

// Is makes errors.Is(err, ErrExited) true.
func (*ExitedError) Is(target error) bool { return target == ErrExited }

// Clean reports an exit with status 0.
func (e *ExitedError) Clean() bool { return e.Err == nil }

// FatalError, returned by a health check, ends the wait for a healthy
// child at once: the check knows that waiting cannot help (the port is
// answered by another process).
type FatalError struct{ Err error }

func (e *FatalError) Error() string { return e.Err.Error() }
func (e *FatalError) Unwrap() error { return e.Err }

// Fatal wraps err as a FatalError.
func Fatal(err error) error { return &FatalError{Err: err} }

// CheckHealth is the default health check: GET URL/health answers 200.
func (s *Supervisor) CheckHealth(ctx context.Context) error {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, s.url+"/health", nil)
	if err != nil {
		return err
	}
	resp, err := s.client.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("health: status %s", resp.Status)
	}
	return nil
}

// errStopped ends a health wait that Stop interrupted.
var errStopped = errors.New("supervisor stopped")

// PID returns the live child's pid, 0 when none.
func (s *Supervisor) PID() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.cmd == nil || s.cmd.Process == nil {
		return 0
	}
	return s.cmd.Process.Pid
}

// Restarts counts the respawns after a crash.
func (s *Supervisor) Restarts() int { return int(s.restarts.Load()) }

// Tail is the child's most recent output, for a load that failed.
func (s *Supervisor) Tail() string { return s.tail.String() }

// Kill ends the running child without stopping the supervisor: the
// supervise loop sees it exit and starts a fresh one. It is how work is
// stopped on a runtime that cannot abort a request any other way.
func (s *Supervisor) Kill() {
	s.mu.Lock()
	cmd, stopped := s.cmd, s.stopped
	s.mu.Unlock()
	if stopped || cmd == nil || cmd.Process == nil {
		return
	}
	_ = cmd.Process.Kill()
}

// Stop terminates the child gracefully: terminate() (SIGTERM; a console
// break on Windows, or nothing without a console), then Kill after 5s,
// on every platform. Closing the guard last kills anything still in the
// job on Windows and is a no-op elsewhere.
func (s *Supervisor) Stop(ctx context.Context) {
	s.mu.Lock()
	s.stopped = true
	cmd, guard, supervised := s.cmd, s.guard, s.supervised
	s.mu.Unlock()
	s.haltOnce.Do(func() { close(s.halt) })
	if cmd == nil || cmd.Process == nil {
		return
	}
	// With a run loop, wait for the loop to end; without one (a child that
	// never became healthy), for the child itself.
	exited := s.done
	if !supervised {
		s.mu.Lock()
		exited = s.exited
		s.mu.Unlock()
	}
	_ = terminate(cmd)
	killTimer := time.AfterFunc(5*time.Second, func() { _ = cmd.Process.Kill() })
	select {
	case <-exited:
	case <-ctx.Done():
		_ = cmd.Process.Kill()
	case <-time.After(6 * time.Second):
	}
	killTimer.Stop()
	_ = guard.Close()
}

// abandon stops a child that never became healthy. It is serving
// nothing, so there is nothing to drain: kill it at once and wait for it
// to exit, instead of Stop's grace period. On Windows without a console
// Stop has no signal to send and would wait the whole grace before
// killing, which made every failed start cost five seconds.
func (s *Supervisor) abandon() {
	s.mu.Lock()
	cmd, exited := s.cmd, s.exited
	s.mu.Unlock()
	if cmd != nil && cmd.Process != nil {
		_ = cmd.Process.Kill()
		if exited != nil {
			select {
			case <-exited:
			case <-time.After(5 * time.Second):
			}
		}
	}
	s.Stop(context.Background())
}

// EphemeralPort asks the kernel for a free loopback port. Inherently a small
// TOCTOU race, but standard practice for supervising servers that pick their
// own listener from a --port flag.
func EphemeralPort() (int, error) {
	l, err := (&net.ListenConfig{}).Listen(context.Background(), "tcp", "127.0.0.1:0")
	if err != nil {
		return 0, fmt.Errorf("supervise: reserve port: %w", err)
	}
	port := l.Addr().(*net.TCPAddr).Port
	_ = l.Close()
	return port, nil
}

// childWriter sends the child's output to the debug log and the tail.
type childWriter struct{ s *Supervisor }

func (w childWriter) Write(p []byte) (int, error) {
	w.s.log.Log(context.Background(), slog.LevelDebug, w.s.name, "out", string(p))
	w.s.tail.add(p)
	return len(p), nil
}

// tailBytes bounds what Tail keeps: enough for a runtime's last error
// lines, not its model-loading chatter.
const tailBytes = 2048

type outputTail struct {
	mu  sync.Mutex
	buf []byte
}

func (t *outputTail) add(p []byte) {
	t.mu.Lock()
	defer t.mu.Unlock()
	t.buf = append(t.buf, p...)
	if len(t.buf) > tailBytes {
		t.buf = append([]byte(nil), t.buf[len(t.buf)-tailBytes:]...)
	}
}

func (t *outputTail) String() string {
	t.mu.Lock()
	defer t.mu.Unlock()
	return strings.TrimSpace(string(t.buf))
}
