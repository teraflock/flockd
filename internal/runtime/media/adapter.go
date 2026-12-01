package media

import (
	"bytes"
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"time"

	"github.com/teraflock/flockd/internal/memory"
	rt "github.com/teraflock/flockd/internal/runtime"
	"github.com/teraflock/flockd/internal/runtime/llamacpp"
	"github.com/teraflock/flockd/internal/runtime/supervise"
)

// Adapter implements runtime.Runtime for one media runtime family.
type Adapter struct {
	Desc Descriptor
	// Fetcher resolves the family's server binary: the configured local
	// one, or the pinned build from the family's manifest, fetched and
	// verified the first time a model of the family is loaded.
	Fetcher *llamacpp.Fetcher
	// Accels is the accelerator preference chain (hardware.AccelPreference).
	Accels []string
	Log    *slog.Logger
	// KeyDir is where the per-load API key files are kept: a directory
	// only this user can enter (the daemon's data dir). "" = the system's
	// temporary directory, for tests.
	KeyDir string
	// ProgressInterval is how often a request with nothing to send yet
	// reports progress; 0 = rt.MediaProgressInterval.
	ProgressInterval time.Duration
}

func (a *Adapter) logger() *slog.Logger {
	if a.Log != nil {
		return a.Log
	}
	return slog.Default()
}

// Resolve reports the build of the family this node would run, without
// downloading it: what the daemon advertises in
// CapabilityProfile.runtimes. An error means the node cannot run the
// family (no build for this platform, a manifest it cannot trust).
func (a *Adapter) Resolve(ctx context.Context) (buildID string, err error) {
	sel, err := a.Fetcher.Resolve(ctx, a.Accels...)
	if err != nil {
		return "", err
	}
	return sel.BuildID, nil
}

// checkKind refuses a model the family does not serve.
func (a *Adapter) checkKind(m rt.ModelSpec) error {
	kind := m.MediaKind()
	if kind == 0 || !a.Desc.serves(kind) {
		return fmt.Errorf("%w: %s is a %s model, which the %s runtime does not serve", rt.ErrUnsupportedModel, m.ID, m.ServedKind(), a.Desc.Family)
	}
	return nil
}

// SupportsModel implements runtime.ModelSupporter: before anything is
// downloaded for a model, the family must serve its kind and have a build
// for this machine. The build itself is not fetched here.
func (a *Adapter) SupportsModel(ctx context.Context, m rt.ModelSpec) error {
	if err := a.checkKind(m); err != nil {
		return err
	}
	_, err := a.Fetcher.Resolve(ctx, a.Accels...)
	return err
}

// PrepareRuntime implements runtime.RuntimePreparer: the family's build
// is fetched and verified here, ahead of Load, which then finds it cached.
func (a *Adapter) PrepareRuntime(ctx context.Context, m rt.ModelSpec) error {
	if err := a.checkKind(m); err != nil {
		return err
	}
	_, err := a.Fetcher.EnsureSelection(ctx, a.Accels...)
	return err
}

// Load fetches and verifies the family's build if this is the first model
// of the family, starts the server on a loopback port with the model's
// files, waits for it to be healthy and returns the serving instance.
func (a *Adapter) Load(ctx context.Context, m rt.ModelSpec, res rt.ResourceBudget) (rt.Instance, error) {
	if err := a.checkKind(m); err != nil {
		return nil, err
	}
	sel, err := a.Fetcher.EnsureSelection(ctx, a.Accels...)
	if err != nil {
		return nil, err
	}
	var inst *instance
	for attempt := 1; ; attempt++ {
		inst, err = a.start(ctx, sel, m, res)
		if err == nil {
			break
		}
		// A server that found its port taken (it exits quietly, or shares
		// the port with whoever had it) is started again on another port.
		// Anything else is the model or the runtime, and trying again
		// would fail the same way.
		if attempt == startAttempts || !portTrouble(err) {
			return nil, err
		}
		a.logger().Warn("runtime did not get its port; starting it on another", "runtime", a.Desc.Family, "model", m.ID, "attempt", attempt, "err", err)
	}
	if err := inst.warmUp(ctx); err != nil {
		_ = inst.Shutdown(context.Background())
		return nil, err
	}
	return inst, nil
}

// startAttempts is how many ports a load tries before it gives up.
const startAttempts = 3

// errForeignServer is the health check's verdict on a port that answers
// but does not know this load's key: another process has it.
var errForeignServer = errors.New("another process answers on the runtime's port (it does not know this server's key)")

// portTrouble reports whether a failed start was the port's fault.
func portTrouble(err error) bool {
	var exited *supervise.ExitedError
	return errors.Is(err, errForeignServer) || (errors.As(err, &exited) && exited.Clean())
}

// start launches the family's server for m on a fresh loopback port and
// waits for it to be healthy.
func (a *Adapter) start(ctx context.Context, sel llamacpp.Selection, m rt.ModelSpec, res rt.ResourceBudget) (*instance, error) {
	port, err := supervise.EphemeralPort()
	if err != nil {
		return nil, fmt.Errorf("%s: %w", a.Desc.Family, err)
	}
	inst := &instance{
		desc:          a.Desc,
		spec:          m,
		buildID:       sel.BuildID,
		baseURL:       fmt.Sprintf("http://127.0.0.1:%d", port),
		client:        &http.Client{}, // no timeout: a generation takes minutes; ctx governs
		log:           a.logger().With("model", m.ID, "runtime", a.Desc.Family, "runtime_build", sel.BuildID),
		progressEvery: a.ProgressInterval,
	}
	inst.life, inst.endAll = context.WithCancel(context.Background())
	if inst.progressEvery <= 0 {
		inst.progressEvery = rt.MediaProgressInterval
	}
	if n := a.Desc.MaxConcurrent; n > 0 {
		inst.sem = make(chan struct{}, n)
	}
	launch := Launch{Model: m, Host: "127.0.0.1", Port: port, Accel: sel.Accel, Budget: res}
	if a.Desc.BearerAuth {
		if err := inst.makeKey(a.KeyDir); err != nil {
			return nil, fmt.Errorf("%s: %w", a.Desc.Family, err)
		}
		launch.APIKey, launch.APIKeyFile = inst.apiKey, filepath.Join(inst.keyDir, keyFileName)
	}
	args, err := a.Desc.Args(launch)
	if err == nil && a.Desc.Vet != nil {
		err = a.Desc.Vet(m)
	}
	if err != nil {
		inst.dropKey()
		return nil, fmt.Errorf("%s: %s: %w", a.Desc.Family, m.ID, err)
	}
	var env []string
	if a.Desc.Env != nil {
		env = a.Desc.Env(launch)
	}
	inst.sup = supervise.New(supervise.Options{
		Name: a.Desc.Binary, Prefix: a.Desc.Family, Bin: sel.Path, Args: args, Env: env,
		URL: inst.baseURL, Health: inst.startHealth, StartTimeout: a.Desc.StartTimeout, Log: inst.log,
	})
	if err := inst.sup.Start(ctx); err != nil {
		inst.dropKey()
		// The runtime's own last words are the useful part: a server that
		// exits while loading says why on stderr.
		if tail := inst.sup.Tail(); tail != "" {
			return nil, fmt.Errorf("%w; its last output: %s", err, tail)
		}
		return nil, err
	}
	return inst, nil
}

// keyFileName is the file of Launch.APIKeyFile inside its private
// directory.
const keyFileName = "api-key"

// makeKey makes the instance's key and the file that hands it to the
// server: in a directory of its own that only this user can enter.
func (i *instance) makeKey(parent string) error {
	buf := make([]byte, 24)
	if _, err := rand.Read(buf); err != nil {
		return fmt.Errorf("api key: %w", err)
	}
	if parent != "" {
		// The key lives as long as the instance (a restarted server reads
		// it again): not in a shared temporary directory, where a cleaner
		// may remove it and others can at least see that it exists.
		if err := os.MkdirAll(parent, 0o700); err != nil {
			return fmt.Errorf("api key: %w", err)
		}
	}
	dir, err := os.MkdirTemp(parent, "flockd-"+i.desc.Family+"-")
	if err != nil {
		return fmt.Errorf("api key: %w", err)
	}
	key := hex.EncodeToString(buf)
	if err := os.WriteFile(filepath.Join(dir, keyFileName), []byte(key+"\n"), 0o600); err != nil {
		_ = os.RemoveAll(dir)
		return fmt.Errorf("api key: %w", err)
	}
	i.apiKey, i.keyDir = key, dir
	return nil
}

// dropKey removes the key file. The server read it when it started; a
// restarted server reads it again, so it lives as long as the instance.
func (i *instance) dropKey() {
	if i.keyDir != "" {
		_ = os.RemoveAll(i.keyDir)
		i.keyDir = ""
	}
}

// warmUp runs the family's warm-up generation, if it has one, so that
// Load returns with the weights in memory.
func (i *instance) warmUp(ctx context.Context) error {
	if i.desc.WarmUp == nil || i.spec.Image == nil {
		return nil
	}
	req := i.desc.WarmUp(i.spec)
	if req == nil {
		return nil
	}
	start := time.Now()
	stream, err := i.paint(ctx, req)
	if err == nil {
		_, err = rt.DrainMedia(stream)
	}
	if err != nil {
		return fmt.Errorf("%s: %s: the warm-up generation failed: %w", i.desc.Family, i.spec.ID, err)
	}
	i.log.Info("model warmed up", "took", time.Since(start).Round(time.Millisecond))
	return nil
}

type instance struct {
	desc    Descriptor
	spec    rt.ModelSpec
	buildID string
	// sup is nil only in tests that point an instance at a server they
	// run themselves.
	sup           *supervise.Supervisor
	baseURL       string
	client        *http.Client
	log           *slog.Logger
	progressEvery time.Duration
	// apiKey is sent as a bearer token with every request ("" = none);
	// keyDir holds the file the server reads it from.
	apiKey string
	keyDir string
	// sem holds one token per request the runtime is working on (nil =
	// no limit).
	sem chan struct{}
	// life ends when the instance shuts down: every request in flight is
	// then cancelled at the runtime before the process is stopped.
	life   context.Context
	endAll context.CancelFunc

	inflight atomic.Int64
}

// requestContext is ctx, also ended by the instance shutting down.
func (i *instance) requestContext(ctx context.Context) (context.Context, context.CancelFunc) {
	genCtx, cancel := context.WithCancel(ctx)
	if i.life == nil {
		return genCtx, cancel
	}
	stop := context.AfterFunc(i.life, cancel)
	return genCtx, func() { stop(); cancel() }
}

// acquire takes one of the runtime's request slots, reporting progress
// while it waits; false when ctx ended first.
func (i *instance) acquire(ctx context.Context, ch chan<- rt.Chunk) bool {
	if i.sem == nil {
		return true
	}
	tick := time.NewTicker(i.progressEvery)
	defer tick.Stop()
	for {
		select {
		case i.sem <- struct{}{}:
			return true
		case <-ctx.Done():
			return false
		case <-tick.C:
			if !rt.SendChunk(ctx, ch, rt.Chunk{Media: &rt.MediaPiece{}}) {
				return false
			}
		}
	}
}

func (i *instance) release() {
	if i.sem != nil {
		<-i.sem
	}
}

// newRequest builds a request to the runtime, with its key when the
// family uses one.
func (i *instance) newRequest(ctx context.Context, method, path string, body any) (*http.Request, error) {
	var payload io.Reader
	if body != nil {
		buf, err := json.Marshal(body)
		if err != nil {
			return nil, fmt.Errorf("marshal request: %w", err)
		}
		payload = bytes.NewReader(buf)
	}
	req, err := http.NewRequestWithContext(ctx, method, i.baseURL+path, payload)
	if err != nil {
		return nil, fmt.Errorf("build request: %w", err)
	}
	if body != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	if i.apiKey != "" {
		req.Header.Set("Authorization", "Bearer "+i.apiKey)
	}
	return req, nil
}

func (i *instance) healthPath() string {
	if i.desc.HealthPath != "" {
		return i.desc.HealthPath
	}
	return "/health"
}

// startHealth is the supervisor's readiness probe. While a server of
// ours starts, its port refuses connections; a port that answers and
// does not know our key is somebody else's, and no amount of waiting
// makes it ours.
func (i *instance) startHealth(ctx context.Context) error {
	err := i.checkHealth(ctx)
	if errors.Is(err, errForeignServer) {
		return supervise.Fatal(err)
	}
	return err
}

// checkHealth asks the runtime whether it is ready.
func (i *instance) checkHealth(ctx context.Context) error {
	hctx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	req, err := i.newRequest(hctx, http.MethodGet, i.healthPath(), nil)
	if err != nil {
		return err
	}
	resp, err := i.client.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	body, _ := io.ReadAll(io.LimitReader(resp.Body, 64<<10))
	if i.apiKey != "" && (resp.StatusCode == http.StatusUnauthorized || resp.StatusCode == http.StatusForbidden) {
		return errForeignServer
	}
	ok := resp.StatusCode == http.StatusOK
	if i.desc.Healthy != nil {
		ok = i.desc.Healthy(resp.StatusCode, body)
	}
	if !ok {
		return fmt.Errorf("health: status %s", resp.Status)
	}
	return nil
}

func (i *instance) Complete(ctx context.Context, req rt.CompletionRequest) (rt.TokenStream, error) {
	switch {
	case req.Kind == rt.KindSpeech && i.spec.Speech != nil:
		return i.speak(ctx, req.Speech)
	case req.Kind == rt.KindImage && i.spec.Image != nil:
		return i.paint(ctx, req.Image)
	default:
		return nil, fmt.Errorf("%s: %s is a %s model: it does not serve this kind of request", i.desc.Family, i.spec.ID, i.spec.ServedKind())
	}
}

// answer is the runtime's response to one request, or why there is none.
type answer struct {
	resp *http.Response
	err  error
}

// consumer turns the runtime's 200 answer into media pieces and reports
// the usage of what it sent.
type consumer func(ctx context.Context, resp *http.Response, ch chan<- rt.Chunk) (rt.Usage, error)

// run performs one request against the runtime and returns its stream at
// once. The runtime answers when it has done the work (an image) or
// begun to (streamed audio); until then a progress piece goes out every
// progressEvery, and a refusal or failure arrives as the stream's final
// chunk. Closing the stream, or ctx ending, stops the request at the
// runtime.
func (i *instance) run(ctx context.Context, path string, body map[string]any, consume consumer, progress func(context.Context) (int, bool)) rt.TokenStream {
	genCtx, cancel := i.requestContext(ctx)
	ch := make(chan rt.Chunk, 8)
	i.inflight.Add(1)
	go func() {
		defer close(ch)
		defer i.inflight.Add(-1)
		if !i.acquire(genCtx, ch) {
			return
		}
		defer i.release()

		answered := make(chan answer, 1)
		go func() {
			resp, err := i.post(genCtx, path, body)
			answered <- answer{resp, err}
		}()

		tick := time.NewTicker(i.progressEvery)
		defer tick.Stop()
		permille := 0
		var ans answer
	wait:
		for {
			select {
			case ans = <-answered:
				break wait
			case <-tick.C:
				if progress != nil {
					if p, ok := progress(genCtx); ok {
						permille = max(permille, min(p, 1000))
					}
				}
				if !rt.SendChunk(genCtx, ch, rt.Chunk{Media: &rt.MediaPiece{ProgressPermille: permille}}) {
					i.abandon(answered)
					return
				}
			case <-genCtx.Done():
				i.abandon(answered)
				return
			}
		}
		if ans.err != nil {
			if genCtx.Err() != nil {
				i.stopAtRuntime()
				return
			}
			rt.SendChunk(genCtx, ch, rt.MediaError(fmt.Errorf("%s: %s: %w", i.desc.Family, path, ans.err)))
			return
		}
		defer ans.resp.Body.Close()
		if ans.resp.StatusCode != http.StatusOK {
			raw, _ := io.ReadAll(io.LimitReader(ans.resp.Body, 64<<10))
			rt.SendChunk(genCtx, ch, rt.MediaError(i.refusal(path, ans.resp.StatusCode, raw)))
			return
		}
		usage, err := consume(genCtx, ans.resp, ch)
		if err != nil {
			if genCtx.Err() != nil {
				i.stopAtRuntime()
				return
			}
			rt.SendChunk(genCtx, ch, rt.MediaError(fmt.Errorf("%s: %s: %w", i.desc.Family, path, err)))
			return
		}
		rt.SendChunk(genCtx, ch, rt.Chunk{Done: true, FinishReason: "stop", Usage: &usage})
	}()
	return rt.NewChanStream(ch, cancel)
}

// abandon is the end of a request cancelled while the runtime was still
// working on it: the HTTP request is already cancelled (its context is),
// the answer, if one races in, is discarded, and the runtime is stopped
// the way its family needs.
func (i *instance) abandon(answered <-chan answer) {
	i.stopAtRuntime()
	go func() {
		if ans := <-answered; ans.resp != nil {
			_ = ans.resp.Body.Close()
		}
	}()
}

// stopAtRuntime makes sure a cancelled request stops costing the machine.
// Closing the connection (done by the request's context) is enough for a
// runtime that watches for it; one that does not is restarted.
func (i *instance) stopAtRuntime() {
	if i.desc.Cancel != CancelRestart || i.sup == nil {
		return
	}
	i.log.Info("request cancelled: restarting the runtime, which cannot abort a generation", "binary", i.desc.Binary)
	i.sup.Kill()
}

// refusal is the error for a non-2xx answer: an *rt.InvalidInputError
// when the runtime refused the input itself, an ordinary error otherwise.
func (i *instance) refusal(path string, status int, raw []byte) error {
	msg := runtimeErrorMessage(raw)
	if i.desc.ErrorMessage != nil {
		msg = i.desc.ErrorMessage(raw)
	}
	invalid := status == http.StatusBadRequest || status == http.StatusUnprocessableEntity
	if i.desc.InvalidInput != nil {
		invalid = i.desc.InvalidInput(status, raw)
	}
	if invalid {
		if msg == "" {
			msg = "the runtime refused the input"
		}
		return &rt.InvalidInputError{Msg: msg}
	}
	return fmt.Errorf("%s: %s: status %d %s: %s", i.desc.Family, path, status, http.StatusText(status), msg)
}

// runtimeErrorMessage reads the reason out of the error shapes
// OpenAI-style servers use, falling back to the (truncated) body.
func runtimeErrorMessage(raw []byte) string {
	var e struct {
		Error   json.RawMessage `json:"error"`
		Detail  string          `json:"detail"`
		Message string          `json:"message"`
	}
	if json.Unmarshal(raw, &e) == nil {
		var nested struct {
			Message string `json:"message"`
		}
		var plain string
		switch {
		case json.Unmarshal(e.Error, &nested) == nil && nested.Message != "":
			return nested.Message
		case json.Unmarshal(e.Error, &plain) == nil && plain != "":
			return plain
		case e.Detail != "":
			return e.Detail
		case e.Message != "":
			return e.Message
		}
	}
	msg := strings.TrimSpace(string(raw))
	if len(msg) > 512 {
		msg = msg[:512]
	}
	return msg
}

// post sends a JSON request and hands the response to run, whose
// goroutine closes the body.
//
//bodyclose:handled
func (i *instance) post(ctx context.Context, path string, body map[string]any) (*http.Response, error) {
	req, err := i.newRequest(ctx, http.MethodPost, path, body)
	if err != nil {
		return nil, err
	}
	return i.client.Do(req)
}

func (i *instance) Health(ctx context.Context) (rt.Stats, error) {
	st := rt.Stats{ModelID: i.spec.ID, QueueDepth: int(i.inflight.Load())}
	if i.sup != nil {
		st.Restarts = i.sup.Restarts()
	}
	hctx, cancel := context.WithTimeout(ctx, 3*time.Second)
	defer cancel()
	// Unhealthy is not an error: the supervisor is on it.
	st.Healthy = i.checkHealth(hctx) == nil
	// Physical footprint of the child, as for llama-server: it feeds
	// memory admission, /api/v1/status and the heartbeat.
	if i.sup != nil {
		if pid := i.sup.PID(); pid > 0 {
			if mb, err := memory.ProcessFootprintMB(pid); err == nil {
				st.MemUsedMB = mb
			}
		}
	}
	return st, nil
}

// Shutdown stops what the runtime is working on, then the runtime. In
// that order: a server without signal handlers dies on the spot when it
// is terminated, so a job is cancelled through its API first, where it
// has one.
func (i *instance) Shutdown(ctx context.Context) error {
	if i.endAll != nil {
		i.endAll()
		deadline := time.Now().Add(3 * time.Second)
		for i.inflight.Load() > 0 && time.Now().Before(deadline) && ctx.Err() == nil {
			time.Sleep(10 * time.Millisecond)
		}
	}
	if i.sup != nil {
		i.sup.Stop(ctx)
	}
	i.dropKey()
	return nil
}

// RuntimeBuildID implements runtime.BuildIdentified: the family's build.
func (i *instance) RuntimeBuildID() string { return i.buildID }

// RuntimeFamily implements runtime.FamilyIdentified.
func (i *instance) RuntimeFamily() string { return i.desc.Family }
