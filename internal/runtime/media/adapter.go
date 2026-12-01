package media

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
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
	port, err := supervise.EphemeralPort()
	if err != nil {
		return nil, fmt.Errorf("%s: %w", a.Desc.Family, err)
	}
	launch := Launch{Model: m, Host: "127.0.0.1", Port: port, Accel: sel.Accel, Budget: res}
	args, err := a.Desc.Args(launch)
	if err != nil {
		return nil, fmt.Errorf("%s: %s: %w", a.Desc.Family, m.ID, err)
	}
	var env []string
	if a.Desc.Env != nil {
		env = a.Desc.Env(launch)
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
	if inst.progressEvery <= 0 {
		inst.progressEvery = rt.MediaProgressInterval
	}
	inst.sup = supervise.New(supervise.Options{
		Name: a.Desc.Binary, Prefix: a.Desc.Family, Bin: sel.Path, Args: args, Env: env,
		URL: inst.baseURL, Health: inst.checkHealth, StartTimeout: a.Desc.StartTimeout, Log: inst.log,
	})
	if err := inst.sup.Start(ctx); err != nil {
		// The runtime's own last words are the useful part: a server that
		// exits while loading says why on stderr.
		if tail := inst.sup.Tail(); tail != "" {
			return nil, fmt.Errorf("%w; its last output: %s", err, tail)
		}
		return nil, err
	}
	return inst, nil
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

	inflight atomic.Int64
}

func (i *instance) healthPath() string {
	if i.desc.HealthPath != "" {
		return i.desc.HealthPath
	}
	return "/health"
}

// checkHealth is the supervisor's readiness probe and Health's.
func (i *instance) checkHealth(ctx context.Context) error {
	hctx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(hctx, http.MethodGet, i.baseURL+i.healthPath(), nil)
	if err != nil {
		return err
	}
	resp, err := i.client.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	body, _ := io.ReadAll(io.LimitReader(resp.Body, 64<<10))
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
	genCtx, cancel := context.WithCancel(ctx)
	ch := make(chan rt.Chunk, 8)
	i.inflight.Add(1)
	go func() {
		defer close(ch)
		defer i.inflight.Add(-1)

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
			rt.SendChunk(genCtx, ch, rt.MediaError(i.refusal(path, ans.resp, raw)))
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

// refusal is the error for a non-200 answer: an *rt.InvalidInputError
// when the runtime refused the input itself, an ordinary error otherwise.
func (i *instance) refusal(path string, resp *http.Response, raw []byte) error {
	msg := runtimeErrorMessage(raw)
	if i.desc.ErrorMessage != nil {
		msg = i.desc.ErrorMessage(raw)
	}
	invalid := resp.StatusCode == http.StatusBadRequest || resp.StatusCode == http.StatusUnprocessableEntity
	if i.desc.InvalidInput != nil {
		invalid = i.desc.InvalidInput(resp.StatusCode, raw)
	}
	if invalid {
		if msg == "" {
			msg = "the runtime refused the input"
		}
		return &rt.InvalidInputError{Msg: msg}
	}
	return fmt.Errorf("%s: %s: status %s: %s", i.desc.Family, path, resp.Status, msg)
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
	buf, err := json.Marshal(body)
	if err != nil {
		return nil, fmt.Errorf("marshal request: %w", err)
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, i.baseURL+path, bytes.NewReader(buf))
	if err != nil {
		return nil, fmt.Errorf("build request: %w", err)
	}
	req.Header.Set("Content-Type", "application/json")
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

func (i *instance) Shutdown(ctx context.Context) error {
	if i.sup != nil {
		i.sup.Stop(ctx)
	}
	return nil
}

// RuntimeBuildID implements runtime.BuildIdentified: the family's build.
func (i *instance) RuntimeBuildID() string { return i.buildID }

// RuntimeFamily implements runtime.FamilyIdentified.
func (i *instance) RuntimeFamily() string { return i.desc.Family }

// errNoData is a 200 answer that carried nothing.
var errNoData = errors.New("the runtime answered with no data")
