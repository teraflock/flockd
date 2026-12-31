package llamacpp

import (
	"bufio"
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"os"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/teraflock/flockd/internal/decision"
	"github.com/teraflock/flockd/internal/memory"
	rt "github.com/teraflock/flockd/internal/runtime"
	"github.com/teraflock/flockd/internal/runtime/supervise"
)

// Adapter implements runtime.Runtime by supervising llama-server and
// translating CompletionRequests to its OpenAI-compatible HTTP API.
type Adapter struct {
	Fetcher *Fetcher
	// Accels is the accelerator preference chain from
	// hardware.AccelPreference (cuda12 > rocm > vulkan > cpu, flockd#21):
	// the Fetcher serves the first lane the manifest publishes. Accel is
	// the head of that chain; either may be set, Accels wins.
	Accels []string
	Accel  string
	// VRAMMB is the detected GPU memory (system RAM on Apple Silicon);
	// with budget.max_vram_percent it bounds GPU offload. 0 = unknown.
	VRAMMB uint64
	Log    *slog.Logger
	// ContextLength override (0 = model/catalog default).
	ContextLength int
	// MaxContext caps the window passed as --ctx-size (0 = no cap); see
	// config.Runtime.MaxContext.
	MaxContext int

	mu       sync.Mutex
	selected string // accel of the build the last Load resolved
	logged   bool   // "runtime accel selected" printed once
}

// gpuAccels are backends where llama-server offloads layers to a device.
var gpuAccels = map[string]bool{"metal": true, "cuda12": true, "rocm": true, "vulkan": true}

// chain is the accelerator preference to hand the Fetcher.
func (a *Adapter) chain() []string {
	if len(a.Accels) > 0 {
		return a.Accels
	}
	if a.Accel != "" {
		return []string{a.Accel}
	}
	return nil
}

// preferred is the head of the chain: what hardware detection wanted.
func (a *Adapter) preferred() string {
	if c := a.chain(); len(c) > 0 {
		return c[0]
	}
	return ""
}

// SelectedAccel is the backend of the llama-server build actually running
// — "vulkan" on an AMD box whose manifest has no rocm lane — so status
// surfaces can show it; before the first Load it is the preferred accel.
// A configured local binary reports the preferred accel too (its backend
// is unknown to the daemon).
func (a *Adapter) SelectedAccel() string {
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.selected != "" {
		return a.selected
	}
	return a.preferred()
}

// Prepare resolves (fetching and verifying if needed) the llama-server
// build for this machine without loading a model, and returns its build
// id. Boot calls it before the tunnel connects so the session Hello
// carries runtime_build_id — fingerprint challenges key on it — even
// while the first model is still on its way (flockd#48). Cached after
// the first boot.
func (a *Adapter) Prepare(ctx context.Context) (string, error) {
	sel, err := a.Fetcher.EnsureSelection(ctx, a.chain()...)
	if err != nil {
		return "", err
	}
	a.record(sel)
	return sel.BuildID, nil
}

// PrepareRuntime implements runtime.RuntimePreparer: Prepare, for
// whichever model is about to be loaded.
func (a *Adapter) PrepareRuntime(ctx context.Context, _ rt.ModelSpec) error {
	_, err := a.Prepare(ctx)
	return err
}

// record remembers the Fetcher's pick and logs it the first time (and
// whenever it changes, e.g. a manifest that grew a lane).
func (a *Adapter) record(sel Selection) string {
	accel := sel.Accel
	if accel == "" {
		accel = a.preferred()
	}
	a.mu.Lock()
	changed := !a.logged || a.selected != accel
	a.selected, a.logged = accel, true
	a.mu.Unlock()
	if changed {
		a.logger().Info("runtime accel selected",
			"accel", accel, "preferred", a.preferred(), "chain", strings.Join(a.chain(), ">"),
			"reason", sel.Reason, "runtime_build", sel.BuildID)
	}
	return accel
}

// gpuLayers decides --n-gpu-layers. Full offload when the model fits the
// VRAM budget (the common case; llama.cpp clamps 999 to the real layer
// count). When it doesn't fit, offload a proportional slice — the layer
// count is approximated at 64 until GGUF block_count parsing lands
// (TODO(gguf)), which errs toward offloading slightly less than possible
// rather than blowing the operator's budget.
func (a *Adapter) gpuLayers(m rt.ModelSpec, res rt.ResourceBudget) int {
	if !gpuAccels[a.SelectedAccel()] {
		return 0
	}
	if res.MaxVRAMPercent <= 0 || a.VRAMMB == 0 {
		return 999
	}
	// The whole artifact: a sharded model's Path is only its first part.
	size := m.SizeBytes
	if size == 0 {
		fi, err := os.Stat(m.Path)
		if err != nil {
			return 999
		}
		size = fi.Size()
	}
	budgetMB := float64(a.VRAMMB) * float64(res.MaxVRAMPercent) / 100
	// Weights + KV cache + compute buffers: ~1.15x file size is a safe
	// working floor for quantized GGUFs at moderate context.
	needMB := float64(size) / (1 << 20) * 1.15
	if needMB <= budgetMB {
		return 999
	}
	layers := int(budgetMB / needMB * 64)
	if layers < 0 {
		layers = 0
	}
	return layers
}

func (a *Adapter) logger() *slog.Logger {
	if a.Log != nil {
		return a.Log
	}
	return slog.Default()
}

// Load fetches/verifies the pinned llama-server build, launches it on an
// ephemeral loopback port with the model, health-gates it and returns the
// serving Instance. A sharded model is passed as its first part
// (<name>-00001-of-0000N.gguf): llama-server opens the siblings itself.
func (a *Adapter) Load(ctx context.Context, m rt.ModelSpec, res rt.ResourceBudget) (rt.Instance, error) {
	sel, err := a.Fetcher.EnsureSelection(ctx, a.chain()...)
	if err != nil {
		return nil, err
	}
	a.record(sel)
	return a.start(ctx, sel.Path, sel.BuildID, m, res)
}

// start is Load once the runtime build is chosen: it runs bin with the
// model and returns the serving instance. Separate so the live vision
// test can run the real sequence against a llama-server it was pointed at.
func (a *Adapter) start(ctx context.Context, bin, buildID string, m rt.ModelSpec, res rt.ResourceBudget) (rt.Instance, error) {
	if err := checkBuildSupports(buildID, m); err != nil {
		return nil, err
	}
	if m.Speech != nil {
		if err := checkSpeechFiles(m); err != nil {
			return nil, err
		}
	}
	port, err := supervise.EphemeralPort()
	if err != nil {
		return nil, fmt.Errorf("llamacpp: %w", err)
	}

	args := a.serverArgs(m, res, port)

	url := fmt.Sprintf("http://127.0.0.1:%d", port)
	sup := supervise.New(supervise.Options{
		Name: "llama-server", Prefix: "llamacpp", Bin: bin, Args: args, URL: url,
		Log: a.logger().With("model", m.ID, "runtime_build", buildID),
	})
	if err := sup.Start(ctx); err != nil {
		return nil, err
	}
	inst := &instance{
		batchIsContext: (m.Decision || m.Embeddings) && slices.Contains(args, "--ubatch-size"),

		spec:    m,
		buildID: buildID,
		sup:     sup,
		baseURL: url,
		client:  &http.Client{}, // no timeout: streams are long-lived; ctx governs
	}
	if m.Speech != nil {
		// A speech model's second file sits in the projector's slot, which
		// makes it no vision model. Healthy is not enough for it: the
		// server must say it speaks, or the load has failed.
		if err := probeSpeech(ctx, inst.client, url, m, a.logger()); err != nil {
			sup.Stop(context.Background())
			return nil, err
		}
		return inst, nil
	}
	inst.vision = probeVision(ctx, url, m.MmprojPath != "", a.logger())
	if inst.chat() {
		// Asked now, so the model's first report to the mesh already says
		// whether it serves tools (ModelState.tools).
		sup := inst.toolSupport(ctx)
		a.logger().Info("model tool support", "model", m.ID, "serves_tools", inst.ServesTools(),
			"call_opener", sup.opener, "template_renders_calls", sup.rendersToolCalls())
	}
	return inst, nil
}

// probeVision decides whether the instance that just started takes image
// input. The projector was passed (--mmproj) or it was not; llama-server
// says what it made of it in GET /props ("modalities": {"vision": true}).
// Its word wins when it gives one: a projector the build could not use
// must not be advertised to the mesh, which would then send images here.
// A build whose /props predates the field is taken at the command line's
// word.
func probeVision(ctx context.Context, baseURL string, mmproj bool, log *slog.Logger) bool {
	if !mmproj {
		return false
	}
	pctx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(pctx, http.MethodGet, baseURL+"/props", nil)
	if err != nil {
		return true
	}
	resp, err := (&http.Client{}).Do(req)
	if err != nil {
		log.Warn("llama-server /props not readable; taking --mmproj as image input", "err", err)
		return true
	}
	defer resp.Body.Close()
	var props struct {
		Modalities *struct {
			Vision bool `json:"vision"`
		} `json:"modalities"`
	}
	if resp.StatusCode != http.StatusOK || json.NewDecoder(io.LimitReader(resp.Body, 1<<20)).Decode(&props) != nil || props.Modalities == nil {
		return true
	}
	if !props.Modalities.Vision {
		log.Warn("llama-server was given a projector but reports no vision input; the model is served text only")
	}
	return props.Modalities.Vision
}

// serverArgs is llama-server's command line for a model.
func (a *Adapter) serverArgs(m rt.ModelSpec, res rt.ResourceBudget, port int) []string {
	if m.Speech != nil {
		return a.speechArgs(m, res, port)
	}
	// Admission plans slots and total context together from the memory
	// budget (memory.PlanContext, flockd#46); a caller that did not plan
	// (tests, tera's preflight) gets the pre-plan behaviour.
	ctxLen := memory.ResolveContext(a.ContextLength, m.ContextLength, a.MaxContext)
	if res.ContextTokens > 0 {
		ctxLen = res.ContextTokens
	}
	slots := max(res.MaxConcurrent, 1)
	if res.Slots > 0 {
		slots = res.Slots
	}
	args := []string{
		"-m", m.Path,
		"--host", "127.0.0.1",
		"--port", strconv.Itoa(port),
		"--parallel", strconv.Itoa(slots),
		"--no-webui",
		// Reasoning models: llama-server splits chain-of-thought out of
		// `content` into `reasoning_content` deltas (the DeepSeek wire
		// format OpenAI-style clients understand). parseSSE relays BOTH
		// streams as Chunks — reasoning in Chunk.Reasoning, the answer in
		// Chunk.Delta, each counted in TokenCount — so a generation that
		// stops mid-thought still returns every token: the customer is
		// billed for them, and canary comparison (SPEC §2.2) diffs the
		// whole stream. `<think>` tags therefore no longer appear inline
		// for models llama.cpp knows how to parse; models it cannot parse
		// still arrive as plain content and clients keep their splitter.
		"--reasoning-format", "deepseek",
	}
	if ctxLen > 0 {
		args = append(args, "--ctx-size", strconv.Itoa(ctxLen))
	}
	switch {
	case m.Decision:
		// Typed decision model (/v1/systemone). No --embeddings: the
		// server recognises the architecture and enables what it needs
		// itself. Laya-family (Laya, Julia) and Clef evaluate a whole
		// prompt in ONE batch, so it must fit --ubatch-size; llama-server's
		// default (512) answers any longer prompt with a 500. The longest
		// prompt a slot can take is its share of --ctx-size (n_ctx_slot =
		// ctx-size / parallel), so that is the batch size: enough for
		// every admissible prompt, without sizing the batch buffers for
		// the context of all slots together. Causal decision models that
		// take a prompt in several batches (Kev) keep the defaults.
		if ctxLen > 0 && decisionNeedsWholeBatch(m) {
			batch := strconv.Itoa(slotBatch(ctxLen, slots))
			args = append(args, "--batch-size", batch, "--ubatch-size", batch)
		}
	case m.Embeddings:
		args = append(args, "--embeddings")
		// An embedding model has no KV cache to carry a prompt across
		// batches: llama-server evaluates each input in ONE batch and
		// answers anything longer than --ubatch-size with a 500 ("input is
		// too large to process"). At the default of 512 a model whose
		// catalog entry advertises an 8,192-token context refused every
		// input over 512 tokens, and the coordinator charged each refusal
		// to the node. Same sizing as a whole-batch decision model: one
		// slot's share of --ctx-size.
		if ctxLen > 0 {
			batch := strconv.Itoa(slotBatch(ctxLen, slots))
			args = append(args, "--batch-size", batch, "--ubatch-size", batch)
		}
	}
	if m.MmprojPath != "" {
		// Vision-language models ship their projector as a sidecar; without
		// it llama-server serves the text weights only.
		args = append(args, "--mmproj", m.MmprojPath)
	}
	// Offload only when the build that will run is a GPU build: a chain
	// that fell through to cpu-avx2 must not pass --n-gpu-layers.
	if gpuAccels[a.SelectedAccel()] {
		ngl := a.gpuLayers(m, res)
		args = append(args, "--n-gpu-layers", strconv.Itoa(ngl))
		if ngl < 999 {
			a.logger().Warn("model exceeds VRAM budget: partial GPU offload",
				"model", m.ID, "n_gpu_layers", ngl, "max_vram_percent", res.MaxVRAMPercent)
		}
	}

	return args
}

// multiBatchDecisionFamilies are the decision model families (catalog
// `family`) llama-server evaluates like any causal model, a batch at a
// time: they need no --ubatch-size and must not be given a context-sized
// one (Kev serves a 65,536-token window). Verified against llama.cpp
// b11382: Kev-4B answers a 3,011-token prompt at the default batch of
// 512, while Laya and Julia-1 answer anything over 512 tokens with a 500.
// A family not listed here gets the whole-prompt batch: over-allocating
// works, under-allocating does not.
var multiBatchDecisionFamilies = map[string]bool{"kev": true}

func decisionNeedsWholeBatch(m rt.ModelSpec) bool {
	return m.Decision && !multiBatchDecisionFamilies[strings.ToLower(m.Family)]
}

// slotBatch is the batch size for a model that takes a whole prompt in one
// batch (whole-batch decision models, embedding models): one slot's context
// (rounded up, so it is never below llama-server's n_ctx_slot).
func slotBatch(ctxLen, slots int) int {
	slots = max(slots, 1)
	return (ctxLen + slots - 1) / slots
}

// MinDecisionTag is the first upstream llama.cpp build tag that serves
// decision models (POST /v1/systemone; ggml-org/llama.cpp#29818 and
// #29831 for Clef). The runtimes pin moves from b9892 to at least this.
const MinDecisionTag = 11382

// buildTag extracts the upstream build number from a teraflock/runtimes
// build id (`llamacpp-<tag>-<n>`, tag = `b<number>`: "llamacpp-b9892-4"
// -> 9892). ok is false for anything else — a configured local binary
// ("local-binary"), the mock, a format this daemon does not know.
func buildTag(buildID string) (tag int, ok bool) {
	rest, found := strings.CutPrefix(buildID, "llamacpp-b")
	if !found {
		return 0, false
	}
	digits, _, found := strings.Cut(rest, "-")
	if !found || digits == "" {
		return 0, false
	}
	for _, c := range digits {
		if c < '0' || c > '9' {
			return 0, false
		}
	}
	n, err := strconv.Atoi(digits)
	if err != nil {
		return 0, false
	}
	return n, true
}

// checkBuildSupports refuses a model the given runtime build cannot
// serve. Today that is one rule: a decision model needs llama.cpp >=
// b11382. A build id whose tag cannot be read (an operator's own
// llama_server_path) is not refused: the daemon cannot know, and the
// load itself fails on a binary that is too old (unknown architecture).
func checkBuildSupports(buildID string, m rt.ModelSpec) error {
	switch {
	case m.Image != nil:
		// A catalog entry that names no runtime (or names llamacpp) for
		// an image model: llama-server cannot load it, whatever the build.
		return fmt.Errorf("%w: %s is an image model, which llama.cpp does not serve", rt.ErrUnsupportedModel, m.ID)
	case m.Speech != nil:
		return checkSpeechBuild(buildID, m, MinSpeechTag)
	}
	if !m.Decision {
		return nil
	}
	if tag, ok := buildTag(buildID); ok && tag < MinDecisionTag {
		return fmt.Errorf("%w: %s is a decision model and needs llama.cpp b%d or newer, this node runs %s",
			rt.ErrRuntimeTooOld, m.ID, MinDecisionTag, buildID)
	}
	return nil
}

// SupportsModel implements runtime.ModelSupporter: it resolves the
// runtime build this node runs (cached after boot) and reports whether it
// can serve m, so a decision model is refused before anything is
// downloaded when the build predates decision support.
func (a *Adapter) SupportsModel(ctx context.Context, m rt.ModelSpec) error {
	if m.Image != nil {
		return checkBuildSupports("", m)
	}
	if !m.Decision && m.Speech == nil {
		return nil
	}
	sel, err := a.Fetcher.EnsureSelection(ctx, a.chain()...)
	if err != nil {
		return err
	}
	return checkBuildSupports(sel.BuildID, m)
}

type instance struct {
	// batchIsContext: a decision or embedding model started with
	// --ubatch-size equal to a slot's context (see overBatch).
	batchIsContext bool

	spec    rt.ModelSpec
	buildID string
	sup     *supervise.Supervisor
	baseURL string
	client  *http.Client
	// vision: the instance was started with its projector and takes
	// image input (probeVision).
	vision bool
	// tool is what the model's template can do with tool calls, asked of
	// the runtime once (toolSupport in tools.go).
	toolMu     sync.Mutex
	toolProbed bool
	tool       toolSupport

	// stopping is closed by Shutdown, once. A speech request is many
	// requests to the server, one after another: it must not start its
	// next one on a server that is being stopped.
	stopOnce, shutOnce sync.Once
	stopping           chan struct{}
}

// halted is closed when the instance is shutting down.
func (i *instance) halted() <-chan struct{} {
	i.stopOnce.Do(func() {
		if i.stopping == nil {
			i.stopping = make(chan struct{})
		}
	})
	return i.stopping
}

// ImageInput implements rt.ImageInputter.
func (i *instance) ImageInput() bool { return i.vision }

func (i *instance) Complete(ctx context.Context, req rt.CompletionRequest) (rt.TokenStream, error) {
	switch req.Kind {
	case rt.KindSpeech:
		return i.speak(ctx, req.Speech)
	case rt.KindEmbedding:
		return i.embed(ctx, req)
	case rt.KindDecision:
		return i.decide(ctx, req)
	case rt.KindChat, rt.KindCompletion:
		return i.generate(ctx, req)
	default:
		return nil, fmt.Errorf("llamacpp: unsupported request kind %d", req.Kind)
	}
}

// ---- OpenAI-compatible wire shapes (subset llama-server implements) ----

// oaMessage is a chat message as llama-server takes it: content is a
// string, or the OpenAI list of parts when the message carries an image.
type oaMessage struct {
	Role    string `json:"role"`
	Content any    `json:"content"`
	// An assistant message's earlier calls and a tool message's call id
	// (tools.go); absent from every other message.
	ToolCalls  []oaToolCall `json:"tool_calls,omitempty"`
	ToolCallID string       `json:"tool_call_id,omitempty"`
}

type oaContentPart struct {
	Type     string      `json:"type"`
	Text     string      `json:"text,omitempty"`
	ImageURL *oaImageURL `json:"image_url,omitempty"`
}

type oaImageURL struct {
	URL string `json:"url"`
}

// oaMessages converts runtime messages. A text-only message is exactly
// {role, content string}, as it always was; one with parts carries them
// in order, each image as a data: URL built from its bytes (the mesh
// carries images by value; llama-server takes them as data: URLs).
func oaMessages(msgs []rt.Message) []oaMessage {
	out := make([]oaMessage, len(msgs))
	for n, m := range msgs {
		out[n] = oaMessage{Role: m.Role, Content: oaContent(m), ToolCallID: m.ToolCallID}
		for _, c := range m.ToolCalls {
			args, err := argumentsObject(c.ArgumentsJSON)
			if err != nil {
				args = json.RawMessage(c.ArgumentsJSON) // refused before this by checkToolHistory
			}
			out[n].ToolCalls = append(out[n].ToolCalls, oaToolCall{ID: c.ID, Type: "function",
				Function: oaCallFunction{Name: c.Name, Arguments: string(args)}})
		}
	}
	return out
}

// oaContent is a message's content on the wire: its text, the list of
// parts when it carries an image, or null for an assistant message that
// only called tools (as clients send it, not "").
func oaContent(m rt.Message) any {
	if len(m.Parts) == 0 {
		if m.Content == "" && len(m.ToolCalls) > 0 {
			return nil
		}
		return m.Content
	}
	parts := make([]oaContentPart, 0, len(m.Parts))
	for _, p := range m.Parts {
		if p.Image == nil {
			parts = append(parts, oaContentPart{Type: "text", Text: p.Text})
			continue
		}
		// A transparent PNG is drawn onto white first (alpha.go).
		data, mime := opaqueImage(p.Image)
		parts = append(parts, oaContentPart{Type: "image_url", ImageURL: &oaImageURL{
			URL: "data:" + mime + ";base64," + base64.StdEncoding.EncodeToString(data),
		}})
	}
	return parts
}

type oaChatRequest struct {
	Model       string      `json:"model"`
	Messages    []oaMessage `json:"messages,omitempty"`
	Prompt      string      `json:"prompt,omitempty"`
	Stream      bool        `json:"stream"`
	Seed        *uint64     `json:"seed,omitempty"`
	Temperature *float64    `json:"temperature,omitempty"`
	TopP        *float64    `json:"top_p,omitempty"`
	// Left out at 0 (no cap): llama-server then generates until the model
	// stops or the slot's context is full, and reports "length" for the
	// second. guard: TestNoMaxTokensIsNotSent.
	MaxTokens        int          `json:"max_tokens,omitempty"`
	Stop             []string     `json:"stop,omitempty"`
	FrequencyPenalty *float64     `json:"frequency_penalty,omitempty"`
	PresencePenalty  *float64     `json:"presence_penalty,omitempty"`
	StreamOptions    *oaStreamOpt `json:"stream_options,omitempty"`
	// llama-server's own extension: every chunk then carries `timings`
	// with the token counts so far (see oaStreamChunk.Timings). A build
	// that does not know the field ignores it.
	TimingsPerToken bool `json:"timings_per_token,omitempty"`
	// Arguments for the model's chat template (see templateKwargs).
	ChatTemplateKwargs map[string]any `json:"chat_template_kwargs,omitempty"`
	// Tool calling and structured output, as planTools serves each mode
	// (tools.go). LogitBias is llama-server's list form, [[token id,
	// false]]: the token is never sampled.
	Tools             []oaTool          `json:"tools,omitempty"`
	ToolChoice        string            `json:"tool_choice,omitempty"`
	ParallelToolCalls *bool             `json:"parallel_tool_calls,omitempty"`
	ResponseFormat    *oaResponseFormat `json:"response_format,omitempty"`
	LogitBias         [][2]any          `json:"logit_bias,omitempty"`
}

// effectiveReasoningEffort is the effort a request is served with. A
// forced tool choice (required, or a named function) that does not say
// defaults to none: the answer is a call whose shape is already fixed,
// reasoning first only spends tokens and time, and a model that reasons
// at length can use up the token cap before the call begins (qwen3.6 did
// in certification). A request that names an effort keeps it. Decided by
// Anderson 2026-12-31; other providers behave the same way.
func effectiveReasoningEffort(req rt.CompletionRequest) string {
	if req.Params.ReasoningEffort == "" && req.Tools.Forced() {
		return rt.ReasoningNone
	}
	return req.Params.ReasoningEffort
}

// templateKwargs is the chat-template arguments for a reasoning effort.
// A template uses the ones it knows; some refuse a value they do not
// know, with a 500 for the whole request, so what is sent follows what
// the loaded model's template says it takes (sup, from /props).
//
// A template that reports no reasoning levels (qwen3.x, gpt-oss, any
// build whose /props has no chat_template_caps) gets what it always got:
//
//   - "none": enable_thinking=false turns reasoning off for templates
//     with that switch (the Qwen family); reasoning_effort=low is the
//     least a template that only takes a level offers (gpt-oss).
//   - "low", "medium", "high": reasoning_effort, for templates that take
//     a level; the others keep their default.
//
// A template that lists its levels (chat_template_caps
// .reasoning_effort_levels; qwen4 lists low, high, xhigh) is sent only
// what it lists:
//
//   - "none": the template's off level ("none" or "off") when it lists
//     one, with enable_thinking=false beside it; else enable_thinking=false
//     alone when the template has that switch; else its lowest level.
//     Never the switch with a level that is not an off level: qwen4
//     answers "Conflicting thinking settings: enable_thinking=false with
//     reasoning_effort=low".
//   - a level it lists: that level.
//   - a level it does not list ("medium" on qwen4, which answers
//     "Unexpected reasoning effort medium"): the nearest one it lists, and
//     of two equally near the lower. Reasoning tokens are billed and
//     waited for, so a request is never given more than it asked for when
//     less is as close.
//
// The arguments, not llama-server's top-level reasoning_effort, because
// both runtime builds in the catalog read them (b9892 ignores the
// top-level field). Checked 2026-11-29 on llamacpp-b11382-3 and
// llamacpp-b9892-6: qwen3-8b answered in 4 tokens with
// enable_thinking=false where its default spent 600 reasoning. Checked
// 2026-12-31 on llamacpp-b13368-1 with qwen4-35b-a3b: none, low, medium
// and high all answer, none with no reasoning.
func templateKwargs(effort string, sup toolSupport) map[string]any {
	switch effort {
	case rt.ReasoningNone, rt.ReasoningLow, rt.ReasoningMedium, rt.ReasoningHigh:
	default:
		return nil
	}
	if len(sup.effortLevels) == 0 {
		if effort == rt.ReasoningNone {
			return map[string]any{"enable_thinking": false, "reasoning_effort": rt.ReasoningLow}
		}
		return map[string]any{"reasoning_effort": effort}
	}
	if effort == rt.ReasoningNone {
		for _, off := range []string{"none", "off"} {
			if slices.Contains(sup.effortLevels, off) {
				return map[string]any{"enable_thinking": false, "reasoning_effort": off}
			}
		}
		if sup.thinkingSwitch {
			return map[string]any{"enable_thinking": false}
		}
	}
	if level := nearestEffort(effort, sup.effortLevels); level != "" {
		return map[string]any{"reasoning_effort": level}
	}
	return nil
}

// effortScale orders the reasoning levels templates use, least first.
var effortScale = []string{"none", "off", "minimal", "low", "medium", "high", "xhigh", "max"}

// nearestEffort is the listed level nearest to want on effortScale, the
// lower of two equally near; "" when none of the listed levels is on the
// scale. "none" and "off" are one step: both are no reasoning.
func nearestEffort(want string, listed []string) string {
	rank := func(level string) int {
		n := slices.Index(effortScale, level)
		if n > 0 {
			n-- // "off" stands where "none" does
		}
		return n
	}
	at := rank(want)
	best, bestDist := "", 0
	for _, level := range listed {
		r := rank(level)
		if r < 0 {
			continue
		}
		dist := r - at
		if dist < 0 {
			dist = -dist
		}
		if best == "" || dist < bestDist || (dist == bestDist && r < rank(best)) {
			best, bestDist = level, dist
		}
	}
	return best
}

type oaStreamOpt struct {
	IncludeUsage bool `json:"include_usage"`
}

type oaStreamChunk struct {
	Choices []struct {
		Delta struct {
			Content          string            `json:"content"`
			ReasoningContent string            `json:"reasoning_content"`
			ToolCalls        []oaToolCallDelta `json:"tool_calls"`
		} `json:"delta"`
		Text         string  `json:"text"` // /v1/completions stream
		FinishReason *string `json:"finish_reason"`
	} `json:"choices"`
	Usage *struct {
		PromptTokens     int `json:"prompt_tokens"`
		CompletionTokens int `json:"completion_tokens"`
	} `json:"usage"`
	// Error is set on the event llama-server sends when a request fails
	// after the stream opened: an object with a message, or a string.
	Error json.RawMessage `json:"error"`
	// Timings is on every chunk of a request sent with timings_per_token.
	// prompt_n is the prompt tokens evaluated for this request and cache_n
	// those reused from the slot's cache: together they are the final
	// usage's prompt_tokens. predicted_n is the completion so far.
	// (Checked against llamacpp-b11382-3, 2026-11-29.)
	Timings *struct {
		PromptN    int `json:"prompt_n"`
		CacheN     int `json:"cache_n"`
		PredictedN int `json:"predicted_n"`
	} `json:"timings"`
}

func (i *instance) generate(ctx context.Context, req rt.CompletionRequest) (rt.TokenStream, error) {
	if rt.HasImages(req.Messages) && !i.vision {
		return nil, rt.ErrNoImageInput
	}
	body := oaChatRequest{
		Model:     i.spec.ID,
		Stream:    true,
		Seed:      &req.Params.Seed,
		MaxTokens: req.Params.MaxTokens,
		Stop:      req.Params.Stop,
		StreamOptions: &oaStreamOpt{
			IncludeUsage: true,
		},
		TimingsPerToken: true,
	}
	body.Temperature = &req.Params.Temperature
	if req.Params.TopP > 0 {
		body.TopP = &req.Params.TopP
	}
	if req.Params.FrequencyPenalty != 0 {
		body.FrequencyPenalty = &req.Params.FrequencyPenalty
	}
	if req.Params.PresencePenalty != 0 {
		body.PresencePenalty = &req.Params.PresencePenalty
	}

	path := "/v1/chat/completions"
	if req.Kind == rt.KindCompletion {
		path = "/v1/completions"
		body.Prompt = req.Prompt
	} else {
		body.Messages = oaMessages(req.Messages)
		if effort := effectiveReasoningEffort(req); effort != "" {
			// What the template takes was asked of the runtime at load.
			body.ChatTemplateKwargs = templateKwargs(effort, i.toolSupport(ctx))
		}
	}
	// Tools and structured output are chat's; a completion has neither.
	var shaper *toolShaper
	if req.Kind == rt.KindChat {
		var err error
		if shaper, err = i.planTools(ctx, req, &body); err != nil {
			return nil, err
		}
	}

	genCtx, cancel := context.WithCancel(ctx)
	resp, err := i.postStream(genCtx, path, body)
	if err != nil {
		cancel()
		return nil, chatInputError(err, shaper)
	}

	ch := make(chan rt.Chunk, 16)
	go func() {
		defer close(ch)
		defer resp.Body.Close()
		parseSSE(genCtx, resp, ch, shaper)
	}()
	return rt.NewChanStream(ch, cancel), nil
}

// parseSSE reads llama-server's OpenAI-style SSE stream into Chunks.
// shaper (nil for a request without tools) turns what the runtime sends
// into the answer the request's tool choice promises, and ends the stream
// in an error when the runtime's answer would break it (tools.go).
func parseSSE(ctx context.Context, resp *http.Response, ch chan<- rt.Chunk, shaper *toolShaper) {
	fail := func(err error) {
		send(ctx, ch, rt.Chunk{Done: true, FinishReason: "error", Err: "llamacpp: " + err.Error()})
	}
	var usage *rt.Usage
	finish := ""
	sc := bufio.NewScanner(resp.Body)
	sc.Buffer(make([]byte, 0, 64*1024), 1024*1024)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if !strings.HasPrefix(line, "data:") {
			continue
		}
		payload := strings.TrimSpace(strings.TrimPrefix(line, "data:"))
		if payload == "[DONE]" {
			break
		}
		var c oaStreamChunk
		if err := json.Unmarshal([]byte(payload), &c); err != nil {
			send(ctx, ch, rt.Chunk{Done: true, FinishReason: "error", Err: fmt.Sprintf("llamacpp: bad stream chunk: %v", err)})
			return
		}
		// A request that fails after the stream opened arrives as an
		// event carrying `error` and no choices, under HTTP 200. Without
		// this it ended the stream as an empty, successful completion:
		// a llama-server whose Metal context was lost answered every
		// request with "Compute error." and the node returned "" with
		// finish_reason stop (2026-12-28).
		if len(c.Error) > 0 && string(c.Error) != "null" {
			msg := streamErrorMessage(c.Error)
			if schemaMsg, ok := schemaErrorMessage(msg, shaper); ok {
				// The request's own fault (chatInputError), told late.
				send(ctx, ch, rt.Chunk{Done: true, FinishReason: "error", Err: schemaMsg, InvalidInput: true})
				return
			}
			send(ctx, ch, rt.Chunk{Done: true, FinishReason: "error", Err: "llamacpp: " + msg})
			return
		}
		if c.Usage != nil {
			usage = &rt.Usage{PromptTokens: c.Usage.PromptTokens, CompletionTokens: c.Usage.CompletionTokens}
		}
		var running *rt.Usage
		if t := c.Timings; t != nil && t.PredictedN > 0 {
			running = &rt.Usage{PromptTokens: t.PromptN + t.CacheN, CompletionTokens: t.PredictedN}
		}
		for _, choice := range c.Choices {
			delta := choice.Delta.Content
			if delta == "" {
				delta = choice.Text
			}
			// Content, reasoning and tool calls are all relayed (see the
			// --reasoning-format note in Load): one chunk per SSE delta,
			// one token each, whichever field(s) it carries. Under a
			// forced tool choice the content is the calls as JSON: the
			// chunk still goes out, with its token and the running count,
			// and carries the calls that text completed (often none).
			if delta != "" || choice.Delta.ReasoningContent != "" || len(choice.Delta.ToolCalls) > 0 {
				text, calls, err := shaper.content(delta)
				if err == nil {
					var native []rt.ToolCallDelta
					native, err = shaper.native(choice.Delta.ToolCalls)
					calls = append(calls, native...)
				}
				if err != nil {
					fail(err)
					return
				}
				if !send(ctx, ch, rt.Chunk{Delta: text, Reasoning: choice.Delta.ReasoningContent, ToolCalls: calls, TokenCount: 1, Running: running}) {
					return
				}
			}
			if choice.FinishReason != nil && *choice.FinishReason != "" {
				finish = *choice.FinishReason
			}
		}
	}
	if err := sc.Err(); err != nil && ctx.Err() == nil {
		send(ctx, ch, rt.Chunk{Done: true, FinishReason: "error", Err: fmt.Sprintf("llamacpp: stream read: %v", err)})
		return
	}
	if ctx.Err() != nil {
		finish = "cancelled"
	} else if finish == "" {
		finish = "stop"
	}
	if tail := shaper.tail(); tail != "" {
		// Text the shaper held back to the end. It is part of a token
		// already counted, so it counts as none.
		if !send(ctx, ch, rt.Chunk{Delta: tail}) {
			return
		}
	}
	last, finish, err := shaper.finish(finish)
	if err != nil {
		fail(err)
		return
	}
	send(ctx, ch, rt.Chunk{Done: true, FinishReason: finish, ToolCalls: last, Usage: usage})
}

func send(ctx context.Context, ch chan<- rt.Chunk, c rt.Chunk) bool {
	select {
	case ch <- c:
		return true
	case <-ctx.Done():
		return false
	}
}

type oaEmbeddingRequest struct {
	Model string   `json:"model"`
	Input []string `json:"input"`
}

type oaEmbeddingResponse struct {
	Data []struct {
		Embedding []float32 `json:"embedding"`
	} `json:"data"`
	Usage struct {
		PromptTokens int `json:"prompt_tokens"`
	} `json:"usage"`
}

func (i *instance) embed(ctx context.Context, req rt.CompletionRequest) (rt.TokenStream, error) {
	resp, err := i.post(ctx, "/v1/embeddings", oaEmbeddingRequest{Model: i.spec.ID, Input: req.EmbeddingInput})
	if err != nil {
		return nil, i.embeddingInputError(err)
	}
	defer resp.Body.Close()
	var er oaEmbeddingResponse
	if err := json.NewDecoder(resp.Body).Decode(&er); err != nil {
		return nil, fmt.Errorf("llamacpp: decode embeddings: %w", err)
	}
	vecs := make([][]float32, len(er.Data))
	for n, d := range er.Data {
		vecs[n] = d.Embedding
	}
	ch := make(chan rt.Chunk, 1)
	ch <- rt.Chunk{Done: true, Embeddings: vecs, Usage: &rt.Usage{PromptTokens: er.Usage.PromptTokens}}
	close(ch)
	return rt.NewChanStream(ch, nil), nil
}

// embeddingInputError turns llama-server refusing an embedding input into
// an *rt.InvalidInputError: a 400 (an input over the slot's context, a
// malformed request) or the over-batch 500 (overBatch). Both are the
// request's fault and fail the same way on every node; anything else is
// returned unchanged.
func (i *instance) embeddingInputError(err error) error {
	var se *statusError
	if !errors.As(err, &se) {
		return err
	}
	msg := runtimeErrorMessage([]byte(se.body))
	switch {
	case se.code == http.StatusBadRequest:
		// "input (N tokens) is larger than the max context size (M
		// tokens). skipping": the customer reads this, minus the server's
		// note to itself.
		return &rt.InvalidInputError{Msg: strings.TrimSuffix(strings.TrimSpace(msg), ". skipping")}
	case i.overBatch(se.code, msg):
		// The server's advice ("increase the physical batch size") is
		// for whoever runs it; the customer needs the size of the input.
		if m := overBatchInput.FindString(msg); m != "" {
			return &rt.InvalidInputError{Msg: m + " is larger than the model's context"}
		}
		return &rt.InvalidInputError{Msg: "input is larger than the model's context"}
	}
	return err
}

// overBatchInput is the "input (N tokens)" that opens llama-server's
// over-batch message.
var overBatchInput = regexp.MustCompile(`^input \(\d+ tokens\)`)

// decide answers a typed decision request with llama-server's
// POST /v1/systemone. The body is built in list order (decision.RuntimeBody
// — never a marshalled map) and the answers come back in question order.
// A 400 is the runtime rejecting the input itself (too many options for
// the model, a prompt over the slot's context): *rt.InvalidInputError, so
// nothing retries it on another node. Any other status — 501 for a model
// that is not a decision model, 500s — is an ordinary error.
func (i *instance) decide(ctx context.Context, req rt.CompletionRequest) (rt.TokenStream, error) {
	if !i.spec.Decision {
		return nil, fmt.Errorf("llamacpp: %s is not a decision model", i.spec.ID)
	}
	body, err := decision.RuntimeBody(req.Decision)
	if err != nil {
		return nil, err
	}
	const path = "/v1/systemone"
	hreq, err := http.NewRequestWithContext(ctx, http.MethodPost, i.baseURL+path, bytes.NewReader(body))
	if err != nil {
		return nil, fmt.Errorf("llamacpp: build request: %w", err)
	}
	hreq.Header.Set("Content-Type", "application/json")
	markReplayable(hreq)
	resp, err := i.client.Do(hreq)
	if err != nil {
		return nil, fmt.Errorf("llamacpp: %s: %w", path, err)
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(io.LimitReader(resp.Body, 16<<20))
	if err != nil {
		return nil, fmt.Errorf("llamacpp: %s: read response: %w", path, err)
	}
	if resp.StatusCode != http.StatusOK {
		msg := runtimeErrorMessage(raw)
		if resp.StatusCode == http.StatusBadRequest {
			return nil, &rt.InvalidInputError{Msg: msg}
		}
		if i.overBatch(resp.StatusCode, msg) {
			// llama-server's advice ("increase the physical batch size")
			// is for whoever runs the server, not for the caller.
			return nil, &rt.InvalidInputError{Msg: "input is larger than the model's context: " + msg}
		}
		return nil, fmt.Errorf("llamacpp: %s: status %s: %s", path, resp.Status, msg)
	}
	answers, usage, err := decision.ParseRuntimeResponse(raw, req.Decision)
	if err != nil {
		return nil, fmt.Errorf("llamacpp: %s: %w", path, err)
	}
	ch := make(chan rt.Chunk, 1)
	ch <- rt.Chunk{Done: true, Decision: answers, Usage: &rt.Usage{PromptTokens: usage.PromptTokens}}
	close(ch)
	return rt.NewChanStream(ch, nil), nil
}

// overBatch recognises llama-server's "input (N tokens) is too large to
// process. increase the physical batch size" — a 500, checked before the
// context-size check that answers 400. The adapter starts a whole-batch
// decision model or an embedding model with the batch equal to a slot's
// context (serverArgs; llama-server may cap the slot lower, at the model's
// training context, which only moves the refusal to the 400), so a
// prompt over the batch is a prompt over the context: the input is too
// long for this model on any node, not a server fault. Only trusted when
// this adapter set the batch (batchIsContext).
func (i *instance) overBatch(status int, msg string) bool {
	return i.batchIsContext && status == http.StatusInternalServerError &&
		strings.Contains(msg, "too large to process") && strings.Contains(msg, "batch size")
}

// streamErrorMessage reads the `error` value of a stream event: its
// message when it is an object, the string when it is one, else the raw
// value (truncated).
func streamErrorMessage(raw json.RawMessage) string {
	var obj struct {
		Message string `json:"message"`
	}
	if json.Unmarshal(raw, &obj) == nil && obj.Message != "" {
		return obj.Message
	}
	var str string
	if json.Unmarshal(raw, &str) == nil && str != "" {
		return str
	}
	msg := strings.TrimSpace(string(raw))
	if len(msg) > 512 {
		msg = msg[:512]
	}
	return msg
}

// runtimeErrorMessage extracts llama-server's `error.message`, falling
// back to the (truncated) body.
func runtimeErrorMessage(raw []byte) string {
	var e struct {
		Error struct {
			Message string `json:"message"`
		} `json:"error"`
	}
	if json.Unmarshal(raw, &e) == nil && e.Error.Message != "" {
		return e.Error.Message
	}
	msg := strings.TrimSpace(string(raw))
	if len(msg) > 512 {
		msg = msg[:512]
	}
	return msg
}

// markReplayable lets net/http resend a POST when the kept-alive
// connection it picked had already been closed by llama-server (its
// keep-alive is 5 s): without it a request that follows a few idle seconds
// can fail at once with "EOF" / "server closed idle connection", before
// llama-server saw a byte of it. An Idempotency-Key header entry with no
// values marks the request as safe to retry and is not sent on the wire;
// the transport only retries when no response was received at all.
func markReplayable(req *http.Request) {
	req.Header["Idempotency-Key"] = []string{}
}

// postStream is post for the one caller that hands the response to a
// goroutine (generate's SSE reader closes the body when the stream ends).
// bodyclose cannot follow a Close on another goroutine, so the hand-off
// is declared here instead of exempting every post caller.
//
//bodyclose:handled
func (i *instance) postStream(ctx context.Context, path string, body any) (*http.Response, error) {
	return i.post(ctx, path, body)
}

func (i *instance) post(ctx context.Context, path string, body any) (*http.Response, error) {
	buf, err := json.Marshal(body)
	if err != nil {
		return nil, fmt.Errorf("llamacpp: marshal request: %w", err)
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, i.baseURL+path, bytes.NewReader(buf))
	if err != nil {
		return nil, fmt.Errorf("llamacpp: build request: %w", err)
	}
	req.Header.Set("Content-Type", "application/json")
	markReplayable(req)
	resp, err := i.client.Do(req)
	if err != nil {
		return nil, fmt.Errorf("llamacpp: %s: %w", path, err)
	}
	if resp.StatusCode != http.StatusOK {
		defer resp.Body.Close()
		var msg bytes.Buffer
		_, _ = msg.ReadFrom(bufio.NewReaderSize(resp.Body, 4096))
		return nil, &statusError{path: path, code: resp.StatusCode, status: resp.Status, body: strings.TrimSpace(msg.String())}
	}
	return resp, nil
}

// statusError is llama-server answering a POST with a non-200.
type statusError struct {
	path   string
	code   int
	status string
	body   string
}

func (e *statusError) Error() string {
	return fmt.Sprintf("llamacpp: %s: status %s: %s", e.path, e.status, e.body)
}

type llamaHealthProps struct {
	SlotsIdle       int `json:"slots_idle"`
	SlotsProcessing int `json:"slots_processing"`
}

func (i *instance) Health(ctx context.Context) (rt.Stats, error) {
	st := rt.Stats{ModelID: i.spec.ID, Restarts: i.sup.Restarts()}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, i.baseURL+"/health", nil)
	if err != nil {
		return st, err
	}
	client := &http.Client{Timeout: 3 * time.Second}
	resp, err := client.Do(req)
	if err != nil {
		return st, nil // unhealthy, not an error: supervisor is on it
	}
	defer resp.Body.Close()
	st.Healthy = resp.StatusCode == http.StatusOK
	var hp llamaHealthProps
	if json.NewDecoder(resp.Body).Decode(&hp) == nil {
		st.QueueDepth = hp.SlotsProcessing
	}
	// Physical footprint of the child (not RSS: mmap'd weights shared with
	// the page cache would be double counted). Feeds memory admission,
	// /api/v1/status and the heartbeat's ram_used_mb.
	if pid := i.sup.PID(); pid > 0 {
		if mb, err := memory.ProcessFootprintMB(pid); err == nil {
			st.MemUsedMB = mb
		}
	}
	return st, nil
}

func (i *instance) Shutdown(ctx context.Context) error {
	i.shutOnce.Do(func() {
		i.halted()
		close(i.stopping)
	})
	i.sup.Stop(ctx)
	return nil
}

// RuntimeBuildID implements runtime.BuildIdentified: the pinned llama.cpp
// build this instance is supervising, as published by teraflock/runtimes.
func (i *instance) RuntimeBuildID() string { return i.buildID }
