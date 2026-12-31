package localapi

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math/rand"
	"net/http"
	"sort"
	"strings"
	"time"

	"github.com/teraflock/flockd/internal/engine"
	"github.com/teraflock/flockd/internal/governor"
	"github.com/teraflock/flockd/internal/models"
	rt "github.com/teraflock/flockd/internal/runtime"
)

// ---- OpenAI wire shapes (subset) ----

type oaError struct {
	Error struct {
		Message string `json:"message"`
		Type    string `json:"type"`
		// Param names the request field at fault, where one is.
		Param string `json:"param,omitempty"`
		Code  string `json:"code,omitempty"`
	} `json:"error"`
}

func writeOpenAIError(w http.ResponseWriter, status int, typ, msg string) {
	var e oaError
	e.Error.Message = msg
	e.Error.Type = typ
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(e)
}

// writeEngineError maps engine/governor errors to OpenAI-shaped responses.
func writeEngineError(w http.ResponseWriter, err error) {
	var nse governor.ErrNotServing
	switch {
	case errors.As(err, &nse):
		writeOpenAIError(w, http.StatusServiceUnavailable, "server_error",
			fmt.Sprintf("node is not serving right now (%s); retry shortly", nse.State))
	case rt.IsInvalidInput(err):
		// The runtime refused the input itself (an embedding input over
		// the model's context): the caller's to fix, not a server fault.
		writeOpenAIError(w, http.StatusBadRequest, "invalid_request_error", err.Error())
	case errors.Is(err, engine.ErrDecisionModel), errors.Is(err, engine.ErrWrongKind):
		// Same status, code and wording as the mesh gateway: the model is
		// served by another endpoint, which the message names.
		writeAPIError(w, http.StatusNotFound, "invalid_request_error", "model_not_found", err.Error())
	case errors.Is(err, engine.ErrModelNotFound):
		writeOpenAIError(w, http.StatusNotFound, "invalid_request_error", err.Error())
	case errors.Is(err, rt.ErrNoImageInput):
		// Same code as the mesh gateway's answer for such a model.
		writeAPIError(w, http.StatusBadRequest, "invalid_request_error", "unsupported_content_type",
			"the loaded model does not take image input: it has no vision projector (models that do show image_input in GET /api/v1/models). Send text only")
	default:
		writeOpenAIError(w, http.StatusInternalServerError, "server_error", err.Error())
	}
}

// writeGenerationError is writeEngineError for a chat or completion
// request. A schema the runtime refused to compile gets the gateway's
// code for it, invalid_json_schema, and names the parameter that held
// the schema, so a client sees the same error here and on the mesh.
func writeGenerationError(w http.ResponseWriter, creq rt.CompletionRequest, err error) {
	if rt.IsInvalidInput(err) && (creq.ResponseFormat != nil || creq.Tools != nil) {
		param := "tools"
		if creq.ResponseFormat != nil {
			param = "response_format"
		}
		writeParamError(w, http.StatusBadRequest, codeInvalidJSONSchema, param, err.Error())
		return
	}
	writeEngineError(w, err)
}

// oaMessage is one request message. content is a string or the OpenAI
// list of content parts; see content.go.
type oaMessage struct {
	Role    string
	Content string
	// parts is the content in order when the message carries an image;
	// nil for a text-only message.
	parts []rt.ContentPart
	// problem is why the content cannot be served, reported as a 400.
	problem string
	// toolCalls is an assistant message's earlier calls and toolCallID a
	// "tool" message's call id (tools.go); toolProblem is why the calls
	// cannot be served.
	toolCalls   []rt.ToolCall
	toolCallID  string
	toolProblem string
}

type oaChatRequest struct {
	Model            string      `json:"model"`
	Messages         []oaMessage `json:"messages"`
	Prompt           any         `json:"prompt"` // /v1/completions: string or [string]
	Stream           bool        `json:"stream"`
	MaxTokens        int         `json:"max_tokens"`
	MaxCompletionTok int         `json:"max_completion_tokens"`
	Temperature      *float64    `json:"temperature"`
	TopP             *float64    `json:"top_p"`
	Seed             *uint64     `json:"seed"`
	Stop             any         `json:"stop"` // string or [string]
	FrequencyPenalty float64     `json:"frequency_penalty"`
	PresencePenalty  float64     `json:"presence_penalty"`
	StreamOptions    *struct {
		IncludeUsage bool `json:"include_usage"`
	} `json:"stream_options"`
	// How much a reasoning model thinks, in the spellings clients use
	// (see reasoningEffort).
	ReasoningEffort *string `json:"reasoning_effort"`
	Reasoning       *struct {
		Effort *string `json:"effort"`
	} `json:"reasoning"`
	EnableThinking     *bool `json:"enable_thinking"`
	ChatTemplateKwargs *struct {
		EnableThinking *bool `json:"enable_thinking"`
	} `json:"chat_template_kwargs"`
	// Tool calling and structured output, /v1/chat/completions only (see
	// chatTools in tools.go). functions and function_call are OpenAI's
	// legacy spelling, decoded to be refused.
	Tools             json.RawMessage `json:"tools"`
	ToolChoice        json.RawMessage `json:"tool_choice"`
	ParallelToolCalls *bool           `json:"parallel_tool_calls"`
	ResponseFormat    json.RawMessage `json:"response_format"`
	Functions         json.RawMessage `json:"functions"`
	FunctionCall      json.RawMessage `json:"function_call"`
}

// reasoningEffort reads the request's reasoning setting, the same four
// spellings the mesh gateway takes, first one present wins:
//
//	reasoning_effort: "none" | "minimal" | "low" | "medium" | "high"
//	reasoning: {"effort": ...}
//	chat_template_kwargs: {"enable_thinking": false}
//	enable_thinking: false
//
// enable_thinking true is the model's default (""). ok is false for an
// effort that is none of the values above.
func (r *oaChatRequest) reasoningEffort() (effort string, ok bool) {
	switch {
	case r.ReasoningEffort != nil:
		return rt.NormalizeReasoningEffort(*r.ReasoningEffort)
	case r.Reasoning != nil && r.Reasoning.Effort != nil:
		return rt.NormalizeReasoningEffort(*r.Reasoning.Effort)
	case r.ChatTemplateKwargs != nil && r.ChatTemplateKwargs.EnableThinking != nil:
		return thinkingEffort(*r.ChatTemplateKwargs.EnableThinking), true
	case r.EnableThinking != nil:
		return thinkingEffort(*r.EnableThinking), true
	}
	return "", true
}

func thinkingEffort(enabled bool) string {
	if enabled {
		return ""
	}
	return rt.ReasoningNone
}

func (r *oaChatRequest) params() rt.GenerationParams {
	p := rt.GenerationParams{
		Temperature:      0.8,
		MaxTokens:        r.MaxTokens,
		FrequencyPenalty: r.FrequencyPenalty,
		PresencePenalty:  r.PresencePenalty,
	}
	if r.MaxCompletionTok > 0 {
		p.MaxTokens = r.MaxCompletionTok
	}
	// No max_tokens means no limit, as every OpenAI-compatible server has
	// it: the reply runs until the model stops or its context is full
	// (the runtime then ends it with finish_reason "length"). 0 is how
	// GenerationParams says "no limit". Until v0.9.7 this was 256, which
	// a thinking model could spend entirely on its reasoning.
	if p.MaxTokens < 0 {
		p.MaxTokens = 0
	}
	if r.Temperature != nil {
		p.Temperature = *r.Temperature
	}
	if r.TopP != nil {
		p.TopP = *r.TopP
	}
	if r.Seed != nil {
		p.Seed = *r.Seed
	} else {
		// Seed is always set so dispatch retries and canary comparisons are
		// deterministic (SPEC §6).
		p.Seed = rand.Uint64() //nolint:gosec
	}
	switch s := r.Stop.(type) {
	case string:
		p.Stop = []string{s}
	case []any:
		for _, v := range s {
			if str, ok := v.(string); ok {
				p.Stop = append(p.Stop, str)
			}
		}
	}
	return p
}

type oaUsage struct {
	PromptTokens     int `json:"prompt_tokens"`
	CompletionTokens int `json:"completion_tokens"`
	TotalTokens      int `json:"total_tokens"`
}

func usageOf(u rt.Usage) oaUsage {
	return oaUsage{
		PromptTokens:     u.PromptTokens,
		CompletionTokens: u.CompletionTokens,
		TotalTokens:      u.PromptTokens + u.CompletionTokens,
	}
}

func mapFinish(reason string) string {
	switch reason {
	case "length":
		return "length"
	case rt.FinishToolCalls:
		return "tool_calls"
	case "cancelled", "error":
		return "stop" // OpenAI has no cancel finish; stream just ends
	default:
		return "stop"
	}
}

// ---- GET /v1/models ----

func (s *Server) handleListModels(w http.ResponseWriter, _ *http.Request) {
	type model struct {
		ID      string `json:"id"`
		Object  string `json:"object"`
		Created int64  `json:"created"`
		OwnedBy string `json:"owned_by"`
		// InputModalities is what a message to the model may carry, the
		// field the mesh gateway publishes: ["text"], or ["text","image"]
		// when the loaded instance has its vision projector.
		InputModalities []string `json:"input_modalities"`
		// Kind is what the model is for, and the rest what a request to
		// a media model may ask: enough to build a valid request from
		// this list alone (proto design note 2026-11-30-media-output).
		Kind        string   `json:"kind"`
		Voices      []string `json:"voices,omitempty"`       // speech
		Formats     []string `json:"formats,omitempty"`      // speech, image
		Sizes       []string `json:"sizes,omitempty"`        // image
		DefaultSize string   `json:"default_size,omitempty"` // image
	}
	out := struct {
		Object string  `json:"object"`
		Data   []model `json:"data"`
	}{Object: "list"}
	for _, m := range s.deps.Engine.Models() {
		modalities := []string{"text"}
		if rt.TakesImages(m.Instance) {
			modalities = append(modalities, "image")
		}
		row := model{ID: m.Spec.ID, Object: "model", Created: s.start.Unix(), OwnedBy: "teraflock",
			InputModalities: modalities, Kind: m.Spec.ServedKind()}
		if sp := m.Spec.Speech; sp != nil {
			row.Voices, row.Formats = sp.Voices, sp.Formats
		}
		if im := m.Spec.Image; im != nil {
			row.Sizes, row.DefaultSize, row.Formats = im.Sizes, im.DefaultSize, im.Formats
		}
		out.Data = append(out.Data, row)
	}
	// A stable order: the list is what a client builds requests from.
	sort.Slice(out.Data, func(i, j int) bool { return out.Data[i].ID < out.Data[j].ID })
	writeJSON(w, http.StatusOK, out)
}

// ---- POST /v1/chat/completions ----

func (s *Server) handleChatCompletions(w http.ResponseWriter, r *http.Request) {
	var req oaChatRequest
	if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, maxChatBody)).Decode(&req); err != nil {
		var tooLarge *http.MaxBytesError
		if errors.As(err, &tooLarge) {
			writeAPIError(w, http.StatusRequestEntityTooLarge, "invalid_request_error", "request_too_large",
				fmt.Sprintf("request body exceeds %d MiB", maxChatBody>>20))
			return
		}
		writeOpenAIError(w, http.StatusBadRequest, "invalid_request_error", "invalid JSON body: "+err.Error())
		return
	}
	if len(req.Messages) == 0 {
		writeOpenAIError(w, http.StatusBadRequest, "invalid_request_error", "messages is required")
		return
	}
	if code, msg := checkContent(req.Messages); code != "" {
		writeAPIError(w, http.StatusBadRequest, "invalid_request_error", code, msg)
		return
	}
	effort, ok := req.reasoningEffort()
	if !ok {
		writeAPIError(w, http.StatusBadRequest, "invalid_request_error", "invalid_reasoning_effort",
			`reasoning_effort must be "none", "minimal", "low", "medium" or "high"`)
		return
	}
	creq := rt.CompletionRequest{
		ID:     newRequestID(),
		Model:  s.resolveModel(r.Context(), req.Model),
		Kind:   rt.KindChat,
		Params: req.params(),
	}
	creq.Params.ReasoningEffort = effort
	tools, format, problem := req.chatTools()
	if problem == nil {
		problem = checkToolMessages(req.Messages)
	}
	if problem != nil {
		writeParamError(w, http.StatusBadRequest, problem.code, problem.param, problem.msg)
		return
	}
	creq.Tools, creq.ResponseFormat = tools, format
	for _, m := range req.Messages {
		creq.Messages = append(creq.Messages, rt.Message{Role: m.Role, Content: m.Content, Parts: m.parts,
			ToolCalls: m.toolCalls, ToolCallID: m.toolCallID})
	}
	s.serveGeneration(w, r, req, creq, "chat.completion")
}

// ---- POST /v1/completions ----

func (s *Server) handleCompletions(w http.ResponseWriter, r *http.Request) {
	var req oaChatRequest
	if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 16<<20)).Decode(&req); err != nil {
		writeOpenAIError(w, http.StatusBadRequest, "invalid_request_error", "invalid JSON body: "+err.Error())
		return
	}
	prompt := ""
	switch p := req.Prompt.(type) {
	case string:
		prompt = p
	case []any:
		for _, v := range p {
			if str, ok := v.(string); ok {
				prompt += str
			}
		}
	}
	if prompt == "" {
		writeOpenAIError(w, http.StatusBadRequest, "invalid_request_error", "prompt is required")
		return
	}
	creq := rt.CompletionRequest{
		ID:     newRequestID(),
		Model:  s.resolveModel(r.Context(), req.Model),
		Kind:   rt.KindCompletion,
		Prompt: prompt,
		Params: req.params(),
	}
	s.serveGeneration(w, r, req, creq, "text_completion")
}

// serveGeneration handles both streaming SSE and non-streaming modes.
func (s *Server) serveGeneration(w http.ResponseWriter, r *http.Request, oa oaChatRequest, creq rt.CompletionRequest, object string) {
	stream, err := s.complete(r.Context(), creq)
	if err != nil {
		writeGenerationError(w, creq, err)
		return
	}

	model := creq.Model
	if model == "" {
		model = s.deps.Engine.DefaultModel()
	}
	id := "chatcmpl-" + creq.ID
	created := time.Now().Unix()
	chat := object == "chat.completion"

	if !oa.Stream {
		defer stream.Close()
		text, reasoning, calls, usage, finish, derr := drainAnswer(stream)
		if derr != nil {
			writeGenerationError(w, creq, derr)
			return
		}
		resp := map[string]any{
			"id":      id,
			"object":  object,
			"created": created,
			"model":   model,
			"usage":   usageOf(usage),
		}
		if chat {
			// reasoning_content is the OpenAI-compatible extension
			// (DeepSeek, llama.cpp) for chain-of-thought; present only
			// when the model produced any.
			msg := map[string]any{"role": "assistant", "content": text}
			if reasoning != "" {
				msg["reasoning_content"] = reasoning
			}
			if len(calls) > 0 {
				// An answer that is only calls has null content, as
				// OpenAI's has.
				if text == "" {
					msg["content"] = nil
				}
				msg["tool_calls"] = toolCallsOut(calls)
			}
			resp["choices"] = []map[string]any{{
				"index":         0,
				"message":       msg,
				"finish_reason": mapFinish(finish),
			}}
		} else {
			// Text completions have no reasoning field: nothing is dropped.
			resp["choices"] = []map[string]any{{
				"index":         0,
				"text":          reasoning + text,
				"finish_reason": mapFinish(finish),
			}}
		}
		writeJSON(w, http.StatusOK, resp)
		return
	}

	// Streaming SSE.
	defer stream.Close()
	fl, ok := w.(http.Flusher)
	if !ok {
		writeOpenAIError(w, http.StatusInternalServerError, "server_error", "streaming unsupported by connection")
		return
	}
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")
	w.WriteHeader(http.StatusOK)

	emit := func(payload any) {
		raw, _ := json.Marshal(payload)
		fmt.Fprintf(w, "data: %s\n\n", raw)
		fl.Flush()
	}

	sentRole := false
	streamObj := object
	if chat {
		streamObj = "chat.completion.chunk"
	}
	for {
		chunk, rerr := stream.Recv()
		if rerr != nil {
			break // EOF or transport error: finish with [DONE]
		}
		if chunk.Err != "" {
			// Emit an error frame the SDKs surface, then end.
			emit(map[string]any{"error": map[string]any{"message": chunk.Err, "type": "server_error"}})
			break
		}
		if chunk.Delta != "" || chunk.Reasoning != "" || (chat && len(chunk.ToolCalls) > 0) {
			var choice map[string]any
			if chat {
				delta := map[string]any{}
				if chunk.Delta != "" {
					delta["content"] = chunk.Delta
				}
				if chunk.Reasoning != "" {
					delta["reasoning_content"] = chunk.Reasoning
				}
				// The pieces of the answer's calls, also the one a final
				// chunk carries (the call the answer was cut off inside):
				// it goes out here, before the chunk with finish_reason.
				if len(chunk.ToolCalls) > 0 {
					delta["tool_calls"] = toolDeltasOut(chunk.ToolCalls)
				}
				if !sentRole {
					delta["role"] = "assistant"
					sentRole = true
				}
				choice = map[string]any{"index": 0, "delta": delta, "finish_reason": nil}
			} else {
				choice = map[string]any{"index": 0, "text": chunk.Reasoning + chunk.Delta, "finish_reason": nil}
			}
			emit(map[string]any{
				"id": id, "object": streamObj, "created": created, "model": model,
				"choices": []map[string]any{choice},
			})
		}
		if chunk.Done {
			var choice map[string]any
			if chat {
				choice = map[string]any{"index": 0, "delta": map[string]any{}, "finish_reason": mapFinish(chunk.FinishReason)}
			} else {
				choice = map[string]any{"index": 0, "text": "", "finish_reason": mapFinish(chunk.FinishReason)}
			}
			final := map[string]any{
				"id": id, "object": streamObj, "created": created, "model": model,
				"choices": []map[string]any{choice},
			}
			if chunk.Usage != nil && (oa.StreamOptions == nil || oa.StreamOptions.IncludeUsage) {
				final["usage"] = usageOf(*chunk.Usage)
			}
			emit(final)
			break
		}
	}
	fmt.Fprint(w, "data: [DONE]\n\n")
	fl.Flush()
}

// ---- POST /v1/embeddings ----

func (s *Server) handleEmbeddings(w http.ResponseWriter, r *http.Request) {
	var req struct {
		Model string `json:"model"`
		Input any    `json:"input"`
	}
	if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 16<<20)).Decode(&req); err != nil {
		writeOpenAIError(w, http.StatusBadRequest, "invalid_request_error", "invalid JSON body: "+err.Error())
		return
	}
	var input []string
	switch v := req.Input.(type) {
	case string:
		input = []string{v}
	case []any:
		for _, item := range v {
			if str, ok := item.(string); ok {
				input = append(input, str)
			}
		}
	}
	if len(input) == 0 {
		writeOpenAIError(w, http.StatusBadRequest, "invalid_request_error", "input is required")
		return
	}

	modelID := s.resolveModel(r.Context(), req.Model)
	stream, err := s.complete(r.Context(), rt.CompletionRequest{
		ID:             newRequestID(),
		Model:          modelID,
		Kind:           rt.KindEmbedding,
		EmbeddingInput: input,
	})
	if err != nil {
		writeEngineError(w, err)
		return
	}
	defer stream.Close()

	var vecs [][]float32
	var usage rt.Usage
	for {
		chunk, rerr := stream.Recv()
		if rerr != nil {
			if errors.Is(rerr, io.EOF) {
				break
			}
			writeEngineError(w, rerr)
			return
		}
		vecs = append(vecs, chunk.Embeddings...)
		if chunk.Usage != nil {
			usage = *chunk.Usage
		}
		if chunk.Done {
			break
		}
	}

	model := modelID
	if model == "" {
		model = s.deps.Engine.DefaultModel()
	}
	type embedding struct {
		Object    string    `json:"object"`
		Index     int       `json:"index"`
		Embedding []float32 `json:"embedding"`
	}
	out := struct {
		Object string      `json:"object"`
		Data   []embedding `json:"data"`
		Model  string      `json:"model"`
		Usage  oaUsage     `json:"usage"`
	}{Object: "list", Model: model, Usage: usageOf(usage)}
	for i, v := range vecs {
		out.Data = append(out.Data, embedding{Object: "embedding", Index: i, Embedding: v})
	}
	writeJSON(w, http.StatusOK, out)
}

// drainAnswer reads a generation to its end: the text, the reasoning and
// the tool calls put back together. An error the runtime reports in the
// stream keeps what it is (an input it refused stays a 400).
func drainAnswer(ts rt.TokenStream) (text, reasoning string, calls []rt.ToolCall, usage rt.Usage, finish string, err error) {
	var asm rt.ToolCallAssembler
	var tb, rb strings.Builder
	for {
		c, rerr := ts.Recv()
		if rerr != nil {
			if !errors.Is(rerr, io.EOF) {
				err = rerr
			}
			break
		}
		tb.WriteString(c.Delta)
		rb.WriteString(c.Reasoning)
		asm.Add(c.ToolCalls)
		if c.Usage != nil {
			usage = *c.Usage
		}
		if c.FinishReason != "" {
			finish = c.FinishReason
		}
		if c.Err != "" {
			if c.InvalidInput {
				err = &rt.InvalidInputError{Msg: c.Err}
			} else {
				err = errors.New(c.Err)
			}
			break
		}
	}
	return tb.String(), rb.String(), asm.Calls(), usage, finish, err
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}

func newRequestID() string {
	return fmt.Sprintf("%08x%08x", rand.Uint32(), rand.Uint32()) //nolint:gosec
}

// resolveModel maps the model a /v1 request names onto the concrete model
// id this node serves it with. The mesh gateway's public names work
// locally too:
//
//   - a concrete id (`laya-q8_0`, or an operator's own model) is itself;
//   - `flock/<manifest id>` and the bare manifest id (`flock/laya`, `laya`)
//     name every quant of that catalog manifest. The gateway serves the
//     manifest's first quant; a node prefers the quant it already has —
//     loaded, else on disk — and falls back to the first.
//
// "" stays "" (the default model). A name nothing matches is returned
// without its `flock/` prefix, for the caller's 404. Responses always
// carry the concrete id.
func (s *Server) resolveModel(ctx context.Context, name string) string {
	bare := strings.TrimPrefix(name, "flock/")
	if bare == "" {
		return bare
	}
	loaded := map[string]bool{}
	var loadedQuants []string // loaded quants of manifest `bare`, by id
	for _, m := range s.deps.Engine.Models() {
		loaded[m.Spec.ID] = true
		if models.ManifestIDOf(m.Spec.ID, m.Spec.Quant) == bare {
			loadedQuants = append(loadedQuants, m.Spec.ID)
		}
	}
	installed := func(id string) bool { return s.deps.Models != nil && s.deps.Models.Has(id) }
	if loaded[bare] || installed(bare) {
		return bare
	}
	var quants []models.CatalogModel
	if ops := s.deps.ModelOps; ops != nil {
		// Lookup refetches the catalog once on a miss (rate-limited), so
		// a model promoted since the last fetch resolves too.
		if _, ok, err := ops.Lookup(ctx, bare); err == nil && ok {
			return bare
		}
		if cat, err := ops.Catalog(ctx, false); err == nil {
			quants = cat.Quants(bare)
		}
	}
	for _, q := range quants {
		if loaded[q.ID] {
			return q.ID
		}
	}
	if len(loadedQuants) > 0 { // loaded but not (or no longer) in the catalog
		sort.Strings(loadedQuants)
		return loadedQuants[0]
	}
	for _, q := range quants {
		if installed(q.ID) {
			return q.ID
		}
	}
	if len(quants) > 0 {
		return quants[0].ID
	}
	return bare
}

// complete dispatches to the engine, loading the model first when it is on
// disk but not in memory (idle-unloaded, or never loaded since the daemon
// started). Memory admission applies: a load that does not fit returns
// modelops.ErrOverMemory, surfaced as the usual engine error. Models that
// are not on disk still fail with the not-loaded error rather than
// triggering a download from a chat request.
func (s *Server) complete(ctx context.Context, creq rt.CompletionRequest) (rt.TokenStream, error) {
	// A chat, completion or embedding request for a decision model is
	// refused before anything is loaded for it: the engine refuses a
	// loaded one, this covers the one that is only on disk.
	if creq.Kind != rt.KindDecision && creq.Model != "" && s.isDecisionModel(ctx, creq.Model) {
		return nil, engine.DecisionModelError(creq.Model)
	}
	// The same for a speech or image model: it answers its own endpoint
	// only, and is not loaded to be told so.
	if creq.Model != "" && creq.Kind != rt.KindSpeech && creq.Kind != rt.KindImage {
		if m, ok := s.servedModel(ctx, creq.Model); ok && (m.kind == rt.ServedSpeech || m.kind == rt.ServedImage) {
			return nil, engine.WrongKindError(creq.Model, m.kind)
		}
	}
	stream, err := s.deps.Engine.Complete(ctx, creq)
	if !errors.Is(err, engine.ErrModelNotFound) || creq.Model == "" ||
		s.deps.ModelOps == nil || s.deps.Models == nil || !s.deps.Models.Has(creq.Model) {
		return stream, err
	}
	if lerr := s.deps.ModelOps.Load(ctx, creq.Model); lerr != nil {
		return nil, fmt.Errorf("%w: load on demand: %v", engine.ErrModelNotFound, lerr)
	}
	return s.deps.Engine.Complete(ctx, creq)
}
