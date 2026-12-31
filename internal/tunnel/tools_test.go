package tunnel_test

import (
	"context"
	"errors"
	"strings"
	"testing"
	"time"

	tunnelv1 "github.com/teraflock/proto/gen/go/flock/tunnel/v1"
	typesv1 "github.com/teraflock/proto/gen/go/flock/types/v1"

	rt "github.com/teraflock/flockd/internal/runtime"
	"github.com/teraflock/flockd/internal/tunnel"
	"github.com/teraflock/flockd/internal/tunnel/fakecoord"
)

// toolEngine is imageEngine for tools: it records what it is given and
// reports serves for ServesTools. fail, when set, is what Complete returns.
type toolEngine struct {
	imageEngine
	serves bool
	fail   error
	// stream, when set, is what Complete answers with instead of the mock.
	stream []rt.Chunk
}

func (e *toolEngine) ServesTools(string) bool { return e.serves }

func (e *toolEngine) Complete(ctx context.Context, req rt.CompletionRequest) (rt.TokenStream, error) {
	if e.fail != nil {
		return nil, e.fail
	}
	if e.stream != nil {
		ch := make(chan rt.Chunk, len(e.stream))
		for _, c := range e.stream {
			ch <- c
		}
		close(ch)
		return rt.NewChanStream(ch, nil), nil
	}
	return e.imageEngine.Complete(ctx, req)
}

func toolHarness(t *testing.T, serves bool) (*harness, *toolEngine) {
	t.Helper()
	inst, err := rt.NewMockRuntime(0).Load(context.Background(), rt.ModelSpec{ID: "mock-8b"}, rt.ResourceBudget{MaxConcurrent: 4})
	if err != nil {
		t.Fatal(err)
	}
	eng := &toolEngine{imageEngine: imageEngine{engine: engine{inst}}, serves: serves}
	return newHarness(t, func(o *tunnel.Options) { o.Engine = eng }), eng
}

var wireTools = &typesv1.ChatTools{
	Definitions: []*typesv1.ToolDefinition{
		{Name: "get_weather", Description: "Current weather", ParametersJson: `{"properties":{"city":{"type":"string"}},"required":["city"],"type":"object"}`, Strict: true},
		{Name: "get_time"},
	},
	Choice:   typesv1.ToolChoiceMode_TOOL_CHOICE_MODE_REQUIRED,
	Parallel: true,
}

// collectCalls reads a dispatch's chunks to the done one and puts the
// tool-call deltas back together.
func collectCalls(t *testing.T, tokens <-chan *tunnelv1.TokenChunk) (text string, calls []rt.ToolCall, deltas int, done *tunnelv1.TokenChunk) {
	t.Helper()
	var asm rt.ToolCallAssembler
	deadline := time.After(10 * time.Second)
	for {
		select {
		case c, ok := <-tokens:
			if !ok {
				t.Fatal("token channel closed without a done chunk")
			}
			text += c.GetDelta()
			for _, d := range c.GetToolCalls() {
				deltas++
				asm.Add([]rt.ToolCallDelta{{Index: int(d.GetIndex()), ID: d.GetId(), Name: d.GetName(), ArgumentsDelta: d.GetArgumentsDelta()}})
			}
			if c.GetDone() {
				return text, asm.Calls(), deltas, c
			}
		case <-deadline:
			t.Fatal("timed out collecting tokens")
		}
	}
}

// A dispatch with tools reaches the runtime with its definitions, choice
// and conversation, and the answer's calls come back as
// TokenChunk.tool_calls ending in FINISH_REASON_TOOL_CALLS.
func TestAToolDispatchIsAnsweredWithToolCalls(t *testing.T) {
	h, eng := toolHarness(t, true)
	msgs := []*typesv1.ChatMessage{
		{Role: "user", Content: "weather?"},
		{Role: "assistant", ToolCalls: []*typesv1.ToolCall{{Id: "c1", Name: "get_weather", ArgumentsJson: `{"city":"Paris"}`}}},
		{Role: "tool", ToolCallId: "c1", Content: "rain"},
		{Role: "user", Content: "and everything else? " + rt.MockToolsMarker},
	}
	_, acks, tokens, err := h.coord.Dispatch(fakecoord.DispatchOpts{
		ModelID: "mock-8b", Kind: typesv1.RequestKind_REQUEST_KIND_CHAT, Messages: msgs, Tools: wireTools,
		Params: &typesv1.GenerationParams{Seed: 7},
	})
	if err != nil {
		t.Fatal(err)
	}
	accepted(t, acks)
	text, calls, deltas, done := collectCalls(t, tokens)
	if done.GetError() != "" || done.GetFinishReason() != typesv1.FinishReason_FINISH_REASON_TOOL_CALLS {
		t.Fatalf("done = %v", done)
	}
	if text != "" || len(calls) != 2 || deltas != 4 {
		t.Fatalf("text %q, calls %+v in %d deltas", text, calls, deltas)
	}
	if calls[0].Name != "get_weather" || calls[0].ArgumentsJSON != `{"city":"mock"}` || calls[0].ID == "" || calls[1].Name != "get_time" || calls[1].ArgumentsJSON != "{}" {
		t.Errorf("calls = %+v", calls)
	}
	if u := done.GetUsage(); u.GetCompletionTokens() != 4 || u.GetPromptTokens() == 0 {
		t.Errorf("usage = %v", u)
	}

	reqs := eng.seen()
	if len(reqs) != 1 {
		t.Fatalf("engine saw %d requests", len(reqs))
	}
	got := reqs[0]
	if got.Tools == nil || got.Tools.Choice != rt.ToolChoiceRequired || !got.Tools.Parallel || len(got.Tools.Definitions) != 2 {
		t.Fatalf("tools = %+v", got.Tools)
	}
	if d := got.Tools.Definitions[0]; d.Name != "get_weather" || d.Description != "Current weather" || !d.Strict || !strings.Contains(d.ParametersJSON, `"city"`) {
		t.Errorf("definition = %+v", d)
	}
	if m := got.Messages[1]; len(m.ToolCalls) != 1 || m.ToolCalls[0] != (rt.ToolCall{ID: "c1", Name: "get_weather", ArgumentsJSON: `{"city":"Paris"}`}) {
		t.Errorf("assistant message = %+v", m)
	}
	if m := got.Messages[2]; m.Role != "tool" || m.ToolCallID != "c1" || m.Content != "rain" {
		t.Errorf("tool message = %+v", m)
	}
}

func TestEveryToolChoiceAndFormatCrossesTheTunnel(t *testing.T) {
	h, eng := toolHarness(t, true)
	ask := func(tools *typesv1.ChatTools, format *typesv1.ResponseFormat) rt.CompletionRequest {
		t.Helper()
		_, acks, tokens, err := h.coord.Dispatch(fakecoord.DispatchOpts{
			ModelID: "mock-8b", Kind: typesv1.RequestKind_REQUEST_KIND_CHAT,
			Messages: []*typesv1.ChatMessage{{Role: "user", Content: "hi"}}, Tools: tools, ResponseFormat: format,
			Params: &typesv1.GenerationParams{Seed: 7, MaxTokens: 8},
		})
		if err != nil {
			t.Fatal(err)
		}
		accepted(t, acks)
		if _, _, _, done := collectCalls(t, tokens); done.GetError() != "" {
			t.Fatalf("error: %s", done.GetError())
		}
		reqs := eng.seen()
		return reqs[len(reqs)-1]
	}
	for mode, want := range map[typesv1.ToolChoiceMode]rt.ToolChoice{
		typesv1.ToolChoiceMode_TOOL_CHOICE_MODE_AUTO:     rt.ToolChoiceAuto,
		typesv1.ToolChoiceMode_TOOL_CHOICE_MODE_NONE:     rt.ToolChoiceNone,
		typesv1.ToolChoiceMode_TOOL_CHOICE_MODE_REQUIRED: rt.ToolChoiceRequired,
		typesv1.ToolChoiceMode_TOOL_CHOICE_MODE_NAMED:    rt.ToolChoiceNamed,
	} {
		got := ask(&typesv1.ChatTools{Definitions: wireTools.Definitions, Choice: mode, Name: "get_time"}, nil)
		if got.Tools == nil || got.Tools.Choice != want || got.Tools.Name != "get_time" || got.Tools.Parallel {
			t.Errorf("mode %v: tools = %+v", mode, got.Tools)
		}
	}
	got := ask(nil, &typesv1.ResponseFormat{Kind: typesv1.ResponseFormatKind_RESPONSE_FORMAT_KIND_JSON_SCHEMA, Name: "n", SchemaJson: `{"type":"object"}`, Strict: true})
	if f := got.ResponseFormat; f == nil || *f != (rt.ResponseFormat{Kind: rt.ResponseFormatJSONSchema, Name: "n", SchemaJSON: `{"type":"object"}`, Strict: true}) {
		t.Errorf("json_schema = %+v", f)
	}
	if got := ask(nil, &typesv1.ResponseFormat{Kind: typesv1.ResponseFormatKind_RESPONSE_FORMAT_KIND_JSON_OBJECT}); got.ResponseFormat == nil || got.ResponseFormat.Kind != rt.ResponseFormatJSONObject {
		t.Errorf("json_object = %+v", got.ResponseFormat)
	}
	// A request with neither is what it always was.
	if got := ask(nil, nil); got.Tools != nil || got.ResponseFormat != nil || got.WantsTools() {
		t.Errorf("plain request: tools %+v, format %+v", got.Tools, got.ResponseFormat)
	}
}

// An answer cut off inside a call ends with FINISH_REASON_LENGTH and the
// partial call is relayed.
func TestAToolCallCutOffIsRelayedWithLength(t *testing.T) {
	h, _ := toolHarness(t, true)
	_, acks, tokens, err := h.coord.Dispatch(fakecoord.DispatchOpts{
		ModelID: "mock-8b", Kind: typesv1.RequestKind_REQUEST_KIND_CHAT,
		Messages: []*typesv1.ChatMessage{{Role: "user", Content: "hi"}}, Tools: wireTools,
		Params: &typesv1.GenerationParams{Seed: 7, MaxTokens: 1},
	})
	if err != nil {
		t.Fatal(err)
	}
	accepted(t, acks)
	_, calls, _, done := collectCalls(t, tokens)
	if done.GetFinishReason() != typesv1.FinishReason_FINISH_REASON_LENGTH || len(calls) != 1 || calls[0].Name != "get_weather" || calls[0].ArgumentsJSON == `{"city":"mock"}` {
		t.Fatalf("done = %v, calls = %+v", done, calls)
	}
}

// Tools, a response format or tool messages for a model whose loaded
// instance does not serve them (a race with a reload: the coordinator
// sends them only where the node reported ModelState.tools) are declined
// as a model that is not ready. The runtime would drop them and answer in
// prose.
func TestAToolDispatchIsDeclinedWithoutToolSupport(t *testing.T) {
	h, eng := toolHarness(t, false)
	plain := []*typesv1.ChatMessage{{Role: "user", Content: "hi"}}
	for name, opts := range map[string]fakecoord.DispatchOpts{
		"tools":           {Messages: plain, Tools: wireTools},
		"response format": {Messages: plain, ResponseFormat: &typesv1.ResponseFormat{Kind: typesv1.ResponseFormatKind_RESPONSE_FORMAT_KIND_JSON_OBJECT}},
		"tool messages": {Messages: []*typesv1.ChatMessage{
			{Role: "assistant", ToolCalls: []*typesv1.ToolCall{{Id: "c1", Name: "f", ArgumentsJson: "{}"}}},
			{Role: "tool", ToolCallId: "c1", Content: "x"}}},
	} {
		opts.ModelID, opts.Kind = "mock-8b", typesv1.RequestKind_REQUEST_KIND_CHAT
		_, acks, _, err := h.coord.Dispatch(opts)
		if err != nil {
			t.Fatal(err)
		}
		select {
		case ack := <-acks:
			if ack.GetAccepted() || ack.GetRejectReason() != tunnel.RejectModelNotReady {
				t.Errorf("%s: accepted %t, reason %q; want declined as %q", name, ack.GetAccepted(), ack.GetRejectReason(), tunnel.RejectModelNotReady)
			}
		case <-time.After(5 * time.Second):
			t.Fatalf("%s: no ack", name)
		}
	}
	if n := len(eng.seen()); n != 0 {
		t.Fatalf("the runtime was given %d of the requests", n)
	}
	// A plain request to the same model is served.
	_, acks, tokens, err := h.coord.Dispatch(fakecoord.DispatchOpts{ModelID: "mock-8b", Kind: typesv1.RequestKind_REQUEST_KIND_CHAT, Messages: plain,
		Params: &typesv1.GenerationParams{Seed: 1, MaxTokens: 4}})
	if err != nil {
		t.Fatal(err)
	}
	accepted(t, acks)
	collect(t, tokens, 5*time.Second)
}

// A schema the runtime cannot compile ends the request with
// FINISH_REASON_ERROR, invalid_request set and the runtime's message as
// the error: the customer's mistake, which the coordinator neither retries
// nor holds against the node (proto design note 2026-12-31).
func TestASchemaErrorIsAnInvalidRequest(t *testing.T) {
	h, _ := toolHarness(t, true)
	for name, opts := range map[string]fakecoord.DispatchOpts{
		"response schema": {ResponseFormat: &typesv1.ResponseFormat{Kind: typesv1.ResponseFormatKind_RESPONSE_FORMAT_KIND_JSON_SCHEMA, SchemaJson: `{"type":"banana"}`}},
		"tool parameters": {Tools: &typesv1.ChatTools{Choice: typesv1.ToolChoiceMode_TOOL_CHOICE_MODE_REQUIRED,
			Definitions: []*typesv1.ToolDefinition{{Name: "f", ParametersJson: `{"type":"banana"}`}}}},
	} {
		opts.ModelID, opts.Kind = "mock-8b", typesv1.RequestKind_REQUEST_KIND_CHAT
		opts.Messages = []*typesv1.ChatMessage{{Role: "user", Content: "hi"}}
		_, acks, tokens, err := h.coord.Dispatch(opts)
		if err != nil {
			t.Fatal(err)
		}
		accepted(t, acks)
		_, done := collect(t, tokens, 5*time.Second)
		if done.GetFinishReason() != typesv1.FinishReason_FINISH_REASON_ERROR || !done.GetInvalidRequest() ||
			done.GetError() != "JSON schema error at #: unrecognized type banana" {
			t.Errorf("%s: done = %v", name, done)
		}
	}
}

// The same refusal told after the stream opened keeps the flag.
func TestASchemaErrorInTheStreamIsAnInvalidRequest(t *testing.T) {
	h, eng := toolHarness(t, true)
	eng.stream = []rt.Chunk{{Done: true, FinishReason: "error", Err: "JSON schema error at #: unrecognized type banana", InvalidInput: true}}
	_, acks, tokens, err := h.coord.Dispatch(fakecoord.DispatchOpts{
		ModelID: "mock-8b", Kind: typesv1.RequestKind_REQUEST_KIND_CHAT,
		Messages: []*typesv1.ChatMessage{{Role: "user", Content: "hi"}},
	})
	if err != nil {
		t.Fatal(err)
	}
	accepted(t, acks)
	_, done := collect(t, tokens, 5*time.Second)
	if done.GetFinishReason() != typesv1.FinishReason_FINISH_REASON_ERROR || !done.GetInvalidRequest() || !strings.HasPrefix(done.GetError(), "JSON schema error") {
		t.Fatalf("done = %v", done)
	}
}

// A node failure stays a node failure, and an answer is never flagged.
func TestOnlyARefusedRequestIsAnInvalidRequest(t *testing.T) {
	h, eng := toolHarness(t, true)
	dispatch := func() *tunnelv1.TokenChunk {
		t.Helper()
		_, acks, tokens, err := h.coord.Dispatch(fakecoord.DispatchOpts{
			ModelID: "mock-8b", Kind: typesv1.RequestKind_REQUEST_KIND_CHAT,
			Messages: []*typesv1.ChatMessage{{Role: "user", Content: "hi"}}, Tools: wireTools,
		})
		if err != nil {
			t.Fatal(err)
		}
		accepted(t, acks)
		_, _, _, done := collectCalls(t, tokens)
		return done
	}
	if done := dispatch(); done.GetInvalidRequest() || done.GetFinishReason() != typesv1.FinishReason_FINISH_REASON_TOOL_CALLS {
		t.Errorf("an answer: done = %v", done)
	}
	eng.stream = []rt.Chunk{{Done: true, FinishReason: "error", Err: "llamacpp: Compute error."}}
	if done := dispatch(); done.GetInvalidRequest() || done.GetFinishReason() != typesv1.FinishReason_FINISH_REASON_ERROR {
		t.Errorf("a runtime failure in the stream: done = %v", done)
	}
	eng.stream = nil
	eng.fail = errors.New("llamacpp: the model's answer was not the tool call the request requires")
	if done := dispatch(); done.GetInvalidRequest() || done.GetFinishReason() != typesv1.FinishReason_FINISH_REASON_ERROR || done.GetError() == "" {
		t.Errorf("a broken promise: done = %v", done)
	}
}
