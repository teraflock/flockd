package runtime

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"strings"
	"testing"
)

var (
	mockWeather = ToolDefinition{Name: "get_weather", ParametersJSON: `{"properties":{"city":{"type":"string"},"days":{"maximum":7,"minimum":1,"type":"integer"},"unit":{"enum":["c","f"],"type":"string"}},"required":["city","days","unit"],"type":"object"}`}
	mockTime    = ToolDefinition{Name: "get_time"}
)

type mockAnswer struct {
	text, reasoning, finish string
	calls                   []ToolCall
	deltas                  []ToolCallDelta
	usage                   Usage
	tokens                  int
}

func mockAsk(t *testing.T, inst Instance, req CompletionRequest) mockAnswer {
	t.Helper()
	req.Kind = KindChat
	ts, err := inst.Complete(context.Background(), req)
	if err != nil {
		t.Fatalf("complete: %v", err)
	}
	defer ts.Close()
	var a mockAnswer
	var asm ToolCallAssembler
	for {
		c, err := ts.Recv()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil || c.Err != "" {
			t.Fatalf("recv: %v %s", err, c.Err)
		}
		a.text += c.Delta
		a.reasoning += c.Reasoning
		a.deltas = append(a.deltas, c.ToolCalls...)
		asm.Add(c.ToolCalls)
		a.tokens += c.TokenCount
		if c.Done {
			a.finish, a.usage = c.FinishReason, *c.Usage
		}
	}
	a.calls = asm.Calls()
	return a
}

func user(text string) []Message { return []Message{{Role: "user", Content: text}} }

func tools(choice ToolChoice, parallel bool, name string) *Tools {
	return &Tools{Definitions: []ToolDefinition{mockWeather, mockTime}, Choice: choice, Parallel: parallel, Name: name}
}

func TestMockToolChoices(t *testing.T) {
	inst := loadMock(t, 0)
	if !ServesTools(inst) {
		t.Fatal("the mock chat model must report that it serves tools")
	}
	names := func(a mockAnswer) string {
		var out []string
		for _, c := range a.calls {
			out = append(out, c.Name)
		}
		return strings.Join(out, ",")
	}
	cases := []struct {
		name   string
		tools  *Tools
		msgs   []Message
		calls  string // "" = text
		finish string
	}{
		{"auto without a marker answers in text", tools(ToolChoiceAuto, true, ""), user("hello"), "", ""},
		{"auto with [tool] calls the first function", tools(ToolChoiceAuto, true, ""), user("weather [tool] please"), "get_weather", FinishToolCalls},
		{"auto with [tools] calls every function", tools(ToolChoiceAuto, true, ""), user("[tools]"), "get_weather,get_time", FinishToolCalls},
		{"auto with [tools] and parallel off calls one", tools(ToolChoiceAuto, false, ""), user("[tools]"), "get_weather", FinishToolCalls},
		{"an unset choice with definitions is auto", tools(ToolChoiceUnspecified, true, ""), user("[tool]"), "get_weather", FinishToolCalls},
		{"auto after a tool result answers in text", tools(ToolChoiceAuto, true, ""), []Message{
			{Role: "user", Content: "[tool]"},
			{Role: "assistant", ToolCalls: []ToolCall{{ID: "c1", Name: "get_weather", ArgumentsJSON: "{}"}}},
			{Role: "tool", ToolCallID: "c1", Content: "rain"}}, "", ""},
		{"required always calls", tools(ToolChoiceRequired, true, ""), user("hello"), "get_weather", FinishToolCalls},
		{"required with [tools] calls every function", tools(ToolChoiceRequired, true, ""), user("[tools]"), "get_weather,get_time", FinishToolCalls},
		{"required with parallel off calls one", tools(ToolChoiceRequired, false, ""), user("[tools]"), "get_weather", FinishToolCalls},
		{"named calls that function", tools(ToolChoiceNamed, true, "get_time"), user("[tools]"), "get_time", FinishToolCalls},
		{"none never calls", tools(ToolChoiceNone, true, ""), user("[tools] [tool]"), "", ""},
	}
	for _, c := range cases {
		a := mockAsk(t, inst, CompletionRequest{Messages: c.msgs, Tools: c.tools, Params: GenerationParams{Seed: 7, MaxTokens: 16}})
		if names(a) != c.calls {
			t.Errorf("%s: calls = %q, want %q", c.name, names(a), c.calls)
		}
		if c.calls == "" {
			if a.text == "" || a.finish == FinishToolCalls {
				t.Errorf("%s: want text, got %+v", c.name, a)
			}
			continue
		}
		if a.finish != c.finish || a.text != "" {
			t.Errorf("%s: finish = %q, text = %q", c.name, a.finish, a.text)
		}
		for _, call := range a.calls {
			if !strings.HasPrefix(call.ID, "call_mock") || !json.Valid([]byte(call.ArgumentsJSON)) {
				t.Errorf("%s: call %+v", c.name, call)
			}
		}
		if a.usage.CompletionTokens != a.tokens || a.usage.PromptTokens == 0 {
			t.Errorf("%s: usage %+v for %d streamed tokens", c.name, a.usage, a.tokens)
		}
	}
}

func TestMockToolCallShape(t *testing.T) {
	inst := loadMock(t, 0)
	req := CompletionRequest{Messages: user("[tools]"), Tools: tools(ToolChoiceRequired, true, ""), Params: GenerationParams{Seed: 3}}
	a := mockAsk(t, inst, req)
	// Arguments are the smallest value the schema allows: valid under strict.
	if a.calls[0].ArgumentsJSON != `{"city":"mock","days":1,"unit":"c"}` || a.calls[1].ArgumentsJSON != `{}` {
		t.Errorf("arguments = %q, %q", a.calls[0].ArgumentsJSON, a.calls[1].ArgumentsJSON)
	}
	// Two deltas a call: index, id and name on the first, the rest of the
	// arguments on the second.
	if len(a.deltas) != 4 || a.deltas[0].ID == "" || a.deltas[0].Name != "get_weather" || a.deltas[1].ID != "" || a.deltas[1].Name != "" ||
		a.deltas[1].Index != 0 || a.deltas[2].Index != 1 || a.deltas[0].ArgumentsDelta == "" || a.deltas[1].ArgumentsDelta == "" {
		t.Errorf("deltas = %+v", a.deltas)
	}
	if a.calls[0].ID == a.calls[1].ID {
		t.Errorf("two calls share the id %q", a.calls[0].ID)
	}
	// Same request, same answer, ids included; another seed, other ids.
	b := mockAsk(t, inst, req)
	if a.calls[0] != b.calls[0] || a.calls[1] != b.calls[1] {
		t.Errorf("not deterministic: %+v vs %+v", a.calls, b.calls)
	}
	req.Params.Seed = 4
	if c := mockAsk(t, inst, req); c.calls[0].ID == a.calls[0].ID {
		t.Error("another seed gave the same id")
	}
}

func TestMockToolCallCutOff(t *testing.T) {
	inst := loadMock(t, 0)
	a := mockAsk(t, inst, CompletionRequest{Messages: user("[tools]"), Tools: tools(ToolChoiceRequired, true, ""), Params: GenerationParams{Seed: 3, MaxTokens: 1}})
	if a.finish != "length" || len(a.calls) != 1 || a.calls[0].Name != "get_weather" || json.Valid([]byte(a.calls[0].ArgumentsJSON)) || a.usage.CompletionTokens != 1 {
		t.Errorf("cut inside the first call = %+v", a)
	}
}

func TestMockToolsWithReasoning(t *testing.T) {
	mock := NewMockRuntime(0)
	mock.ReasoningTokens = 3
	inst, err := mock.Load(context.Background(), ModelSpec{ID: "mock-8b"}, ResourceBudget{})
	if err != nil {
		t.Fatal(err)
	}
	a := mockAsk(t, inst, CompletionRequest{Messages: user("[tool]"), Tools: tools(ToolChoiceAuto, true, ""), Params: GenerationParams{Seed: 3}})
	if a.reasoning == "" || len(a.calls) != 1 || a.finish != FinishToolCalls || a.usage.CompletionTokens != 5 {
		t.Errorf("answer = %+v", a)
	}
}

func TestMockResponseFormats(t *testing.T) {
	inst := loadMock(t, 0)
	a := mockAsk(t, inst, CompletionRequest{Messages: user("hi"), ResponseFormat: &ResponseFormat{Kind: ResponseFormatJSONObject}, Params: GenerationParams{Seed: 1}})
	var obj map[string]string
	if err := json.Unmarshal([]byte(a.text), &obj); err != nil || obj["mock"] == "" || a.finish != "stop" {
		t.Errorf("json_object = %q (%v), finish %q", a.text, err, a.finish)
	}
	const schema = `{"$defs":{"pt":{"properties":{"x":{"type":"integer"}},"required":["x"],"type":"object"}},` +
		`"properties":{"at":{"$ref":"#/$defs/pt"},"kind":{"enum":["tower","bridge"]},"name":{"minLength":6,"type":"string"},"next":{"anyOf":[{"$ref":"#"},{"type":"null"}]},` +
		`"open":{"type":"boolean"},"opened":{"format":"date","type":"string"},"tags":{"items":{"type":"string"},"minItems":2,"type":"array"},"v":{"const":1},"when":{"type":["string","null"]}},` +
		`"required":["at","kind","name","next","open","opened","tags","v","when"],"type":"object"}`
	a = mockAsk(t, inst, CompletionRequest{Messages: user("hi"), ResponseFormat: &ResponseFormat{Kind: ResponseFormatJSONSchema, SchemaJSON: schema}, Params: GenerationParams{Seed: 1}})
	const want = `{"at":{"x":0},"kind":"tower","name":"mockxx","next":null,"open":true,"opened":"2026-01-01","tags":["mock","mock"],"v":1,"when":null}`
	if a.text != want || a.finish != "stop" {
		t.Errorf("json_schema = %s\n              want %s", a.text, want)
	}
	// Text is no constraint: the usual mock words.
	if a := mockAsk(t, inst, CompletionRequest{Messages: user("hi"), ResponseFormat: &ResponseFormat{Kind: ResponseFormatText}, Params: GenerationParams{Seed: 1, MaxTokens: 4}}); json.Valid([]byte(a.text)) {
		t.Errorf("text format answered JSON: %q", a.text)
	}
	// Cut off by max_tokens like any answer.
	if a := mockAsk(t, inst, CompletionRequest{Messages: user("hi"), ResponseFormat: &ResponseFormat{Kind: ResponseFormatJSONSchema, SchemaJSON: schema}, Params: GenerationParams{Seed: 1, MaxTokens: 2}}); a.finish != "length" || json.Valid([]byte(a.text)) {
		t.Errorf("cut off = %+v", a)
	}
}

// What the mock refuses, it refuses as the request's fault, the way
// llama-server's schema errors are reported.
func TestMockRefusals(t *testing.T) {
	inst := loadMock(t, 0)
	cases := map[string]struct {
		req    CompletionRequest
		prefix string
	}{
		"unknown type": {CompletionRequest{ResponseFormat: &ResponseFormat{Kind: ResponseFormatJSONSchema, SchemaJSON: `{"type":"banana"}`}},
			"JSON schema error at #: unrecognized type banana"},
		"remote $ref": {CompletionRequest{ResponseFormat: &ResponseFormat{Kind: ResponseFormatJSONSchema, SchemaJSON: `{"properties":{"a":{"$ref":"https://x/y.json"}},"required":["a"],"type":"object"}`}},
			"JSON schema error at #/properties/a: remote $ref"},
		"bad tool parameters": {CompletionRequest{Tools: &Tools{Choice: ToolChoiceRequired, Definitions: []ToolDefinition{{Name: "f", ParametersJSON: `{"properties":{"a":{"type":"banana"}},"required":["a"],"type":"object"}`}}}},
			"JSON schema error at #/properties/a: unrecognized type banana"},
		"tools with a response format": {CompletionRequest{Tools: tools(ToolChoiceAuto, true, ""), ResponseFormat: &ResponseFormat{Kind: ResponseFormatJSONObject}}, "tools cannot be combined"},
		"an undefined named function":  {CompletionRequest{Tools: tools(ToolChoiceNamed, true, "nope")}, "tool_choice names function"},
		"required without definitions": {CompletionRequest{Tools: &Tools{Choice: ToolChoiceRequired}}, "tool_choice asks for a call"},
	}
	for name, c := range cases {
		c.req.Kind, c.req.Messages = KindChat, user("[tool]")
		_, err := inst.Complete(context.Background(), c.req)
		if !IsInvalidInput(err) || !strings.HasPrefix(err.Error(), c.prefix) {
			t.Errorf("%s: err = %v, want invalid input %q…", name, err, c.prefix)
		}
	}
}

func TestOnlyMockChatModelsServeTools(t *testing.T) {
	mock := NewMockRuntime(0)
	for _, spec := range []ModelSpec{{ID: "e", Embeddings: true}, {ID: "d", Decision: true}, {ID: "s", Speech: &SpeechModel{}}, {ID: "i", Image: &ImageModel{}}} {
		inst, err := mock.Load(context.Background(), spec, ResourceBudget{})
		if err != nil {
			t.Fatal(err)
		}
		if ServesTools(inst) {
			t.Errorf("%s reports tools", spec.ID)
		}
	}
}

func TestWantsTools(t *testing.T) {
	yes := []CompletionRequest{
		{Tools: tools(ToolChoiceAuto, true, "")},
		{Tools: &Tools{Choice: ToolChoiceNone}},
		{ResponseFormat: &ResponseFormat{Kind: ResponseFormatJSONObject}},
		{Messages: []Message{{Role: "tool", ToolCallID: "c"}}},
		{Messages: []Message{{Role: "assistant", ToolCalls: []ToolCall{{ID: "c"}}}}},
	}
	for n, r := range yes {
		if !r.WantsTools() {
			t.Errorf("request %d does not want tools", n)
		}
	}
	no := []CompletionRequest{{}, {Tools: &Tools{}}, {ResponseFormat: &ResponseFormat{}}, {Messages: user("hi")}}
	for n, r := range no {
		if r.WantsTools() {
			t.Errorf("request %d wants tools", n)
		}
	}
}

func TestToolCallAssembler(t *testing.T) {
	var a ToolCallAssembler
	a.Add([]ToolCallDelta{{Index: 1, ID: "b", Name: "second", ArgumentsDelta: `{"x"`}})
	a.Add([]ToolCallDelta{{Index: 0, ID: "a", Name: "first"}, {Index: 1, ArgumentsDelta: `:1}`}})
	a.Add(nil)
	got := a.Calls()
	if len(got) != 2 || got[0] != (ToolCall{ID: "b", Name: "second", ArgumentsJSON: `{"x":1}`}) || got[1] != (ToolCall{ID: "a", Name: "first"}) {
		t.Errorf("calls = %+v", got)
	}
}
