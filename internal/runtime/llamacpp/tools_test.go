package llamacpp

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	rt "github.com/teraflock/flockd/internal/runtime"
)

// ---- a llama-server that records what it is asked ----

type toolServer struct {
	*httptest.Server
	mu sync.Mutex
	// What /props and /tokenize answer. template "" = /props is a 404.
	template string
	caps     string           // chat_template_caps as JSON; "" = absent
	tokens   map[string][]int // text -> token ids
	// What the next chat request is answered with.
	events []string // SSE data payloads; a final usage event is added
	status int      // non-200: answered with errBody instead
	errMsg string

	bodies   []map[string]any // decoded chat request bodies
	raw      []string
	tokenize int // /tokenize calls
	props    int
}

func newToolServer(t *testing.T) *toolServer {
	t.Helper()
	s := &toolServer{
		template: "{{ '<tool_call>' }}",
		caps:     `{"supports_tools":true,"supports_tool_calls":true}`,
		tokens:   map[string][]int{"<tool_call>": {248058}, "</tool_call>": {248059}},
	}
	mux := http.NewServeMux()
	mux.HandleFunc("/props", func(w http.ResponseWriter, _ *http.Request) {
		s.mu.Lock()
		defer s.mu.Unlock()
		s.props++
		if s.template == "" {
			http.NotFound(w, nil)
			return
		}
		out := map[string]any{"chat_template": s.template}
		if s.caps != "" {
			out["chat_template_caps"] = json.RawMessage(s.caps)
		}
		_ = json.NewEncoder(w).Encode(out)
	})
	mux.HandleFunc("/tokenize", func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			Content      string `json:"content"`
			ParseSpecial bool   `json:"parse_special"`
		}
		_ = json.NewDecoder(r.Body).Decode(&req)
		s.mu.Lock()
		defer s.mu.Unlock()
		s.tokenize++
		if !req.ParseSpecial {
			http.Error(w, "parse_special must be set: the opener is a special token", http.StatusBadRequest)
			return
		}
		_ = json.NewEncoder(w).Encode(map[string]any{"tokens": s.tokens[req.Content]})
	})
	mux.HandleFunc("/v1/chat/completions", func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		var body map[string]any
		_ = json.Unmarshal(raw, &body)
		s.mu.Lock()
		s.bodies, s.raw = append(s.bodies, body), append(s.raw, string(raw))
		events, status, errMsg := s.events, s.status, s.errMsg
		s.mu.Unlock()
		if status != 0 && status != http.StatusOK {
			w.WriteHeader(status)
			_ = json.NewEncoder(w).Encode(map[string]any{"error": map[string]any{"code": status, "message": errMsg}})
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		for _, e := range events {
			fmt.Fprintf(w, "data: %s\n\n", e)
		}
		fmt.Fprint(w, "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":11,\"completion_tokens\":5}}\n\ndata: [DONE]\n\n")
	})
	s.Server = httptest.NewServer(mux)
	t.Cleanup(s.Close)
	return s
}

func (s *toolServer) last(t *testing.T) map[string]any {
	t.Helper()
	s.mu.Lock()
	defer s.mu.Unlock()
	if len(s.bodies) == 0 {
		t.Fatal("the runtime was not asked")
	}
	return s.bodies[len(s.bodies)-1]
}

func (s *toolServer) lastRaw() string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.raw[len(s.raw)-1]
}

// SSE payloads.
func contentEvent(text string) string {
	b, _ := json.Marshal(text)
	return `{"choices":[{"delta":{"content":` + string(b) + `},"finish_reason":null}]}`
}

func reasoningEvent(text string) string {
	b, _ := json.Marshal(text)
	return `{"choices":[{"delta":{"reasoning_content":` + string(b) + `},"finish_reason":null}]}`
}

func callEvent(index int, id, name, args string) string {
	fn := map[string]any{"arguments": args}
	if name != "" {
		fn["name"] = name
	}
	call := map[string]any{"index": index, "function": fn}
	if id != "" {
		call["id"], call["type"] = id, "function"
	}
	b, _ := json.Marshal(map[string]any{"choices": []any{map[string]any{"delta": map[string]any{"tool_calls": []any{call}}, "finish_reason": nil}}})
	return string(b)
}

func finishEvent(reason string) string {
	return `{"choices":[{"delta":{},"finish_reason":"` + reason + `"}]}`
}

var (
	weatherTool = rt.ToolDefinition{Name: "get_weather", Description: "Current weather for a city",
		ParametersJSON: `{"properties":{"city":{"type":"string"}},"required":["city"],"type":"object"}`}
	timeTool = rt.ToolDefinition{Name: "get_time", Description: "Current local time for a city",
		ParametersJSON: `{"properties":{"city":{"type":"string"}},"required":["city"],"type":"object"}`}
	userAsks = []rt.Message{{Role: "user", Content: "What is the weather in Paris?"}}
)

func chatReq(tools *rt.Tools, format *rt.ResponseFormat, msgs ...rt.Message) rt.CompletionRequest {
	if len(msgs) == 0 {
		msgs = userAsks
	}
	return rt.CompletionRequest{Kind: rt.KindChat, Messages: msgs, Tools: tools, ResponseFormat: format,
		Params: rt.GenerationParams{Seed: 1}}
}

// answer is a stream read to its end.
type answer struct {
	text, reasoning string
	calls           []rt.ToolCall
	deltas          []rt.ToolCallDelta
	finish          string
	err             string
	invalid         bool
	tokens          int
	usage           *rt.Usage
}

func readAnswer(t *testing.T, ts rt.TokenStream) answer {
	t.Helper()
	defer ts.Close()
	var a answer
	var asm rt.ToolCallAssembler
	for {
		c, err := ts.Recv()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			t.Fatalf("recv: %v", err)
		}
		a.text += c.Delta
		a.reasoning += c.Reasoning
		a.deltas = append(a.deltas, c.ToolCalls...)
		asm.Add(c.ToolCalls)
		a.tokens += c.TokenCount
		if c.Done {
			a.finish, a.err, a.invalid, a.usage = c.FinishReason, c.Err, c.InvalidInput, c.Usage
		}
	}
	a.calls = asm.Calls()
	return a
}

func complete(t *testing.T, s *toolServer, req rt.CompletionRequest) answer {
	t.Helper()
	ts, err := testInstance(t, s.URL).Complete(context.Background(), req)
	if err != nil {
		t.Fatalf("complete: %v", err)
	}
	return readAnswer(t, ts)
}

// ---- what each mode sends to the runtime ----

func TestRequestWithoutToolsIsUnchanged(t *testing.T) {
	s := newToolServer(t)
	s.events = []string{contentEvent("hi"), finishEvent("stop")}
	if a := complete(t, s, chatReq(nil, nil)); a.text != "hi" || a.finish != "stop" {
		t.Fatalf("answer = %+v", a)
	}
	body := s.last(t)
	for _, field := range []string{"tools", "tool_choice", "parallel_tool_calls", "response_format", "logit_bias"} {
		if _, ok := body[field]; ok {
			t.Errorf("a request without tools carries %q: %s", field, s.lastRaw())
		}
	}
	if msgs := body["messages"].([]any); len(msgs) != 1 || fmt.Sprint(msgs[0]) != "map[content:What is the weather in Paris? role:user]" {
		t.Errorf("messages = %v", msgs)
	}
	if s.props != 0 || s.tokenize != 0 {
		t.Errorf("a request without tools asked the runtime about tools (props %d, tokenize %d)", s.props, s.tokenize)
	}
}

func TestAutoSendsTheRuntimesOwnTools(t *testing.T) {
	s := newToolServer(t)
	s.events = []string{finishEvent("stop")}
	complete(t, s, chatReq(&rt.Tools{Definitions: []rt.ToolDefinition{weatherTool, {Name: "ping", Strict: true}},
		Choice: rt.ToolChoiceAuto, Parallel: true}, nil))
	body := s.last(t)
	tools := body["tools"].([]any)
	if len(tools) != 2 {
		t.Fatalf("tools = %v", tools)
	}
	first := tools[0].(map[string]any)
	fn := first["function"].(map[string]any)
	if first["type"] != "function" || fn["name"] != "get_weather" || fn["description"] != "Current weather for a city" ||
		fn["parameters"].(map[string]any)["required"].([]any)[0] != "city" {
		t.Errorf("tools[0] = %v", first)
	}
	// A function without parameters takes the empty object; strict is passed on.
	ping := tools[1].(map[string]any)["function"].(map[string]any)
	if got, _ := json.Marshal(ping["parameters"]); string(got) != `{"additionalProperties":false,"properties":{},"type":"object"}` || ping["strict"] != true {
		t.Errorf("tools[1].function = %v", ping)
	}
	for _, field := range []string{"tool_choice", "parallel_tool_calls", "response_format", "logit_bias"} {
		if _, ok := body[field]; ok {
			t.Errorf("auto with parallel calls carries %q: %s", field, s.lastRaw())
		}
	}

	// An unset choice with definitions is auto; parallel = false is the
	// runtime's own switch.
	complete(t, s, chatReq(&rt.Tools{Definitions: []rt.ToolDefinition{weatherTool}}, nil))
	body = s.last(t)
	if body["parallel_tool_calls"] != false || body["tools"] == nil {
		t.Errorf("parallel=false must send parallel_tool_calls:false with the tools: %s", s.lastRaw())
	}
}

func TestNoneKeepsTheDefinitionsAsTextAndForbidsTheMarkers(t *testing.T) {
	s := newToolServer(t)
	s.events = []string{contentEvent("It is raining."), finishEvent("stop")}
	inst := testInstance(t, s.URL)
	req := chatReq(&rt.Tools{Definitions: []rt.ToolDefinition{weatherTool}, Choice: rt.ToolChoiceNone, Parallel: true}, nil)
	for n := 0; n < 3; n++ {
		ts, err := inst.Complete(context.Background(), req)
		if err != nil {
			t.Fatal(err)
		}
		if a := readAnswer(t, ts); a.text != "It is raining." || a.finish != "stop" || len(a.calls) != 0 {
			t.Fatalf("answer = %+v", a)
		}
	}
	body := s.last(t)
	// Nothing callable goes to the runtime: its template would tell the
	// model how to call.
	for _, banned := range []string{`"tools"`, `"tool_choice"`, `"response_format"`} {
		if strings.Contains(s.lastRaw(), banned) {
			t.Errorf("a none request carries %s: %s", banned, s.lastRaw())
		}
	}
	// The definitions are system text, ahead of the conversation.
	msgs := body["messages"].([]any)
	sys, _ := msgs[0].(map[string]any)
	text, _ := sys["content"].(string)
	if len(msgs) != 2 || sys["role"] != "system" || !strings.Contains(text, "cannot call") ||
		!strings.Contains(text, `"name":"get_weather"`) || !strings.Contains(text, `"city"`) {
		t.Errorf("messages = %v, want the definitions as a system message", msgs)
	}
	if got, _ := json.Marshal(body["logit_bias"]); string(got) != `[[248058,false],[248059,false]]` {
		t.Errorf("logit_bias = %s, want the opener's and the closer's ids from /tokenize, forbidden", got)
	}
	// Looked up once per loaded model, not per request.
	if s.props != 1 || s.tokenize != 2 {
		t.Errorf("props asked %d times and tokenize %d, want once and twice (opener, closer)", s.props, s.tokenize)
	}
	if !inst.ServesTools() {
		t.Error("a chat model with a known opener serves tools")
	}
}

func TestNoneFollowsTheModelsVocabularyNotAConstant(t *testing.T) {
	s := newToolServer(t)
	s.template = "… [TOOL_CALLS] …"
	s.tokens = map[string][]int{"[TOOL_CALLS]": {9}}
	s.events = []string{finishEvent("stop")}
	complete(t, s, chatReq(&rt.Tools{Definitions: []rt.ToolDefinition{weatherTool}, Choice: rt.ToolChoiceNone}, nil))
	if got, _ := json.Marshal(s.last(t)["logit_bias"]); string(got) != `[[9,false]]` {
		t.Errorf("logit_bias = %s, want [[9,false]]", got)
	}
}

// The request's own system message keeps its place and the definitions
// follow it; the earlier calls of the conversation go to the template as
// they are.
func TestNoneWithASystemMessageAndEarlierCalls(t *testing.T) {
	s := newToolServer(t)
	s.events = []string{contentEvent("About nine."), finishEvent("stop")}
	complete(t, s, chatReq(&rt.Tools{Definitions: []rt.ToolDefinition{weatherTool}, Choice: rt.ToolChoiceNone}, nil,
		rt.Message{Role: "system", Content: "Be terse."},
		rt.Message{Role: "user", Content: "Weather in Paris?"},
		rt.Message{Role: "assistant", ToolCalls: []rt.ToolCall{{ID: "c1", Name: "get_weather", ArgumentsJSON: `{"city":"Paris"}`}}},
		rt.Message{Role: "tool", ToolCallID: "c1", Content: `{"temp_c":7}`},
		rt.Message{Role: "user", Content: "And the time in Tokyo?"},
	))
	msgs := s.last(t)["messages"].([]any)
	if len(msgs) != 5 {
		t.Fatalf("messages = %v", msgs)
	}
	sys := msgs[0].(map[string]any)["content"].(string)
	if !strings.HasPrefix(sys, "Be terse.\n\nFunctions that exist") {
		t.Errorf("system = %q, want the request's own text first", sys)
	}
	if call := msgs[2].(map[string]any); call["tool_calls"] == nil {
		t.Errorf("the earlier call = %v, want it sent as a call", call)
	}
	if result := msgs[3].(map[string]any); result["role"] != "tool" || result["tool_call_id"] != "c1" {
		t.Errorf("the result = %v", result)
	}
}

// A family whose closer is not one token in this vocabulary: the opener
// alone is forbidden.
func TestNoneWithACloserOfSeveralTokens(t *testing.T) {
	s := newToolServer(t)
	s.tokens["</tool_call>"] = []int{522, 14506, 62}
	s.events = []string{finishEvent("stop")}
	complete(t, s, chatReq(&rt.Tools{Definitions: []rt.ToolDefinition{weatherTool}, Choice: rt.ToolChoiceNone}, nil))
	if got, _ := json.Marshal(s.last(t)["logit_bias"]); string(got) != `[[248058,false]]` {
		t.Errorf("logit_bias = %s, want the opener alone", got)
	}
}

// A marker the model spelled out with ordinary tokens does not reach the
// answer, however the stream split it; text that only looks like the
// start of one does.
func TestNoneTakesSpelledOutMarkersOutOfTheText(t *testing.T) {
	scrub := func() *toolShaper {
		return &toolShaper{mode: shapeNone, scrub: newMarkupFilter("<tool_call>", "</tool_call>")}
	}
	for _, c := range []struct {
		name   string
		pieces []string
		want   string
	}{
		{"a closer after bare JSON", []string{`{"name":"get_time"}`, "\n", "</tool_call>"}, `{"name":"get_time"}` + "\n"},
		{"split across pieces", []string{"Sure. <", "tool", "_call", ">", `{"name":"f"}`, "</tool", "_call>", " done"}, `Sure. {"name":"f"} done`},
		{"one character at a time", strings.Split("a</tool_call>b<tool_call>c", ""), "abc"},
		{"a marker made by removing one", []string{"<tool_<tool_call>call>x"}, "x"},
		{"not a marker after all", []string{"if a <", "tool", "box> and 1 </", "b>"}, "if a <toolbox> and 1 </b>"},
		{"the start of one at the end", []string{"ends with <tool"}, "ends with <tool"},
		{"plain text", []string{"It is ", "raining."}, "It is raining."},
	} {
		events := make([]string, 0, len(c.pieces)+1)
		for _, p := range c.pieces {
			events = append(events, contentEvent(p))
		}
		a := shaped(t, scrub(), append(events, finishEvent("stop"))...)
		if a.text != c.want || a.finish != "stop" || a.err != "" {
			t.Errorf("%s: answer = %+v, want text %q", c.name, a, c.want)
		}
	}
	if f := newMarkupFilter("", ""); f != nil || f.write("x") != "x" || f.flush() != "" {
		t.Error("no markers: no filter, and a nil filter passes text through")
	}
}

// A template with no known opener, or one whose opener is not a single
// token: nothing can be forbidden, so the model is given nothing to call.
func TestNoneWithoutAKnownOpenerSendsNoDefinitions(t *testing.T) {
	history := []rt.Message{
		{Role: "user", Content: "Weather in Paris?"},
		{Role: "assistant", ToolCalls: []rt.ToolCall{{ID: "c1", Name: "get_weather", ArgumentsJSON: `{"city":"Paris"}`}}},
		{Role: "tool", ToolCallID: "c1", Content: `{"temp_c":7}`},
		{Role: "user", Content: "And in Tokyo?"},
	}
	for name, setup := range map[string]func(*toolServer){
		"no opener in the template": func(s *toolServer) { s.template = "{{ messages }}" },
		"opener is several tokens":  func(s *toolServer) { s.tokens["<tool_call>"] = []int{27, 14506, 62} },
		"no /props":                 func(s *toolServer) { s.template = "" },
	} {
		t.Run(name, func(t *testing.T) {
			s := newToolServer(t)
			setup(s)
			s.events = []string{contentEvent("7 degrees."), finishEvent("stop")}
			inst := testInstance(t, s.URL)
			ts, err := inst.Complete(context.Background(), chatReq(&rt.Tools{Definitions: []rt.ToolDefinition{weatherTool}, Choice: rt.ToolChoiceNone}, nil, history...))
			if err != nil {
				t.Fatal(err)
			}
			if a := readAnswer(t, ts); a.text != "7 degrees." || a.finish != "stop" {
				t.Fatalf("answer = %+v", a)
			}
			raw := s.lastRaw()
			for _, banned := range []string{`"tools"`, `"tool_choice"`, `"logit_bias"`, `"tool_calls"`, `"tool_call_id"`, `"role":"tool"`} {
				if strings.Contains(raw, banned) {
					t.Errorf("the fallback request carries %s: %s", banned, raw)
				}
			}
			msgs := s.last(t)["messages"].([]any)
			if len(msgs) != 3 {
				t.Fatalf("messages = %v", msgs)
			}
			if got := msgs[1].(map[string]any)["content"]; got != `I called the function get_weather with the arguments {"city":"Paris"}.` {
				t.Errorf("the earlier call as prose = %q", got)
			}
			// The result and the question after it are one user message.
			if got := msgs[2].(map[string]any); got["role"] != "user" || got["content"] != "Result of the call to get_weather:\n{\"temp_c\":7}\n\nAnd in Tokyo?" {
				t.Errorf("the result = %v", got)
			}
			if inst.ServesTools() {
				t.Error("a model whose opener cannot be forbidden must not be offered to the mesh for tools")
			}
		})
	}
}

func TestRequiredIsServedAsSchemaConstrainedOutput(t *testing.T) {
	s := newToolServer(t)
	s.events = []string{
		reasoningEvent("I should call it."),
		contentEvent(`{"tool_`), contentEvent(`calls":[{"name":"get_wea`), contentEvent(`ther","arguments":{"city":"Par`),
		contentEvent(`is"}}`), contentEvent(`]}`), finishEvent("stop"),
	}
	a := complete(t, s, chatReq(&rt.Tools{Definitions: []rt.ToolDefinition{weatherTool, timeTool}, Choice: rt.ToolChoiceRequired, Parallel: true}, nil,
		rt.Message{Role: "system", Content: "Be terse."}, userAsks[0]))
	if a.finish != rt.FinishToolCalls || a.text != "" || a.reasoning != "I should call it." {
		t.Fatalf("answer = %+v", a)
	}
	if len(a.calls) != 1 || a.calls[0].Name != "get_weather" || a.calls[0].ArgumentsJSON != `{"city":"Paris"}` || len(a.calls[0].ID) != 32 {
		t.Fatalf("calls = %+v", a.calls)
	}
	// The whole call is one delta, sent when its closing brace arrived.
	if len(a.deltas) != 1 || a.deltas[0].Index != 0 {
		t.Errorf("deltas = %+v, want the call whole in one", a.deltas)
	}
	// Every event of the runtime is a token, relayed or not.
	if a.tokens != 6 || a.usage == nil || a.usage.CompletionTokens != 5 {
		t.Errorf("tokens = %d, usage = %+v", a.tokens, a.usage)
	}

	body := s.last(t)
	for _, field := range []string{"tools", "tool_choice", "parallel_tool_calls", "logit_bias"} {
		if _, ok := body[field]; ok {
			t.Errorf("a forced choice carries %q: %s", field, s.lastRaw())
		}
	}
	rf := body["response_format"].(map[string]any)
	js := rf["json_schema"].(map[string]any)
	if rf["type"] != "json_schema" || js["strict"] != true || js["name"] != "tool_calls" {
		t.Errorf("response_format = %v", rf)
	}
	want, _ := forcedSchema([]rt.ToolDefinition{weatherTool, timeTool}, "", false)
	if !strings.Contains(s.lastRaw(), `"schema":`+string(want)) {
		t.Errorf("the schema on the wire is not forcedSchema's bytes:\n%s", s.lastRaw())
	}
	// One system message: the caller's, then the instructions.
	msgs := body["messages"].([]any)
	sys := msgs[0].(map[string]any)["content"].(string)
	if len(msgs) != 2 || !strings.HasPrefix(sys, "Be terse.\n\nYou must respond by calling one or more of these functions.") ||
		!strings.Contains(sys, `{"name":"get_time","description":"Current local time for a city","parameters":{`) {
		t.Errorf("messages = %v", msgs)
	}
}

func TestNamedDescribesEveryFunctionAndAllowsOne(t *testing.T) {
	s := newToolServer(t)
	s.events = []string{contentEvent(`{"tool_calls":[{"name":"get_time","arguments":{"city":"Paris"}}]}`), finishEvent("stop")}
	a := complete(t, s, chatReq(&rt.Tools{Definitions: []rt.ToolDefinition{weatherTool, timeTool}, Choice: rt.ToolChoiceNamed, Name: "get_time", Parallel: true}, nil))
	if a.finish != rt.FinishToolCalls || len(a.calls) != 1 || a.calls[0].Name != "get_time" {
		t.Fatalf("answer = %+v", a)
	}
	raw := s.lastRaw()
	if !strings.Contains(raw, `"maxItems":1`) || strings.Contains(raw, `{"const":"get_weather"}`) || !strings.Contains(raw, `{"const":"get_time"}`) {
		t.Errorf("the schema must allow get_time only, once: %s", raw)
	}
	sys := s.last(t)["messages"].([]any)[0].(map[string]any)["content"].(string)
	if !strings.HasPrefix(sys, "You must respond by calling the function get_time, exactly once.") || !strings.Contains(sys, `"name":"get_weather"`) {
		t.Errorf("instructions = %q", sys)
	}

	_, err := testInstance(t, s.URL).Complete(context.Background(), chatReq(&rt.Tools{Definitions: []rt.ToolDefinition{weatherTool}, Choice: rt.ToolChoiceNamed, Name: "nope"}, nil))
	if !rt.IsInvalidInput(err) {
		t.Errorf("naming an undefined function = %v, want invalid input", err)
	}
}

func TestToolMessagesReachTheRuntime(t *testing.T) {
	history := []rt.Message{
		{Role: "user", Content: "Weather in Paris?"},
		{Role: "assistant", ToolCalls: []rt.ToolCall{
			{ID: "c1", Name: "get_weather", ArgumentsJSON: `{"city":"Paris"}`},
			{ID: "c2", Name: "ping", ArgumentsJSON: ""},
		}},
		{Role: "tool", ToolCallID: "c1", Content: `{"temp_c":7}`},
		{Role: "tool", ToolCallID: "c2", Content: "pong"},
		{Role: "user", Content: "And the time in Tokyo?"},
	}
	const wantAssistant = `{"role":"assistant","content":null,"tool_calls":[{"id":"c1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}},{"id":"c2","type":"function","function":{"name":"ping","arguments":"{}"}}]}`
	const wantResult = `{"role":"tool","content":"{\"temp_c\":7}","tool_call_id":"c1"}`

	t.Run("auto", func(t *testing.T) {
		s := newToolServer(t)
		s.events = []string{finishEvent("stop")}
		complete(t, s, chatReq(&rt.Tools{Definitions: []rt.ToolDefinition{weatherTool}, Choice: rt.ToolChoiceAuto, Parallel: true}, nil, history...))
		if raw := s.lastRaw(); !strings.Contains(raw, wantAssistant) || !strings.Contains(raw, wantResult) {
			t.Errorf("the conversation's calls did not reach the runtime as they are:\n%s", raw)
		}
	})
	t.Run("forced, template renders calls", func(t *testing.T) {
		s := newToolServer(t)
		s.events = []string{contentEvent(`{"tool_calls":[{"name":"get_time","arguments":{"city":"Tokyo"}}]}`), finishEvent("stop")}
		a := complete(t, s, chatReq(&rt.Tools{Definitions: []rt.ToolDefinition{weatherTool, timeTool}, Choice: rt.ToolChoiceRequired, Parallel: true}, nil, history...))
		if len(a.calls) != 1 || a.calls[0].Name != "get_time" {
			t.Fatalf("answer = %+v", a)
		}
		if raw := s.lastRaw(); !strings.Contains(raw, wantAssistant) || !strings.Contains(raw, wantResult) {
			t.Errorf("history under a forced choice:\n%s", raw)
		}
	})
	t.Run("forced, template does not render calls", func(t *testing.T) {
		s := newToolServer(t)
		s.caps = `{"supports_tool_calls":false}`
		s.events = []string{contentEvent(`{"tool_calls":[{"name":"get_time","arguments":{"city":"Tokyo"}}]}`), finishEvent("stop")}
		complete(t, s, chatReq(&rt.Tools{Definitions: []rt.ToolDefinition{weatherTool, timeTool}, Choice: rt.ToolChoiceRequired, Parallel: true}, nil, history...))
		raw := s.lastRaw()
		if strings.Contains(raw, `"role":"tool"`) || strings.Contains(raw, `"tool_call_id"`) {
			t.Errorf("tool messages sent to a template that cannot render them:\n%s", raw)
		}
		msgs := s.last(t)["messages"].([]any)
		// system, user, assistant (the calls in the answer's own form), user (both results and the question).
		if len(msgs) != 4 {
			t.Fatalf("messages = %v", msgs)
		}
		if got := msgs[2].(map[string]any)["content"]; got != `{"tool_calls":[{"name":"get_weather","arguments":{"city":"Paris"}},{"name":"ping","arguments":{}}]}` {
			t.Errorf("the earlier calls = %q", got)
		}
		if got := msgs[3].(map[string]any)["content"]; got != "Result of the call to get_weather:\n{\"temp_c\":7}\n\nResult of the call to ping:\npong\n\nAnd the time in Tokyo?" {
			t.Errorf("the results = %q", got)
		}
	})
	t.Run("arguments that are not an object are the caller's mistake", func(t *testing.T) {
		s := newToolServer(t)
		for _, args := range []string{`{"city":"Par`, `"Paris"`, `[1]`} {
			_, err := testInstance(t, s.URL).Complete(context.Background(), chatReq(nil, nil,
				rt.Message{Role: "assistant", ToolCalls: []rt.ToolCall{{ID: "c", Name: "f", ArgumentsJSON: args}}}))
			if !rt.IsInvalidInput(err) || !strings.Contains(err.Error(), "messages[0].tool_calls[0].function.arguments") {
				t.Errorf("arguments %s: err = %v, want invalid input naming the message", args, err)
			}
		}
		if len(s.bodies) != 0 {
			t.Error("the runtime was asked")
		}
	})
}

func TestResponseFormatIsPassedThrough(t *testing.T) {
	s := newToolServer(t)
	s.events = []string{contentEvent(`{"a":1}`), finishEvent("stop")}
	if a := complete(t, s, chatReq(nil, &rt.ResponseFormat{Kind: rt.ResponseFormatJSONObject})); a.text != `{"a":1}` || a.finish != "stop" {
		t.Fatalf("answer = %+v", a)
	}
	if got, _ := json.Marshal(s.last(t)["response_format"]); string(got) != `{"type":"json_object"}` {
		t.Errorf("json_object: response_format = %s", got)
	}
	const schema = `{"properties":{"a":{"type":"integer"}},"required":["a"],"type":"object"}`
	complete(t, s, chatReq(nil, &rt.ResponseFormat{Kind: rt.ResponseFormatJSONSchema, Name: "thing", SchemaJSON: schema, Strict: true}))
	if !strings.Contains(s.lastRaw(), `"response_format":{"type":"json_schema","json_schema":{"name":"thing","strict":true,"schema":`+schema+`}}`) {
		t.Errorf("json_schema: %s", s.lastRaw())
	}
	// Text is no constraint.
	complete(t, s, chatReq(nil, &rt.ResponseFormat{Kind: rt.ResponseFormatText}))
	if _, ok := s.last(t)["response_format"]; ok {
		t.Errorf("text format sent a response_format: %s", s.lastRaw())
	}
}

// The gateway refuses tools with a response format, so it never arrives;
// if it does it is refused, not served half and not a crash.
func TestToolsWithResponseFormatIsRefused(t *testing.T) {
	s := newToolServer(t)
	for _, choice := range []rt.ToolChoice{rt.ToolChoiceAuto, rt.ToolChoiceNone, rt.ToolChoiceRequired, rt.ToolChoiceNamed} {
		_, err := testInstance(t, s.URL).Complete(context.Background(), chatReq(
			&rt.Tools{Definitions: []rt.ToolDefinition{weatherTool}, Choice: choice, Name: "get_weather"},
			&rt.ResponseFormat{Kind: rt.ResponseFormatJSONObject}))
		if !rt.IsInvalidInput(err) {
			t.Errorf("choice %d: err = %v, want invalid input", choice, err)
		}
	}
	if _, err := testInstance(t, s.URL).Complete(context.Background(), chatReq(&rt.Tools{Choice: rt.ToolChoiceRequired}, nil)); !rt.IsInvalidInput(err) {
		t.Errorf("required without definitions: err = %v, want invalid input", err)
	}
	if len(s.bodies) != 0 {
		t.Error("the runtime was asked")
	}
}

// flockd#82: reasoning is steered the way it always was (a forced choice
// that names no effort defaults to none), never with
// thinking_budget_tokens (which makes auto call tools it should not) or a
// reasoning_effort of "none" in the template arguments (a template error
// on qwen4).
func TestToolsLeaveReasoningControlsAsTheyWere(t *testing.T) {
	for _, choice := range []rt.ToolChoice{rt.ToolChoiceAuto, rt.ToolChoiceNone, rt.ToolChoiceRequired} {
		for _, effort := range []string{"", rt.ReasoningNone, rt.ReasoningHigh} {
			s := newToolServer(t)
			s.events = []string{contentEvent(`{"tool_calls":[{"name":"get_weather","arguments":{}}]}`), finishEvent("stop")}
			req := chatReq(&rt.Tools{Definitions: []rt.ToolDefinition{weatherTool}, Choice: choice, Parallel: true}, nil)
			req.Params.ReasoningEffort = effort
			ts, err := testInstance(t, s.URL).Complete(context.Background(), req)
			if err != nil {
				t.Fatal(err)
			}
			_ = ts.Close()
			body := s.last(t)
			if _, ok := body["thinking_budget_tokens"]; ok {
				t.Errorf("choice %d effort %q: thinking_budget_tokens sent", choice, effort)
			}
			got, _ := json.Marshal(body["chat_template_kwargs"])
			// A forced choice that names no effort is served without
			// reasoning; everything else is as the request says.
			served := effort
			if served == "" && choice == rt.ToolChoiceRequired {
				served = rt.ReasoningNone
			}
			want, _ := json.Marshal(templateKwargs(served, toolSupport{}))
			if string(got) != string(want) {
				t.Errorf("choice %d effort %q: chat_template_kwargs = %s, want %s", choice, effort, got, want)
			}
			if kw, _ := body["chat_template_kwargs"].(map[string]any); kw["reasoning_effort"] == "none" {
				t.Errorf("choice %d effort %q: reasoning_effort none in the template arguments", choice, effort)
			}
		}
	}
}

// ---- the schema of a forced choice ----

func TestForcedSchema(t *testing.T) {
	const params = `{"properties":{"city":{"type":"string"}},"required":["city"],"type":"object"}`
	item := func(name, args string) string {
		return `{"type":"object","properties":{"name":{"const":"` + name + `"},"arguments":` + args + `},"required":["name","arguments"],"additionalProperties":false}`
	}
	wrap := func(items, bounds, defs string) string {
		return `{"type":"object","properties":{"tool_calls":{"type":"array","items":{"anyOf":[` + items + `]},` + bounds +
			`}},"required":["tool_calls"],"additionalProperties":false` + defs + `}`
	}
	ping := rt.ToolDefinition{Name: "ping"}
	const none = `{"type":"object","properties":{},"additionalProperties":false}`

	cases := []struct {
		name  string
		defs  []rt.ToolDefinition
		named string
		one   bool
		want  string
	}{
		{"required, parallel", []rt.ToolDefinition{weatherTool, ping}, "", false,
			wrap(item("get_weather", params)+","+item("ping", none), `"minItems":1`, "")},
		{"required, one call", []rt.ToolDefinition{weatherTool, ping}, "", true,
			wrap(item("get_weather", params)+","+item("ping", none), `"minItems":1,"maxItems":1`, "")},
		{"named", []rt.ToolDefinition{weatherTool, ping}, "ping", true,
			wrap(item("ping", none), `"minItems":1,"maxItems":1`, "")},
	}
	for _, c := range cases {
		got, err := forcedSchema(c.defs, c.named, c.one)
		if err != nil {
			t.Fatalf("%s: %v", c.name, err)
		}
		if string(got) != c.want {
			t.Errorf("%s:\n got %s\nwant %s", c.name, got, c.want)
		}
		if !json.Valid(got) {
			t.Errorf("%s: not valid JSON", c.name)
		}
		again, _ := forcedSchema(c.defs, c.named, c.one)
		if string(again) != string(got) {
			t.Errorf("%s: not deterministic", c.name)
		}
	}
	// "name" comes before "arguments": the order the model is made to
	// write them in, which the scanner's cut-off reading depends on.
	got, _ := forcedSchema([]rt.ToolDefinition{weatherTool}, "", false)
	if strings.Index(string(got), `"name":{"const"`) > strings.Index(string(got), `"arguments":`) {
		t.Errorf("arguments before name: %s", got)
	}
}

// A parameters schema with local references is moved under the root's
// $defs and its references re-rooted, so they still resolve.
func TestForcedSchemaRerootsLocalReferences(t *testing.T) {
	line := rt.ToolDefinition{Name: "line", ParametersJSON: `{"$defs":{"pt":{"properties":{"x":{"type":"integer"}},"type":"object"}},` +
		`"properties":{"from":{"$ref":"#/$defs/pt"},"next":{"$ref":"#"},"tag":{"const":{"$ref":"#/kept"}}},"type":"object"}`}
	got, err := forcedSchema([]rt.ToolDefinition{weatherTool, line}, "", false)
	if err != nil {
		t.Fatal(err)
	}
	var doc struct {
		Properties struct {
			ToolCalls struct {
				Items struct {
					AnyOf []struct {
						Properties struct {
							Arguments map[string]any `json:"arguments"`
						} `json:"properties"`
					} `json:"anyOf"`
				} `json:"items"`
			} `json:"tool_calls"`
		} `json:"properties"`
		Defs map[string]struct {
			Properties map[string]map[string]any `json:"properties"`
		} `json:"$defs"`
	}
	if err := json.Unmarshal(got, &doc); err != nil {
		t.Fatalf("%v: %s", err, got)
	}
	alts := doc.Properties.ToolCalls.Items.AnyOf
	if len(alts) != 2 || alts[0].Properties.Arguments["type"] != "object" || alts[1].Properties.Arguments["$ref"] != "#/$defs/tool1" {
		t.Fatalf("a schema without references stays inline, one with them is referenced: %s", got)
	}
	moved := doc.Defs["tool1"].Properties
	if moved["from"]["$ref"] != "#/$defs/tool1/$defs/pt" || moved["next"]["$ref"] != "#/$defs/tool1" {
		t.Errorf("references were not re-rooted: %s", got)
	}
	// A "$ref" inside a const is data, not a reference.
	if tag := moved["tag"]["const"].(map[string]any); tag["$ref"] != "#/kept" {
		t.Errorf("data under const was rewritten: %v", tag)
	}
}

// ---- reading a forced answer ----

func TestForcedScannerReadsCallsHoweverTheyAreSplit(t *testing.T) {
	const answer = ` { "tool_calls" : [ {"name":"a","arguments":{"s":"br{ace} ] \" \\","n":[1,{"k":[]}]}} ,
		{ "name" : "b" , "arguments" : {} },{"name":"c","arguments":{"deep":{"x":{"y":"}"}}}}]} ` + "\n"
	want := []forcedCall{
		{"a", `{"s":"br{ace} ] \" \\","n":[1,{"k":[]}]}`},
		{"b", `{}`},
		{"c", `{"deep":{"x":{"y":"}"}}}`},
	}
	for _, size := range []int{1, 2, 3, 7, 16, len(answer)} {
		var s forcedScanner
		var got []forcedCall
		for at := 0; at < len(answer); at += size {
			calls, err := s.write(answer[at:min(at+size, len(answer))])
			if err != nil {
				t.Fatalf("pieces of %d: %v", size, err)
			}
			got = append(got, calls...)
		}
		if fmt.Sprint(got) != fmt.Sprint(want) {
			t.Errorf("pieces of %d: calls = %q", size, got)
		}
		if !s.done || s.extra {
			t.Errorf("pieces of %d: done = %v, extra = %v", size, s.done, s.extra)
		}
	}
}

func TestForcedScannerCutOff(t *testing.T) {
	cases := []struct {
		text     string
		complete int
		name     string // of the call the cut fell in; "" = nothing to relay
		args     string
	}{
		{``, 0, "", ""},
		{`{"tool_calls":[`, 0, "", ""},
		{`{"tool_calls":[{"na`, 0, "", ""},
		{`{"tool_calls":[{"name":"get_wea`, 0, "", ""},
		{`{"tool_calls":[{"name":"get_weather"`, 0, "", ""},
		{`{"tool_calls":[{"name":"get_weather","arguments":`, 0, "get_weather", ""},
		{`{"tool_calls":[{"name":"get_weather","arguments":{"city":"Par`, 0, "get_weather", `{"city":"Par`},
		{`{"tool_calls":[{ "name" : "get_weather" , "arguments" : {"city":"Paris"}`, 0, "get_weather", `{"city":"Paris"}`},
		{`{"tool_calls":[{"name":"a","arguments":{}},{"name":"get_time","arguments":{"ci`, 1, "get_time", `{"ci`},
		{`{"tool_calls":[{"name":"a","arguments":{}},`, 1, "", ""},
		{`{"tool_calls":[{"name":"a","arguments":{}}`, 1, "", ""},
	}
	for _, c := range cases {
		var s forcedScanner
		done, err := s.write(c.text)
		if err != nil || len(done) != c.complete {
			t.Errorf("%q: %d complete calls, err %v; want %d", c.text, len(done), err, c.complete)
		}
		p, ok := s.partial()
		if ok != (c.name != "") || p.name != c.name || p.args != c.args {
			t.Errorf("%q: partial = %+v (%v), want %q %q", c.text, p, ok, c.name, c.args)
		}
		if s.done {
			t.Errorf("%q: reads as complete", c.text)
		}
	}
}

func TestForcedScannerRefusesWhatIsNotACall(t *testing.T) {
	for _, text := range []string{
		`{"tool_calls":[{"arguments":{}}]}`,          // no name
		`{"tool_calls":[{"name":"a"}]}`,              // no arguments
		`{"tool_calls":[{"name":7,"arguments":{}}]}`, // name is not a string
	} {
		var s forcedScanner
		if _, err := s.write(text); err == nil {
			t.Errorf("%s: read without an error", text)
		}
	}
	// What follows the answer is noted, for finish to refuse.
	var s forcedScanner
	if _, err := s.write(`{"tool_calls":[{"name":"a","arguments":{}}]}}`); err != nil || !s.done || !s.extra {
		t.Errorf("trailing text: err %v, done %v, extra %v", err, s.done, s.extra)
	}
}

// ---- the stream each mode returns ----

func shaped(t *testing.T, shaper *toolShaper, events ...string) answer {
	t.Helper()
	var b strings.Builder
	for _, e := range events {
		b.WriteString("data: " + e + "\n\n")
	}
	b.WriteString("data: {\"choices\":[],\"usage\":{\"prompt_tokens\":3,\"completion_tokens\":2}}\n\ndata: [DONE]\n\n")
	ch := make(chan rt.Chunk, 64)
	go func() {
		defer close(ch)
		parseSSE(context.Background(), &http.Response{Body: io.NopCloser(strings.NewReader(b.String()))}, ch, shaper)
	}()
	return readAnswer(t, rt.NewChanStream(ch, nil))
}

func forcedShaper(named string, one bool) *toolShaper {
	n := 0
	return &toolShaper{mode: shapeForced, named: named, one: one, defined: map[string]bool{"get_weather": true, "get_time": true},
		newID: func() string { n++; return fmt.Sprintf("id%d", n) }}
}

func TestAutoRelaysTheRuntimesCallDeltas(t *testing.T) {
	a := shaped(t, &toolShaper{mode: shapeAuto},
		contentEvent("Let me check."),
		callEvent(0, "abc", "get_weather", "{"), callEvent(0, "", "", `"city":`), callEvent(0, "", "", `"Paris"}`),
		callEvent(1, "def", "get_time", ""), callEvent(1, "", "", `{"city":"Tokyo"}`),
		finishEvent("tool_calls"))
	if a.finish != rt.FinishToolCalls || a.text != "Let me check." || a.err != "" {
		t.Fatalf("answer = %+v", a)
	}
	want := []rt.ToolCall{{ID: "abc", Name: "get_weather", ArgumentsJSON: `{"city":"Paris"}`}, {ID: "def", Name: "get_time", ArgumentsJSON: `{"city":"Tokyo"}`}}
	if fmt.Sprint(a.calls) != fmt.Sprint(want) {
		t.Errorf("calls = %+v", a.calls)
	}
	// Relayed piece by piece, the runtime's ids kept, id and name on the first only.
	if len(a.deltas) != 5 || a.deltas[0] != (rt.ToolCallDelta{Index: 0, ID: "abc", Name: "get_weather", ArgumentsDelta: "{"}) ||
		a.deltas[1] != (rt.ToolCallDelta{Index: 0, ArgumentsDelta: `"city":`}) {
		t.Errorf("deltas = %+v", a.deltas)
	}
	if a.tokens != 6 {
		t.Errorf("tokens = %d, want one per event", a.tokens)
	}
}

func TestAutoFinishReasons(t *testing.T) {
	// A runtime that ends "stop" after a call: the answer still ended in calls.
	if a := shaped(t, &toolShaper{mode: shapeAuto}, callEvent(0, "a", "get_weather", "{}"), finishEvent("stop")); a.finish != rt.FinishToolCalls {
		t.Errorf("stop after a call = %q", a.finish)
	}
	// "tool_calls" with no call is a plain stop.
	if a := shaped(t, &toolShaper{mode: shapeAuto}, contentEvent("hi"), finishEvent("tool_calls")); a.finish != "stop" {
		t.Errorf("tool_calls without a call = %q", a.finish)
	}
	// Cut off inside a call: length, the partial call relayed.
	a := shaped(t, &toolShaper{mode: shapeAuto}, callEvent(0, "a", "get_weather", `{"ci`), finishEvent("length"))
	if a.finish != "length" || len(a.calls) != 1 || a.calls[0].ArgumentsJSON != `{"ci` {
		t.Errorf("cut off = %+v", a)
	}
	if a := shaped(t, &toolShaper{mode: shapeAuto}, contentEvent("hi"), finishEvent("stop")); a.finish != "stop" || a.text != "hi" {
		t.Errorf("no call = %+v", a)
	}
}

// parallel = false is the runtime's to keep, and where it does not the
// answer is still at most one call.
func TestAutoWithOneCallAllowedKeepsTheFirst(t *testing.T) {
	a := shaped(t, &toolShaper{mode: shapeAuto, one: true},
		callEvent(0, "a", "get_weather", `{"city":`), callEvent(1, "b", "get_time", `{"city":"Tokyo"}`),
		callEvent(0, "", "", `"Paris"}`), callEvent(2, "c", "get_time", `{}`), finishEvent("tool_calls"))
	if a.finish != rt.FinishToolCalls || a.err != "" || len(a.calls) != 1 || a.calls[0] != (rt.ToolCall{ID: "a", Name: "get_weather", ArgumentsJSON: `{"city":"Paris"}`}) {
		t.Fatalf("answer = %+v", a)
	}
	if a.tokens != 4 {
		t.Errorf("tokens = %d: the tokens of a call left out are still counted", a.tokens)
	}
}

func TestNoneNeverReturnsACall(t *testing.T) {
	a := shaped(t, &toolShaper{mode: shapeNone}, contentEvent("I would"), callEvent(0, "a", "get_weather", "{}"), finishEvent("tool_calls"))
	if a.finish != "error" || !strings.Contains(a.err, "does not allow") || len(a.calls) != 0 {
		t.Errorf("a call under none = %+v, want an error", a)
	}
	if a := shaped(t, &toolShaper{mode: shapeNone}, contentEvent("clean"), finishEvent("tool_calls")); a.finish != "error" {
		t.Errorf("finish tool_calls under none = %+v, want an error", a)
	}
	if a := shaped(t, &toolShaper{mode: shapeNone}, contentEvent("clean"), finishEvent("stop")); a.finish != "stop" || a.text != "clean" || a.err != "" {
		t.Errorf("text under none = %+v", a)
	}
	// And a request without tools never has one either.
	if a := shaped(t, nil, callEvent(0, "a", "f", "{}"), finishEvent("stop")); a.finish != "error" {
		t.Errorf("a call without tools = %+v, want an error", a)
	}
}

func TestForcedStreamSeveralCalls(t *testing.T) {
	a := shaped(t, forcedShaper("", false),
		contentEvent(`{"tool_calls":[{"name":"get_weather","arguments":{"city":"Paris"}},{"na`),
		contentEvent(`me":"get_time","arguments":{"city":"Tokyo"}}`), contentEvent(`]}`), finishEvent("stop"))
	if a.finish != rt.FinishToolCalls || a.text != "" || a.err != "" {
		t.Fatalf("answer = %+v", a)
	}
	want := []rt.ToolCallDelta{
		{Index: 0, ID: "id1", Name: "get_weather", ArgumentsDelta: `{"city":"Paris"}`},
		{Index: 1, ID: "id2", Name: "get_time", ArgumentsDelta: `{"city":"Tokyo"}`},
	}
	if fmt.Sprint(a.deltas) != fmt.Sprint(want) {
		t.Errorf("deltas = %+v", a.deltas)
	}
}

func TestForcedCutOff(t *testing.T) {
	// Inside the second call: the first whole, the second as far as it got.
	a := shaped(t, forcedShaper("", false),
		contentEvent(`{"tool_calls":[{"name":"get_weather","arguments":{"city":"Paris"}},{"name":"get_time","arguments":{"ci`), finishEvent("length"))
	if a.finish != "length" || a.err != "" || len(a.calls) != 2 || a.calls[1] != (rt.ToolCall{ID: "id2", Name: "get_time", ArgumentsJSON: `{"ci`}) {
		t.Errorf("cut inside a call = %+v", a)
	}
	// Before the name is whole there is nothing to relay.
	if a := shaped(t, forcedShaper("", false), contentEvent(`{"tool_calls":[{"name":"get_wea`), finishEvent("length")); a.finish != "length" || len(a.deltas) != 0 || a.err != "" {
		t.Errorf("cut inside a name = %+v", a)
	}
	// The model reasoned its tokens away: length, no call, no error.
	if a := shaped(t, forcedShaper("", false), reasoningEvent("hmm"), finishEvent("length")); a.finish != "length" || len(a.deltas) != 0 || a.err != "" || a.reasoning != "hmm" {
		t.Errorf("cut while reasoning = %+v", a)
	}
	// A cut-off call the mode does not allow is not relayed.
	if a := shaped(t, forcedShaper("get_time", true), contentEvent(`{"tool_calls":[{"name":"get_weather","arguments":{`), finishEvent("length")); a.finish != "length" || len(a.deltas) != 0 {
		t.Errorf("cut inside a call to the wrong function = %+v", a)
	}
}

// An answer that would break the promise ends in an error, never in the answer.
func TestForcedNeverBreaksItsPromise(t *testing.T) {
	cases := map[string]struct {
		shaper *toolShaper
		events []string
	}{
		"prose instead of a call": {forcedShaper("", false), []string{contentEvent("Bonjour !"), finishEvent("stop")}},
		"no call at all":          {forcedShaper("", false), []string{contentEvent(`{"tool_calls":[]}`), finishEvent("stop")}},
		"nothing":                 {forcedShaper("", false), []string{finishEvent("stop")}},
		"stopped inside the JSON": {forcedShaper("", false), []string{contentEvent(`{"tool_calls":[{"name":"get_weather","arguments":{"city":"Par`), finishEvent("stop")}},
		"text after the JSON":     {forcedShaper("", false), []string{contentEvent(`{"tool_calls":[{"name":"get_weather","arguments":{}}]} and more`), finishEvent("stop")}},
		"the wrong function":      {forcedShaper("get_time", true), []string{contentEvent(`{"tool_calls":[{"name":"get_weather","arguments":{}}]}`), finishEvent("stop")}},
		"an undefined function":   {forcedShaper("", false), []string{contentEvent(`{"tool_calls":[{"name":"rm_rf","arguments":{}}]}`), finishEvent("stop")}},
		"two calls where one is allowed": {forcedShaper("", true), []string{
			contentEvent(`{"tool_calls":[{"name":"get_weather","arguments":{}},{"name":"get_time","arguments":{}}]}`), finishEvent("stop")}},
		"a native call": {forcedShaper("", false), []string{callEvent(0, "a", "get_weather", "{}"), finishEvent("tool_calls")}},
	}
	for name, c := range cases {
		a := shaped(t, c.shaper, c.events...)
		if a.finish != "error" || a.err == "" || !strings.HasPrefix(a.err, "llamacpp: ") {
			t.Errorf("%s: answer = %+v, want an error", name, a)
		}
		if a.text != "" {
			t.Errorf("%s: the JSON leaked as text: %q", name, a.text)
		}
	}
}

func TestToolCallIDs(t *testing.T) {
	seen := map[string]bool{}
	for n := 0; n < 200; n++ {
		id := newToolCallID()
		if len(id) != 32 || strings.Trim(id, "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789") != "" || seen[id] {
			t.Fatalf("id %q", id)
		}
		seen[id] = true
	}
}

// ---- what the template can do ----

func TestToolSupportProbe(t *testing.T) {
	t.Run("asked again after a runtime that did not answer", func(t *testing.T) {
		s := newToolServer(t)
		inst := testInstance(t, s.URL)
		url := inst.baseURL
		inst.baseURL = "http://127.0.0.1:1" // nothing listens
		if sup := inst.toolSupport(context.Background()); sup.hasOpener || inst.ServesTools() {
			t.Fatalf("support without a runtime = %+v", sup)
		}
		inst.baseURL = url
		if sup := inst.toolSupport(context.Background()); !sup.hasOpener || sup.opener != "<tool_call>" || sup.openerID != 248058 ||
			!sup.hasCloser || sup.closer != "</tool_call>" || sup.closerID != 248059 || !inst.ServesTools() {
			t.Fatalf("support = %+v", sup)
		}
	})
	t.Run("a template that does not render calls is not offered", func(t *testing.T) {
		s := newToolServer(t)
		s.caps = `{"supports_tool_calls":false}`
		inst := testInstance(t, s.URL)
		if sup := inst.toolSupport(context.Background()); !sup.hasOpener || sup.rendersToolCalls() || inst.ServesTools() {
			t.Errorf("support = %+v, serves %v", sup, inst.ServesTools())
		}
	})
	t.Run("tokens with pieces", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			_, _ = w.Write([]byte(`{"tokens":[{"id":42,"piece":"<tool_call>"}]}`))
		}))
		defer srv.Close()
		if id, ok, err := tokenID(context.Background(), &http.Client{}, srv.URL, "<tool_call>"); id != 42 || !ok || err != nil {
			t.Errorf("tokenID = %d %v %v", id, ok, err)
		}
	})
	t.Run("only chat models", func(t *testing.T) {
		s := newToolServer(t)
		for _, spec := range []rt.ModelSpec{{ID: "e", Embeddings: true}, {ID: "d", Decision: true}, {ID: "s", Speech: &rt.SpeechModel{}}} {
			inst := testInstance(t, s.URL)
			inst.spec = spec
			inst.toolSupport(context.Background())
			if inst.ServesTools() {
				t.Errorf("%s serves tools", spec.ID)
			}
		}
	})
}

// ---- a schema the runtime cannot compile is the caller's mistake ----

func TestSchemaErrorIsInvalidInput(t *testing.T) {
	bad := &rt.ResponseFormat{Kind: rt.ResponseFormatJSONSchema, SchemaJSON: `{"type":"banana"}`}
	cases := []struct {
		name   string
		status int
		msg    string
		req    rt.CompletionRequest
		want   string // "" = not invalid input
	}{
		{"500 that starts with it (qwen4)", 500, "JSON schema error at #: unrecognized type banana", chatReq(nil, bad),
			"JSON schema error at #: unrecognized type banana"},
		{"400 that wraps it (qwen2.5)", 400, "Unable to generate parser for this template. Automatic parser generation failed: JSON schema error at #: unrecognized type banana", chatReq(nil, bad),
			"JSON schema error at #: unrecognized type banana"},
		{"forced: inline parameters", 500, "JSON schema error at #/properties/tool_calls/items/anyOf/1/properties/arguments/properties/a: unrecognized type banana",
			chatReq(&rt.Tools{Definitions: []rt.ToolDefinition{weatherTool, timeTool}, Choice: rt.ToolChoiceRequired}, nil),
			`JSON schema error at #/properties/a: unrecognized type banana (in the parameters of function "get_time")`},
		{"forced: referenced parameters", 500, "JSON schema error at #/$defs/tool1/properties/a: unrecognized type banana",
			chatReq(&rt.Tools{Definitions: []rt.ToolDefinition{weatherTool, {Name: "line", ParametersJSON: `{"properties":{"a":{"$ref":"#/$defs/p"}}}`}}, Choice: rt.ToolChoiceRequired}, nil),
			`JSON schema error at #/properties/a: unrecognized type banana (in the parameters of function "line")`},
		{"another 500 is the node's", 500, "Compute error.", chatReq(nil, bad), ""},
		{"another 400 is not this", 400, "the request exceeds the available context size", chatReq(nil, nil), ""},
	}
	for _, c := range cases {
		s := newToolServer(t)
		s.status, s.errMsg = c.status, c.msg
		_, err := testInstance(t, s.URL).Complete(context.Background(), c.req)
		if err == nil {
			t.Fatalf("%s: no error", c.name)
		}
		if c.want == "" {
			if rt.IsInvalidInput(err) {
				t.Errorf("%s: %v is invalid input", c.name, err)
			}
			continue
		}
		// The message starts "JSON schema error": the gateway answers 400
		// for a node error that does.
		if !rt.IsInvalidInput(err) || err.Error() != c.want {
			t.Errorf("%s: err = %v (invalid input %v), want %q", c.name, err, rt.IsInvalidInput(err), c.want)
		}
	}
}

func TestSchemaErrorToldInTheStream(t *testing.T) {
	a := shaped(t, nil, `{"error":{"message":"JSON schema error at #: unrecognized type banana"}}`)
	if a.finish != "error" || !a.invalid || a.err != "JSON schema error at #: unrecognized type banana" {
		t.Errorf("answer = %+v, want invalid input with the runtime's message", a)
	}
	if a := shaped(t, nil, `{"error":{"message":"Compute error."}}`); a.invalid || a.err != "llamacpp: Compute error." {
		t.Errorf("another stream error = %+v", a)
	}
}
