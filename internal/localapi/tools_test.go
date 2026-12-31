package localapi

import (
	"bufio"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/teraflock/flockd/internal/localapi/gen"
	rt "github.com/teraflock/flockd/internal/runtime"
)

const toolsJSON = `[
	{"type":"function","function":{"name":"get_weather","description":"Current weather","strict":true,
	 "parameters":{"type":"object","required":["city"],"properties":{"city":{"type":"string"}}}}},
	{"type":"function","function":{"name":"get_time"}}]`

type chatAnswer struct {
	status int
	raw    string
	Error  struct {
		Message string `json:"message"`
		Type    string `json:"type"`
		Param   string `json:"param"`
		Code    string `json:"code"`
	} `json:"error"`
	Choices []struct {
		Message struct {
			Role      string          `json:"role"`
			Content   json.RawMessage `json:"content"`
			ToolCalls []struct {
				Index    *int   `json:"index"`
				ID       string `json:"id"`
				Type     string `json:"type"`
				Function struct {
					Name      string `json:"name"`
					Arguments string `json:"arguments"`
				} `json:"function"`
			} `json:"tool_calls"`
		} `json:"message"`
		FinishReason string `json:"finish_reason"`
	} `json:"choices"`
	Usage struct {
		CompletionTokens int `json:"completion_tokens"`
	} `json:"usage"`
}

// chat posts a chat request built from the fields given (JSON fragments
// after the model and messages).
func chat(t *testing.T, srv *httptest.Server, messages, rest string) chatAnswer {
	t.Helper()
	if messages == "" {
		messages = `[{"role":"user","content":"hi"}]`
	}
	body := `{"model":"mock-8b-instruct","seed":7,"messages":` + messages
	if rest != "" {
		body += "," + rest
	}
	resp, err := http.Post(srv.URL+"/v1/chat/completions", "application/json", strings.NewReader(body+"}"))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	raw, _ := io.ReadAll(resp.Body)
	a := chatAnswer{status: resp.StatusCode, raw: string(raw)}
	if strings.HasPrefix(resp.Header.Get("Content-Type"), "application/json") {
		if err := json.Unmarshal(raw, &a); err != nil {
			t.Fatalf("bad response %s: %v", raw, err)
		}
	}
	return a
}

func TestChatToolCallsNonStreaming(t *testing.T) {
	srv := newTestServer(t, servingGovernor(t))
	a := chat(t, srv, `[{"role":"user","content":"everything [tools]"}]`, `"tools":`+toolsJSON+`,"tool_choice":"required"`)
	if a.status != http.StatusOK || len(a.Choices) != 1 {
		t.Fatalf("status %d: %s", a.status, a.raw)
	}
	c := a.Choices[0]
	if c.FinishReason != "tool_calls" || c.Message.Role != "assistant" || string(c.Message.Content) != "null" {
		t.Errorf("finish %q, role %q, content %s; want tool_calls, assistant, null", c.FinishReason, c.Message.Role, c.Message.Content)
	}
	if len(c.Message.ToolCalls) != 2 {
		t.Fatalf("tool_calls = %s", a.raw)
	}
	first, second := c.Message.ToolCalls[0], c.Message.ToolCalls[1]
	if first.Type != "function" || first.ID == "" || first.Index != nil || first.Function.Name != "get_weather" || first.Function.Arguments != `{"city":"mock"}` {
		t.Errorf("first call = %+v", first)
	}
	if second.Function.Name != "get_time" || second.Function.Arguments != "{}" || second.ID == first.ID {
		t.Errorf("second call = %+v", second)
	}
	if a.Usage.CompletionTokens != 4 {
		t.Errorf("usage = %+v", a.Usage)
	}
}

func TestChatToolChoiceForms(t *testing.T) {
	srv := newTestServer(t, servingGovernor(t))
	calls := func(a chatAnswer) string {
		t.Helper()
		if a.status != http.StatusOK {
			t.Fatalf("status %d: %s", a.status, a.raw)
		}
		var names []string
		for _, c := range a.Choices[0].Message.ToolCalls {
			names = append(names, c.Function.Name)
		}
		return strings.Join(names, ",") + "/" + a.Choices[0].FinishReason
	}
	marked := `[{"role":"user","content":"[tools]"}]`
	for name, c := range map[string]struct{ messages, rest, want string }{
		"absent is auto: no marker, text":   {"", `"tools":` + toolsJSON, "/length"},
		"absent is auto: a marker, calls":   {marked, `"tools":` + toolsJSON, "get_weather,get_time/tool_calls"},
		"auto":                              {marked, `"tools":` + toolsJSON + `,"tool_choice":"auto"`, "get_weather,get_time/tool_calls"},
		"none":                              {marked, `"tools":` + toolsJSON + `,"tool_choice":"none"`, "/length"},
		"required":                          {"", `"tools":` + toolsJSON + `,"tool_choice":"required"`, "get_weather/tool_calls"},
		"named":                             {marked, `"tools":` + toolsJSON + `,"tool_choice":{"type":"function","function":{"name":"get_time"}}`, "get_time/tool_calls"},
		"parallel_tool_calls false":         {marked, `"tools":` + toolsJSON + `,"parallel_tool_calls":false`, "get_weather/tool_calls"},
		"null everywhere is no tools":       {marked, `"tools":null,"tool_choice":null,"response_format":null,"functions":null,"function_call":null`, "/length"},
		"what SDKs send when there is none": {marked, `"tools":[],"tool_choice":"none","function_call":"none","functions":[],"response_format":{"type":"text"}`, "/length"},
		"tool_choice auto without tools":    {marked, `"tool_choice":"auto"`, "/length"},
	} {
		if got := calls(chat(t, srv, c.messages, `"max_tokens":8,`+c.rest)); got != c.want {
			t.Errorf("%s: %s, want %s", name, got, c.want)
		}
	}
}

func TestChatToolRoundTrip(t *testing.T) {
	srv := newTestServer(t, servingGovernor(t))
	first := chat(t, srv, `[{"role":"user","content":"weather [tool]"}]`, `"tools":`+toolsJSON)
	if first.status != http.StatusOK || len(first.Choices[0].Message.ToolCalls) != 1 {
		t.Fatalf("first turn: %s", first.raw)
	}
	call := first.Choices[0].Message.ToolCalls[0]
	args, _ := json.Marshal(call.Function.Arguments)
	history := `[{"role":"user","content":"weather [tool]"},
		{"role":"assistant","content":null,"tool_calls":[{"id":"` + call.ID + `","type":"function","function":{"name":"get_weather","arguments":` + string(args) + `}}]},
		{"role":"tool","tool_call_id":"` + call.ID + `","content":[{"type":"text","text":"7 C, rain"}]}]`
	second := chat(t, srv, history, `"max_tokens":4,"tools":`+toolsJSON)
	if second.status != http.StatusOK {
		t.Fatalf("second turn: %s", second.raw)
	}
	c := second.Choices[0]
	if len(c.Message.ToolCalls) != 0 || string(c.Message.Content) == "null" || string(c.Message.Content) == `""` || c.FinishReason == "tool_calls" {
		t.Errorf("after the result the mock answers in text: %s", second.raw)
	}
	// The conversation is accepted without the definitions too.
	if third := chat(t, srv, history, `"max_tokens":4`); third.status != http.StatusOK {
		t.Errorf("history without tools: %s", third.raw)
	}
}

type streamed struct {
	text    string
	calls   []rt.ToolCall
	pieces  []map[string]any // every tool_calls element, as sent
	finish  string
	roles   int
	usage   bool
	done    bool
	errText string
}

func chatStream(t *testing.T, srv *httptest.Server, messages, rest string) streamed {
	t.Helper()
	body := `{"model":"mock-8b-instruct","seed":7,"stream":true,"messages":` + messages + "," + rest + "}"
	resp, err := http.Post(srv.URL+"/v1/chat/completions", "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK || resp.Header.Get("Content-Type") != "text/event-stream" {
		raw, _ := io.ReadAll(resp.Body)
		t.Fatalf("status %d, %s: %s", resp.StatusCode, resp.Header.Get("Content-Type"), raw)
	}
	var out streamed
	var asm rt.ToolCallAssembler
	sc := bufio.NewScanner(resp.Body)
	for sc.Scan() {
		payload, ok := strings.CutPrefix(sc.Text(), "data: ")
		if !ok {
			continue
		}
		if payload == "[DONE]" {
			out.done = true
			break
		}
		var chunk struct {
			Error *struct {
				Message string `json:"message"`
			} `json:"error"`
			Choices []struct {
				Delta struct {
					Role      string           `json:"role"`
					Content   string           `json:"content"`
					ToolCalls []map[string]any `json:"tool_calls"`
				} `json:"delta"`
				FinishReason *string `json:"finish_reason"`
			} `json:"choices"`
			Usage *struct{} `json:"usage"`
		}
		if err := json.Unmarshal([]byte(payload), &chunk); err != nil {
			t.Fatalf("bad chunk %q: %v", payload, err)
		}
		if chunk.Error != nil {
			out.errText = chunk.Error.Message
		}
		out.usage = out.usage || chunk.Usage != nil
		for _, c := range chunk.Choices {
			out.text += c.Delta.Content
			if c.Delta.Role != "" {
				out.roles++
			}
			if out.finish != "" && len(c.Delta.ToolCalls) > 0 {
				t.Errorf("a tool call after finish_reason: %s", payload)
			}
			for _, p := range c.Delta.ToolCalls {
				out.pieces = append(out.pieces, p)
				fn, _ := p["function"].(map[string]any)
				d := rt.ToolCallDelta{Index: int(p["index"].(float64))}
				d.ID, _ = p["id"].(string)
				d.Name, _ = fn["name"].(string)
				d.ArgumentsDelta, _ = fn["arguments"].(string)
				asm.Add([]rt.ToolCallDelta{d})
			}
			if c.FinishReason != nil {
				out.finish = *c.FinishReason
			}
		}
	}
	out.calls = asm.Calls()
	return out
}

func TestChatToolCallsStreaming(t *testing.T) {
	srv := newTestServer(t, servingGovernor(t))
	s := chatStream(t, srv, `[{"role":"user","content":"[tools]"}]`, `"tools":`+toolsJSON)
	if !s.done || s.finish != "tool_calls" || s.text != "" || s.errText != "" || !s.usage || s.roles != 1 {
		t.Fatalf("stream = %+v", s)
	}
	if len(s.calls) != 2 || s.calls[0].Name != "get_weather" || s.calls[0].ArgumentsJSON != `{"city":"mock"}` || s.calls[0].ID == "" ||
		s.calls[1].Name != "get_time" || s.calls[1].ArgumentsJSON != "{}" {
		t.Fatalf("calls = %+v", s.calls)
	}
	// OpenAI's delta shape: index always; id, type and function.name on
	// the first piece of a call and on no later one.
	if len(s.pieces) != 4 {
		t.Fatalf("pieces = %v", s.pieces)
	}
	first, later := s.pieces[0], s.pieces[1]
	if first["index"] != float64(0) || first["type"] != "function" || first["id"] == nil || first["function"].(map[string]any)["name"] != "get_weather" {
		t.Errorf("first piece = %v", first)
	}
	if _, ok := later["id"]; ok || later["type"] != nil || later["function"].(map[string]any)["name"] != nil || later["index"] != float64(0) {
		t.Errorf("later piece = %v", later)
	}
	if s.pieces[2]["index"] != float64(1) {
		t.Errorf("second call's index = %v", s.pieces[2]["index"])
	}
}

// An answer cut off inside a call: finish_reason length, the partial call
// returned, streamed and not.
func TestChatToolCallCutOff(t *testing.T) {
	srv := newTestServer(t, servingGovernor(t))
	rest := `"max_tokens":1,"tool_choice":"required","tools":` + toolsJSON
	a := chat(t, srv, "", rest)
	if a.status != http.StatusOK || a.Choices[0].FinishReason != "length" || len(a.Choices[0].Message.ToolCalls) != 1 ||
		json.Valid([]byte(a.Choices[0].Message.ToolCalls[0].Function.Arguments)) {
		t.Errorf("non-streamed: %s", a.raw)
	}
	s := chatStream(t, srv, `[{"role":"user","content":"hi"}]`, rest)
	if s.finish != "length" || len(s.calls) != 1 || s.calls[0].Name != "get_weather" || json.Valid([]byte(s.calls[0].ArgumentsJSON)) {
		t.Errorf("streamed: %+v", s)
	}
}

func TestChatResponseFormat(t *testing.T) {
	srv := newTestServer(t, servingGovernor(t))
	a := chat(t, srv, "", `"response_format":{"type":"json_object"}`)
	var text string
	if a.status != http.StatusOK || json.Unmarshal(a.Choices[0].Message.Content, &text) != nil || !json.Valid([]byte(text)) || a.Choices[0].FinishReason != "stop" {
		t.Errorf("json_object: %s", a.raw)
	}
	a = chat(t, srv, "", `"response_format":{"type":"json_schema","json_schema":{"name":"n","strict":true,"schema":{"type":"object","required":["b","a"],"properties":{"a":{"type":"integer","minimum":3},"b":{"enum":["x"]}}}}}`)
	if a.status != http.StatusOK || json.Unmarshal(a.Choices[0].Message.Content, &text) != nil || text != `{"a":3,"b":"x"}` {
		t.Errorf("json_schema: %s", a.raw)
	}
	s := chatStream(t, srv, `[{"role":"user","content":"hi"}]`, `"response_format":{"type":"json_object"}`)
	if !json.Valid([]byte(s.text)) || s.finish != "stop" || len(s.calls) != 0 {
		t.Errorf("streamed json_object: %+v", s)
	}
}

// A schema that passes the checks here and that the runtime still cannot
// compile is the caller's mistake: 400 with the runtime's message, before
// a stream starts.
func TestChatSchemaTheRuntimeRefusesIs400(t *testing.T) {
	srv := newTestServer(t, servingGovernor(t))
	for _, rest := range []string{
		`"response_format":{"type":"json_schema","json_schema":{"name":"n","schema":{"type":"banana"}}}`,
		`"stream":true,"response_format":{"type":"json_schema","json_schema":{"name":"n","schema":{"type":"banana"}}}`,
		`"tool_choice":"required","tools":[{"type":"function","function":{"name":"f","parameters":{"type":"banana"}}}]`,
	} {
		a := chat(t, srv, "", rest)
		wantParam := "response_format"
		if strings.Contains(rest, `"tools"`) {
			wantParam = "tools"
		}
		if a.status != http.StatusBadRequest || a.Error.Type != "invalid_request_error" || a.Error.Code != codeInvalidJSONSchema || a.Error.Param != wantParam ||
			!strings.HasPrefix(a.Error.Message, "JSON schema error at #: unrecognized type banana") {
			t.Errorf("%s: status %d: %s", rest, a.status, a.raw)
		}
	}
}

func TestChatToolValidation(t *testing.T) {
	srv := newTestServer(t, servingGovernor(t))
	many := make([]string, maxTools+1)
	for n := range many {
		many[n] = `{"type":"function","function":{"name":"f` + strings.Repeat("x", n%7) + string(rune('a'+n%26)) + string(rune('a'+n/26)) + `"}}`
	}
	big := `{"type":"function","function":{"name":"big","description":"` + strings.Repeat("d", maxToolSchemaBytes) + `"}}`
	fn := func(params string) string {
		return `"tools":[{"type":"function","function":{"name":"f","parameters":` + params + `}}]`
	}
	call := `{"role":"assistant","tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":"{}"}}]}`
	cases := []struct {
		name, messages, rest string
		code, param          string
	}{
		{"tools is not a list", "", `"tools":{"type":"function"}`, codeInvalidTools, "tools"},
		{"a tool that is not a function", "", `"tools":[{"type":"retrieval"}]`, codeInvalidTools, "tools[0].type"},
		{"a tool without a function", "", `"tools":[{"type":"function"}]`, codeInvalidTools, "tools[0].function"},
		{"a name with a space", "", `"tools":[{"type":"function","function":{"name":"get weather"}}]`, codeInvalidTools, "tools[0].function.name"},
		{"a name of 65 characters", "", `"tools":[{"type":"function","function":{"name":"` + strings.Repeat("a", 65) + `"}}]`, codeInvalidTools, "tools[0].function.name"},
		{"no name", "", `"tools":[{"type":"function","function":{}}]`, codeInvalidTools, "tools[0].function.name"},
		{"a name twice", "", `"tools":[{"type":"function","function":{"name":"f"}},{"type":"function","function":{"name":"f"}}]`, codeInvalidTools, "tools[1].function.name"},
		{"129 tools", "", `"tools":[` + strings.Join(many, ",") + `]`, codeTooManyTools, "tools"},
		{"definitions over 256 KiB", "", `"tools":[` + big + `]`, codeToolsTooLarge, "tools"},
		{"parameters that are not a schema object", "", fn(`"string"`), codeInvalidJSONSchema, "tools[0].function.parameters"},
		{"not", "", fn(`{"type":"object","properties":{"a":{"not":{"type":"string"}}}}`), codeUnsupportedSchema, "tools[0].function.parameters.properties.a.not"},
		{"patternProperties", "", fn(`{"type":"object","patternProperties":{"^x_":{"type":"integer"}}}`), codeUnsupportedSchema, "tools[0].function.parameters.patternProperties"},
		{"a remote $ref", "", fn(`{"type":"object","properties":{"a":{"anyOf":[{"type":"null"},{"$ref":"https://example.com/s.json"}]}}}`), codeUnsupportedSchema, "tools[0].function.parameters.properties.a.anyOf[1].$ref"},
		{"not in a $defs entry", "", fn(`{"$defs":{"p":{"not":{}}},"type":"object"}`), codeUnsupportedSchema, "tools[0].function.parameters.$defs.p.not"},
		{"an unknown tool_choice word", "", `"tool_choice":"any","tools":` + toolsJSON, codeInvalidToolChoice, "tool_choice"},
		{"a tool_choice of another shape", "", `"tool_choice":{"type":"tool","name":"get_time"},"tools":` + toolsJSON, codeInvalidToolChoice, "tool_choice"},
		{"naming an undefined function", "", `"tool_choice":{"type":"function","function":{"name":"nope"}},"tools":` + toolsJSON, codeInvalidToolChoice, "tool_choice.function.name"},
		{"naming no function", "", `"tool_choice":{"type":"function","function":{}},"tools":` + toolsJSON, codeInvalidToolChoice, "tool_choice.function.name"},
		{"required without tools", "", `"tool_choice":"required"`, codeInvalidToolChoice, "tool_choice"},
		{"naming a function without tools", "", `"tool_choice":{"type":"function","function":{"name":"f"}}`, codeInvalidToolChoice, "tool_choice"},
		{"tools with a response format", "", `"response_format":{"type":"json_object"},"tools":` + toolsJSON, codeUnsupportedParameter, "response_format"},
		{"an unknown response format", "", `"response_format":{"type":"yaml"}`, codeInvalidFormat, "response_format.type"},
		{"json_schema without a schema", "", `"response_format":{"type":"json_schema","json_schema":{"name":"n"}}`, codeInvalidFormat, "response_format.json_schema.schema"},
		{"not in a response schema", "", `"response_format":{"type":"json_schema","json_schema":{"name":"n","schema":{"not":{}}}}`, codeUnsupportedSchema, "response_format.json_schema.schema.not"},
		{"legacy functions", "", `"functions":[{"name":"f"}]`, codeUnsupportedParameter, "functions"},
		{"legacy function_call", "", `"function_call":{"name":"f"}`, codeUnsupportedParameter, "function_call"},
		{"a tool message without an id", `[{"role":"user","content":"hi"},{"role":"tool","content":"x"}]`, "", codeInvalidToolMessage, "messages[1].tool_call_id"},
		{"a tool message for a call nobody made", `[` + call + `,{"role":"tool","tool_call_id":"c2","content":"x"}]`, "", codeInvalidToolMessage, "messages[1].tool_call_id"},
		{"a result before its call", `[{"role":"tool","tool_call_id":"c1","content":"x"},` + call + `]`, "", codeInvalidToolMessage, "messages[0].tool_call_id"},
		{"tool_calls on a user message", `[{"role":"user","content":"hi","tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":"{}"}}]}]`, "", codeInvalidToolMessage, "messages[0].tool_calls"},
		{"a call without an id", `[{"role":"assistant","tool_calls":[{"type":"function","function":{"name":"f","arguments":"{}"}}]}]`, "", codeInvalidToolMessage, "messages[0].tool_calls"},
		{"arguments that are not an object", `[{"role":"assistant","tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":"{\"city\":\"Par"}}]}]`, "", codeInvalidToolMessage, "messages[0].tool_calls"},
		{"arguments sent as an object", `[{"role":"assistant","tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":{"city":"Paris"}}}]}]`, "", codeInvalidToolMessage, "messages[0].tool_calls"},
	}
	for _, c := range cases {
		a := chat(t, srv, c.messages, c.rest)
		if a.status != http.StatusBadRequest || a.Error.Type != "invalid_request_error" || a.Error.Code != c.code || a.Error.Param != c.param {
			t.Errorf("%s: status %d, code %q, param %q (%s); want 400 %s at %s", c.name, a.status, a.Error.Code, a.Error.Param, a.Error.Message, c.code, c.param)
		}
		if !strings.Contains(a.Error.Message, c.param) {
			t.Errorf("%s: the message does not name the field: %q", c.name, a.Error.Message)
		}
	}

	// At the limits, and the names that only look like keywords.
	ok := []string{
		`"tools":[` + strings.Join(many[:maxTools], ",") + `]`,
		`"tools":[{"type":"function","function":{"name":"` + strings.Repeat("a", 64) + `"}}]`,
		fn(`{"type":"object","properties":{"not":{"type":"string"},"patternProperties":{"type":"string"},"$ref":{"type":"string"}},"$defs":{"not":{"type":"string"}}}`),
		fn(`{"type":"object","properties":{"a":{"const":{"not":1,"$ref":"https://example.com"}},"b":{"enum":[{"patternProperties":{}}]},"c":{"$ref":"#/$defs/p"}},"$defs":{"p":{"type":"string"}}}`),
		`"response_format":{"type":"json_schema","json_schema":{"schema":{"type":"object"}}}`,
	}
	for _, rest := range ok {
		if a := chat(t, srv, "", `"max_tokens":2,`+rest); a.status != http.StatusOK {
			t.Errorf("refused %.120s…: %s", rest, a.raw)
		}
	}
}

// Schemas reach the runtime as canonical JSON: keys sorted, no
// insignificant whitespace, numbers and characters as written.
func TestCanonicalSchema(t *testing.T) {
	got, p := canonicalSchema(json.RawMessage(` { "type" : "object", "required":["b","a"],
		"properties": {"b":{"maximum":1e2,"type":"number"}, "a":{"enum":["<é>", 1.50]}} } `), "x")
	const want = `{"properties":{"a":{"enum":["<é>",1.50]},"b":{"maximum":1e2,"type":"number"}},"required":["b","a"],"type":"object"}`
	if p != nil || got != want {
		t.Errorf("canonical = %s (%v)\n     want %s", got, p, want)
	}
	tools, _, p := (&oaChatRequest{Tools: json.RawMessage(toolsJSON)}).chatTools()
	if p != nil || tools.Choice != rt.ToolChoiceAuto || !tools.Parallel || len(tools.Definitions) != 2 {
		t.Fatalf("tools = %+v (%v)", tools, p)
	}
	if d := tools.Definitions[0]; d.ParametersJSON != `{"properties":{"city":{"type":"string"}},"required":["city"],"type":"object"}` || !d.Strict || d.Description != "Current weather" {
		t.Errorf("definition = %+v", d)
	}
	if d := tools.Definitions[1]; d.ParametersJSON != "" || d.Strict {
		t.Errorf("a function without parameters = %+v", d)
	}
}

func TestModelListSaysWhichModelsServeTools(t *testing.T) {
	srv := newTestServer(t, servingGovernor(t))
	resp := apiGet(t, srv, "/api/v1/models")
	defer resp.Body.Close()
	var list gen.ModelList
	if err := json.NewDecoder(resp.Body).Decode(&list); err != nil {
		t.Fatal(err)
	}
	if len(list.Models) != 1 || list.Models[0].Tools == nil || !*list.Models[0].Tools {
		t.Fatalf("models = %+v", list.Models)
	}
}
