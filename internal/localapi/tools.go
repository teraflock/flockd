package localapi

import (
	"bytes"
	"encoding/json"
	"fmt"
	"regexp"
	"sort"
	"strconv"
	"strings"

	rt "github.com/teraflock/flockd/internal/runtime"
)

// Tool calling and structured output on the local /v1/chat/completions
// (proto design note 2026-12-31-tool-calling-structured-output). The
// local API has no gateway in front of it, so the gateway's rules are
// applied here, with the same meaning and the same limits:
//
//   - tools[].type is "function"; at most maxTools definitions; names
//     match toolName and are unique; definitions and response schema
//     together are at most maxToolSchemaBytes;
//   - tool_choice is "auto", "none", "required" or
//     {"type":"function","function":{"name":…}} naming a defined
//     function; absent means auto when there are tools;
//   - parallel_tool_calls defaults to true;
//   - a role "tool" message needs a tool_call_id that an earlier
//     assistant message issued; an assistant message may carry tool_calls
//     with null content;
//   - schemas are re-serialised as canonical JSON, and may use what the
//     runtime enforces: "not", "patternProperties" and a remote "$ref"
//     are refused by name, since the runtime would accept the first two
//     and ignore them;
//   - tools together with a response format are refused;
//   - the legacy functions and function_call stay refused.
//
// One rule is this API's own: the arguments of a call in the conversation
// must be a JSON object, because the runtime's template reads them as one
// and answers anything else with an error that names nothing.
const (
	maxTools           = 128
	maxToolSchemaBytes = 256 << 10
)

var toolName = regexp.MustCompile(`^[A-Za-z0-9_-]{1,64}$`)

// Codes of the 400s below. unsupported_parameter is the gateway's (and
// OpenAI's) for a field that cannot be honoured.
const (
	codeUnsupportedParameter = "unsupported_parameter"
	codeInvalidTools         = "invalid_tools"
	codeInvalidToolChoice    = "invalid_tool_choice"
	codeTooManyTools         = "too_many_tools"
	codeToolsTooLarge        = "tools_too_large"
	codeInvalidFormat        = "invalid_response_format"
	// The two schema codes are the gateway's: invalid_json_schema for a
	// schema that is not one or that the runtime cannot compile,
	// unsupported_json_schema for a keyword the runtime would ignore.
	codeInvalidJSONSchema  = "invalid_json_schema"
	codeUnsupportedSchema  = "unsupported_json_schema"
	codeInvalidToolMessage = "invalid_tool_message"
)

// paramProblem is a 400 that names the field at fault.
type paramProblem struct {
	code, param, msg string
}

func problemf(code, param, format string, args ...any) *paramProblem {
	return &paramProblem{code: code, param: param, msg: param + ": " + fmt.Sprintf(format, args...)}
}

func unsetJSON(raw json.RawMessage) bool {
	raw = bytes.TrimSpace(raw)
	return len(raw) == 0 || bytes.Equal(raw, []byte("null"))
}

// chatTools reads and checks the request's tools, tool choice and
// response format. Both results are nil for a request that uses neither.
func (r *oaChatRequest) chatTools() (*rt.Tools, *rt.ResponseFormat, *paramProblem) {
	const legacy = `is not supported: use "tools" and "tool_choice"`
	var list []json.RawMessage
	if !unsetJSON(r.Functions) && (json.Unmarshal(r.Functions, &list) != nil || len(list) > 0) {
		return nil, nil, problemf(codeUnsupportedParameter, "functions", legacy)
	}
	var passive string
	if !unsetJSON(r.FunctionCall) && (json.Unmarshal(r.FunctionCall, &passive) != nil || (passive != "none" && passive != "auto")) {
		return nil, nil, problemf(codeUnsupportedParameter, "function_call", legacy)
	}

	defs, size, p := parseToolDefinitions(r.Tools)
	if p != nil {
		return nil, nil, p
	}
	format, formatSize, p := parseResponseFormat(r.ResponseFormat)
	if p != nil {
		return nil, nil, p
	}
	if size+formatSize > maxToolSchemaBytes {
		// As the gateway names it: the tools when there are any, else the
		// response format, which then holds all of the size.
		param := "tools"
		if len(defs) == 0 {
			param = "response_format"
		}
		return nil, nil, problemf(codeToolsTooLarge, param, "the tool definitions and the response schema together are %d bytes; the limit is %d KiB", size+formatSize, maxToolSchemaBytes>>10)
	}
	choice, name, p := parseToolChoice(r.ToolChoice, defs)
	if p != nil {
		return nil, nil, p
	}
	if len(defs) == 0 {
		return nil, format, nil
	}
	if format != nil {
		return nil, nil, problemf(codeUnsupportedParameter, "response_format",
			`cannot be combined with tools; send one or the other (a forced tool_choice already returns JSON that matches the function's parameters)`)
	}
	tools := &rt.Tools{Definitions: defs, Choice: choice, Name: name, Parallel: true}
	if r.ParallelToolCalls != nil {
		tools.Parallel = *r.ParallelToolCalls
	}
	return tools, nil, nil
}

// parseToolDefinitions reads `tools`. size is what the definitions weigh
// against maxToolSchemaBytes.
func parseToolDefinitions(raw json.RawMessage) (defs []rt.ToolDefinition, size int, p *paramProblem) {
	if unsetJSON(raw) {
		return nil, 0, nil
	}
	var in []struct {
		Type     string `json:"type"`
		Function *struct {
			Name        string          `json:"name"`
			Description string          `json:"description"`
			Parameters  json.RawMessage `json:"parameters"`
			Strict      bool            `json:"strict"`
		} `json:"function"`
	}
	if err := json.Unmarshal(raw, &in); err != nil {
		return nil, 0, problemf(codeInvalidTools, "tools", `must be an array of {"type":"function","function":{"name":...,"description":...,"parameters":{...}}}`)
	}
	if len(in) > maxTools {
		return nil, 0, problemf(codeTooManyTools, "tools", "a request may define at most %d tools, this one defines %d", maxTools, len(in))
	}
	seen := map[string]bool{}
	for n, t := range in {
		at := "tools[" + strconv.Itoa(n) + "]"
		if t.Type != "function" {
			return nil, 0, problemf(codeInvalidTools, at+".type", `must be "function"`)
		}
		if t.Function == nil {
			return nil, 0, problemf(codeInvalidTools, at+".function", "is required")
		}
		f := t.Function
		if !toolName.MatchString(f.Name) {
			return nil, 0, problemf(codeInvalidTools, at+".function.name", "must be 1 to 64 letters, digits, underscores or dashes")
		}
		if seen[f.Name] {
			return nil, 0, problemf(codeInvalidTools, at+".function.name", "%q is defined more than once", f.Name)
		}
		seen[f.Name] = true
		params := ""
		if !unsetJSON(f.Parameters) {
			canon, sp := canonicalSchema(f.Parameters, at+".function.parameters")
			if sp != nil {
				return nil, 0, sp
			}
			params = canon
		}
		size += len(f.Name) + len(f.Description) + len(params)
		defs = append(defs, rt.ToolDefinition{Name: f.Name, Description: f.Description, ParametersJSON: params, Strict: f.Strict})
	}
	return defs, size, nil
}

func parseToolChoice(raw json.RawMessage, defs []rt.ToolDefinition) (rt.ToolChoice, string, *paramProblem) {
	const forms = `must be "auto", "none", "required" or {"type":"function","function":{"name":"..."}}`
	if unsetJSON(raw) {
		if len(defs) > 0 {
			return rt.ToolChoiceAuto, "", nil
		}
		return rt.ToolChoiceUnspecified, "", nil
	}
	var word string
	if json.Unmarshal(raw, &word) == nil {
		switch word {
		case "auto":
			return rt.ToolChoiceAuto, "", nil
		case "none":
			return rt.ToolChoiceNone, "", nil
		case "required":
			if len(defs) == 0 {
				return 0, "", problemf(codeInvalidToolChoice, "tool_choice", `"required" needs tools to choose from`)
			}
			return rt.ToolChoiceRequired, "", nil
		}
		return 0, "", problemf(codeInvalidToolChoice, "tool_choice", forms)
	}
	var named struct {
		Type     string `json:"type"`
		Function struct {
			Name string `json:"name"`
		} `json:"function"`
	}
	if json.Unmarshal(raw, &named) != nil || named.Type != "function" {
		return 0, "", problemf(codeInvalidToolChoice, "tool_choice", forms)
	}
	if named.Function.Name == "" {
		return 0, "", problemf(codeInvalidToolChoice, "tool_choice.function.name", forms)
	}
	if len(defs) == 0 {
		return 0, "", problemf(codeInvalidToolChoice, "tool_choice", "naming a function needs tools to choose from")
	}
	for _, d := range defs {
		if d.Name == named.Function.Name {
			return rt.ToolChoiceNamed, d.Name, nil
		}
	}
	return 0, "", problemf(codeInvalidToolChoice, "tool_choice.function.name", "names function %q, which tools does not define", named.Function.Name)
}

func parseResponseFormat(raw json.RawMessage) (*rt.ResponseFormat, int, *paramProblem) {
	const forms = `must be {"type":"text"}, {"type":"json_object"} or {"type":"json_schema","json_schema":{"name":"...","schema":{...}}}`
	if unsetJSON(raw) {
		return nil, 0, nil
	}
	var in struct {
		Type       string `json:"type"`
		JSONSchema *struct {
			Name   string          `json:"name"`
			Schema json.RawMessage `json:"schema"`
			Strict bool            `json:"strict"`
		} `json:"json_schema"`
	}
	if json.Unmarshal(raw, &in) != nil {
		return nil, 0, problemf(codeInvalidFormat, "response_format", forms)
	}
	switch in.Type {
	case "text":
		return nil, 0, nil
	case "json_object":
		return &rt.ResponseFormat{Kind: rt.ResponseFormatJSONObject}, 0, nil
	case "json_schema":
		if in.JSONSchema == nil || unsetJSON(in.JSONSchema.Schema) {
			return nil, 0, problemf(codeInvalidFormat, "response_format.json_schema.schema", "is required: the JSON Schema the answer must match")
		}
		canon, p := canonicalSchema(in.JSONSchema.Schema, "response_format.json_schema.schema")
		if p != nil {
			return nil, 0, p
		}
		return &rt.ResponseFormat{Kind: rt.ResponseFormatJSONSchema, Name: in.JSONSchema.Name, SchemaJSON: canon, Strict: in.JSONSchema.Strict}, len(canon), nil
	}
	return nil, 0, problemf(codeInvalidFormat, "response_format.type", forms)
}

// canonicalSchema checks a JSON Schema for what the runtime does not
// enforce and returns it as canonical JSON: keys sorted, no insignificant
// whitespace, numbers as written.
func canonicalSchema(raw json.RawMessage, param string) (string, *paramProblem) {
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	var v any
	if err := dec.Decode(&v); err != nil {
		return "", problemf(codeInvalidJSONSchema, param, "is not valid JSON")
	}
	if _, ok := v.(map[string]any); !ok {
		return "", problemf(codeInvalidJSONSchema, param, "must be a JSON Schema object")
	}
	if at, why := unsupportedSchema(v, ""); why != "" {
		return "", problemf(codeUnsupportedSchema, param+at, "%s", why)
	}
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(v); err != nil {
		return "", problemf(codeInvalidJSONSchema, param, "is not valid JSON")
	}
	return strings.TrimRight(buf.String(), "\n"), nil
}

// unsupportedSchema finds the first keyword the mesh refuses: where it
// is (a path below the schema) and why. Names under "properties" and
// "$defs" are the caller's, not keywords, and the values of const, enum,
// default and examples are data.
func unsupportedSchema(v any, at string) (where, why string) {
	switch t := v.(type) {
	case map[string]any:
		keys := make([]string, 0, len(t))
		for k := range t {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		for _, k := range keys {
			child := t[k]
			switch k {
			case "not", "patternProperties":
				return at + "." + k, strconv.Quote(k) + " is not supported: the runtime would accept it and not enforce it"
			case "$ref":
				if ref, ok := child.(string); ok && !strings.HasPrefix(ref, "#") {
					return at + ".$ref", `a remote "$ref" is not supported: only references into the schema itself ("#/$defs/...") are`
				}
			case "const", "enum", "default", "examples":
			case "properties", "$defs", "definitions", "dependentSchemas":
				named, ok := child.(map[string]any)
				if !ok {
					continue
				}
				names := make([]string, 0, len(named))
				for name := range named {
					names = append(names, name)
				}
				sort.Strings(names)
				for _, name := range names {
					if where, why = unsupportedSchema(named[name], at+"."+k+"."+name); why != "" {
						return where, why
					}
				}
			default:
				if where, why = unsupportedSchema(child, at+"."+k); why != "" {
					return where, why
				}
			}
		}
	case []any:
		for n, child := range t {
			if where, why = unsupportedSchema(child, at+"["+strconv.Itoa(n)+"]"); why != "" {
				return where, why
			}
		}
	}
	return "", ""
}

// decodeToolCalls reads an assistant message's tool_calls. problem is
// "code: message", as decodeContent reports.
func decodeToolCalls(raw json.RawMessage) (calls []rt.ToolCall, problem string) {
	if unsetJSON(raw) {
		return nil, ""
	}
	var in []struct {
		ID       string `json:"id"`
		Type     string `json:"type"`
		Function *struct {
			Name      string `json:"name"`
			Arguments string `json:"arguments"`
		} `json:"function"`
	}
	const shape = `must be an array of {"id":"...","type":"function","function":{"name":"...","arguments":"{...}"}}`
	if json.Unmarshal(raw, &in) != nil {
		return nil, codeInvalidToolMessage + ": " + shape
	}
	for _, c := range in {
		if c.ID == "" || (c.Type != "" && c.Type != "function") || c.Function == nil || c.Function.Name == "" {
			return nil, codeInvalidToolMessage + ": " + shape
		}
		args := strings.TrimSpace(c.Function.Arguments)
		if args == "" {
			args = "{}"
		}
		if !strings.HasPrefix(args, "{") || !json.Valid([]byte(args)) {
			return nil, codeInvalidToolMessage + ": the arguments of the call to " + strconv.Quote(c.Function.Name) + ` must be a JSON object, as a string ("{\"city\":\"Paris\"}")`
		}
		calls = append(calls, rt.ToolCall{ID: c.ID, Name: c.Function.Name, ArgumentsJSON: args})
	}
	return calls, ""
}

// checkToolMessages checks the conversation's tool messages: a result
// must answer a call an earlier assistant message made.
func checkToolMessages(msgs []oaMessage) *paramProblem {
	issued := map[string]bool{}
	for n, m := range msgs {
		at := "messages[" + strconv.Itoa(n) + "]"
		if m.toolProblem != "" {
			_, text, _ := strings.Cut(m.toolProblem, ": ")
			return &paramProblem{code: codeInvalidToolMessage, param: at + ".tool_calls", msg: at + ".tool_calls: " + text}
		}
		switch m.Role {
		case "assistant":
			for _, c := range m.toolCalls {
				issued[c.ID] = true
			}
		case "tool":
			if m.toolCallID == "" {
				return problemf(codeInvalidToolMessage, at+".tool_call_id", `is required on a "tool" message: the id of the call this is the result of`)
			}
			if !issued[m.toolCallID] {
				return problemf(codeInvalidToolMessage, at+".tool_call_id", "%q is not the id of a call an earlier assistant message made", m.toolCallID)
			}
		default:
			if len(m.toolCalls) > 0 {
				return problemf(codeInvalidToolMessage, at+".tool_calls", `only an "assistant" message may carry tool_calls`)
			}
		}
	}
	return nil
}

// ---- the answer's calls, in OpenAI's shapes ----

type oaCallFunction struct {
	Name      string `json:"name,omitempty"`
	Arguments string `json:"arguments"`
}

// oaToolCallOut is a call in a non-streamed answer, and with Index a
// piece of one in a streamed answer.
type oaToolCallOut struct {
	Index    *int           `json:"index,omitempty"`
	ID       string         `json:"id,omitempty"`
	Type     string         `json:"type,omitempty"`
	Function oaCallFunction `json:"function"`
}

func toolCallsOut(calls []rt.ToolCall) []oaToolCallOut {
	out := make([]oaToolCallOut, len(calls))
	for n, c := range calls {
		out[n] = oaToolCallOut{ID: c.ID, Type: "function", Function: oaCallFunction{Name: c.Name, Arguments: c.ArgumentsJSON}}
	}
	return out
}

// toolDeltasOut is the deltas of one chunk: id, type and name on the
// first piece of a call, the arguments in fragments.
func toolDeltasOut(deltas []rt.ToolCallDelta) []oaToolCallOut {
	out := make([]oaToolCallOut, len(deltas))
	for n, d := range deltas {
		index := d.Index
		out[n] = oaToolCallOut{Index: &index, ID: d.ID, Function: oaCallFunction{Name: d.Name, Arguments: d.ArgumentsDelta}}
		if d.ID != "" || d.Name != "" {
			out[n].Type = "function"
		}
	}
	return out
}
