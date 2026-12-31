package runtime

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"math/rand"
	"sort"
	"strings"
	"time"
)

// Tool calling and structured output on the mock runtime: deterministic,
// so the control plane's integration tests can drive every tool_choice
// across the mesh without a model. What a request gets depends only on
// the request:
//
//	AUTO      the last user message contains MockToolMarker: one call, to
//	          the first function. It contains MockToolsMarker: one call
//	          to every function (the first only when Parallel is false).
//	          Otherwise, and whenever the last message is a tool result,
//	          the usual mock text.
//	REQUIRED  as AUTO with a marker; without one, a call to the first
//	          function.
//	NAMED     one call, to the named function.
//	NONE      the usual mock text, never a call.
//
// A call's arguments are the smallest value its parameters schema allows
// (mockValue), so they are valid under `strict`. Each call streams as two
// deltas: index, id and name with the first half of the arguments, then
// the rest. Ids are derived from the request's seed. The answer ends with
// "tool_calls"; max_tokens counts one token per chunk and cuts the answer
// off with "length", inside a call if that is where it falls.
//
// A response format gets JSON text: {"mock": "<words>"} for json_object,
// and the smallest value the schema allows for json_schema. A schema the
// mock cannot read (an unknown type, a remote $ref) is refused as
// llama-server refuses it: an InvalidInputError whose message starts
// "JSON schema error".
const (
	MockToolMarker  = "[tool]"
	MockToolsMarker = "[tools]"
)

// ServesTools implements ToolServer: every mock chat model does.
func (i *mockInstance) ServesTools() bool {
	return !i.spec.Embeddings && !i.spec.Decision && !i.spec.Media()
}

// mockStructured answers a chat request that carries tools or a response
// format. handled is false when the request gets the usual mock text (no
// tools, NONE, or AUTO with nothing asking for a call).
func (i *mockInstance) mockStructured(ctx context.Context, req CompletionRequest) (ts TokenStream, handled bool, err error) {
	tools := req.Tools
	if tools != nil && len(tools.Definitions) == 0 {
		if tools.Forced() {
			return nil, true, &InvalidInputError{Msg: "tool_choice asks for a call but the request has no tools"}
		}
		tools = nil
	}
	format := req.ResponseFormat
	if format != nil && format.Kind == ResponseFormatText {
		format = nil
	}
	if tools != nil && format != nil {
		return nil, true, &InvalidInputError{Msg: "tools cannot be combined with response_format"}
	}
	rng := rand.New(rand.NewSource(int64(req.Params.Seed))) //nolint:gosec // deterministic by design

	var pieces []Chunk
	finish := "stop"
	switch {
	case format != nil:
		text, ferr := mockFormatted(format, rng)
		if ferr != nil {
			return nil, true, ferr
		}
		for len(text) > 0 {
			n := min(len(text), 8)
			for n < len(text) && text[n]&0xC0 == 0x80 { // not inside a UTF-8 sequence
				n++
			}
			pieces = append(pieces, Chunk{Delta: text[:n]})
			text = text[n:]
		}
	case tools != nil:
		called, cerr := mockCalled(tools, req.Messages)
		if cerr != nil {
			return nil, true, cerr
		}
		if len(called) == 0 {
			return nil, false, nil
		}
		for n, d := range called {
			args, aerr := mockArguments(d)
			if aerr != nil {
				return nil, true, aerr
			}
			half := len(args) / 2
			pieces = append(pieces,
				Chunk{ToolCalls: []ToolCallDelta{{Index: n, ID: fmt.Sprintf("call_mock%016x", rng.Uint64()), Name: d.Name, ArgumentsDelta: args[:half]}}},
				Chunk{ToolCalls: []ToolCallDelta{{Index: n, ArgumentsDelta: args[half:]}}})
		}
		finish = FinishToolCalls
	default:
		return nil, false, nil
	}

	promptTokens := estimateTokens(promptText(req))
	if tools != nil {
		for _, d := range tools.Definitions {
			promptTokens += estimateTokens(d.Name) + estimateTokens(d.Description) + estimateTokens(d.ParametersJSON)
		}
	}
	if format != nil {
		promptTokens += estimateTokens(format.SchemaJSON)
	}
	// Chain-of-thought first, as for any chat answer.
	thinking := make([]Chunk, 0, i.reasoning)
	for n := 0; n < i.reasoning; n++ {
		thinking = append(thinking, Chunk{Reasoning: mockWords[rng.Intn(len(mockWords))] + " "})
	}
	pieces = append(thinking, pieces...)

	var interval time.Duration
	if i.tps > 0 {
		interval = time.Duration(float64(time.Second) / i.tps)
	}
	genCtx, cancel := context.WithCancel(ctx)
	ch := make(chan Chunk, 8)
	i.inflight.Add(1)
	go func() {
		defer close(ch)
		defer i.inflight.Add(-1)
		n := 0
		for _, c := range pieces {
			if req.Params.MaxTokens > 0 && n >= req.Params.MaxTokens {
				finish = "length"
				break
			}
			if interval > 0 {
				select {
				case <-genCtx.Done():
				case <-time.After(interval):
				}
			}
			if genCtx.Err() != nil {
				finish = "cancelled"
				break
			}
			n++
			c.TokenCount = 1
			c.Running = &Usage{PromptTokens: promptTokens, CompletionTokens: n}
			i.tokTimes.record(time.Now())
			select {
			case ch <- c:
			case <-genCtx.Done():
				finish = "cancelled"
			}
			if finish == "cancelled" {
				break
			}
		}
		ch <- Chunk{Done: true, FinishReason: finish, Usage: &Usage{PromptTokens: promptTokens, CompletionTokens: n}}
	}()
	return NewChanStream(ch, cancel), true, nil
}

// mockCalled is the functions the mock calls for a request, in order;
// none means it answers in text.
func mockCalled(tools *Tools, msgs []Message) ([]ToolDefinition, error) {
	defs := tools.Definitions
	last, lastUser := "", ""
	if len(msgs) > 0 {
		last = msgs[len(msgs)-1].Role
	}
	for n := len(msgs) - 1; n >= 0; n-- {
		if msgs[n].Role == "user" {
			lastUser = msgs[n].Content
			break
		}
	}
	all := strings.Contains(lastUser, MockToolsMarker) && tools.Parallel
	one := strings.Contains(lastUser, MockToolMarker) || strings.Contains(lastUser, MockToolsMarker)
	switch tools.Choice {
	case ToolChoiceNone:
		return nil, nil
	case ToolChoiceNamed:
		for _, d := range defs {
			if d.Name == tools.Name {
				return []ToolDefinition{d}, nil
			}
		}
		return nil, &InvalidInputError{Msg: fmt.Sprintf("tool_choice names function %q, which the request does not define", tools.Name)}
	case ToolChoiceRequired:
		if all {
			return defs, nil
		}
		return defs[:1], nil
	default: // AUTO
		switch {
		case last == "tool":
			return nil, nil // the result is in: answer from it
		case all:
			return defs, nil
		case one:
			return defs[:1], nil
		}
		return nil, nil
	}
}

func mockArguments(d ToolDefinition) (string, error) {
	if strings.TrimSpace(d.ParametersJSON) == "" {
		return "{}", nil
	}
	v, err := mockSchemaValue(d.ParametersJSON)
	if err != nil {
		return "", err
	}
	if _, ok := v.(map[string]any); !ok {
		v = map[string]any{}
	}
	return mockJSON(v), nil
}

func mockFormatted(f *ResponseFormat, rng *rand.Rand) (string, error) {
	if f.Kind == ResponseFormatJSONObject {
		words := make([]string, 4)
		for n := range words {
			words[n] = mockWords[rng.Intn(len(mockWords))]
		}
		return mockJSON(map[string]any{"mock": strings.Join(words, " ")}), nil
	}
	schema := f.SchemaJSON
	if strings.TrimSpace(schema) == "" {
		schema = "{}"
	}
	v, err := mockSchemaValue(schema)
	if err != nil {
		return "", err
	}
	return mockJSON(v), nil
}

func mockJSON(v any) string {
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	_ = enc.Encode(v)
	return strings.TrimRight(buf.String(), "\n")
}

// mockSchemaValue is the smallest value a JSON schema allows, for the
// subset the mesh accepts.
func mockSchemaValue(schema string) (any, error) {
	dec := json.NewDecoder(strings.NewReader(schema))
	dec.UseNumber()
	var root any
	if err := dec.Decode(&root); err != nil {
		return nil, &InvalidInputError{Msg: "JSON schema error at #: not valid JSON"}
	}
	return mockValue(root, root, "#", 0)
}

func schemaError(at, msg string) error {
	return &InvalidInputError{Msg: "JSON schema error at " + at + ": " + msg}
}

func mockValue(schema, root any, at string, depth int) (any, error) {
	s, ok := schema.(map[string]any)
	if !ok {
		if b, isBool := schema.(bool); isBool && b {
			return map[string]any{}, nil
		}
		return nil, schemaError(at, "a schema must be an object")
	}
	if depth > 16 {
		return nil, nil // a recursive schema: end the chain where it may end
	}
	if ref, ok := s["$ref"].(string); ok {
		if !strings.HasPrefix(ref, "#") {
			return nil, schemaError(at, "remote $ref "+ref+" is not supported")
		}
		target := root
		for _, tok := range strings.Split(strings.TrimPrefix(ref[1:], "/"), "/") {
			if tok == "" {
				continue
			}
			m, isMap := target.(map[string]any)
			if !isMap || m[tok] == nil {
				return nil, schemaError(at, "$ref "+ref+" does not resolve")
			}
			target = m[tok]
		}
		return mockValue(target, root, at, depth+1)
	}
	if v, ok := s["const"]; ok {
		return v, nil
	}
	if enum, ok := s["enum"].([]any); ok && len(enum) > 0 {
		return enum[0], nil
	}
	for _, key := range []string{"anyOf", "oneOf"} {
		if alts, ok := s[key].([]any); ok && len(alts) > 0 {
			// The alternative that ends soonest: null where it is one.
			for _, alt := range alts {
				if m, isMap := alt.(map[string]any); isMap && m["type"] == "null" {
					return nil, nil
				}
			}
			return mockValue(alts[0], root, at+"/"+key+"/0", depth+1)
		}
	}
	if all, ok := s["allOf"].([]any); ok && len(all) > 0 {
		merged := map[string]any{}
		for n, sub := range all {
			v, err := mockValue(sub, root, fmt.Sprintf("%s/allOf/%d", at, n), depth+1)
			if err != nil {
				return nil, err
			}
			obj, isObj := v.(map[string]any)
			if !isObj {
				return v, nil
			}
			for k, val := range obj {
				merged[k] = val
			}
		}
		return merged, nil
	}
	typ := ""
	switch t := s["type"].(type) {
	case string:
		typ = t
	case []any:
		for _, alt := range t {
			if name, isStr := alt.(string); isStr && (typ == "" || name == "null") {
				typ = name
			}
		}
	case nil:
		if _, hasProps := s["properties"]; hasProps {
			typ = "object"
		}
	}
	number := func(key string) (float64, bool) {
		n, isNum := s[key].(json.Number)
		if !isNum {
			return 0, false
		}
		f, err := n.Float64()
		return f, err == nil
	}
	switch typ {
	case "", "object":
		out := map[string]any{}
		props, _ := s["properties"].(map[string]any)
		required, _ := s["required"].([]any)
		names := make([]string, 0, len(required))
		for _, r := range required {
			if name, isStr := r.(string); isStr {
				names = append(names, name)
			}
		}
		sort.Strings(names)
		for _, name := range names {
			sub, defined := props[name]
			if !defined {
				sub = map[string]any{}
			}
			v, err := mockValue(sub, root, at+"/properties/"+name, depth+1)
			if err != nil {
				return nil, err
			}
			out[name] = v
		}
		return out, nil
	case "array":
		out := []any{}
		if n, ok := number("minItems"); ok {
			items := s["items"]
			if items == nil {
				items = map[string]any{"type": "string"}
			}
			for k := 0; k < int(n); k++ {
				v, err := mockValue(items, root, at+"/items", depth+1)
				if err != nil {
					return nil, err
				}
				out = append(out, v)
			}
		}
		return out, nil
	case "string":
		v := "mock"
		if s["format"] == "date" {
			v = "2026-01-01"
		}
		if n, ok := number("minLength"); ok {
			for len(v) < int(n) {
				v += "x"
			}
		}
		if n, ok := number("maxLength"); ok && len(v) > int(n) {
			v = v[:int(n)]
		}
		return v, nil
	case "integer", "number":
		v := 0.0
		if n, ok := number("minimum"); ok && n > v {
			v = n
		}
		if n, ok := number("maximum"); ok && n < v {
			v = n
		}
		if typ == "integer" {
			return int64(v), nil
		}
		return v, nil
	case "boolean":
		return true, nil
	case "null":
		return nil, nil
	}
	return nil, schemaError(at, "unrecognized type "+typ)
}
