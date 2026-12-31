package llamacpp

import (
	"bytes"
	"context"
	"crypto/rand"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"regexp"
	"strconv"
	"strings"
	"time"

	rt "github.com/teraflock/flockd/internal/runtime"
)

// Tool calling and structured output on llama-server (proto design note
// 2026-12-31-tool-calling-structured-output; flockd#82). The runtime
// renders tool definitions through the model's chat template and parses
// the model's calls back, but it does not keep the promises of every
// tool_choice by itself (checked on llamacpp-b13368-1 with qwen4 and
// qwen3.6): "required" is not enforced, a named choice is called twice,
// and "none" leaks the template's tool markup into the text. So this
// adapter keeps them:
//
//   - AUTO: the runtime's own `tools`, with `parallel_tool_calls: false`
//     when at most one call is wanted. Its call deltas are relayed as they
//     arrive, ids included.
//   - REQUIRED and NAMED: no `tools` at all. The functions are described
//     in a system message and the answer is held to
//     {"tool_calls":[{"name":…,"arguments":…}]} by a JSON schema built from
//     the definitions (forcedSchema), which the runtime turns into a
//     grammar: the model cannot answer anything else. The JSON is read as
//     it streams and turned into ToolCallDeltas (forcedScanner). Every
//     call's arguments therefore match its parameters schema, `strict` or
//     not.
//   - NONE: no `tools` either. The definitions stay in the prompt as
//     system text that says they cannot be called in this reply
//     (noneInstructions), and the template family's call-opening and
//     call-closing tokens are forbidden with `logit_bias`. Their ids are
//     looked up through the runtime's /tokenize once per loaded model
//     (toolSupport). What the model still spells out of the family's
//     markers with ordinary tokens is taken out of the text
//     (markupFilter). A model whose template has no known opener gets no
//     definitions and a conversation with its earlier calls written out
//     as prose instead (see planTools).
//
// A mode whose promise the answer would break ends in an error chunk,
// never in the answer.

// ---- wire shapes ----

type oaTool struct {
	Type     string     `json:"type"`
	Function oaFunction `json:"function"`
}

type oaFunction struct {
	Name        string          `json:"name"`
	Description string          `json:"description,omitempty"`
	Parameters  json.RawMessage `json:"parameters,omitempty"`
	Strict      bool            `json:"strict,omitempty"`
}

type oaToolCall struct {
	ID       string         `json:"id"`
	Type     string         `json:"type"`
	Function oaCallFunction `json:"function"`
}

type oaCallFunction struct {
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

// oaToolCallDelta is a piece of a call in llama-server's stream: index, id
// and name on the first, arguments in fragments.
type oaToolCallDelta struct {
	Index    int    `json:"index"`
	ID       string `json:"id"`
	Function struct {
		Name      string `json:"name"`
		Arguments string `json:"arguments"`
	} `json:"function"`
}

type oaResponseFormat struct {
	Type       string        `json:"type"`
	JSONSchema *oaJSONSchema `json:"json_schema,omitempty"`
}

type oaJSONSchema struct {
	Name   string          `json:"name,omitempty"`
	Strict bool            `json:"strict,omitempty"`
	Schema json.RawMessage `json:"schema"`
}

// noParameters is the schema of a function that takes none: its
// arguments are the empty object.
const noParameters = `{"type":"object","properties":{},"additionalProperties":false}`

func parametersOf(d rt.ToolDefinition) json.RawMessage {
	if strings.TrimSpace(d.ParametersJSON) == "" {
		return json.RawMessage(noParameters)
	}
	return json.RawMessage(d.ParametersJSON)
}

func oaTools(defs []rt.ToolDefinition) []oaTool {
	out := make([]oaTool, len(defs))
	for n, d := range defs {
		out[n] = oaTool{Type: "function", Function: oaFunction{
			Name: d.Name, Description: d.Description, Parameters: parametersOf(d), Strict: d.Strict,
		}}
	}
	return out
}

func invalidf(format string, args ...any) error {
	return &rt.InvalidInputError{Msg: fmt.Sprintf(format, args...)}
}

// ---- planning a request ----

// planTools writes the request's tools, tool choice and response format
// into body the way this adapter serves each mode, and returns the shaper
// that turns the runtime's stream into the answer the mode promises. A
// request with neither is left exactly as it was.
func (i *instance) planTools(ctx context.Context, req rt.CompletionRequest, body *oaChatRequest) (*toolShaper, error) {
	tools := req.Tools
	if tools != nil && len(tools.Definitions) == 0 {
		if tools.Forced() {
			return nil, invalidf("tool_choice asks for a call but the request has no tools")
		}
		tools = nil
	}
	format := req.ResponseFormat
	if format != nil && format.Kind == rt.ResponseFormatText {
		format = nil
	}
	// The gateway refuses the two together (the runtime does too, and a
	// forced choice already uses the schema); a request that reaches the
	// node with both is refused the same way, not served half.
	if tools != nil && format != nil {
		return nil, invalidf("tools cannot be combined with response_format")
	}
	if err := checkToolHistory(req.Messages); err != nil {
		return nil, err
	}
	if tools == nil {
		if format != nil {
			rf, err := responseFormat(format)
			if err != nil {
				return nil, err
			}
			body.ResponseFormat = rf
		}
		if usesToolMessages(req.Messages) && !i.toolSupport(ctx).rendersToolCalls() {
			// Earlier calls in the conversation, no definitions, and a
			// template that cannot render a call: the conversation as prose.
			body.Messages = flattenToolMessages(req.Messages, flatProse)
		}
		return &toolShaper{mode: shapePlain}, nil
	}

	defined := make(map[string]bool, len(tools.Definitions))
	for _, d := range tools.Definitions {
		if p := strings.TrimSpace(d.ParametersJSON); p != "" && !json.Valid([]byte(p)) {
			return nil, invalidf("the parameters of function %q are not valid JSON", d.Name)
		}
		defined[d.Name] = true
	}

	switch tools.Choice {
	case rt.ToolChoiceNone:
		sup := i.toolSupport(ctx)
		if !sup.hasOpener {
			// No known call-opening token to forbid, so nothing the model
			// could call is put in front of it: the definitions are left
			// out and the earlier calls of the conversation are prose.
			body.Messages = flattenToolMessages(req.Messages, flatProse)
			return &toolShaper{mode: shapeNone}, nil
		}
		// The definitions are not handed to the runtime as `tools`: its
		// template would then tell the model how to write a call, and
		// with the opener forbidden a model that sets out to call writes
		// one some other way or writes nothing (see noneInstructions for
		// what was measured). They are system text instead, which says
		// they cannot be called here. The earlier calls of the
		// conversation go to the template as they are when it renders
		// them without `tools`.
		msgs := body.Messages
		if usesToolMessages(req.Messages) && !sup.rendersToolCalls() {
			msgs = flattenToolMessages(req.Messages, flatProse)
		}
		body.Messages = withSystem(msgs, noneInstructions(tools.Definitions))
		body.LogitBias = [][2]any{{sup.openerID, false}}
		if sup.hasCloser {
			body.LogitBias = append(body.LogitBias, [2]any{sup.closerID, false})
		}
		return &toolShaper{mode: shapeNone, scrub: newMarkupFilter(sup.opener, sup.closer)}, nil

	case rt.ToolChoiceRequired, rt.ToolChoiceNamed:
		named := ""
		if tools.Choice == rt.ToolChoiceNamed {
			if named = tools.Name; !defined[named] {
				return nil, invalidf("tool_choice names function %q, which the request does not define", named)
			}
		}
		one := named != "" || !tools.Parallel
		schema, funcs, defKeys, err := buildForcedSchema(tools.Definitions, named, one)
		if err != nil {
			return nil, err
		}
		body.ResponseFormat = &oaResponseFormat{Type: "json_schema", JSONSchema: &oaJSONSchema{
			Name: "tool_calls", Strict: true, Schema: schema,
		}}
		msgs := body.Messages
		if usesToolMessages(req.Messages) && !i.toolSupport(ctx).rendersToolCalls() {
			msgs = flattenToolMessages(req.Messages, flatJSON)
		}
		body.Messages = withSystem(msgs, forcedInstructions(tools.Definitions, named, one))
		return &toolShaper{mode: shapeForced, named: named, one: one, defined: defined, newID: newToolCallID,
			schemaFuncs: funcs, schemaDefs: defKeys}, nil

	default: // AUTO; an unset choice with definitions is AUTO too
		body.Tools = oaTools(tools.Definitions)
		if !tools.Parallel {
			no := false
			body.ParallelToolCalls = &no
		}
		return &toolShaper{mode: shapeAuto, one: !tools.Parallel}, nil
	}
}

func responseFormat(f *rt.ResponseFormat) (*oaResponseFormat, error) {
	switch f.Kind {
	case rt.ResponseFormatJSONObject:
		return &oaResponseFormat{Type: "json_object"}, nil
	case rt.ResponseFormatJSONSchema:
		schema := strings.TrimSpace(f.SchemaJSON)
		if schema == "" {
			schema = "{}"
		}
		if !json.Valid([]byte(schema)) {
			return nil, invalidf("response_format.json_schema.schema is not valid JSON")
		}
		return &oaResponseFormat{Type: "json_schema", JSONSchema: &oaJSONSchema{
			Name: f.Name, Strict: f.Strict, Schema: json.RawMessage(schema),
		}}, nil
	}
	return nil, invalidf("unknown response format")
}

// checkToolHistory refuses a conversation the runtime cannot render: the
// template reads an earlier call's arguments as a JSON object, and
// llama-server answers anything else with a 500 that names neither the
// message nor the caller's mistake. "" is the empty object.
func checkToolHistory(msgs []rt.Message) error {
	for n, m := range msgs {
		for c, call := range m.ToolCalls {
			if _, err := argumentsObject(call.ArgumentsJSON); err != nil {
				return invalidf("messages[%d].tool_calls[%d].function.arguments must be a JSON object", n, c)
			}
		}
	}
	return nil
}

// argumentsObject is a call's arguments as a JSON object ("" = {}).
func argumentsObject(args string) (json.RawMessage, error) {
	args = strings.TrimSpace(args)
	if args == "" {
		return json.RawMessage("{}"), nil
	}
	if !strings.HasPrefix(args, "{") || !json.Valid([]byte(args)) {
		return nil, errors.New("not a JSON object")
	}
	return json.RawMessage(args), nil
}

func usesToolMessages(msgs []rt.Message) bool {
	for _, m := range msgs {
		if len(m.ToolCalls) > 0 || m.Role == "tool" {
			return true
		}
	}
	return false
}

// withSystem adds text as system instructions: appended to the
// conversation's own system message when it opens with one (templates
// take one system message, first), else as a new first message.
func withSystem(msgs []oaMessage, text string) []oaMessage {
	if len(msgs) > 0 && msgs[0].Role == "system" {
		if own, ok := msgs[0].Content.(string); ok {
			out := append([]oaMessage(nil), msgs...)
			out[0].Content = strings.TrimRight(own, "\n") + "\n\n" + text
			return out
		}
	}
	return append([]oaMessage{{Role: "system", Content: text}}, msgs...)
}

// flatStyle is how flattenToolMessages writes an earlier call.
type flatStyle int

const (
	// flatJSON writes a call the way a forced answer is written, so the
	// model sees its earlier answers in the form it is asked for again.
	flatJSON flatStyle = iota
	// flatProse writes it as a sentence: nothing that reads as markup to
	// imitate, for a request whose answer must contain no call.
	flatProse
)

// flattenToolMessages rewrites a conversation without tool-call messages,
// for a request that goes to the runtime with no `tools` on a template
// that cannot render them: an assistant message's calls become its text,
// and a tool result becomes a user message naming the function it came
// from. Results next to each other, and a user message that follows them,
// are joined into one message, since some templates require the roles to
// alternate.
func flattenToolMessages(msgs []rt.Message, style flatStyle) []oaMessage {
	names := map[string]string{} // call id -> function name
	var flat []rt.Message
	for _, m := range msgs {
		switch {
		case len(m.ToolCalls) > 0:
			for _, c := range m.ToolCalls {
				names[c.ID] = c.Name
			}
			text := flatCalls(m.ToolCalls, style)
			if m.Content != "" {
				text = m.Content + "\n" + text
			}
			flat = append(flat, rt.Message{Role: m.Role, Content: text})
		case m.Role == "tool":
			text := "Result of the function call"
			if name := names[m.ToolCallID]; name != "" {
				text = "Result of the call to " + name
			}
			text += ":\n" + m.Content
			if n := len(flat); n > 0 && flat[n-1].Role == "user" && flat[n-1].ToolCallID != "" {
				flat[n-1].Content += "\n\n" + text
				continue
			}
			// ToolCallID marks the message as one made here (it is not
			// sent: oaMessages is given the copy below).
			flat = append(flat, rt.Message{Role: "user", Content: text, ToolCallID: "flattened"})
		case m.Role == "user" && len(m.Parts) == 0 && len(flat) > 0 && flat[len(flat)-1].ToolCallID != "":
			flat[len(flat)-1].Content += "\n\n" + m.Content
		default:
			flat = append(flat, m)
		}
	}
	for n := range flat {
		flat[n].ToolCallID = ""
	}
	return oaMessages(flat)
}

func flatCalls(calls []rt.ToolCall, style flatStyle) string {
	if style == flatProse {
		var b strings.Builder
		for n, c := range calls {
			if n > 0 {
				b.WriteByte('\n')
			}
			args, _ := argumentsObject(c.ArgumentsJSON)
			fmt.Fprintf(&b, "I called the function %s with the arguments %s.", c.Name, args)
		}
		return b.String()
	}
	type call struct {
		Name      string          `json:"name"`
		Arguments json.RawMessage `json:"arguments"`
	}
	out := struct {
		ToolCalls []call `json:"tool_calls"`
	}{}
	for _, c := range calls {
		args, _ := argumentsObject(c.ArgumentsJSON)
		out.ToolCalls = append(out.ToolCalls, call{Name: c.Name, Arguments: args})
	}
	return string(marshalPlain(out))
}

// marshalPlain is json.Marshal without HTML escaping: the text goes into
// a prompt, where "\u003c" for "<" is only noise.
func marshalPlain(v any) []byte {
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(v); err != nil {
		return []byte("null")
	}
	return bytes.TrimRight(buf.Bytes(), "\n")
}

// ---- tool_choice "none" ----

// noneInstructions is the system text of tool_choice "none": the
// request's functions, as context the model cannot act on.
//
// Before, the definitions went to the runtime as `tools` with
// `tool_choice: "none"` and only the opener was forbidden. The template
// then still told the model how to call, and a model that set out to
// call did one of these instead (llamacpp-b13368-1, 2026-12-31, eight
// conversations, reasoning off, temperature 0 and sampled seeds):
//
//	qwen2.5-1.5b   33 of 64 answers bad: 19 empty, 14 the call as bare
//	               JSON, 8 of those followed by a literal </tool_call>.
//	qwen4-35b-a3b  9 of 32 bad: tool markup of its own invention
//	               (<function_calls><invoke …>), a spelled-out
//	               <tool_call>, a stray </think>, "[]", and "[System:
//	               Empty message content sanitised to satisfy protocol]".
//
// With the definitions as this text and no `tools`, the same requests:
// 63 of 64 clean on qwen2.5-1.5b and 32 of 32 on qwen4 (the answers say
// in words that a function would be needed, or answer from the results
// already in the conversation). Forbidding the closer as well changes
// nothing on its own; it stays as the cheap half of the guard.
func noneInstructions(defs []rt.ToolDefinition) string {
	fns := make([]oaFunction, len(defs))
	for n, d := range defs {
		fns[n] = oaFunction{Name: d.Name, Description: d.Description, Parameters: parametersOf(d)}
	}
	return "Functions that exist in this conversation (you cannot call them in this reply; answer in plain text):\n" + string(marshalPlain(fns))
}

// markupFilter takes the tool markers of a template family out of a
// streamed text. Forbidding a marker's token stops the model writing it
// as that token; a model can still spell it with ordinary ones
// ("<", "tool", "_call", ">"), and under "none" the answer is promised
// to hold no tool markup. Text that could be the start of a marker is
// held back until the next piece settles it.
type markupFilter struct {
	markers []string
	held    string
}

// newMarkupFilter is nil when there is no marker to look for.
func newMarkupFilter(markers ...string) *markupFilter {
	f := &markupFilter{}
	for _, m := range markers {
		if m != "" {
			f.markers = append(f.markers, m)
		}
	}
	if len(f.markers) == 0 {
		return nil
	}
	return f
}

// write takes the next piece of the text and returns what can be relayed.
func (f *markupFilter) write(text string) string {
	if f == nil {
		return text
	}
	s := f.held + text
	// Taking one marker out can join the text around it into another.
	for again := true; again; {
		again = false
		for _, m := range f.markers {
			if strings.Contains(s, m) {
				s, again = strings.ReplaceAll(s, m, ""), true
			}
		}
	}
	hold := 0
	for _, m := range f.markers {
		for n := min(len(m)-1, len(s)); n > hold; n-- {
			if strings.HasSuffix(s, m[:n]) {
				hold = n
				break
			}
		}
	}
	f.held = s[len(s)-hold:]
	return s[:len(s)-hold]
}

// flush returns the text still held back when the answer ends: the start
// of a marker that never became one.
func (f *markupFilter) flush() string {
	if f == nil {
		return ""
	}
	held := f.held
	f.held = ""
	return held
}

// ---- forced choice as schema-constrained output ----

// forcedInstructions is the system text of a forced choice. All the
// request's functions are described, also under a named choice: the
// conversation may hold calls to the others.
func forcedInstructions(defs []rt.ToolDefinition, named string, one bool) string {
	var b strings.Builder
	switch {
	case named != "":
		fmt.Fprintf(&b, "You must respond by calling the function %s, exactly once.", named)
	case one:
		b.WriteString("You must respond by calling exactly one of these functions.")
	default:
		b.WriteString("You must respond by calling one or more of these functions.")
	}
	b.WriteString(` Answer only with JSON of the form {"tool_calls":[{"name":...,"arguments":{...}}]}.` + "\n\nFunctions:\n")
	fns := make([]oaFunction, len(defs))
	for n, d := range defs {
		fns[n] = oaFunction{Name: d.Name, Description: d.Description, Parameters: parametersOf(d)}
	}
	b.Write(marshalPlain(fns))
	return b.String()
}

// forcedSchema is the JSON schema a forced answer is held to:
//
//	{"tool_calls":[{"name": <one of the functions>, "arguments": <its parameters>}, …]}
//
// with at least one call, and at most one when one is set. Under a named
// choice only that function is in it. The bytes are a pure function of
// the definitions: properties are written in a fixed order ("name" before
// "arguments", which is the order the runtime's grammar then makes the
// model write them in, and the order forcedScanner reads a cut-off call).
//
// A parameters schema that uses "$ref" cannot be nested as it is: its
// references are JSON pointers from the root of its own document, which
// here is no longer the root. Such a schema is placed whole under the
// root's "$defs" as "tool<n>" and its local references are re-rooted
// there ("#/$defs/pt" becomes "#/$defs/tool0/$defs/pt", "#" becomes
// "#/$defs/tool0"); the runtime follows any pointer from the root.
func forcedSchema(defs []rt.ToolDefinition, named string, one bool) (json.RawMessage, error) {
	schema, _, _, err := buildForcedSchema(defs, named, one)
	return schema, err
}

// buildForcedSchema is forcedSchema, with the functions of the schema in
// the order of its anyOf and the "$defs" key of each ("" = inline).
func buildForcedSchema(defs []rt.ToolDefinition, named string, one bool) (schema json.RawMessage, funcs, defKeys []string, err error) {
	var items, hoisted []string
	for n, d := range defs {
		if named != "" && d.Name != named {
			continue
		}
		params := parametersOf(d)
		args := string(params)
		key := ""
		if bytes.Contains(params, []byte(`"$ref"`)) {
			key = "tool" + strconv.Itoa(n)
			moved, rerr := rerootRefs(params, "#/$defs/"+key)
			if rerr != nil {
				return nil, nil, nil, invalidf("the parameters of function %q are not valid JSON", d.Name)
			}
			hoisted = append(hoisted, strconv.Quote(key)+":"+string(moved))
			args = `{"$ref":"#/$defs/` + key + `"}`
		}
		funcs, defKeys = append(funcs, d.Name), append(defKeys, key)
		name, _ := json.Marshal(d.Name)
		items = append(items, `{"type":"object","properties":{"name":{"const":`+string(name)+`},"arguments":`+args+
			`},"required":["name","arguments"],"additionalProperties":false}`)
	}
	if len(items) == 0 {
		return nil, nil, nil, invalidf("no function to call")
	}
	var b strings.Builder
	b.WriteString(`{"type":"object","properties":{"tool_calls":{"type":"array","items":{"anyOf":[`)
	b.WriteString(strings.Join(items, ","))
	b.WriteString(`]},"minItems":1`)
	if one {
		b.WriteString(`,"maxItems":1`)
	}
	b.WriteString(`}},"required":["tool_calls"],"additionalProperties":false`)
	if len(hoisted) > 0 {
		b.WriteString(`,"$defs":{` + strings.Join(hoisted, ",") + `}`)
	}
	b.WriteString(`}`)
	return json.RawMessage(b.String()), funcs, defKeys, nil
}

// rerootRefs rewrites every local "$ref" of a schema ("#" or "#/…") to
// point below root instead. Values that are data, not schema (const,
// enum, default, examples), are left alone. The result is marshalled with
// sorted keys, which is the canonical form the gateway sends anyway.
func rerootRefs(schema json.RawMessage, root string) (json.RawMessage, error) {
	dec := json.NewDecoder(bytes.NewReader(schema))
	dec.UseNumber()
	var v any
	if err := dec.Decode(&v); err != nil {
		return nil, err
	}
	var walk func(v any)
	walk = func(v any) {
		switch t := v.(type) {
		case map[string]any:
			for k, child := range t {
				switch k {
				case "$ref":
					if ref, ok := child.(string); ok && strings.HasPrefix(ref, "#") {
						t[k] = root + ref[1:]
					}
				case "const", "enum", "default", "examples":
				default:
					walk(child)
				}
			}
		case []any:
			for _, child := range t {
				walk(child)
			}
		}
	}
	walk(v)
	return marshalPlain(v), nil
}

// forcedCall is one call read out of a forced answer.
type forcedCall struct {
	name string
	args string
}

// forcedScanner reads a forced answer as it streams:
//
//	{"tool_calls":[{"name":"f","arguments":{…}},{…}]}
//
// It follows the JSON structure a byte at a time and hands over each
// element of the array the moment its closing brace arrives, so a call is
// relayed as soon as the model has finished writing it.
type forcedScanner struct {
	depth  int
	inStr  bool
	esc    bool
	inElem bool
	elem   []byte // the element being read, from its opening brace
	done   bool   // the root object closed
	extra  bool   // something other than whitespace followed it
}

// write takes the next piece of the answer and returns the calls it
// completed.
func (s *forcedScanner) write(text string) ([]forcedCall, error) {
	var out []forcedCall
	for n := 0; n < len(text); n++ {
		b := text[n]
		if s.done {
			if b != ' ' && b != '\n' && b != '\t' && b != '\r' {
				s.extra = true
			}
			continue
		}
		if s.inElem {
			s.elem = append(s.elem, b)
		}
		if s.inStr {
			switch {
			case s.esc:
				s.esc = false
			case b == '\\':
				s.esc = true
			case b == '"':
				s.inStr = false
			}
			continue
		}
		switch b {
		case '"':
			s.inStr = true
		case '{', '[':
			s.depth++
			// Root object 1, its array 2, a call 3.
			if s.depth == 3 && b == '{' && !s.inElem {
				s.inElem, s.elem = true, append(s.elem[:0], b)
			}
		case '}', ']':
			s.depth--
			if s.inElem && s.depth == 2 {
				call, err := parseForcedCall(s.elem)
				if err != nil {
					return out, err
				}
				out = append(out, call)
				s.inElem, s.elem = false, s.elem[:0]
			}
			if s.depth == 0 {
				s.done = true
			}
			if s.depth < 0 {
				return out, errors.New("the answer is not the JSON it was held to")
			}
		}
	}
	return out, nil
}

func parseForcedCall(raw []byte) (forcedCall, error) {
	var el struct {
		Name      string          `json:"name"`
		Arguments json.RawMessage `json:"arguments"`
	}
	if err := json.Unmarshal(raw, &el); err != nil || el.Name == "" || len(el.Arguments) == 0 {
		return forcedCall{}, errors.New("the answer holds a call that is not {name, arguments}")
	}
	return forcedCall{name: el.Name, args: string(bytes.TrimSpace(el.Arguments))}, nil
}

// forcedPrefix is the start of a call up to its arguments: what must have
// arrived for a cut-off call to be worth relaying.
var forcedPrefix = regexp.MustCompile(`(?s)^\{\s*"name"\s*:\s*("(?:[^"\\]|\\.)*")\s*,\s*"arguments"\s*:\s*(.*)$`)

// partial is the call an answer was cut off inside: its name and as much
// of its arguments as arrived. ok is false when the cut came before the
// name was complete, and there is then nothing to relay.
func (s *forcedScanner) partial() (forcedCall, bool) {
	if !s.inElem {
		return forcedCall{}, false
	}
	m := forcedPrefix.FindSubmatch(s.elem)
	if m == nil {
		return forcedCall{}, false
	}
	var name string
	if json.Unmarshal(m[1], &name) != nil || name == "" {
		return forcedCall{}, false
	}
	return forcedCall{name: name, args: string(m[2])}, true
}

// ---- shaping the stream ----

type shapeMode int

const (
	shapePlain  shapeMode = iota // no tools: what the runtime sends is the answer
	shapeAuto                    // the runtime's own calls, relayed
	shapeNone                    // any call is a broken promise
	shapeForced                  // the text is the calls, as JSON
)

// toolShaper turns the runtime's stream into the answer the request's
// mode promises. One per request; parseSSE drives it.
type toolShaper struct {
	mode    shapeMode
	named   string          // forced: the one function that may be called
	one     bool            // at most one call
	defined map[string]bool // forced: the request's functions
	newID   func() string   // forced: the id of a call
	scrub   *markupFilter   // none: takes the family's markers out of the text

	scan  forcedScanner
	calls int          // calls begun so far
	seen  map[int]bool // auto: the runtime's call indexes
	first int          // auto: the index of the first call
	// forced: the functions in the schema, in the order of its anyOf, and
	// the "$defs" key of each ("" when its parameters are inline); to
	// point a schema error back at what the caller wrote.
	schemaFuncs []string
	schemaDefs  []string
}

// content takes a content delta and returns the text to relay with the
// calls it completed. Under a forced choice the text is the calls and
// nothing of it is relayed as text; under "none" the family's tool
// markers are taken out of it.
func (s *toolShaper) content(text string) (string, []rt.ToolCallDelta, error) {
	if s != nil && s.mode == shapeNone {
		return s.scrub.write(text), nil, nil
	}
	if s == nil || s.mode != shapeForced || text == "" {
		return text, nil, nil
	}
	done, err := s.scan.write(text)
	var out []rt.ToolCallDelta
	for _, c := range done {
		d, cerr := s.forcedDelta(c)
		if cerr != nil {
			return "", out, cerr
		}
		out = append(out, d)
	}
	return "", out, err
}

// forcedDelta is a forced call as the one delta that carries all of it.
func (s *toolShaper) forcedDelta(c forcedCall) (rt.ToolCallDelta, error) {
	switch {
	case s.named != "" && c.name != s.named:
		return rt.ToolCallDelta{}, fmt.Errorf("the model called %q where the request names %q", c.name, s.named)
	case !s.defined[c.name]:
		return rt.ToolCallDelta{}, fmt.Errorf("the model called %q, which the request does not define", c.name)
	case s.one && s.calls > 0:
		return rt.ToolCallDelta{}, errors.New("the model made more than one call where the request allows one")
	}
	d := rt.ToolCallDelta{Index: s.calls, ID: s.newID(), Name: c.name, ArgumentsDelta: c.args}
	s.calls++
	return d, nil
}

// native takes the runtime's own call deltas.
func (s *toolShaper) native(calls []oaToolCallDelta) ([]rt.ToolCallDelta, error) {
	if len(calls) == 0 {
		return nil, nil
	}
	if s == nil || s.mode != shapeAuto {
		// NONE promised no call; a forced answer is held to JSON text and
		// a request without tools cannot have any. The runtime parsed one
		// out of the model's text all the same.
		return nil, errors.New("the runtime returned a tool call the request does not allow")
	}
	out := make([]rt.ToolCallDelta, 0, len(calls))
	for _, c := range calls {
		if !s.seen[c.Index] {
			if s.seen == nil {
				s.seen = map[int]bool{}
			}
			s.seen[c.Index] = true
			if s.calls == 0 {
				s.first = c.Index
			}
			s.calls++
		}
		// At most one call was asked for (parallel = false). The runtime
		// is told so (`parallel_tool_calls: false`), but not every
		// template holds the model to it: qwen2.5-1.5b made two
		// (llamacpp-b13368-1, 2026-12-31). The first call is the answer
		// and the pieces of any later one are left out, which is what the
		// caller asked for; the tokens they took are still counted.
		if s.one && c.Index != s.first {
			continue
		}
		out = append(out, rt.ToolCallDelta{Index: c.Index, ID: c.ID, Name: c.Function.Name, ArgumentsDelta: c.Function.Arguments})
	}
	return out, nil
}

// tail is the text the shaper still holds when the stream ends (under
// "none": the start of a marker that never became one). It is asked for
// once, before finish.
func (s *toolShaper) tail() string {
	if s == nil || s.mode != shapeNone {
		return ""
	}
	return s.scrub.flush()
}

// finish takes the runtime's finish reason and returns the answer's, with
// the call the answer was cut off inside, if there is one to relay.
func (s *toolShaper) finish(reason string) ([]rt.ToolCallDelta, string, error) {
	if s == nil || reason == "cancelled" {
		return nil, reason, nil
	}
	switch s.mode {
	case shapeForced:
		if reason == "length" {
			// Cut off, as any answer can be: before the first call began
			// (the model reasoned its tokens away), between calls, or
			// inside one, whose name and partial arguments are relayed
			// the way the runtime relays a native call it was cut off in.
			if c, ok := s.scan.partial(); ok {
				if d, err := s.forcedDelta(c); err == nil {
					return []rt.ToolCallDelta{d}, reason, nil
				}
			}
			return nil, reason, nil
		}
		if !s.scan.done || s.scan.extra || s.calls == 0 {
			return nil, "", errors.New("the model's answer was not the tool call the request requires")
		}
		return nil, rt.FinishToolCalls, nil
	case shapeAuto:
		switch {
		case reason == "length":
		case s.calls > 0:
			reason = rt.FinishToolCalls
		case reason == rt.FinishToolCalls:
			reason = "stop"
		}
	case shapeNone, shapePlain:
		if reason == rt.FinishToolCalls {
			return nil, "", errors.New("the runtime ended the answer in a tool call the request does not allow")
		}
	}
	return nil, reason, nil
}

// newToolCallID is the id of a call this adapter made out of a forced
// answer: 32 random letters and digits, the shape of the runtime's own.
// Ids are opaque and differ between nodes and between runs; nothing
// compares them.
func newToolCallID() string {
	const alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
	buf := make([]byte, 32)
	_, _ = rand.Read(buf)
	for n, b := range buf {
		buf[n] = alphabet[int(b)%len(alphabet)]
	}
	return string(buf)
}

// ---- what the loaded model's template can do ----

// toolFamilies are the markers of a tool call, per chat-template family:
// the token that opens one and, where the family has one, the token that
// closes it. A model belongs to the family whose opener its template
// contains. Forbidding the tokens is how tool_choice "none" is kept, so
// an entry is only as good as its check against a real model of the
// family:
//
//	<tool_call> </tool_call>   Hermes-style templates: Qwen 2.5, 3, 3.6,
//	               4. Checked on qwen4-35b-a3b, qwen3.6-35b-a3b and
//	               qwen2.5-1.5b (llamacpp-b13368-1).
//	[TOOL_CALLS]   Mistral; a call ends with the message. Listed from the
//	               template; not yet checked on a model (the
//	               certification suite does, models#14).
var toolFamilies = []struct{ opener, closer string }{
	{"<tool_call>", "</tool_call>"},
	{"[TOOL_CALLS]", ""},
}

// toolSupport is what was learned about the loaded model's template: for
// tool calls, and for reasoning effort.
type toolSupport struct {
	// caps: /props reported the template's capabilities; toolCalls is
	// then whether it renders an assistant message's tool calls.
	caps      bool
	toolCalls bool
	// opener is the family's call-opening token and openerID its id in
	// this model's vocabulary; hasOpener is false when the template has
	// no known opener or it is not a single token.
	opener    string
	openerID  int
	hasOpener bool
	// closer is the family's call-closing token ("" when it has none) and
	// closerID its id; hasCloser is false when it is not a single token.
	closer    string
	closerID  int
	hasCloser bool
	// effortLevels is the reasoning levels the template says it takes
	// (chat_template_caps.reasoning_effort_levels; empty when it says
	// nothing), and thinkingSwitch whether the template reads
	// enable_thinking. Both steer templateKwargs.
	effortLevels   []string
	thinkingSwitch bool
}

// rendersToolCalls reports whether tool-call messages can be sent to the
// runtime as they are when the request carries no `tools`.
func (t toolSupport) rendersToolCalls() bool { return t.caps && t.toolCalls }

// chat reports a model that generates text from messages.
func (i *instance) chat() bool {
	return !i.spec.Embeddings && !i.spec.Decision && i.spec.Speech == nil && i.spec.Image == nil
}

// ServesTools implements rt.ToolServer: a chat model whose template
// renders tool calls and has a call-opening token this adapter can
// forbid, so that every tool_choice's promise can be kept, "none"
// included. Anything else is not offered to the mesh. (The local API
// still serves such a model, with the fallbacks of planTools.)
func (i *instance) ServesTools() bool {
	if !i.chat() {
		return false
	}
	i.toolMu.Lock()
	defer i.toolMu.Unlock()
	return i.toolProbed && i.tool.hasOpener && i.tool.rendersToolCalls()
}

// toolSupport is the loaded model's tool support, asked of the runtime
// once and kept for the life of the instance (the vocabulary and the
// template belong to the model). A runtime that could not be reached is
// asked again next time.
func (i *instance) toolSupport(ctx context.Context) toolSupport {
	i.toolMu.Lock()
	defer i.toolMu.Unlock()
	if i.toolProbed {
		return i.tool
	}
	sup, err := probeToolSupport(ctx, i.client, i.baseURL)
	if err != nil {
		slog.Default().Warn("llama-server tool support not readable; will ask again", "model", i.spec.ID, "err", err)
		return toolSupport{}
	}
	i.tool, i.toolProbed = sup, true
	return sup
}

// probeToolSupport reads the model's chat template and its capabilities
// from GET /props and looks the family's call-opening token up through
// POST /tokenize. An error means the runtime did not answer; a runtime
// that answers without a template, or with one that has no known opener,
// is a result.
func probeToolSupport(ctx context.Context, client *http.Client, baseURL string) (toolSupport, error) {
	ctx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	var props struct {
		ChatTemplate string `json:"chat_template"`
		Caps         *struct {
			ToolCalls    bool     `json:"supports_tool_calls"`
			EffortLevels []string `json:"reasoning_effort_levels"`
		} `json:"chat_template_caps"`
	}
	status, err := getStatusJSON(ctx, client, baseURL+"/props", &props)
	if err != nil {
		return toolSupport{}, err
	}
	var sup toolSupport
	if status != http.StatusOK {
		return sup, nil
	}
	if props.Caps != nil {
		sup.caps, sup.toolCalls = true, props.Caps.ToolCalls
		sup.effortLevels = props.Caps.EffortLevels
	}
	sup.thinkingSwitch = strings.Contains(props.ChatTemplate, "enable_thinking")
	for _, family := range toolFamilies {
		if !strings.Contains(props.ChatTemplate, family.opener) {
			continue
		}
		id, ok, terr := tokenID(ctx, client, baseURL, family.opener)
		if terr != nil {
			return toolSupport{}, terr
		}
		if !ok {
			break
		}
		sup.opener, sup.openerID, sup.hasOpener = family.opener, id, true
		if sup.closer = family.closer; sup.closer != "" {
			if sup.closerID, sup.hasCloser, terr = tokenID(ctx, client, baseURL, sup.closer); terr != nil {
				return toolSupport{}, terr
			}
		}
		break
	}
	return sup, nil
}

// tokenID is the id of text when the model's vocabulary has it as one
// (special) token; ok is false when it does not.
func tokenID(ctx context.Context, client *http.Client, baseURL, text string) (id int, ok bool, err error) {
	body, _ := json.Marshal(map[string]any{"content": text, "parse_special": true})
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, baseURL+"/tokenize", bytes.NewReader(body))
	if err != nil {
		return 0, false, err
	}
	req.Header.Set("Content-Type", "application/json")
	markReplayable(req)
	resp, err := client.Do(req)
	if err != nil {
		return 0, false, err
	}
	defer resp.Body.Close()
	var out struct {
		Tokens []json.RawMessage `json:"tokens"`
	}
	if resp.StatusCode != http.StatusOK || json.NewDecoder(io.LimitReader(resp.Body, 1<<20)).Decode(&out) != nil || len(out.Tokens) != 1 {
		return 0, false, nil
	}
	// A token is its id, or {"id":…,"piece":…} when pieces were asked for.
	if json.Unmarshal(out.Tokens[0], &id) == nil {
		return id, true, nil
	}
	var withPiece struct {
		ID *int `json:"id"`
	}
	if json.Unmarshal(out.Tokens[0], &withPiece) == nil && withPiece.ID != nil {
		return *withPiece.ID, true, nil
	}
	return 0, false, nil
}

// getStatusJSON is a GET whose non-200 answer is a result, not an error:
// the body is decoded into `into` only on 200.
func getStatusJSON(ctx context.Context, client *http.Client, url string, into any) (status int, err error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return 0, err
	}
	resp, err := client.Do(req)
	if err != nil {
		return 0, err
	}
	defer resp.Body.Close()
	if resp.StatusCode == http.StatusOK {
		if derr := json.NewDecoder(io.LimitReader(resp.Body, 8<<20)).Decode(into); derr != nil {
			return 0, derr
		}
	}
	return resp.StatusCode, nil
}

// chatInputError turns llama-server refusing a chat request for what the
// request says into an *rt.InvalidInputError: a schema it cannot compile
// (a remote $ref, an unknown type). It fails the same way on every node
// and is the caller's to fix (proto design note 2026-12-31; the gateway
// answers 400 for a node error that starts "JSON schema error").
//
// The runtime's own wording depends on the template's code path: a 500
// "JSON schema error at #: …" for one model, a 400 "Unable to generate
// parser for this template. Automatic parser generation failed: JSON
// schema error at #: …" for another (qwen4 and qwen2.5 on
// llamacpp-b13368-1). The node's message always starts at "JSON schema
// error", and a location inside the schema a forced choice was wrapped
// in is given as the caller wrote it (schemaErrorMessage). Anything else
// is returned as it came.
func chatInputError(err error, shaper *toolShaper) error {
	var se *statusError
	if !errors.As(err, &se) {
		return err
	}
	if msg, ok := schemaErrorMessage(runtimeErrorMessage([]byte(se.body)), shaper); ok {
		return &rt.InvalidInputError{Msg: msg}
	}
	return err
}

// schemaErrorPrefix opens llama-server's message for a JSON schema it
// cannot turn into a grammar.
const schemaErrorPrefix = "JSON schema error"

// forcedArgsPath and forcedDefsPath are where forcedSchema puts a
// function's parameters: inline under the n-th alternative, or under the
// root's "$defs".
var (
	forcedArgsPath = regexp.MustCompile(`#/properties/tool_calls/items/anyOf/(\d+)/properties/arguments`)
	forcedDefsPath = regexp.MustCompile(`#/\$defs/(tool\d+)`)
)

// schemaErrorMessage is the runtime's schema error from "JSON schema
// error" on; ok is false for any other message. Under a forced choice
// the schema was this adapter's wrapper around the caller's parameters:
// a pointer into the wrapper becomes a pointer into the function's own
// parameters, with the function named.
func schemaErrorMessage(msg string, shaper *toolShaper) (string, bool) {
	at := strings.Index(msg, schemaErrorPrefix)
	if at < 0 {
		return "", false
	}
	msg = msg[at:]
	if shaper == nil || shaper.mode != shapeForced {
		return msg, true
	}
	fn := ""
	if m := forcedArgsPath.FindStringSubmatch(msg); m != nil {
		if n, err := strconv.Atoi(m[1]); err == nil && n < len(shaper.schemaFuncs) {
			fn = shaper.schemaFuncs[n]
		}
		msg = strings.Replace(msg, m[0], "#", 1)
	} else if m := forcedDefsPath.FindStringSubmatch(msg); m != nil {
		for n, key := range shaper.schemaDefs {
			if key == m[1] {
				fn = shaper.schemaFuncs[n]
			}
		}
		msg = strings.Replace(msg, m[0], "#", 1)
	}
	if fn != "" {
		msg += " (in the parameters of function " + strconv.Quote(fn) + ")"
	}
	return msg, true
}
