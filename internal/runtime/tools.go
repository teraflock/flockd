package runtime

// Tool calling and structured output (proto design note
// 2026-12-31-tool-calling-structured-output). The types mirror the wire
// messages; the promises each ToolChoice makes about the answer are the
// node's to keep, whatever the runtime does by itself:
//
//	ToolChoiceAuto      text, calls, or both
//	ToolChoiceNone      no calls and no tool markup in the text
//	ToolChoiceRequired  at least one well-formed call
//	ToolChoiceNamed     exactly one call, to Tools.Name
//	Parallel = false    at most one call
//
// An Instance that cannot keep the promise for a request ends the stream
// with an error; it never returns an answer that breaks the mode.

// ToolDefinition is one function the model may call.
type ToolDefinition struct {
	Name        string // ^[A-Za-z0-9_-]{1,64}$, unique in the request
	Description string
	// ParametersJSON is the parameters as JSON Schema ("" = the function
	// takes no parameters).
	ParametersJSON string
	// Strict is OpenAI's `strict`: the arguments must match the schema.
	Strict bool
}

// ToolChoice says whether and what the model must call. It mirrors
// typesv1.ToolChoiceMode value for value.
type ToolChoice int

const (
	ToolChoiceUnspecified ToolChoice = iota // no tools in the request
	ToolChoiceAuto                          // the model decides
	ToolChoiceNone                          // definitions are context only
	ToolChoiceRequired                      // at least one call
	ToolChoiceNamed                         // exactly the function in Name
)

// Tools is everything a chat request says about tools.
type Tools struct {
	Definitions []ToolDefinition
	Choice      ToolChoice
	Name        string // with ToolChoiceNamed
	// Parallel false = at most one call per answer.
	Parallel bool
}

// Forced reports a choice that must end in a call.
func (t *Tools) Forced() bool {
	return t != nil && (t.Choice == ToolChoiceRequired || t.Choice == ToolChoiceNamed)
}

// ToolCall is one whole call, in an assistant message of the conversation
// the caller sends back.
type ToolCall struct {
	ID            string
	Name          string
	ArgumentsJSON string // as the model wrote it
}

// ToolCallDelta is a piece of a call in an answer. The first delta for an
// Index carries ID and Name; the arguments arrive in one or more
// fragments that concatenate to the call's arguments.
type ToolCallDelta struct {
	Index          int
	ID             string
	Name           string
	ArgumentsDelta string
}

// ResponseFormatKind is the kind of structured output asked for.
type ResponseFormatKind int

const (
	ResponseFormatText       ResponseFormatKind = iota // unconstrained
	ResponseFormatJSONObject                           // the text is one JSON value
	ResponseFormatJSONSchema                           // the text matches SchemaJSON
)

// ResponseFormat constrains the answer's text (never its reasoning).
type ResponseFormat struct {
	Kind       ResponseFormatKind
	Name       string // json_schema.name
	SchemaJSON string // with ResponseFormatJSONSchema
	Strict     bool
}

// FinishToolCalls is the Chunk.FinishReason of an answer that ended in one
// or more calls. An answer cut off inside a call ends with "length".
const FinishToolCalls = "tool_calls"

// WantsTools reports whether the request uses tool calling or structured
// output: what only an instance that ServesTools may be sent by the mesh.
func (r *CompletionRequest) WantsTools() bool {
	if r.Tools != nil && (len(r.Tools.Definitions) > 0 || r.Tools.Choice != ToolChoiceUnspecified) {
		return true
	}
	if r.ResponseFormat != nil && r.ResponseFormat.Kind != ResponseFormatText {
		return true
	}
	for _, m := range r.Messages {
		if len(m.ToolCalls) > 0 || m.ToolCallID != "" {
			return true
		}
	}
	return false
}

// ToolServer is implemented by an Instance that serves tool calling and
// structured output and keeps every ToolChoice's promise. An instance that
// does not implement it serves neither.
type ToolServer interface {
	ServesTools() bool
}

// ServesTools reports whether inst serves tool calling and structured
// output (typesv1.ModelState.tools).
func ServesTools(inst Instance) bool {
	ts, ok := inst.(ToolServer)
	return ok && ts.ServesTools()
}

// ToolCallAssembler puts the deltas of an answer back together, for
// callers that want whole calls (the local API's non-streamed response).
type ToolCallAssembler struct {
	calls []ToolCall
	at    map[int]int // delta index -> position in calls
}

// Add takes the deltas of one chunk.
func (a *ToolCallAssembler) Add(deltas []ToolCallDelta) {
	for _, d := range deltas {
		pos, ok := a.at[d.Index]
		if !ok {
			if a.at == nil {
				a.at = map[int]int{}
			}
			pos = len(a.calls)
			a.at[d.Index] = pos
			a.calls = append(a.calls, ToolCall{})
		}
		c := &a.calls[pos]
		if d.ID != "" {
			c.ID = d.ID
		}
		if d.Name != "" {
			c.Name = d.Name
		}
		c.ArgumentsJSON += d.ArgumentsDelta
	}
}

// Calls is the calls so far, in the order their first deltas arrived.
func (a *ToolCallAssembler) Calls() []ToolCall { return a.calls }
