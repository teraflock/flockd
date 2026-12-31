package tunnel

import (
	tunnelv1 "github.com/teraflock/proto/gen/go/flock/tunnel/v1"
	typesv1 "github.com/teraflock/proto/gen/go/flock/types/v1"

	rt "github.com/teraflock/flockd/internal/runtime"
)

// Tool calling and structured output on the tunnel (proto design note
// 2026-12-31-tool-calling-structured-output): DispatchRequest.tools and
// .response_format into the runtime request, the answer's calls back out
// as TokenChunk.tool_calls.

// ToolServer is implemented by an Engine that knows whether a loaded
// model serves tool calling and structured output. One that does not
// implement it is sent whatever arrives.
type ToolServer interface {
	ServesTools(model string) bool
}

// carriesTools reports whether a dispatch uses what only a model that
// reported ModelState.tools is sent: tools, a response format, or a
// conversation that holds tool calls or their results.
func carriesTools(d *tunnelv1.DispatchRequest) bool {
	if t := d.GetTools(); t != nil && (len(t.GetDefinitions()) > 0 || t.GetChoice() != typesv1.ToolChoiceMode_TOOL_CHOICE_MODE_UNSPECIFIED) {
		return true
	}
	if d.GetResponseFormat().GetKind() != typesv1.ResponseFormatKind_RESPONSE_FORMAT_KIND_UNSPECIFIED {
		return true
	}
	for _, m := range d.GetMessages() {
		if len(m.GetToolCalls()) > 0 || m.GetToolCallId() != "" {
			return true
		}
	}
	return false
}

func toolsFromProto(t *typesv1.ChatTools) *rt.Tools {
	if t == nil {
		return nil
	}
	out := &rt.Tools{Name: t.GetName(), Parallel: t.GetParallel()}
	switch t.GetChoice() {
	case typesv1.ToolChoiceMode_TOOL_CHOICE_MODE_AUTO:
		out.Choice = rt.ToolChoiceAuto
	case typesv1.ToolChoiceMode_TOOL_CHOICE_MODE_NONE:
		out.Choice = rt.ToolChoiceNone
	case typesv1.ToolChoiceMode_TOOL_CHOICE_MODE_REQUIRED:
		out.Choice = rt.ToolChoiceRequired
	case typesv1.ToolChoiceMode_TOOL_CHOICE_MODE_NAMED:
		out.Choice = rt.ToolChoiceNamed
	default:
		// Unset, or a mode from a newer control plane: the runtime adapter
		// serves definitions without a choice as AUTO.
		out.Choice = rt.ToolChoiceUnspecified
	}
	for _, d := range t.GetDefinitions() {
		out.Definitions = append(out.Definitions, rt.ToolDefinition{
			Name: d.GetName(), Description: d.GetDescription(), ParametersJSON: d.GetParametersJson(), Strict: d.GetStrict(),
		})
	}
	return out
}

func responseFormatFromProto(f *typesv1.ResponseFormat) *rt.ResponseFormat {
	var kind rt.ResponseFormatKind
	switch f.GetKind() {
	case typesv1.ResponseFormatKind_RESPONSE_FORMAT_KIND_JSON_OBJECT:
		kind = rt.ResponseFormatJSONObject
	case typesv1.ResponseFormatKind_RESPONSE_FORMAT_KIND_JSON_SCHEMA:
		kind = rt.ResponseFormatJSONSchema
	default:
		return nil // text
	}
	return &rt.ResponseFormat{Kind: kind, Name: f.GetName(), SchemaJSON: f.GetSchemaJson(), Strict: f.GetStrict()}
}

func toolCallsToProto(deltas []rt.ToolCallDelta) []*typesv1.ToolCallDelta {
	if len(deltas) == 0 {
		return nil
	}
	out := make([]*typesv1.ToolCallDelta, len(deltas))
	for n, d := range deltas {
		out[n] = &typesv1.ToolCallDelta{Index: uint32(d.Index), Id: d.ID, Name: d.Name, ArgumentsDelta: d.ArgumentsDelta}
	}
	return out
}
