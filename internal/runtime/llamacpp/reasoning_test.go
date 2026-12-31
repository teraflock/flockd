package llamacpp

import (
	"context"
	"encoding/json"
	"testing"

	rt "github.com/teraflock/flockd/internal/runtime"
)

// qwen4Caps is chat_template_caps as llamacpp-b13368-1 reports it for
// qwen4-35b-a3b (2026-12-31). Its template takes low, high and xhigh, and
// "off" only beside enable_thinking=false; it refuses "medium" and the
// switch beside any other level with a 500.
const qwen4Caps = `{"supports_object_arguments":true,"supports_parallel_tool_calls":true,"supports_preserve_reasoning":true,
	"supports_reasoning_effort":true,"supports_string_content":true,"supports_system_role":true,"supports_tool_calls":true,
	"supports_tools":true,"supports_typed_content":true,
	"reasoning_effort_levels":["low","high","xhigh"],"reasoning_effort_rejected":["minimal","medium","max"]}`

const qwen4Template = `{%- set enable_thinking = enable_thinking | default(none) -%}{{- '<tool_call>' -}}`

func kwargsJSON(effort string, sup toolSupport) string {
	kw := templateKwargs(effort, sup)
	if kw == nil {
		return ""
	}
	b, _ := json.Marshal(kw)
	return string(b)
}

func TestTemplateKwargsFollowTheTemplatesLevels(t *testing.T) {
	qwen4 := toolSupport{caps: true, effortLevels: []string{"low", "high", "xhigh"}, thinkingSwitch: true}
	cases := []struct {
		name   string
		sup    toolSupport
		effort string
		want   string
	}{
		// No levels reported: exactly what was always sent.
		{"no caps", toolSupport{}, rt.ReasoningNone, `{"enable_thinking":false,"reasoning_effort":"low"}`},
		{"no caps", toolSupport{}, rt.ReasoningLow, `{"reasoning_effort":"low"}`},
		{"no caps", toolSupport{}, rt.ReasoningMedium, `{"reasoning_effort":"medium"}`},
		{"no caps", toolSupport{}, rt.ReasoningHigh, `{"reasoning_effort":"high"}`},
		{"no caps", toolSupport{}, "", ""},
		{"no caps", toolSupport{}, "maximum", ""},
		{"caps without levels", toolSupport{caps: true, toolCalls: true, thinkingSwitch: true}, rt.ReasoningNone, `{"enable_thinking":false,"reasoning_effort":"low"}`},
		{"caps without levels", toolSupport{caps: true, toolCalls: true}, rt.ReasoningMedium, `{"reasoning_effort":"medium"}`},

		// qwen4: the switch alone turns reasoning off; medium is not a
		// level and goes to the lower of its two neighbours.
		{"qwen4", qwen4, rt.ReasoningNone, `{"enable_thinking":false}`},
		{"qwen4", qwen4, rt.ReasoningLow, `{"reasoning_effort":"low"}`},
		{"qwen4", qwen4, rt.ReasoningMedium, `{"reasoning_effort":"low"}`},
		{"qwen4", qwen4, rt.ReasoningHigh, `{"reasoning_effort":"high"}`},
		{"qwen4", qwen4, "", ""},

		// A template that lists an off level gets it, with the switch.
		{"lists off", toolSupport{effortLevels: []string{"off", "low", "high"}, thinkingSwitch: true}, rt.ReasoningNone, `{"enable_thinking":false,"reasoning_effort":"off"}`},
		{"lists none", toolSupport{effortLevels: []string{"none", "high"}}, rt.ReasoningNone, `{"enable_thinking":false,"reasoning_effort":"none"}`},
		// No off level and no switch: the least it offers.
		{"levels only", toolSupport{effortLevels: []string{"high", "medium", "low"}}, rt.ReasoningNone, `{"reasoning_effort":"low"}`},
		{"levels only", toolSupport{effortLevels: []string{"minimal", "high"}}, rt.ReasoningNone, `{"reasoning_effort":"minimal"}`},
		// The nearest listed level; the lower of two equally near.
		{"high and xhigh", toolSupport{effortLevels: []string{"high", "xhigh"}}, rt.ReasoningLow, `{"reasoning_effort":"high"}`},
		{"low and xhigh", toolSupport{effortLevels: []string{"xhigh", "low"}}, rt.ReasoningHigh, `{"reasoning_effort":"xhigh"}`},
		{"low and xhigh", toolSupport{effortLevels: []string{"xhigh", "low"}}, rt.ReasoningMedium, `{"reasoning_effort":"low"}`},
		{"minimal and max", toolSupport{effortLevels: []string{"max", "minimal"}}, rt.ReasoningMedium, `{"reasoning_effort":"minimal"}`},
		{"medium only", toolSupport{effortLevels: []string{"medium"}}, rt.ReasoningHigh, `{"reasoning_effort":"medium"}`},
		// Levels this adapter does not know: nothing it could reject.
		{"unknown levels", toolSupport{effortLevels: []string{"turbo"}}, rt.ReasoningHigh, ""},
	}
	for _, c := range cases {
		if got := kwargsJSON(c.effort, c.sup); got != c.want {
			t.Errorf("%s, effort %q: %s, want %s", c.name, c.effort, got, c.want)
		}
	}
}

// The levels come from /props, once per loaded model, and steer what a
// request sends, with tools and without.
func TestReasoningEffortFollowsProps(t *testing.T) {
	want := map[string]string{
		rt.ReasoningNone:   `{"enable_thinking":false}`,
		rt.ReasoningLow:    `{"reasoning_effort":"low"}`,
		rt.ReasoningMedium: `{"reasoning_effort":"low"}`,
		rt.ReasoningHigh:   `{"reasoning_effort":"high"}`,
	}
	for _, tools := range []*rt.Tools{nil,
		{Definitions: []rt.ToolDefinition{weatherTool}, Choice: rt.ToolChoiceAuto, Parallel: true},
		{Definitions: []rt.ToolDefinition{weatherTool}, Choice: rt.ToolChoiceNone},
		{Definitions: []rt.ToolDefinition{weatherTool}, Choice: rt.ToolChoiceRequired},
		{Definitions: []rt.ToolDefinition{weatherTool}, Choice: rt.ToolChoiceNamed, Name: "get_weather"},
	} {
		s := newToolServer(t)
		s.template, s.caps = qwen4Template, qwen4Caps
		s.events = []string{contentEvent(`{"tool_calls":[{"name":"get_weather","arguments":{}}]}`), finishEvent("stop")}
		inst := testInstance(t, s.URL)
		for effort, kw := range want {
			req := chatReq(tools, nil)
			req.Params.ReasoningEffort = effort
			ts, err := inst.Complete(context.Background(), req)
			if err != nil {
				t.Fatal(err)
			}
			_ = ts.Close()
			if got, _ := json.Marshal(s.last(t)["chat_template_kwargs"]); string(got) != kw {
				t.Errorf("tools %v, effort %q: chat_template_kwargs = %s, want %s", tools != nil, effort, got, kw)
			}
		}
		// The model's default sends nothing, except under a forced choice,
		// which defaults to no reasoning.
		ts, err := inst.Complete(context.Background(), chatReq(tools, nil))
		if err != nil {
			t.Fatal(err)
		}
		_ = ts.Close()
		got, sent := s.last(t)["chat_template_kwargs"]
		if tools.Forced() {
			if b, _ := json.Marshal(got); string(b) != want[rt.ReasoningNone] {
				t.Errorf("forced choice, no effort: chat_template_kwargs = %s, want %s", b, want[rt.ReasoningNone])
			}
		} else if sent {
			t.Errorf("tools %v: default effort sent chat_template_kwargs", tools != nil)
		}
		if s.props != 1 {
			t.Errorf("tools %v: /props asked %d times, want once", tools != nil, s.props)
		}
	}
}

func TestProbeReadsTheTemplatesReasoningLevels(t *testing.T) {
	s := newToolServer(t)
	s.template, s.caps = qwen4Template, qwen4Caps
	sup := testInstance(t, s.URL).toolSupport(context.Background())
	if len(sup.effortLevels) != 3 || sup.effortLevels[0] != "low" || !sup.thinkingSwitch || !sup.hasOpener || !sup.rendersToolCalls() {
		t.Errorf("support = %+v", sup)
	}
	s2 := newToolServer(t) // caps without levels, a template without the switch
	if sup := testInstance(t, s2.URL).toolSupport(context.Background()); len(sup.effortLevels) != 0 || sup.thinkingSwitch {
		t.Errorf("support = %+v", sup)
	}
}
