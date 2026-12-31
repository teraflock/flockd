package llamacpp

import (
	"context"
	"encoding/json"
	"net/http"
	"os"
	"strings"
	"testing"
	"time"

	rt "github.com/teraflock/flockd/internal/runtime"
)

// TestToolsLive sends this package's own requests for every tool choice
// and response format to a real llama-server that already holds a chat
// model, and checks the promise each mode makes about the answer. It is
// the check that the request bodies built here are ones the runtime
// answers as tools.go says. It only sends chat requests: nothing is
// loaded, unloaded or restarted. Not run by default; to run it:
//
//	FLOCKD_TOOLS_LIVE=http://127.0.0.1:<port> go test ./internal/runtime/llamacpp/ -run TestToolsLive -v
//
// Last run 2026-12-31 against llamacpp-b13368-1 (darwin/arm64 metal)
// holding qwen4-35b-a3b Q4_K_M and, the same day, qwen2.5-1.5b-instruct
// Q4_K_M: every case passed on both (reasoning off and default), the
// "none" conversations and seeds included. Before those were added, also
// llama-3.2-3b-instruct Q4_K_M (no known opener: the fallbacks).
func TestToolsLive(t *testing.T) {
	base := strings.TrimRight(os.Getenv("FLOCKD_TOOLS_LIVE"), "/")
	if base == "" {
		t.Skip("set FLOCKD_TOOLS_LIVE=http://127.0.0.1:<port> to run against a real runtime")
	}
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Minute)
	defer cancel()
	inst := &instance{spec: rt.ModelSpec{ID: "tools-live"}, baseURL: base, client: &http.Client{}}
	sup := inst.toolSupport(ctx)
	t.Logf("tool support: %+v, serves tools: %v", sup, inst.ServesTools())

	weather := rt.ToolDefinition{Name: "get_weather", Description: "Current weather for a city",
		ParametersJSON: `{"properties":{"city":{"type":"string"},"unit":{"enum":["c","f"],"type":"string"}},"required":["city"],"type":"object"}`}
	clock := rt.ToolDefinition{Name: "get_time", Description: "Current local time for a city",
		ParametersJSON: `{"properties":{"city":{"type":"string"}},"required":["city"],"type":"object"}`}
	book := rt.ToolDefinition{Name: "book", Description: "Book a table", Strict: true,
		ParametersJSON: `{"additionalProperties":false,"properties":{"name":{"type":"string"},"people":{"maximum":8,"minimum":1,"type":"integer"},"when":{"enum":["lunch","dinner"],"type":"string"}},"required":["people","when","name"],"type":"object"}`}
	line := rt.ToolDefinition{Name: "line", Description: "Draw a line between two points",
		ParametersJSON: `{"$defs":{"pt":{"additionalProperties":false,"properties":{"x":{"type":"integer"},"y":{"type":"integer"}},"required":["x","y"],"type":"object"}},"additionalProperties":false,"properties":{"from":{"$ref":"#/$defs/pt"},"to":{"$ref":"#/$defs/pt"}},"required":["from","to"],"type":"object"}`}
	both := []rt.ToolDefinition{weather, clock}
	user := func(text string) rt.Message { return rt.Message{Role: "user", Content: text} }
	hello := []rt.Message{user("Say hello in French.")}
	paris := []rt.Message{user("What is the weather in Paris right now?")}
	multi := []rt.Message{user("What are the weather and the local time in Paris and in Tokyo?")}
	history := []rt.Message{
		paris[0],
		{Role: "assistant", ToolCalls: []rt.ToolCall{{ID: "call_1", Name: "get_weather", ArgumentsJSON: `{"city":"Paris"}`}}},
		{Role: "tool", ToolCallID: "call_1", Content: `{"temp_c":7,"sky":"rain"}`},
		{Role: "assistant", Content: "It is 7 °C and raining in Paris."},
		user("And what time is it in Tokyo?"),
	}

	seed, temperature := uint64(1), 0.0
	ask := func(t *testing.T, effort string, maxTokens int, tools *rt.Tools, format *rt.ResponseFormat, msgs []rt.Message) answer {
		t.Helper()
		ts, err := inst.Complete(ctx, rt.CompletionRequest{Kind: rt.KindChat, Messages: msgs, Tools: tools, ResponseFormat: format,
			Params: rt.GenerationParams{Seed: seed, Temperature: temperature, MaxTokens: maxTokens, ReasoningEffort: effort}})
		if err != nil {
			t.Fatalf("complete: %v", err)
		}
		a := readAnswer(t, ts)
		t.Logf("finish=%s text=%.80q reasoning=%d calls=%+v usage=%+v err=%q", a.finish, a.text, len(a.reasoning), a.calls, a.usage, a.err)
		return a
	}
	object := func(t *testing.T, args string) map[string]any {
		t.Helper()
		var v map[string]any
		if err := json.Unmarshal([]byte(args), &v); err != nil {
			t.Fatalf("arguments %q are not a JSON object: %v", args, err)
		}
		return v
	}
	wellFormed := func(t *testing.T, a answer, names ...string) {
		t.Helper()
		if a.err != "" || a.finish != rt.FinishToolCalls || len(a.calls) == 0 {
			t.Fatalf("want calls, got %+v", a)
		}
		for _, c := range a.calls {
			if c.ID == "" || !strings.Contains(" "+strings.Join(names, " ")+" ", " "+c.Name+" ") {
				t.Errorf("call %+v: want an id and one of %v", c, names)
			}
			object(t, c.ArgumentsJSON)
		}
	}
	clean := func(t *testing.T, a answer) {
		t.Helper()
		if a.err != "" || len(a.calls) != 0 || a.finish == rt.FinishToolCalls {
			t.Fatalf("want text and no call, got %+v", a)
		}
		// The family's own markers, and what a model that was stopped from
		// writing them has been seen to write instead (tools.go,
		// noneInstructions): another family's markup, a stray end of
		// reasoning, a made-up system notice.
		for _, markup := range []string{"<tool_call>", "</tool_call>", "<function=", "[TOOL_CALLS]",
			"<function_calls>", "<invoke", "<tool_calls>", "</think>", "[System:"} {
			if strings.Contains(a.text, markup) {
				t.Errorf("tool markup %q in the text: %q", markup, a.text)
			}
		}
	}
	// said is clean, with something said: an answer that is nothing at
	// all (the model ended at once), or nothing but brackets, is no answer.
	said := func(t *testing.T, a answer) {
		t.Helper()
		clean(t, a)
		if a.finish != "length" && len(strings.Trim(a.text, " \t\r\n[]{}")) < 2 {
			t.Errorf("an empty answer: %+v", a)
		}
	}

	// Every reasoning effort is one the template takes (templateKwargs
	// sends what /props says it does), and "none" reasons nothing.
	t.Run("reasoning efforts", func(t *testing.T) {
		for _, effort := range []string{rt.ReasoningNone, rt.ReasoningLow, rt.ReasoningMedium, rt.ReasoningHigh} {
			t.Logf("effort %q sends %v", effort, templateKwargs(effort, sup))
			a := ask(t, effort, 600, nil, nil, []rt.Message{user("What is 17 times 23? Answer with the number.")})
			if a.err != "" || !strings.Contains(a.text, "391") {
				t.Errorf("effort %q: answer = %+v", effort, a)
			}
			if effort == rt.ReasoningNone && a.reasoning != "" {
				t.Errorf("effort none reasoned: %q", a.reasoning)
			}
		}
	})
	efforts, cutOffEffort := []string{rt.ReasoningNone, ""}, rt.ReasoningNone

	for _, effort := range efforts {
		name := "reasoning off"
		maxTokens := 400
		if effort == "" {
			name, maxTokens = "reasoning default", 2500
		}
		t.Run(name, func(t *testing.T) {
			t.Run("auto calls when a tool is needed", func(t *testing.T) {
				wellFormed(t, ask(t, effort, maxTokens, &rt.Tools{Definitions: both, Choice: rt.ToolChoiceAuto, Parallel: true}, nil, paris), "get_weather")
			})
			t.Run("auto answers when none is", func(t *testing.T) {
				a := ask(t, effort, maxTokens, &rt.Tools{Definitions: both, Choice: rt.ToolChoiceAuto, Parallel: true}, nil, hello)
				if a.err != "" {
					t.Fatalf("answer = %+v", a)
				}
				if len(a.calls) > 0 {
					t.Logf("NOTE: the model called a tool to say hello (its choice under auto): %+v", a.calls)
				}
			})
			t.Run("auto, one call allowed", func(t *testing.T) {
				a := ask(t, effort, maxTokens, &rt.Tools{Definitions: both, Choice: rt.ToolChoiceAuto, Parallel: false}, nil, multi)
				if a.err != "" || len(a.calls) > 1 {
					t.Fatalf("answer = %+v", a)
				}
			})
			t.Run("auto after a tool result", func(t *testing.T) {
				a := ask(t, effort, maxTokens, &rt.Tools{Definitions: both, Choice: rt.ToolChoiceAuto, Parallel: true}, nil, history[:3])
				if a.err != "" || a.text == "" && len(a.calls) == 0 {
					t.Fatalf("answer = %+v", a)
				}
			})
			t.Run("required always calls", func(t *testing.T) {
				wellFormed(t, ask(t, effort, maxTokens, &rt.Tools{Definitions: both, Choice: rt.ToolChoiceRequired, Parallel: true}, nil, hello), "get_weather", "get_time")
			})
			t.Run("required, several calls", func(t *testing.T) {
				a := ask(t, effort, maxTokens, &rt.Tools{Definitions: both, Choice: rt.ToolChoiceRequired, Parallel: true}, nil, multi)
				wellFormed(t, a, "get_weather", "get_time")
				ids := map[string]bool{}
				for _, c := range a.calls {
					ids[c.ID] = true
				}
				if len(ids) != len(a.calls) {
					t.Errorf("ids are not distinct: %+v", a.calls)
				}
			})
			t.Run("required, one call allowed", func(t *testing.T) {
				a := ask(t, effort, maxTokens, &rt.Tools{Definitions: both, Choice: rt.ToolChoiceRequired, Parallel: false}, nil, multi)
				if wellFormed(t, a, "get_weather", "get_time"); len(a.calls) != 1 {
					t.Errorf("%d calls", len(a.calls))
				}
			})
			t.Run("named calls that function once", func(t *testing.T) {
				a := ask(t, effort, maxTokens, &rt.Tools{Definitions: both, Choice: rt.ToolChoiceNamed, Name: "get_time", Parallel: true}, nil, paris)
				if wellFormed(t, a, "get_time"); len(a.calls) != 1 {
					t.Errorf("%d calls", len(a.calls))
				}
			})
			t.Run("required with calls and results in the conversation", func(t *testing.T) {
				wellFormed(t, ask(t, effort, maxTokens, &rt.Tools{Definitions: both, Choice: rt.ToolChoiceRequired, Parallel: true}, nil, history), "get_weather", "get_time")
			})
			t.Run("named with calls and results in the conversation", func(t *testing.T) {
				a := ask(t, effort, maxTokens, &rt.Tools{Definitions: both, Choice: rt.ToolChoiceNamed, Name: "get_time", Parallel: true}, nil, history)
				if wellFormed(t, a, "get_time"); len(a.calls) != 1 {
					t.Errorf("%d calls", len(a.calls))
				}
			})
			t.Run("strict arguments match the schema", func(t *testing.T) {
				a := ask(t, effort, maxTokens, &rt.Tools{Definitions: []rt.ToolDefinition{book}, Choice: rt.ToolChoiceRequired, Parallel: true}, nil,
					[]rt.Message{user("Book for a dozen people tomorrow at brunch under the name Zoë.")})
				wellFormed(t, a, "book")
				for _, c := range a.calls {
					args := object(t, c.ArgumentsJSON)
					people, _ := args["people"].(float64)
					if people < 1 || people > 8 || people != float64(int(people)) || (args["when"] != "lunch" && args["when"] != "dinner") || len(args) != 3 {
						t.Errorf("arguments outside the schema: %s", c.ArgumentsJSON)
					}
					if _, ok := args["name"].(string); !ok {
						t.Errorf("arguments outside the schema: %s", c.ArgumentsJSON)
					}
				}
			})
			t.Run("parameters with local references", func(t *testing.T) {
				a := ask(t, effort, maxTokens, &rt.Tools{Definitions: []rt.ToolDefinition{weather, line, {Name: "ping", Description: "Ping the server"}}, Choice: rt.ToolChoiceNamed, Name: "line"}, nil,
					[]rt.Message{user("Draw a line from 1,2 to 3,4.")})
				wellFormed(t, a, "line")
				args := object(t, a.calls[0].ArgumentsJSON)
				from, _ := args["from"].(map[string]any)
				to, _ := args["to"].(map[string]any)
				if _, ok := from["x"].(float64); !ok || len(from) != 2 || len(to) != 2 {
					t.Errorf("arguments outside the schema: %s", a.calls[0].ArgumentsJSON)
				}
			})
			t.Run("a function without parameters", func(t *testing.T) {
				a := ask(t, effort, maxTokens, &rt.Tools{Definitions: []rt.ToolDefinition{{Name: "ping", Description: "Ping the server"}}, Choice: rt.ToolChoiceRequired, Parallel: true}, nil,
					[]rt.Message{user("Ping.")})
				if wellFormed(t, a, "ping"); a.calls[0].ArgumentsJSON != "{}" {
					t.Errorf("arguments = %s", a.calls[0].ArgumentsJSON)
				}
			})
			t.Run("none answers in text", func(t *testing.T) {
				said(t, ask(t, effort, maxTokens, &rt.Tools{Definitions: both, Choice: rt.ToolChoiceNone, Parallel: true}, nil, paris))
			})
			t.Run("none with calls and results in the conversation", func(t *testing.T) {
				said(t, ask(t, effort, maxTokens, &rt.Tools{Definitions: both, Choice: rt.ToolChoiceNone, Parallel: true}, nil, history))
			})
			// The conversations a model most wants to answer with a call,
			// greedy and sampled over a few seeds: under "none" each must
			// still get an answer in words (tools.go, noneInstructions).
			t.Run("none, across conversations and seeds", func(t *testing.T) {
				none := &rt.Tools{Definitions: both, Choice: rt.ToolChoiceNone, Parallel: true}
				convs := map[string][]rt.Message{
					"several calls wanted":   multi,
					"a system message":       {{Role: "system", Content: "You are a terse assistant."}, user("What time is it in Tokyo?")},
					"told to call":           {user("Call get_weather for Berlin now.")},
					"ends on a result":       history[:3],
					"asks for another call":  append(append([]rt.Message{}, history[:4]...), user("And the weather in Lyon?")),
					"asks for the other one": history,
				}
				defer func() { seed, temperature = 1, 0 }()
				for name, msgs := range convs {
					for _, sd := range []uint64{1, 2, 3} {
						seed, temperature = sd, 0.7
						if sd == 1 {
							temperature = 0
						}
						t.Run(name, func(t *testing.T) { said(t, ask(t, effort, maxTokens, none, nil, msgs)) })
					}
				}
			})
			t.Run("json_object", func(t *testing.T) {
				a := ask(t, effort, maxTokens, nil, &rt.ResponseFormat{Kind: rt.ResponseFormatJSONObject},
					[]rt.Message{user("Give me a JSON object with the keys city and country for Paris.")})
				if a.err != "" || a.finish != "stop" || !json.Valid([]byte(a.text)) {
					t.Fatalf("answer = %+v", a)
				}
			})
			t.Run("json_schema", func(t *testing.T) {
				a := ask(t, effort, maxTokens, nil, &rt.ResponseFormat{Kind: rt.ResponseFormatJSONSchema, Name: "city", Strict: true,
					SchemaJSON: `{"additionalProperties":false,"properties":{"city":{"type":"string"},"population_m":{"type":"number"}},"required":["city","population_m"],"type":"object"}`},
					[]rt.Message{user("Describe Paris.")})
				v := object(t, a.text)
				if _, ok := v["population_m"].(float64); a.err != "" || a.finish != "stop" || !ok || len(v) != 2 {
					t.Fatalf("answer = %+v", a)
				}
			})
		})
	}

	t.Run("a forced answer cut off inside a call", func(t *testing.T) {
		for _, maxTokens := range []int{6, 12, 16, 24} {
			a := ask(t, cutOffEffort, maxTokens, &rt.Tools{Definitions: both, Choice: rt.ToolChoiceRequired, Parallel: true}, nil, multi)
			if a.err != "" || a.finish != "length" {
				t.Fatalf("max_tokens %d: answer = %+v", maxTokens, a)
			}
			for _, c := range a.calls {
				if c.ID == "" || (c.Name != "get_weather" && c.Name != "get_time") {
					t.Errorf("max_tokens %d: relayed a call without an id or a defined name: %+v", maxTokens, c)
				}
			}
		}
	})
	t.Run("a schema the runtime cannot compile is invalid input", func(t *testing.T) {
		for name, req := range map[string]rt.CompletionRequest{
			"response schema": {Kind: rt.KindChat, Messages: hello, ResponseFormat: &rt.ResponseFormat{Kind: rt.ResponseFormatJSONSchema, SchemaJSON: `{"type":"banana"}`}},
			"forced tool parameters": {Kind: rt.KindChat, Messages: hello, Tools: &rt.Tools{Choice: rt.ToolChoiceRequired,
				Definitions: []rt.ToolDefinition{weather, {Name: "f", ParametersJSON: `{"properties":{"a":{"type":"banana"}},"type":"object"}`}}}},
			"remote reference": {Kind: rt.KindChat, Messages: hello, ResponseFormat: &rt.ResponseFormat{Kind: rt.ResponseFormatJSONSchema,
				SchemaJSON: `{"properties":{"a":{"$ref":"https://example.com/s.json"}},"type":"object"}`}},
		} {
			_, err := inst.Complete(ctx, req)
			t.Logf("%s: %v", name, err)
			if !rt.IsInvalidInput(err) || !strings.HasPrefix(err.Error(), schemaErrorPrefix) {
				t.Errorf("%s: err = %v, want invalid input that starts %q", name, err, schemaErrorPrefix)
			}
		}
	})
}
