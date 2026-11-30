package localapi

import (
	"encoding/json"
	"net/http"
	"strings"
	"testing"
)

// The reasoning setting in each spelling a client may use. Reported
// 2026-11-29: reasoning_effort "none" and chat_template_kwargs
// {enable_thinking: false} were both ignored, and the model spent several
// times the answer on reasoning.
func TestReasoningEffortSpellings(t *testing.T) {
	for _, tc := range []struct {
		name, fields string
		want         string
		ok           bool
	}{
		{"unset", ``, "", true},
		{"reasoning_effort none", `"reasoning_effort":"none",`, "none", true},
		{"reasoning_effort minimal is none", `"reasoning_effort":"minimal",`, "none", true},
		{"reasoning_effort high", `"reasoning_effort":"High",`, "high", true},
		{"reasoning.effort", `"reasoning":{"effort":"none"},`, "none", true},
		{"chat_template_kwargs off", `"chat_template_kwargs":{"enable_thinking":false},`, "none", true},
		{"chat_template_kwargs on", `"chat_template_kwargs":{"enable_thinking":true},`, "", true},
		{"chat_template_kwargs with other keys", `"chat_template_kwargs":{"foo":1},`, "", true},
		{"enable_thinking off", `"enable_thinking":false,`, "none", true},
		{"reasoning_effort wins", `"reasoning_effort":"medium","enable_thinking":false,`, "medium", true},
		{"unknown effort", `"reasoning_effort":"maximum",`, "", false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var req oaChatRequest
			if err := json.Unmarshal([]byte(`{`+tc.fields+`"messages":[{"role":"user","content":"hi"}]}`), &req); err != nil {
				t.Fatal(err)
			}
			got, ok := req.reasoningEffort()
			if got != tc.want || ok != tc.ok {
				t.Errorf("reasoningEffort() = %q, %v; want %q, %v", got, ok, tc.want, tc.ok)
			}
		})
	}
}

// Over HTTP: a known effort is served, an unknown one is a 400 that
// names the field's values.
func TestChatRefusesAnUnknownReasoningEffort(t *testing.T) {
	srv := newTestServer(t, servingGovernor(t))
	body := func(effort string) string {
		return `{"model":"mock-8b-instruct","reasoning_effort":"` + effort + `","messages":[{"role":"user","content":"hi"}],"max_tokens":4,"seed":7}`
	}
	resp, err := http.Post(srv.URL+"/v1/chat/completions", "application/json", strings.NewReader(body("none")))
	if err != nil {
		t.Fatal(err)
	}
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("reasoning_effort none: status %d", resp.StatusCode)
	}
	resp, err = http.Post(srv.URL+"/v1/chat/completions", "application/json", strings.NewReader(body("maximum")))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	var e struct {
		Error struct {
			Code, Message string
		}
	}
	_ = json.NewDecoder(resp.Body).Decode(&e)
	if resp.StatusCode != http.StatusBadRequest || e.Error.Code != "invalid_reasoning_effort" || !strings.Contains(e.Error.Message, `"none"`) {
		t.Fatalf("status %d, error %+v", resp.StatusCode, e.Error)
	}
}
