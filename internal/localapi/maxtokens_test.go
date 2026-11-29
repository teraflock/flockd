package localapi

import (
	"encoding/json"
	"testing"
)

// A request that sets no token limit has none: the reply runs until the
// model stops or its context is full, as on any OpenAI-compatible server.
// (The daemon used to cap it at 256, which a thinking model could spend
// on reasoning and never answer.)
func TestNoMaxTokensMeansNoCap(t *testing.T) {
	for _, tc := range []struct {
		name, body string
		want       int
	}{
		{"unset", `{"messages":[{"role":"user","content":"hi"}]}`, 0},
		{"zero", `{"max_tokens":0,"messages":[{"role":"user","content":"hi"}]}`, 0},
		{"negative", `{"max_tokens":-1,"messages":[{"role":"user","content":"hi"}]}`, 0},
		{"max_tokens", `{"max_tokens":50,"messages":[{"role":"user","content":"hi"}]}`, 50},
		{"max_completion_tokens wins", `{"max_tokens":50,"max_completion_tokens":70,"messages":[{"role":"user","content":"hi"}]}`, 70},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var req oaChatRequest
			if err := json.Unmarshal([]byte(tc.body), &req); err != nil {
				t.Fatal(err)
			}
			if got := req.params().MaxTokens; got != tc.want {
				t.Errorf("MaxTokens = %d, want %d", got, tc.want)
			}
		})
	}
}
