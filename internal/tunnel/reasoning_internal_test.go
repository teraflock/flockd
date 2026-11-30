package tunnel

import (
	"testing"

	tunnelv1 "github.com/teraflock/proto/gen/go/flock/tunnel/v1"
	typesv1 "github.com/teraflock/proto/gen/go/flock/types/v1"
)

// The dispatch's reasoning effort reaches the runtime request; a value
// this daemon does not know (a newer control plane) is the model's
// default, not an error.
func TestReasoningEffortComesOffTheDispatch(t *testing.T) {
	for in, want := range map[string]string{"": "", "none": "none", "low": "low", "high": "high", "extreme": ""} {
		d := &tunnelv1.DispatchRequest{
			Kind:     typesv1.RequestKind_REQUEST_KIND_CHAT,
			Messages: []*typesv1.ChatMessage{{Role: "user", Content: "hi"}},
			Params:   &typesv1.GenerationParams{Seed: 7, ReasoningEffort: in},
		}
		if got := toRuntimeRequest(d).Params.ReasoningEffort; got != want {
			t.Errorf("reasoning_effort %q reached the runtime as %q, want %q", in, got, want)
		}
	}
}
