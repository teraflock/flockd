package assign

import (
	"context"
	"testing"

	"github.com/teraflock/flockd/internal/engine"
	rt "github.com/teraflock/flockd/internal/runtime"
)

// noTools hides an instance's ServesTools: an instance of a runtime that
// serves neither tools nor structured output.
type noTools struct{ inst rt.Instance }

func (n noTools) Complete(ctx context.Context, req rt.CompletionRequest) (rt.TokenStream, error) {
	return n.inst.Complete(ctx, req)
}
func (n noTools) Health(ctx context.Context) (rt.Stats, error) { return n.inst.Health(ctx) }
func (n noTools) Shutdown(ctx context.Context) error           { return n.inst.Shutdown(ctx) }

// The node tells the coordinator which loaded models serve tool calling
// and structured output, in the full list (Hello, heartbeat) and in
// single ready reports: a chat model whose instance says so, and never an
// embedding or decision model. The coordinator sends tools nowhere else.
func TestReadyStatesSayWhichModelsServeTools(t *testing.T) {
	mock := rt.NewMockRuntime(0)
	load := func(spec rt.ModelSpec) rt.Instance {
		inst, err := mock.Load(context.Background(), spec, rt.ResourceBudget{})
		if err != nil {
			t.Fatal(err)
		}
		return inst
	}
	e := engine.New(nil, nil, nil)
	for _, spec := range []rt.ModelSpec{{ID: "chat"}, {ID: "embed", Embeddings: true}, {ID: "decide", Decision: true}} {
		e.Register(spec, load(spec))
	}
	e.Register(rt.ModelSpec{ID: "old-runtime"}, noTools{load(rt.ModelSpec{ID: "old-runtime"})})
	svc := &Service{Log: quietLog(), Eng: e, Policy: func() Policy { return Policy{MeshManaged: true} }}

	got := map[string]bool{}
	for _, st := range svc.ModelStates() {
		if st.GetState() != StateReady {
			t.Errorf("%s: state %q", st.GetModelId(), st.GetState())
		}
		got[st.GetModelId()] = st.GetTools()
	}
	if len(got) != 4 || !got["chat"] || got["embed"] || got["decide"] || got["old-runtime"] {
		t.Fatalf("tools in the model list: %v, want only chat", got)
	}
	if st := svc.readyState("chat"); st.GetState() != StateReady || !st.GetTools() {
		t.Errorf("ready report for chat: %v", st)
	}
	for _, id := range []string{"embed", "decide", "old-runtime", "not-loaded"} {
		if st := svc.readyState(id); st.GetTools() {
			t.Errorf("ready report for %s claims tools", id)
		}
	}
	if !e.ServesTools("") || !e.ServesTools("chat") || e.ServesTools("embed") || e.ServesTools("nope") {
		t.Errorf("engine.ServesTools: default %v, chat %v, embed %v, nope %v", e.ServesTools(""), e.ServesTools("chat"), e.ServesTools("embed"), e.ServesTools("nope"))
	}
}
