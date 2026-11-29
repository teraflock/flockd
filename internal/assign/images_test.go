package assign

import (
	"context"
	"testing"

	"github.com/teraflock/flockd/internal/engine"
	rt "github.com/teraflock/flockd/internal/runtime"
)

type visionInstance struct{ rt.Instance }

func (visionInstance) ImageInput() bool { return true }

// The node tells the coordinator which loaded models take image input,
// in the full list (Hello, heartbeat) and in single ready reports. The
// coordinator sends a request that carries an image nowhere else.
func TestReadyStatesSayWhichModelsTakeImages(t *testing.T) {
	mock := rt.NewMockRuntime(0)
	load := func(id string) rt.Instance {
		inst, err := mock.Load(context.Background(), rt.ModelSpec{ID: id}, rt.ResourceBudget{MaxConcurrent: 1})
		if err != nil {
			t.Fatal(err)
		}
		return inst
	}
	e := engine.New(nil, nil, nil)
	e.Register(rt.ModelSpec{ID: "text-only"}, load("text-only"))
	e.Register(rt.ModelSpec{ID: "vision"}, visionInstance{load("vision")})
	svc := &Service{Log: quietLog(), Eng: e, Policy: func() Policy { return Policy{MeshManaged: true} }}

	got := map[string]bool{}
	for _, st := range svc.ModelStates() {
		if st.GetState() != StateReady {
			t.Errorf("%s: state %q", st.GetModelId(), st.GetState())
		}
		got[st.GetModelId()] = st.GetImageInput()
	}
	if len(got) != 2 || got["text-only"] || !got["vision"] {
		t.Fatalf("image_input in the model list: %v, want only vision", got)
	}
	if st := svc.readyState("vision"); st.GetState() != StateReady || !st.GetImageInput() {
		t.Errorf("ready report for vision: %v", st)
	}
	if st := svc.readyState("text-only"); st.GetImageInput() {
		t.Errorf("ready report for text-only claims image input")
	}
	if st := svc.readyState("not-loaded"); st.GetImageInput() {
		t.Errorf("ready report for a model that is not loaded claims image input")
	}
}
