package engine

import (
	"context"
	"errors"
	"testing"

	rt "github.com/teraflock/flockd/internal/runtime"
)

// visionInstance is a mock instance that says it takes images.
type visionInstance struct{ rt.Instance }

func (visionInstance) ImageInput() bool { return true }

func imageRequest(model string) rt.CompletionRequest {
	return rt.CompletionRequest{ID: "r", Model: model, Kind: rt.KindChat, Params: rt.GenerationParams{Seed: 1, MaxTokens: 4},
		Messages: []rt.Message{{Role: "user", Content: "what is this?", Parts: []rt.ContentPart{
			{Text: "what is this?"}, {Image: &rt.Image{Data: []byte("png"), MIME: "image/png"}},
		}}}}
}

// A request with an image is served only by an instance that takes
// images; any other would drop the image and answer from the text. The
// refusal leaves the model free to be unloaded (no request held on it).
func TestImagesGoOnlyToInstancesThatTakeThem(t *testing.T) {
	mock := rt.NewMockRuntime(0)
	load := func(id string) rt.Instance {
		inst, err := mock.Load(context.Background(), rt.ModelSpec{ID: id}, rt.ResourceBudget{MaxConcurrent: 2})
		if err != nil {
			t.Fatal(err)
		}
		return inst
	}
	e := New(nil, nil, nil)
	e.Register(rt.ModelSpec{ID: "text-only"}, load("text-only"))
	e.Register(rt.ModelSpec{ID: "vision"}, visionInstance{load("vision")})

	if e.TakesImages("text-only") || !e.TakesImages("vision") || e.TakesImages("not-loaded") {
		t.Fatalf("TakesImages: text-only %t, vision %t, not-loaded %t", e.TakesImages("text-only"), e.TakesImages("vision"), e.TakesImages("not-loaded"))
	}
	if _, err := e.Complete(context.Background(), imageRequest("text-only")); !errors.Is(err, rt.ErrNoImageInput) {
		t.Fatalf("image to a text-only instance: err = %v, want ErrNoImageInput", err)
	}
	if u, ok := e.Usage("text-only"); !ok || u.Inflight != 0 {
		t.Fatalf("the refused request is still counted on the model: %+v", u)
	}
	ts, err := e.Complete(context.Background(), imageRequest("vision"))
	if err != nil {
		t.Fatalf("image to a vision instance: %v", err)
	}
	ts.Close()
	// Text is served by both.
	text := rt.CompletionRequest{ID: "t", Model: "text-only", Kind: rt.KindChat, Params: rt.GenerationParams{Seed: 1, MaxTokens: 4},
		Messages: []rt.Message{{Role: "user", Content: "hi"}}}
	ts, err = e.Complete(context.Background(), text)
	if err != nil {
		t.Fatalf("text to a text-only instance: %v", err)
	}
	ts.Close()
}
