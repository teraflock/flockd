package engine

import (
	"context"
	"errors"
	"strings"
	"testing"
	"time"

	"github.com/teraflock/flockd/internal/live"
	rt "github.com/teraflock/flockd/internal/runtime"
)

func mediaEngine(t *testing.T) *Engine {
	t.Helper()
	e := New(nil, nil, nil)
	loadMock(t, e, rt.MockSpeechSpec())
	loadMock(t, e, rt.MockImageSpec())
	loadMock(t, e, rt.ModelSpec{ID: "chat"})
	loadMock(t, e, rt.ModelSpec{ID: "embed", Embeddings: true})
	return e
}

func speechTo(model string) rt.CompletionRequest {
	return rt.CompletionRequest{Model: model, Kind: rt.KindSpeech, Origin: "mesh",
		Speech: &rt.SpeechRequest{Text: "Hello from the mesh.", Voice: "af_heart", Format: "wav", Speed: 1}}
}

func imageTo(model string, w, h int) rt.CompletionRequest {
	return rt.CompletionRequest{Model: model, Kind: rt.KindImage,
		Image: &rt.ImageRequest{Prompt: "a lighthouse", Width: w, Height: h, Steps: 4, Guidance: 1, Seed: 7, Format: "png"}}
}

// A request is served only by a model of its kind. Every refusal names
// the endpoint that does serve the model, before the runtime sees
// anything.
func TestMediaKindsAreGuarded(t *testing.T) {
	e := mediaEngine(t)
	chat := func(model string) rt.CompletionRequest {
		return rt.CompletionRequest{Model: model, Kind: rt.KindChat, Messages: []rt.Message{{Role: "user", Content: "hi"}}}
	}
	for name, tc := range map[string]struct {
		req  rt.CompletionRequest
		want string
	}{
		"chat on a speech model":       {chat("mock-speech"), `model "mock-speech" is a speech model: use POST /v1/audio/speech`},
		"chat on an image model":       {chat("mock-image"), `model "mock-image" is an image model: use POST /v1/images/generations`},
		"completion on a speech model": {rt.CompletionRequest{Model: "mock-speech", Kind: rt.KindCompletion, Prompt: "x"}, "use POST /v1/audio/speech"},
		"embedding on an image model":  {rt.CompletionRequest{Model: "mock-image", Kind: rt.KindEmbedding, EmbeddingInput: []string{"x"}}, "use POST /v1/images/generations"},
		"decision on a speech model":   {rt.CompletionRequest{Model: "mock-speech", Kind: rt.KindDecision, Decision: &rt.DecisionInput{}}, "use POST /v1/audio/speech"},
		"image on a speech model":      {imageTo("mock-speech", 256, 256), "use POST /v1/audio/speech"},
		"speech on an image model":     {speechTo("mock-image"), "use POST /v1/images/generations"},
		"speech on a chat model":       {speechTo("chat"), `model "chat" is a chat model: use POST /v1/chat/completions`},
		"image on an embedding model":  {imageTo("embed", 256, 256), `model "embed" is an embedding model: use POST /v1/embeddings`},
		"speech with no model named":   {speechTo(""), `model "chat" is a chat model`},
	} {
		_, err := e.Complete(context.Background(), tc.req)
		if !errors.Is(err, ErrWrongKind) || !strings.Contains(err.Error(), tc.want) {
			t.Errorf("%s: err = %v, want ErrWrongKind saying %q", name, err, tc.want)
		}
	}
	// Nothing was routed: every model is idle and none was tracked.
	for _, id := range []string{"mock-speech", "mock-image", "chat", "embed"} {
		if u, _ := e.Usage(id); u.Inflight != 0 || u.Served {
			t.Errorf("%s: %+v after refusals only", id, u)
		}
	}
	if len(e.Requests().Recent(0)) != 0 {
		t.Error("refused requests appear in the live view")
	}
}

// The media kinds run through the engine like any other: the stream
// carries the file, and the live view names the kind and the outcome.
func TestMediaRequestsAreServedAndTracked(t *testing.T) {
	e := mediaEngine(t)
	stream, err := e.Complete(context.Background(), speechTo("mock-speech"))
	if err != nil {
		t.Fatal(err)
	}
	res, err := rt.DrainMedia(stream)
	if err != nil || res.MIME != "audio/wav" || res.Usage.InputCharacters != 20 {
		t.Fatalf("speech: %+v, %v", res.Usage, err)
	}
	stream, err = e.Complete(context.Background(), imageTo("mock-image", 256, 256))
	if err != nil {
		t.Fatal(err)
	}
	if res, err := rt.DrainMedia(stream); err != nil || res.Usage.OutputPixels != 256*256 {
		t.Fatalf("image: %+v, %v", res.Usage, err)
	}
	// A size the model does not produce: refused in the stream, and the
	// live view records the input as the cause.
	stream, err = e.Complete(context.Background(), imageTo("mock-image", 300, 200))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := rt.DrainMedia(stream); !rt.IsInvalidInput(err) {
		t.Fatalf("unsupported size: err = %v", err)
	}

	recent := e.Requests().Recent(0)
	if len(recent) != 3 {
		t.Fatalf("recent = %+v", recent)
	}
	want := []struct{ kind, outcome, origin string }{
		{live.KindImage, live.OutcomeInvalidInput, live.OriginLocal},
		{live.KindImage, live.OutcomeOK, live.OriginLocal},
		{live.KindSpeech, live.OutcomeOK, live.OriginMesh},
	}
	for n, w := range want {
		if recent[n].Kind != w.kind || recent[n].Outcome != w.outcome || recent[n].Origin != w.origin || recent[n].CompletionTokens != 0 {
			t.Errorf("recent[%d] = %+v, want %+v with no tokens", n, recent[n], w)
		}
	}
	if u, _ := e.Usage("mock-image"); u.Inflight != 0 {
		t.Errorf("image model still has %d in flight", u.Inflight)
	}
}

// A cancelled media request frees its slot at once and is recorded as
// cancelled.
func TestCancelledMediaRequestReleasesItsSlot(t *testing.T) {
	e := New(nil, nil, nil)
	mock := &rt.MockRuntime{ImageDelay: time.Minute}
	inst, err := mock.Load(context.Background(), rt.MockImageSpec(), rt.ResourceBudget{})
	if err != nil {
		t.Fatal(err)
	}
	e.RegisterSlots(rt.MockImageSpec(), inst, 1)

	ctx, cancel := context.WithCancel(context.Background())
	stream, err := e.Complete(ctx, imageTo("mock-image", 256, 256))
	if err != nil {
		t.Fatal(err)
	}
	if u, _ := e.Usage("mock-image"); u.Inflight != 1 {
		t.Fatalf("in flight = %d", u.Inflight)
	}
	cancel()
	_ = stream.Close()
	if u, _ := e.Usage("mock-image"); u.Inflight != 0 {
		t.Fatalf("in flight = %d after the request was cancelled", u.Inflight)
	}
	if recent := e.Requests().Recent(1); len(recent) != 1 || recent[0].Outcome != live.OutcomeCancelled {
		t.Errorf("recent = %+v, want one cancelled request", recent)
	}
	// The one slot is free: the next request does not wait for a minute.
	done := make(chan error, 1)
	go func() {
		c2, cancel2 := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel2()
		s2, err := e.Complete(c2, imageTo("mock-image", 256, 256))
		if err == nil {
			_ = s2.Close()
		}
		done <- err
	}()
	if err := <-done; err != nil {
		t.Fatalf("the next request did not get the slot: %v", err)
	}
}

// A speech or image model is never the default, neither by being the
// first model loaded nor by being chosen.
func TestMediaModelIsNeverTheDefault(t *testing.T) {
	e := New(nil, nil, nil)
	loadMock(t, e, rt.MockSpeechSpec())
	loadMock(t, e, rt.MockImageSpec())
	if e.DefaultModel() != "" {
		t.Fatalf("default = %q with only media models loaded", e.DefaultModel())
	}
	for id, endpoint := range map[string]string{"mock-speech": "/v1/audio/speech", "mock-image": "/v1/images/generations"} {
		err := e.SetDefault(id)
		if !errors.Is(err, ErrNotChatModel) || !strings.Contains(err.Error(), endpoint) {
			t.Errorf("SetDefault(%s) = %v", id, err)
		}
	}
	loadMock(t, e, rt.ModelSpec{ID: "chat"})
	if e.DefaultModel() != "chat" {
		t.Errorf("default = %q, want the chat model", e.DefaultModel())
	}
	e.Unregister("chat")
	if e.DefaultModel() != "" {
		t.Errorf("default = %q after the only chat model left", e.DefaultModel())
	}
}
