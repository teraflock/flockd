package tunnel_test

import (
	"bytes"
	"context"
	"sync"
	"testing"
	"time"

	tunnelv1 "github.com/teraflock/proto/gen/go/flock/tunnel/v1"
	typesv1 "github.com/teraflock/proto/gen/go/flock/types/v1"

	rt "github.com/teraflock/flockd/internal/runtime"
	"github.com/teraflock/flockd/internal/tunnel"
	"github.com/teraflock/flockd/internal/tunnel/fakecoord"
)

// imageEngine records the requests it is given and answers with the mock
// runtime. takes is what it reports for TakesImages.
type imageEngine struct {
	engine
	takes bool

	mu   sync.Mutex
	reqs []rt.CompletionRequest
}

func (e *imageEngine) TakesImages(string) bool { return e.takes }

func (e *imageEngine) Complete(ctx context.Context, req rt.CompletionRequest) (rt.TokenStream, error) {
	e.mu.Lock()
	e.reqs = append(e.reqs, req)
	e.mu.Unlock()
	return e.engine.Complete(ctx, req)
}

func (e *imageEngine) seen() []rt.CompletionRequest {
	e.mu.Lock()
	defer e.mu.Unlock()
	return append([]rt.CompletionRequest(nil), e.reqs...)
}

func imageHarness(t *testing.T, takes bool) (*harness, *imageEngine) {
	t.Helper()
	mock := rt.NewMockRuntime(0)
	inst, err := mock.Load(context.Background(), rt.ModelSpec{ID: "mock-8b"}, rt.ResourceBudget{MaxConcurrent: 4})
	if err != nil {
		t.Fatal(err)
	}
	eng := &imageEngine{engine: engine{inst}, takes: takes}
	return newHarness(t, func(o *tunnel.Options) { o.Engine = eng }), eng
}

func imageMessages(img []byte) []*typesv1.ChatMessage {
	return []*typesv1.ChatMessage{
		{Role: "system", Content: "be brief"},
		{Role: "user", Content: "what is this?\nand why?", Parts: []*typesv1.ContentPart{
			{Part: &typesv1.ContentPart_Text{Text: "what is this?"}},
			{Part: &typesv1.ContentPart_Image{Image: &typesv1.ImagePart{Data: img, Mime: "image/png", Width: 640, Height: 480}}},
			{Part: &typesv1.ContentPart_Text{Text: "and why?"}},
		}},
	}
}

// A dispatch that carries an image reaches the engine with its parts in
// order and the bytes intact. The image here is larger than gRPC's 4 MiB
// default for a received message: before the limit was raised the stream
// broke on it and the node dropped off the mesh.
func TestAnImageDispatchReachesTheEngine(t *testing.T) {
	h, eng := imageHarness(t, true)
	img := bytes.Repeat([]byte{0x89, 'P', 'N', 'G', 0x0d, 0x0a}, 2<<20) // 12 MiB
	_, acks, tokens, err := h.coord.Dispatch(fakecoord.DispatchOpts{
		ModelID: "mock-8b", Kind: typesv1.RequestKind_REQUEST_KIND_CHAT, Messages: imageMessages(img),
	})
	if err != nil {
		t.Fatal(err)
	}
	select {
	case ack := <-acks:
		if !ack.GetAccepted() {
			t.Fatalf("dispatch declined: %s", ack.GetRejectReason())
		}
	case <-time.After(10 * time.Second):
		t.Fatal("no ack: the 12 MiB dispatch did not arrive")
	}
	if _, done := collect(t, tokens, 10*time.Second); done.GetError() != "" {
		t.Fatalf("runtime error: %s", done.GetError())
	}
	reqs := eng.seen()
	if len(reqs) != 1 || len(reqs[0].Messages) != 2 {
		t.Fatalf("engine saw %d requests", len(reqs))
	}
	sys, user := reqs[0].Messages[0], reqs[0].Messages[1]
	if sys.Content != "be brief" || len(sys.Parts) != 0 {
		t.Errorf("the text-only message changed: %+v", sys)
	}
	if user.Content != "what is this?\nand why?" || len(user.Parts) != 3 {
		t.Fatalf("user message: content %q, %d parts", user.Content, len(user.Parts))
	}
	if user.Parts[0].Text != "what is this?" || user.Parts[2].Text != "and why?" || user.Parts[0].Image != nil {
		t.Errorf("text parts out of place: %+v", user.Parts)
	}
	got := user.Parts[1].Image
	if got == nil || got.MIME != "image/png" || !bytes.Equal(got.Data, img) {
		t.Fatalf("image part: %v", got != nil)
	}
	if !rt.HasImages(reqs[0].Messages) {
		t.Error("HasImages is false for a request with an image")
	}
}

// An image for a model whose loaded instance takes none (a race with a
// reload: the coordinator only sends images where the node reported
// image input) is declined as a model that is not ready, before the
// runtime sees it. The runtime would drop the image and answer from the
// text alone.
func TestAnImageDispatchIsDeclinedWithoutImageInput(t *testing.T) {
	h, eng := imageHarness(t, false)
	_, acks, _, err := h.coord.Dispatch(fakecoord.DispatchOpts{
		ModelID: "mock-8b", Kind: typesv1.RequestKind_REQUEST_KIND_CHAT, Messages: imageMessages([]byte("png")),
	})
	if err != nil {
		t.Fatal(err)
	}
	select {
	case ack := <-acks:
		if ack.GetAccepted() || ack.GetRejectReason() != tunnel.RejectModelNotReady {
			t.Fatalf("ack = accepted %t, reason %q; want declined as %q", ack.GetAccepted(), ack.GetRejectReason(), tunnel.RejectModelNotReady)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("no ack")
	}
	if n := len(eng.seen()); n != 0 {
		t.Fatalf("the runtime was given the request %d times", n)
	}
	// A text request to the same model is served.
	_, acks, tokens, err := h.coord.Dispatch(fakecoord.DispatchOpts{
		ModelID: "mock-8b", Kind: typesv1.RequestKind_REQUEST_KIND_CHAT,
		Messages: []*typesv1.ChatMessage{{Role: "user", Content: "hi"}},
	})
	if err != nil {
		t.Fatal(err)
	}
	if ack := <-acks; !ack.GetAccepted() {
		t.Fatalf("text dispatch declined: %s", ack.GetRejectReason())
	}
	collect(t, tokens, 5*time.Second)
	if n := len(eng.seen()); n != 1 || rt.HasImages(eng.seen()[0].Messages) {
		t.Fatalf("text request: engine saw %d requests", n)
	}
}

var _ tunnel.ImageTaker = (*imageEngine)(nil)
var _ = (*tunnelv1.DispatchAck)(nil)
