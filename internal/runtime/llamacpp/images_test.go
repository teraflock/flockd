package llamacpp

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"testing"

	rt "github.com/teraflock/flockd/internal/runtime"
)

// visionLlamaServer is a llama-server stand-in that keeps the last chat
// body it was sent and answers /props with the given modalities ("" = a
// build whose /props has no such field).
func visionLlamaServer(t *testing.T, props string) (*httptest.Server, *json.RawMessage) {
	t.Helper()
	var last json.RawMessage
	mux := http.NewServeMux()
	mux.HandleFunc("/props", func(w http.ResponseWriter, _ *http.Request) {
		if props == "" {
			_, _ = w.Write([]byte(`{"total_slots":1}`))
			return
		}
		_, _ = w.Write([]byte(`{"total_slots":1,"modalities":` + props + `}`))
	})
	mux.HandleFunc("/v1/chat/completions", func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		last = body
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"a cat\"}}]}\n\n"))
		_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":270,\"completion_tokens\":2}}\n\n"))
		_, _ = w.Write([]byte("data: [DONE]\n\n"))
	})
	srv := httptest.NewServer(mux)
	t.Cleanup(srv.Close)
	return srv, &last
}

func drain(t *testing.T, ts rt.TokenStream) string {
	t.Helper()
	defer ts.Close()
	text := ""
	for {
		c, err := ts.Recv()
		if err != nil {
			if errors.Is(err, io.EOF) {
				return text
			}
			t.Fatal(err)
		}
		text += c.Delta
		if c.Done {
			return text
		}
	}
}

// A message with an image goes to llama-server as the OpenAI list of
// parts, each image a data: URL rebuilt from the bytes the mesh carried;
// a text-only message beside it is still a plain string.
func TestAnImageReachesLlamaServerAsADataURL(t *testing.T) {
	srv, last := visionLlamaServer(t, `{"vision":true}`)
	inst := testInstance(t, srv.URL)
	inst.vision = true
	png := []byte{0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a, 1, 2, 3}

	ts, err := inst.Complete(context.Background(), rt.CompletionRequest{
		Kind: rt.KindChat,
		Messages: []rt.Message{
			{Role: "system", Content: "be brief"},
			{Role: "user", Content: "what is this?", Parts: []rt.ContentPart{
				{Text: "what is this?"},
				{Image: &rt.Image{Data: png, MIME: "image/png"}},
			}},
		},
		Params: rt.GenerationParams{Seed: 7, MaxTokens: 16},
	})
	if err != nil {
		t.Fatal(err)
	}
	if text := drain(t, ts); text != "a cat" {
		t.Fatalf("answer = %q", text)
	}
	var body struct {
		Messages []struct {
			Role    string          `json:"role"`
			Content json.RawMessage `json:"content"`
		} `json:"messages"`
	}
	if err := json.Unmarshal(*last, &body); err != nil || len(body.Messages) != 2 {
		t.Fatalf("body: %v %s", err, *last)
	}
	if string(body.Messages[0].Content) != `"be brief"` {
		t.Errorf("text-only content = %s, want a JSON string", body.Messages[0].Content)
	}
	var parts []struct {
		Type     string `json:"type"`
		Text     string `json:"text"`
		ImageURL struct {
			URL string `json:"url"`
		} `json:"image_url"`
	}
	if err := json.Unmarshal(body.Messages[1].Content, &parts); err != nil || len(parts) != 2 {
		t.Fatalf("image message content: %v %s", err, body.Messages[1].Content)
	}
	if parts[0].Type != "text" || parts[0].Text != "what is this?" {
		t.Errorf("text part = %+v", parts[0])
	}
	want := "data:image/png;base64," + base64.StdEncoding.EncodeToString(png)
	if parts[1].Type != "image_url" || parts[1].ImageURL.URL != want {
		t.Errorf("image part = %+v, want url %s", parts[1], want)
	}
}

// An instance without a projector refuses an image instead of handing it
// to a runtime that would drop it and answer from the text.
func TestAnInstanceWithoutAProjectorRefusesImages(t *testing.T) {
	srv, last := visionLlamaServer(t, "")
	inst := testInstance(t, srv.URL)
	_, err := inst.Complete(context.Background(), rt.CompletionRequest{
		Kind:     rt.KindChat,
		Messages: []rt.Message{{Role: "user", Content: "x", Parts: []rt.ContentPart{{Image: &rt.Image{Data: []byte("png"), MIME: "image/png"}}}}},
		Params:   rt.GenerationParams{Seed: 1},
	})
	if !errors.Is(err, rt.ErrNoImageInput) {
		t.Fatalf("err = %v, want ErrNoImageInput", err)
	}
	if *last != nil {
		t.Fatal("the request reached llama-server")
	}
	if rt.TakesImages(inst) {
		t.Fatal("an instance without a projector reports image input")
	}
}

// Whether a started instance takes images: the projector must have been
// passed, and llama-server's own /props wins when it says.
func TestProbeVision(t *testing.T) {
	log := slog.New(slog.NewTextHandler(io.Discard, nil))
	cases := []struct {
		name   string
		props  string
		mmproj bool
		want   bool
	}{
		{"no projector passed", `{"vision":true}`, false, false},
		{"projector, server confirms", `{"vision":true}`, true, true},
		{"projector, server says no vision", `{"vision":false}`, true, false},
		{"projector, /props has no modalities (older build)", "", true, true},
	}
	for _, c := range cases {
		srv, _ := visionLlamaServer(t, c.props)
		if got := probeVision(context.Background(), srv.URL, c.mmproj, log); got != c.want {
			t.Errorf("%s: probeVision = %t, want %t", c.name, got, c.want)
		}
	}
	// A server that does not answer /props at all is taken at the command
	// line's word.
	if !probeVision(context.Background(), "http://127.0.0.1:1", true, log) {
		t.Error("unreachable /props with a projector should count as image input")
	}
}
