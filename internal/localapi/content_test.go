package localapi

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"image"
	"image/png"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	typesv1 "github.com/teraflock/proto/gen/go/flock/types/v1"

	"github.com/teraflock/flockd/internal/engine"
	"github.com/teraflock/flockd/internal/localapi/gen"
	rt "github.com/teraflock/flockd/internal/runtime"
)

// recordingInstance is a mock instance that keeps the requests it gets
// and says whether it takes images.
type recordingInstance struct {
	rt.Instance
	vision bool

	mu   sync.Mutex
	reqs []rt.CompletionRequest
}

func (r *recordingInstance) ImageInput() bool { return r.vision }

func (r *recordingInstance) Complete(ctx context.Context, req rt.CompletionRequest) (rt.TokenStream, error) {
	r.mu.Lock()
	r.reqs = append(r.reqs, req)
	r.mu.Unlock()
	return r.Instance.Complete(ctx, req)
}

func (r *recordingInstance) last(t *testing.T) rt.CompletionRequest {
	t.Helper()
	r.mu.Lock()
	defer r.mu.Unlock()
	if len(r.reqs) == 0 {
		t.Fatal("the runtime was not given a request")
	}
	return r.reqs[len(r.reqs)-1]
}

func (r *recordingInstance) count() int {
	r.mu.Lock()
	defer r.mu.Unlock()
	return len(r.reqs)
}

// contentServer serves two loaded models: "vision" takes images, "text"
// does not.
func contentServer(t *testing.T) (*httptest.Server, *recordingInstance, *recordingInstance) {
	t.Helper()
	mock := rt.NewMockRuntime(0)
	load := func(id string, vision bool) *recordingInstance {
		inst, err := mock.Load(context.Background(), rt.ModelSpec{ID: id}, rt.ResourceBudget{MaxConcurrent: 4})
		if err != nil {
			t.Fatal(err)
		}
		return &recordingInstance{Instance: inst, vision: vision}
	}
	eng := engine.New(nil, nil, nil)
	vision, text := load("vision", true), load("text", false)
	eng.Register(rt.ModelSpec{ID: "vision"}, vision)
	eng.Register(rt.ModelSpec{ID: "text"}, text)
	s := New(Deps{Engine: eng, Hardware: &typesv1.CapabilityProfile{Os: "darwin", Arch: "arm64", CpuCores: 8},
		Log: quietLog(), NodeID: "node-test", Version: "test", Standalone: true, Token: testToken})
	srv := httptest.NewServer(s.Handler())
	t.Cleanup(srv.Close)
	return srv, vision, text
}

func testPNG(t *testing.T, w, h int) []byte {
	t.Helper()
	var buf bytes.Buffer
	if err := png.Encode(&buf, image.NewRGBA(image.Rect(0, 0, w, h))); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}

func imagePart(b []byte) string {
	return `{"type":"image_url","image_url":{"url":"data:image/png;base64,` + base64.StdEncoding.EncodeToString(b) + `"}}`
}

func chatBody(model string, parts ...string) string {
	return `{"model":"` + model + `","max_tokens":4,"messages":[{"role":"system","content":"be brief"},{"role":"user","content":[` + strings.Join(parts, ",") + `]}]}`
}

// The local chat endpoint takes content as a string or a list of parts,
// like the mesh gateway: a client written against one works against the
// other. An image reaches the runtime by value, in its place among the
// text; a text-only message stays a plain string.
func TestLocalChatTakesContentPartsAndImages(t *testing.T) {
	srv, vision, _ := contentServer(t)
	img := testPNG(t, 40, 30)

	status, _, raw := postJSON(t, srv.URL+"/v1/chat/completions", chatBody("vision",
		`{"type":"text","text":"what is this?"}`, imagePart(img), `{"type":"text","text":"and why?"}`))
	if status != http.StatusOK {
		t.Fatalf("image request: %d %s", status, raw)
	}
	req := vision.last(t)
	if len(req.Messages) != 2 || req.Messages[0].Content != "be brief" || len(req.Messages[0].Parts) != 0 {
		t.Fatalf("messages at the runtime: %+v", req.Messages)
	}
	user := req.Messages[1]
	if user.Content != "what is this?\nand why?" || len(user.Parts) != 3 {
		t.Fatalf("user message: content %q, %d parts", user.Content, len(user.Parts))
	}
	if user.Parts[0].Text != "what is this?" || user.Parts[2].Text != "and why?" {
		t.Errorf("text parts: %+v", user.Parts)
	}
	if got := user.Parts[1].Image; got == nil || got.MIME != "image/png" || !bytes.Equal(got.Data, img) {
		t.Fatalf("image part did not arrive intact")
	}

	// A list of text parts alone is a plain text message.
	status, _, raw = postJSON(t, srv.URL+"/v1/chat/completions", chatBody("text",
		`{"type":"text","text":"first"}`, `{"type":"text","text":"second"}`))
	if status != http.StatusOK {
		t.Fatalf("text parts: %d %s", status, raw)
	}
}

// What cannot be served is a 400 with the gateway's code, naming the
// message, and the runtime is not given the request.
func TestLocalChatRefusesWhatItCannotServe(t *testing.T) {
	srv, vision, text := contentServer(t)
	small := imagePart(testPNG(t, 8, 8))
	url := func(u string) string { return `{"type":"image_url","image_url":{"url":"` + u + `"}}` }
	cases := []struct {
		name, model string
		parts       []string
		code, say   string
	}{
		{"an image for a model without a projector", "text", []string{small}, codeUnsupportedContent, "does not take image input"},
		{"an https URL", "vision", []string{url("https://example.com/cat.png")}, codeImageURL, "not fetched"},
		{"not a data: URL", "vision", []string{url("file:///etc/passwd")}, codeInvalidImage, "must be a data: URL"},
		{"bytes that are not an image", "vision", []string{url("data:image/png;base64," + base64.StdEncoding.EncodeToString([]byte("nope")))}, codeInvalidImage, "could not be read"},
		{"a type that is not taken", "vision", []string{url("data:image/webp;base64," + base64.StdEncoding.EncodeToString([]byte("RIFFxxxxWEBP")))}, codeImageType, "PNG or JPEG"},
		{"too many images", "vision", []string{small, small, small, small, small}, codeTooManyImages, "at most 4"},
		{"audio", "vision", []string{`{"type":"input_audio","input_audio":{"data":"AAAA","format":"wav"}}`}, codeUnsupportedContent, "audio"},
		{"a part with no type", "vision", []string{`{"text":"hi"}`}, codeInvalidContent, `"type"`},
	}
	for _, c := range cases {
		before := vision.count() + text.count()
		status, body, raw := postJSON(t, srv.URL+"/v1/chat/completions", chatBody(c.model, c.parts...))
		e, _ := body["error"].(map[string]any)
		msg, _ := e["message"].(string)
		if status != http.StatusBadRequest || e["code"] != c.code || !strings.Contains(msg, c.say) {
			t.Errorf("%s: %d %s; want 400, code %s, a message with %q", c.name, status, raw, c.code, c.say)
		}
		if c.code != codeUnsupportedContent || c.model != "text" {
			if !strings.Contains(msg, "messages[1].content") {
				t.Errorf("%s: the message does not name messages[1].content: %s", c.name, msg)
			}
		}
		if got := vision.count() + text.count(); got != before {
			t.Errorf("%s: the runtime was given the request", c.name)
		}
	}
}

// The model lists say which loaded models take images: the app's row
// (image_input) and the OpenAI list (input_modalities, the gateway's
// field).
func TestModelListsSayWhichModelsTakeImages(t *testing.T) {
	srv, _, _ := contentServer(t)
	resp := apiGet(t, srv, "/api/v1/models")
	defer resp.Body.Close()
	var list gen.ModelList
	if err := json.NewDecoder(resp.Body).Decode(&list); err != nil {
		t.Fatal(err)
	}
	got := map[string]bool{}
	for _, row := range list.Models {
		got[row.Id] = row.ImageInput != nil && *row.ImageInput
	}
	if len(got) != 2 || !got["vision"] || got["text"] {
		t.Fatalf("image_input per row: %v", got)
	}

	r2, err := http.Get(srv.URL + "/v1/models")
	if err != nil {
		t.Fatal(err)
	}
	defer r2.Body.Close()
	raw, _ := io.ReadAll(r2.Body)
	var oa struct {
		Data []struct {
			ID              string   `json:"id"`
			InputModalities []string `json:"input_modalities"`
		} `json:"data"`
	}
	if err := json.Unmarshal(raw, &oa); err != nil || len(oa.Data) != 2 {
		t.Fatalf("/v1/models: %v %s", err, raw)
	}
	for _, m := range oa.Data {
		want := "text"
		if m.ID == "vision" {
			want = "text,image"
		}
		if strings.Join(m.InputModalities, ",") != want {
			t.Errorf("/v1/models %s: input_modalities %v, want %s", m.ID, m.InputModalities, want)
		}
	}
}
