package llamacpp

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"slices"
	"strings"
	"testing"

	rt "github.com/teraflock/flockd/internal/runtime"
	"github.com/teraflock/flockd/internal/runtime/supervise"
)

// A speech model served by llama.cpp itself: the model's kind says what
// it answers, its runtime family (none named: llama.cpp) says who loads
// it, and the two do not depend on each other.

func kokoroSpec() rt.ModelSpec {
	return rt.ModelSpec{
		ID: "kokoro-82m-q8_0", Path: "/models/kokoro-82m-q8_0/kokoro-82m-Q8_0.gguf",
		Speech: &rt.SpeechModel{Voices: []string{"af_heart", "am_adam"}, Formats: []string{"wav", "pcm"}, SampleRate: 24000},
	}
}

// speechInstance is a loaded speech model whose llama-server is the given
// test server.
func speechInstance(url string) *instance {
	return &instance{
		spec: kokoroSpec(), buildID: "llamacpp-b99999-1", baseURL: url, client: &http.Client{},
		sup: supervise.New(supervise.Options{Name: "llama-server", Prefix: "llamacpp", Bin: "/bin/false", URL: url}),
	}
}

func speechRequest(text, voice, format string) rt.CompletionRequest {
	return rt.CompletionRequest{Kind: rt.KindSpeech, Speech: &rt.SpeechRequest{Text: text, Voice: voice, Format: format, Speed: 1.25}}
}

// The request is OpenAI's and the audio comes back as the server wrote
// it, with the model's sample rate and the usage of the kind.
func TestSpeechOverLlamaServer(t *testing.T) {
	audio := rt.PCM16WAV(bytes.Repeat([]byte{1, 2}, 12000), 24000, 1) // half a second
	var got map[string]any
	var path string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		path = r.URL.Path
		_ = json.NewDecoder(r.Body).Decode(&got)
		w.Header().Set("Content-Type", "audio/wav")
		_, _ = w.Write(audio[:1000])
		w.(http.Flusher).Flush()
		_, _ = w.Write(audio[1000:])
	}))
	defer srv.Close()

	stream, err := speechInstance(srv.URL).Complete(context.Background(), speechRequest("Hello from the mesh.", "af_heart", "wav"))
	if err != nil {
		t.Fatal(err)
	}
	res, err := rt.DrainMedia(stream)
	if err != nil {
		t.Fatal(err)
	}
	if path != "/v1/audio/speech" {
		t.Errorf("path %q", path)
	}
	if got["model"] != "kokoro-82m-q8_0" || got["input"] != "Hello from the mesh." || got["voice"] != "af_heart" || got["response_format"] != "wav" || got["speed"] != 1.25 {
		t.Errorf("request body %v", got)
	}
	if !bytes.Equal(res.Data, audio) || res.MIME != "audio/wav" || res.Info == nil || res.Info.SampleRate != 24000 {
		t.Errorf("%d bytes (want %d), mime %q, info %+v", len(res.Data), len(audio), res.MIME, res.Info)
	}
	if res.Usage.InputCharacters != 20 || res.Usage.OutputAudioMS != 500 || res.Usage.PromptTokens != 0 {
		t.Errorf("usage %+v, want 20 characters and 500 ms", res.Usage)
	}
}

// llama-server's 400 is the input's fault; anything else is the server's.
// What the model does not offer never reaches the server, and neither
// does a speech request for a model that is not a speech model.
func TestSpeechOverLlamaServerFailures(t *testing.T) {
	calls := 0
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls++
		var req map[string]any
		_ = json.NewDecoder(r.Body).Decode(&req)
		switch req["input"] {
		case "refuse":
			w.WriteHeader(http.StatusBadRequest)
			_, _ = w.Write([]byte(`{"error":{"message":"input has no speakable text","type":"invalid_request_error"}}`))
		case "silence":
			// 200 with an empty body.
		default:
			w.WriteHeader(http.StatusInternalServerError)
			_, _ = w.Write([]byte(`{"error":{"message":"failed to decode audio"}}`))
		}
	}))
	defer srv.Close()
	inst := speechInstance(srv.URL)
	drain := func(req rt.CompletionRequest) error {
		t.Helper()
		stream, err := inst.Complete(context.Background(), req)
		if err != nil {
			return err
		}
		_, err = rt.DrainMedia(stream)
		return err
	}

	if err := drain(speechRequest("refuse", "af_heart", "wav")); !rt.IsInvalidInput(err) || err.Error() != "input has no speakable text" {
		t.Errorf("400: err = %v, want invalid input with the server's message", err)
	}
	if err := drain(speechRequest("boom", "af_heart", "wav")); err == nil || rt.IsInvalidInput(err) || !strings.Contains(err.Error(), "failed to decode audio") {
		t.Errorf("500: err = %v", err)
	}
	if err := drain(speechRequest("silence", "af_heart", "wav")); err == nil || rt.IsInvalidInput(err) || !strings.Contains(err.Error(), "no data") {
		t.Errorf("an empty answer: err = %v", err)
	}
	before := calls
	if err := drain(speechRequest("Hello.", "nobody", "wav")); !rt.IsInvalidInput(err) {
		t.Errorf("unknown voice: err = %v", err)
	}
	if err := drain(speechRequest("Hello.", "af_heart", "mp3")); !rt.IsInvalidInput(err) {
		t.Errorf("a format the model does not list: err = %v", err)
	}
	chat := &instance{spec: rt.ModelSpec{ID: "chat"}, baseURL: srv.URL, client: &http.Client{}}
	if _, err := chat.Complete(context.Background(), speechRequest("Hello.", "af_heart", "wav")); err == nil || !strings.Contains(err.Error(), "not a speech model") {
		t.Errorf("a speech request on a chat model: err = %v", err)
	}
	if calls != before {
		t.Errorf("%d requests reached the server that should have been refused before it", calls-before)
	}
}

// Closing the stream closes the request to llama-server.
func TestSpeechOverLlamaServerStopsWhenCancelled(t *testing.T) {
	gone := make(chan struct{})
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write(rt.PCM16WAV(make([]byte, 480), 24000, 1))
		w.(http.Flusher).Flush()
		<-r.Context().Done() // still speaking when the client goes
		close(gone)
	}))
	defer srv.Close()
	stream, err := speechInstance(srv.URL).Complete(context.Background(), speechRequest("a long text", "af_heart", "wav"))
	if err != nil {
		t.Fatal(err)
	}
	if c, err := stream.Recv(); err != nil || c.Media == nil || len(c.Media.Data) == 0 {
		t.Fatalf("first piece: %+v, %v", c, err)
	}
	_ = stream.Close()
	<-gone
}

// The command line of a speech model is built in one place: the model,
// its second file from whichever catalog field carries it, where to
// listen; no context to size and no slots.
func TestSpeechServerArgs(t *testing.T) {
	a := &Adapter{Accel: "cpu-avx2", ContextLength: 4096}
	m := kokoroSpec()

	args := a.serverArgs(m, rt.ResourceBudget{Slots: 1, MaxConcurrent: 16}, 5555)
	if got := strings.Join(args, " "); got != "-m "+m.Path+" --host 127.0.0.1 --port 5555 --no-webui" {
		t.Errorf("args = %s", got)
	}

	m.Files = []rt.ModelFile{{Role: speechSidecarRole, Path: "/models/kokoro-82m-q8_0/voices.gguf"}}
	args = a.serverArgs(m, rt.ResourceBudget{}, 5555)
	if at := slices.Index(args, speechSidecarFlag); at < 0 || args[at+1] != "/models/kokoro-82m-q8_0/voices.gguf" {
		t.Errorf("a second file by role is not on the command line: %v", args)
	}

	m.Files, m.MmprojPath = nil, "/models/kokoro-82m-q8_0/second.gguf"
	args = a.serverArgs(m, rt.ResourceBudget{}, 5555)
	if at := slices.Index(args, "--mmproj"); at < 0 || args[at+1] != m.MmprojPath {
		t.Errorf("a second file in the mmproj field is not on the command line: %v", args)
	}
	for _, never := range []string{"--ctx-size", "--parallel", "--embeddings", "--reasoning-format"} {
		if slices.Contains(args, never) {
			t.Errorf("speech args carry %s: %v", never, args)
		}
	}

	metal := &Adapter{Accel: "metal"}
	if args := metal.serverArgs(kokoroSpec(), rt.ResourceBudget{}, 1); !slices.Contains(args, "--n-gpu-layers") {
		t.Errorf("a GPU build without offload: %v", args)
	}
}

// Which builds serve a speech model: gated on a minimum tag like decision
// models. An image model is never llama.cpp's.
func TestSpeechBuildGate(t *testing.T) {
	m := kokoroSpec()
	for name, tc := range map[string]struct {
		build  string
		minTag int
		want   error // nil = served
		inside string
	}{
		"an operator's own binary":       {"local-binary", 0, nil, ""},
		"own binary, tag set":            {"local-binary", 12000, nil, ""},
		"tag not known yet":              {"llamacpp-b11382-3", 0, rt.ErrRuntimeTooOld, "does not yet know"},
		"a build before speech":          {"llamacpp-b11382-3", 12000, rt.ErrRuntimeTooOld, "needs llama.cpp b12000 or newer, this node runs llamacpp-b11382-3"},
		"the first build with speech":    {"llamacpp-b12000-1", 12000, nil, ""},
		"a later build":                  {"llamacpp-b12500-2", 12000, nil, ""},
		"a build id of an unknown shape": {"mock-runtime-v1", 12000, nil, ""},
	} {
		err := checkSpeechBuild(tc.build, m, tc.minTag)
		if tc.want == nil && err != nil || tc.want != nil && (!errors.Is(err, tc.want) || !strings.Contains(err.Error(), tc.inside)) {
			t.Errorf("%s: err = %v, want %v %q", name, err, tc.want, tc.inside)
		}
	}

	// Through the adapter, with the constant as it stands: a speech model
	// is the adapter's to check (not refused as "not llama.cpp's"), and an
	// image model is refused outright.
	a := &Adapter{Fetcher: &Fetcher{BinaryPath: os.Args[0]}}
	if err := a.SupportsModel(context.Background(), m); err != nil {
		t.Errorf("a speech model on an operator's own llama-server: %v", err)
	}
	// A published build serves speech only once the minimum tag is set
	// and reached; this holds whatever the constant is set to.
	minTag := MinSpeechTag
	served := minTag > 0 && minTag <= 11382
	if err := checkBuildSupports("llamacpp-b11382-3", m); (err == nil) != served || (err != nil && !errors.Is(err, rt.ErrRuntimeTooOld)) {
		t.Errorf("checkBuildSupports with MinSpeechTag %d: err = %v, want served = %v", minTag, err, served)
	}
	err := a.SupportsModel(context.Background(), rt.MockImageSpec())
	if !errors.Is(err, rt.ErrUnsupportedModel) || !strings.Contains(err.Error(), "llama.cpp does not serve") {
		t.Errorf("an image model: err = %v", err)
	}
	if err := a.SupportsModel(context.Background(), rt.ModelSpec{ID: "chat"}); err != nil {
		t.Errorf("a chat model: %v", err)
	}
}
