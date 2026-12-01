package localapi

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"image"
	_ "image/jpeg"
	_ "image/png"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/teraflock/flockd/internal/engine"
	"github.com/teraflock/flockd/internal/governor"
	"github.com/teraflock/flockd/internal/localapi/gen"
	"github.com/teraflock/flockd/internal/modelops"
	"github.com/teraflock/flockd/internal/models"
	rt "github.com/teraflock/flockd/internal/runtime"
)

// scripted is a media model whose answers a test writes: what Complete
// returns, or the chunks of its stream. It records the request it got.
type scripted struct {
	rt.Instance
	err    error
	chunks func(ctx context.Context, ch chan<- rt.Chunk)
	got    atomic.Pointer[rt.CompletionRequest]
	closed atomic.Bool
}

func (s *scripted) Complete(ctx context.Context, req rt.CompletionRequest) (rt.TokenStream, error) {
	s.got.Store(&req)
	if s.err != nil {
		return nil, s.err
	}
	genCtx, cancel := context.WithCancel(ctx)
	ch := make(chan rt.Chunk)
	go func() {
		defer close(ch)
		s.chunks(genCtx, ch)
		<-genCtx.Done()
		s.closed.Store(true)
	}()
	return rt.NewChanStream(ch, cancel), nil
}

type mediaServer struct {
	*httptest.Server
	eng   *engine.Engine
	insts map[string]rt.Instance
}

// newMediaServer serves the mock's speech and image models next to a chat
// and a decision model, plus any scripted models a test adds.
func newMediaServer(t *testing.T, mock *rt.MockRuntime, gov *governor.Governor, extra map[string]rt.Instance) *mediaServer {
	t.Helper()
	var admit engine.Admitter
	if gov != nil {
		admit = gov
	}
	eng := engine.New(admit, nil, nil)
	insts := map[string]rt.Instance{}
	for _, spec := range []rt.ModelSpec{{ID: "mock-8b-instruct"}, {ID: "laya", Decision: true}, rt.MockSpeechSpec(), rt.MockImageSpec()} {
		inst, err := mock.Load(context.Background(), spec, rt.ResourceBudget{MaxConcurrent: 4})
		if err != nil {
			t.Fatal(err)
		}
		insts[spec.ID] = inst
		eng.Register(spec, inst)
	}
	for id, inst := range extra {
		spec := rt.MockSpeechSpec()
		if strings.HasPrefix(id, "image") {
			spec = rt.MockImageSpec()
		}
		spec.ID = id
		if id == "speech-mp3" {
			spec.Speech.Formats = []string{"wav", "mp3"}
		}
		if id == "image-capture" {
			spec.Image.DistilledGuidance = 3.5 // a guidance-distilled model
		}
		eng.Register(spec, inst)
	}
	s := New(Deps{Engine: eng, Governor: gov, Log: quietLog(), NodeID: "node-test", Version: "test", Standalone: true, Token: testToken})
	srv := httptest.NewServer(s.Handler())
	t.Cleanup(srv.Close)
	return &mediaServer{Server: srv, eng: eng, insts: insts}
}

type apiError struct {
	Error struct {
		Message, Type, Param, Code string
	}
}

// post sends a JSON body and returns the status, the headers and the body.
func (m *mediaServer) post(t *testing.T, path, body string) (*http.Response, []byte) {
	t.Helper()
	resp, err := http.Post(m.URL+path, "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatal(err)
	}
	return resp, raw
}

func errorOf(t *testing.T, raw []byte) apiError {
	t.Helper()
	var e apiError
	if err := json.Unmarshal(raw, &e); err != nil {
		t.Fatalf("not an error body: %s", raw)
	}
	return e
}

func TestSpeechReturnsTheAudioFile(t *testing.T) {
	srv := newMediaServer(t, rt.NewMockRuntime(0), nil, nil)
	resp, body := srv.post(t, "/v1/audio/speech", `{"model":"mock-speech","input":"Hello from the mesh.","voice":"af_heart"}`)
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status %d: %s", resp.StatusCode, body)
	}
	// The mock produces wav and pcm: with no mp3, the default is wav.
	if ct := resp.Header.Get("Content-Type"); ct != "audio/wav" {
		t.Errorf("Content-Type %q, want audio/wav", ct)
	}
	byteRate, off, ok := rt.WAVFormat(body)
	if !ok || byteRate != 48000 {
		t.Fatalf("the body is not the model's WAV: ok=%v byteRate=%d", ok, byteRate)
	}
	// 20 characters at the mock's 60 ms each.
	if ms := (len(body) - off) * 1000 / byteRate; ms != 1200 {
		t.Errorf("%d ms of audio for 20 characters, want 1200", ms)
	}
	if resp.Header.Get("X-Flock-Request-Id") == "" || resp.Header.Get("X-Flock-Node") != "node-test" {
		t.Errorf("headers: request id %q, node %q", resp.Header.Get("X-Flock-Request-Id"), resp.Header.Get("X-Flock-Node"))
	}

	// The flock/ alias, an explicit format and speed, and fields this API
	// does not know.
	resp, body = srv.post(t, "/v1/audio/speech", `{"model":"flock/mock-speech","input":"Hello from the mesh.","voice":"am_adam","response_format":"pcm","speed":2.0,"instructions":"cheerful","stream_format":"audio"}`)
	if resp.StatusCode != http.StatusOK || resp.Header.Get("Content-Type") != "audio/pcm" || len(body) != 24000*2*600/1000 {
		t.Fatalf("pcm at speed 2: status %d, type %q, %d bytes (want 600 ms)", resp.StatusCode, resp.Header.Get("Content-Type"), len(body))
	}
}

// The default format is mp3 when the model produces it, and the resolved
// request is what the runtime gets.
func TestSpeechDefaults(t *testing.T) {
	// The runtime calls its answer something else; the response's type is
	// the format that was asked for.
	mp3 := &scripted{chunks: func(_ context.Context, ch chan<- rt.Chunk) {
		ch <- rt.Chunk{Media: &rt.MediaPiece{Data: []byte("ID3 fake mp3"), MIME: "application/octet-stream"}}
		ch <- rt.Chunk{Done: true, Usage: &rt.Usage{InputCharacters: 6}}
	}}
	srv := newMediaServer(t, rt.NewMockRuntime(0), nil, map[string]rt.Instance{"speech-mp3": mp3})
	resp, body := srv.post(t, "/v1/audio/speech", `{"model":"speech-mp3","input":"Hello.","voice":"af_bella"}`)
	if resp.StatusCode != http.StatusOK || resp.Header.Get("Content-Type") != "audio/mpeg" || string(body) != "ID3 fake mp3" {
		t.Fatalf("status %d type %q body %q", resp.StatusCode, resp.Header.Get("Content-Type"), body)
	}
	got := mp3.got.Load()
	if got.Kind != rt.KindSpeech || got.Model != "speech-mp3" ||
		*got.Speech != (rt.SpeechRequest{Text: "Hello.", Voice: "af_bella", Format: "mp3", Speed: 1.0}) {
		t.Errorf("runtime request %+v / %+v", got, got.Speech)
	}
	for formats, want := range map[string]string{"mp3,wav": "mp3", "wav,pcm": "wav", "pcm,mp3,opus": "mp3", "opus,flac": "opus", "": "wav"} {
		var list []string
		if formats != "" {
			list = strings.Split(formats, ",")
		}
		if got := defaultSpeechFormat(list); got != want {
			t.Errorf("default of [%s] = %s, want %s", formats, got, want)
		}
	}
}

// The validation of the public contract, in the gateway's words: status,
// error.code and what the message must tell the caller.
func TestSpeechValidation(t *testing.T) {
	srv := newMediaServer(t, rt.NewMockRuntime(0), nil, nil)
	long := strings.Repeat("é", 4097) // 4097 code points, 8194 bytes
	for name, tc := range map[string]struct {
		body                string
		status              int
		code, param, inside string
	}{
		"not json":            {`{"model":`, 400, "", "", "invalid request body"},
		"not utf-8":           {"{\"model\":\"mock-speech\",\"input\":\"\xff\xfe\",\"voice\":\"af_heart\"}", 400, "", "", "invalid request body"},
		"no model":            {`{"input":"Hello.","voice":"af_heart"}`, 400, "", "model", "model is required: the id or flock/ alias of a model of kind speech"},
		"unknown model":       {`{"model":"nope","input":"Hello.","voice":"af_heart"}`, 404, "model_not_found", "", `"nope"`},
		"a chat model":        {`{"model":"mock-8b-instruct","input":"Hello.","voice":"af_heart"}`, 404, "model_not_found", "", `model "mock-8b-instruct" is a chat model: use POST /v1/chat/completions`},
		"an image model":      {`{"model":"flock/mock-image","input":"Hello.","voice":"af_heart"}`, 404, "model_not_found", "", `model "flock/mock-image" is an image model: use POST /v1/images/generations`},
		"a decision model":    {`{"model":"laya","input":"Hello.","voice":"af_heart"}`, 404, "model_not_found", "", "use POST /v1/systemone"},
		"no input":            {`{"model":"mock-speech","voice":"af_heart"}`, 400, "", "input", "input is required: the text to speak, 1 to 4096 characters"},
		"empty input":         {`{"model":"mock-speech","input":"","voice":"af_heart"}`, 400, "", "input", "input is required"},
		"white space only":    {`{"model":"mock-speech","input":" \n\t ","voice":"af_heart"}`, 400, "", "input", "input is required"},
		"input too long":      {`{"model":"mock-speech","input":"` + long + `","voice":"af_heart"}`, 400, "input_too_long", "input", "input is 4097 characters; the limit is 4096"},
		"no voice":            {`{"model":"mock-speech","input":"Hello."}`, 400, "invalid_voice", "voice", "voice is required: one of af_heart, af_bella, am_adam"},
		"unknown voice":       {`{"model":"mock-speech","input":"Hello.","voice":"alloy"}`, 400, "invalid_voice", "voice", `voice "alloy" is not one of mock-speech's voices: af_heart, af_bella, am_adam`},
		"format not produced": {`{"model":"mock-speech","input":"Hello.","voice":"af_heart","response_format":"mp3"}`, 400, "unsupported_format", "response_format", `response_format "mp3" is not served by mock-speech: one of wav, pcm`},
		"format unknown":      {`{"model":"mock-speech","input":"Hello.","voice":"af_heart","response_format":"aiff"}`, 400, "unsupported_format", "response_format", "one of wav, pcm"},
		"too slow":            {`{"model":"mock-speech","input":"Hello.","voice":"af_heart","speed":0.2}`, 400, "invalid_speed", "speed", "speed must be between 0.25 and 4.0"},
		"too fast":            {`{"model":"mock-speech","input":"Hello.","voice":"af_heart","speed":4.5}`, 400, "invalid_speed", "speed", "speed must be between 0.25 and 4.0"},
		"speed zero":          {`{"model":"mock-speech","input":"Hello.","voice":"af_heart","speed":0}`, 400, "invalid_speed", "speed", "speed must be between 0.25 and 4.0"},
	} {
		resp, raw := srv.post(t, "/v1/audio/speech", tc.body)
		e := errorOf(t, raw)
		if resp.StatusCode != tc.status || e.Error.Code != tc.code || e.Error.Param != tc.param || !strings.Contains(e.Error.Message, tc.inside) || e.Error.Type != "invalid_request_error" {
			t.Errorf("%s: %d code %q param %q %q, want %d code %q param %q with %q", name, resp.StatusCode, e.Error.Code, e.Error.Param, e.Error.Message, tc.status, tc.code, tc.param, tc.inside)
		}
		if ct := resp.Header.Get("Content-Type"); ct != "application/json" {
			t.Errorf("%s: an error with Content-Type %q", name, ct)
		}
	}
	// A body over 1 MiB is refused as too large, before anything else.
	if resp, raw := srv.post(t, "/v1/audio/speech", `{"model":"mock-speech","voice":"af_heart","input":"`+strings.Repeat("a", 1<<20)+`"}`); resp.StatusCode != http.StatusRequestEntityTooLarge || !strings.Contains(string(raw), "1 MiB") {
		t.Errorf("a body over 1 MiB: %d %.100s", resp.StatusCode, raw)
	}
	// The limits themselves are inside: 4096 code points (not bytes), and
	// both ends of the speed range.
	for name, body := range map[string]string{
		"4096 code points": `{"model":"mock-speech","input":"` + long[:4096*2] + `","voice":"af_heart","response_format":"pcm"}`,
		"slowest":          `{"model":"mock-speech","input":"Hello.","voice":"af_heart","speed":0.25}`,
		"fastest":          `{"model":"mock-speech","input":"Hello.","voice":"af_heart","speed":4.0}`,
	} {
		if resp, raw := srv.post(t, "/v1/audio/speech", body); resp.StatusCode != http.StatusOK {
			t.Errorf("%s: status %d: %.200s", name, resp.StatusCode, raw)
		}
	}
	// Nothing invalid reached a runtime.
	if recent := srv.eng.Requests().Recent(0); len(recent) != 3 {
		t.Errorf("%d requests ran, want only the 3 valid ones", len(recent))
	}
}

// The audio is written as the runtime produces it: the first bytes are
// with the client while the runtime is still speaking.
func TestSpeechStreamsAsItArrives(t *testing.T) {
	release := make(chan struct{})
	slow := &scripted{chunks: func(ctx context.Context, ch chan<- rt.Chunk) {
		ch <- rt.Chunk{Media: &rt.MediaPiece{Data: []byte("first half "), MIME: "audio/wav"}}
		select {
		case <-release:
		case <-ctx.Done():
			return
		}
		ch <- rt.Chunk{Media: &rt.MediaPiece{Data: []byte("second half")}}
		ch <- rt.Chunk{Done: true, Usage: &rt.Usage{}}
	}}
	srv := newMediaServer(t, rt.NewMockRuntime(0), nil, map[string]rt.Instance{"speech-slow": slow})
	resp, err := http.Post(srv.URL+"/v1/audio/speech", "application/json", strings.NewReader(`{"model":"speech-slow","input":"Hello.","voice":"af_heart"}`))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	first := make([]byte, len("first half "))
	if _, err := io.ReadFull(resp.Body, first); err != nil || string(first) != "first half " {
		t.Fatalf("first bytes %q, %v", first, err)
	}
	close(release) // the runtime only now produces the rest
	rest, err := io.ReadAll(resp.Body)
	if err != nil || string(rest) != "second half" {
		t.Fatalf("rest %q, %v", rest, err)
	}
}

// Before the first byte a failure is an ordinary error response: 422 when
// the runtime refused the input (in the stream or outright), 500 when it
// failed. After the first byte the response is cut short, never completed.
func TestSpeechFailures(t *testing.T) {
	refusal := &rt.InvalidInputError{Msg: "the text has no speakable characters"}
	srv := newMediaServer(t, rt.NewMockRuntime(0), nil, map[string]rt.Instance{
		"speech-refuses": &scripted{err: refusal},
		"speech-refuses-late": &scripted{chunks: func(_ context.Context, ch chan<- rt.Chunk) {
			ch <- rt.Chunk{Media: &rt.MediaPiece{}} // progress, no data yet
			ch <- rt.MediaError(refusal)
		}},
		"speech-breaks": &scripted{chunks: func(_ context.Context, ch chan<- rt.Chunk) {
			ch <- rt.MediaError(errors.New("llamacpp: /v1/audio/speech: status 500 Internal Server Error: failed to decode audio"))
		}},
		"speech-silent": &scripted{chunks: func(_ context.Context, ch chan<- rt.Chunk) {
			ch <- rt.Chunk{Done: true, Usage: &rt.Usage{}}
		}},
		"speech-breaks-midway": &scripted{chunks: func(_ context.Context, ch chan<- rt.Chunk) {
			ch <- rt.Chunk{Media: &rt.MediaPiece{Data: bytes.Repeat([]byte("a"), 4096), MIME: "audio/wav"}}
			ch <- rt.MediaError(errors.New("the runtime died"))
		}},
	})
	body := func(model string) string { return `{"model":"` + model + `","input":"Hello.","voice":"af_heart"}` }
	for model, want := range map[string]struct {
		status       int
		code, inside string
	}{
		"speech-refuses":      {422, "invalid_input", "input rejected by the model: the text has no speakable characters"},
		"speech-refuses-late": {422, "invalid_input", "input rejected by the model: the text has no speakable characters"},
		"speech-breaks":       {500, "", "failed to decode audio"},
		"speech-silent":       {500, "", "no audio"},
	} {
		resp, raw := srv.post(t, "/v1/audio/speech", body(model))
		e := errorOf(t, raw)
		if resp.StatusCode != want.status || e.Error.Code != want.code || !strings.Contains(e.Error.Message, want.inside) {
			t.Errorf("%s: %d %q %q, want %d %q with %q", model, resp.StatusCode, e.Error.Code, e.Error.Message, want.status, want.code, want.inside)
		}
	}

	resp, err := http.Post(srv.URL+"/v1/audio/speech", "application/json", strings.NewReader(body("speech-breaks-midway")))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	got, err := io.ReadAll(resp.Body)
	if resp.StatusCode != http.StatusOK || err == nil {
		t.Fatalf("status %d, %d bytes read, err %v: a response that broke midway must not end cleanly", resp.StatusCode, len(got), err)
	}
}

func waitTrue(t *testing.T, what string, cond func() bool) {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for !cond() {
		if time.Now().After(deadline) {
			t.Fatalf("timed out waiting for %s", what)
		}
		time.Sleep(10 * time.Millisecond)
	}
}

// A client that goes away cancels the request at the runtime, for a
// stream of audio and for an image that is still being generated.
func TestMediaClientDisconnectStopsTheRuntime(t *testing.T) {
	endless := &scripted{chunks: func(_ context.Context, ch chan<- rt.Chunk) {
		ch <- rt.Chunk{Media: &rt.MediaPiece{Data: []byte("some audio"), MIME: "audio/wav"}}
	}}
	srv := newMediaServer(t, &rt.MockRuntime{ImageDelay: time.Minute}, nil, map[string]rt.Instance{"speech-endless": endless})

	ctx, cancel := context.WithCancel(context.Background())
	req, _ := http.NewRequestWithContext(ctx, http.MethodPost, srv.URL+"/v1/audio/speech", strings.NewReader(`{"model":"speech-endless","input":"Hello.","voice":"af_heart"}`))
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := io.ReadFull(resp.Body, make([]byte, 4)); err != nil {
		t.Fatal(err)
	}
	cancel()
	_ = resp.Body.Close()
	waitTrue(t, "the speech stream to be closed", endless.closed.Load)

	ctx, cancel = context.WithCancel(context.Background())
	defer cancel()
	req, _ = http.NewRequestWithContext(ctx, http.MethodPost, srv.URL+"/v1/images/generations", strings.NewReader(`{"model":"mock-image","prompt":"a lighthouse"}`))
	done := make(chan struct{})
	go func() {
		defer close(done)
		if resp, err := http.DefaultClient.Do(req); err == nil {
			_ = resp.Body.Close()
		}
	}()
	generating := func() bool {
		st, _ := srv.insts["mock-image"].Health(context.Background())
		return st.QueueDepth == 1
	}
	waitTrue(t, "the image to be generating", generating)
	cancel()
	<-done
	waitTrue(t, "the generation to stop", func() bool { return !generating() })
}

// A client that stops reading does not hold the model for as long as it
// likes: when a write of audio is not taken within the write deadline
// the response is dropped and the request is stopped at the runtime.
func TestSpeechClientThatStopsReadingIsDropped(t *testing.T) {
	old := speechWriteTimeout
	speechWriteTimeout = 300 * time.Millisecond
	t.Cleanup(func() { speechWriteTimeout = old })

	// A runtime with far more audio than the socket buffers hold.
	piece := bytes.Repeat([]byte("a"), 256<<10)
	firehose := &scripted{chunks: func(ctx context.Context, ch chan<- rt.Chunk) {
		for n := 0; n < 2000; n++ { // ~500 MiB if anybody took it
			select {
			case ch <- rt.Chunk{Media: &rt.MediaPiece{Data: piece, MIME: "audio/wav"}}:
			case <-ctx.Done():
				return
			}
		}
	}}
	srv := newMediaServer(t, rt.NewMockRuntime(0), nil, map[string]rt.Instance{"speech-firehose": firehose})

	// A raw connection: the request is sent and the answer never read.
	conn, err := net.Dial("tcp", strings.TrimPrefix(srv.URL, "http://"))
	if err != nil {
		t.Fatal(err)
	}
	defer conn.Close()
	body := `{"model":"speech-firehose","input":"Hello.","voice":"af_heart"}`
	fmt.Fprintf(conn, "POST /v1/audio/speech HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n%s", len(body), body)

	waitTrue(t, "the request to be stopped at the runtime", firehose.closed.Load)
	waitTrue(t, "the model's slot to be free", func() bool {
		u, _ := srv.eng.Usage("speech-firehose")
		return u.Inflight == 0
	})
}

type imageResponse struct {
	Created int64 `json:"created"`
	Data    []struct {
		B64 string `json:"b64_json"`
	} `json:"data"`
	Seed  uint64 `json:"seed"`
	Usage struct {
		Images     int     `json:"images"`
		Megapixels float64 `json:"megapixels"`
	} `json:"usage"`
}

func (m *mediaServer) image(t *testing.T, body string) (imageResponse, []byte) {
	t.Helper()
	resp, raw := m.post(t, "/v1/images/generations", body)
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status %d: %s", resp.StatusCode, raw)
	}
	var out imageResponse
	if err := json.Unmarshal(raw, &out); err != nil {
		t.Fatal(err)
	}
	if len(out.Data) != 1 {
		t.Fatalf("%d images", len(out.Data))
	}
	img, err := base64.StdEncoding.DecodeString(out.Data[0].B64)
	if err != nil {
		t.Fatal(err)
	}
	return out, img
}

func TestImageGeneration(t *testing.T) {
	srv := newMediaServer(t, &rt.MockRuntime{ImageDelay: 40 * time.Millisecond}, nil, nil)

	// Size omitted: the model's default. Seed given: echoed.
	out, img := srv.image(t, `{"model":"flock/mock-image","prompt":"a lighthouse at dusk, oil painting","seed":7}`)
	cfg, format, err := image.DecodeConfig(bytes.NewReader(img))
	if err != nil || format != "png" || cfg.Width != 512 || cfg.Height != 512 {
		t.Fatalf("image: %v %s %dx%d, want the default 512x512 png", err, format, cfg.Width, cfg.Height)
	}
	if out.Seed != 7 || out.Usage.Images != 1 || out.Usage.Megapixels != 0.262144 || time.Since(time.Unix(out.Created, 0)) > time.Minute {
		t.Errorf("response: seed %d usage %+v created %d", out.Seed, out.Usage, out.Created)
	}

	// The example of the contract: 1024x1024 is exactly 1.048576 megapixels.
	out, img = srv.image(t, `{"model":"mock-image","prompt":"a lighthouse","size":"1024x1024","n":1,"response_format":"b64_json","output_format":"jpeg"}`)
	cfg, format, err = image.DecodeConfig(bytes.NewReader(img))
	if err != nil || format != "jpeg" || cfg.Width != 1024 || cfg.Height != 1024 || out.Usage.Megapixels != 1.048576 {
		t.Fatalf("image: %v %s %dx%d, %v megapixels", err, format, cfg.Width, cfg.Height, out.Usage.Megapixels)
	}
	// No seed in the request: one was picked in 1..2^53-1 (it survives
	// JSON), and asking again with it gives the same image.
	if out.Seed == 0 || out.Seed > 1<<53-1 {
		t.Fatalf("picked seed %d, want one in 1..2^53-1", out.Seed)
	}
	again, img2 := srv.image(t, fmt.Sprintf(`{"model":"mock-image","prompt":"a lighthouse","size":"1024x1024","output_format":"jpeg","seed":%d}`, out.Seed))
	if again.Seed != out.Seed || !bytes.Equal(img, img2) {
		t.Error("the returned seed does not reproduce the image")
	}
	// 0 is "none given"; an empty size and format are the defaults.
	other, img3 := srv.image(t, `{"model":"mock-image","prompt":"a lighthouse","seed":0,"size":"","output_format":"","response_format":""}`)
	if cfg, format, _ := image.DecodeConfig(bytes.NewReader(img3)); other.Seed == 0 || other.Seed > 1<<53-1 || other.Seed == out.Seed || cfg.Width != 512 || format != "png" {
		t.Errorf("seed %d, %s %dx%d; want a picked seed and the default size and format", other.Seed, format, cfg.Width, cfg.Height)
	}
}

// Steps and both guidance values are the model's: whatever a request
// says, the runtime gets the catalog's values, with everything else
// resolved.
func TestImageRequestIsResolvedFromTheModel(t *testing.T) {
	capture := &scripted{chunks: func(_ context.Context, ch chan<- rt.Chunk) {
		ch <- rt.Chunk{Media: &rt.MediaPiece{Data: []byte("png bytes"), MIME: "image/png"}}
		ch <- rt.Chunk{Done: true, Usage: &rt.Usage{OutputImages: 1}}
	}}
	srv := newMediaServer(t, rt.NewMockRuntime(0), nil, map[string]rt.Instance{"image-capture": capture})
	out, img := srv.image(t, `{"model":"image-capture","prompt":"a boat","negative_prompt":"blurry","size":"256x256","seed":99,"steps":50,"guidance":9.5,"cfg_scale":9.5,"distilled_guidance":9.5,"quality":"hd","user":"u1"}`)
	if string(img) != "png bytes" || out.Seed != 99 {
		t.Fatalf("response %+v / %q", out, img)
	}
	got := capture.got.Load()
	want := rt.ImageRequest{Prompt: "a boat", NegativePrompt: "blurry", Width: 256, Height: 256, Steps: 4, Guidance: 1.0, DistilledGuidance: 3.5, Seed: 99, Format: "png"}
	if got.Kind != rt.KindImage || got.Model != "image-capture" || *got.Image != want {
		t.Errorf("runtime request %+v, want %+v", *got.Image, want)
	}
}

func TestImageValidation(t *testing.T) {
	srv := newMediaServer(t, rt.NewMockRuntime(0), nil, nil)
	long := strings.Repeat("é", 4001)
	for name, tc := range map[string]struct {
		body                string
		status              int
		code, param, inside string
	}{
		"not json":           {`[1,2]`, 400, "", "", "invalid request body"},
		"a negative seed":    {`{"model":"mock-image","prompt":"a boat","seed":-1}`, 400, "", "", "invalid request body"},
		"a seed over 2^53-1": {`{"model":"mock-image","prompt":"a boat","seed":9007199254740992}`, 400, "invalid_seed", "seed", "seed must be between 1 and 9007199254740991"},
		"a huge seed":        {`{"model":"mock-image","prompt":"a boat","seed":18446744073709551615}`, 400, "invalid_seed", "seed", "9007199254740991"},
		"no model":           {`{"prompt":"a boat"}`, 400, "", "model", "model is required: the id or flock/ alias of a model of kind image"},
		"unknown model":      {`{"model":"nope","prompt":"a boat"}`, 404, "model_not_found", "", `"nope"`},
		"a chat model":       {`{"model":"mock-8b-instruct","prompt":"a boat"}`, 404, "model_not_found", "", "use POST /v1/chat/completions"},
		"a speech model":     {`{"model":"mock-speech","prompt":"a boat"}`, 404, "model_not_found", "", `model "mock-speech" is a speech model: use POST /v1/audio/speech`},
		"no prompt":          {`{"model":"mock-image"}`, 400, "", "prompt", "prompt is required: 1 to 4000 characters"},
		"prompt too long":    {`{"model":"mock-image","prompt":"` + long + `"}`, 400, "prompt_too_long", "prompt", "prompt is 4001 characters; the limit is 4000"},
		"negative too long":  {`{"model":"mock-image","prompt":"a boat","negative_prompt":"` + long + `"}`, 400, "prompt_too_long", "negative_prompt", "negative_prompt is 4001 characters; the limit is 4000"},
		"size not offered":   {`{"model":"mock-image","prompt":"a boat","size":"768x768"}`, 400, "unsupported_size", "size", `size "768x768" is not one mock-image produces: one of 256x256, 512x512, 1024x1024`},
		"size not a size":    {`{"model":"mock-image","prompt":"a boat","size":"large"}`, 400, "unsupported_size", "size", "one of 256x256, 512x512, 1024x1024"},
		"two images":         {`{"model":"mock-image","prompt":"a boat","n":2}`, 400, "unsupported_n", "n", "n must be 1: one image per request"},
		"no images":          {`{"model":"mock-image","prompt":"a boat","n":0}`, 400, "unsupported_n", "n", "n must be 1"},
		"url":                {`{"model":"mock-image","prompt":"a boat","response_format":"url"}`, 400, "unsupported_response_format", "response_format", "nothing on the mesh hosts files; use b64_json"},
		"another format":     {`{"model":"mock-image","prompt":"a boat","response_format":"binary"}`, 400, "unsupported_response_format", "response_format", `response_format "binary" is not supported: b64_json`},
		"format not offered": {`{"model":"mock-image","prompt":"a boat","output_format":"webp"}`, 400, "unsupported_format", "output_format", `output_format "webp" is not served by mock-image: one of png, jpeg`},
	} {
		resp, raw := srv.post(t, "/v1/images/generations", tc.body)
		e := errorOf(t, raw)
		if resp.StatusCode != tc.status || e.Error.Code != tc.code || e.Error.Param != tc.param || !strings.Contains(e.Error.Message, tc.inside) {
			t.Errorf("%s: %d code %q param %q %q, want %d code %q param %q with %q", name, resp.StatusCode, e.Error.Code, e.Error.Param, e.Error.Message, tc.status, tc.code, tc.param, tc.inside)
		}
	}
	// The limits themselves are inside: 4000 code points each, and the
	// largest seed.
	if resp, raw := srv.post(t, "/v1/images/generations", `{"model":"mock-image","prompt":"`+long[:8000]+`","negative_prompt":"`+long[:8000]+`","size":"256x256","seed":9007199254740991}`); resp.StatusCode != http.StatusOK || !strings.Contains(string(raw), `"seed":9007199254740991`) {
		t.Errorf("a prompt and a negative prompt of exactly 4000 code points with seed 2^53-1: status %d: %.200s", resp.StatusCode, raw[max(len(raw)-120, 0):])
	}
	if recent := srv.eng.Requests().Recent(0); len(recent) != 1 {
		t.Errorf("%d requests ran, want only the valid one", len(recent))
	}
}

func TestImageFailures(t *testing.T) {
	srv := newMediaServer(t, rt.NewMockRuntime(0), nil, map[string]rt.Instance{
		"image-refuses": &scripted{chunks: func(_ context.Context, ch chan<- rt.Chunk) {
			ch <- rt.Chunk{Media: &rt.MediaPiece{ProgressPermille: 100}}
			ch <- rt.MediaError(&rt.InvalidInputError{Msg: "this prompt cannot be drawn"})
		}},
		"image-breaks": &scripted{chunks: func(_ context.Context, ch chan<- rt.Chunk) {
			ch <- rt.MediaError(errors.New("sdcpp: /v1/images/generations: status 500 Internal Server Error: CUDA out of memory"))
		}},
		"image-empty": &scripted{chunks: func(_ context.Context, ch chan<- rt.Chunk) {
			ch <- rt.Chunk{Done: true, Usage: &rt.Usage{}}
		}},
	})
	for model, want := range map[string]struct {
		status       int
		code, inside string
	}{
		"image-refuses": {422, "invalid_input", "input rejected by the model: this prompt cannot be drawn"},
		"image-breaks":  {500, "", "CUDA out of memory"},
		"image-empty":   {500, "", "no image"},
	} {
		resp, raw := srv.post(t, "/v1/images/generations", `{"model":"`+model+`","prompt":"a boat"}`)
		e := errorOf(t, raw)
		if resp.StatusCode != want.status || e.Error.Code != want.code || !strings.Contains(e.Error.Message, want.inside) {
			t.Errorf("%s: %d %q %q, want %d %q with %q", model, resp.StatusCode, e.Error.Code, e.Error.Message, want.status, want.code, want.inside)
		}
	}
}

// A node that is not serving answers both endpoints 503, as it does chat.
func TestMediaYieldedNodeReturns503(t *testing.T) {
	idle := &governor.FakeIdleSource{}
	gov := governor.New(governor.Policy{Serve: "idle-only", IdleAfter: time.Minute}, idle, &governor.FakePowerSource{}, nil, quietLog())
	srv := newMediaServer(t, rt.NewMockRuntime(0), gov, nil)
	for path, body := range map[string]string{
		"/v1/audio/speech":       `{"model":"mock-speech","input":"Hello.","voice":"af_heart"}`,
		"/v1/images/generations": `{"model":"mock-image","prompt":"a boat"}`,
	} {
		resp, raw := srv.post(t, path, body)
		if resp.StatusCode != http.StatusServiceUnavailable || !strings.Contains(string(raw), "not serving") {
			t.Errorf("%s: %d %s", path, resp.StatusCode, raw)
		}
	}
}

// The other endpoints refuse a speech or image model with the 404 that
// names the endpoint which serves it.
func TestOtherEndpointsRefuseMediaModels(t *testing.T) {
	srv := newMediaServer(t, rt.NewMockRuntime(0), nil, nil)
	for name, tc := range map[string]struct{ path, body, endpoint string }{
		"chat on speech":       {"/v1/chat/completions", `{"model":"mock-speech","messages":[{"role":"user","content":"hi"}]}`, "/v1/audio/speech"},
		"chat on image":        {"/v1/chat/completions", `{"model":"flock/mock-image","messages":[{"role":"user","content":"hi"}]}`, "/v1/images/generations"},
		"stream on speech":     {"/v1/chat/completions", `{"model":"mock-speech","stream":true,"messages":[{"role":"user","content":"hi"}]}`, "/v1/audio/speech"},
		"completion on image":  {"/v1/completions", `{"model":"mock-image","prompt":"hi"}`, "/v1/images/generations"},
		"embeddings on speech": {"/v1/embeddings", `{"model":"mock-speech","input":"hi"}`, "/v1/audio/speech"},
		"systemone on image":   {"/v1/systemone", fmt.Sprintf(systemOneBody, "mock-image"), "/v1/images/generations"},
		"systemone on speech":  {"/v1/systemone", fmt.Sprintf(systemOneBody, "mock-speech"), "/v1/audio/speech"},
	} {
		resp, raw := srv.post(t, tc.path, tc.body)
		e := errorOf(t, raw)
		if resp.StatusCode != http.StatusNotFound || e.Error.Code != "model_not_found" || !strings.Contains(e.Error.Message, "use POST "+tc.endpoint) {
			t.Errorf("%s: %d %q %q, want 404 model_not_found naming %s", name, resp.StatusCode, e.Error.Code, e.Error.Message, tc.endpoint)
		}
	}
}

// GET /v1/models says what each model is for and what a media request may
// ask of it.
func TestOpenAIModelListDescribesMediaModels(t *testing.T) {
	srv := newMediaServer(t, rt.NewMockRuntime(0), nil, nil)
	resp, err := http.Get(srv.URL + "/v1/models")
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	var list struct {
		Data []map[string]any `json:"data"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&list); err != nil {
		t.Fatal(err)
	}
	byID := map[string]map[string]any{}
	for _, m := range list.Data {
		byID[m["id"].(string)] = m
	}
	join := func(v any) string {
		list, _ := v.([]any)
		parts := make([]string, len(list))
		for n, item := range list {
			parts[n] = fmt.Sprint(item)
		}
		return strings.Join(parts, ",")
	}
	if m := byID["mock-speech"]; m["kind"] != "speech" || join(m["voices"]) != "af_heart,af_bella,am_adam" || join(m["formats"]) != "wav,pcm" {
		t.Errorf("speech model: %v", m)
	}
	if m := byID["mock-image"]; m["kind"] != "image" || join(m["sizes"]) != "256x256,512x512,1024x1024" || m["default_size"] != "512x512" || join(m["formats"]) != "png,jpeg" {
		t.Errorf("image model: %v", m)
	}
	if m := byID["mock-8b-instruct"]; m["kind"] != "chat" || m["voices"] != nil || m["sizes"] != nil || m["default_size"] != nil {
		t.Errorf("chat model: %v", m)
	}
	if m := byID["laya"]; m["kind"] != "decision" {
		t.Errorf("decision model: %v", m)
	}
	for _, id := range []string{"mock-speech", "mock-image"} {
		if _, has := byID[id]["voices"]; has != (id == "mock-speech") {
			t.Errorf("%s: voices present = %v", id, has)
		}
		if _, has := byID[id]["sizes"]; has != (id == "mock-image") {
			t.Errorf("%s: sizes present = %v", id, has)
		}
	}
}

// The live view names the media kinds: on the model and on its requests.
func TestActivityNamesMediaKinds(t *testing.T) {
	srv := newMediaServer(t, rt.NewMockRuntime(0), nil, nil)
	if resp, raw := srv.post(t, "/v1/audio/speech", `{"model":"mock-speech","input":"Hello.","voice":"af_heart"}`); resp.StatusCode != http.StatusOK {
		t.Fatalf("speech: %d %s", resp.StatusCode, raw)
	}
	srv.image(t, `{"model":"mock-image","prompt":"a boat","size":"256x256"}`)
	resp := apiGet(t, srv.Server, "/api/v1/requests")
	defer resp.Body.Close()
	var act gen.RequestActivity
	if err := json.NewDecoder(resp.Body).Decode(&act); err != nil {
		t.Fatal(err)
	}
	kinds := map[string]gen.ModelActivityKind{}
	for _, m := range act.Models {
		kinds[m.Model] = m.Kind
	}
	if kinds["mock-speech"] != gen.ModelActivityKindSpeech || kinds["mock-image"] != gen.ModelActivityKindImage || kinds["mock-8b-instruct"] != gen.ModelActivityKindChat {
		t.Errorf("model kinds: %v", kinds)
	}
	if len(act.Recent) != 2 || act.Recent[0].Kind != gen.RequestKindImage || act.Recent[1].Kind != gen.RequestKindSpeech ||
		act.Recent[0].Outcome != gen.RequestOutcome("ok") || act.Recent[0].CompletionTokens != 0 {
		t.Errorf("recent requests: %+v", act.Recent)
	}
}

// The megapixels of the response are exact, and the default formats are
// the gateway's: the first of mp3, wav (speech) or png (image) the model
// lists, else the first it lists.
func TestMegapixelsAndDefaultFormats(t *testing.T) {
	for size, want := range map[[2]int]float64{{1024, 1024}: 1.048576, {512, 512}: 0.262144, {768, 768}: 0.589824, {1920, 1080}: 2.0736, {256, 256}: 0.065536} {
		if got := megapixels(size[0], size[1]); got != want {
			t.Errorf("%dx%d = %v megapixels, want %v", size[0], size[1], got, want)
		}
	}
	for formats, want := range map[string]string{"png,jpeg": "png", "jpeg,png": "png", "jpeg": "jpeg", "webp,jpeg": "webp", "": "png"} {
		var list []string
		if formats != "" {
			list = strings.Split(formats, ",")
		}
		if got := defaultImageFormat(list); got != want {
			t.Errorf("default of [%s] = %s, want %s", formats, got, want)
		}
	}
}

// newMediaOpsServer is a node with a model store and a catalog that holds
// a chat model, a speech model with a voices file and an image model, all
// loadable (the loader is the mock).
func newMediaOpsServer(t *testing.T) (*httptest.Server, *modelops.Service) {
	t.Helper()
	art := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte("file " + filepath.Base(r.URL.Path)))
	}))
	t.Cleanup(art.Close)
	pin := func(name string) string {
		sum := sha256.Sum256([]byte("file " + name))
		return fmt.Sprintf("%s/%s, sha256: %s, size_bytes: %d", art.URL, name, hex.EncodeToString(sum[:]), len("file "+name))
	}
	catalog := "models:\n" +
		"  - {id: cat-model, artifact_url: " + pin("cat-model") + ", min_ram_mb: 4096}\n" +
		"  - {id: kokoro-82m-fp32, quant: FP32, kind: speech, artifact_url: " + pin("kokoro-v1.0.onnx") + ", min_ram_mb: 600,\n" +
		"     speech: {voices: [af_heart, am_adam], formats: [wav, pcm], sample_rate: 24000},\n" +
		"     files: [{role: voices, url: " + pin("voices-v1.0.bin") + "}]}\n" +
		"  - {id: flux.1-schnell-q4_0, quant: Q4_0, kind: image, runtime: sdcpp, artifact_url: " + pin("flux1-schnell-q4_0.gguf") + ", min_ram_mb: 9000,\n" +
		"     image: {sizes: [\"512x512\", \"1024x1024\"], default_size: \"1024x1024\", steps: 4, guidance: 1.0, formats: [png, jpeg]},\n" +
		"     files: [{role: vae, url: " + pin("ae.safetensors") + "}, {role: clip_l, url: " + pin("clip_l.safetensors") + "}]}\n"
	dir := t.TempDir()
	catPath := filepath.Join(dir, "catalog.yaml")
	if err := os.WriteFile(catPath, []byte(catalog), 0o600); err != nil {
		t.Fatal(err)
	}
	mgr, err := models.NewManager(filepath.Join(dir, "models"), 0, quietLog())
	if err != nil {
		t.Fatal(err)
	}
	eng := engine.New(nil, nil, nil)
	ops := &modelops.Service{Mgr: mgr, Eng: eng, Loader: rt.NewMockRuntime(0), Budget: rt.ResourceBudget{MaxConcurrent: 4}, Log: quietLog(), ManifestPath: catPath}
	gov := governor.New(governor.Policy{Serve: "always"}, &governor.FakeIdleSource{}, &governor.FakePowerSource{}, nil, quietLog())
	s := New(Deps{Engine: eng, Governor: gov, Models: mgr, ModelOps: ops, DataDir: dir, Log: quietLog(), NodeID: "node-test", Version: "test", Token: testToken})
	srv := httptest.NewServer(s.Handler())
	t.Cleanup(srv.Close)
	return srv, ops
}

func modelRows(t *testing.T, srv *httptest.Server) map[string]gen.ModelRow {
	t.Helper()
	resp := apiGet(t, srv, "/api/v1/models")
	defer resp.Body.Close()
	var list gen.ModelList
	if err := json.NewDecoder(resp.Body).Decode(&list); err != nil {
		t.Fatal(err)
	}
	rows := map[string]gen.ModelRow{}
	for _, m := range list.Models {
		rows[m.Id] = m
	}
	return rows
}

// A media model that is on disk but not in memory: the chat endpoint
// refuses it without loading it; its own endpoint validates against the
// catalog, loads it on demand and answers. The management listings say
// what it is before and after.
func TestMediaModelOnDisk(t *testing.T) {
	srv, ops := newMediaOpsServer(t)
	ctx := context.Background()
	for _, id := range []string{"kokoro-82m-fp32", "flux.1-schnell-q4_0"} {
		if err := ops.Fetch(ctx, id, models.OriginOperator); err != nil {
			t.Fatal(err)
		}
	}
	post := func(path, body string) (int, apiError, []byte) {
		t.Helper()
		resp, err := http.Post(srv.URL+path, "application/json", strings.NewReader(body))
		if err != nil {
			t.Fatal(err)
		}
		defer resp.Body.Close()
		raw, _ := io.ReadAll(resp.Body)
		var e apiError
		_ = json.Unmarshal(raw, &e)
		return resp.StatusCode, e, raw
	}

	rows := modelRows(t, srv)
	voice := rows["kokoro-82m-fp32"]
	if voice.Loaded || voice.Kind == nil || *voice.Kind != "speech" || voice.Voices == nil || strings.Join(*voice.Voices, ",") != "af_heart,am_adam" ||
		voice.Formats == nil || strings.Join(*voice.Formats, ",") != "wav,pcm" || voice.PartsTotal == nil || *voice.PartsTotal != 2 {
		t.Errorf("speech row on disk: %+v", voice)
	}
	img := rows["flux.1-schnell-q4_0"]
	if img.Kind == nil || *img.Kind != "image" || img.Sizes == nil || strings.Join(*img.Sizes, ",") != "512x512,1024x1024" ||
		img.DefaultSize == nil || *img.DefaultSize != "1024x1024" || img.PartsTotal == nil || *img.PartsTotal != 3 || img.Voices != nil {
		t.Errorf("image row on disk: %+v", img)
	}

	// Chat: refused, and the model stays unloaded.
	status, e, _ := post("/v1/chat/completions", `{"model":"kokoro-82m-fp32","messages":[{"role":"user","content":"hi"}]}`)
	if status != http.StatusNotFound || e.Error.Code != "model_not_found" || !strings.Contains(e.Error.Message, "use POST /v1/audio/speech") {
		t.Errorf("chat on a speech model on disk: %d %+v", status, e)
	}
	if modelRows(t, srv)["kokoro-82m-fp32"].Loaded {
		t.Fatal("a chat request loaded a speech model")
	}

	// Validation needs no load: the catalog says what the voices are.
	status, e, _ = post("/v1/audio/speech", `{"model":"flock/kokoro-82m","input":"Hello.","voice":"alloy"}`)
	if status != http.StatusBadRequest || e.Error.Code != "invalid_voice" || e.Error.Param != "voice" || !strings.Contains(e.Error.Message, "kokoro-82m-fp32's voices: af_heart, am_adam") {
		t.Errorf("invalid voice on a model on disk: %d %+v", status, e)
	}
	if modelRows(t, srv)["kokoro-82m-fp32"].Loaded {
		t.Fatal("an invalid request loaded the model")
	}

	// The manifest alias resolves; the request loads the model and is answered.
	status, _, raw := post("/v1/audio/speech", `{"model":"flock/kokoro-82m","input":"Hello.","voice":"af_heart"}`)
	if _, _, ok := rt.WAVFormat(raw); status != http.StatusOK || !ok {
		t.Fatalf("speech on a model on disk: %d %.100s", status, raw)
	}
	status, _, raw = post("/v1/images/generations", `{"model":"flux.1-schnell","prompt":"a boat","size":"512x512","seed":3}`)
	var out imageResponse
	if err := json.Unmarshal(raw, &out); status != http.StatusOK || err != nil || out.Seed != 3 || len(out.Data) != 1 {
		t.Fatalf("image on a model on disk: %d %.100s", status, raw)
	}

	rows = modelRows(t, srv)
	voice = rows["kokoro-82m-fp32"]
	// One request at a time, and no context to report.
	if !voice.Loaded || voice.Slots == nil || *voice.Slots != 1 || voice.ContextPerSlot != nil || voice.Default {
		t.Errorf("speech row loaded: loaded=%v slots=%v ctx=%v default=%v", voice.Loaded, voice.Slots, voice.ContextPerSlot, voice.Default)
	}
	if mb := voice.LoadedMb; mb == nil || *mb != 600 {
		t.Errorf("loaded_mb = %v, want the declared 600", mb)
	}

	// A media model cannot be the default, by either way of choosing one:
	// the loaded speech model, and the image model named in the settings.
	resp := apiPost(t, srv, "/api/v1/models/kokoro-82m-fp32/default", "")
	raw, _ = io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusBadRequest || !strings.Contains(string(raw), "is a speech model") {
		t.Errorf("make a speech model the default: %d %s", resp.StatusCode, raw)
	}
	req, _ := http.NewRequest(http.MethodPut, srv.URL+"/api/v1/limits", strings.NewReader(`{"serve_policy":"always","default_model":"flux.1-schnell-q4_0"}`))
	req.Header.Set("Authorization", "Bearer "+testToken)
	req.Header.Set("Content-Type", "application/json")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	raw, _ = io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusBadRequest || !strings.Contains(string(raw), "is an image model and cannot be the default") {
		t.Errorf("default_model = an image model: %d %s", resp.StatusCode, raw)
	}

	// The catalog listing carries the same description.
	resp = apiGet(t, srv, "/api/v1/catalog")
	defer resp.Body.Close()
	var cat gen.CatalogList
	if err := json.NewDecoder(resp.Body).Decode(&cat); err != nil {
		t.Fatal(err)
	}
	seen := map[string]gen.CatalogEntry{}
	for _, m := range cat.Models {
		seen[m.Id] = m
	}
	if m := seen["cat-model"]; m.Kind != "chat" || m.Runtime != "llamacpp" || m.Voices != nil || m.PartsTotal != nil {
		t.Errorf("catalog chat entry: %+v", m)
	}
	if m := seen["kokoro-82m-fp32"]; m.Kind != "speech" || m.Runtime != "llamacpp" || m.Voices == nil || len(*m.Voices) != 2 || m.PartsTotal == nil || *m.PartsTotal != 2 || !m.Loaded {
		t.Errorf("catalog speech entry: %+v", m)
	}
	if m := seen["flux.1-schnell-q4_0"]; m.Kind != "image" || m.Runtime != "sdcpp" || m.Sizes == nil || m.DefaultSize == nil || *m.DefaultSize != "1024x1024" || *m.PartsTotal != 3 {
		t.Errorf("catalog image entry: %+v", m)
	}
}
