package llamacpp

import (
	"bytes"
	"context"
	"crypto/rand"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"os"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"
	"unicode"
	"unicode/utf8"

	rt "github.com/teraflock/flockd/internal/runtime"
	"github.com/teraflock/flockd/internal/runtime/supervise"
)

// A speech model served by llama.cpp itself: the model's kind says what
// it answers, its runtime family (none named: llama.cpp) says who loads
// it. The tests run the adapter against fakeKokoro, which does what
// llama-server b12887 was seen to do with Kokoro-82M.

// fakeKokoro is llama-server's speech surface as observed:
//   - GET /v1/models says whether the model speaks (output_modalities),
//     GET /props lists its voices;
//   - POST /v1/audio/speech answers wav or pcm only, 16-bit mono 24 kHz,
//     the whole audio at once (no streaming), one request at a time, and
//     keeps working when its caller has gone;
//   - without a seed the audio differs from call to call;
//   - errors are {"error":{"code","message","type"}}: 400 for an unknown
//     voice, another format, an empty input or a bad speed; 500 "failed
//     to process TTS prompt" for text with nothing to pronounce.
type fakeKokoro struct {
	// modalities is what /v1/models reports; nil = ["audio"].
	modalities []string
	voices     []string
	// perSegment is how long one request takes.
	perSegment time.Duration

	mu          sync.Mutex
	working     sync.Mutex // one request at a time
	requests    []map[string]any
	orphaned    int // requests finished after their caller had gone
	maxParallel int
	inHandler   int
}

func newFakeKokoro() *fakeKokoro {
	return &fakeKokoro{voices: []string{"af_heart", "am_adam", "bf_emma"}}
}

// fakeSamples is the fake's audio for one request: 10 ms per character
// at speed 1, its content a function of everything the request says.
func fakeSamples(text, voice string, speed float64, seed string) []byte {
	n := int(float64(utf8.RuneCountInString(text)) * 240 / speed) // samples
	out := make([]byte, n*2)
	sum := sha256.Sum256([]byte(text + "\x00" + voice + "\x00" + seed + "\x00" + fmt.Sprint(speed)))
	for k := range out {
		out[k] = sum[k%len(sum)] ^ byte(k)
	}
	return out
}

func kokoroFail(w http.ResponseWriter, status int, typ, msg string) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(map[string]any{"error": map[string]any{"code": status, "message": msg, "type": typ}})
}

func (f *fakeKokoro) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	switch r.URL.Path {
	case "/v1/models":
		mods := f.modalities
		if mods == nil {
			mods = []string{"audio"}
		}
		_ = json.NewEncoder(w).Encode(map[string]any{"data": []map[string]any{{"id": "kokoro",
			"architecture": map[string]any{"input_modalities": []string{"text"}, "output_modalities": mods}}}})
		return
	case "/props":
		_ = json.NewEncoder(w).Encode(map[string]any{"voices": f.voices})
		return
	case "/v1/audio/speech":
	default:
		http.NotFound(w, r)
		return
	}
	var req map[string]any
	_ = json.NewDecoder(r.Body).Decode(&req)
	f.mu.Lock()
	f.requests = append(f.requests, req)
	f.inHandler++
	f.mu.Unlock()
	defer func() {
		f.mu.Lock()
		f.inHandler--
		f.mu.Unlock()
	}()

	input, _ := req["input"].(string)
	voice, _ := req["voice"].(string)
	format, _ := req["response_format"].(string)
	speed := 1.0
	if v, ok := req["speed"].(float64); ok {
		speed = v
	}
	switch {
	case input == "":
		kokoroFail(w, 400, "invalid_request_error", `"input" must be a non-empty string`)
		return
	case !slices.Contains(f.voices, voice):
		kokoroFail(w, 400, "invalid_request_error", fmt.Sprintf(`unknown voice %q, see "voices" in GET /props`, voice))
		return
	case format != "" && format != "wav" && format != "pcm":
		kokoroFail(w, 400, "invalid_request_error", "Only 'wav' and 'pcm' response_format are supported for speech")
		return
	case speed <= 0:
		kokoroFail(w, 400, "invalid_request_error", `invalid TTS input: the model may not support "speed", "loudness", "cfg_scale" or "flow_steps", see the server log`)
		return
	case strings.IndexFunc(input, func(c rune) bool { return unicode.IsLetter(c) || unicode.IsDigit(c) }) < 0 && strings.TrimSpace(input) != "":
		kokoroFail(w, 500, "server_error", "failed to process TTS prompt")
		return
	}

	// One at a time, to the end, whoever is still listening.
	f.working.Lock()
	f.mu.Lock()
	f.maxParallel = max(f.maxParallel, 1)
	f.mu.Unlock()
	time.Sleep(f.perSegment)
	f.working.Unlock()
	if r.Context().Err() != nil {
		f.mu.Lock()
		f.orphaned++
		f.mu.Unlock()
		return
	}
	seed := "random-" + rand.Text()
	if v, ok := req["seed"]; ok {
		seed = fmt.Sprint(v)
	}
	pcm := fakeSamples(input, voice, speed, seed)
	if format == "pcm" {
		w.Header().Set("Content-Type", "audio/pcm;rate=24000;encoding=signed-int;bits=16")
		_, _ = w.Write(pcm)
		return
	}
	w.Header().Set("Content-Type", "audio/wav")
	_, _ = w.Write(rt.PCM16WAV(pcm, 24000, 1))
}

func (f *fakeKokoro) seen() []map[string]any {
	f.mu.Lock()
	defer f.mu.Unlock()
	return slices.Clone(f.requests)
}

func kokoroSpec() rt.ModelSpec {
	return rt.ModelSpec{
		ID: "kokoro-82m-f32", Path: "/models/kokoro-82m-f32/Kokoro-82M-F32.gguf", MmprojPath: "/models/kokoro-82m-f32/mmproj-Kokoro-82M-F16.gguf",
		Speech: &rt.SpeechModel{Voices: []string{"af_heart", "am_adam", "ghost"}, Formats: []string{"wav", "pcm"}, SampleRate: 24000},
	}
}

// speechInstance is a loaded speech model whose llama-server is url.
func speechInstance(url string) *instance {
	return &instance{
		spec: kokoroSpec(), buildID: "llamacpp-b12887-1", baseURL: url, client: &http.Client{},
		sup: supervise.New(supervise.Options{Name: "llama-server", Prefix: "llamacpp", Bin: "/bin/false", URL: url}),
	}
}

func speechRequest(text, voice, format string) rt.CompletionRequest {
	return rt.CompletionRequest{Kind: rt.KindSpeech, Speech: &rt.SpeechRequest{Text: text, Voice: voice, Format: format, Speed: 1.25}}
}

func speak(t *testing.T, inst *instance, req rt.CompletionRequest) (rt.MediaResult, error) {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	stream, err := inst.Complete(ctx, req)
	if err != nil {
		return rt.MediaResult{}, err
	}
	return rt.DrainMedia(stream)
}

// paragraph is a text of several segments, with the things a careless
// split would break.
func paragraph() string {
	return strings.Repeat("Dr. Smith paid $42.50 for 3.5 kg of coffee at 9:30 a.m. on Tuesday. The ledger records every job in a way that can be audited later. ", 6)
}

// expectedSamples is what joining the fake's audio for each segment gives.
func expectedSamples(text, voice string, speed float64) []byte {
	var out []byte
	for _, seg := range rt.SplitSpeech(text) {
		out = append(out, fakeSamples(seg, voice, speed, fmt.Sprint(speechSeed))...)
	}
	return out
}

// A long text is asked for segment by segment, each as raw samples with
// the fixed seed, and the answer is the samples joined: a WAV with a
// header that says what is in it, the model's sample rate, the length,
// and the usage of the kind.
func TestSpeechIsSegmentedAndJoined(t *testing.T) {
	fake := newFakeKokoro()
	srv := httptest.NewServer(fake)
	defer srv.Close()
	inst := speechInstance(srv.URL)
	text := paragraph()
	segments := rt.SplitSpeech(text)
	if len(segments) < 3 {
		t.Fatalf("the test text is %d segments; it must be several", len(segments))
	}

	res, err := speak(t, inst, speechRequest(text, "af_heart", "wav"))
	if err != nil {
		t.Fatal(err)
	}
	samples := expectedSamples(text, "af_heart", 1.25)
	if !bytes.Equal(res.Data, rt.PCM16WAV(samples, 24000, 1)) {
		t.Fatalf("the WAV is not the segments' samples joined under one header: %d bytes, want %d", len(res.Data), 44+len(samples))
	}
	wantMS := len(samples) * 1000 / 48000
	if res.MIME != "audio/wav" || res.Info == nil || res.Info.SampleRate != 24000 || res.Info.DurationMS != wantMS {
		t.Errorf("mime %q info %+v, want audio/wav at 24000 Hz, %d ms", res.MIME, res.Info, wantMS)
	}
	if res.Usage.InputCharacters != utf8.RuneCountInString(text) || res.Usage.OutputAudioMS != wantMS || res.Usage.PromptTokens != 0 {
		t.Errorf("usage %+v, want %d characters and %d ms", res.Usage, utf8.RuneCountInString(text), wantMS)
	}
	// A WAV cannot start before its length is known: progress meanwhile,
	// one report per finished segment but the last.
	if res.Progress != len(segments)-1 {
		t.Errorf("%d progress pieces for %d segments", res.Progress, len(segments))
	}

	seen := fake.seen()
	if len(seen) != len(segments) {
		t.Fatalf("the server saw %d requests for %d segments", len(seen), len(segments))
	}
	for n, req := range seen {
		if req["input"] != segments[n] || req["voice"] != "af_heart" || req["response_format"] != "pcm" || req["speed"] != 1.25 || req["seed"] != float64(speechSeed) {
			t.Errorf("request %d: %v", n, req)
		}
		for _, never := range []string{"model", "stream", "lang"} {
			if _, has := req[never]; has {
				t.Errorf("request %d carries %q", n, never)
			}
		}
	}
}

// pcm is the same samples with no header, relayed as each segment
// completes; and the same request is the same audio every time, which
// it would not be without the seed.
func TestSpeechPCMAndDeterminism(t *testing.T) {
	fake := newFakeKokoro()
	srv := httptest.NewServer(fake)
	defer srv.Close()
	inst := speechInstance(srv.URL)
	text := paragraph()

	pcm, err := speak(t, inst, speechRequest(text, "am_adam", "pcm"))
	if err != nil {
		t.Fatal(err)
	}
	wav, err := speak(t, inst, speechRequest(text, "am_adam", "wav"))
	if err != nil {
		t.Fatal(err)
	}
	again, _ := speak(t, inst, speechRequest(text, "am_adam", "wav"))
	if pcm.MIME != "audio/pcm" || !bytes.Equal(pcm.Data, wav.Data[44:]) {
		t.Errorf("pcm (%s, %d bytes) is not the WAV's samples (%d bytes)", pcm.MIME, len(pcm.Data), len(wav.Data)-44)
	}
	if !bytes.Equal(wav.Data, again.Data) {
		t.Error("the same request gave different audio")
	}
	if pcm.Usage.OutputAudioMS != wav.Usage.OutputAudioMS || pcm.Info == nil || pcm.Info.SampleRate != 24000 {
		t.Errorf("pcm usage %+v info %+v", pcm.Usage, pcm.Info)
	}
	if pcm.Progress != 0 {
		t.Errorf("%d progress pieces on a pcm answer, whose data is its sign of life", pcm.Progress)
	}
	other, _ := speak(t, inst, speechRequest(text, "af_heart", "pcm"))
	if bytes.Equal(other.Data, pcm.Data) {
		t.Error("another voice gave the same audio")
	}
}

// pcm really arrives while the server is still working: the first
// segment's samples are out before the last segment has been asked for.
func TestSpeechPCMArrivesSegmentBySegment(t *testing.T) {
	fake := newFakeKokoro()
	fake.perSegment = 60 * time.Millisecond
	srv := httptest.NewServer(fake)
	defer srv.Close()
	text := paragraph()
	stream, err := speechInstance(srv.URL).Complete(context.Background(), speechRequest(text, "af_heart", "pcm"))
	if err != nil {
		t.Fatal(err)
	}
	defer stream.Close()
	c, err := stream.Recv()
	if err != nil || c.Media == nil || len(c.Media.Data) == 0 {
		t.Fatalf("first chunk %+v, %v", c, err)
	}
	if n, total := len(fake.seen()), len(rt.SplitSpeech(text)); n >= total {
		t.Errorf("the first samples arrived after all %d segments had been asked for", total)
	}
}

// Closing the stream stops the request before its next segment. The one
// in flight cannot be stopped at the server, which finishes it for
// nobody; nothing after it is asked for.
func TestSpeechStopsBetweenSegments(t *testing.T) {
	fake := newFakeKokoro()
	fake.perSegment = 80 * time.Millisecond
	srv := httptest.NewServer(fake)
	defer srv.Close()
	text := paragraph()
	total := len(rt.SplitSpeech(text))
	stream, err := speechInstance(srv.URL).Complete(context.Background(), speechRequest(text, "af_heart", "pcm"))
	if err != nil {
		t.Fatal(err)
	}
	if c, err := stream.Recv(); err != nil || c.Media == nil {
		t.Fatalf("first chunk %+v, %v", c, err)
	}
	_ = stream.Close()
	time.Sleep(time.Duration(total) * 100 * time.Millisecond) // long enough for every segment, had they been asked for
	if n := len(fake.seen()); n > 2 || n >= total {
		t.Errorf("the server was asked for %d of %d segments after the request was cancelled during the second", n, total)
	}
}

// Unloading the model (or stopping the daemon) ends a speech request
// before its next segment: a server that has been told to stop is not
// handed the rest of the text piece by piece.
func TestSpeechStopsWhenTheInstanceShutsDown(t *testing.T) {
	fake := newFakeKokoro()
	fake.perSegment = 80 * time.Millisecond
	srv := httptest.NewServer(fake)
	defer srv.Close()
	text := paragraph()
	total := len(rt.SplitSpeech(text))
	inst := speechInstance(srv.URL)
	stream, err := inst.Complete(context.Background(), speechRequest(text, "af_heart", "wav"))
	if err != nil {
		t.Fatal(err)
	}
	time.Sleep(40 * time.Millisecond) // the first segment is with the server
	_ = inst.Shutdown(context.Background())
	_, err = rt.DrainMedia(stream)
	if err == nil || !strings.Contains(err.Error(), "being unloaded") {
		t.Errorf("a request cut short by the unload: err = %v", err)
	}
	time.Sleep(time.Duration(total) * 100 * time.Millisecond)
	if n := len(fake.seen()); n != 1 {
		t.Errorf("the server was asked for %d of %d segments; want only the one in flight when it was stopped", n, total)
	}
}

// What never reaches the runtime, and how what the runtime refuses is
// reported.
func TestSpeechRefusalsAndFailures(t *testing.T) {
	fake := newFakeKokoro()
	srv := httptest.NewServer(fake)
	defer srv.Close()
	inst := speechInstance(srv.URL)
	long := strings.Repeat("a", maxSpeechChars+1)
	req := func(text, voice, format string, speed float64) rt.CompletionRequest {
		r := speechRequest(text, voice, format)
		r.Speech.Speed = speed
		return r
	}
	for name, tc := range map[string]struct {
		req     rt.CompletionRequest
		invalid bool
		message string
	}{
		"white space only":         {req("  \n\t ", "af_heart", "wav", 1), true, "no text to speak"},
		"empty":                    {req("", "af_heart", "wav", 1), true, "no text to speak"},
		"over the limit":           {req(long, "af_heart", "wav", 1), true, "4097 characters"},
		"too slow":                 {req("Hello.", "af_heart", "wav", 0.1), true, "speed"},
		"too fast":                 {req("Hello.", "af_heart", "wav", 4.5), true, "speed"},
		"speed zero":               {req("Hello.", "af_heart", "wav", 0), true, "speed"},
		"a voice the model lacks":  {req("Hello.", "nobody", "wav", 1), true, "nobody"},
		"a format it does not say": {req("Hello.", "af_heart", "mp3", 1), true, "mp3"},
	} {
		_, err := speak(t, inst, tc.req)
		if err == nil || rt.IsInvalidInput(err) != tc.invalid || !strings.Contains(err.Error(), tc.message) {
			t.Errorf("%s: err = %v, want %q (invalid input %v)", name, err, tc.message, tc.invalid)
		}
	}
	if n := len(fake.seen()); n != 0 {
		t.Fatalf("%d requests reached the runtime that should have been refused before it", n)
	}

	// The catalog offers a voice the model does not have: the runtime's
	// 400, in its own words, is the input's fault.
	if _, err := speak(t, inst, req("Hello.", "ghost", "wav", 1)); !rt.IsInvalidInput(err) || !strings.Contains(err.Error(), `unknown voice "ghost"`) {
		t.Errorf("the runtime's 400: err = %v", err)
	}
	// Text with nothing to pronounce: the server's 500 is the input's
	// fault too, and says so in words a customer can use.
	if _, err := speak(t, inst, req("🎉🎉🎉", "af_heart", "wav", 1)); !rt.IsInvalidInput(err) || !strings.Contains(err.Error(), "nothing the model can pronounce") {
		t.Errorf("unpronounceable text: err = %v", err)
	}
	// But one unpronounceable segment among others is only silence there:
	// the rest of the text is still spoken.
	sentence := strings.Repeat("The ledger records every job. ", 9) // 270 characters: fills a segment
	mixed := sentence + strings.Repeat("🎉 ", 100) + sentence
	res, err := speak(t, inst, req(mixed, "af_heart", "pcm", 1))
	if err != nil || len(res.Data) == 0 {
		t.Fatalf("a text with an unpronounceable stretch: %v", err)
	}
	var want []byte
	for _, seg := range rt.SplitSpeech(mixed) {
		if strings.ContainsFunc(seg, unicode.IsLetter) {
			want = append(want, fakeSamples(seg, "af_heart", 1, fmt.Sprint(speechSeed))...)
		}
	}
	if !bytes.Equal(res.Data, want) {
		t.Errorf("got %d bytes, want the %d of the segments that can be spoken", len(res.Data), len(want))
	}

	// A catalog entry that lists a format llama.cpp does not write is the
	// node's problem, not the customer's.
	odd := speechInstance(srv.URL)
	odd.spec.Speech.Formats = []string{"wav", "mp3"}
	if _, err := speak(t, odd, req("Hello.", "af_heart", "mp3", 1)); err == nil || rt.IsInvalidInput(err) || !strings.Contains(err.Error(), "wav and pcm only") {
		t.Errorf("a format llama.cpp does not write: err = %v", err)
	}
	// And no other model answers a speech request.
	chat := &instance{spec: rt.ModelSpec{ID: "chat"}, baseURL: srv.URL, client: &http.Client{}}
	if _, err := chat.Complete(context.Background(), speechRequest("Hello.", "af_heart", "wav")); err == nil || !strings.Contains(err.Error(), "not a speech model") {
		t.Errorf("a speech request on a chat model: err = %v", err)
	}
}

// A server failure in the middle fails the request; nothing half-made
// passes for a result.
func TestSpeechRuntimeFailure(t *testing.T) {
	calls := 0
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		if calls++; calls == 2 {
			w.WriteHeader(http.StatusInternalServerError)
			_, _ = w.Write([]byte(`{"error":{"code":500,"message":"failed to decode audio","type":"server_error"}}`))
			return
		}
		_, _ = w.Write(make([]byte, 4800))
	}))
	defer srv.Close()
	_, err := speak(t, speechInstance(srv.URL), speechRequest(paragraph(), "af_heart", "wav"))
	if err == nil || rt.IsInvalidInput(err) || !strings.Contains(err.Error(), "failed to decode audio") {
		t.Errorf("err = %v, want the server's failure", err)
	}
}

// Healthy is not ready: the server must say it speaks with the model.
// Without the second file it lists text only, and the load has failed.
func TestSpeechReadiness(t *testing.T) {
	log := slog.New(slog.NewTextHandler(os.Stderr, &slog.HandlerOptions{Level: slog.LevelError}))
	fake := newFakeKokoro()
	srv := httptest.NewServer(fake)
	defer srv.Close()
	if err := probeSpeech(context.Background(), &http.Client{}, srv.URL, kokoroSpec(), log); err != nil {
		t.Errorf("a server that speaks: %v", err)
	}
	fake.modalities = []string{"text"}
	err := probeSpeech(context.Background(), &http.Client{}, srv.URL, kokoroSpec(), log)
	if err == nil || !strings.Contains(err.Error(), "does not speak") || !strings.Contains(err.Error(), "[text]") {
		t.Errorf("a server that loaded the model as text only: err = %v", err)
	}
	down := httptest.NewServer(http.NotFoundHandler())
	down.Close()
	if err := probeSpeech(context.Background(), &http.Client{}, down.URL, kokoroSpec(), log); err == nil {
		t.Error("a server that does not answer passed for one that speaks")
	}

	// A speech model without its second file is refused before anything
	// is started.
	bare := kokoroSpec()
	bare.MmprojPath = ""
	a := &Adapter{Accel: "cpu-avx2"}
	if _, err := a.start(context.Background(), "/bin/false", "local-binary", bare, rt.ResourceBudget{}); err == nil || !strings.Contains(err.Error(), "second file") {
		t.Errorf("a speech model without its mmproj: err = %v", err)
	}
}

// The command line of a speech model is built in one place: the model,
// its second file, one slot, and no context or batch flags, which would
// change where the server splits a text.
func TestSpeechServerArgs(t *testing.T) {
	a := &Adapter{Accel: "cpu-avx2", ContextLength: 4096, MaxContext: 8192}
	m := kokoroSpec()
	args := a.serverArgs(m, rt.ResourceBudget{Slots: 4, ContextTokens: 8192, MaxConcurrent: 16}, 5555)
	want := "-m " + m.Path + " --mmproj " + m.MmprojPath + " --host 127.0.0.1 --port 5555 --alias kokoro-82m-f32 --parallel 1 --no-webui"
	if got := strings.Join(args, " "); got != want {
		t.Errorf("args = %s\nwant   %s", got, want)
	}
	metal := &Adapter{Accel: "metal"}
	args = metal.serverArgs(m, rt.ResourceBudget{}, 1)
	if !slices.Contains(args, "--n-gpu-layers") {
		t.Errorf("a GPU build without offload: %v", args)
	}
	for _, never := range []string{"--ctx-size", "-c", "--batch-size", "-b", "--ubatch-size", "-ub", "--embeddings", "--reasoning-format"} {
		if slices.Contains(args, never) {
			t.Errorf("speech args carry %s: %v", never, args)
		}
	}
}

// Which builds serve a speech model: b12494 and later. The published
// build is older and refuses with the reason; an operator's own
// llama-server is taken at its word. An image model is never llama.cpp's.
func TestSpeechBuildGate(t *testing.T) {
	m := kokoroSpec()
	if MinSpeechTag != 12494 {
		t.Fatalf("MinSpeechTag = %d; Kokoro support starts at b12494", MinSpeechTag)
	}
	for name, tc := range map[string]struct {
		build  string
		served bool
		inside string
	}{
		"the published build":         {"llamacpp-b11382-3", false, "needs llama.cpp b12494 or newer, this node runs llamacpp-b11382-3"},
		"the build before":            {"llamacpp-b12493-1", false, "b12494"},
		"the first build with speech": {"llamacpp-b12494-1", true, ""},
		"the build it was tested on":  {"llamacpp-b12887-1", true, ""},
		"an operator's own binary":    {"local-binary", true, ""},
	} {
		err := checkBuildSupports(tc.build, m)
		if tc.served != (err == nil) || (err != nil && (!errors.Is(err, rt.ErrRuntimeTooOld) || !strings.Contains(err.Error(), tc.inside))) {
			t.Errorf("%s: err = %v, want served = %v", name, err, tc.served)
		}
	}
	if err := checkSpeechBuild("llamacpp-b12887-1", m, 0); !errors.Is(err, rt.ErrRuntimeTooOld) {
		t.Errorf("with no minimum known: err = %v", err)
	}

	a := &Adapter{Fetcher: &Fetcher{BinaryPath: os.Args[0]}}
	if err := a.SupportsModel(context.Background(), m); err != nil {
		t.Errorf("a speech model on an operator's own llama-server: %v", err)
	}
	err := a.SupportsModel(context.Background(), rt.MockImageSpec())
	if !errors.Is(err, rt.ErrUnsupportedModel) || !strings.Contains(err.Error(), "llama.cpp does not serve") {
		t.Errorf("an image model: err = %v", err)
	}
	if err := a.SupportsModel(context.Background(), rt.ModelSpec{ID: "chat"}); err != nil {
		t.Errorf("a chat model: %v", err)
	}
}

// TestRealLlamaServerSpeech runs the adapter's own path (the arguments,
// the supervisor, the readiness check, the segmenting) against a real
// llama-server and a real speech model. Skipped unless all three are
// given:
//
//	FLOCKD_IT_LLAMA_SERVER=/path/to/llama-server (>= b12494)
//	FLOCKD_IT_SPEECH_MODEL=/path/to/Kokoro-82M-F32.gguf
//	FLOCKD_IT_SPEECH_MMPROJ=/path/to/mmproj-Kokoro-82M-F16.gguf
func TestRealLlamaServerSpeech(t *testing.T) {
	bin, model, mmproj := os.Getenv("FLOCKD_IT_LLAMA_SERVER"), os.Getenv("FLOCKD_IT_SPEECH_MODEL"), os.Getenv("FLOCKD_IT_SPEECH_MMPROJ")
	if bin == "" || model == "" || mmproj == "" {
		t.Skip("set FLOCKD_IT_LLAMA_SERVER, FLOCKD_IT_SPEECH_MODEL and FLOCKD_IT_SPEECH_MMPROJ to run against a real llama-server")
	}
	a := &Adapter{Fetcher: &Fetcher{BinaryPath: bin}, Accel: "metal"}
	spec := rt.ModelSpec{ID: "kokoro-82m-f32", Path: model, MmprojPath: mmproj,
		Speech: &rt.SpeechModel{Voices: []string{"af_heart", "bm_george"}, Formats: []string{"wav", "pcm"}, SampleRate: 24000}}
	ctx := context.Background()
	inst, err := a.Load(ctx, spec, rt.ResourceBudget{Slots: 1})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	defer func() { _ = inst.Shutdown(ctx) }()

	say := func(text, format string) rt.MediaResult {
		t.Helper()
		stream, err := inst.Complete(ctx, rt.CompletionRequest{Kind: rt.KindSpeech,
			Speech: &rt.SpeechRequest{Text: text, Voice: "af_heart", Format: format, Speed: 1}})
		if err != nil {
			t.Fatal(err)
		}
		res, err := rt.DrainMedia(stream)
		if err != nil {
			t.Fatal(err)
		}
		return res
	}
	text := paragraph()
	wav, again, pcm := say(text, "wav"), say(text, "wav"), say(text, "pcm")
	byteRate, off, ok := rt.WAVFormat(wav.Data)
	if !ok || byteRate != 48000 || off != 44 {
		t.Fatalf("not a 24 kHz 16-bit mono WAV: byteRate=%d off=%d ok=%v", byteRate, off, ok)
	}
	if !bytes.Equal(wav.Data, again.Data) {
		t.Error("the same request gave different audio")
	}
	if !bytes.Equal(wav.Data[44:], pcm.Data) {
		t.Error("pcm is not the WAV's samples")
	}
	t.Logf("%d characters in %d segments -> %d ms of audio", utf8.RuneCountInString(text), len(rt.SplitSpeech(text)), wav.Usage.OutputAudioMS)
}
