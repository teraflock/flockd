package media

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"image"
	_ "image/jpeg"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	rt "github.com/teraflock/flockd/internal/runtime"
	"github.com/teraflock/flockd/internal/runtime/llamacpp"
)

// fakeFamily is a Descriptor for the fake media runtime (fakeserver_test.go):
// it shows what a real family supplies, and no more.
func fakeFamily(extra ...string) Descriptor {
	return Descriptor{
		Family: "fake",
		Binary: "fake-media",
		Kinds:  []rt.Kind{rt.KindSpeech, rt.KindImage},
		Args: func(l Launch) ([]string, error) {
			args := []string{"--host", l.Host, "--port", strconv.Itoa(l.Port), "--model", l.Model.Path}
			if v := l.Model.FilePath(RoleVoices); v != "" {
				args = append(args, "--voices", v)
			}
			if l.Model.Image != nil {
				vae := l.Model.FilePath(RoleVAE)
				if vae == "" {
					return nil, os.ErrNotExist
				}
				args = append(args, "--vae", vae)
				if e := l.Model.FilePath(RoleClipL); e != "" {
					args = append(args, "--encoder", e)
				}
			}
			return append(args, extra...), nil
		},
		Env:          func(Launch) []string { return []string{"FLOCKD_FAKE_MEDIA_SERVER=1"} },
		StartTimeout: 30 * time.Second,
	}
}

func quietLog() *slog.Logger {
	return slog.New(slog.NewTextHandler(os.Stderr, &slog.HandlerOptions{Level: slog.LevelError}))
}

// fakeAdapter runs the fake as the family's "local binary".
func fakeAdapter(t *testing.T, d Descriptor) *Adapter {
	t.Helper()
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	return &Adapter{
		Desc:             d,
		Fetcher:          &llamacpp.Fetcher{Family: d.Family, Binary: d.Binary, BinaryPath: exe},
		Log:              quietLog(),
		ProgressInterval: 40 * time.Millisecond,
	}
}

func writeFiles(t *testing.T, names ...string) map[string]string {
	t.Helper()
	dir := t.TempDir()
	out := map[string]string{}
	for _, name := range names {
		out[name] = filepath.Join(dir, name)
		if err := os.WriteFile(out[name], modelBytes(name), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	return out
}

// modelBytes is a file that is what its name says: a GGUF magic, a
// safetensors header, or just the name for anything else.
func modelBytes(name string) []byte {
	switch strings.ToLower(filepath.Ext(name)) {
	case ".gguf":
		return append([]byte("GGUF\x03\x00\x00\x00"), name...)
	case ".safetensors":
		header := `{"__metadata__":{"name":"` + name + `"}}`
		out := binary.LittleEndian.AppendUint64(nil, uint64(len(header)))
		return append(out, header...)
	}
	return []byte(name)
}

func speechModel(t *testing.T) rt.ModelSpec {
	f := writeFiles(t, "kokoro-v1.0.onnx", "voices-v1.0.bin")
	return rt.ModelSpec{
		ID: "kokoro-82m", Runtime: "fake", Path: f["kokoro-v1.0.onnx"],
		Files:  []rt.ModelFile{{Role: RoleVoices, Path: f["voices-v1.0.bin"]}},
		Speech: &rt.SpeechModel{Voices: []string{"af_heart", "ghost"}, Formats: []string{"wav", "pcm"}, SampleRate: fakeSampleRate},
	}
}

func imageModel(t *testing.T) rt.ModelSpec {
	f := writeFiles(t, "flux1-schnell.safetensors", "ae.safetensors", "clip_l.safetensors")
	return rt.ModelSpec{
		ID: "flux.1-schnell", Runtime: "fake", Path: f["flux1-schnell.safetensors"],
		Files: []rt.ModelFile{{Role: RoleVAE, Path: f["ae.safetensors"]}, {Role: RoleClipL, Path: f["clip_l.safetensors"]}},
		Image: &rt.ImageModel{Sizes: []string{"64x64", "640x480"}, DefaultSize: "64x64", Steps: 4, Guidance: 1, Formats: []string{"png", "jpeg"}},
	}
}

func load(t *testing.T, a *Adapter, m rt.ModelSpec) *instance {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), time.Minute)
	defer cancel()
	inst, err := a.Load(ctx, m, rt.ResourceBudget{})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = inst.Shutdown(context.Background()) })
	return inst.(*instance)
}

func stats(t *testing.T, i *instance) fakeStats {
	t.Helper()
	resp, err := http.Get(i.baseURL + "/debug/stats")
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	var st fakeStats
	if err := json.NewDecoder(resp.Body).Decode(&st); err != nil {
		t.Fatal(err)
	}
	return st
}

func speech(text, voice, format string) rt.CompletionRequest {
	return rt.CompletionRequest{ID: "s", Kind: rt.KindSpeech, Speech: &rt.SpeechRequest{Text: text, Voice: voice, Format: format, Speed: 1.25}}
}

func picture(prompt string, w, h int, format string) rt.CompletionRequest {
	return rt.CompletionRequest{ID: "i", Kind: rt.KindImage, Image: &rt.ImageRequest{
		Prompt: prompt, NegativePrompt: "blurry", Width: w, Height: h, Steps: 4, Guidance: 1, Seed: 7, Format: format}}
}

func drain(t *testing.T, i rt.Instance, req rt.CompletionRequest) (rt.MediaResult, error) {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	stream, err := i.Complete(ctx, req)
	if err != nil {
		return rt.MediaResult{}, err
	}
	return rt.DrainMedia(stream)
}

// The whole path for speech: the server is started with the model's main
// file and its voices file by role, the request is OpenAI's, and the
// audio the runtime wrote comes back byte for byte with its type, its
// sample rate and the usage of the kind.
func TestSpeechEndToEnd(t *testing.T) {
	m := speechModel(t)
	inst := load(t, fakeAdapter(t, fakeFamily()), m)

	st := stats(t, inst)
	for _, want := range [][2]string{{"--model", m.Path}, {"--voices", m.FilePath(RoleVoices)}} {
		at := slices.Index(st.Args, want[0])
		if at < 0 || at+1 >= len(st.Args) || st.Args[at+1] != want[1] {
			t.Errorf("server args %v: want %s %s", st.Args, want[0], want[1])
		}
	}

	text := "Hello from the mesh. ✓"
	res, err := drain(t, inst, speech(text, "af_heart", "wav"))
	if err != nil {
		t.Fatal(err)
	}
	want := rt.PCM16WAV(fakeSpeechPCM(text), fakeSampleRate, 1)
	if !bytes.Equal(res.Data, want) {
		t.Fatalf("audio differs from what the runtime wrote: %d bytes, want %d", len(res.Data), len(want))
	}
	// The runtime called it audio/x-wav; the wire has one name per format.
	if res.MIME != "audio/wav" {
		t.Errorf("mime %q, want audio/wav", res.MIME)
	}
	if res.Info == nil || res.Info.SampleRate != fakeSampleRate {
		t.Errorf("info %+v, want the model's sample rate", res.Info)
	}
	if res.Usage.InputCharacters != 22 || res.Usage.OutputAudioMS != 22*fakeMSPerChar {
		t.Errorf("usage %+v, want 22 characters and %d ms", res.Usage, 22*fakeMSPerChar)
	}

	got := stats(t, inst).LastSpeech
	if got["model"] != "kokoro-82m" || got["input"] != text || got["voice"] != "af_heart" || got["response_format"] != "wav" || got["speed"] != 1.25 {
		t.Errorf("request body the runtime saw: %v", got)
	}
}

// PCM has no header and the runtime sent no Content-Type: the type is the
// requested format's, and the length follows from the model's sample rate.
func TestSpeechPCM(t *testing.T) {
	inst := load(t, fakeAdapter(t, fakeFamily()), speechModel(t))
	res, err := drain(t, inst, speech("0123456789", "af_heart", "pcm"))
	if err != nil {
		t.Fatal(err)
	}
	if res.MIME != "audio/pcm" || res.Usage.OutputAudioMS != 10*fakeMSPerChar || len(res.Data) != len(fakeSpeechPCM("0123456789")) {
		t.Errorf("mime %q, %d ms, %d bytes", res.MIME, res.Usage.OutputAudioMS, len(res.Data))
	}
}

// Audio is relayed while the runtime is still writing it: the first piece
// is out before the runtime has finished the file. And a piece, once
// handed over, is the reader's: what the runtime writes next does not
// change it.
func TestSpeechIsRelayedAsItArrives(t *testing.T) {
	head := rt.PCM16WAV(bytes.Repeat([]byte{0x11}, 4800), fakeSampleRate, 1)
	tail := bytes.Repeat([]byte{0x22}, 4800)
	release := make(chan struct{})
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "audio/wav")
		_, _ = w.Write(head)
		w.(http.Flusher).Flush()
		<-release
		_, _ = w.Write(tail)
	}))
	defer srv.Close()
	inst := direct(srv.URL, fakeFamily(), speechModel(t))

	stream, err := inst.Complete(context.Background(), speech("hi", "af_heart", "wav"))
	if err != nil {
		t.Fatal(err)
	}
	defer stream.Close()
	first := recvData(t, stream)
	if first.MIME != "audio/wav" || len(first.Data) == 0 {
		t.Fatalf("first piece: %d bytes, mime %q", len(first.Data), first.MIME)
	}
	close(release) // only now does the runtime write the rest
	got := [][]byte{first.Data}
	for {
		c, err := stream.Recv()
		if err != nil {
			t.Fatal(err)
		}
		if c.Media != nil && len(c.Media.Data) > 0 {
			got = append(got, c.Media.Data)
		}
		if c.Done {
			if c.Usage == nil || c.Usage.OutputAudioMS != 200 {
				t.Errorf("usage %+v, want 200 ms (9600 bytes of 16-bit mono at 24 kHz)", c.Usage)
			}
			break
		}
	}
	// Joined only now, after every later read: the first piece must still
	// be what the runtime wrote first.
	if all := bytes.Join(got, nil); !bytes.Equal(all, append(append([]byte(nil), head...), tail...)) {
		t.Errorf("relayed %d bytes that are not the file the runtime wrote (%d bytes)", len(all), len(head)+len(tail))
	}
}

// direct is an instance pointed at a server the test runs itself.
func direct(url string, d Descriptor, m rt.ModelSpec) *instance {
	return &instance{desc: d, spec: m, buildID: "test", baseURL: url, client: &http.Client{}, log: quietLog(), progressEvery: 30 * time.Millisecond}
}

// recvData reads up to the first data piece.
func recvData(t *testing.T, stream rt.TokenStream) *rt.MediaPiece {
	t.Helper()
	for {
		c, err := stream.Recv()
		if err != nil {
			t.Fatalf("stream ended before any data: %v", err)
		}
		if c.Err != "" {
			t.Fatalf("stream failed: %s", c.Err)
		}
		if c.Media != nil && len(c.Media.Data) > 0 {
			return c.Media
		}
	}
}

// The whole path for an image: files by role on the command line, the
// OpenAI request with the generation settings, progress while the runtime
// works, then the image the runtime made, checked against the request.
func TestImageEndToEnd(t *testing.T) {
	m := imageModel(t)
	inst := load(t, fakeAdapter(t, fakeFamily("--image-delay", "300ms")), m)

	st := stats(t, inst)
	for _, want := range [][2]string{{"--model", m.Path}, {"--vae", m.FilePath(RoleVAE)}, {"--encoder", m.FilePath(RoleClipL)}} {
		at := slices.Index(st.Args, want[0])
		if at < 0 || at+1 >= len(st.Args) || st.Args[at+1] != want[1] {
			t.Errorf("server args %v: want %s %s", st.Args, want[0], want[1])
		}
	}

	res, err := drain(t, inst, picture("a lighthouse at dusk", 640, 480, "png"))
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(res.Data, fakePNG(640, 480)) {
		t.Fatal("image differs from what the runtime made")
	}
	if res.MIME != "image/png" || res.Info == nil || res.Info.Width != 640 || res.Info.Height != 480 {
		t.Errorf("mime %q info %+v", res.MIME, res.Info)
	}
	if res.Usage.OutputImages != 1 || res.Usage.OutputPixels != 640*480 {
		t.Errorf("usage %+v", res.Usage)
	}
	// 300 ms of silence from the runtime, a progress piece every 40 ms.
	if res.Progress < 3 {
		t.Errorf("%d progress pieces while the runtime worked for 300 ms at one per 40 ms", res.Progress)
	}

	got := stats(t, inst).LastImage
	for key, want := range map[string]any{
		"model": "flux.1-schnell", "prompt": "a lighthouse at dusk", "size": "640x480", "n": 1.0,
		"response_format": "b64_json", "output_format": "png", "seed": 7.0, "steps": 4.0, "guidance": 1.0, "negative_prompt": "blurry",
	} {
		if got[key] != want {
			t.Errorf("request body: %s = %v, want %v", key, got[key], want)
		}
	}
}

// A runtime that only writes PNG still answers a JPEG request: the
// adapter converts. A data: URL in b64_json is read too.
func TestImageFormatIsTheRequestedOne(t *testing.T) {
	inst := load(t, fakeAdapter(t, fakeFamily()), imageModel(t))
	res, err := drain(t, inst, picture("data-url please", 64, 64, "jpeg"))
	if err != nil {
		t.Fatal(err)
	}
	cfg, format, err := image.DecodeConfig(bytes.NewReader(res.Data))
	if err != nil || format != "jpeg" || cfg.Width != 64 || cfg.Height != 64 || res.MIME != "image/jpeg" {
		t.Fatalf("got %s %dx%d (%s), err %v; want a 64x64 jpeg", format, cfg.Width, cfg.Height, res.MIME, err)
	}
}

// What the runtime says about a request it will not serve decides who is
// at fault: 400 and 422 are the input (the same on every node), anything
// else is the runtime failing.
func TestRuntimeRefusalsAndFailures(t *testing.T) {
	a := fakeAdapter(t, fakeFamily())
	voice := load(t, a, speechModel(t))
	img := load(t, a, imageModel(t))
	for name, tc := range map[string]struct {
		inst    rt.Instance
		req     rt.CompletionRequest
		invalid bool
		message string
	}{
		"speech 400":      {voice, speech("hello", "ghost", "wav"), true, "voice ghost not found"},
		"speech 500":      {voice, speech("boom", "af_heart", "wav"), false, "synthesis failed"},
		"image 422":       {img, picture("refuse this", 64, 64, "png"), true, "this prompt cannot be drawn"},
		"image 500":       {img, picture("boom", 64, 64, "png"), false, "CUDA out of memory"},
		"image wrong":     {img, picture("wrong-size", 64, 64, "png"), false, "produced a 8x8 image"},
		"image not image": {img, picture("garbage", 64, 64, "png"), false, "neither PNG nor JPEG"},
	} {
		_, err := drain(t, tc.inst, tc.req)
		if err == nil || rt.IsInvalidInput(err) != tc.invalid || !strings.Contains(err.Error(), tc.message) {
			t.Errorf("%s: err = %v (invalid input %v), want %q with invalid input %v", name, err, rt.IsInvalidInput(err), tc.message, tc.invalid)
		}
	}
	// The runtime's 400 reads as the runtime wrote it, nothing prepended.
	if _, err := drain(t, voice, speech("hello", "ghost", "wav")); err == nil || err.Error() != "voice ghost not found" {
		t.Errorf("refusal message = %v", err)
	}
}

// What the model does not offer never reaches the runtime.
func TestRequestsOutsideTheModelAreRefusedBeforeTheRuntime(t *testing.T) {
	a := fakeAdapter(t, fakeFamily())
	voice := load(t, a, speechModel(t))
	img := load(t, a, imageModel(t))
	if _, err := voice.Complete(context.Background(), speech("hi", "nobody", "wav")); !rt.IsInvalidInput(err) {
		t.Errorf("unknown voice: %v", err)
	}
	if _, err := voice.Complete(context.Background(), speech("hi", "af_heart", "flac")); !rt.IsInvalidInput(err) {
		t.Errorf("format the model does not list: %v", err)
	}
	if _, err := img.Complete(context.Background(), picture("x", 1024, 1024, "png")); !rt.IsInvalidInput(err) {
		t.Errorf("size the model does not list: %v", err)
	}
	if _, err := voice.Complete(context.Background(), picture("x", 64, 64, "png")); err == nil || rt.IsInvalidInput(err) {
		t.Errorf("image request on a speech model: %v", err)
	}
	if _, err := img.Complete(context.Background(), rt.CompletionRequest{Kind: rt.KindChat}); err == nil {
		t.Error("chat request on an image model was served")
	}
	if st := stats(t, voice); st.Speech != 0 {
		t.Errorf("the runtime saw %d speech requests", st.Speech)
	}
	if st := stats(t, img); st.ImageStarted != 0 {
		t.Errorf("the runtime saw %d image requests", st.ImageStarted)
	}
}

func waitFor(t *testing.T, what string, cond func() bool) {
	t.Helper()
	deadline := time.Now().Add(20 * time.Second)
	for !cond() {
		if time.Now().After(deadline) {
			t.Fatalf("timed out waiting for %s", what)
		}
		time.Sleep(20 * time.Millisecond)
	}
}

// Cancelling a request stops it at the runtime: the generation that
// would have run for a minute is aborted there, whether the caller
// closed the stream or its context ended.
func TestCancelStopsTheGenerationAtTheRuntime(t *testing.T) {
	inst := load(t, fakeAdapter(t, fakeFamily("--image-delay", "1m")), imageModel(t))
	for name, cancelBy := range map[string]func(context.CancelFunc, rt.TokenStream){
		"stream closed": func(_ context.CancelFunc, s rt.TokenStream) { _ = s.Close() },
		"context ended": func(cancel context.CancelFunc, _ rt.TokenStream) { cancel() },
	} {
		before := stats(t, inst)
		ctx, cancel := context.WithCancel(context.Background())
		stream, err := inst.Complete(ctx, picture("slow", 64, 64, "png"))
		if err != nil {
			t.Fatal(err)
		}
		waitFor(t, name+": the runtime to start generating", func() bool { return stats(t, inst).ImageStarted == before.ImageStarted+1 })
		// It is working and says so.
		if c, err := stream.Recv(); err != nil || c.Media == nil || len(c.Media.Data) != 0 {
			t.Fatalf("%s: want a progress piece while generating, got %+v, %v", name, c, err)
		}
		cancelBy(cancel, stream)
		waitFor(t, name+": the runtime to abort", func() bool { return stats(t, inst).ImageAborted == before.ImageAborted+1 })
		waitFor(t, name+": the instance to be idle", func() bool {
			st, _ := inst.Health(context.Background())
			return st.QueueDepth == 0
		})
		if st := stats(t, inst); st.ImageFinished != before.ImageFinished {
			t.Errorf("%s: the runtime finished a cancelled generation", name)
		}
		cancel()
		_ = stream.Close()
	}
	// Same server process throughout: a disconnect was enough.
	if inst.sup.Restarts() != 0 {
		t.Errorf("runtime restarted %d times", inst.sup.Restarts())
	}
}

// A deadline is a cancellation like any other.
func TestDeadlineStopsTheGeneration(t *testing.T) {
	inst := load(t, fakeAdapter(t, fakeFamily("--image-delay", "1m")), imageModel(t))
	ctx, cancel := context.WithTimeout(context.Background(), 150*time.Millisecond)
	defer cancel()
	stream, err := inst.Complete(ctx, picture("slow", 64, 64, "png"))
	if err != nil {
		t.Fatal(err)
	}
	defer stream.Close()
	for {
		if _, err := stream.Recv(); err != nil {
			break // the stream ends without a result
		}
	}
	waitFor(t, "the runtime to abort", func() bool { return stats(t, inst).ImageAborted == 1 })
}

// A runtime that finishes a generation whoever is listening is restarted
// when a request is cancelled: that is the only way to stop it. The
// supervisor brings a fresh server up and the model serves again.
func TestCancelRestartsARuntimeThatCannotAbort(t *testing.T) {
	d := fakeFamily("--image-delay", "1m", "--ignore-cancel")
	d.Cancel = CancelRestart
	inst := load(t, fakeAdapter(t, d), imageModel(t))
	first := stats(t, inst).PID

	stream, err := inst.Complete(context.Background(), picture("slow", 64, 64, "png"))
	if err != nil {
		t.Fatal(err)
	}
	waitFor(t, "the runtime to start generating", func() bool { return stats(t, inst).ImageStarted == 1 })
	_ = stream.Close()

	waitFor(t, "a fresh runtime process", func() bool {
		if inst.sup.Restarts() < 1 {
			return false
		}
		resp, err := http.Get(inst.baseURL + "/debug/stats")
		if err != nil {
			return false
		}
		defer resp.Body.Close()
		var st fakeStats
		return json.NewDecoder(resp.Body).Decode(&st) == nil && st.PID != first && st.ImageStarted == 0
	})
}

// A runtime that crashes is restarted and serves again; Health reports
// the restart.
func TestRuntimeCrashIsSurvived(t *testing.T) {
	inst := load(t, fakeAdapter(t, fakeFamily()), speechModel(t))
	if st, _ := inst.Health(context.Background()); !st.Healthy || st.Restarts != 0 || st.ModelID != "kokoro-82m" {
		t.Fatalf("health before the crash: %+v", st)
	}
	if resp, err := http.Get(inst.baseURL + "/debug/die"); err == nil {
		_ = resp.Body.Close()
	}
	waitFor(t, "the runtime to come back", func() bool {
		st, _ := inst.Health(context.Background())
		return st.Healthy && st.Restarts == 1
	})
	if _, err := drain(t, inst, speech("back again", "af_heart", "wav")); err != nil {
		t.Fatalf("after the restart: %v", err)
	}
}

// A model that takes a while to load is waited for; a runtime that dies
// while starting fails the load with its own last words.
func TestLoadWaitsForHealthAndReportsWhyItFailed(t *testing.T) {
	slow := load(t, fakeAdapter(t, fakeFamily("--load-delay", "400ms")), speechModel(t))
	if _, err := drain(t, slow, speech("ready", "af_heart", "wav")); err != nil {
		t.Fatal(err)
	}

	m := speechModel(t)
	m.Files[0].Path += ".gone"
	d := fakeFamily()
	d.StartTimeout = time.Minute // the exit is noticed at once, not at the timeout
	began := time.Now()
	_, err := fakeAdapter(t, d).Load(context.Background(), m, rt.ResourceBudget{})
	if took := time.Since(began); took > 20*time.Second {
		t.Errorf("a runtime that exited while starting was waited for %s", took)
	}
	if err == nil || !strings.Contains(err.Error(), "never became healthy: it exited: exit status 2") || !strings.Contains(err.Error(), "cannot open voices file") {
		t.Fatalf("err = %v, want the failed start with the runtime's own message", err)
	}
	if !strings.HasPrefix(err.Error(), "fake: fake-media never became healthy") {
		t.Errorf("err = %v, want it to name the family and the binary", err)
	}
}

// Shutdown stops the server process.
func TestShutdownStopsTheRuntime(t *testing.T) {
	inst := load(t, fakeAdapter(t, fakeFamily()), speechModel(t))
	if err := inst.Shutdown(context.Background()); err != nil {
		t.Fatal(err)
	}
	if resp, err := http.Get(inst.baseURL + "/health"); err == nil {
		_ = resp.Body.Close()
		t.Fatal("the runtime still answers after Shutdown")
	}
}

// A family serves its kinds and nothing else; a model whose files do not
// give the runtime what it needs is refused with the descriptor's reason.
func TestFamilyServesOnlyItsKinds(t *testing.T) {
	d := fakeFamily()
	d.Kinds = []rt.Kind{rt.KindSpeech}
	a := fakeAdapter(t, d)
	for name, m := range map[string]rt.ModelSpec{
		"an image model on a speech-only family": imageModel(t),
		"a chat model":                           {ID: "llama", Runtime: "fake"},
	} {
		if err := a.SupportsModel(context.Background(), m); err == nil || !strings.Contains(err.Error(), "does not serve") {
			t.Errorf("SupportsModel(%s) = %v", name, err)
		}
		if _, err := a.Load(context.Background(), m, rt.ResourceBudget{}); err == nil {
			t.Errorf("Load(%s) succeeded", name)
		}
	}
	if err := a.SupportsModel(context.Background(), speechModel(t)); err != nil {
		t.Errorf("a speech model: %v", err)
	}

	noVAE := imageModel(t)
	noVAE.Files = noVAE.Files[1:]
	if _, err := fakeAdapter(t, fakeFamily()).Load(context.Background(), noVAE, rt.ResourceBudget{}); err == nil || !strings.HasPrefix(err.Error(), "fake: flux.1-schnell: ") {
		t.Errorf("a model without the file the runtime needs: err = %v", err)
	}
}

// What a descriptor may change about the translation: the endpoint, the
// request body, which answers mean "your input", how the reason is read,
// the health route, and where progress comes from.
func TestDescriptorQuirks(t *testing.T) {
	var gotPath string
	var gotBody map[string]any
	mux := http.NewServeMux()
	mux.HandleFunc("GET /ready", func(w http.ResponseWriter, _ *http.Request) { w.WriteHeader(http.StatusNoContent) })
	mux.HandleFunc("GET /progress", func(w http.ResponseWriter, _ *http.Request) { _, _ = w.Write([]byte("640")) })
	mux.HandleFunc("POST /sdapi/txt2img", func(w http.ResponseWriter, r *http.Request) {
		gotPath = r.URL.Path
		_ = json.NewDecoder(r.Body).Decode(&gotBody)
		if gotBody["prompt"] == "too rude" {
			w.WriteHeader(http.StatusTeapot)
			_, _ = w.Write([]byte(`REFUSED: prompt blocked`))
			return
		}
		time.Sleep(120 * time.Millisecond)
		_, _ = w.Write([]byte(`{"data":[{"b64_json":"` + b64(fakePNG(64, 64)) + `"}]}`))
	})
	srv := httptest.NewServer(mux)
	defer srv.Close()

	d := fakeFamily()
	d.HealthPath = "/ready"
	d.Healthy = func(status int, _ []byte) bool { return status == http.StatusNoContent }
	d.InvalidInput = func(status int, _ []byte) bool { return status == http.StatusTeapot }
	d.ErrorMessage = func(body []byte) string { return strings.TrimPrefix(string(body), "REFUSED: ") }
	d.Image = ImageQuirks{
		Path: "/sdapi/txt2img",
		Body: func(body map[string]any, m rt.ModelSpec, req *rt.ImageRequest) {
			body["cfg_scale"] = req.Guidance
			delete(body, "guidance")
			body["width"], body["height"] = req.Width, req.Height
			delete(body, "size")
			body["checkpoint"] = filepath.Base(m.Path)
		},
		Progress: func(ctx context.Context, c *http.Client, baseURL string) (int, bool) {
			req, _ := http.NewRequestWithContext(ctx, http.MethodGet, baseURL+"/progress", nil)
			resp, err := c.Do(req)
			if err != nil {
				return 0, false
			}
			defer resp.Body.Close()
			raw, _ := io.ReadAll(resp.Body)
			n, err := strconv.Atoi(string(raw))
			return n, err == nil
		},
	}
	inst := direct(srv.URL, d, imageModel(t))

	if st, _ := inst.Health(context.Background()); !st.Healthy {
		t.Error("health does not use the family's route and rule")
	}

	stream, err := inst.Complete(context.Background(), picture("a boat", 64, 64, "png"))
	if err != nil {
		t.Fatal(err)
	}
	var progress []int
	for {
		c, err := stream.Recv()
		if err != nil {
			t.Fatal(err)
		}
		if c.Err != "" {
			t.Fatal(c.Err)
		}
		if c.Media != nil && len(c.Media.Data) == 0 {
			progress = append(progress, c.Media.ProgressPermille)
		}
		if c.Done {
			break
		}
	}
	_ = stream.Close()
	if len(progress) == 0 || progress[len(progress)-1] != 640 {
		t.Errorf("progress = %v, want the runtime's own 640", progress)
	}
	if gotPath != "/sdapi/txt2img" {
		t.Errorf("path %q", gotPath)
	}
	if gotBody["cfg_scale"] != 1.0 || gotBody["width"] != 64.0 || gotBody["checkpoint"] != "flux1-schnell.safetensors" {
		t.Errorf("body after the family's edit: %v", gotBody)
	}
	for _, gone := range []string{"guidance", "size"} {
		if _, ok := gotBody[gone]; ok {
			t.Errorf("body still has %q", gone)
		}
	}

	_, err = drain(t, inst, picture("too rude", 64, 64, "png"))
	if !rt.IsInvalidInput(err) || err.Error() != "prompt blocked" {
		t.Errorf("err = %v, want the family's invalid input with its own message", err)
	}
}

func b64(b []byte) string {
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	_ = enc.Encode(b) // a []byte encodes as a base64 string
	return strings.Trim(strings.TrimSpace(buf.String()), `"`)
}

// A family that takes one request at a time is sent one at a time,
// whatever its request style: the others wait in the adapter.
func TestMaxConcurrentIsHeldByTheAdapter(t *testing.T) {
	d := fakeFamily("--image-delay", "150ms")
	d.MaxConcurrent = 1
	inst := load(t, fakeAdapter(t, d), imageModel(t))
	var wg sync.WaitGroup
	errs := make([]error, 3)
	for n := range errs {
		wg.Add(1)
		go func() {
			defer wg.Done()
			_, errs[n] = drain(t, inst, picture("a boat", 64, 64, "png"))
		}()
	}
	wg.Wait()
	for n, err := range errs {
		if err != nil {
			t.Errorf("request %d: %v", n, err)
		}
	}
	if st := stats(t, inst); st.MaxGenerating != 1 || st.ImageFinished != 3 {
		t.Errorf("most generations at the runtime at once: %d (want 1); finished %d (want 3)", st.MaxGenerating, st.ImageFinished)
	}
}

// The instance says which family and build it runs, for
// CapabilityProfile.runtimes.
func TestInstanceIdentifiesFamilyAndBuild(t *testing.T) {
	inst := load(t, fakeAdapter(t, fakeFamily()), speechModel(t))
	if rt.FamilyOf(inst) != "fake" {
		t.Errorf("family %q", rt.FamilyOf(inst))
	}
	if b, ok := rt.Instance(inst).(rt.BuildIdentified); !ok || b.RuntimeBuildID() != "local-binary" {
		t.Error("the instance does not report the build of a configured local binary")
	}
}
