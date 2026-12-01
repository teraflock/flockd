package runtime

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"image"
	_ "image/jpeg"
	_ "image/png"
	"strings"
	"testing"
	"time"
)

func loadMedia(t *testing.T, m *MockRuntime, spec ModelSpec) Instance {
	t.Helper()
	inst, err := m.Load(context.Background(), spec, ResourceBudget{})
	if err != nil {
		t.Fatal(err)
	}
	return inst
}

func speechReq(text, voice, format string) CompletionRequest {
	return CompletionRequest{ID: "s1", Kind: KindSpeech, Speech: &SpeechRequest{Text: text, Voice: voice, Format: format, Speed: 1}}
}

func imageReq(w, h int, format string) CompletionRequest {
	return CompletionRequest{ID: "i1", Kind: KindImage, Image: &ImageRequest{
		Prompt: "a lighthouse at dusk", Width: w, Height: h, Steps: 4, Guidance: 1, Seed: 7, Format: format}}
}

// The mock speaks: a valid WAV at the model's sample rate whose length
// follows the text, in more than one piece, with the usage units of the
// kind.
func TestMockSpeechIsValidWAVSizedByTheText(t *testing.T) {
	inst := loadMedia(t, NewMockRuntime(0), MockSpeechSpec())
	short := mustMedia(t, inst, speechReq("Hi there.", "af_heart", "wav"))
	long := mustMedia(t, inst, speechReq(strings.Repeat("Hello from the mesh. ", 20), "af_heart", "wav"))

	for name, res := range map[string]MediaResult{"short": short, "long": long} {
		if res.MIME != "audio/wav" {
			t.Errorf("%s: mime %q", name, res.MIME)
		}
		byteRate, off, ok := WAVFormat(res.Data)
		if !ok || byteRate != 24000*2 || off != 44 {
			t.Fatalf("%s: not the WAV the model declares: byteRate=%d off=%d ok=%v", name, byteRate, off, ok)
		}
		gotMS := (len(res.Data) - off) * 1000 / byteRate
		if gotMS != res.Usage.OutputAudioMS {
			t.Errorf("%s: file holds %d ms, usage says %d", name, gotMS, res.Usage.OutputAudioMS)
		}
		if res.Info == nil || res.Info.SampleRate != 24000 || res.Info.DurationMS != res.Usage.OutputAudioMS {
			t.Errorf("%s: info %+v", name, res.Info)
		}
	}
	if short.Usage.InputCharacters != 9 {
		t.Errorf("input characters = %d, want 9", short.Usage.InputCharacters)
	}
	if long.Usage.OutputAudioMS <= short.Usage.OutputAudioMS*10 {
		t.Errorf("audio does not grow with the text: %d ms vs %d ms", long.Usage.OutputAudioMS, short.Usage.OutputAudioMS)
	}
}

func TestMockSpeechCountsCodePointsAndFollowsSpeed(t *testing.T) {
	inst := loadMedia(t, NewMockRuntime(0), MockSpeechSpec())
	req := speechReq("héllo wörld ✓✓✓✓", "am_adam", "pcm")
	normal := mustMedia(t, inst, req)
	if normal.Usage.InputCharacters != 16 {
		t.Errorf("input characters = %d, want 16 code points (not bytes)", normal.Usage.InputCharacters)
	}
	if normal.MIME != "audio/pcm" || len(normal.Data) != 24000*2*normal.Usage.OutputAudioMS/1000 {
		t.Errorf("pcm: mime %q, %d bytes for %d ms", normal.MIME, len(normal.Data), normal.Usage.OutputAudioMS)
	}
	req.Speech.Speed = 2
	fast := mustMedia(t, inst, req)
	if fast.Usage.OutputAudioMS*2 != normal.Usage.OutputAudioMS {
		t.Errorf("speed 2 gave %d ms, speed 1 %d ms", fast.Usage.OutputAudioMS, normal.Usage.OutputAudioMS)
	}
}

// A voice the model does not have is the input's fault: every node would
// refuse it.
func TestMockSpeechRefusesAnUnknownVoice(t *testing.T) {
	inst := loadMedia(t, NewMockRuntime(0), MockSpeechSpec())
	_, err := inst.Complete(context.Background(), speechReq("Hello.", "nobody", "wav"))
	if !IsInvalidInput(err) || !strings.Contains(err.Error(), "af_heart") {
		t.Fatalf("err = %v, want invalid input naming the voices", err)
	}
	if _, err := inst.Complete(context.Background(), speechReq("Hello.", "af_heart", "mp3")); !IsInvalidInput(err) {
		t.Fatalf("mp3 on a model that lists wav and pcm: err = %v, want invalid input", err)
	}
}

func TestMockImageIsTheRequestedSizeAndFormat(t *testing.T) {
	inst := loadMedia(t, NewMockRuntime(0), MockImageSpec())
	for _, tc := range []struct {
		w, h         int
		format, mime string
	}{{256, 256, "png", "image/png"}, {1024, 1024, "png", "image/png"}, {512, 512, "jpeg", "image/jpeg"}} {
		res := mustMedia(t, inst, imageReq(tc.w, tc.h, tc.format))
		cfg, format, err := image.DecodeConfig(bytes.NewReader(res.Data))
		if err != nil {
			t.Fatalf("%dx%d %s: not an image: %v", tc.w, tc.h, tc.format, err)
		}
		if cfg.Width != tc.w || cfg.Height != tc.h || format != tc.format || res.MIME != tc.mime {
			t.Errorf("got %dx%d %s (%s), want %dx%d %s", cfg.Width, cfg.Height, format, res.MIME, tc.w, tc.h, tc.format)
		}
		if res.Usage.OutputImages != 1 || res.Usage.OutputPixels != int64(tc.w*tc.h) {
			t.Errorf("usage %+v", res.Usage)
		}
		if res.Info == nil || res.Info.Width != tc.w || res.Info.Height != tc.h {
			t.Errorf("info %+v", res.Info)
		}
	}
}

func TestMockImageIsDeterministicForPromptAndSeed(t *testing.T) {
	inst := loadMedia(t, NewMockRuntime(0), MockImageSpec())
	a := mustMedia(t, inst, imageReq(256, 256, "png"))
	b := mustMedia(t, inst, imageReq(256, 256, "png"))
	other := imageReq(256, 256, "png")
	other.Image.Seed = 8
	c := mustMedia(t, inst, other)
	if !bytes.Equal(a.Data, b.Data) {
		t.Error("same prompt and seed gave different images")
	}
	if bytes.Equal(a.Data, c.Data) {
		t.Error("another seed gave the same image")
	}
}

// No piece of a result is larger than the tunnel's bound, and a large
// image really is split.
func TestMediaPiecesAreBounded(t *testing.T) {
	inst := loadMedia(t, NewMockRuntime(0), MockImageSpec())
	stream, err := inst.Complete(context.Background(), imageReq(1024, 1024, "png"))
	if err != nil {
		t.Fatal(err)
	}
	defer stream.Close()
	pieces, firstMIME := 0, ""
	for {
		c, err := stream.Recv()
		if err != nil {
			t.Fatal(err)
		}
		if m := c.Media; m != nil && len(m.Data) > 0 {
			if len(m.Data) > MediaPieceMax {
				t.Fatalf("piece of %d bytes, the bound is %d", len(m.Data), MediaPieceMax)
			}
			if pieces == 0 {
				firstMIME = m.MIME
			} else if m.MIME != "" || m.Info != nil {
				t.Error("mime and info belong on the first data piece only")
			}
			pieces++
		}
		if c.Done {
			break
		}
	}
	if pieces < 2 || firstMIME != "image/png" {
		t.Errorf("pieces = %d (want several), first mime %q", pieces, firstMIME)
	}
}

// A slow generation reports progress before the image, never going back.
func TestMockImageReportsProgressWhileItWorks(t *testing.T) {
	inst := loadMedia(t, &MockRuntime{ImageDelay: 80 * time.Millisecond}, MockImageSpec())
	stream, err := inst.Complete(context.Background(), imageReq(256, 256, "png"))
	if err != nil {
		t.Fatal(err)
	}
	defer stream.Close()
	var progress []int
	sawData := false
	for {
		c, err := stream.Recv()
		if err != nil {
			t.Fatal(err)
		}
		if m := c.Media; m != nil {
			if len(m.Data) == 0 {
				if sawData {
					t.Error("progress after data")
				}
				progress = append(progress, m.ProgressPermille)
			} else {
				sawData = true
			}
		}
		if c.Done {
			break
		}
	}
	if len(progress) != 4 || progress[3] != 1000 {
		t.Fatalf("progress = %v, want one per step up to 1000", progress)
	}
	for n := 1; n < len(progress); n++ {
		if progress[n] < progress[n-1] {
			t.Errorf("progress went back: %v", progress)
		}
	}
}

// A size the model does not produce is refused in the stream, marked as
// the input's fault.
func TestMockImageRefusesAnUnsupportedSizeInTheStream(t *testing.T) {
	inst := loadMedia(t, NewMockRuntime(0), MockImageSpec())
	stream, err := inst.Complete(context.Background(), imageReq(300, 200, "png"))
	if err != nil {
		t.Fatalf("the refusal arrives in the stream, got %v from Complete", err)
	}
	_, err = DrainMedia(stream)
	if !IsInvalidInput(err) || !strings.Contains(err.Error(), "300x200") {
		t.Fatalf("err = %v, want invalid input naming the size", err)
	}
}

// Closing the stream stops the generation: the instance is idle again
// long before the image would have been ready.
func TestMockImageStopsWhenCancelled(t *testing.T) {
	inst := loadMedia(t, &MockRuntime{ImageDelay: time.Minute}, MockImageSpec())
	ctx, cancel := context.WithCancel(context.Background())
	stream, err := inst.Complete(ctx, imageReq(256, 256, "png"))
	if err != nil {
		t.Fatal(err)
	}
	if st, _ := inst.Health(context.Background()); st.QueueDepth != 1 {
		t.Fatalf("queue depth %d while generating, want 1", st.QueueDepth)
	}
	cancel()
	_ = stream.Close()
	deadline := time.Now().Add(5 * time.Second)
	for {
		if st, _ := inst.Health(context.Background()); st.QueueDepth == 0 {
			return
		}
		if time.Now().After(deadline) {
			t.Fatal("generation still running 5s after the request was cancelled")
		}
		time.Sleep(10 * time.Millisecond)
	}
}

// A media model answers its own kind only, and no other model answers a
// media kind.
func TestMockMediaKindsDoNotCross(t *testing.T) {
	speech := loadMedia(t, NewMockRuntime(0), MockSpeechSpec())
	img := loadMedia(t, NewMockRuntime(0), MockImageSpec())
	chat := loadMedia(t, NewMockRuntime(0), ModelSpec{ID: "mock-8b-instruct"})
	chatReq := CompletionRequest{Kind: KindChat, Messages: []Message{{Role: "user", Content: "hi"}}}
	for name, tc := range map[string]struct {
		inst Instance
		req  CompletionRequest
	}{
		"chat on a speech model":   {speech, chatReq},
		"image on a speech model":  {speech, imageReq(256, 256, "png")},
		"speech on an image model": {img, speechReq("Hello.", "af_heart", "wav")},
		"speech on a chat model":   {chat, speechReq("Hello.", "af_heart", "wav")},
		"image on a chat model":    {chat, imageReq(256, 256, "png")},
	} {
		if _, err := tc.inst.Complete(context.Background(), tc.req); err == nil {
			t.Errorf("%s: served", name)
		}
	}
}

func mustMedia(t *testing.T, inst Instance, req CompletionRequest) MediaResult {
	t.Helper()
	stream, err := inst.Complete(context.Background(), req)
	if err != nil {
		t.Fatal(err)
	}
	res, err := DrainMedia(stream)
	if err != nil {
		t.Fatal(err)
	}
	return res
}

func TestParseSize(t *testing.T) {
	for in, want := range map[string][2]int{"1024x1024": {1024, 1024}, "512x768": {512, 768}} {
		w, h, ok := ParseSize(in)
		if !ok || w != want[0] || h != want[1] {
			t.Errorf("ParseSize(%q) = %d, %d, %v", in, w, h, ok)
		}
	}
	for _, bad := range []string{"", "1024", "1024x", "x1024", "1024X1024", "-1x5", "0x5", "01x5", "5x5x5", " 5x5", "99999x5", "1e3x5", "auto"} {
		if _, _, ok := ParseSize(bad); ok {
			t.Errorf("ParseSize(%q) accepted", bad)
		}
	}
}

func TestAudioDurationFromTheFile(t *testing.T) {
	pcm := make([]byte, 24000*2*3/2) // 1.5 s of 16-bit mono at 24 kHz
	if got := AudioDurationMS("pcm", nil, int64(len(pcm)), 24000); got != 1500 {
		t.Errorf("pcm: %d ms, want 1500", got)
	}
	wav := PCM16WAV(pcm, 24000, 1)
	if got := AudioDurationMS("wav", wav[:44], int64(len(wav)), 0); got != 1500 {
		t.Errorf("wav: %d ms, want 1500", got)
	}
	// A WAV whose header disagrees with the model (48 kHz stereo) is
	// measured by its own header.
	stereo := PCM16WAV(make([]byte, 48000*4), 48000, 2)
	if got := AudioDurationMS("wav", stereo[:44], int64(len(stereo)), 24000); got != 1000 {
		t.Errorf("stereo wav: %d ms, want 1000", got)
	}
	if got := AudioDurationMS("mp3", []byte("ID3"), 4096, 24000); got != 0 {
		t.Errorf("mp3: %d ms, want 0 (unknown)", got)
	}
	if got := AudioDurationMS("wav", []byte("not a wav file at all, just some text here....."), 4096, 24000); got != 0 {
		t.Errorf("bad wav: %d ms, want 0", got)
	}
}

func TestModelSpecKinds(t *testing.T) {
	for want, spec := range map[string]ModelSpec{
		ServedChat:      {ID: "c"},
		ServedEmbedding: {ID: "e", Embeddings: true},
		ServedDecision:  {ID: "d", Decision: true},
		ServedSpeech:    MockSpeechSpec(),
		ServedImage:     MockImageSpec(),
	} {
		if got := spec.ServedKind(); got != want {
			t.Errorf("%s: ServedKind = %q, want %q", spec.ID, got, want)
		}
		if spec.Media() != (want == ServedSpeech || want == ServedImage) {
			t.Errorf("%s: Media = %v", spec.ID, spec.Media())
		}
	}
	if (ModelSpec{}).RuntimeFamily() != FamilyLlamaCpp || (ModelSpec{Runtime: "tts"}).RuntimeFamily() != "tts" {
		t.Error("a model that names no runtime is llama.cpp's; one that names one is that family's")
	}
	spec := ModelSpec{Files: []ModelFile{{Role: "vae", Path: "/m/ae.safetensors"}}}
	if spec.FilePath("vae") != "/m/ae.safetensors" || spec.FilePath("voices") != "" {
		t.Error("FilePath does not find files by role")
	}
}

// fakeRuntime records what it was asked to load.
type fakeRuntime struct {
	loaded   []string
	supports error
}

func (f *fakeRuntime) Load(_ context.Context, m ModelSpec, _ ResourceBudget) (Instance, error) {
	f.loaded = append(f.loaded, m.ID)
	return &mockInstance{spec: m}, nil
}

func (f *fakeRuntime) SupportsModel(context.Context, ModelSpec) error { return f.supports }

// A model is loaded by the adapter of its family; one that names none is
// llama.cpp's.
func TestRegistryLoadsByFamily(t *testing.T) {
	llama, tts := &fakeRuntime{}, &fakeRuntime{}
	reg := NewRegistry()
	reg.Register(FamilyLlamaCpp, llama)
	reg.Register("tts", tts)

	for _, spec := range []ModelSpec{{ID: "chat"}, {ID: "voice", Runtime: "tts"}, {ID: "explicit", Runtime: "llamacpp"}} {
		if _, err := reg.Load(context.Background(), spec, ResourceBudget{}); err != nil {
			t.Fatal(err)
		}
	}
	if strings.Join(llama.loaded, ",") != "chat,explicit" || strings.Join(tts.loaded, ",") != "voice" {
		t.Errorf("llamacpp loaded %v, tts loaded %v", llama.loaded, tts.loaded)
	}
	if got := strings.Join(reg.Families(), ","); got != "llamacpp,tts" {
		t.Errorf("families = %s", got)
	}
}

// A model of a family this node does not have is refused, by load and by
// the check that runs before anything is downloaded, with a reason that
// names the family and what the node does run.
func TestRegistryRefusesAFamilyItDoesNotHave(t *testing.T) {
	reg := NewRegistry()
	reg.Register(FamilyLlamaCpp, &fakeRuntime{})
	spec := ModelSpec{ID: "flux", Runtime: "sdcpp"}

	_, err := reg.Load(context.Background(), spec, ResourceBudget{})
	if !errors.Is(err, ErrNoRuntimeFamily) {
		t.Fatalf("Load: err = %v, want ErrNoRuntimeFamily", err)
	}
	err = reg.SupportsModel(context.Background(), spec)
	if !errors.Is(err, ErrNoRuntimeFamily) || !strings.Contains(err.Error(), `"sdcpp"`) || !strings.Contains(err.Error(), "llamacpp") {
		t.Fatalf("SupportsModel: err = %v, want the family and what the node runs", err)
	}
}

// The family's own verdict on a model is the registry's.
func TestRegistryAsksTheFamily(t *testing.T) {
	reg := NewRegistry()
	reg.Register(FamilyLlamaCpp, &fakeRuntime{supports: ErrRuntimeTooOld})
	reg.Register("plain", NewMockRuntime(0)) // no opinion: supported
	if err := reg.SupportsModel(context.Background(), ModelSpec{ID: "d", Decision: true}); !errors.Is(err, ErrRuntimeTooOld) {
		t.Errorf("err = %v, want the family's ErrRuntimeTooOld", err)
	}
	if err := reg.SupportsModel(context.Background(), ModelSpec{ID: "p", Runtime: "plain"}); err != nil {
		t.Errorf("a family with no check: err = %v", err)
	}
}

// bareInstance is an instance from before there were families.
type bareInstance struct{ Instance }

func TestFamilyOfAnInstance(t *testing.T) {
	if got := FamilyOf(bareInstance{}); got != FamilyLlamaCpp {
		t.Errorf("an instance that names no family: %q, want llamacpp", got)
	}
	if got := FamilyOf(&mockInstance{}); got != FamilyMock {
		t.Errorf("the mock: %q, want %q: it must never pass for llama.cpp", got, FamilyMock)
	}
}

// junkWAV is a valid WAV whose first chunk is a 28-byte JUNK chunk: the
// fmt chunk starts at offset 48, and its byte rate ends at offset 68.
func junkWAV() []byte {
	var b bytes.Buffer
	le := func(v any) { _ = binary.Write(&b, binary.LittleEndian, v) }
	b.WriteString("RIFF")
	le(uint32(0))
	b.WriteString("WAVEJUNK")
	le(uint32(28))
	b.Write(make([]byte, 28))
	b.WriteString("fmt ")
	le(uint32(16))
	le(uint16(1))
	le(uint16(1))
	le(uint32(24000))
	le(uint32(48000))
	le(uint16(2))
	le(uint16(16))
	b.WriteString("data")
	le(uint32(4800))
	b.Write(make([]byte, 4800))
	return b.Bytes()
}

// A header cut anywhere says "not readable", never reads past its end;
// and a file with a chunk before fmt is still measured when relayed.
func TestWAVFormatNeverReadsPastTheHeader(t *testing.T) {
	wav := junkWAV()
	for n := 0; n <= 100; n++ {
		byteRate, off, ok := WAVFormat(wav[:n])
		if want := n >= 80; ok != want || (ok && (byteRate != 48000 || off != 80)) {
			t.Errorf("the first %d bytes: byte rate %d, data at %d, ok %v", n, byteRate, off, ok)
		}
	}
	// A chunk size that points far past the header ends the walk.
	huge := append([]byte(nil), wav[:64]...)
	binary.LittleEndian.PutUint32(huge[16:], 0xFFFFFFFF)
	if _, _, ok := WAVFormat(huge); ok {
		t.Error("a chunk of 4 GiB in 64 bytes passed for a header")
	}

	ch := make(chan Chunk, 64)
	usage, err := RelayAudio(context.Background(), ch, bytes.NewReader(wav), "audio/wav",
		&SpeechRequest{Text: "hi", Voice: "v", Format: "wav", Speed: 1}, 24000)
	if err != nil || usage.OutputAudioMS != 100 {
		t.Errorf("a WAV with a chunk before fmt: %+v, %v; want 100 ms", usage, err)
	}
}
