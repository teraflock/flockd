package tunnel_test

import (
	"bytes"
	"context"
	"crypto/ed25519"
	"crypto/rand"
	"errors"
	"image"
	_ "image/png"
	"slices"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	flockengine "github.com/teraflock/flockd/internal/engine"
	rt "github.com/teraflock/flockd/internal/runtime"
	"github.com/teraflock/flockd/internal/tunnel"
	"github.com/teraflock/flockd/internal/tunnel/fakecoord"
	tunnelv1 "github.com/teraflock/proto/gen/go/flock/tunnel/v1"
	typesv1 "github.com/teraflock/proto/gen/go/flock/types/v1"
)

// mediaHarness is a node with the mock's speech and image models (and a
// chat model) behind the real engine, connected to the fake coordinator.
func mediaHarness(t *testing.T, mock *rt.MockRuntime, opts func(*tunnel.Options)) (*harness, map[string]rt.Instance) {
	t.Helper()
	eng := flockengine.New(nil, nil, nil)
	insts := map[string]rt.Instance{}
	for _, spec := range []rt.ModelSpec{{ID: "chat"}, rt.MockSpeechSpec(), rt.MockImageSpec()} {
		inst, err := mock.Load(context.Background(), spec, rt.ResourceBudget{})
		if err != nil {
			t.Fatal(err)
		}
		insts[spec.ID] = inst
		// One request at a time on a media model, as modelops loads it.
		slots := 0
		if spec.Media() {
			slots = 1
		}
		eng.RegisterSlots(spec, inst, slots)
	}
	h := newHarness(t, func(o *tunnel.Options) {
		o.Engine = eng
		if opts != nil {
			opts(o)
		}
	})
	return h, insts
}

func speechInput(text, voice string) *typesv1.SpeechInput {
	return &typesv1.SpeechInput{Text: text, Voice: voice, Format: "wav", Speed: 1}
}

func imageInput(w, h uint32) *typesv1.ImageInput {
	return &typesv1.ImageInput{Prompt: "a lighthouse at dusk", Width: w, Height: h, Steps: 4, Guidance: 1, Seed: 7, Format: "png"}
}

// media is a whole media answer as the coordinator received it.
type media struct {
	chunks   []*tunnelv1.MediaChunk
	data     []byte
	progress []uint32 // permille of each progress chunk, in order
	last     *tunnelv1.MediaChunk
}

// collectMedia reads an answer to its last chunk, checking what holds
// for every answer: each data piece within the bound, mime and info on
// the first data piece only, progress only before data and never going
// back, exactly one final chunk and nothing after it.
func collectMedia(t *testing.T, chunks <-chan *tunnelv1.MediaChunk, timeout time.Duration) media {
	t.Helper()
	var m media
	deadline := time.After(timeout)
	for {
		select {
		case c, ok := <-chunks:
			if !ok {
				if m.last == nil {
					t.Fatal("media channel closed without a final chunk")
				}
				return m
			}
			if m.last != nil {
				t.Fatalf("chunk after the final one: %+v", c)
			}
			m.chunks = append(m.chunks, c)
			switch {
			case len(c.GetData()) > 0:
				if len(c.GetData()) > rt.MediaPieceMax {
					t.Fatalf("data chunk of %d bytes, the bound is %d", len(c.GetData()), rt.MediaPieceMax)
				}
				first := len(m.data) == 0
				if (c.GetMime() != "") != first || (c.GetInfo() != nil) != first {
					t.Errorf("mime %q / info %v on a data chunk (first=%v)", c.GetMime(), c.GetInfo(), first)
				}
				m.data = append(m.data, c.GetData()...)
			case !c.GetDone() && c.GetError() == "":
				if len(m.data) > 0 {
					t.Error("progress chunk after data")
				}
				if n := len(m.progress); n > 0 && c.GetProgressPermille() < m.progress[n-1] {
					t.Errorf("progress went back: %d after %v", c.GetProgressPermille(), m.progress)
				}
				m.progress = append(m.progress, c.GetProgressPermille())
			}
			if c.GetDone() || c.GetError() != "" {
				m.last = c
			}
		case <-deadline:
			t.Fatalf("timed out collecting media after %d chunks", len(m.chunks))
		}
	}
}

func accepted(t *testing.T, acks <-chan *tunnelv1.DispatchAck) {
	t.Helper()
	select {
	case a := <-acks:
		if !a.GetAccepted() {
			t.Fatalf("dispatch rejected: %s", a.GetRejectReason())
		}
	case <-time.After(5 * time.Second):
		t.Fatal("no dispatch ack")
	}
}

// A speech dispatch is answered with the audio file in pieces: the type
// and sample rate on the first, the usage of the kind on the last.
func TestSpeechDispatch(t *testing.T) {
	h, _ := mediaHarness(t, rt.NewMockRuntime(0), nil)
	text := strings.Repeat("Hello from the mesh. ", 6)
	id, acks, chunks, err := h.coord.DispatchMedia(fakecoord.MediaOpts{ModelID: "mock-speech", Speech: speechInput(text, "af_heart")})
	if err != nil {
		t.Fatal(err)
	}
	accepted(t, acks)
	m := collectMedia(t, chunks, 10*time.Second)
	if m.last.GetError() != "" || !m.last.GetDone() {
		t.Fatalf("last chunk: %+v", m.last)
	}
	first := m.chunks[0]
	if first.GetRequestId() != id || first.GetMime() != "audio/wav" || first.GetInfo().GetSampleRate() != 24000 {
		t.Errorf("first chunk: id %q mime %q info %v", first.GetRequestId(), first.GetMime(), first.GetInfo())
	}
	byteRate, off, ok := rt.WAVFormat(m.data)
	if !ok || byteRate != 48000 {
		t.Fatalf("the pieces do not add up to the WAV: ok=%v byteRate=%d", ok, byteRate)
	}
	u := m.last.GetUsage()
	if u.GetInputCharacters() != 126 || int(u.GetOutputAudioMs()) != (len(m.data)-off)*1000/byteRate || u.GetOutputAudioMs() == 0 {
		t.Errorf("usage %+v for %d bytes of audio", u, len(m.data))
	}
	if u.GetPromptTokens() != 0 || u.GetCompletionTokens() != 0 || u.GetOutputImages() != 0 {
		t.Errorf("usage of other kinds is set: %+v", u)
	}
	if len(m.chunks) < 3 {
		t.Errorf("%d chunks: the audio did not arrive as a stream", len(m.chunks))
	}
}

// An image dispatch: progress while the runtime works, then the image in
// pieces of at most 256 KiB, then its usage.
func TestImageDispatch(t *testing.T) {
	h, _ := mediaHarness(t, &rt.MockRuntime{ImageDelay: 120 * time.Millisecond}, nil)
	_, acks, chunks, err := h.coord.DispatchMedia(fakecoord.MediaOpts{ModelID: "mock-image", Image: imageInput(1024, 1024)})
	if err != nil {
		t.Fatal(err)
	}
	accepted(t, acks)
	m := collectMedia(t, chunks, 20*time.Second)
	if m.last.GetError() != "" {
		t.Fatalf("error: %s", m.last.GetError())
	}
	// The runtime's own progress, one per step.
	if len(m.progress) != 4 || m.progress[3] != 1000 {
		t.Errorf("progress = %v, want the four steps up to 1000", m.progress)
	}
	cfg, format, err := image.DecodeConfig(bytes.NewReader(m.data))
	if err != nil || format != "png" || cfg.Width != 1024 || cfg.Height != 1024 {
		t.Fatalf("the pieces do not add up to the image: %v %s %dx%d", err, format, cfg.Width, cfg.Height)
	}
	dataChunks := 0
	for _, c := range m.chunks {
		if len(c.GetData()) > 0 {
			dataChunks++
		}
	}
	if len(m.data) <= rt.MediaPieceMax || dataChunks < 2 {
		t.Errorf("a %d-byte image went out in %d chunks", len(m.data), dataChunks)
	}
	var firstData *tunnelv1.MediaChunk
	for _, c := range m.chunks {
		if len(c.GetData()) > 0 {
			firstData = c
			break
		}
	}
	if firstData.GetMime() != "image/png" || firstData.GetInfo().GetWidth() != 1024 || firstData.GetInfo().GetHeight() != 1024 {
		t.Errorf("first data chunk: mime %q info %v", firstData.GetMime(), firstData.GetInfo())
	}
	if u := m.last.GetUsage(); u.GetOutputImages() != 1 || u.GetOutputPixels() != 1024*1024 || u.GetInputCharacters() != 0 {
		t.Errorf("usage %+v", u)
	}
}

// silentEngine answers a media request like a runtime that reports
// nothing while it works: Complete itself takes a while (a request
// waiting for the model's slot), then the stream is silent, then one
// oversized piece arrives.
type silentEngine struct {
	wait, silence time.Duration
	piece         int
}

func (e silentEngine) Complete(ctx context.Context, _ rt.CompletionRequest) (rt.TokenStream, error) {
	select {
	case <-time.After(e.wait):
	case <-ctx.Done():
		return nil, ctx.Err()
	}
	ch := make(chan rt.Chunk, 2)
	go func() {
		defer close(ch)
		select {
		case <-time.After(e.silence):
		case <-ctx.Done():
			return
		}
		ch <- rt.Chunk{Media: &rt.MediaPiece{Data: bytes.Repeat([]byte{7}, e.piece), MIME: "image/png", Info: &rt.MediaInfo{Width: 8, Height: 8}}}
		ch <- rt.Chunk{Done: true, Usage: &rt.Usage{OutputImages: 1, OutputPixels: 64}}
	}()
	return rt.NewChanStream(ch, nil), nil
}

// The node says it is working at least every interval while it has sent
// no data, whether the runtime reports progress or not and whether the
// request has reached the runtime or is still waiting for it. And it
// splits a piece larger than a message may carry.
func TestMediaKeepaliveAndSplit(t *testing.T) {
	const interval = 60 * time.Millisecond
	h := newHarness(t, func(o *tunnel.Options) {
		o.Engine = silentEngine{wait: 250 * time.Millisecond, silence: 250 * time.Millisecond, piece: 600 << 10}
		o.MediaProgressInterval = interval
	})
	start := time.Now()
	_, acks, chunks, err := h.coord.DispatchMedia(fakecoord.MediaOpts{ModelID: "any", Image: imageInput(8, 8)})
	if err != nil {
		t.Fatal(err)
	}
	accepted(t, acks)

	// Progress chunks arrive while Complete has not even returned.
	select {
	case c := <-chunks:
		if len(c.GetData()) != 0 || c.GetDone() || c.GetError() != "" || c.GetProgressPermille() != 0 {
			t.Fatalf("first chunk %+v, want a bare progress chunk", c)
		}
		if waited := time.Since(start); waited > 2*time.Second { // generous: a loaded CI machine; the bare progress chunk above is the proof
			t.Fatalf("first progress chunk after %s: the wait for the runtime was silent", waited)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("no progress chunk")
	}
	m := collectMedia(t, chunks, 10*time.Second)
	// 500 ms of silence at one chunk per 60 ms, the first one read above.
	if len(m.progress) < 4 {
		t.Errorf("%d more progress chunks during 500 ms of silence at one per %s", len(m.progress), interval)
	}
	if len(m.data) != 600<<10 {
		t.Fatalf("got %d bytes, want %d", len(m.data), 600<<10)
	}
	sizes := []int{}
	for _, c := range m.chunks {
		if n := len(c.GetData()); n > 0 {
			sizes = append(sizes, n)
		}
	}
	if len(sizes) != 3 || sizes[0] != rt.MediaPieceMax || sizes[1] != rt.MediaPieceMax {
		t.Errorf("a 600 KiB piece went out as %v, want two full chunks and the rest", sizes)
	}
	if !m.last.GetDone() || m.last.GetUsage().GetOutputPixels() != 64 {
		t.Errorf("last chunk %+v", m.last)
	}
}

// piecesEngine answers with data pieces of the given sizes.
type piecesEngine struct{ sizes []int }

func (e piecesEngine) Complete(context.Context, rt.CompletionRequest) (rt.TokenStream, error) {
	ch := make(chan rt.Chunk, len(e.sizes)+1)
	for n, size := range e.sizes {
		p := &rt.MediaPiece{Data: bytes.Repeat([]byte{byte(n + 1)}, size)}
		if n == 0 {
			p.MIME, p.Info = "image/png", &rt.MediaInfo{Width: 8, Height: 8}
		}
		ch <- rt.Chunk{Media: p}
	}
	ch <- rt.Chunk{Done: true, Usage: &rt.Usage{OutputImages: 1}}
	close(ch)
	return rt.NewChanStream(ch, nil), nil
}

// No MediaChunk ever carries more than 256 KiB, at the boundary exactly:
// the coordinator fails a dispatch that sends a larger one. A piece of
// exactly the bound is one chunk; one byte more is two.
func TestMediaChunkNeverExceedsTheBound(t *testing.T) {
	const bound = 256 << 10
	if rt.MediaPieceMax != bound {
		t.Fatalf("MediaPieceMax = %d, the wire's bound is %d", rt.MediaPieceMax, bound)
	}
	sizes := []int{bound, bound + 1, bound - 1, 1, 3*bound + 5, 2 * bound}
	h := newHarness(t, func(o *tunnel.Options) { o.Engine = piecesEngine{sizes: sizes} })
	_, acks, chunks, err := h.coord.DispatchMedia(fakecoord.MediaOpts{ModelID: "any", Image: imageInput(8, 8)})
	if err != nil {
		t.Fatal(err)
	}
	accepted(t, acks)
	m := collectMedia(t, chunks, 10*time.Second) // fails on any chunk over the bound
	var got, want []int
	total := 0
	for _, c := range m.chunks {
		if n := len(c.GetData()); n > 0 {
			got = append(got, n)
		}
	}
	for _, size := range sizes {
		total += size
		for ; size > bound; size -= bound {
			want = append(want, bound)
		}
		want = append(want, size)
	}
	if !slices.Equal(got, want) {
		t.Errorf("chunk sizes %v, want %v", got, want)
	}
	// Every byte arrives, in order.
	off := 0
	for n, size := range sizes {
		if !bytes.Equal(m.data[off:off+size], bytes.Repeat([]byte{byte(n + 1)}, size)) {
			t.Fatalf("piece %d did not arrive whole and in order", n)
		}
		off += size
	}
	if len(m.data) != total || !m.last.GetDone() {
		t.Errorf("got %d bytes of %d, last chunk %+v", len(m.data), total, m.last)
	}
}

// chattyEngine is a runtime that keeps reporting progress after its first
// data piece.
type chattyEngine struct{}

func (chattyEngine) Complete(context.Context, rt.CompletionRequest) (rt.TokenStream, error) {
	ch := make(chan rt.Chunk, 8)
	ch <- rt.Chunk{Media: &rt.MediaPiece{ProgressPermille: 400}}
	ch <- rt.Chunk{Media: &rt.MediaPiece{ProgressPermille: 200}} // going back
	ch <- rt.Chunk{Media: &rt.MediaPiece{Data: []byte("first"), MIME: "audio/wav", Info: &rt.MediaInfo{SampleRate: 24000}}}
	ch <- rt.Chunk{Media: &rt.MediaPiece{ProgressPermille: 900}} // after data
	ch <- rt.Chunk{Media: &rt.MediaPiece{Data: []byte(" second"), MIME: "audio/wav", Info: &rt.MediaInfo{SampleRate: 24000}}}
	ch <- rt.Chunk{Done: true, Usage: &rt.Usage{InputCharacters: 5}}
	close(ch)
	return rt.NewChanStream(ch, nil), nil
}

// The order rules of the wire hold whatever the runtime does: progress
// never goes back, there is none once data flows, and the type rides on
// the first data chunk only.
func TestMediaChunkOrderIsTheTunnels(t *testing.T) {
	h := newHarness(t, func(o *tunnel.Options) { o.Engine = chattyEngine{} })
	_, acks, chunks, err := h.coord.DispatchMedia(fakecoord.MediaOpts{ModelID: "any", Speech: speechInput("Hello", "af_heart")})
	if err != nil {
		t.Fatal(err)
	}
	accepted(t, acks)
	m := collectMedia(t, chunks, 10*time.Second) // fails on progress after data, or a mime on a later chunk
	if len(m.progress) != 2 || m.progress[0] != 400 || m.progress[1] != 400 {
		t.Errorf("progress = %v, want 400 then 400 (never back to 200), and nothing after the data", m.progress)
	}
	if string(m.data) != "first second" || !m.last.GetDone() || m.last.GetUsage().GetInputCharacters() != 5 {
		t.Errorf("data %q, last %+v", m.data, m.last)
	}
}

// What the runtime refuses about the input itself is invalid_input: a
// voice the model does not have (refused before any work) and a size it
// cannot produce (refused in the stream). The answer is one MediaChunk
// with the runtime's reason.
func TestMediaDispatchInvalidInput(t *testing.T) {
	h, _ := mediaHarness(t, rt.NewMockRuntime(0), nil)
	for name, tc := range map[string]struct {
		opts fakecoord.MediaOpts
		want string
	}{
		"unknown voice":    {fakecoord.MediaOpts{ModelID: "mock-speech", Speech: speechInput("Hello.", "nobody")}, "af_heart"},
		"unsupported size": {fakecoord.MediaOpts{ModelID: "mock-image", Image: imageInput(300, 200)}, "300x200"},
	} {
		_, acks, chunks, err := h.coord.DispatchMedia(tc.opts)
		if err != nil {
			t.Fatal(err)
		}
		accepted(t, acks)
		m := collectMedia(t, chunks, 10*time.Second)
		if !m.last.GetInvalidInput() || !strings.Contains(m.last.GetError(), tc.want) || m.last.GetDone() || len(m.data) != 0 {
			t.Errorf("%s: last chunk %+v, want invalid_input with the reason and no data", name, m.last)
		}
	}
}

// Anything else that goes wrong is an error and not the input's fault: a
// model that is not loaded, and a request for a model of another kind.
func TestMediaDispatchErrors(t *testing.T) {
	h, _ := mediaHarness(t, rt.NewMockRuntime(0), nil)
	for name, tc := range map[string]struct {
		opts fakecoord.MediaOpts
		want string
	}{
		"model not loaded":       {fakecoord.MediaOpts{ModelID: "gone", Speech: speechInput("Hello.", "af_heart")}, "not loaded"},
		"speech on a chat model": {fakecoord.MediaOpts{ModelID: "chat", Speech: speechInput("Hello.", "af_heart")}, "use POST /v1/chat/completions"},
		"image on speech model":  {fakecoord.MediaOpts{ModelID: "mock-speech", Image: imageInput(256, 256)}, "use POST /v1/audio/speech"},
	} {
		_, acks, chunks, err := h.coord.DispatchMedia(tc.opts)
		if err != nil {
			t.Fatal(err)
		}
		accepted(t, acks)
		m := collectMedia(t, chunks, 10*time.Second)
		if m.last.GetInvalidInput() || !strings.Contains(m.last.GetError(), tc.want) || m.last.GetDone() {
			t.Errorf("%s: last chunk %+v, want a plain error saying %q", name, m.last, tc.want)
		}
	}
}

func waitIdle(t *testing.T, inst rt.Instance, what string) {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for {
		if st, _ := inst.Health(context.Background()); st.QueueDepth == 0 {
			return
		}
		if time.Now().After(deadline) {
			t.Fatalf("%s: the runtime is still generating", what)
		}
		time.Sleep(10 * time.Millisecond)
	}
}

// A CancelRequest stops the generation at the runtime, and the dispatch
// ends with a chunk that says so.
func TestMediaDispatchCancel(t *testing.T) {
	h, insts := mediaHarness(t, &rt.MockRuntime{ImageDelay: time.Minute}, func(o *tunnel.Options) {
		o.MediaProgressInterval = 40 * time.Millisecond
	})
	id, acks, chunks, err := h.coord.DispatchMedia(fakecoord.MediaOpts{ModelID: "mock-image", Image: imageInput(256, 256)})
	if err != nil {
		t.Fatal(err)
	}
	accepted(t, acks)
	// It is generating (a sign of life arrives), with a minute to go.
	select {
	case c := <-chunks:
		if len(c.GetData()) != 0 || c.GetDone() {
			t.Fatalf("first chunk %+v", c)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("no progress chunk from a running generation")
	}
	if st, _ := insts["mock-image"].Health(context.Background()); st.QueueDepth != 1 {
		t.Fatalf("queue depth %d, want the one generation", st.QueueDepth)
	}
	if err := h.coord.Cancel(id, "client disconnected"); err != nil {
		t.Fatal(err)
	}
	m := collectMedia(t, chunks, 5*time.Second)
	if m.last.GetError() != "cancelled" || m.last.GetInvalidInput() || len(m.data) != 0 {
		t.Errorf("last chunk %+v, want error \"cancelled\"", m.last)
	}
	waitIdle(t, insts["mock-image"], "after the cancel")
}

// The dispatch deadline is a cancellation too.
func TestMediaDispatchDeadline(t *testing.T) {
	h, insts := mediaHarness(t, &rt.MockRuntime{ImageDelay: time.Minute}, nil)
	_, acks, chunks, err := h.coord.DispatchMedia(fakecoord.MediaOpts{
		ModelID: "mock-image", Image: imageInput(256, 256), Deadline: time.Now().Add(150 * time.Millisecond)})
	if err != nil {
		t.Fatal(err)
	}
	accepted(t, acks)
	m := collectMedia(t, chunks, 5*time.Second)
	if m.last.GetError() != "deadline exceeded" {
		t.Errorf("last chunk %+v, want error \"deadline exceeded\"", m.last)
	}
	waitIdle(t, insts["mock-image"], "after the deadline")
}

// captureEngine records the runtime request a dispatch became.
type captureEngine struct {
	got atomic.Pointer[rt.CompletionRequest]
}

func (e *captureEngine) Complete(_ context.Context, req rt.CompletionRequest) (rt.TokenStream, error) {
	e.got.Store(&req)
	return nil, errors.New("captured")
}

// Every field of the wire input reaches the runtime request unchanged.
func TestMediaDispatchCarriesTheInput(t *testing.T) {
	eng := &captureEngine{}
	h := newHarness(t, func(o *tunnel.Options) { o.Engine = eng })
	dispatch := func(opts fakecoord.MediaOpts) rt.CompletionRequest {
		t.Helper()
		_, acks, chunks, err := h.coord.DispatchMedia(opts)
		if err != nil {
			t.Fatal(err)
		}
		accepted(t, acks)
		if m := collectMedia(t, chunks, 5*time.Second); m.last.GetError() != "captured" {
			t.Fatalf("last chunk %+v", m.last)
		}
		return *eng.got.Load()
	}

	req := dispatch(fakecoord.MediaOpts{ModelID: "kokoro-82m", Speech: &typesv1.SpeechInput{
		Text: "Bonjour.", Voice: "ff_siwis", Format: "pcm", Speed: 1.5, Language: "fr-FR"}})
	if req.Kind != rt.KindSpeech || req.Model != "kokoro-82m" || req.Origin != "mesh" || req.Image != nil ||
		*req.Speech != (rt.SpeechRequest{Text: "Bonjour.", Voice: "ff_siwis", Format: "pcm", Speed: 1.5, Language: "fr-FR"}) {
		t.Errorf("speech request: %+v / %+v", req, req.Speech)
	}

	req = dispatch(fakecoord.MediaOpts{ModelID: "flux", Image: &typesv1.ImageInput{
		Prompt: "a boat", NegativePrompt: "blurry", Width: 768, Height: 512, Steps: 4, Guidance: 1, DistilledGuidance: 3.5, Seed: 1 << 40, Format: "jpeg"}})
	if req.Kind != rt.KindImage || req.Speech != nil ||
		*req.Image != (rt.ImageRequest{Prompt: "a boat", NegativePrompt: "blurry", Width: 768, Height: 512, Steps: 4, Guidance: 1, DistilledGuidance: 3.5, Seed: 1 << 40, Format: "jpeg"}) {
		t.Errorf("image request: %+v / %+v", req, req.Image)
	}
}

// The dispatch signature covers the media input like every other field:
// a voice or a size changed after signing is refused before anything runs.
func TestMediaDispatchSignatureCoversInput(t *testing.T) {
	pub, priv, err := ed25519.GenerateKey(rand.Reader)
	if err != nil {
		t.Fatal(err)
	}
	for name, tc := range map[string]struct {
		d      *tunnelv1.DispatchRequest
		tamper func(*tunnelv1.DispatchRequest)
	}{
		"speech": {&tunnelv1.DispatchRequest{RequestId: "r", ModelId: "m", Kind: typesv1.RequestKind_REQUEST_KIND_SPEECH, Speech: speechInput("Hello.", "af_heart")},
			func(d *tunnelv1.DispatchRequest) { d.Speech.Text = "Something else entirely." }},
		"image": {&tunnelv1.DispatchRequest{RequestId: "r", ModelId: "m", Kind: typesv1.RequestKind_REQUEST_KIND_IMAGE, Image: imageInput(512, 512)},
			func(d *tunnelv1.DispatchRequest) { d.Image.Width = 4096 }},
	} {
		if err := tunnel.SignDispatch(priv, tc.d); err != nil {
			t.Fatal(err)
		}
		if err := tunnel.VerifyDispatch(pub, tc.d); err != nil {
			t.Fatalf("%s: a signed dispatch does not verify: %v", name, err)
		}
		tc.tamper(tc.d)
		if err := tunnel.VerifyDispatch(pub, tc.d); !errors.Is(err, tunnel.ErrBadSignature) {
			t.Errorf("%s: a tampered input verified: %v", name, err)
		}
	}

	// And on the live path: rejected at the ack, nothing runs.
	eng := &captureEngine{}
	h := newHarness(t, func(o *tunnel.Options) { o.Engine = eng })
	_, acks, _, err := h.coord.DispatchMedia(fakecoord.MediaOpts{ModelID: "m", Image: imageInput(512, 512),
		Tamper: func(d *tunnelv1.DispatchRequest) { d.Image.Height = 4096 }})
	if err != nil {
		t.Fatal(err)
	}
	select {
	case a := <-acks:
		if a.GetAccepted() || a.GetRejectReason() != "bad-signature" {
			t.Fatalf("ack %+v, want a bad-signature rejection", a)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("no ack")
	}
	if eng.got.Load() != nil {
		t.Error("a dispatch with a bad signature reached the engine")
	}
}

// A second image request waits for the model's one slot; while it waits
// the coordinator keeps hearing that the node is alive, and both get
// their image.
func TestQueuedMediaDispatchStaysAlive(t *testing.T) {
	h, _ := mediaHarness(t, &rt.MockRuntime{ImageDelay: 400 * time.Millisecond}, func(o *tunnel.Options) {
		o.MediaProgressInterval = 50 * time.Millisecond
	})
	_, acks1, chunks1, err := h.coord.DispatchMedia(fakecoord.MediaOpts{ModelID: "mock-image", Image: imageInput(256, 256)})
	if err != nil {
		t.Fatal(err)
	}
	accepted(t, acks1)
	_, acks2, chunks2, err := h.coord.DispatchMedia(fakecoord.MediaOpts{ModelID: "mock-image", Image: imageInput(256, 256)})
	if err != nil {
		t.Fatal(err)
	}
	accepted(t, acks2)
	first, second := collectMedia(t, chunks1, 20*time.Second), collectMedia(t, chunks2, 20*time.Second)
	if first.last.GetError() != "" || second.last.GetError() != "" || !bytes.Equal(first.data, second.data) || len(first.data) == 0 {
		t.Fatalf("results: %q / %q, %d / %d bytes", first.last.GetError(), second.last.GetError(), len(first.data), len(second.data))
	}
	// The second one waited ~400 ms for the slot and then generated for
	// ~400 ms: with a chunk at least every 75 ms it cannot have fewer.
	if len(second.progress) < 8 {
		t.Errorf("the queued dispatch sent %d progress chunks in ~800 ms", len(second.progress))
	}
}
