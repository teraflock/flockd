package runtime

import (
	"bytes"
	"context"
	"encoding/binary"
	"fmt"
	"hash/fnv"
	"image"
	"image/color"
	"image/jpeg"
	"image/png"
	"math"
	"math/rand"
	"time"
	"unicode/utf8"
)

// The mock's media fixtures: one speech and one image model, so
// `flockd --standalone --runtime=mock` can demo /v1/audio/speech and
// /v1/images/generations and tests have something to dispatch to.

// MockSpeechSpec is the mock's speech model.
func MockSpeechSpec() ModelSpec {
	return ModelSpec{ID: "mock-speech", Runtime: FamilyMock, Speech: &SpeechModel{
		Voices:     []string{"af_heart", "af_bella", "am_adam"},
		Formats:    []string{"wav", "pcm"},
		SampleRate: 24000,
	}}
}

// MockImageSpec is the mock's image model.
func MockImageSpec() ModelSpec {
	return ModelSpec{ID: "mock-image", Runtime: FamilyMock, Image: &ImageModel{
		Sizes:       []string{"256x256", "512x512", "1024x1024"},
		DefaultSize: "512x512",
		Steps:       4,
		Guidance:    1.0,
		Formats:     []string{"png", "jpeg"},
	}}
}

// mockMSPerChar is how long the mock "speaks" one character at speed 1:
// the length of the audio depends on the text, as real speech does.
const mockMSPerChar = 60

func (i *mockInstance) media(ctx context.Context, req CompletionRequest) (TokenStream, error) {
	want := i.spec.MediaKind()
	if want == 0 || req.Kind != want {
		return nil, fmt.Errorf("mock: %s is a %s model: it does not serve this kind of request", i.spec.ID, i.spec.ServedKind())
	}
	if req.Kind == KindSpeech {
		return i.speak(ctx, req)
	}
	return i.paint(ctx, req)
}

// speak answers a speech request with a tone whose length follows the
// text: valid audio in the requested container, in several pieces, with
// the usage a real runtime would report. A voice or format the model does
// not have is refused before any work, the way a runtime answers 400.
func (i *mockInstance) speak(ctx context.Context, req CompletionRequest) (TokenStream, error) {
	in := req.Speech
	if err := i.spec.Speech.CheckSpeech(in); err != nil {
		return nil, err
	}
	chars := utf8.RuneCountInString(in.Text)
	if chars == 0 {
		return nil, &InvalidInputError{Msg: "mock: nothing to speak"}
	}
	speed := in.Speed
	if speed <= 0 {
		speed = 1
	}
	rate := i.spec.Speech.SampleRate
	ms := max(int(float64(chars*mockMSPerChar)/speed), 100)
	samples := rate * ms / 1000
	pcm := make([]byte, samples*2)
	for n := range samples {
		// A quiet 440 Hz tone, faded at both ends so it does not click.
		env := math.Min(1, math.Min(float64(n), float64(samples-n))/float64(rate/100+1))
		v := int16(6000 * env * math.Sin(2*math.Pi*440*float64(n)/float64(rate)))
		binary.LittleEndian.PutUint16(pcm[n*2:], uint16(v))
	}
	data := pcm
	if in.Format == "wav" {
		data = PCM16WAV(pcm, rate, 1)
	}

	genCtx, cancel := context.WithCancel(ctx)
	ch := make(chan Chunk, 4)
	i.inflight.Add(1)
	go func() {
		defer close(ch)
		defer i.inflight.Add(-1)
		w := NewMediaWriter(genCtx, ch, MediaMIME(in.Format), &MediaInfo{SampleRate: rate, DurationMS: ms})
		// Small pieces, so even a short sentence arrives as a stream.
		const piece = 16 << 10
		for off := 0; off < len(data); off += piece {
			if !w.Write(data[off:min(off+piece, len(data))]) {
				return
			}
		}
		SendChunk(genCtx, ch, Chunk{Done: true, FinishReason: "stop",
			Usage: &Usage{InputCharacters: chars, OutputAudioMS: ms}})
	}()
	return NewChanStream(ch, cancel), nil
}

// paint answers an image request with a valid image of the requested
// size, the same one for the same prompt and seed. The stream opens at
// once and the image comes after ImageDelay, with a progress piece per
// step, the way a diffusion runtime works; a size or format the model
// does not produce is refused in the stream, which is where a runtime's
// own refusal of a media request arrives.
func (i *mockInstance) paint(ctx context.Context, req CompletionRequest) (TokenStream, error) {
	in := req.Image
	genCtx, cancel := context.WithCancel(ctx)
	ch := make(chan Chunk, 4)
	i.inflight.Add(1)
	go func() {
		defer close(ch)
		defer i.inflight.Add(-1)
		if err := i.spec.Image.CheckImage(in); err != nil {
			SendChunk(genCtx, ch, MediaError(err))
			return
		}
		w := NewMediaWriter(genCtx, ch, MediaMIME(in.Format), &MediaInfo{Width: in.Width, Height: in.Height})
		steps := max(in.Steps, 1)
		for step := 1; step <= steps && i.imgDelay > 0; step++ {
			select {
			case <-genCtx.Done():
				return
			case <-time.After(i.imgDelay / time.Duration(steps)):
			}
			if !w.Progress(step * 1000 / steps) {
				return
			}
		}
		data, err := mockImage(in)
		if err != nil {
			SendChunk(genCtx, ch, MediaError(err))
			return
		}
		if !w.Write(data) {
			return
		}
		SendChunk(genCtx, ch, Chunk{Done: true, FinishReason: "stop",
			Usage: &Usage{OutputImages: 1, OutputPixels: int64(in.Width) * int64(in.Height)}})
	}()
	return NewChanStream(ch, cancel), nil
}

// mockImage draws a gradient with seeded grain: deterministic for a
// prompt and seed, and (the grain) large enough as a PNG that a result
// spans several pieces, as a real one does.
func mockImage(in *ImageRequest) ([]byte, error) {
	h := fnv.New64a()
	_, _ = h.Write([]byte(in.Prompt))
	rng := rand.New(rand.NewSource(int64(h.Sum64() ^ in.Seed))) //nolint:gosec // deterministic by design
	base := [3]float64{rng.Float64(), rng.Float64(), rng.Float64()}
	img := image.NewNRGBA(image.Rect(0, 0, in.Width, in.Height))
	for y := range in.Height {
		for x := range in.Width {
			fx, fy := float64(x)/float64(in.Width), float64(y)/float64(in.Height)
			grain := float64(rng.Intn(32))
			img.SetNRGBA(x, y, color.NRGBA{
				R: uint8(base[0]*120 + fx*100 + grain),
				G: uint8(base[1]*120 + fy*100 + grain),
				B: uint8(base[2]*120 + (1-fx)*100 + grain),
				A: 255,
			})
		}
	}
	var buf bytes.Buffer
	var err error
	if in.Format == "jpeg" {
		err = jpeg.Encode(&buf, img, &jpeg.Options{Quality: 90})
	} else {
		err = (&png.Encoder{CompressionLevel: png.BestSpeed}).Encode(&buf, img)
	}
	if err != nil {
		return nil, fmt.Errorf("mock: encode image: %w", err)
	}
	return buf.Bytes(), nil
}
