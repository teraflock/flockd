package llamacpp

import (
	"bytes"
	"context"
	"errors"
	"image"
	"image/color"
	"image/png"
	"io"
	"os"
	"strings"
	"testing"
	"time"

	rt "github.com/teraflock/flockd/internal/runtime"
)

// TestVisionLive runs a real llama-server with a real vision-language
// model and its projector through the adapter's own load sequence, and
// asks it about pictures. It is the check that the request this package
// builds is one the runtime answers from the image. Not run by default
// (it needs ~20 GB of weights); to run it:
//
//	FLOCKD_VISION_LIVE="<llama-server>,<model.gguf>,<mmproj.gguf>" \
//	  go test ./internal/runtime/llamacpp/ -run TestVisionLive -v
//
// Last run 2026-11-29: llamacpp-b11382-3 (darwin/arm64 metal),
// qwen3.6-35b-a3b Q4_K_M with its Q8_0 projector.
func TestVisionLive(t *testing.T) {
	cfg := strings.Split(os.Getenv("FLOCKD_VISION_LIVE"), ",")
	if len(cfg) != 3 {
		t.Skip(`set FLOCKD_VISION_LIVE="<llama-server>,<model.gguf>,<mmproj.gguf>" to run against a real runtime`)
	}
	bin, model, mmproj := cfg[0], cfg[1], cfg[2]
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Minute)
	defer cancel()

	a := &Adapter{Accel: "metal", ContextLength: 8192}
	load := func(projector string) rt.Instance {
		t.Helper()
		inst, err := a.start(ctx, bin, "live", rt.ModelSpec{ID: "vision-live", Path: model, MmprojPath: projector, ContextLength: 8192},
			rt.ResourceBudget{MaxConcurrent: 1})
		if err != nil {
			t.Fatalf("load (projector %q): %v", projector, err)
		}
		t.Cleanup(func() { _ = inst.Shutdown(context.Background()) })
		return inst
	}
	ask := func(inst rt.Instance, img []byte) (answer string, usage rt.Usage) {
		t.Helper()
		ts, err := inst.Complete(ctx, rt.CompletionRequest{
			Kind:   rt.KindChat,
			Params: rt.GenerationParams{Seed: 7, MaxTokens: 1500},
			Messages: []rt.Message{{Role: "user", Content: "What shape and what colour is in this picture? Answer in one short sentence.",
				Parts: []rt.ContentPart{
					{Text: "What shape and what colour is in this picture? Answer in one short sentence."},
					{Image: &rt.Image{Data: img, MIME: "image/png"}},
				}}},
		})
		if err != nil {
			t.Fatalf("complete: %v", err)
		}
		defer ts.Close()
		for {
			c, err := ts.Recv()
			if err != nil {
				if errors.Is(err, io.EOF) {
					return answer, usage
				}
				t.Fatalf("stream: %v", err)
			}
			if c.Err != "" {
				t.Fatalf("runtime error: %s", c.Err)
			}
			answer += c.Delta
			if c.Usage != nil {
				usage = *c.Usage
			}
			if c.Done {
				return answer, usage
			}
		}
	}

	inst := load(mmproj)
	if !rt.TakesImages(inst) {
		t.Fatal("an instance started with its projector does not report image input")
	}
	red, redUsage := ask(inst, shapePNG(t, color.RGBA{220, 20, 20, 255}, color.White, true))
	t.Logf("red circle on white: %q (prompt tokens %d)", strings.TrimSpace(red), redUsage.PromptTokens)
	if l := strings.ToLower(red); !strings.Contains(l, "red") || !strings.Contains(l, "circle") {
		t.Errorf("the model did not see a red circle: %q", red)
	}
	blue, _ := ask(inst, shapePNG(t, color.RGBA{20, 40, 220, 255}, color.RGBA{250, 220, 40, 255}, false))
	t.Logf("blue square on yellow: %q", strings.TrimSpace(blue))
	if l := strings.ToLower(blue); !strings.Contains(l, "blue") || !strings.Contains(l, "square") {
		t.Errorf("the model did not see a blue square: %q", blue)
	}
	// Canaries compare a node's output with a reference's: the same
	// request must give the same output.
	again, againUsage := ask(inst, shapePNG(t, color.RGBA{220, 20, 20, 255}, color.White, true))
	if again != red || againUsage != redUsage {
		t.Errorf("the same request gave a different result:\n%q %+v\n%q %+v", red, redUsage, again, againUsage)
	}
	// The picture costs prompt tokens, and fewer than the control
	// plane's ceiling for it (trust.ImageTokenBound: max(2048, pixels/196)).
	if redUsage.PromptTokens < 50 || redUsage.PromptTokens > 2048 {
		t.Errorf("prompt tokens for a 320x320 picture and one sentence = %d", redUsage.PromptTokens)
	}

	// Without the projector the same weights take no images, say so, and
	// refuse one rather than answer from the text.
	_ = inst.Shutdown(context.Background())
	textOnly := load("")
	if rt.TakesImages(textOnly) {
		t.Fatal("an instance started without a projector reports image input")
	}
	if _, err := textOnly.Complete(ctx, rt.CompletionRequest{Kind: rt.KindChat, Params: rt.GenerationParams{Seed: 7, MaxTokens: 8},
		Messages: []rt.Message{{Role: "user", Content: "x", Parts: []rt.ContentPart{{Image: &rt.Image{Data: []byte("png"), MIME: "image/png"}}}}}}); !errors.Is(err, rt.ErrNoImageInput) {
		t.Fatalf("image to a text-only instance: err = %v, want ErrNoImageInput", err)
	}
}

// shapePNG is a 320x320 picture of a filled circle or square.
func shapePNG(t *testing.T, shape, background color.Color, circle bool) []byte {
	t.Helper()
	img := image.NewRGBA(image.Rect(0, 0, 320, 320))
	for y := 0; y < 320; y++ {
		for x := 0; x < 320; x++ {
			in := x >= 80 && x < 240 && y >= 80 && y < 240
			if circle {
				in = (x-160)*(x-160)+(y-160)*(y-160) < 110*110
			}
			if in {
				img.Set(x, y, shape)
			} else {
				img.Set(x, y, background)
			}
		}
	}
	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}
