package llamacpp

import (
	"bytes"
	"image"
	"image/color"
	"image/png"
	"testing"

	rt "github.com/teraflock/flockd/internal/runtime"
)

func encodePNG(t *testing.T, img image.Image) []byte {
	t.Helper()
	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}

func decodePNG(t *testing.T, data []byte) image.Image {
	t.Helper()
	img, err := png.Decode(bytes.NewReader(data))
	if err != nil {
		t.Fatal(err)
	}
	return img
}

func rgbAt(img image.Image, x, y int) [4]uint8 {
	c := color.NRGBAModel.Convert(img.At(x, y)).(color.NRGBA)
	return [4]uint8{c.R, c.G, c.B, c.A}
}

// The report: dark text on a transparent background read as "the image is
// blank". llama-server keeps the colour stored under a transparent pixel
// (black, usually) and drops the alpha, so the model saw black on black.
// Such a PNG is drawn onto white before it goes to the runtime.
func TestATransparentPNGIsDrawnOntoWhite(t *testing.T) {
	src := image.NewNRGBA(image.Rect(0, 0, 4, 2))
	// Everything transparent black, as an editor leaves an empty canvas.
	src.SetNRGBA(1, 0, color.NRGBA{A: 255})                     // an opaque black pixel (the text)
	src.SetNRGBA(2, 0, color.NRGBA{R: 255, A: 255})             // opaque red
	src.SetNRGBA(3, 0, color.NRGBA{R: 0, G: 0, B: 0, A: 128})   // half-transparent black
	src.SetNRGBA(0, 1, color.NRGBA{R: 10, G: 200, B: 30, A: 0}) // transparent, with a colour under it
	in := &rt.Image{Data: encodePNG(t, src), MIME: "image/png"}

	data, mime := opaqueImage(in)
	if mime != "image/png" {
		t.Fatalf("mime = %q", mime)
	}
	out := decodePNG(t, data)
	if out.Bounds() != src.Bounds() {
		t.Fatalf("size changed: %v -> %v", src.Bounds(), out.Bounds())
	}
	if o, ok := out.(interface{ Opaque() bool }); !ok || !o.Opaque() {
		t.Fatal("the result still has transparency")
	}
	if pngMayBeTransparent(data) {
		t.Error("the result is still a PNG with an alpha channel")
	}
	for _, c := range []struct {
		x, y int
		want [4]uint8
		what string
	}{
		{0, 0, [4]uint8{255, 255, 255, 255}, "a transparent pixel is white, not the black stored under it"},
		{1, 0, [4]uint8{0, 0, 0, 255}, "opaque black stays black"},
		{2, 0, [4]uint8{255, 0, 0, 255}, "opaque red stays red"},
		{0, 1, [4]uint8{255, 255, 255, 255}, "a transparent pixel's hidden colour does not show"},
	} {
		if got := rgbAt(out, c.x, c.y); got != c.want {
			t.Errorf("(%d,%d) = %v, want %v: %s", c.x, c.y, got, c.want, c.what)
		}
	}
	// Half-transparent black over white is mid grey.
	if got := rgbAt(out, 3, 0); got[0] < 120 || got[0] > 135 || got[0] != got[1] || got[1] != got[2] || got[3] != 255 {
		t.Errorf("half-transparent black over white = %v, want mid grey", got)
	}
}

// A palette PNG says which entries are transparent in a tRNS chunk; it
// has no alpha channel in its header.
func TestAPalettePNGWithTransparencyIsDrawnOntoWhite(t *testing.T) {
	pal := color.Palette{color.NRGBA{A: 0}, color.NRGBA{A: 255}}
	src := image.NewPaletted(image.Rect(0, 0, 2, 1), pal)
	src.SetColorIndex(1, 0, 1)
	raw := encodePNG(t, src)
	if !pngMayBeTransparent(raw) {
		t.Fatal("a palette PNG with a transparent entry was not recognised")
	}
	data, _ := opaqueImage(&rt.Image{Data: raw, MIME: "image/png"})
	out := decodePNG(t, data)
	if got := rgbAt(out, 0, 0); got != [4]uint8{255, 255, 255, 255} {
		t.Errorf("transparent palette entry = %v, want white", got)
	}
	if got := rgbAt(out, 1, 0); got != [4]uint8{0, 0, 0, 255} {
		t.Errorf("opaque palette entry = %v, want black", got)
	}
}

// Everything else goes to the runtime as the bytes it came in: nothing is
// decoded or re-encoded that does not need to be.
func TestAnImageWithoutTransparencyIsSentAsItCame(t *testing.T) {
	rgb := image.NewRGBA(image.Rect(0, 0, 3, 3))
	for i := range rgb.Pix {
		rgb.Pix[i] = 255
	}
	opaqueRGBA := image.NewNRGBA(image.Rect(0, 0, 3, 3))
	for i := 3; i < len(opaqueRGBA.Pix); i += 4 {
		opaqueRGBA.Pix[i] = 255
	}
	// Force an alpha channel into the file although every pixel is opaque.
	opaqueRGBA.SetNRGBA(0, 0, color.NRGBA{R: 1, G: 2, B: 3, A: 255})
	for name, img := range map[string]*rt.Image{
		"an RGB PNG":                     {Data: encodePNG(t, rgb), MIME: "image/png"},
		"a JPEG":                         {Data: []byte{0xff, 0xd8, 0xff, 0xe0, 1, 2, 3}, MIME: "image/jpeg"},
		"a file that is not a PNG":       {Data: []byte("not an image at all, but labelled as one"), MIME: "image/png"},
		"a PNG cut off after its header": {Data: encodePNG(t, image.NewNRGBA(image.Rect(0, 0, 8, 8)))[:40], MIME: "image/png"},
	} {
		data, mime := opaqueImage(img)
		if !bytes.Equal(data, img.Data) || mime != img.MIME {
			t.Errorf("%s was changed", name)
		}
	}
	// An alpha channel that is 255 everywhere: decoded to find that out,
	// then sent as it came.
	raw := encodePNG(t, &forcedAlpha{opaqueRGBA})
	if data, _ := opaqueImage(&rt.Image{Data: raw, MIME: "image/png"}); !bytes.Equal(data, raw) {
		t.Error("a PNG whose alpha channel is fully opaque was re-encoded")
	}
}

// forcedAlpha hides Opaque from the PNG encoder, which would otherwise
// write an image with no transparent pixel as RGB.
type forcedAlpha struct{ *image.NRGBA }

func (forcedAlpha) Opaque() bool { return false }

// The same picture gives the same bytes every time: a canary reference
// that flattens the same file hands its runtime the same pixels.
func TestFlatteningIsDeterministic(t *testing.T) {
	src := image.NewNRGBA(image.Rect(0, 0, 16, 16))
	for i := 0; i < len(src.Pix); i += 4 {
		src.Pix[i], src.Pix[i+1], src.Pix[i+2], src.Pix[i+3] = uint8(i), uint8(i*3), uint8(i*7), uint8(i*5)
	}
	in := &rt.Image{Data: encodePNG(t, src), MIME: "image/png"}
	a, _ := opaqueImage(in)
	b, _ := opaqueImage(in)
	if !bytes.Equal(a, b) {
		t.Fatal("two runs gave different bytes")
	}
}
