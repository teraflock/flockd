package llamacpp

import (
	"bytes"
	"encoding/binary"
	"image"
	"image/color"
	"image/draw"
	"image/png"

	rt "github.com/teraflock/flockd/internal/runtime"
)

// Transparency.
//
// llama-server decodes an image to three channels and throws the fourth
// away: a pixel that was fully transparent becomes whatever colour was
// stored under it, which for most transparent PNGs is black. Dark text on
// a transparent background (a logo, a signature, a screenshot cut out of
// a page) then reaches the model as black on black, and it says the image
// is blank. Reported 2026-11-29: a PNG with an alpha channel came back as
// "the image is blank" where the same picture as a JPEG was read fine.
//
// So a PNG that has transparency is drawn onto white, the background such
// a picture is made to be seen on and the one browsers and viewers give
// it, and sent on as an opaque PNG of the same size. An image with no
// transparency goes as the bytes it came in.

// opaqueImage returns the bytes and type to give the runtime for img:
// img's own, unless it is a PNG with transparency.
func opaqueImage(img *rt.Image) (data []byte, mime string) {
	if img.MIME != "image/png" || !pngMayBeTransparent(img.Data) {
		return img.Data, img.MIME
	}
	src, err := png.Decode(bytes.NewReader(img.Data))
	if err != nil {
		// Not ours to refuse: the runtime gives its own error for a file
		// it cannot read.
		return img.Data, img.MIME
	}
	if o, ok := src.(interface{ Opaque() bool }); ok && o.Opaque() {
		// An alpha channel that is 255 everywhere.
		return img.Data, img.MIME
	}
	b := src.Bounds()
	dst := image.NewRGBA(b)
	draw.Draw(dst, b, image.NewUniform(color.White), image.Point{}, draw.Src)
	draw.Draw(dst, b, src, b.Min, draw.Over)
	var out bytes.Buffer
	// BestSpeed: this goes to a process on the same machine.
	if err := (&png.Encoder{CompressionLevel: png.BestSpeed}).Encode(&out, dst); err != nil {
		return img.Data, img.MIME
	}
	return out.Bytes(), "image/png"
}

// pngMayBeTransparent reads the PNG's header and chunk list, without
// decoding it: true for a colour type with an alpha channel (4, 6) and
// for any other with a tRNS chunk (a palette's transparent entries, or
// one colour named transparent).
func pngMayBeTransparent(data []byte) bool {
	const sig = "\x89PNG\r\n\x1a\n"
	if len(data) < len(sig)+25 || string(data[:len(sig)]) != sig {
		return false
	}
	if string(data[12:16]) != "IHDR" {
		return false
	}
	if ct := data[25]; ct == 4 || ct == 6 {
		return true
	}
	// Chunks: length (4), type (4), data, CRC (4). tRNS comes before IDAT.
	for off := len(sig); off+8 <= len(data); {
		n := int(binary.BigEndian.Uint32(data[off : off+4]))
		switch string(data[off+4 : off+8]) {
		case "tRNS":
			return true
		case "IDAT", "IEND":
			return false
		}
		if n < 0 || off+12+n > len(data) {
			return false
		}
		off += 12 + n
	}
	return false
}
