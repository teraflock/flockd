package media

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"image"
	"image/jpeg"
	"image/png"
	"io"
	"net/http"
	"strings"

	rt "github.com/teraflock/flockd/internal/runtime"
)

// maxImageResponse bounds the runtime's JSON answer: one image, base64.
// The largest size a catalog lists is a few megapixels; 64 MiB is far
// above any real answer and far below what would hurt the daemon.
const maxImageResponse = 64 << 20

// paint translates an image request into POST /v1/images/generations and
// its JSON answer ({"data":[{"b64_json": ...}]}) into the image file. A
// diffusion runtime answers when the image is done, so the stream carries
// progress pieces until then (run).
func (i *instance) paint(ctx context.Context, req *rt.ImageRequest) (rt.TokenStream, error) {
	if err := i.spec.Image.CheckImage(req); err != nil {
		return nil, err
	}
	if i.desc.Image.Jobs != nil {
		return i.paintJob(ctx, req), nil
	}
	body := map[string]any{
		"model":           i.spec.ID,
		"prompt":          req.Prompt,
		"n":               1,
		"size":            rt.FormatSize(req.Width, req.Height),
		"response_format": "b64_json",
		"output_format":   req.Format,
		"seed":            req.Seed,
		"steps":           req.Steps,
		"guidance":        req.Guidance,
	}
	if req.NegativePrompt != "" {
		body["negative_prompt"] = req.NegativePrompt
	}
	if i.desc.Image.Body != nil {
		i.desc.Image.Body(body, i.spec, req)
	}
	path := i.desc.Image.Path
	if path == "" {
		path = "/v1/images/generations"
	}
	consume := func(ctx context.Context, resp *http.Response, ch chan<- rt.Chunk) (rt.Usage, error) {
		raw, err := io.ReadAll(io.LimitReader(resp.Body, maxImageResponse+1))
		if err != nil {
			return rt.Usage{}, fmt.Errorf("read response: %w", err)
		}
		if len(raw) > maxImageResponse {
			return rt.Usage{}, fmt.Errorf("the runtime's answer is larger than %d MiB", maxImageResponse>>20)
		}
		data, err := imageFromResponse(raw, req)
		if err != nil {
			return rt.Usage{}, err
		}
		w := rt.NewMediaWriter(ctx, ch, rt.MediaMIME(req.Format), &rt.MediaInfo{Width: req.Width, Height: req.Height})
		if !w.Write(data) {
			return rt.Usage{}, ctx.Err()
		}
		return rt.Usage{OutputImages: 1, OutputPixels: int64(req.Width) * int64(req.Height)}, nil
	}
	var progress func(context.Context) (int, bool)
	if p := i.desc.Image.Progress; p != nil {
		progress = func(ctx context.Context) (int, bool) { return p(ctx, i.client, i.baseURL) }
	}
	return i.run(ctx, path, body, consume, progress), nil
}

// imageFromResponse extracts the image from the runtime's answer and
// holds it to the request: a PNG or JPEG of exactly the size asked for,
// in the format asked for. A runtime that only writes PNG is not a
// reason to refuse a JPEG request, so the format is converted here; a
// wrong size is the runtime not doing what it was told, and an error.
func imageFromResponse(raw []byte, req *rt.ImageRequest) ([]byte, error) {
	var out struct {
		Data []struct {
			B64 string `json:"b64_json"`
		} `json:"data"`
	}
	if err := json.Unmarshal(raw, &out); err != nil {
		return nil, fmt.Errorf("the runtime's answer is not JSON: %w", err)
	}
	if len(out.Data) == 0 || out.Data[0].B64 == "" {
		return nil, rt.ErrNoMediaData
	}
	return imageFromBase64(out.Data[0].B64, req)
}

// imageFromBase64 is imageFromResponse for the base64 file itself.
func imageFromBase64(b64 string, req *rt.ImageRequest) ([]byte, error) {
	if b64 == "" {
		return nil, rt.ErrNoMediaData
	}
	// Some servers answer with a data: URL in b64_json.
	if rest, ok := strings.CutPrefix(b64, "data:"); ok {
		if _, payload, found := strings.Cut(rest, ","); found {
			b64 = payload
		}
	}
	data, err := base64.StdEncoding.DecodeString(b64)
	if err != nil {
		if data, err = base64.RawStdEncoding.DecodeString(b64); err != nil {
			return nil, errors.New("the runtime's b64_json is not base64")
		}
	}
	cfg, format, err := image.DecodeConfig(bytes.NewReader(data))
	if err != nil || (format != "png" && format != "jpeg") {
		return nil, errors.New("the runtime's image is neither PNG nor JPEG")
	}
	if cfg.Width != req.Width || cfg.Height != req.Height {
		return nil, fmt.Errorf("the runtime produced a %dx%d image, the request is for %dx%d", cfg.Width, cfg.Height, req.Width, req.Height)
	}
	if format == req.Format {
		return data, nil
	}
	img, _, err := image.Decode(bytes.NewReader(data))
	if err != nil {
		return nil, fmt.Errorf("decode the runtime's %s: %w", format, err)
	}
	var buf bytes.Buffer
	if req.Format == "jpeg" {
		err = jpeg.Encode(&buf, img, &jpeg.Options{Quality: 92})
	} else {
		err = png.Encode(&buf, img)
	}
	if err != nil {
		return nil, fmt.Errorf("encode %s: %w", req.Format, err)
	}
	return buf.Bytes(), nil
}
