package localapi

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"image"
	_ "image/jpeg" // registers the JPEG header reader for image.DecodeConfig
	_ "image/png"  // registers the PNG header reader
	"strconv"
	"strings"

	rt "github.com/teraflock/flockd/internal/runtime"
)

// Message content on the local /v1/chat/completions, in the shapes and
// under the limits the mesh gateway applies (control-plane
// internal/gateway/openai.go and images.go; proto design note
// 2026-11-29), so a client written against one works against the other:
//
//   - content is a string, or the OpenAI list of content parts;
//   - text parts are joined with a newline;
//   - an image is an image_url part whose URL is a data: URL. Nothing
//     here fetches a URL either;
//   - PNG or JPEG, at most maxImages per request and maxImageBytes each.
//
// Whether the loaded model can take an image at all is the engine's
// answer (rt.ErrNoImageInput), not decided here.
const (
	maxImages      = 4
	maxImageBytes  = 10 << 20
	maxImagePixels = 36_000_000
	// maxChatBody: the images at their limits as base64, plus room for
	// the text.
	maxChatBody = maxImages*(maxImageBytes/3*4+4) + 8<<20
)

// Codes shared with the gateway.
const (
	codeInvalidContent     = "invalid_content"
	codeUnsupportedContent = "unsupported_content_type"
	codeImageURL           = "image_url_not_supported"
	codeImageType          = "unsupported_image_type"
	codeImageTooLarge      = "image_too_large"
	codeTooManyImages      = "too_many_images"
	codeInvalidImage       = "invalid_image"
)

// UnmarshalJSON accepts content as a string or a list of parts. What
// cannot be served is recorded (problem) rather than failing the decode,
// so the 400 can name the message.
func (m *oaMessage) UnmarshalJSON(b []byte) error {
	var raw struct {
		Role       string          `json:"role"`
		Content    json.RawMessage `json:"content"`
		ToolCalls  json.RawMessage `json:"tool_calls"`
		ToolCallID string          `json:"tool_call_id"`
	}
	if err := json.Unmarshal(b, &raw); err != nil {
		return err
	}
	m.Role = raw.Role
	m.Content, m.parts, m.problem = decodeContent(raw.Content)
	m.toolCalls, m.toolProblem = decodeToolCalls(raw.ToolCalls)
	m.toolCallID = raw.ToolCallID
	return nil
}

// decodeContent reads content in either shape. parts is returned only
// when the content holds an image; problem is "code: message".
func decodeContent(raw json.RawMessage) (text string, parts []rt.ContentPart, problem string) {
	bad := func(code, msg string) (string, []rt.ContentPart, string) { return "", nil, code + ": " + msg }
	trimmed := bytes.TrimSpace(raw)
	switch {
	case len(trimmed) == 0, bytes.Equal(trimmed, []byte("null")):
		return "", nil, ""
	case trimmed[0] == '"':
		if err := json.Unmarshal(trimmed, &text); err != nil {
			return bad(codeInvalidContent, "content is not a valid JSON string")
		}
		return text, nil, ""
	case trimmed[0] != '[':
		return bad(codeInvalidContent, "content must be a string or an array of content parts")
	}
	var in []struct {
		Type     string          `json:"type"`
		Text     *string         `json:"text"`
		ImageURL json.RawMessage `json:"image_url"`
	}
	const needType = `content parts must be objects with a "type", for example {"type":"text","text":"..."}`
	if err := json.Unmarshal(trimmed, &in); err != nil {
		return bad(codeInvalidContent, needType)
	}
	var texts []string
	images := 0
	for _, part := range in {
		switch part.Type {
		case "text", "input_text", "output_text":
			if part.Text == nil {
				return bad(codeInvalidContent, `a "text" content part needs a "text" string`)
			}
			texts = append(texts, *part.Text)
			parts = append(parts, rt.ContentPart{Text: *part.Text})
		case "refusal":
		case "image_url", "input_image":
			if images++; images > maxImages {
				return bad(codeTooManyImages, "a message may carry at most "+strconv.Itoa(maxImages)+" images")
			}
			img, code, msg := decodeImage(part.ImageURL)
			if code != "" {
				return bad(code, msg)
			}
			parts = append(parts, rt.ContentPart{Image: img})
		case "input_audio", "audio":
			return bad(codeUnsupportedContent, "audio input is not supported. Send text only")
		case "file", "input_file":
			return bad(codeUnsupportedContent, "file input is not supported: put the file's text in a text content part")
		case "":
			return bad(codeInvalidContent, needType)
		default:
			return bad(codeUnsupportedContent, "content part type "+strconv.Quote(part.Type)+` is not supported: only "text" and "image_url" parts are`)
		}
	}
	text = strings.Join(texts, "\n")
	if images == 0 {
		return text, nil, ""
	}
	return text, parts, ""
}

// decodeImage turns an image_url value ({"url": "data:..."} or a bare
// string) into the image's bytes, or says why it is refused.
func decodeImage(raw json.RawMessage) (img *rt.Image, code, msg string) {
	var obj struct {
		URL string `json:"url"`
	}
	url := ""
	if err := json.Unmarshal(raw, &obj); err == nil && obj.URL != "" {
		url = obj.URL
	} else if err := json.Unmarshal(raw, &url); err != nil || url == "" {
		return nil, codeInvalidContent, `an "image_url" content part needs {"image_url":{"url":"data:image/png;base64,..."}}`
	}
	url = strings.TrimSpace(url)
	lower := strings.ToLower(url[:min(len(url), 8)])
	switch {
	case strings.HasPrefix(lower, "http://"), strings.HasPrefix(lower, "https://"):
		return nil, codeImageURL, "send the image itself as a data: URL (data:image/png;base64,...): image URLs are not fetched"
	case !strings.HasPrefix(lower, "data:"):
		return nil, codeInvalidImage, "image_url.url must be a data: URL (data:image/png;base64,...)"
	}
	meta, payload, ok := strings.Cut(url[len("data:"):], ",")
	if !ok || !strings.HasSuffix(strings.ToLower(meta), ";base64") {
		return nil, codeInvalidImage, "the image data: URL must be base64 (data:image/png;base64,...)"
	}
	if base64.StdEncoding.DecodedLen(len(payload)) > maxImageBytes+3 {
		return nil, codeImageTooLarge, fmt.Sprintf("image exceeds %d MiB", maxImageBytes>>20)
	}
	data, err := base64.StdEncoding.DecodeString(payload)
	if err != nil {
		if data, err = base64.RawStdEncoding.DecodeString(strings.TrimRight(payload, "=")); err != nil {
			return nil, codeInvalidImage, "the image data: URL is not valid base64"
		}
	}
	if len(data) > maxImageBytes {
		return nil, codeImageTooLarge, fmt.Sprintf("image exceeds %d MiB", maxImageBytes>>20)
	}
	cfg, format, err := image.DecodeConfig(bytes.NewReader(data))
	if err != nil {
		declared, _, _ := strings.Cut(meta, ";")
		if d := strings.ToLower(strings.TrimSpace(declared)); d != "" && d != "image/png" && d != "image/jpeg" && d != "image/jpg" {
			return nil, codeImageType, "image type " + strconv.Quote(d) + " is not supported: send PNG or JPEG"
		}
		return nil, codeInvalidImage, "the image could not be read as PNG or JPEG"
	}
	if cfg.Width <= 0 || cfg.Height <= 0 || cfg.Width > maxImagePixels/cfg.Height {
		return nil, codeImageTooLarge, fmt.Sprintf("image is %d x %d pixels; the limit is %d megapixels", cfg.Width, cfg.Height, maxImagePixels/1_000_000)
	}
	return &rt.Image{Data: data, MIME: "image/" + format}, "", ""
}

// checkContent reports the first message whose content cannot be served,
// and a request with more images than allowed.
func checkContent(msgs []oaMessage) (code, msg string) {
	images := 0
	for i, m := range msgs {
		where := "messages[" + strconv.Itoa(i) + "].content: "
		if m.problem != "" {
			c, text, _ := strings.Cut(m.problem, ": ")
			return c, where + text
		}
		for _, p := range m.parts {
			if p.Image != nil {
				images++
			}
		}
		if images > maxImages {
			return codeTooManyImages, where + "a request may carry at most " + strconv.Itoa(maxImages) + " images"
		}
	}
	return "", ""
}
