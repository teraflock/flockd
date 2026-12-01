package localapi

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math/rand"
	"net/http"
	"slices"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/teraflock/flockd/internal/engine"
	"github.com/teraflock/flockd/internal/governor"
	rt "github.com/teraflock/flockd/internal/runtime"
)

// ---- POST /v1/audio/speech, POST /v1/images/generations ----
//
// Media output: the result is a file. Both endpoints are OpenAI's, with
// the limits, defaults, extensions and error codes of the mesh gateway
// (proto design note 2026-11-30-media-output), so a client written
// against one works against the other. What a request may ask for comes
// from the model's catalog entry: its voices and formats, or its sizes.
//
// The validation mirrors the gateway's (control-plane
// internal/gateway/media.go) check for check: the same order, the same
// statuses, codes and `param`, the same wording of each message. What
// differs is what only a gateway has: accounts, tiers, capacity.

// The limits of the public contract.
const (
	maxSpeechInput = 4096 // Unicode code points
	maxImagePrompt = 4000 // Unicode code points
	minSpeechSpeed = 0.25
	maxSpeechSpeed = 4.0
	maxMediaBody   = 1 << 20 // far above the longest valid request
)

// maxSeed is the largest seed: 2^53-1, which every JSON client reads
// back exactly. A seed picked here is in 1..maxSeed (never 0), and one a
// request gives must be too.
const maxSeed = 1<<53 - 1

// speechWriteTimeout is how long one write of audio to the client may
// take. A client that stops reading must not hold the model's one slot
// for as long as it likes: when a write is not taken in this time the
// response is dropped and the request is stopped at the runtime. A var
// so tests can shorten it.
var speechWriteTimeout = 30 * time.Second

// servedModel is what the node knows about a model a request names: what
// it is served for and, for a media model, what it offers.
type servedModel struct {
	kind   string
	speech *rt.SpeechModel
	image  *rt.ImageModel
}

// servedModel looks id up among the loaded models, then among the catalog
// entries of models on disk (complete loads those on demand). ok is false
// for anything else: a model this node cannot serve right now.
func (s *Server) servedModel(ctx context.Context, id string) (servedModel, bool) {
	for _, m := range s.deps.Engine.Models() {
		if m.Spec.ID == id {
			return servedModel{kind: m.Spec.ServedKind(), speech: m.Spec.Speech, image: m.Spec.Image}, true
		}
	}
	if s.deps.ModelOps == nil || s.deps.Models == nil || !s.deps.Models.Has(id) {
		return servedModel{}, false
	}
	entry, ok, err := s.deps.ModelOps.Lookup(ctx, id)
	if err != nil || !ok {
		return servedModel{}, false
	}
	return servedModel{kind: entry.ServedKind(), speech: entry.SpeechModel(), image: entry.ImageModel()}, true
}

// mediaModel resolves the model of a media request and holds it to the
// kind the endpoint serves. Anything else is a 404 `model_not_found`
// that, for a model of another kind, names the endpoint that serves it.
func (s *Server) mediaModel(w http.ResponseWriter, r *http.Request, name, kind string) (string, servedModel, bool) {
	if name == "" {
		writeParamError(w, http.StatusBadRequest, "", "model", "model is required: the id or flock/ alias of a model of kind "+kind)
		return "", servedModel{}, false
	}
	id := s.resolveModel(r.Context(), name)
	m, known := s.servedModel(r.Context(), id)
	switch {
	case !known:
		writeAPIError(w, http.StatusNotFound, "invalid_request_error", "model_not_found",
			fmt.Sprintf("model %q is not available on this node (GET /v1/models lists what is loaded)", name))
		return "", servedModel{}, false
	case m.kind != kind || (kind == rt.ServedSpeech && m.speech == nil) || (kind == rt.ServedImage && m.image == nil):
		// The name as the caller wrote it, like the gateway.
		writeAPIError(w, http.StatusNotFound, "invalid_request_error", "model_not_found", engine.WrongKindError(name, m.kind).Error())
		return "", servedModel{}, false
	}
	return id, m, true
}

// writeParamError is a 400-class error that names the field at fault
// (`param`) and, where the contract has one, a code to switch on.
func writeParamError(w http.ResponseWriter, status int, code, param, msg string) {
	var e oaError
	e.Error.Message = msg
	e.Error.Type = "invalid_request_error"
	e.Error.Code = code
	e.Error.Param = param
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(e)
}

// decodeMediaBody reads a JSON request body. Bytes that are not UTF-8
// are refused rather than silently replaced: the text is what would be
// billed on the mesh, and what a runtime is given.
func decodeMediaBody(w http.ResponseWriter, r *http.Request, into any) bool {
	body, err := io.ReadAll(http.MaxBytesReader(w, r.Body, maxMediaBody))
	if err != nil {
		var tooLarge *http.MaxBytesError
		if errors.As(err, &tooLarge) {
			writeOpenAIError(w, http.StatusRequestEntityTooLarge, "invalid_request_error", "request body exceeds 1 MiB")
			return false
		}
		writeOpenAIError(w, http.StatusBadRequest, "invalid_request_error", "invalid request body")
		return false
	}
	if !utf8.Valid(body) || json.Unmarshal(body, into) != nil {
		writeOpenAIError(w, http.StatusBadRequest, "invalid_request_error", "invalid request body")
		return false
	}
	return true
}

// writeMediaError maps a failed media request onto the public statuses.
func writeMediaError(w http.ResponseWriter, err error) {
	var nse governor.ErrNotServing
	switch {
	case rt.IsInvalidInput(err):
		// The runtime refused the input itself: another node would too.
		writeAPIError(w, http.StatusUnprocessableEntity, "invalid_request_error", "invalid_input", "input rejected by the model: "+err.Error())
	case errors.As(err, &nse):
		writeOpenAIError(w, http.StatusServiceUnavailable, "server_error",
			fmt.Sprintf("node is not serving right now (%s); retry shortly", nse.State))
	case errors.Is(err, engine.ErrWrongKind), errors.Is(err, engine.ErrDecisionModel), errors.Is(err, engine.ErrModelNotFound):
		writeAPIError(w, http.StatusNotFound, "invalid_request_error", "model_not_found", err.Error())
	default:
		writeOpenAIError(w, http.StatusInternalServerError, "server_error", err.Error())
	}
}

// chunkError is the error a stream's final chunk reports.
func chunkError(c rt.Chunk) error {
	if c.InvalidInput {
		return &rt.InvalidInputError{Msg: c.Err}
	}
	return errors.New(c.Err)
}

type speechRequest struct {
	Model          string   `json:"model"`
	Input          string   `json:"input"`
	Voice          string   `json:"voice"`
	ResponseFormat string   `json:"response_format"`
	Speed          *float64 `json:"speed"`
}

// defaultSpeechFormat is the format of a request that names none: mp3
// when the model produces it, else wav (else, for a model that produces
// neither, the first it lists).
func defaultSpeechFormat(formats []string) string {
	for _, f := range []string{"mp3", "wav"} {
		if slices.Contains(formats, f) {
			return f
		}
	}
	if len(formats) > 0 {
		return formats[0]
	}
	return "wav"
}

func (s *Server) handleAudioSpeech(w http.ResponseWriter, r *http.Request) {
	var req speechRequest
	if !decodeMediaBody(w, r, &req) {
		return
	}
	id, model, ok := s.mediaModel(w, r, req.Model, rt.ServedSpeech)
	if !ok {
		return
	}
	switch n := utf8.RuneCountInString(req.Input); {
	case strings.TrimSpace(req.Input) == "":
		// White space only is no text either: a speech runtime answers it
		// with a stretch of silence, which nobody asked for.
		writeParamError(w, http.StatusBadRequest, "", "input", "input is required: the text to speak, 1 to 4096 characters")
		return
	case n > maxSpeechInput:
		writeParamError(w, http.StatusBadRequest, "input_too_long", "input",
			fmt.Sprintf("input is %d characters; the limit is %d", n, maxSpeechInput))
		return
	}
	if !slices.Contains(model.speech.Voices, req.Voice) {
		msg := fmt.Sprintf("voice %q is not one of %s's voices: %s", req.Voice, id, strings.Join(model.speech.Voices, ", "))
		if req.Voice == "" {
			msg = "voice is required: one of " + strings.Join(model.speech.Voices, ", ")
		}
		writeParamError(w, http.StatusBadRequest, "invalid_voice", "voice", msg)
		return
	}
	format := req.ResponseFormat
	if format == "" {
		format = defaultSpeechFormat(model.speech.Formats)
	}
	if !slices.Contains(model.speech.Formats, format) {
		writeParamError(w, http.StatusBadRequest, "unsupported_format", "response_format",
			fmt.Sprintf("response_format %q is not served by %s: one of %s", format, id, strings.Join(model.speech.Formats, ", ")))
		return
	}
	speed := 1.0
	if req.Speed != nil {
		speed = *req.Speed
	}
	if speed < minSpeechSpeed || speed > maxSpeechSpeed {
		writeParamError(w, http.StatusBadRequest, "invalid_speed", "speed", "speed must be between 0.25 and 4.0")
		return
	}

	creq := rt.CompletionRequest{
		ID: newRequestID(), Model: id, Kind: rt.KindSpeech,
		Speech: &rt.SpeechRequest{Text: req.Input, Voice: req.Voice, Format: format, Speed: speed},
	}
	// r.Context ends when the client goes away: the stream is closed and
	// the runtime stops speaking to nobody.
	stream, err := s.complete(r.Context(), creq)
	if err != nil {
		writeMediaError(w, err)
		return
	}
	defer stream.Close()

	// Nothing is written until the first piece of audio is in hand, so a
	// refusal or a failure before it is still an ordinary error response.
	// After it, the body is the file: a failure can only cut it short.
	started := false
	fl, _ := w.(http.Flusher)
	rc := http.NewResponseController(w)
	for {
		chunk, rerr := stream.Recv()
		if rerr == nil && chunk.Err != "" {
			rerr = chunkError(chunk)
		}
		if rerr != nil {
			if started {
				// Abort the connection rather than end the body cleanly: a
				// client must be able to tell half a file from a whole one.
				panic(http.ErrAbortHandler)
			}
			if errors.Is(rerr, io.EOF) {
				rerr = errors.New("the runtime produced no audio")
			}
			writeMediaError(w, rerr)
			return
		}
		if p := chunk.Media; p != nil && len(p.Data) > 0 {
			if !started {
				s.mediaHeaders(w, creq.ID)
				// The type of the format that was asked for, never what
				// the runtime says it sent.
				w.Header().Set("Content-Type", rt.MediaMIME(format))
				w.WriteHeader(http.StatusOK)
				started = true
			}
			// Each write has its own deadline (where the connection can
			// have one): see speechWriteTimeout.
			_ = rc.SetWriteDeadline(time.Now().Add(speechWriteTimeout))
			if _, err := w.Write(p.Data); err != nil {
				// The client is gone, or is not taking the bytes. Either
				// way: stop (closing the stream stops the runtime) and
				// cut the connection rather than leave a short file.
				panic(http.ErrAbortHandler)
			}
			if fl != nil {
				fl.Flush()
			}
		}
		if chunk.Done {
			if !started {
				writeMediaError(w, errors.New("the runtime produced no audio"))
			}
			return
		}
	}
}

// mediaHeaders names the request and the node that served it.
func (s *Server) mediaHeaders(w http.ResponseWriter, requestID string) {
	w.Header().Set("X-Flock-Request-Id", requestID)
	node := s.deps.NodeID
	if s.deps.Mesh != nil {
		if ms := s.deps.Mesh(); ms.NodeID != "" {
			node = ms.NodeID
		}
	}
	if node != "" {
		w.Header().Set("X-Flock-Node", node)
	}
}

type imageRequest struct {
	Model          string   `json:"model"`
	Prompt         string   `json:"prompt"`
	Size           string   `json:"size"`
	N              *float64 `json:"n"`
	ResponseFormat string   `json:"response_format"`
	Seed           *uint64  `json:"seed"`
	NegativePrompt string   `json:"negative_prompt"`
	OutputFormat   string   `json:"output_format"`
}

// defaultImageFormat is the format of an image request that names none:
// png when the model produces it, else the first it lists.
func defaultImageFormat(formats []string) string {
	if slices.Contains(formats, "png") || len(formats) == 0 {
		return "png"
	}
	return formats[0]
}

func (s *Server) handleImageGenerations(w http.ResponseWriter, r *http.Request) {
	var req imageRequest
	if !decodeMediaBody(w, r, &req) {
		return
	}
	id, model, ok := s.mediaModel(w, r, req.Model, rt.ServedImage)
	if !ok {
		return
	}
	switch n := utf8.RuneCountInString(req.Prompt); {
	case n == 0:
		writeParamError(w, http.StatusBadRequest, "", "prompt", "prompt is required: 1 to 4000 characters")
		return
	case n > maxImagePrompt:
		writeParamError(w, http.StatusBadRequest, "prompt_too_long", "prompt",
			fmt.Sprintf("prompt is %d characters; the limit is %d", n, maxImagePrompt))
		return
	}
	// The negative prompt reaches the runtime like the prompt; it gets
	// the same bound.
	if n := utf8.RuneCountInString(req.NegativePrompt); n > maxImagePrompt {
		writeParamError(w, http.StatusBadRequest, "prompt_too_long", "negative_prompt",
			fmt.Sprintf("negative_prompt is %d characters; the limit is %d", n, maxImagePrompt))
		return
	}
	size := model.image.DefaultSize
	if req.Size != "" {
		size = req.Size
	}
	width, height, sizeOK := rt.ParseSize(size)
	if !sizeOK || !slices.Contains(model.image.Sizes, size) {
		writeParamError(w, http.StatusBadRequest, "unsupported_size", "size",
			fmt.Sprintf("size %q is not one %s produces: one of %s", size, id, strings.Join(model.image.Sizes, ", ")))
		return
	}
	if req.N != nil && *req.N != 1 {
		writeParamError(w, http.StatusBadRequest, "unsupported_n", "n", "n must be 1: one image per request")
		return
	}
	if req.ResponseFormat != "" && req.ResponseFormat != "b64_json" {
		msg := fmt.Sprintf("response_format %q is not supported: b64_json", req.ResponseFormat)
		if req.ResponseFormat == "url" {
			msg = "response_format \"url\" is not supported: nothing on the mesh hosts files; use b64_json"
		}
		writeParamError(w, http.StatusBadRequest, "unsupported_response_format", "response_format", msg)
		return
	}
	format := req.OutputFormat
	if format == "" {
		format = defaultImageFormat(model.image.Formats)
	}
	if !slices.Contains(model.image.Formats, format) {
		writeParamError(w, http.StatusBadRequest, "unsupported_format", "output_format",
			fmt.Sprintf("output_format %q is not served by %s: one of %s", format, id, strings.Join(model.image.Formats, ", ")))
		return
	}
	// A request that names no seed (or 0, which is "none" on the wire)
	// gets one in 1..2^53-1 and is told which: the same request with that
	// seed reproduces the image.
	var seed uint64
	if req.Seed != nil {
		seed = *req.Seed
	}
	if seed > maxSeed {
		writeParamError(w, http.StatusBadRequest, "invalid_seed", "seed",
			fmt.Sprintf("seed must be between 1 and %d (omit it, or send 0, to have one picked)", uint64(maxSeed)))
		return
	}
	if seed == 0 {
		seed = uint64(rand.Int63n(maxSeed)) + 1 //nolint:gosec // a generation seed, not a secret
	}

	creq := rt.CompletionRequest{
		ID: newRequestID(), Model: id, Kind: rt.KindImage,
		Image: &rt.ImageRequest{
			Prompt: req.Prompt, NegativePrompt: req.NegativePrompt, Width: width, Height: height,
			// The model's catalog values: a request cannot set them.
			Steps: model.image.Steps, Guidance: model.image.Guidance, DistilledGuidance: model.image.DistilledGuidance,
			Seed: seed, Format: format,
		},
	}
	// The image appears all at once; until then the connection is what
	// the client holds. If it closes, r.Context ends and the generation
	// is stopped at the runtime.
	stream, err := s.complete(r.Context(), creq)
	if err != nil {
		writeMediaError(w, err)
		return
	}
	res, err := rt.DrainMedia(stream)
	if err != nil {
		if r.Context().Err() != nil {
			return // nobody to answer
		}
		writeMediaError(w, err)
		return
	}
	if len(res.Data) == 0 {
		writeMediaError(w, errors.New("the runtime produced no image"))
		return
	}

	type image struct {
		B64 string `json:"b64_json"`
	}
	out := struct {
		Created int64   `json:"created"`
		Data    []image `json:"data"`
		Seed    uint64  `json:"seed"`
		Usage   struct {
			Images     int     `json:"images"`
			Megapixels float64 `json:"megapixels"`
		} `json:"usage"`
	}{Created: time.Now().Unix(), Data: []image{{B64: base64.StdEncoding.EncodeToString(res.Data)}}, Seed: seed}
	out.Usage.Images = 1
	out.Usage.Megapixels = megapixels(width, height)
	s.mediaHeaders(w, creq.ID)
	writeJSON(w, http.StatusOK, out)
}

// megapixels is the exact figure the response reports: width x height /
// 1e6 (1024x1024 is 1.048576).
func megapixels(width, height int) float64 {
	return float64(width) * float64(height) / 1e6
}
