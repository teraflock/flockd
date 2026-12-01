package localapi

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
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

// The limits of the public contract.
const (
	maxSpeechInput = 4096 // Unicode code points
	maxImagePrompt = 4000 // Unicode code points
	minSpeechSpeed = 0.25
	maxSpeechSpeed = 4.0
	maxMediaBody   = 1 << 20 // far above the longest valid request
)

// maxLocalSeed bounds a seed picked here: every JSON client reads it back
// exactly (2^53), and it is never 0.
const maxLocalSeed = 1<<53 - 1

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
	if strings.TrimSpace(name) == "" {
		writeOpenAIError(w, http.StatusBadRequest, "invalid_request_error", "model is required")
		return "", servedModel{}, false
	}
	id := s.resolveModel(r.Context(), name)
	m, known := s.servedModel(r.Context(), id)
	switch {
	case !known:
		writeAPIError(w, http.StatusNotFound, "invalid_request_error", "model_not_found",
			fmt.Sprintf("model %q is not available on this node; %s serves models of kind %s (GET /v1/models lists what is loaded)", name, rt.EndpointFor(kind), kind))
		return "", servedModel{}, false
	case m.kind != kind || (kind == rt.ServedSpeech && m.speech == nil) || (kind == rt.ServedImage && m.image == nil):
		writeAPIError(w, http.StatusNotFound, "invalid_request_error", "model_not_found", engine.WrongKindError(id, m.kind).Error())
		return "", servedModel{}, false
	}
	return id, m, true
}

// decodeMediaBody reads a JSON object body; anything else is a 400.
func decodeMediaBody(w http.ResponseWriter, r *http.Request, into any) bool {
	if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, maxMediaBody)).Decode(into); err != nil {
		writeOpenAIError(w, http.StatusBadRequest, "invalid_request_error", "invalid JSON body: "+err.Error())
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
		writeAPIError(w, http.StatusUnprocessableEntity, "invalid_request_error", "invalid_input", err.Error())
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
	ResponseFormat *string  `json:"response_format"`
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
	case n == 0:
		writeOpenAIError(w, http.StatusBadRequest, "invalid_request_error", "input is required")
		return
	case n > maxSpeechInput:
		writeAPIError(w, http.StatusBadRequest, "invalid_request_error", "input_too_long",
			fmt.Sprintf("input is %d characters; the limit is %d", n, maxSpeechInput))
		return
	}
	if !slices.Contains(model.speech.Voices, req.Voice) {
		what := fmt.Sprintf("voice %q is not one of the voices of %s", req.Voice, id)
		if req.Voice == "" {
			what = "voice is required"
		}
		writeAPIError(w, http.StatusBadRequest, "invalid_request_error", "invalid_voice",
			what+": "+strings.Join(model.speech.Voices, ", "))
		return
	}
	format := defaultSpeechFormat(model.speech.Formats)
	if req.ResponseFormat != nil {
		format = *req.ResponseFormat
	}
	if !slices.Contains(model.speech.Formats, format) {
		writeAPIError(w, http.StatusBadRequest, "invalid_request_error", "unsupported_format",
			fmt.Sprintf("response_format %q is not one %s produces: %s", format, id, strings.Join(model.speech.Formats, ", ")))
		return
	}
	speed := 1.0
	if req.Speed != nil {
		speed = *req.Speed
	}
	if math.IsNaN(speed) || speed < minSpeechSpeed || speed > maxSpeechSpeed {
		writeAPIError(w, http.StatusBadRequest, "invalid_request_error", "invalid_speed",
			fmt.Sprintf("speed must be between %g and %g", minSpeechSpeed, maxSpeechSpeed))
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
				mime := p.MIME
				if mime == "" {
					mime = rt.MediaMIME(format)
				}
				s.mediaHeaders(w, creq.ID)
				w.Header().Set("Content-Type", mime)
				w.WriteHeader(http.StatusOK)
				started = true
			}
			if _, err := w.Write(p.Data); err != nil {
				return // the client is gone; closing the stream stops the runtime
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
	Size           *string  `json:"size"`
	N              *float64 `json:"n"`
	ResponseFormat *string  `json:"response_format"`
	Seed           *uint64  `json:"seed"`
	NegativePrompt string   `json:"negative_prompt"`
	OutputFormat   *string  `json:"output_format"`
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
		writeOpenAIError(w, http.StatusBadRequest, "invalid_request_error", "prompt is required")
		return
	case n > maxImagePrompt:
		writeAPIError(w, http.StatusBadRequest, "invalid_request_error", "prompt_too_long",
			fmt.Sprintf("prompt is %d characters; the limit is %d", n, maxImagePrompt))
		return
	}
	size := model.image.DefaultSize
	if req.Size != nil {
		size = *req.Size
	}
	width, height, sizeOK := rt.ParseSize(size)
	if !sizeOK || !slices.Contains(model.image.Sizes, size) {
		writeAPIError(w, http.StatusBadRequest, "invalid_request_error", "unsupported_size",
			fmt.Sprintf("size %q is not one %s produces: %s", size, id, strings.Join(model.image.Sizes, ", ")))
		return
	}
	if req.N != nil && *req.N != 1 {
		writeAPIError(w, http.StatusBadRequest, "invalid_request_error", "unsupported_n", "n must be 1: one image per request")
		return
	}
	if req.ResponseFormat != nil && *req.ResponseFormat != "b64_json" {
		writeAPIError(w, http.StatusBadRequest, "invalid_request_error", "unsupported_response_format",
			fmt.Sprintf("response_format %q is not supported: the image is returned as b64_json (nothing on the mesh hosts files)", *req.ResponseFormat))
		return
	}
	format := "png"
	if req.OutputFormat != nil {
		format = *req.OutputFormat
	}
	if !slices.Contains(model.image.Formats, format) {
		writeAPIError(w, http.StatusBadRequest, "invalid_request_error", "unsupported_format",
			fmt.Sprintf("output_format %q is not one %s produces: %s", format, id, strings.Join(model.image.Formats, ", ")))
		return
	}
	// A request that names no seed gets one, and is told which: the same
	// request with that seed reproduces the image. 0 is "none" on the
	// wire, so it is one here too.
	var seed uint64
	if req.Seed != nil {
		seed = *req.Seed
	}
	if seed == 0 {
		seed = uint64(rand.Int63n(maxLocalSeed)) + 1 //nolint:gosec // a generation seed, not a secret
	}

	creq := rt.CompletionRequest{
		ID: newRequestID(), Model: id, Kind: rt.KindImage,
		Image: &rt.ImageRequest{
			Prompt: req.Prompt, NegativePrompt: req.NegativePrompt, Width: width, Height: height,
			// The model's catalog values: a request cannot set them.
			Steps: model.image.Steps, Guidance: model.image.Guidance,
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

// megapixels is width x height / 1e6 to two decimals (1024x1024 is 1.05),
// the figure the response reports.
func megapixels(width, height int) float64 {
	return math.Round(float64(width)*float64(height)/1e6*100) / 100
}
