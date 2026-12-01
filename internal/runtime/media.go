package runtime

import (
	"context"
	"encoding/binary"
	"errors"
	"io"
	"slices"
	"strconv"
	"strings"
	"time"
)

// Media output (proto design note 2026-11-30-media-output): text to speech
// and image generation. Both break what every other kind assumes: the
// result is a file of megabytes, the model does not run under llama.cpp,
// and a token count means nothing. So a media request is answered by a
// stream of MediaPieces (data, or progress while there is none yet)
// closed by a final chunk whose Usage counts characters, audio and pixels.

// MediaPieceMax is the largest data piece of a media result: 256 KiB, the
// size the tunnel's MediaChunk is bounded to, so no message ever holds a
// whole file.
const MediaPieceMax = 256 << 10

// MediaProgressInterval is how often a media request that has produced no
// data yet reports progress. The contract is "at least every 10 seconds"
// (it is what tells a coordinator a node generating an image for a minute
// from a dead one); half of that leaves room for a slow tick.
const MediaProgressInterval = 5 * time.Second

// What a model is served for, as the catalog's `kind` and the API spell it.
const (
	ServedChat      = "chat"
	ServedEmbedding = "embedding"
	ServedDecision  = "decision"
	ServedSpeech    = "speech"
	ServedImage     = "image"
)

// FamilyLlamaCpp is the runtime family of a model that names none.
const FamilyLlamaCpp = "llamacpp"

// SpeechModel is what a speech model offers, from its catalog entry.
type SpeechModel struct {
	Voices     []string
	Formats    []string // of "wav", "pcm", "mp3", "opus", "flac"
	SampleRate int      // Hz
}

// ImageModel is what an image model offers, from its catalog entry. Steps
// and both guidance values are the model's fixed values: a request cannot
// change them.
type ImageModel struct {
	Sizes       []string // "<width>x<height>"
	DefaultSize string
	Steps       int
	Guidance    float64 // the classifier-free scale
	// DistilledGuidance is the guidance of a guidance-distilled model (the
	// FLUX family), which keeps Guidance at 1 and takes this instead. 0 =
	// the model does not use it and the runtime is not sent one.
	DistilledGuidance float64
	Formats           []string // of "png", "jpeg"
}

// ModelFile is one further file of a model, with the role the runtime
// uses it for ("voices"; "vae", "llm", "clip_l", "clip_g", "t5xxl").
type ModelFile struct {
	Role string
	Path string
}

// SpeechRequest is one text-to-speech request, every default resolved.
type SpeechRequest struct {
	Text     string
	Voice    string
	Format   string
	Speed    float64 // 1.0 = the voice's own; never 0
	Language string  // BCP-47, "" = the voice decides
}

// ImageRequest is one image-generation request, for one image, every
// default resolved.
type ImageRequest struct {
	Prompt         string
	NegativePrompt string
	Width, Height  int
	Steps          int
	Guidance       float64
	// DistilledGuidance: see ImageModel. 0 = not sent to the runtime.
	DistilledGuidance float64
	Seed              uint64
	Format            string // "png" or "jpeg"
}

// MediaPiece is one unit of a media result: the next piece of the file
// (Data set; at most MediaPieceMax), or progress while there is nothing
// to send yet (Data empty).
type MediaPiece struct {
	Data []byte
	// MIME and Info ride on the first data piece.
	MIME string
	Info *MediaInfo
	// ProgressPermille is how far along the runtime is, 0..1000, never
	// decreasing; 0 when it cannot say.
	ProgressPermille int
}

// MediaInfo describes the output file, where the runtime knows it.
type MediaInfo struct {
	Width, Height int // image: pixels
	DurationMS    int // audio: the whole file, when known up front
	SampleRate    int // audio: Hz
}

// RuntimeFamily is the family that serves the model: Runtime, or llama.cpp
// when it names none.
func (m ModelSpec) RuntimeFamily() string {
	if m.Runtime == "" {
		return FamilyLlamaCpp
	}
	return m.Runtime
}

// Media reports whether the model is a speech or image model.
func (m ModelSpec) Media() bool { return m.Speech != nil || m.Image != nil }

// ServedKind is what the model is served for.
func (m ModelSpec) ServedKind() string {
	switch {
	case m.Speech != nil:
		return ServedSpeech
	case m.Image != nil:
		return ServedImage
	case m.Decision:
		return ServedDecision
	case m.Embeddings:
		return ServedEmbedding
	default:
		return ServedChat
	}
}

// MediaKind is the request kind a media model answers; 0 for every
// other model.
func (m ModelSpec) MediaKind() Kind {
	switch {
	case m.Speech != nil:
		return KindSpeech
	case m.Image != nil:
		return KindImage
	}
	return 0
}

// FilePath is the path of the model's file with the given role, "" when
// it has none.
func (m ModelSpec) FilePath(role string) string {
	for _, f := range m.Files {
		if f.Role == role {
			return f.Path
		}
	}
	return ""
}

// EndpointFor is the public endpoint that serves a kind of model.
func EndpointFor(served string) string {
	switch served {
	case ServedSpeech:
		return "/v1/audio/speech"
	case ServedImage:
		return "/v1/images/generations"
	case ServedDecision:
		return "/v1/systemone"
	case ServedEmbedding:
		return "/v1/embeddings"
	default:
		return "/v1/chat/completions"
	}
}

// maxImageSide bounds a parsed size: far above anything a catalog lists,
// low enough that width x height cannot overflow anything.
const maxImageSide = 16384

// ParseSize reads "<width>x<height>" (decimal, no signs, no spaces).
func ParseSize(s string) (width, height int, ok bool) {
	ws, hs, found := strings.Cut(s, "x")
	if !found {
		return 0, 0, false
	}
	side := func(v string) (int, bool) {
		if v == "" || len(v) > 5 || strings.TrimLeft(v, "0123456789") != "" || v[0] == '0' {
			return 0, false
		}
		n, err := strconv.Atoi(v)
		return n, err == nil && n > 0 && n <= maxImageSide
	}
	w, wok := side(ws)
	h, hok := side(hs)
	return w, h, wok && hok
}

// FormatSize is the "<width>x<height>" spelling of a size.
func FormatSize(width, height int) string {
	return strconv.Itoa(width) + "x" + strconv.Itoa(height)
}

// MediaMIME is the content type of a media format ("" for one this daemon
// does not know).
func MediaMIME(format string) string {
	switch format {
	case "wav":
		return "audio/wav"
	case "pcm":
		return "audio/pcm"
	case "mp3":
		return "audio/mpeg"
	case "opus":
		return "audio/ogg"
	case "flac":
		return "audio/flac"
	case "png":
		return "image/png"
	case "jpeg":
		return "image/jpeg"
	}
	return ""
}

// CheckSpeech holds a speech request to what the model offers. The
// gateway and the local API validate before they route, so a failure here
// is a model whose catalog entry moved under a request: the runtime
// refusing the input, not a fault of the node.
func (m *SpeechModel) CheckSpeech(req *SpeechRequest) error {
	switch {
	case req == nil:
		return &InvalidInputError{Msg: "speech request has no input"}
	case !slices.Contains(m.Voices, req.Voice):
		return &InvalidInputError{Msg: "voice " + strconv.Quote(req.Voice) + " is not one of the model's voices: " + strings.Join(m.Voices, ", ")}
	case !slices.Contains(m.Formats, req.Format):
		return &InvalidInputError{Msg: "format " + strconv.Quote(req.Format) + " is not one the model produces: " + strings.Join(m.Formats, ", ")}
	}
	return nil
}

// CheckImage is CheckSpeech for an image request.
func (m *ImageModel) CheckImage(req *ImageRequest) error {
	switch {
	case req == nil:
		return &InvalidInputError{Msg: "image request has no input"}
	case !slices.Contains(m.Sizes, FormatSize(req.Width, req.Height)):
		return &InvalidInputError{Msg: "size " + FormatSize(req.Width, req.Height) + " is not one the model produces: " + strings.Join(m.Sizes, ", ")}
	case !slices.Contains(m.Formats, req.Format):
		return &InvalidInputError{Msg: "format " + strconv.Quote(req.Format) + " is not one the model produces: " + strings.Join(m.Formats, ", ")}
	}
	return nil
}

// SendChunk delivers c unless ctx ends first.
func SendChunk(ctx context.Context, ch chan<- Chunk, c Chunk) bool {
	select {
	case ch <- c:
		return true
	case <-ctx.Done():
		return false
	}
}

// MediaWriter turns a runtime's output into the chunks of a media result:
// data in pieces of at most MediaPieceMax, the first one carrying the
// type and what is known about the file.
type MediaWriter struct {
	ctx  context.Context
	ch   chan<- Chunk
	mime string
	info *MediaInfo
	sent bool
}

// NewMediaWriter writes to ch until ctx ends.
func NewMediaWriter(ctx context.Context, ch chan<- Chunk, mime string, info *MediaInfo) *MediaWriter {
	return &MediaWriter{ctx: ctx, ch: ch, mime: mime, info: info}
}

// Write sends data as one or more pieces. It reports false once ctx has
// ended: the request was cancelled and nothing more will be read.
func (w *MediaWriter) Write(data []byte) bool {
	for len(data) > 0 {
		n := min(len(data), MediaPieceMax)
		p := &MediaPiece{Data: data[:n]}
		if !w.sent {
			p.MIME, p.Info = w.mime, w.info
		}
		if !SendChunk(w.ctx, w.ch, Chunk{Media: p}) {
			return false
		}
		w.sent = true
		data = data[n:]
	}
	return true
}

// Progress sends a progress piece.
func (w *MediaWriter) Progress(permille int) bool {
	return SendChunk(w.ctx, w.ch, Chunk{Media: &MediaPiece{ProgressPermille: min(max(permille, 0), 1000)}})
}

// MediaError is the final chunk of a media request that failed. err that
// is (or wraps) an InvalidInputError marks the input as refused.
func MediaError(err error) Chunk {
	return Chunk{Done: true, FinishReason: "error", Err: err.Error(), InvalidInput: IsInvalidInput(err)}
}

// MediaResult is a whole media result, collected.
type MediaResult struct {
	Data  []byte
	MIME  string
	Info  *MediaInfo
	Usage Usage
	// Progress counts the progress pieces seen before the data.
	Progress int
}

// DrainMedia reads a media stream to its end. A failure reported in the
// stream comes back as an error, an *InvalidInputError when the runtime
// refused the input.
func DrainMedia(ts TokenStream) (MediaResult, error) {
	defer ts.Close()
	var res MediaResult
	for {
		c, err := ts.Recv()
		if err != nil {
			if errors.Is(err, io.EOF) {
				return res, errors.New("runtime: media stream ended without a result")
			}
			return res, err
		}
		if c.Err != "" {
			if c.InvalidInput {
				return res, &InvalidInputError{Msg: c.Err}
			}
			return res, errors.New(c.Err)
		}
		if m := c.Media; m != nil {
			if len(m.Data) == 0 {
				res.Progress++
			}
			res.Data = append(res.Data, m.Data...)
			if m.MIME != "" {
				res.MIME = m.MIME
			}
			if m.Info != nil {
				res.Info = m.Info
			}
		}
		if c.Usage != nil {
			res.Usage = *c.Usage
		}
		if c.Done {
			return res, nil
		}
	}
}

// PCM16WAV wraps 16-bit little-endian PCM samples in a WAV container.
func PCM16WAV(pcm []byte, sampleRate, channels int) []byte {
	out := make([]byte, 44, 44+len(pcm))
	copy(out[0:], "RIFF")
	binary.LittleEndian.PutUint32(out[4:], uint32(36+len(pcm)))
	copy(out[8:], "WAVEfmt ")
	binary.LittleEndian.PutUint32(out[16:], 16) // fmt chunk size
	binary.LittleEndian.PutUint16(out[20:], 1)  // PCM
	binary.LittleEndian.PutUint16(out[22:], uint16(channels))
	binary.LittleEndian.PutUint32(out[24:], uint32(sampleRate))
	binary.LittleEndian.PutUint32(out[28:], uint32(sampleRate*channels*2))
	binary.LittleEndian.PutUint16(out[32:], uint16(channels*2))
	binary.LittleEndian.PutUint16(out[34:], 16)
	copy(out[36:], "data")
	binary.LittleEndian.PutUint32(out[40:], uint32(len(pcm)))
	return append(out, pcm...)
}

// WAVFormat reads the byte rate of a WAV file from its header (at least
// its first 44 bytes) and where the samples start. ok is false for
// anything that is not PCM WAV with a fmt chunk up front.
func WAVFormat(header []byte) (byteRate, dataOffset int, ok bool) {
	if len(header) < 44 || string(header[0:4]) != "RIFF" || string(header[8:12]) != "WAVE" {
		return 0, 0, false
	}
	off := 12
	for off+8 <= len(header) {
		id := string(header[off : off+4])
		size := int(binary.LittleEndian.Uint32(header[off+4:]))
		switch id {
		case "fmt ":
			// The byte rate is the four bytes at off+16: a header cut
			// short of them (a chunk before fmt pushed it out of what
			// the caller kept) says nothing.
			if off+20 > len(header) {
				return 0, 0, false
			}
			byteRate = int(binary.LittleEndian.Uint32(header[off+16:]))
		case "data":
			return byteRate, off + 8, byteRate > 0
		}
		off += 8 + size + size%2
	}
	return 0, 0, false
}

// AudioDurationMS is the length of size bytes of audio in a format whose
// length follows from its size: PCM at the model's sample rate (16-bit
// mono), or WAV by its own header. 0 for a compressed format, where it
// does not.
func AudioDurationMS(format string, head []byte, size int64, sampleRate int) int {
	switch format {
	case "pcm":
		if sampleRate <= 0 {
			return 0
		}
		return int(size / 2 * 1000 / int64(sampleRate))
	case "wav":
		byteRate, off, ok := WAVFormat(head)
		if !ok || size < int64(off) {
			return 0
		}
		return int((size - int64(off)) * 1000 / int64(byteRate))
	}
	return 0
}
