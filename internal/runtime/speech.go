package runtime

import (
	"context"
	"errors"
	"fmt"
	"io"
	"mime"
	"strings"
	"unicode/utf8"
)

// The synchronous speech call, shared by every adapter whose runtime
// answers POST /v1/audio/speech with the audio file as the response body:
// the generic media adapter, and llama.cpp's own server.

// MaxAudioBytes bounds one speech result: 64 MiB, the bound the mesh puts
// on a speech file (proto design note 2026-11-30-media-output). The
// longest input the API takes (4,096 characters) is a few minutes of
// audio, some tens of megabytes uncompressed; a runtime that sends more
// is not answering the request, and failing here says so plainly instead
// of leaving it to the coordinator to fail the dispatch.
const MaxAudioBytes = 64 << 20

// ErrNoMediaData is a runtime answering a media request with nothing.
var ErrNoMediaData = errors.New("the runtime answered with no data")

// SpeechBody is OpenAI's body for a speech request: model, input, voice,
// response_format, speed. An adapter edits it for its runtime's quirks.
func SpeechBody(model string, req *SpeechRequest) map[string]any {
	return map[string]any{
		"model":           model,
		"input":           req.Text,
		"voice":           req.Voice,
		"response_format": req.Format,
		"speed":           req.Speed,
	}
}

// AudioMIME is the type of a speech answer: the runtime's own
// Content-Type when it names an audio type (one spelling per format,
// whatever the runtime calls it), else the type of the format asked for.
func AudioMIME(contentType, format string) string {
	if mt, _, err := mime.ParseMediaType(contentType); err == nil && strings.HasPrefix(mt, "audio/") {
		switch mt {
		case "audio/x-wav", "audio/wave", "audio/vnd.wave":
			return "audio/wav"
		case "audio/mp3":
			return "audio/mpeg"
		case "audio/l16":
			return "audio/pcm"
		}
		return mt
	}
	return MediaMIME(format)
}

// RelayAudio turns the body of a speech answer into media pieces as the
// runtime writes it, so a runtime that streams is heard while it speaks,
// and reports the usage of what it relayed: the characters of the text,
// and the length of the audio where the format lets it be told.
// wavHeadBytes is how much of a relayed file is kept to read a WAV header
// from: room for the chunks some encoders put before "fmt " and "data".
const wavHeadBytes = 4096

func RelayAudio(ctx context.Context, ch chan<- Chunk, body io.Reader, contentType string, req *SpeechRequest, sampleRate int) (Usage, error) {
	w := NewMediaWriter(ctx, ch, AudioMIME(contentType, req.Format), &MediaInfo{SampleRate: sampleRate})
	var (
		head  []byte // the start of the file: a WAV says its byte rate there
		total int64
	)
	buf := make([]byte, 64<<10)
	for {
		n, err := body.Read(buf)
		if n > 0 {
			if len(head) < wavHeadBytes {
				head = append(head, buf[:min(n, wavHeadBytes-len(head))]...)
			}
			if total += int64(n); total > MaxAudioBytes {
				return Usage{}, fmt.Errorf("the runtime sent more than %d MiB of audio", MaxAudioBytes>>20)
			}
			// The piece is handed to the stream's reader: it needs its
			// own copy, buf is reused for the next read.
			if !w.Write(append([]byte(nil), buf[:n]...)) {
				return Usage{}, ctx.Err()
			}
		}
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			return Usage{}, fmt.Errorf("read audio: %w", err)
		}
	}
	if total == 0 {
		return Usage{}, ErrNoMediaData
	}
	return Usage{
		InputCharacters: utf8.RuneCountInString(req.Text),
		OutputAudioMS:   AudioDurationMS(req.Format, head, total, sampleRate),
	}, nil
}
