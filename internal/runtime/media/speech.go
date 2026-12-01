package media

import (
	"context"
	"errors"
	"fmt"
	"io"
	"mime"
	"net/http"
	"unicode/utf8"

	rt "github.com/teraflock/flockd/internal/runtime"
)

// maxAudioBytes bounds one speech result. The longest input the API takes
// (4,096 characters) is a few minutes of audio, some tens of megabytes
// uncompressed; a runtime that sends more than this is not answering the
// request.
const maxAudioBytes = 512 << 20

// speak translates a speech request into POST /v1/audio/speech. The
// response body is the audio file; it is relayed in pieces as the
// runtime writes it, so a runtime that streams is heard while it speaks.
func (i *instance) speak(ctx context.Context, req *rt.SpeechRequest) (rt.TokenStream, error) {
	// A voice or format the model does not list never reaches the runtime:
	// it would be refused there too, with a message written for someone
	// else.
	if err := i.spec.Speech.CheckSpeech(req); err != nil {
		return nil, err
	}
	body := map[string]any{
		"model":           i.spec.ID,
		"input":           req.Text,
		"voice":           req.Voice,
		"response_format": req.Format,
		"speed":           req.Speed,
	}
	if i.desc.Speech.Body != nil {
		i.desc.Speech.Body(body, i.spec, req)
	}
	path := i.desc.Speech.Path
	if path == "" {
		path = "/v1/audio/speech"
	}
	sampleRate := i.spec.Speech.SampleRate
	consume := func(ctx context.Context, resp *http.Response, ch chan<- rt.Chunk) (rt.Usage, error) {
		w := rt.NewMediaWriter(ctx, ch, audioMIME(resp.Header.Get("Content-Type"), req.Format), &rt.MediaInfo{SampleRate: sampleRate})
		var (
			head  []byte // the start of the file: a WAV says its byte rate there
			total int64
		)
		buf := make([]byte, 64<<10)
		for {
			n, err := resp.Body.Read(buf)
			if n > 0 {
				if len(head) < 64 {
					head = append(head, buf[:min(n, 64-len(head))]...)
				}
				if total += int64(n); total > maxAudioBytes {
					return rt.Usage{}, fmt.Errorf("the runtime sent more than %d MiB of audio", maxAudioBytes>>20)
				}
				// The piece is handed to the stream's reader: it needs its
				// own copy, buf is reused for the next read.
				if !w.Write(append([]byte(nil), buf[:n]...)) {
					return rt.Usage{}, ctx.Err()
				}
			}
			if errors.Is(err, io.EOF) {
				break
			}
			if err != nil {
				return rt.Usage{}, fmt.Errorf("read audio: %w", err)
			}
		}
		if total == 0 {
			return rt.Usage{}, errNoData
		}
		return rt.Usage{
			InputCharacters: utf8.RuneCountInString(req.Text),
			OutputAudioMS:   rt.AudioDurationMS(req.Format, head, total, sampleRate),
		}, nil
	}
	return i.run(ctx, path, body, consume, nil), nil
}

// audioMIME is the type of the audio: the runtime's own Content-Type when
// it names an audio type, else the one of the format that was asked for.
func audioMIME(contentType, format string) string {
	if mt, _, err := mime.ParseMediaType(contentType); err == nil && len(mt) > 6 && mt[:6] == "audio/" {
		// One spelling per format on the wire, whatever the runtime calls it.
		switch mt {
		case "audio/x-wav", "audio/wave", "audio/vnd.wave":
			return "audio/wav"
		case "audio/mp3":
			return "audio/mpeg"
		case "audio/L16", "audio/l16":
			return "audio/pcm"
		}
		return mt
	}
	return rt.MediaMIME(format)
}
