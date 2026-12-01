package media

import (
	"context"
	"net/http"

	rt "github.com/teraflock/flockd/internal/runtime"
)

// speak translates a speech request into POST /v1/audio/speech. The
// response body is the audio file; it is relayed in pieces as the
// runtime writes it (rt.RelayAudio).
func (i *instance) speak(ctx context.Context, req *rt.SpeechRequest) (rt.TokenStream, error) {
	// A voice or format the model does not list never reaches the runtime:
	// it would be refused there too, with a message written for someone
	// else.
	if err := i.spec.Speech.CheckSpeech(req); err != nil {
		return nil, err
	}
	body := rt.SpeechBody(i.spec.ID, req)
	if i.desc.Speech.Body != nil {
		i.desc.Speech.Body(body, i.spec, req)
	}
	path := i.desc.Speech.Path
	if path == "" {
		path = "/v1/audio/speech"
	}
	sampleRate := i.spec.Speech.SampleRate
	consume := func(ctx context.Context, resp *http.Response, ch chan<- rt.Chunk) (rt.Usage, error) {
		return rt.RelayAudio(ctx, ch, resp.Body, resp.Header.Get("Content-Type"), req, sampleRate)
	}
	return i.run(ctx, path, body, consume, nil), nil
}
