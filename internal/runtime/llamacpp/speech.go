package llamacpp

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"strconv"

	rt "github.com/teraflock/flockd/internal/runtime"
)

// Speech under llama.cpp (proto design note 2026-11-30-media-output).
// Which adapter loads a model is the model's runtime family; what it is
// served for is its kind. The two are independent, so a speech model
// whose catalog entry names no runtime is llama.cpp's to serve: upstream
// llama-server answers POST /v1/audio/speech with the audio as the
// response body, the same synchronous call the generic media adapter
// makes, and the relay is shared with it (rt.RelayAudio).
//
// PROVISIONAL: the spike on upstream's speech support has not reported.
// What it has to settle is kept in this file, in the three places marked
// "confirm:"; nothing else in the daemon depends on it.

// MinSpeechTag is the first upstream llama.cpp build tag that serves
// speech models (POST /v1/audio/speech), as MinDecisionTag is for
// decision models.
//
// confirm: the tag. 0 means it is not known yet, and a speech model is
// then refused on every published build: nothing is placed on a node
// that would only fail to load it. An operator's own llama_server_path
// is never refused (its tag cannot be read), which is how the support is
// tried out before the pin moves.
const MinSpeechTag = 0

// speechSidecarRole and speechSidecarFlag say how a speech model's second
// file (a second GGUF beside the main one) reaches llama-server when the
// catalog lists it under `files`. When the catalog lists it under
// `mmproj` instead, it is passed with --mmproj whatever these say.
//
// confirm: the flag, and with it which of the two catalog fields is used.
const (
	speechSidecarRole = "voices"
	speechSidecarFlag = "--mmproj"
)

// checkSpeechBuild refuses a speech model the given build cannot serve.
// minTag is MinSpeechTag (a parameter so the rule can be tested before
// the constant is set).
func checkSpeechBuild(buildID string, m rt.ModelSpec, minTag int) error {
	tag, ok := buildTag(buildID)
	switch {
	case !ok:
		return nil // an operator's own binary: the load itself tells
	case minTag <= 0:
		return fmt.Errorf("%w: %s is a speech model, and this daemon does not yet know a llama.cpp build that serves one (this node runs %s)",
			rt.ErrRuntimeTooOld, m.ID, buildID)
	case tag < minTag:
		return fmt.Errorf("%w: %s is a speech model and needs llama.cpp b%d or newer, this node runs %s",
			rt.ErrRuntimeTooOld, m.ID, minTag, buildID)
	}
	return nil
}

// speechArgs is llama-server's command line for a speech model: the one
// place its arguments are built. No context to size and no slots to
// plan; the model, its second file, and where to listen.
func (a *Adapter) speechArgs(m rt.ModelSpec, res rt.ResourceBudget, port int) []string {
	args := []string{
		"-m", m.Path,
		"--host", "127.0.0.1",
		"--port", strconv.Itoa(port),
		"--no-webui",
	}
	// confirm: the second file's flag (see speechSidecarFlag).
	switch sidecar := m.FilePath(speechSidecarRole); {
	case m.MmprojPath != "":
		args = append(args, "--mmproj", m.MmprojPath)
	case sidecar != "":
		args = append(args, speechSidecarFlag, sidecar)
	}
	if gpuAccels[a.SelectedAccel()] {
		args = append(args, "--n-gpu-layers", strconv.Itoa(a.gpuLayers(m, res)))
	}
	return args
}

// speak answers a speech request with llama-server's
// POST /v1/audio/speech. The stream opens at once and the audio is
// relayed as the server writes it; a 400 is the server refusing the
// input itself, and arrives, like any failure, as the stream's last
// chunk. Closing the stream closes the request, which is how
// llama-server is told to stop.
func (i *instance) speak(ctx context.Context, req *rt.SpeechRequest) (rt.TokenStream, error) {
	if i.spec.Speech == nil {
		return nil, fmt.Errorf("llamacpp: %s is not a speech model", i.spec.ID)
	}
	if err := i.spec.Speech.CheckSpeech(req); err != nil {
		return nil, err
	}
	const path = "/v1/audio/speech"
	genCtx, cancel := context.WithCancel(ctx)
	ch := make(chan rt.Chunk, 8)
	go func() {
		defer close(ch)
		fail := func(err error) {
			if genCtx.Err() == nil {
				send(genCtx, ch, rt.MediaError(err))
			}
		}
		resp, err := i.postStream(genCtx, path, rt.SpeechBody(i.spec.ID, req))
		if err != nil {
			var se *statusError
			if errors.As(err, &se) && se.code == http.StatusBadRequest {
				err = &rt.InvalidInputError{Msg: runtimeErrorMessage([]byte(se.body))}
			}
			fail(err)
			return
		}
		defer resp.Body.Close()
		usage, err := rt.RelayAudio(genCtx, ch, resp.Body, resp.Header.Get("Content-Type"), req, i.spec.Speech.SampleRate)
		if err != nil {
			fail(fmt.Errorf("llamacpp: %s: %w", path, err))
			return
		}
		send(genCtx, ch, rt.Chunk{Done: true, FinishReason: "stop", Usage: &usage})
	}()
	return rt.NewChanStream(ch, cancel), nil
}
