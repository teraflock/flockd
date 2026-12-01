package llamacpp

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"slices"
	"strconv"
	"strings"
	"time"
	"unicode/utf8"

	rt "github.com/teraflock/flockd/internal/runtime"
)

// Speech under llama.cpp (proto design note 2026-11-30-media-output,
// "Runtimes"). Which adapter loads a model is the model's runtime family;
// what it is served for is its kind. A speech model names no runtime, so
// it is llama.cpp's: llama-server serves Kokoro-82M from tag b12494 on
// (POST /v1/audio/speech). Everything here rests on what that server was
// seen to do at tag b12887:
//
//   - The model is two GGUFs: the model itself (-m) and a second one that
//     holds the decoder and every voice, passed as --mmproj. Without the
//     second the server starts, reports healthy and answers speech with
//     a 501; whether it can speak shows in GET /v1/models.
//   - It writes wav or pcm (16-bit mono, 24 kHz) and nothing else, all at
//     once when the whole text has been spoken: no streaming.
//   - It does not stop when its caller goes away, and it speaks one
//     request at a time whatever --parallel says.
//   - The vocoder's noise is random unless a seed is sent.
//
// So the node does the rest: it cuts the text into short segments in one
// fixed way (rt.SplitSpeech), asks for each as raw samples with a fixed
// seed, and joins them. That is what gives progress (segments done) and
// cancellation (between segments; an unload or a shutdown likewise stops
// the request before its next segment), keeps the same request the same audio,
// and lets the node write the container itself.

// MinSpeechTag is the first upstream llama.cpp build tag that serves
// speech models, as MinDecisionTag is for decision models.
const MinSpeechTag = 12494

// speechSeed is sent with every segment. The value means nothing; that
// it never changes is the point.
const speechSeed = 42

// speechBytesPerSecond is the server's audio: 16-bit mono samples at the
// model's sample rate (24 kHz for Kokoro: 48,000 bytes a second).
func speechBytesPerSecond(sampleRate int) int64 { return int64(sampleRate) * 2 }

// The limits of one speech request, enforced here whoever built it: text
// that is all white space, or longer than the contract allows, or a
// speed outside it, never reaches the runtime.
const (
	maxSpeechChars = 4096
	minSpeechSpeed = 0.25
	maxSpeechSpeed = 4.0
)

// errUnspeakable is the server's refusal of text with nothing in it to
// pronounce (emoji only, a script the model has no sounds for): a 500
// there, "failed to process TTS prompt".
const unspeakableMessage = "failed to process TTS prompt"

// checkSpeechBuild refuses a speech model the given build cannot serve.
// minTag is MinSpeechTag (a parameter so the rule can be tested at other
// values). A build id whose tag cannot be read (an operator's own
// llama_server_path) is not refused: the load itself tells.
func checkSpeechBuild(buildID string, m rt.ModelSpec, minTag int) error {
	tag, ok := buildTag(buildID)
	switch {
	case !ok:
		return nil
	case minTag <= 0:
		return fmt.Errorf("%w: %s is a speech model, and this daemon does not know a llama.cpp build that serves one (this node runs %s)",
			rt.ErrRuntimeTooOld, m.ID, buildID)
	case tag < minTag:
		return fmt.Errorf("%w: %s is a speech model and needs llama.cpp b%d or newer, this node runs %s",
			rt.ErrRuntimeTooOld, m.ID, minTag, buildID)
	}
	return nil
}

// speechArgs is llama-server's command line for a speech model: the one
// place its arguments are built. The model, its second file, one slot.
// Deliberately no context or batch flags (-c, -b, -ub): they change
// where the server itself splits a long text, and so the audio.
func (a *Adapter) speechArgs(m rt.ModelSpec, res rt.ResourceBudget, port int) []string {
	args := []string{
		"-m", m.Path,
		"--mmproj", m.MmprojPath,
		"--host", "127.0.0.1",
		"--port", strconv.Itoa(port),
		"--alias", m.ID,
		"--parallel", "1",
		"--no-webui",
	}
	if gpuAccels[a.SelectedAccel()] {
		args = append(args, "--n-gpu-layers", strconv.Itoa(a.gpuLayers(m, res)))
	}
	return args
}

// checkSpeechFiles refuses a speech model that lacks its second file,
// before anything is started: llama-server would come up healthy and
// answer every request with a 501.
func checkSpeechFiles(m rt.ModelSpec) error {
	if m.MmprojPath == "" {
		return fmt.Errorf("llamacpp: %s is a speech model without its second file (the catalog's mmproj: the decoder and the voices)", m.ID)
	}
	return nil
}

// probeSpeech checks that the server that just became healthy can speak:
// GET /v1/models must list "audio" among the model's output modalities.
// /health says nothing about it. It also compares the voices the server
// has with the ones the catalog offers, and says which are missing: a
// request for one of those would pass every check and fail at the
// runtime.
func probeSpeech(ctx context.Context, client *http.Client, baseURL string, m rt.ModelSpec, log *slog.Logger) error {
	pctx, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()
	var models struct {
		Data []struct {
			Architecture struct {
				OutputModalities []string `json:"output_modalities"`
			} `json:"architecture"`
		} `json:"data"`
	}
	if err := getJSON(pctx, client, baseURL+"/v1/models", &models); err != nil {
		return fmt.Errorf("llamacpp: %s: cannot tell whether the server speaks: %w", m.ID, err)
	}
	if len(models.Data) == 0 || !slices.Contains(models.Data[0].Architecture.OutputModalities, "audio") {
		var got []string
		if len(models.Data) > 0 {
			got = models.Data[0].Architecture.OutputModalities
		}
		return fmt.Errorf("llamacpp: %s was loaded but the server does not speak with it (output modalities %v, want audio): is its second file the model's own?", m.ID, got)
	}
	var props struct {
		Voices []string `json:"voices"`
	}
	if err := getJSON(pctx, client, baseURL+"/props", &props); err == nil && len(props.Voices) > 0 {
		var missing []string
		for _, v := range m.Speech.Voices {
			if !slices.Contains(props.Voices, v) {
				missing = append(missing, v)
			}
		}
		if len(missing) > 0 {
			log.Warn("the catalog offers voices the model does not have; requests for them will be refused by the runtime",
				"model", m.ID, "missing", strings.Join(missing, ","))
		}
	}
	return nil
}

func getJSON(ctx context.Context, client *http.Client, url string, into any) error {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return err
	}
	resp, err := client.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("%s: status %s", url, resp.Status)
	}
	return json.NewDecoder(io.LimitReader(resp.Body, 4<<20)).Decode(into)
}

// oaSpeechRequest is one segment as llama-server takes it. `model` is
// ignored there and not sent; `lang` is left to the voice.
type oaSpeechRequest struct {
	Input          string  `json:"input"`
	Voice          string  `json:"voice"`
	ResponseFormat string  `json:"response_format"`
	Speed          float64 `json:"speed"`
	Seed           int     `json:"seed"`
}

// checkSpeechRequest is what never reaches the runtime.
func (i *instance) checkSpeechRequest(req *rt.SpeechRequest) error {
	if i.spec.Speech == nil {
		return fmt.Errorf("llamacpp: %s is not a speech model", i.spec.ID)
	}
	if err := i.spec.Speech.CheckSpeech(req); err != nil {
		return err
	}
	switch {
	case req.Format != "wav" && req.Format != "pcm":
		// The catalog lists a format llama-server does not write.
		return fmt.Errorf("llamacpp: %s: format %q: llama.cpp speaks wav and pcm only", i.spec.ID, req.Format)
	case strings.TrimSpace(req.Text) == "":
		return &rt.InvalidInputError{Msg: "the input has no text to speak"}
	case utf8.RuneCountInString(req.Text) > maxSpeechChars:
		return &rt.InvalidInputError{Msg: fmt.Sprintf("the input is %d characters; the limit is %d", utf8.RuneCountInString(req.Text), maxSpeechChars)}
	case !(req.Speed >= minSpeechSpeed && req.Speed <= maxSpeechSpeed):
		return &rt.InvalidInputError{Msg: fmt.Sprintf("speed %g is outside %g to %g", req.Speed, minSpeechSpeed, maxSpeechSpeed)}
	}
	return nil
}

// speak answers a speech request: the text segment by segment, the audio
// joined. `pcm` is relayed as each segment completes; `wav` is one file
// whose header says how long it is, so it goes out when the last segment
// is done, with progress reported meanwhile. Closing the stream stops
// the request before its next segment; the one in flight cannot be
// stopped at the server and is left to finish there (a few seconds).
func (i *instance) speak(ctx context.Context, req *rt.SpeechRequest) (rt.TokenStream, error) {
	if err := i.checkSpeechRequest(req); err != nil {
		return nil, err
	}
	segments := rt.SplitSpeech(req.Text)
	sampleRate := i.spec.Speech.SampleRate
	genCtx, cancel := context.WithCancel(ctx)
	ch := make(chan rt.Chunk, 8)
	halted := i.halted()
	go func() {
		defer close(ch)
		fail := func(err error) {
			if genCtx.Err() == nil {
				send(genCtx, ch, rt.MediaError(err))
			}
		}
		var (
			wav   []byte // the samples so far, for a wav answer
			total int64
			w     = rt.NewMediaWriter(genCtx, ch, rt.MediaMIME("pcm"), &rt.MediaInfo{SampleRate: sampleRate})
		)
		for n, segment := range segments {
			if genCtx.Err() != nil {
				return
			}
			select {
			case <-halted:
				// The server is being stopped: it finishes the segment
				// it has and is not given another.
				fail(errors.New("llamacpp: the model is being unloaded"))
				return
			default:
			}
			pcm, err := i.speakSegment(genCtx, segment, req)
			if err != nil {
				fail(err)
				return
			}
			if total += int64(len(pcm)); total > rt.MaxAudioBytes {
				fail(fmt.Errorf("llamacpp: the audio is larger than %d MiB", rt.MaxAudioBytes>>20))
				return
			}
			if req.Format == "pcm" {
				if len(pcm) > 0 && !w.Write(pcm) {
					return
				}
				continue
			}
			wav = append(wav, pcm...)
			// Nothing can be sent before the header, and the header needs
			// the length: say how far along the speaking is instead.
			if n+1 < len(segments) && !w.Progress((n+1)*1000/len(segments)) {
				return
			}
		}
		if total == 0 {
			// Every segment was unpronounceable.
			fail(&rt.InvalidInputError{Msg: "the input has nothing the model can pronounce"})
			return
		}
		durationMS := int(total * 1000 / speechBytesPerSecond(sampleRate))
		if req.Format == "wav" {
			file := rt.NewMediaWriter(genCtx, ch, rt.MediaMIME("wav"), &rt.MediaInfo{SampleRate: sampleRate, DurationMS: durationMS})
			if !file.Write(rt.PCM16WAV(wav, sampleRate, 1)) {
				return
			}
		}
		send(genCtx, ch, rt.Chunk{Done: true, FinishReason: "stop", Usage: &rt.Usage{
			InputCharacters: utf8.RuneCountInString(req.Text),
			OutputAudioMS:   durationMS,
		}})
	}()
	return rt.NewChanStream(ch, cancel), nil
}

// speakSegment asks llama-server for one segment as raw samples. A 400 is
// the server refusing the request itself (a voice it does not have). A
// segment with nothing to pronounce (the server's 500 for an emoji, a
// stray symbol) is no audio, not a failure: whether the whole text was
// unpronounceable is the caller's to judge.
func (i *instance) speakSegment(ctx context.Context, segment string, req *rt.SpeechRequest) ([]byte, error) {
	const path = "/v1/audio/speech"
	resp, err := i.post(ctx, path, oaSpeechRequest{
		Input: segment, Voice: req.Voice, ResponseFormat: "pcm", Speed: req.Speed, Seed: speechSeed,
	})
	if err != nil {
		var se *statusError
		if errors.As(err, &se) {
			msg := runtimeErrorMessage([]byte(se.body))
			switch {
			case se.code == http.StatusBadRequest:
				return nil, &rt.InvalidInputError{Msg: msg}
			case se.code == http.StatusInternalServerError && strings.Contains(msg, unspeakableMessage):
				return nil, nil
			}
		}
		return nil, err
	}
	defer resp.Body.Close()
	pcm, err := io.ReadAll(io.LimitReader(resp.Body, rt.MaxAudioBytes+1))
	if err != nil {
		return nil, fmt.Errorf("llamacpp: %s: read audio: %w", path, err)
	}
	// Whole samples only: an odd byte would shift every sample after it.
	if len(pcm)%2 != 0 {
		return nil, fmt.Errorf("llamacpp: %s: %d bytes of 16-bit audio", path, len(pcm))
	}
	return pcm, nil
}
