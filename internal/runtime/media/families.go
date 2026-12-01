package media

import (
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"time"

	rt "github.com/teraflock/flockd/internal/runtime"
)

// The runtime families this daemon can run beyond llama.cpp. A family is
// only used on a node whose config enables it (runtime.families.<name>),
// and its name is what the catalog's `runtime` values must match.
//
// sdcpp is written from the facts of the hands-on spike on
// stable-diffusion.cpp's server (sd-server, tag master-1163-0915ceb) and
// has been run against that server, on Metal, with a real model, alone
// and through a local mesh. The unit tests run it against a fake that
// reproduces what the real server does; the comments say which observed
// fact each choice rests on.
//
// There is no speech family here. The speech spike ruled out the first
// candidate (Kokoros' `koko openai`: a GPL-3 component linked in, noise
// with HTTP 200 on bad input, an upstream that is winding down), and the
// likely runtime is llama.cpp itself, whose adapter serves a speech
// model's POST /v1/audio/speech (internal/runtime/llamacpp/speech.go).
// Should another speech server be chosen after all, it is a Descriptor
// with Kinds {rt.KindSpeech}: the synchronous speech call is implemented
// and tested (speech.go, the "fake" family of the tests).

func init() {
	Register(stableDiffusionCpp())
}

// sdModelFiles are the formats sd-server is given. Its loader would also
// take pickle checkpoints (.ckpt, .pt), which run code when loaded: never.
var sdModelFiles = []string{".gguf", ".safetensors"}

// sdVetFiles refuses, by content, every file that is not GGUF or
// safetensors. The name is not enough: sd-server decides what a file is
// by reading it (GGUF magic, then a safetensors header, then any zip as
// a torch checkpoint), so a pickle archive named model.safetensors would
// be unpickled.
func sdVetFiles(m rt.ModelSpec) error {
	paths := []string{m.Path}
	for _, f := range m.Files {
		paths = append(paths, f.Path)
	}
	for _, p := range paths {
		if err := sniffModelFile(p); err != nil {
			return fmt.Errorf("%s: %w: sdcpp loads GGUF and safetensors only", filepath.Base(p), err)
		}
	}
	return nil
}

// safetensorsHeaderMax bounds the JSON header of a safetensors file: the
// format's own limit is 100 MB.
const safetensorsHeaderMax = 100 << 20

// sniffModelFile accepts a GGUF file (its magic) or a safetensors file
// (eight bytes of little-endian header length that fits in the file,
// then a JSON object) and nothing else.
func sniffModelFile(path string) error {
	f, err := os.Open(path) // #nosec G304 -- the model store's own file
	if err != nil {
		return err
	}
	defer f.Close()
	st, err := f.Stat()
	if err != nil {
		return err
	}
	var head [9]byte
	n, _ := io.ReadFull(f, head[:])
	if n >= 4 && string(head[:4]) == "GGUF" {
		return nil
	}
	if n < 9 {
		return errors.New("the file is neither GGUF nor safetensors")
	}
	headerLen := binary.LittleEndian.Uint64(head[:8])
	if headerLen < 2 || headerLen > safetensorsHeaderMax || int64(headerLen) > st.Size()-8 || head[8] != '{' {
		return errors.New("the file is neither GGUF nor safetensors")
	}
	return nil
}

// sdRoleFlags are sd-server's flags for the files of a split model, by
// role: the roles are the runtime's own names for these slots.
var sdRoleFlags = []struct{ role, flag string }{
	{RoleVAE, "--vae"},
	{RoleLLM, "--llm"},
	{RoleClipL, "--clip_l"},
	{RoleClipG, "--clip_g"},
	{RoleT5XXL, "--t5xxl"},
}

// stableDiffusionCpp is stable-diffusion.cpp's server (leejet,
// sd-server): one process per model, one generation at a time.
//
// Its OpenAI route (POST /v1/images/generations) is not used: it ignores
// the seed, the steps and the negative prompt, reports no progress, keeps
// generating for minutes after its client has gone, and answers with the
// absolute paths of the model files. The server's own job API does all
// of that properly, so an image is a job: submitted, polled, cancelled.
func stableDiffusionCpp() Descriptor {
	return Descriptor{
		Family: "sdcpp",
		Binary: "sd-server",
		Kinds:  []rt.Kind{rt.KindImage},
		Vet:    sdVetFiles,
		Args: func(l Launch) ([]string, error) {
			paths := []string{l.Model.Path}
			for _, f := range l.Model.Files {
				paths = append(paths, f.Path)
			}
			for _, p := range paths {
				if !slices.Contains(sdModelFiles, strings.ToLower(filepath.Ext(p))) {
					return nil, fmt.Errorf("%s is not a .gguf or .safetensors file: sdcpp loads nothing else", filepath.Base(p))
				}
			}
			args := []string{
				// Loopback only, on the port the daemon chose, and with a
				// key of this load's own: the server reports success and
				// exits 0 when it cannot bind, and two of them can share
				// a port, so the key (BearerAuth) is how the adapter
				// knows who answers. From a file: --api-key would show
				// it to every user of the machine in the process list.
				"--listen-ip", l.Host,
				"--listen-port", strconv.Itoa(l.Port),
				"--api-key-file", l.APIKeyFile,
				// The default ("auto") times both attention paths at
				// start-up and keeps the faster, so two starts of the
				// same build can produce different images for one seed.
				"--flash-attn", "on",
			}
			// Never --steps or --cfg-scale here: given globally they
			// override what each request asks for.
			if len(l.Model.Files) == 0 {
				// A single-file model carries everything itself.
				return append(args, "-m", l.Model.Path), nil
			}
			args = append(args, "--diffusion-model", l.Model.Path)
			known := 0
			for _, rf := range sdRoleFlags {
				if p := l.Model.FilePath(rf.role); p != "" {
					args = append(args, rf.flag, p)
					known++
				}
			}
			if known != len(l.Model.Files) {
				for _, f := range l.Model.Files {
					if !slices.ContainsFunc(sdRoleFlags, func(rf struct{ role, flag string }) bool { return rf.role == f.Role }) {
						return nil, fmt.Errorf("sdcpp has no use for a file with role %q (it takes vae, llm, clip_l, clip_g, t5xxl)", f.Role)
					}
				}
			}
			return args, nil
		},
		// There is no /health, and GET / answers 200 to anybody, key or
		// not. The capabilities route asks for the key: 200 from this
		// load's own server, 401 from any other that has the port.
		HealthPath: "/sdcpp/v1/capabilities",
		BearerAuth: true,
		// The weights are read on the first request, not at start-up, so
		// "listening" is not "loaded": one tiny generation makes the load
		// mean what it says, and admission then measures the real thing.
		WarmUp:        sdWarmUp,
		StartTimeout:  2 * time.Minute,
		MaxConcurrent: 1,
		Image: ImageQuirks{Jobs: &ImageJobs{
			Submit:     sdSubmit,
			Started:    sdStarted,
			PollPath:   func(id string) string { return "/sdcpp/v1/jobs/" + url.PathEscape(id) },
			CancelPath: func(id string) string { return "/sdcpp/v1/jobs/" + url.PathEscape(id) + "/cancel" },
			State:      sdState,
		}},
		// A 400 at submit is the server's validation: {"error": "<text>"}.
		// 503 (no model) and 429 (queue full) are the node's trouble.
		InvalidInput: func(status int, _ []byte) bool { return status == http.StatusBadRequest },
	}
}

// sdWarmUp is the smallest generation the model allows: its smallest
// size, one step.
func sdWarmUp(m rt.ModelSpec) *rt.ImageRequest {
	if m.Image == nil || len(m.Image.Sizes) == 0 || len(m.Image.Formats) == 0 {
		return nil
	}
	var width, height int
	for _, size := range m.Image.Sizes {
		if w, h, ok := rt.ParseSize(size); ok && (width == 0 || w*h < width*height) {
			width, height = w, h
		}
	}
	if width == 0 {
		return nil
	}
	return &rt.ImageRequest{Prompt: "warm-up", Width: width, Height: height, Steps: 1,
		Guidance: m.Image.Guidance, DistilledGuidance: m.Image.DistilledGuidance, Seed: 1, Format: m.Image.Formats[0]}
}

// sdSubmit is POST /sdcpp/v1/img_gen. Steps and guidance travel with the
// request (sample_params): left out, the server uses its own (20 steps,
// cfg 7), which is another image. The catalog's guidance is the
// classifier-free guidance scale, txt_cfg; distilled_guidance, the input
// of guidance-distilled models such as FLUX (whose cfg stays 1), is sent
// when the catalog gives one and left to the server otherwise. The
// sampler and scheduler are the server's defaults for the model family,
// the same on every node of one build; the same seed gave the same bytes
// across restarts and reloads. The seed is a signed 64-bit integer there
// (0 is a seed like any other; a negative one means "random"): a seed of
// 2^63 or more is refused with a 400.
func sdSubmit(_ rt.ModelSpec, req *rt.ImageRequest) (string, map[string]any) {
	guidance := map[string]any{"txt_cfg": req.Guidance}
	if req.DistilledGuidance > 0 {
		guidance["distilled_guidance"] = req.DistilledGuidance
	}
	body := map[string]any{
		"prompt":      req.Prompt,
		"width":       req.Width,
		"height":      req.Height,
		"seed":        req.Seed,
		"batch_count": 1,
		"sample_params": map[string]any{
			"sample_steps": req.Steps,
			"guidance":     guidance,
		},
		"output_format": req.Format,
		// Nothing about this node goes into the file, and no previews
		// are rendered for a client that only wants the result.
		"embed_image_metadata": false,
		"preview":              "none",
	}
	if req.NegativePrompt != "" {
		body["negative_prompt"] = req.NegativePrompt
	}
	return "/sdcpp/v1/img_gen", body
}

func sdStarted(raw []byte) (string, error) {
	var job struct {
		ID string `json:"id"`
	}
	if err := json.Unmarshal(raw, &job); err != nil || job.ID == "" {
		return "", errors.New("the runtime accepted the job without naming it")
	}
	return job.ID, nil
}

// sdStagePermille is how far along a job is when it enters a stage. The
// sampling stage, where the time goes, covers 100 to 900 by its steps.
// A stage that is not here (the server adds them) reads as 0, and the
// adapter never reports less than it already has. Seen on the real
// server: a one-step job goes waiting, (loading on the first job),
// preparing, vae_decode, encoding and never shows sampling; a job of
// several steps shows sampling from its first finished step.
var sdStagePermille = map[string]int{
	"queued": 0, "waiting": 0, "loading": 10, "preparing": 20, "conditioning": 60,
	"sampling": 100, "vae_decode": 900, "encoding": 960,
}

// sdState reads GET /sdcpp/v1/jobs/{id}. Only the image is taken from a
// finished job: its generation_info names files on this machine and is
// dropped here.
func sdState(raw []byte) (JobState, error) {
	var job struct {
		Status   string `json:"status"`
		Progress struct {
			Stage     string `json:"stage"`
			Completed int    `json:"completed"`
			Total     int    `json:"total"`
		} `json:"progress"`
		Result struct {
			Images []struct {
				B64 string `json:"b64_json"`
			} `json:"images"`
		} `json:"result"`
		Error struct {
			Code    string `json:"code"`
			Message string `json:"message"`
		} `json:"error"`
	}
	if err := json.Unmarshal(raw, &job); err != nil {
		return JobState{}, fmt.Errorf("the job's state is not JSON: %w", err)
	}
	switch job.Status {
	case "queued", "generating":
		permille := sdStagePermille[job.Progress.Stage]
		if job.Progress.Stage == "sampling" && job.Progress.Total > 0 {
			permille += 800 * min(job.Progress.Completed, job.Progress.Total) / job.Progress.Total
		}
		return JobState{Status: JobRunning, Permille: permille}, nil
	case "completed":
		if len(job.Result.Images) == 0 {
			return JobState{}, rt.ErrNoMediaData
		}
		return JobState{Status: JobDone, Image: job.Result.Images[0].B64}, nil
	case "failed":
		msg := job.Error.Message
		if msg == "" {
			msg = job.Error.Code
		}
		return JobState{Status: JobFailed, Error: msg}, nil
	case "cancelled":
		return JobState{Status: JobCancelled}, nil
	}
	return JobState{}, fmt.Errorf("the job is in a state this daemon does not know: %q", job.Status)
}
