package media

import (
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/url"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"time"

	rt "github.com/teraflock/flockd/internal/runtime"
)

// The two runtime families the first media models run under.
//
// sdcpp is written from the facts of the hands-on spike on
// stable-diffusion.cpp's server (sd-server, tag master-1163-0915ceb) and
// tested against a fake that speaks the same API; the comments say which
// fact each choice rests on.
//
// kokoro IS STILL PROVISIONAL: its spike has not reported, the descriptor
// is written from the runtime's documentation, and nothing in it has
// been run against the real binary. Every fact the spike has to confirm
// is marked "confirm:". The daemon warns when a provisional family is
// enabled.
//
// A family is only used on a node whose config enables it
// (runtime.families.<name>). The family names are open in the design note
// ("set when the spikes settle the runtimes"): "kokoro" and "sdcpp" are
// what the catalog's `runtime` values must match.

func init() {
	Register(kokoro())
	Register(stableDiffusionCpp())
}

// kokoro is a Kokoro speech server. Candidate: `koko openai` from
// lucasjinreal/Kokoros (Rust, ONNX Runtime): one ONNX model file plus a
// voices file, an OpenAI-compatible POST /v1/audio/speech.
func kokoro() Descriptor {
	return Descriptor{
		Family:      "kokoro",
		Binary:      "koko",
		Kinds:       []rt.Kind{rt.KindSpeech},
		Provisional: true,
		// confirm: whether the release binary links ONNX Runtime
		// statically or ships it beside the binary, and under which name
		// per platform.
		Sidecars: []string{"libonnxruntime*", "onnxruntime*.dll"},
		Args: func(l Launch) ([]string, error) {
			voices := l.Model.FilePath(RoleVoices)
			if voices == "" {
				return nil, fmt.Errorf("a kokoro model needs a file with role %q", RoleVoices)
			}
			// confirm: flag names and that the global flags go before the
			// subcommand: koko --model <onnx> --data <voices> openai
			// --ip <host> --port <port>.
			return []string{
				"--model", l.Model.Path,
				"--data", voices,
				"openai",
				"--ip", l.Host,
				"--port", strconv.Itoa(l.Port),
			}, nil
		},
		// confirm: the server has no documented health route. Until a
		// spike finds one, "it answers at all" is taken as ready, which
		// is only right if it binds its port after the model is loaded.
		HealthPath: "/",
		Healthy:    func(status int, _ []byte) bool { return status < 500 },
		// confirm: which response_format values it encodes (the catalog's
		// speech.formats must list exactly those), whether the body is
		// streamed while it synthesizes, how it refuses an unknown voice
		// (status and body), and whether it stops synthesizing when the
		// client disconnects.
		Cancel: CancelDisconnect,
	}
}

// sdModelFiles are the formats sd-server is given. Its loader would also
// take pickle checkpoints (.ckpt, .pt), which run code when loaded: never.
var sdModelFiles = []string{".gguf", ".safetensors"}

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
				// key of this process's own: the server reports success
				// and exits 0 when it cannot bind, and two of them can
				// share a port, so the key (BearerAuth) is how the
				// adapter knows who answers.
				"--listen-ip", l.Host,
				"--listen-port", strconv.Itoa(l.Port),
				"--api-key", l.APIKey,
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
		// There is no /health; GET / answers 200 once the server listens
		// (and 401 to anyone without this process's key).
		HealthPath: "/",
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
		Guidance: m.Image.Guidance, Seed: 1, Format: m.Image.Formats[0]}
}

// sdSubmit is POST /sdcpp/v1/img_gen. Steps and guidance travel with the
// request (sample_params); the sampler and scheduler are left to the
// server's defaults for the model.
func sdSubmit(_ rt.ModelSpec, req *rt.ImageRequest) (string, map[string]any) {
	body := map[string]any{
		"prompt":      req.Prompt,
		"width":       req.Width,
		"height":      req.Height,
		"seed":        req.Seed,
		"batch_count": 1,
		"sample_params": map[string]any{
			"sample_steps": req.Steps,
			"guidance":     map[string]any{"txt_cfg": req.Guidance},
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
var sdStagePermille = map[string]int{
	"waiting": 0, "preparing": 20, "conditioning": 60, "sampling": 100, "vae_decode": 900, "encoding": 960,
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
			return JobState{}, errNoData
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
