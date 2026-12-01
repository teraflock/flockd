package media

import (
	"encoding/json"
	"fmt"
	"strconv"
	"time"

	rt "github.com/teraflock/flockd/internal/runtime"
)

// The two runtime families the first media models are expected to run
// under. BOTH DESCRIPTORS ARE PROVISIONAL: they are written from the
// runtimes' documentation, before the hands-on spikes that settle each
// family (docs#45 speech, docs#46 image generation), and nothing here has
// been run against the real binaries. Every fact a spike has to confirm
// is marked "confirm:". A family is only used on a node whose config
// enables it (runtime.families.<name>), and the daemon warns when a
// provisional one is.
//
// The family names themselves are open in the design note ("the family
// names for speech and image, set when the spikes settle the runtimes");
// "kokoro" and "sdcpp" are placeholders that the catalog's `runtime`
// values must match.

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

// stableDiffusionCpp is stable-diffusion.cpp's server (leejet): a
// diffusion model plus a VAE and one or two text encoders, an
// OpenAI-compatible POST /v1/images/generations answering b64_json.
func stableDiffusionCpp() Descriptor {
	return Descriptor{
		Family:      "sdcpp",
		Binary:      "sd-server",
		Kinds:       []rt.Kind{rt.KindImage},
		Provisional: true,
		Args: func(l Launch) ([]string, error) {
			vae := l.Model.FilePath(RoleVAE)
			if vae == "" {
				return nil, fmt.Errorf("an sdcpp model needs a file with role %q", RoleVAE)
			}
			// confirm: flag names (taken from sd-cli) and the listen
			// flags of the server.
			args := []string{
				"--diffusion-model", l.Model.Path,
				"--vae", vae,
				"--listen-ip", l.Host,
				"--listen-port", strconv.Itoa(l.Port),
			}
			// confirm: which flag each text-encoder role maps to. It
			// depends on the model's architecture (FLUX: clip_l + t5xxl;
			// models with an LLM text encoder: --llm); if one mapping
			// does not fit every catalog model, the roles need to be
			// finer or the catalog must say which flag a file is for.
			encoders := 0
			for _, m := range []struct{ role, flag string }{
				{RoleTextEncoder, "--clip_l"},
				{RoleTextEncoder2, "--t5xxl"},
				{RoleLLM, "--llm"},
			} {
				if p := l.Model.FilePath(m.role); p != "" {
					args = append(args, m.flag, p)
					encoders++
				}
			}
			if encoders == 0 {
				return nil, fmt.Errorf("an sdcpp model needs at least one text encoder (role %q, %q or %q)", RoleTextEncoder, RoleTextEncoder2, RoleLLM)
			}
			return args, nil
		},
		// confirm: the health route, and how long the largest catalog
		// model takes to load on the slowest lane (the load fails after
		// StartTimeout).
		HealthPath:   "/",
		Healthy:      func(status int, _ []byte) bool { return status < 500 },
		StartTimeout: 10 * time.Minute,
		Image: ImageQuirks{
			// confirm: the server's OpenAI endpoint takes prompt, n, size
			// and output_format as fields, and everything else (seed,
			// steps, cfg scale, negative prompt) as a JSON object inside
			// the prompt: <sd_cpp_extra_args>{...}</sd_cpp_extra_args>.
			// Field names inside it are sd-cli's.
			Body: func(body map[string]any, _ rt.ModelSpec, req *rt.ImageRequest) {
				extra := map[string]any{
					"seed":      req.Seed,
					"steps":     req.Steps,
					"cfg_scale": req.Guidance,
				}
				if req.NegativePrompt != "" {
					extra["negative_prompt"] = req.NegativePrompt
				}
				raw, _ := json.Marshal(extra)
				body["prompt"] = req.Prompt + "<sd_cpp_extra_args>" + string(raw) + "</sd_cpp_extra_args>"
				for _, k := range []string{"seed", "steps", "guidance", "negative_prompt"} {
					delete(body, k)
				}
			},
			// confirm: whether the server reports step progress anywhere
			// (then Progress reads it; until then progress is 0).
		},
		// confirm: whether the server stops a generation when its client
		// disconnects. Assumed not, so a cancelled request restarts the
		// server: the GPU must not keep working for a request nobody
		// waits for. If it does stop by itself this becomes
		// CancelDisconnect and a cancel no longer costs a model reload.
		Cancel: CancelRestart,
	}
}
