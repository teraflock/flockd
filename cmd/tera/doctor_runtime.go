package main

// Running the runtime binary. A llama-server that downloads and verifies
// can still fail to start: the OS is older than the build, the CPU lacks
// AVX2, a shared library or a driver is missing. The daemon only says
// "never became healthy" then, so the doctor starts the binary itself,
// with arguments that print something and exit, and explains what
// happened.

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"os/exec"
	"strings"
	"time"

	"github.com/teraflock/flockd/internal/quietexec"
	"github.com/teraflock/flockd/internal/runtime/llamacpp"
)

// runtimeRun is how one short run of the runtime binary ended.
type runtimeRun struct {
	Output string // what it printed, stdout and stderr, bounded
	// Code is the exit status; -1 when it did not start, was ended by a
	// signal, or ran out of time.
	Code int
	// Signal names the signal that ended it ("illegal instruction").
	Signal string
	// TimedOut: it was still running at the deadline and was stopped.
	TimedOut bool
	// Err is nil when it ran and exited with status 0.
	Err error
}

// doctorRunner runs the runtime binary briefly.
type doctorRunner interface {
	Run(ctx context.Context, path string, args ...string) runtimeRun
}

const (
	// doctorExecTimeout is generous on purpose: the first start of a new
	// binary can take many seconds while the OS scans it.
	doctorExecTimeout = 20 * time.Second
	// doctorExecOutput bounds what is kept of the binary's output.
	doctorExecOutput = 16 << 10
)

// execRunner is the production doctorRunner.
type execRunner struct{}

func (execRunner) Run(ctx context.Context, path string, args ...string) runtimeRun {
	out := &headWriter{max: doctorExecOutput}
	cmd := quietexec.CommandContext(ctx, path, args...)
	cmd.Stdout, cmd.Stderr = out, out
	// A grandchild that keeps the pipe open must not hold the doctor up.
	cmd.WaitDelay = time.Second
	err := cmd.Run()
	r := runtimeRun{Output: out.buf.String(), Err: err}
	var ee *exec.ExitError
	switch {
	case err == nil:
	case ctx.Err() != nil:
		r.Code, r.TimedOut = -1, true
	case errors.As(err, &ee):
		r.Code = ee.ExitCode()
		if s, ok := strings.CutPrefix(ee.String(), "signal: "); ok {
			r.Signal = strings.TrimSuffix(s, " (core dumped)")
		}
	default:
		r.Code = -1
	}
	return r
}

// headWriter keeps the first max bytes written to it. os/exec writes one
// shared stdout and stderr writer from a single goroutine.
type headWriter struct {
	buf bytes.Buffer
	max int
}

func (w *headWriter) Write(p []byte) (int, error) {
	if room := w.max - w.buf.Len(); room > 0 {
		w.buf.Write(p[:min(room, len(p))])
	}
	return len(p), nil
}

// Windows ends a program it cannot start, or that faults, with one of
// these statuses as the exit code.
const (
	winIllegalInstruction = 0xC000001D
	winBadImage           = 0xC000007B
	winDLLNotFound        = 0xC0000135
	winEntryNotFound      = 0xC0000139
)

// firstLines is the start of the binary's output, for a sentence.
func firstLines(out string, n int) string {
	var keep []string
	for _, line := range strings.Split(out, "\n") {
		if line = strings.TrimSpace(line); line != "" {
			keep = append(keep, shorten(line, 240))
		}
		if len(keep) == n {
			break
		}
	}
	return strings.Join(keep, " / ")
}

// shorten cuts a line to n runes.
func shorten(s string, n int) string {
	if r := []rune(s); len(r) > n {
		return string(r[:n-1]) + "…"
	}
	return s
}

// explainRun says why the runtime binary did not start, and the fix.
func explainRun(env *doctorEnv, path string, r runtimeRun) (why, remedy string) {
	low := strings.ToLower(r.Output)
	has := func(subs ...string) bool {
		for _, s := range subs {
			if strings.Contains(low, s) {
				return true
			}
		}
		return false
	}
	errText := ""
	if r.Err != nil {
		errText = strings.ToLower(r.Err.Error())
	}
	code := uint32(r.Code) //nolint:gosec // a Windows status is 32 bits
	again := "If it stays this way, send us the file that " + env.cmd("doctor --bundle") + " writes."
	switch {
	case r.TimedOut:
		return fmt.Sprintf("it was still not done after %s", doctorExecTimeout),
			"Run " + env.cmd("doctor") + " again: the first start of a new program can be slow while the system scans it. " + again
	case has("glibc_", "glibcxx_"):
		return "this Linux is older than the build needs (its C library is too old)",
			"Update this machine to a newer release of its Linux distribution."
	case has("built for macos", "symbol not found", "which was built for"):
		return "this macOS is older than the build needs", "Update macOS."
	case has("libvulkan"), env.goos == "windows" && has("vulkan-1.dll"):
		return "the Vulkan loader is missing", "Install the Vulkan loader and your GPU's Vulkan driver, then restart the node: " + env.restart() + "."
	case has("libcuda.so", "nvcuda.dll"):
		return "the NVIDIA driver library is missing", "Install or update the NVIDIA driver, then restart the node: " + env.restart() + "."
	case has("error while loading shared libraries", "library not loaded"):
		return "a shared library it needs is missing", "Install the library named below, then restart the node: " + env.restart() + "."
	case r.Signal == "illegal instruction", env.goos == "windows" && code == winIllegalInstruction:
		if env.goarch == "amd64" && !env.avx2 {
			return "this CPU has no AVX2, which the published builds need",
				"Nothing to change on this machine: it needs a CPU with AVX2, or a llama-server you built for it (runtime.llama_server_path in " + env.cfgPath + ")."
		}
		return "it used an instruction this CPU does not have",
			"Set runtime.llama_server_path in " + env.cfgPath + " to a llama-server built for this CPU. " + again
	case env.goos == "windows" && (code == winDLLNotFound || code == winEntryNotFound):
		return "a DLL it needs is missing or too old",
			"Install the current Microsoft Visual C++ Redistributable (x64) and update the GPU driver, then restart the node: " + env.restart() + "."
	case strings.Contains(errText, "exec format error"), strings.Contains(errText, "bad cpu type"), env.goos == "windows" && code == winBadImage:
		return "the file is damaged or was built for another kind of CPU",
			"Delete " + path + " and restart the node, which downloads it again: " + env.restart() + "."
	case strings.Contains(errText, "permission denied"):
		return "the system does not allow running it from that place",
			"Check that the volume with " + env.dataDir + " is not mounted noexec and that no security product blocks the file."
	case env.goos == "darwin" && r.Signal == "killed":
		return "macOS stopped it at once, which usually means it did not accept the file's signature",
			"Delete " + path + " and restart the node, which downloads it again: " + env.restart() + "."
	case r.Signal != "":
		return "it crashed (" + r.Signal + ")", again
	case r.Code > 0:
		return fmt.Sprintf("it ended with exit status %d", r.Code), again
	}
	return fmt.Sprintf("it did not start (%v)", r.Err), again
}

// runtimeDevices reads `llama-server --list-devices`: the names of the
// GPUs it can use. known is false when the output is not that list (an
// older build without the option).
func runtimeDevices(out string) (gpus []string, known bool) {
	for _, line := range strings.Split(out, "\n") {
		if !known {
			known = strings.HasPrefix(strings.TrimSpace(line), "Available devices:")
			continue
		}
		name, rest, ok := strings.Cut(strings.TrimSpace(line), ": ")
		if !ok || !strings.HasPrefix(line, " ") || name == "BLAS" || strings.HasPrefix(name, "CPU") {
			continue
		}
		gpus = append(gpus, shorten(rest, 120))
	}
	return gpus, known
}

// checkRuntimeStarts adds to the runtime finding whether the resolved
// binary starts here and, for a GPU build, whether it finds the GPU.
func checkRuntimeStarts(ctx context.Context, env *doctorEnv, sel llamacpp.Selection, f *finding) {
	if env.runner == nil || sel.Path == "" {
		return
	}
	run := func(arg string) runtimeRun {
		rctx, cancel := context.WithTimeout(ctx, doctorExecTimeout)
		defer cancel()
		return env.runner.Run(rctx, sel.Path, arg)
	}
	if r := run("--version"); r.Err != nil {
		why, remedy := explainRun(env, sel.Path, r)
		st := doctorFail
		if r.TimedOut {
			st = doctorWarn
		}
		f.raise(st, remedy, "llama-server does not start here: %s.", why)
		if out := firstLines(r.Output, 3); out != "" {
			f.note("It printed: %s", out)
		}
		return
	}
	// The build starts. A GPU build also has to find the GPU: with a
	// driver that is missing or too old it starts and sees none. An own
	// llama-server (no Accel) may be a CPU build, so it is not judged.
	if sel.Accel == "" || isCPULane(sel.Accel) {
		f.note("llama-server starts on this machine.")
		return
	}
	r := run("--list-devices")
	gpus, known := runtimeDevices(r.Output)
	switch {
	case r.Err != nil && !r.TimedOut && r.Signal != "":
		_, remedy := explainRun(env, sel.Path, r)
		f.raise(doctorFail, remedy, "llama-server starts, but it crashes when it looks for the GPU (%s).", r.Signal)
	case r.Err != nil || !known:
		f.note("llama-server starts on this machine; it did not say which GPUs it can use.")
	case len(gpus) > 0:
		f.note("llama-server starts on this machine and can use: %s.", strings.Join(gpus, "; "))
	default:
		remedy := "Install or update the GPU driver, then restart the node: " + env.restart() + "."
		if strings.HasPrefix(sel.Accel, "cuda") {
			remedy = "Update the NVIDIA driver (CUDA 12 needs version 525 or newer), then restart the node: " + env.restart() + "."
		}
		f.raise(doctorFail, remedy, "llama-server starts, but its %s build finds no GPU it can use, so models will not run on the GPU.", sel.Accel)
	}
}
