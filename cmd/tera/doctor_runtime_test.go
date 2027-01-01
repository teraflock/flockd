package main

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"
)

// stubRunner answers by argument.
type stubRunner map[string]runtimeRun

func (s stubRunner) Run(_ context.Context, _ string, args ...string) runtimeRun {
	return s[strings.Join(args, " ")]
}

const metalDevices = "Available devices:\n  MTL0: Apple M3 Max (53084 MiB, 53083 MiB free)\n  BLAS: Accelerate (0 MiB, 0 MiB free)\n"

func TestCheckRuntimeStarts(t *testing.T) {
	exit1 := errors.New("exit status 1")
	linux := func(env *doctorEnv, accel string) {
		env.goos, env.goarch, env.avx2 = "linux", "amd64", true
		h := env.hardware.(stubHardware)
		h.lanes = []string{accel, "cpu"}
		env.hardware = h
		rt := env.runtime.(stubRuntime)
		rt.sel.Accel = accel
		env.runtime = rt
	}
	runDoctorCases(t, checkRuntime, []doctorCase{
		{name: "starts and sees the gpu", want: doctorPass,
			mutate: func(env *doctorEnv, _ *stubDaemon) { env.runner = stubRunner{"--list-devices": {Output: metalDevices}} },
			detail: []string{"llama-server starts on this machine and can use: Apple M3 Max"}, absent: []string{"Accelerate"}},
		{name: "not downloaded yet", want: doctorPass,
			mutate: func(env *doctorEnv, _ *stubDaemon) {
				rt := env.runtime.(stubRuntime)
				rt.sel.Path = ""
				env.runtime, env.runner = rt, stubRunner{"--version": {Err: exit1, Code: 1}}
			}, absent: []string{"llama-server starts", "does not start"}},
		{name: "old glibc", want: doctorFail,
			mutate: func(env *doctorEnv, _ *stubDaemon) {
				linux(env, "vulkan")
				env.runner = stubRunner{"--version": {Err: exit1, Code: 1, Output: "/x/llama-server: /lib/libc.so.6: version `GLIBC_2.38' not found (required by /x/llama-server)\n"}}
			}, detail: []string{"does not start here", "C library is too old", "It printed: /x/llama-server"}, remedy: []string{"newer release"}},
		{name: "no avx2", want: doctorFail,
			mutate: func(env *doctorEnv, _ *stubDaemon) {
				linux(env, "cpu-avx2")
				env.avx2 = false
				env.runner = stubRunner{"--version": {Err: errors.New("signal: illegal instruction"), Code: -1, Signal: "illegal instruction"}}
			}, detail: []string{"no AVX2"}, remedy: []string{"runtime.llama_server_path"}},
		{name: "old nvidia driver", want: doctorFail,
			mutate: func(env *doctorEnv, _ *stubDaemon) {
				linux(env, "cuda12")
				env.runner = stubRunner{"--list-devices": {Output: "Available devices:\n"}}
			}, detail: []string{"cuda12 build finds no GPU"}, remedy: []string{"NVIDIA driver", "525"}},
		{name: "a build without the device list is not judged", want: doctorPass,
			mutate: func(env *doctorEnv, _ *stubDaemon) {
				env.runner = stubRunner{"--list-devices": {Err: exit1, Code: 1, Output: "error: invalid argument: --list-devices"}}
			}, detail: []string{"did not say which GPUs"}},
		{name: "slow first start is a warning", want: doctorWarn,
			mutate: func(env *doctorEnv, _ *stubDaemon) {
				env.runner = stubRunner{"--version": {Err: context.DeadlineExceeded, Code: -1, TimedOut: true}}
			}, detail: []string{"still not done"}},
	})
}

func TestExplainRunWindows(t *testing.T) {
	env, _ := healthyEnv(t)
	env.goos, env.goarch = "windows", "amd64"
	for code, want := range map[uint32]string{
		winDLLNotFound: "a DLL it needs", winBadImage: "damaged", winIllegalInstruction: "no AVX2",
	} {
		why, remedy := explainRun(env, `C:\x\llama-server.exe`, runtimeRun{Code: int(code), Err: errors.New("exit status")})
		if !strings.Contains(why, want) || remedy == "" {
			t.Errorf("%#x: %q / %q, want %q", code, why, remedy, want)
		}
	}
}

// The production runner against real programs: an exit status, a signal,
// a hang, and a file that is no program.
func TestExecRunner(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("uses shell scripts")
	}
	dir := t.TempDir()
	script := func(name, body string) string {
		p := filepath.Join(dir, name)
		if err := os.WriteFile(p, []byte(body), 0o700); err != nil {
			t.Fatal(err)
		}
		return p
	}
	ctx := context.Background()
	if r := (execRunner{}).Run(ctx, script("ok", "#!/bin/sh\necho \"got $1\"\n"), "--version"); r.Err != nil || r.Output != "got --version\n" {
		t.Errorf("ok = %+v", r)
	}
	if r := (execRunner{}).Run(ctx, script("bad", "#!/bin/sh\necho broken >&2\nexit 3\n")); r.Code != 3 || r.Output != "broken\n" || r.Err == nil {
		t.Errorf("exit 3 = %+v", r)
	}
	if r := (execRunner{}).Run(ctx, script("ill", "#!/bin/sh\nkill -ILL $$\n")); r.Signal != "illegal instruction" {
		t.Errorf("signal = %+v", r)
	}
	if r := (execRunner{}).Run(ctx, script("loud", "#!/bin/sh\nhead -c 200000 /dev/zero\n")); len(r.Output) != doctorExecOutput || r.Err != nil {
		t.Errorf("loud kept %d bytes, err %v", len(r.Output), r.Err)
	}
	if r := (execRunner{}).Run(ctx, filepath.Join(dir, "gone")); r.Err == nil || r.Code != -1 || r.TimedOut {
		t.Errorf("missing = %+v", r)
	}
	tctx, cancel := context.WithTimeout(ctx, 300*time.Millisecond)
	defer cancel()
	start := time.Now()
	// The grandchild keeps the output pipe open after the shell is killed.
	if r := (execRunner{}).Run(tctx, script("hang", "#!/bin/sh\nsleep 30\n")); !r.TimedOut {
		t.Errorf("hang = %+v", r)
	}
	if d := time.Since(start); d > 10*time.Second {
		t.Errorf("a hanging binary held the doctor for %s", d)
	}
}
