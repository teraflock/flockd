//go:build !windows

package quietexec

import "os/exec"

func hideWindow(*exec.Cmd) {}
