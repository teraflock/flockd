//go:build windows

package quietexec

import (
	"os/exec"
	"syscall"

	"golang.org/x/sys/windows"
)

var (
	kernel32             = windows.NewLazySystemDLL("kernel32.dll")
	procGetConsoleWindow = kernel32.NewProc("GetConsoleWindow")
)

// consoleWindow is the window of the console this process is attached
// to, or 0 when it has none.
func consoleWindow() uintptr {
	if err := procGetConsoleWindow.Find(); err != nil {
		return 0
	}
	h, _, _ := procGetConsoleWindow.Call()
	return h
}

// hideWindow sets CREATE_NO_WINDOW when this process has no console. The
// child then runs with a console that has no window at all, so nothing
// is created that could be shown or take the focus. With a console
// attached the flag is left off: the child shares the console, as any
// command run from a terminal does.
func hideWindow(cmd *exec.Cmd) {
	if consoleWindow() != 0 {
		return
	}
	if cmd.SysProcAttr == nil {
		cmd.SysProcAttr = &syscall.SysProcAttr{}
	}
	cmd.SysProcAttr.CreationFlags |= windows.CREATE_NO_WINDOW
}
