//go:build windows

package quietexec

import (
	"context"
	"fmt"
	"os"
	"os/exec"
	"strings"
	"syscall"
	"testing"
	"time"

	"golang.org/x/sys/windows"
)

// The test binary plays three parts, chosen by this variable: the test
// itself, a stand-in for the daemon (a process with no console), and a
// console program started by that stand-in.
const roleEnv = "FLOCKD_QUIETEXEC_TEST_ROLE"

var procIsWindowVisible = windows.NewLazySystemDLL("user32.dll").NewProc("IsWindowVisible")

func TestMain(m *testing.M) {
	switch os.Getenv(roleEnv) {
	case "child":
		fmt.Print(describeConsole(2 * time.Second))
		os.Exit(0)
	case "daemon":
		standInDaemon()
		os.Exit(0)
	}
	os.Exit(m.Run())
}

// describeConsole says what this process got for a console: "window" (a
// visible window), "hidden" (a console window that is not shown) or
// "none". It keeps looking for a while, since the window is shown by
// another process (conhost) shortly after this one starts.
func describeConsole(wait time.Duration) string {
	deadline := time.Now().Add(wait)
	state := "none"
	for {
		if h := consoleWindow(); h != 0 {
			state = "hidden"
			if v, _, _ := procIsWindowVisible.Call(h); v != 0 {
				return "window"
			}
		}
		if time.Now().After(deadline) {
			return state
		}
		time.Sleep(50 * time.Millisecond)
	}
}

// standInDaemon starts the console child twice, the way the daemon did
// before (os/exec) and the way it does now, and reports what each got.
func standInDaemon() {
	self, err := os.Executable()
	if err != nil {
		fmt.Printf("error=%v\n", err)
		return
	}
	run := func(cmd *exec.Cmd) string {
		cmd.Env = append(os.Environ(), roleEnv+"=child")
		out, err := cmd.Output()
		if err != nil {
			return "error: " + err.Error()
		}
		return strings.TrimSpace(string(out))
	}
	ctx := context.Background()
	fmt.Printf("daemon_console=%t\n", consoleWindow() != 0)
	fmt.Printf("plain=%s\n", run(exec.CommandContext(ctx, self)))
	fmt.Printf("quiet=%s\n", run(CommandContext(ctx, self)))
}

// What pulled a full-screen game to the desktop: the daemon has no
// console, so a console helper started with os/exec got a console window
// of its own. Started through CommandContext it gets none.
func TestConsoleLessParentStartsHelpersWithoutAWindow(t *testing.T) {
	self, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	cmd := exec.Command(self)
	cmd.Env = append(os.Environ(), roleEnv+"=daemon")
	// DETACHED_PROCESS: no console, like the GUI-subsystem flockd.exe
	// under its logon task.
	cmd.SysProcAttr = &syscall.SysProcAttr{CreationFlags: windows.DETACHED_PROCESS}
	out, err := cmd.Output()
	if err != nil {
		t.Fatalf("stand-in daemon: %v (%s)", err, out)
	}
	got := map[string]string{}
	for _, line := range strings.Split(string(out), "\n") {
		if k, v, ok := strings.Cut(strings.TrimSpace(line), "="); ok {
			got[k] = v
		}
	}
	t.Logf("stand-in daemon reported: %v", got)
	if got["daemon_console"] != "false" {
		t.Fatalf("setup: the stand-in daemon should have no console, got %q", got["daemon_console"])
	}
	// The control: without the flag the child does get a console window.
	// If it does not, this machine cannot show the difference, and a pass
	// below would prove nothing.
	if got["plain"] != "window" && got["plain"] != "hidden" {
		t.Fatalf("control: a console child started with os/exec should get a console window, got %q", got["plain"])
	}
	if got["quiet"] != "none" {
		t.Errorf("a helper started through CommandContext got a console window (%q); it must get none", got["quiet"])
	}
}

// With a console attached (tera run from a terminal) the child shares
// it, as with os/exec: nothing new opens, and the flag stays off.
func TestHideWindowFollowsTheParentsConsole(t *testing.T) {
	cmd := exec.Command("cmd.exe")
	hideWindow(cmd)
	flagged := cmd.SysProcAttr != nil && cmd.SysProcAttr.CreationFlags&windows.CREATE_NO_WINDOW != 0
	if has := consoleWindow() != 0; has == flagged {
		t.Fatalf("console attached=%t, CREATE_NO_WINDOW=%t: the flag is set exactly when there is no console", has, flagged)
	}
	// Flags a caller already set are kept.
	cmd = exec.Command("cmd.exe")
	cmd.SysProcAttr = &syscall.SysProcAttr{CreationFlags: windows.CREATE_NEW_PROCESS_GROUP}
	hideWindow(cmd)
	if cmd.SysProcAttr.CreationFlags&windows.CREATE_NEW_PROCESS_GROUP == 0 {
		t.Fatal("hideWindow dropped the caller's creation flags")
	}
}
