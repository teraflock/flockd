//go:build windows

package svc

import (
	"bytes"
	"context"
	"encoding/csv"
	"encoding/xml"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"os/user"
	"path/filepath"
	"strings"
	"unicode/utf16"

	"github.com/teraflock/flockd/internal/quietexec"
)

// Windows service management (flockd#28) is a per-user Task Scheduler
// logon task, not an SCM service — decision recorded here and in
// docs/HANDOFF.md.
//
// Why a logon task (plan 03 "Option A"): it is the same shape as the
// macOS LaunchAgent and the systemd --user unit — installed by the
// operator, no UAC prompt, runs in the operator's interactive session.
// That last point is load-bearing: the governor's Windows idle source is
// GetLastInputInfo (sources_windows.go), which is per session. A classic
// SCM service lives in session 0, sees no input ever, and would count the
// machine as idle while the operator is typing — the exact failure the
// "never slows your machine" promise forbids. An SCM mode for headless
// servers (run at boot without logon) needs a session-aware idle source
// first; it is a later, separate issue.
//
// Mechanics: the task definition is rendered as Task Scheduler XML
// (renderTaskXML, tested) and registered with schtasks /Create /XML —
// no COM binding, no cgo. Start/Stop enable+run / end+disable the task,
// so `tera down` also stops it from coming back at the next logon, like
// `systemctl --user disable --now`. Status asks schtasks too and reads
// only what does not depend on the display language (see Status); no
// PowerShell is started anywhere here. The daemon's output goes to
// Options.LogPath
// through flockd's --log-file flag: a task has no console, so there is
// nothing to redirect otherwise, and `tera up` tails that same file when
// the daemon fails to come up.
//
// Caveat: schtasks /End is a TerminateProcess of the task's own process,
// not a graceful shutdown and not its process tree (a child of the task's
// process outlived /End on a Windows Server 2025 runner). The daemon keeps
// no state that needs a graceful stop, and its llama-server child does
// not depend on /End: it dies with the daemon through its job object
// (internal/runtime/llamacpp/process_windows.go). /End also returns
// before the process is gone.

// taskName is the Task Scheduler task; plan 07 keeps the daemon's name.
const taskName = "flockd"

func newPlatformManager() Manager { return &taskManager{} }

func definitionPath() (string, error) { return (&taskManager{}).definitionPath() }

// taskManager manages the per-user logon task.
type taskManager struct{}

// definitionPath is where the rendered XML is kept for inspection
// (%AppData%\teraflock\flockd.task.xml); the registered task does not
// depend on it.
func (*taskManager) definitionPath() (string, error) {
	dir, err := os.UserConfigDir()
	if err != nil {
		return "", fmt.Errorf("svc: config dir: %w", err)
	}
	return filepath.Join(dir, "teraflock", taskName+".task.xml"), nil
}

// taskUser is the account the task runs as, in DOMAIN\user form.
func taskUser() (string, error) {
	u, err := user.Current()
	if err != nil {
		return "", fmt.Errorf("svc: current user: %w", err)
	}
	return u.Username, nil
}

// renderTaskXML builds the Task Scheduler definition. Separated (and
// pure) for the tests, which lock in the restart cap, the log wiring
// and the quoting.
//
//   - LogonTrigger for the installing user, InteractiveToken,
//     LeastPrivilege: no elevation, the operator's own session.
//   - RestartOnFailure 5 × PT1M is the restart-storm cap (the systemd
//     unit's StartLimitBurst=5/60s): a daemon that cannot start (missing
//     runtime, bad config) is retried five times, then left stopped for
//     tera status to see.
//   - ExecutionTimeLimit PT0S: never killed for running "too long".
//   - DisallowStartIfOnBatteries/StopIfGoingOnBatteries false: battery
//     is the governor's call (serve_on_battery), not the scheduler's.
//   - Priority 5 = NORMAL_PRIORITY_CLASS: same reasoning as the launchd
//     ProcessType Standard — QoS throttling starved token streaming;
//     being polite is the governor's job.
//   - Hidden: no entry in the operator's task list UI clutter; schtasks
//     /Query still shows it.
func renderTaskXML(binPath string, args []string, opts Options, userID string) string {
	if opts.LogPath != "" {
		args = append(append([]string{}, args...), "--log-file", opts.LogPath)
	}
	quoted := make([]string, 0, len(args))
	for _, a := range args {
		quoted = append(quoted, quoteArg(a))
	}
	return fmt.Sprintf(`<?xml version="1.0" encoding="UTF-16"?>
<Task version="1.4" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">
  <RegistrationInfo>
    <Description>Teraflock node daemon</Description>
    <URI>\%[1]s</URI>
  </RegistrationInfo>
  <Triggers>
    <LogonTrigger>
      <Enabled>true</Enabled>
      <UserId>%[2]s</UserId>
    </LogonTrigger>
  </Triggers>
  <Principals>
    <Principal id="Author">
      <UserId>%[2]s</UserId>
      <LogonType>InteractiveToken</LogonType>
      <RunLevel>LeastPrivilege</RunLevel>
    </Principal>
  </Principals>
  <Settings>
    <MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>
    <DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>
    <StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>
    <AllowHardTerminate>true</AllowHardTerminate>
    <StartWhenAvailable>true</StartWhenAvailable>
    <RunOnlyIfNetworkAvailable>false</RunOnlyIfNetworkAvailable>
    <IdleSettings>
      <StopOnIdleEnd>false</StopOnIdleEnd>
      <RestartOnIdle>false</RestartOnIdle>
    </IdleSettings>
    <AllowStartOnDemand>true</AllowStartOnDemand>
    <Enabled>true</Enabled>
    <Hidden>true</Hidden>
    <RunOnlyIfIdle>false</RunOnlyIfIdle>
    <DisallowStartOnRemoteAppSession>false</DisallowStartOnRemoteAppSession>
    <UseUnifiedSchedulingEngine>true</UseUnifiedSchedulingEngine>
    <WakeToRun>false</WakeToRun>
    <ExecutionTimeLimit>PT0S</ExecutionTimeLimit>
    <Priority>5</Priority>
    <RestartOnFailure>
      <Interval>PT1M</Interval>
      <Count>5</Count>
    </RestartOnFailure>
  </Settings>
  <Actions Context="Author">
    <Exec>
      <Command>%[3]s</Command>
      <Arguments>%[4]s</Arguments>
      <WorkingDirectory>%[5]s</WorkingDirectory>
    </Exec>
  </Actions>
</Task>
`, taskName, xmlEscape(userID), xmlEscape(binPath), xmlEscape(strings.Join(quoted, " ")), xmlEscape(filepath.Dir(binPath)))
}

// quoteArg wraps an argument in double quotes when the Windows command
// line would otherwise split it (paths under Program Files, log paths
// with spaces in the user name). Embedded quotes are backslash-escaped
// per the MSVC/Go argv rules.
func quoteArg(a string) string {
	if a != "" && !strings.ContainsAny(a, " \t\"") {
		return a
	}
	return `"` + strings.ReplaceAll(a, `"`, `\"`) + `"`
}

func xmlEscape(s string) string {
	var b strings.Builder
	_ = xml.EscapeText(&b, []byte(s))
	return b.String()
}

// utf16LEBOM encodes the definition the way schtasks /Query /XML exports
// it (and the declaration promises): UTF-16 little-endian with a BOM.
func utf16LEBOM(s string) []byte {
	u := utf16.Encode([]rune(s))
	out := make([]byte, 0, 2+2*len(u))
	out = append(out, 0xFF, 0xFE)
	for _, c := range u {
		out = append(out, byte(c), byte(c>>8))
	}
	return out
}

func schtasks(ctx context.Context, args ...string) (string, error) {
	out, err := quietexec.CommandContext(ctx, "schtasks", args...).CombinedOutput()
	msg := strings.TrimSpace(string(out))
	if err != nil {
		if msg == "" {
			msg = err.Error()
		}
		return msg, fmt.Errorf("svc: schtasks %s: %w (%s)", args[0], err, msg)
	}
	return msg, nil
}

func (m *taskManager) Install(ctx context.Context, binPath string, args []string, opts Options) error {
	path, err := m.definitionPath()
	if err != nil {
		return err
	}
	userID, err := taskUser()
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return fmt.Errorf("svc: mkdir %s: %w", filepath.Dir(path), err)
	}
	if err := os.WriteFile(path, utf16LEBOM(renderTaskXML(binPath, args, opts, userID)), 0o644); err != nil {
		return fmt.Errorf("svc: write task definition: %w", err)
	}
	// /F replaces an existing registration (re-running tera up after a
	// binary or log path change). The principal comes from the XML: /RU
	// without /RP would prompt for a password on stdin and hang tera up.
	if _, err := schtasks(ctx, "/Create", "/TN", taskName, "/XML", path, "/F"); err != nil {
		return err
	}
	return nil
}

func (m *taskManager) Uninstall(ctx context.Context) error {
	st, err := m.Status(ctx)
	if err != nil {
		return err
	}
	if st != StatusNotInstalled {
		_ = m.Stop(ctx)
		if _, err := schtasks(ctx, "/Delete", "/TN", taskName, "/F"); err != nil {
			return err
		}
	}
	path, err := m.definitionPath()
	if err != nil {
		return err
	}
	if err := os.Remove(path); err != nil && !os.IsNotExist(err) {
		return fmt.Errorf("svc: remove task definition: %w", err)
	}
	return nil
}

func (*taskManager) Start(ctx context.Context) error {
	if _, err := schtasks(ctx, "/Change", "/TN", taskName, "/ENABLE"); err != nil {
		return err
	}
	if _, err := schtasks(ctx, "/Run", "/TN", taskName); err != nil {
		return err
	}
	return nil
}

func (m *taskManager) Stop(ctx context.Context) error {
	st, err := m.Status(ctx)
	if err != nil {
		return err
	}
	if st == StatusNotInstalled {
		return errors.New("svc: flockd task is not installed (run `tera up`)")
	}
	// The task is ended whatever Status said, so that a running daemon is
	// never left behind a "stopped" answer; a failure only counts when the
	// task was seen running.
	if _, err := schtasks(ctx, "/End", "/TN", taskName); err != nil && st == StatusRunning {
		return err
	}
	if _, err := schtasks(ctx, "/Change", "/TN", taskName, "/DISABLE"); err != nil {
		return err
	}
	return nil
}

// taskRunningResult is SCHED_S_TASK_RUNNING (0x41301) in decimal: what
// Task Scheduler reports as a task's last result for as long as an
// instance of it is running.
const taskRunningResult = "267009"

// lastResultColumn is where "Last Result" sits in a row of
// `schtasks /Query /FO CSV /V` (HostName, TaskName, Next Run Time, Status,
// Logon Mode, Last Run Time, Last Result, ...).
const lastResultColumn = 6

// Status reports whether the task exists and whether it is running,
// without PowerShell (this used to be a hidden `powershell
// Get-ScheduledTask`, the kind of child an antivirus behaviour model
// flags in an unsigned program).
//
// schtasks prints its Status column in the display language ("Running",
// "Wird ausgeführt"), so that column is not read. Two things are, and
// neither is translated: the exit code, which is non-zero when there is no
// such task, and the Last Result column, a number that is 267009 while an
// instance is running. TestTaskManagerLive checks every state against
// Get-ScheduledTask on a real Task Scheduler.
func (*taskManager) Status(ctx context.Context) (Status, error) {
	out, err := quietexec.CommandContext(ctx, "schtasks", "/Query", "/TN", taskName, "/FO", "CSV", "/NH", "/V").Output()
	if err != nil {
		var exit *exec.ExitError
		if errors.As(err, &exit) {
			// schtasks ran and found no task of that name.
			return StatusNotInstalled, nil
		}
		return StatusUnknown, fmt.Errorf("svc: schtasks /Query: %w", err)
	}
	return parseTaskQuery(out), nil
}

// parseTaskQuery reads the rows schtasks printed for the task (one per
// trigger). Running when any row carries the running result, stopped when
// there are rows and none does (ready, disabled and queued are all
// "installed, not running"), unknown when nothing could be read.
func parseTaskQuery(out []byte) Status {
	r := csv.NewReader(bytes.NewReader(out))
	r.FieldsPerRecord = -1
	r.LazyQuotes = true
	st := StatusUnknown
	for {
		rec, err := r.Read()
		if err != nil {
			// io.EOF, or a row the reader could not make sense of: what
			// was read so far stands.
			return st
		}
		if len(rec) <= lastResultColumn {
			continue
		}
		if strings.TrimSpace(rec[lastResultColumn]) == taskRunningResult {
			return StatusRunning
		}
		st = StatusStopped
	}
}
