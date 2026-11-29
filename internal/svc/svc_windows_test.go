//go:build windows

package svc

import (
	"context"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// Lock in the restart-storm cap (the systemd StartLimitBurst incident),
// the interactive-session principal the idle source depends on, the
// log-file wiring and the quoting of paths with spaces.
func TestRenderTaskXML(t *testing.T) {
	x := renderTaskXML(`C:\Program Files\Teraflock\flockd.exe`, []string{"--standalone"},
		Options{LogPath: `C:\Users\Jane Doe\.teraflock\flockd.log`}, `DESKTOP-1\Jane Doe`)
	for _, want := range []string{
		`<URI>\flockd</URI>`,
		`<LogonType>InteractiveToken</LogonType>`,
		`<RunLevel>LeastPrivilege</RunLevel>`,
		`<UserId>DESKTOP-1\Jane Doe</UserId>`,
		`<LogonTrigger>`,
		`<Interval>PT1M</Interval>`,
		`<Count>5</Count>`,
		`<ExecutionTimeLimit>PT0S</ExecutionTimeLimit>`,
		`<DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>`,
		`<StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>`,
		`<Priority>5</Priority>`,
		`<Command>C:\Program Files\Teraflock\flockd.exe</Command>`,
		`<Arguments>--standalone --log-file &#34;C:\Users\Jane Doe\.teraflock\flockd.log&#34;</Arguments>`,
		`<WorkingDirectory>C:\Program Files\Teraflock</WorkingDirectory>`,
	} {
		if !strings.Contains(x, want) {
			t.Errorf("task xml missing %q\n---\n%s", want, x)
		}
	}
	if noLog := renderTaskXML(`C:\flockd.exe`, nil, Options{}, `X\y`); strings.Contains(noLog, "--log-file") {
		t.Error("--log-file rendered without a LogPath")
	}
	if !strings.Contains(renderTaskXML(`C:\flockd.exe`, nil, Options{}, `X\y`), `<Arguments></Arguments>`) {
		t.Error("no args should render an empty Arguments element")
	}
	if esc := renderTaskXML(`C:\a&b\flockd.exe`, nil, Options{}, `X\y`); !strings.Contains(esc, `C:\a&amp;b\flockd.exe`) {
		t.Errorf("XML escaping: %s", esc)
	}
}

func TestQuoteArg(t *testing.T) {
	cases := map[string]string{
		"--standalone":        "--standalone",
		`C:\plain\path`:       `C:\plain\path`,
		`C:\with space\x.log`: `"C:\with space\x.log"`,
		`say "hi"`:            `"say \"hi\""`,
		"":                    `""`,
	}
	for in, want := range cases {
		if got := quoteArg(in); got != want {
			t.Errorf("quoteArg(%q) = %s, want %s", in, got, want)
		}
	}
}

func TestUTF16LEBOM(t *testing.T) {
	b := utf16LEBOM("<T/>")
	want := []byte{0xFF, 0xFE, '<', 0, 'T', 0, '/', 0, '>', 0}
	if string(b) != string(want) {
		t.Errorf("utf16LEBOM = % x, want % x", b, want)
	}
}

// Rows as `schtasks /Query /TN flockd /FO CSV /NH /V` prints them. Only
// the seventh field is read, so the text around it may be in any language.
func TestParseTaskQuery(t *testing.T) {
	const (
		running  = `"PC","\flockd","N/A","Running","Interactive only","11/29/2026 9:14:02 AM","267009","PC\ander","C:\Users\ander\.teraflock\bin\flockd.exe --log-file ""C:\Users\ander\a, b\flockd.log""","N/A","Teraflock node daemon","Enabled"` + "\r\n"
		ready    = `"PC","\flockd","N/A","Ready","Interactive only","11/29/2026 9:14:02 AM","267014","PC\ander","flockd.exe","N/A","Teraflock node daemon","Enabled"` + "\r\n"
		never    = `"PC","\flockd","N/A","Ready","Interactive only","11/30/1999 12:00:00 AM","267011","PC\ander","flockd.exe","N/A","Teraflock node daemon","Enabled"` + "\r\n"
		disabled = `"PC","\flockd","N/A","Disabled","Interactive only","11/29/2026 9:14:02 AM","0","PC\ander","flockd.exe","N/A","Teraflock node daemon","Disabled"` + "\r\n"
		german   = `"PC","\flockd","Nicht zutreffend","Wird ausgeführt","Nur interaktiv","29.11.2026 09:14:02","267009","PC\ander","flockd.exe","Nicht zutreffend","Teraflock node daemon","Aktiviert"` + "\r\n"
	)
	cases := []struct {
		name, out string
		want      Status
	}{
		{"running", running, StatusRunning},
		{"ended by tera down", ready, StatusStopped},
		{"never run", never, StatusStopped},
		{"disabled", disabled, StatusStopped},
		{"running, German Windows", german, StatusRunning},
		{"two triggers, one row running", ready + running, StatusRunning},
		{"nothing printed", "", StatusUnknown},
		{"not a table", "ERROR: something else\r\n", StatusUnknown},
	}
	for _, c := range cases {
		if got := parseTaskQuery([]byte(c.out)); got != c.want {
			t.Errorf("%s: parseTaskQuery = %s, want %s", c.name, got, c.want)
		}
	}
}

// powershellTaskState is the check Status replaced: Get-ScheduledTask's
// State, whose names are the same in every display language. The test
// uses it as the reference; "" when PowerShell cannot be run here.
func powershellTaskState(ctx context.Context) Status {
	const script = `$t = Get-ScheduledTask -TaskName '` + taskName + `' -ErrorAction SilentlyContinue; if ($t) { $t.State.ToString() } else { 'NotInstalled' }`
	out, err := exec.CommandContext(ctx, "powershell", "-NoProfile", "-NonInteractive", "-Command", script).Output()
	if err != nil {
		return ""
	}
	switch strings.TrimSpace(string(out)) {
	case "Running":
		return StatusRunning
	case "Ready", "Disabled", "Queued":
		return StatusStopped
	case "NotInstalled":
		return StatusNotInstalled
	}
	return StatusUnknown
}

// sameAsPowerShell fails the test when Status and Get-ScheduledTask
// disagree about the task at this point.
func sameAsPowerShell(t *testing.T, ctx context.Context, m *taskManager, when string) Status {
	t.Helper()
	want := powershellTaskState(ctx)
	got, err := m.Status(ctx)
	if err != nil {
		t.Fatalf("Status %s: %v", when, err)
	}
	if want == "" {
		t.Logf("%s: Status = %s (PowerShell not usable here, nothing to compare with)", when, got)
		return got
	}
	if got != want {
		raw, _ := exec.CommandContext(ctx, "schtasks", "/Query", "/TN", taskName, "/FO", "CSV", "/NH", "/V").CombinedOutput()
		t.Errorf("%s: Status = %s, Get-ScheduledTask says %s; schtasks printed: %s", when, got, want, raw)
	}
	return got
}

// sameAsPowerShellQuiet is Status alone, for a wait loop where the task
// is changing state and a comparison would race.
func sameAsPowerShellQuiet(ctx context.Context, m *taskManager) Status {
	st, _ := m.Status(ctx)
	return st
}

// The live test registers this test binary, copied under fakeDaemonName,
// as the task's program.
const (
	fakeDaemonName   = "fake-flockd.exe"
	fakeDaemonMarker = "ran.txt"
)

func TestMain(m *testing.M) {
	if self, err := os.Executable(); err == nil && strings.EqualFold(filepath.Base(self), fakeDaemonName) {
		line := "started " + strings.Join(os.Args[1:], " ")
		_ = os.WriteFile(filepath.Join(filepath.Dir(self), fakeDaemonMarker), []byte(line), 0o644)
		time.Sleep(40 * time.Second)
		os.Exit(0)
	}
	os.Exit(m.Run())
}

// Live smoke test against the real Task Scheduler (runs on the
// windows-latest CI lane; set FLOCKD_SVC_LIVE=1 to run it elsewhere —
// it registers and removes a task named flockd, so not on a box that
// has the daemon installed). The "daemon" is a stand-in that writes a
// marker and stays up for a while, so the task can be started, seen and
// ended without a flockd.exe.
func TestTaskManagerLive(t *testing.T) {
	if os.Getenv("FLOCKD_SVC_LIVE") == "" && os.Getenv("GITHUB_ACTIONS") == "" {
		t.Skip("set FLOCKD_SVC_LIVE=1 to exercise schtasks for real")
	}
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()
	m := &taskManager{}

	if st := sameAsPowerShell(t, ctx, m, "before install"); st != StatusNotInstalled {
		t.Fatalf("a flockd task already exists (state %s); refusing to clobber it", st)
	}

	dir := t.TempDir()
	// schtasks /End returns before the processes it ended have let go of
	// their files, and t.TempDir fails the test when it cannot delete the
	// folder. Runs after the Uninstall cleanup below, before TempDir's.
	t.Cleanup(func() {
		deadline := time.Now().Add(15 * time.Second)
		for os.RemoveAll(dir) != nil && time.Now().Before(deadline) {
			time.Sleep(200 * time.Millisecond)
		}
		if err := os.RemoveAll(dir); err != nil {
			ps, _ := exec.Command("powershell", "-NoProfile", "-NonInteractive", "-Command",
				`Get-CimInstance Win32_Process | Where-Object { $_.Name -match 'fake-flockd|cmd|schtasks' } | ForEach-Object { "$($_.ProcessId) parent=$($_.ParentProcessId) $($_.Name) :: $($_.CommandLine)" }`).CombinedOutput()
			t.Errorf("the folder is still in use 15s after the task was ended (%v); processes:\n%s", err, ps)
		}
	})
	marker := filepath.Join(dir, fakeDaemonMarker)
	bin := filepath.Join(dir, fakeDaemonName)
	// The "daemon" is this test binary under another name (TestMain): one
	// process, like flockd.exe, which records that it ran and what it was
	// given (the task passes --log-file <path>) and then stays up, so
	// Running can be seen and Stop ends a task that is really running. It
	// must not start children: schtasks /End ends the task's own process
	// only, and a batch file's ping.exe outlived it on the CI runner.
	self, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	body, err := os.ReadFile(self)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(bin, body, 0o755); err != nil {
		t.Fatal(err)
	}
	logPath := filepath.Join(dir, "flockd.log")
	if err := m.Install(ctx, bin, []string{"--standalone"}, Options{LogPath: logPath}); err != nil {
		t.Fatalf("Install: %v", err)
	}
	t.Cleanup(func() {
		if err := m.Uninstall(context.Background()); err != nil {
			t.Errorf("cleanup Uninstall: %v", err)
		}
	})
	def, err := m.definitionPath()
	if err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(def); err != nil {
		t.Errorf("definition file not written: %v", err)
	}
	if st := sameAsPowerShell(t, ctx, m, "after install"); st != StatusStopped {
		t.Fatalf("Status after install = %s; want stopped", st)
	}
	// schtasks /Query is the operator-visible check the issue names.
	if out, err := exec.CommandContext(ctx, "schtasks", "/Query", "/TN", taskName).CombinedOutput(); err != nil {
		t.Errorf("schtasks /Query /TN flockd: %v (%s)", err, out)
	}

	if err := m.Start(ctx); err != nil {
		t.Fatalf("Start: %v", err)
	}
	deadline := time.Now().Add(30 * time.Second)
	for {
		if b, err := os.ReadFile(marker); err == nil {
			got := strings.TrimSpace(string(b))
			if !strings.Contains(got, "--standalone") || !strings.Contains(got, "--log-file") || !strings.Contains(got, logPath) {
				t.Errorf("fake daemon argv = %q; want --standalone and --log-file %s", got, logPath)
			}
			break
		}
		if time.Now().After(deadline) {
			t.Fatal("task started but the fake daemon never ran (marker missing after 30s)")
		}
		time.Sleep(200 * time.Millisecond)
	}
	// The script is pinging: the task is running.
	if st := sameAsPowerShell(t, ctx, m, "while the fake daemon runs"); st != StatusRunning {
		t.Errorf("Status while the fake daemon runs = %s; want running", st)
	}

	if err := m.Stop(ctx); err != nil {
		t.Fatalf("Stop: %v", err)
	}
	if st := sameAsPowerShell(t, ctx, m, "after stop"); st != StatusStopped {
		t.Errorf("Status after stop = %s; want stopped (disabled)", st)
	}
	// Stopping a task that is not running is not an error: tera down on a
	// node that is already down.
	if err := m.Stop(ctx); err != nil {
		t.Errorf("Stop when already stopped: %v", err)
	}
	// And it comes back: Start after Stop enables and runs it again.
	if err := m.Start(ctx); err != nil {
		t.Fatalf("Start after stop: %v", err)
	}
	started := time.Now()
	for {
		if st := sameAsPowerShellQuiet(ctx, m); st == StatusRunning {
			break
		}
		if time.Since(started) > 30*time.Second {
			t.Fatal("the task did not run again after Stop and Start")
		}
		time.Sleep(300 * time.Millisecond)
	}
	if err := m.Stop(ctx); err != nil {
		t.Fatalf("second Stop: %v", err)
	}
	if st := sameAsPowerShell(t, ctx, m, "after the second stop"); st != StatusStopped {
		t.Errorf("Status after the second stop = %s; want stopped", st)
	}

	if err := m.Uninstall(ctx); err != nil {
		t.Fatalf("Uninstall: %v", err)
	}
	if st := sameAsPowerShell(t, ctx, m, "after uninstall"); st != StatusNotInstalled {
		t.Errorf("Status after uninstall = %s; want not-installed", st)
	}
	if out, err := exec.CommandContext(ctx, "schtasks", "/Query", "/TN", taskName).CombinedOutput(); err == nil {
		t.Errorf("schtasks still finds the task after uninstall: %s", out)
	}
	if _, err := os.Stat(def); !os.IsNotExist(err) {
		t.Errorf("definition file still present after uninstall: %v", err)
	}
}
