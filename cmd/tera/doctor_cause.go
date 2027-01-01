package main

// What is behind a node that stays at "starting" or does not come up: the
// program that holds the local API's port, the reason in the daemon's
// log, this machine's clock, and the proxy settings the service sees.

import (
	"context"
	"crypto/x509"
	"encoding/csv"
	"errors"
	"fmt"
	"net"
	"net/http"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/teraflock/flockd/internal/quietexec"
)

// ---- who holds the port ----

// portHolder is the program listening on a port.
type portHolder struct {
	Name string
	PID  int
}

// doctorPort finds the program listening on a local TCP port. ok is false
// when that is nobody, or a program this user may not see.
type doctorPort interface {
	Holder(ctx context.Context, port string) (h portHolder, ok bool)
}

const doctorPortTimeout = 4 * time.Second

// portStranger is the program on the local API's port when that is
// certainly not flockd.
func (e *doctorEnv) portStranger(ctx context.Context) (h portHolder, port string, ok bool) {
	u, err := url.Parse(e.apiBase)
	if err != nil || e.ports == nil {
		return h, "", false
	}
	if ip := net.ParseIP(u.Hostname()); u.Hostname() != "localhost" && (ip == nil || !ip.IsLoopback()) {
		return h, "", false // another machine's port
	}
	pctx, cancel := context.WithTimeout(ctx, doctorPortTimeout)
	defer cancel()
	h, ok = e.ports.Holder(pctx, u.Port())
	name := strings.TrimSuffix(strings.ToLower(h.Name), ".exe")
	return h, u.Port(), ok && h.Name != "" && name != "flockd"
}

// hostPorts asks the OS's own tool. Only programs of this user are named
// on macOS and Linux.
type hostPorts struct{}

func (hostPorts) Holder(ctx context.Context, port string) (portHolder, bool) {
	out := func(name string, args ...string) string {
		b, _ := quietexec.CommandContext(ctx, name, args...).Output()
		return string(b)
	}
	switch runtime.GOOS {
	case "darwin":
		return parseLsof(out("lsof", "-nP", "-iTCP:"+port, "-sTCP:LISTEN", "-Fpc"))
	case "linux":
		return parseSS(out("ss", "-H", "-ltnp", "sport = :"+port))
	case "windows":
		pid := parseNetstat(out("netstat", "-ano", "-p", "TCP"), port)
		if pid == 0 {
			return portHolder{}, false
		}
		name := parseTasklist(out("tasklist", "/FI", "PID eq "+strconv.Itoa(pid), "/FO", "CSV", "/NH"))
		return portHolder{Name: name, PID: pid}, name != ""
	}
	return portHolder{}, false
}

// parseLsof reads `lsof -Fpc`: a p<pid> line, then its c<command> line.
func parseLsof(out string) (h portHolder, ok bool) {
	for _, line := range strings.Split(out, "\n") {
		switch {
		case strings.HasPrefix(line, "p") && h.PID == 0:
			h.PID, _ = strconv.Atoi(line[1:])
		case strings.HasPrefix(line, "c") && h.PID != 0:
			h.Name = line[1:]
			return h, h.Name != ""
		}
	}
	return h, false
}

var ssUser = regexp.MustCompile(`users:\(\("([^"]+)",pid=(\d+)`)

// parseSS reads the process column of `ss -ltnp`.
func parseSS(out string) (h portHolder, ok bool) {
	m := ssUser.FindStringSubmatch(out)
	if m == nil {
		return h, false
	}
	h.Name = m[1]
	h.PID, _ = strconv.Atoi(m[2])
	return h, true
}

// parseNetstat finds the pid listening on port in `netstat -ano -p TCP`.
// A listener is the row whose remote port is 0; the state column is
// translated on a localised Windows.
func parseNetstat(out, port string) int {
	for _, line := range strings.Split(out, "\n") {
		f := strings.Fields(line)
		if len(f) < 4 || f[0] != "TCP" || !strings.HasSuffix(f[1], ":"+port) || !strings.HasSuffix(f[2], ":0") {
			continue
		}
		if pid, err := strconv.Atoi(f[len(f)-1]); err == nil {
			return pid
		}
	}
	return 0
}

// parseTasklist reads the image name from `tasklist /FO CSV /NH`.
func parseTasklist(out string) string {
	rec, err := csv.NewReader(strings.NewReader(strings.TrimSpace(out))).Read()
	if err != nil || len(rec) < 2 {
		return ""
	}
	return rec[0]
}

// ---- what the log says ----

// bootCause is a known reason for a start that fails, with its fix.
type bootCause struct{ text, remedy string }

// defaultModelRetry is the daemon's log message each time the default
// model could not be fetched or loaded (cmd/flockd/defaultmodel.go).
const defaultModelRetry = "default model not loaded yet"

// bootCauseOf recognises the reason in one log line.
func bootCauseOf(env *doctorEnv, line string) (bootCause, bool) {
	low := strings.ToLower(line)
	has := func(subs ...string) bool {
		for _, s := range subs {
			if strings.Contains(low, s) {
				return true
			}
		}
		return false
	}
	restart := ", then restart the node: " + env.restart() + "."
	switch {
	case has("address already in use", "only one usage of each socket address"):
		return bootCause{"Another program uses the port of the local API",
			"Stop the other program, or set local_api.listen in " + env.cfgPath + " to another port" + restart}, true
	case has("no space left on device", "not enough space on the disk"):
		return bootCause{"The disk is full", "Free up disk space on the volume with " + env.dataDir + restart}, true
	case has("models: cannot fit"):
		return bootCause{"The model does not fit the disk space the node may use",
			"Raise the limit (" + env.cmd("limits --help") + "), or remove a model you do not need with " + env.cmd("models rm <id>") + "."}, true
	case has("enrollment failed") && has("claim code:", "invalid or used", "code = permissiondenied", "code = unauthenticated", "code = invalidargument", "code = notfound", "code = failedprecondition"):
		return bootCause{"The mesh refused the claim code (a code works once and expires)",
			"Get a new code with " + env.cmd("login") + "."}, true
	case has("enrollment failed", "enrollment dial"):
		return bootCause{"The node could not reach the mesh to enroll; its claim code is kept",
			"See the Mesh check" + restart}, true
	case has("never became healthy", "it exited"):
		return bootCause{"The runtime does not start",
			"See the Hardware and runtime check, which starts it and says why."}, true
	case has("sha256 mismatch"):
		return bootCause{"A download arrived damaged",
			"Wait for the next attempt. If it repeats, a proxy or security product may be changing downloads."}, true
	case has("permission denied", "access is denied"):
		return bootCause{"flockd may not write to a file it needs",
			"Check that your user owns " + env.dataDir + " and everything in it" + restart}, true
	case has("no such host", "connection refused", "network is unreachable", "no route to host", "i/o timeout", "tls handshake timeout"):
		return bootCause{"The node could not reach the network", "Check this machine's internet connection."}, true
	}
	return bootCause{}, false
}

// lastLineWith is the most recent log line containing sub.
func lastLineWith(tail, sub string) string {
	lines := strings.Split(tail, "\n")
	for i := len(lines) - 1; i >= 0; i-- {
		if strings.Contains(lines[i], sub) {
			return shorten(strings.TrimSpace(lines[i]), 400)
		}
	}
	return ""
}

// ---- the clock ----

// doctorClock compares this machine's clock with a server's. A positive
// skew means this machine is ahead.
type doctorClock interface {
	Skew(ctx context.Context) (time.Duration, error)
}

const (
	doctorClockTimeout = 5 * time.Second
	// doctorClockLimit is the skew worth a warning: TLS and the node's
	// certificate compare dates with this clock.
	doctorClockLimit = 2 * time.Minute
)

// httpClock reads the Date header of the host the runtime manifest comes
// from, which the doctor contacts anyway.
type httpClock struct{ url string }

func (c httpClock) Skew(ctx context.Context) (time.Duration, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodHead, c.url, nil)
	if err != nil {
		return 0, err
	}
	start := time.Now()
	resp, err := (&http.Client{
		Timeout: doctorClockTimeout,
	}).Do(req)
	// A clock that is far off makes the server's certificate look expired
	// or not yet valid, and the dates in it bound the real time.
	var inv x509.CertificateInvalidError
	if errors.As(err, &inv) && inv.Reason == x509.Expired && inv.Cert != nil {
		if now := time.Now(); now.Before(inv.Cert.NotBefore) {
			return now.Sub(inv.Cert.NotBefore), nil
		} else if now.After(inv.Cert.NotAfter) {
			return now.Sub(inv.Cert.NotAfter), nil
		}
	}
	if err != nil {
		return 0, err
	}
	_ = resp.Body.Close()
	now := start.Add(time.Since(start) / 2)
	date, err := http.ParseTime(resp.Header.Get("Date"))
	if err != nil {
		return 0, errors.New("the server sent no date")
	}
	return now.Sub(date), nil
}

// checkClock adds a warning when this machine's clock is off.
func checkClock(ctx context.Context, env *doctorEnv, f *finding) {
	if env.skew == nil {
		return
	}
	cctx, cancel := context.WithTimeout(ctx, doctorClockTimeout)
	defer cancel()
	skew, err := env.skew.Skew(cctx)
	if err != nil || skew.Abs() < doctorClockLimit {
		return
	}
	dir := "ahead"
	if skew < 0 {
		dir = "behind"
	}
	f.raise(doctorWarn,
		"Turn on automatic date and time in the system settings, then restart the node: "+env.restart()+".",
		"This machine's clock is %s %s. The mesh connection and the node's certificate depend on the right time.", skew.Abs().Round(time.Second), dir)
}

// ---- the proxy settings ----

// proxyVars are the variables the daemon's connections obey.
var proxyVars = []string{"HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY", "NO_PROXY"}

// doctorProxy reads the proxy variables of this shell and of the service.
// known is false when the service's environment cannot be read.
type doctorProxy interface {
	Shell() map[string]string
	Service(ctx context.Context) (vars map[string]string, known bool)
}

type hostProxy struct{}

func (hostProxy) Shell() map[string]string { return pickProxy(os.Environ()) }

func (hostProxy) Service(ctx context.Context) (map[string]string, bool) {
	switch runtime.GOOS {
	case "linux":
		out, err := quietexec.CommandContext(ctx, "systemctl", "--user", "show-environment").Output()
		return pickProxy(strings.Split(string(out), "\n")), err == nil
	case "darwin":
		var env []string
		for _, v := range proxyVars {
			for _, name := range []string{v, strings.ToLower(v)} {
				out, err := quietexec.CommandContext(ctx, "launchctl", "getenv", name).Output()
				var ee *exec.ExitError
				if err != nil && !errors.As(err, &ee) {
					return nil, false
				}
				if s := strings.TrimSpace(string(out)); s != "" {
					env = append(env, name+"="+s)
				}
			}
		}
		return pickProxy(env), true
	}
	return nil, false
}

// pickProxy keeps the proxy variables of an environment, by upper-case
// name, without any user name or password in them.
func pickProxy(environ []string) map[string]string {
	out := map[string]string{}
	for _, kv := range environ {
		k, v, _ := strings.Cut(kv, "=")
		k = strings.ToUpper(k)
		for _, want := range proxyVars {
			if k == want && v != "" {
				out[k] = redactURLs(v)
			}
		}
	}
	return out
}

func proxyText(vars map[string]string) string {
	var parts []string
	for k, v := range vars {
		if k != "NO_PROXY" {
			parts = append(parts, k+"="+v)
		}
	}
	sort.Strings(parts)
	return strings.Join(parts, ", ")
}

// checkProxy says which proxy the service uses. The doctor's own probe
// goes to the coordinator directly, so a difference matters when that
// failed.
func checkProxy(ctx context.Context, env *doctorEnv, f *finding) {
	if env.proxy == nil {
		return
	}
	pctx, cancel := context.WithTimeout(ctx, 3*time.Second)
	defer cancel()
	service, known := env.proxy.Service(pctx)
	shell, svcText := proxyText(env.proxy.Shell()), proxyText(service)
	switch {
	case svcText != "":
		f.note("The flockd service connects through a proxy (%s); this check connected directly.", svcText)
	case shell == "":
	case known:
		f.note("This terminal uses a proxy (%s), but the flockd service does not see that setting and connects directly.", shell)
		if f.status == doctorFail {
			f.remedy += fmt.Sprintf(" If this network needs the proxy, give the service the same setting (%s).", proxyHow(env))
		}
	default:
		f.note("This terminal uses a proxy (%s). It could not be read whether the flockd service does.", shell)
	}
}

func proxyHow(env *doctorEnv) string {
	if env.goos == "darwin" {
		return "`launchctl setenv HTTPS_PROXY <url>`, then " + env.restart()
	}
	return "`systemctl --user set-environment HTTPS_PROXY=<url>`, then " + env.restart()
}

// extraLogPath is a log file the configuration names besides the one in
// the data directory ("" = none).
func (e *doctorEnv) extraLogPath() string {
	if p := e.cfg.Log.File; p != "" && filepath.Clean(p) != filepath.Join(e.dataDir, "flockd.log") {
		return p
	}
	return ""
}
