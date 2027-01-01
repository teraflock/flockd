package main

import (
	"context"
	"errors"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"runtime"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/teraflock/flockd/internal/localapi/client"
	"github.com/teraflock/flockd/internal/svc"
)

type stubPort struct {
	h  portHolder
	ok bool
}

func (s stubPort) Holder(context.Context, string) (portHolder, bool) { return s.h, s.ok }

type stubClock struct {
	skew time.Duration
	err  error
}

func (s stubClock) Skew(context.Context) (time.Duration, error) { return s.skew, s.err }

type stubProxy struct {
	shell, service map[string]string
	known          bool
}

func (s stubProxy) Shell() map[string]string                          { return s.shell }
func (s stubProxy) Service(context.Context) (map[string]string, bool) { return s.service, s.known }

func TestCheckDaemonNamesTheCause(t *testing.T) {
	down := func(env *doctorEnv, d *stubDaemon, st svc.Status, log string) {
		d.statusErr, env.service, env.logs = daemonDownErr(), stubService{st: st}, stubLogs(log)
	}
	python := stubPort{portHolder{"python3", 4242}, true}
	runDoctorCases(t, checkDaemon, []doctorCase{
		{name: "another program answers on the port", want: doctorFail,
			mutate: func(env *doctorEnv, d *stubDaemon) {
				d.statusErr, env.ports = &client.APIError{Status: 404}, python
			}, detail: []string{"Port 7777 is used by another program, python3 (process 4242)"}, remedy: []string{"Stop python3", "local_api.listen"}},
		{name: "another program holds the port and does not speak http", want: doctorFail,
			mutate: func(env *doctorEnv, d *stubDaemon) { down(env, d, svc.StatusRunning, ""); env.ports = python },
			detail: []string{"python3"}},
		{name: "flockd itself holds the port", want: doctorWarn,
			mutate: func(env *doctorEnv, d *stubDaemon) {
				down(env, d, svc.StatusRunning, "")
				env.ports = stubPort{portHolder{"flockd.exe", 1}, true}
			}, absent: []string{"another program"}},
		{name: "a 401 behind a forwarded port keeps the token advice", want: doctorFail,
			mutate: func(env *doctorEnv, d *stubDaemon) {
				d.statusErr, env.ports = &client.APIError{Status: 401}, stubPort{portHolder{"ssh", 7}, true}
			}, detail: []string{"rejects the local token", "is ssh (process 7)"}, remedy: []string{"--data-dir"}},
		{name: "port in use, from the log", want: doctorFail,
			mutate: func(env *doctorEnv, d *stubDaemon) {
				down(env, d, svc.StatusRunning, "flockd: listen tcp 127.0.0.1:7777: bind: address already in use\n")
			}, detail: []string{"Another program uses the port"}, remedy: []string{"local_api.listen"}},
		{name: "bad claim code", want: doctorFail,
			mutate: func(env *doctorEnv, d *stubDaemon) {
				down(env, d, svc.StatusRunning, "flockd: enrollment failed (claim code kept at /d/claim_code): enroll: rpc error: code = PermissionDenied desc = invalid or used claim code\n")
			}, detail: []string{"refused the claim code"}, remedy: []string{"tera login"}},
		{name: "mesh unreachable while enrolling is not a bad code", want: doctorFail,
			mutate: func(env *doctorEnv, d *stubDaemon) {
				down(env, d, svc.StatusStopped, "flockd: enrollment failed (claim code kept at /d/claim_code): rpc error: code = Unavailable desc = connection refused\n")
			}, detail: []string{"could not reach the mesh", "flockd is not running"}, absent: []string{"refused the claim code"}, remedy: []string{"tera up", "Mesh check"}},
		{name: "full disk while starting", want: doctorWarn,
			mutate: func(env *doctorEnv, d *stubDaemon) {
				d.status.State = "starting"
				env.logs = stubLogs("level=INFO msg=ready\nlevel=WARN msg=\"default model not loaded yet; will retry\" err=\"models: write m: write /d/m.partial: no space left on device\"\nlevel=INFO msg=x\n")
			}, detail: []string{"keeps trying", "The disk is full"}, remedy: []string{"Free up disk space"}},
		{name: "starting for an unknown reason quotes the log", want: doctorWarn,
			mutate: func(env *doctorEnv, d *stubDaemon) {
				d.status.State = "starting"
				env.logs = stubLogs("level=WARN msg=\"default model not loaded yet; will retry\" err=\"odd thing\"")
			}, detail: []string{"odd thing"}, remedy: []string{"flockd.log"}},
		{name: "starting with nothing wrong in the log", want: doctorWarn,
			mutate: func(_ *doctorEnv, d *stubDaemon) { d.status.State = "starting" },
			detail: []string{"still fetching or loading"}, remedy: []string{"Wait"}},
	})
}

func TestBootCauseRuntime(t *testing.T) {
	env, _ := healthyEnv(t)
	c, ok := bootCauseOf(env, `err="llamacpp: llama-server never became healthy: it exited: signal: illegal instruction"`)
	if !ok || !strings.Contains(c.remedy, "Hardware and runtime") {
		t.Errorf("cause = %+v, %v", c, ok)
	}
	if c, ok := bootCauseOf(env, "level=ERROR msg=whatever"); ok {
		t.Errorf("an unknown line got a cause: %+v", c)
	}
}

func TestCheckMeshClockAndProxy(t *testing.T) {
	corp := map[string]string{"HTTPS_PROXY": "http://proxy.corp:3128"}
	runDoctorCases(t, checkMesh, []doctorCase{
		{name: "clock behind", want: doctorWarn, mutate: func(env *doctorEnv, _ *stubDaemon) { env.skew = stubClock{skew: -2 * time.Hour} },
			detail: []string{"clock is 2h0m0s behind"}, remedy: []string{"automatic date and time"}},
		{name: "clock good", want: doctorPass, mutate: func(env *doctorEnv, _ *stubDaemon) { env.skew = stubClock{skew: 3 * time.Second} }, absent: []string{"clock"}},
		{name: "clock unknown", want: doctorPass, mutate: func(env *doctorEnv, _ *stubDaemon) { env.skew = stubClock{err: errors.New("offline")} }, absent: []string{"clock"}},
		{name: "service behind a proxy", want: doctorPass, mutate: func(env *doctorEnv, _ *stubDaemon) { env.proxy = stubProxy{shell: corp, service: corp, known: true} },
			detail: []string{"service connects through a proxy (HTTPS_PROXY=http://proxy.corp:3128)"}},
		{name: "only the terminal has the proxy", want: doctorFail,
			mutate: func(env *doctorEnv, _ *stubDaemon) {
				env.proxy = stubProxy{shell: corp, known: true}
				env.mesh = stubMesh{probe: meshProbe{Host: "tunnel.teraflock.ai", Port: "443", Stage: meshStageTCP, Err: context.DeadlineExceeded}}
			}, detail: []string{"does not see that setting"}, remedy: []string{"launchctl setenv"}},
		{name: "no proxy anywhere", want: doctorPass, mutate: func(env *doctorEnv, _ *stubDaemon) { env.proxy = stubProxy{known: true} }, absent: []string{"proxy"}},
	})
}

func TestHTTPClock(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Date", time.Now().Add(-time.Hour).UTC().Format(http.TimeFormat))
	}))
	defer srv.Close()
	skew, err := httpClock{srv.URL}.Skew(t.Context())
	if err != nil || (skew-time.Hour).Abs() > 10*time.Second {
		t.Errorf("skew = %s, %v, want about 1h", skew, err)
	}
	if _, err := (httpClock{"http://127.0.0.1:1"}).Skew(t.Context()); err == nil {
		t.Error("an unreachable server gave a skew")
	}
}

func TestPickProxyHidesThePassword(t *testing.T) {
	got := pickProxy([]string{"https_proxy=http://ada:hunter2@proxy:3128", "NO_PROXY=localhost", "PATH=/bin"})
	if len(got) != 2 || strings.Contains(got["HTTPS_PROXY"], "hunter2") || strings.Contains(got["HTTPS_PROXY"], "ada") || !strings.Contains(got["HTTPS_PROXY"], "proxy:3128") {
		t.Errorf("proxy = %v", got)
	}
}

func TestParsePortTools(t *testing.T) {
	if h, ok := parseLsof("p4242\ncpython3.11\nf3\n"); !ok || h != (portHolder{"python3.11", 4242}) {
		t.Errorf("lsof = %+v, %v", h, ok)
	}
	if h, ok := parseSS(`LISTEN 0 128 127.0.0.1:7777 0.0.0.0:* users:(("node",pid=99,fd=20))`); !ok || h != (portHolder{"node", 99}) {
		t.Errorf("ss = %+v, %v", h, ok)
	}
	if _, ok := parseSS("LISTEN 0 128 127.0.0.1:7777 0.0.0.0:*"); ok {
		t.Error("ss without a process column named one")
	}
	netstat := "  Proto  Lokale Adresse  Remoteadresse  Status  PID\r\n" +
		"  TCP    127.0.0.1:17777   0.0.0.0:0   ABHÖREN   1\r\n" +
		"  TCP    127.0.0.1:50000   127.0.0.1:7777   HERGESTELLT   2\r\n" +
		"  TCP    127.0.0.1:7777   0.0.0.0:0   ABHÖREN   31\r\n"
	if pid := parseNetstat(netstat, "7777"); pid != 31 {
		t.Errorf("netstat pid = %d", pid)
	}
	if n := parseTasklist("\"my app.exe\",\"31\",\"Console\",\"1\",\"10,000 K\"\r\n"); n != "my app.exe" {
		t.Errorf("tasklist = %q", n)
	}
	if n := parseTasklist("INFO: No tasks are running which match the specified criteria."); n != "" {
		t.Errorf("tasklist without a match = %q", n)
	}
}

// The OS's own tool finds this test's listener.
func TestHostPorts(t *testing.T) {
	ln, err := (&net.ListenConfig{}).Listen(t.Context(), "tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = ln.Close() }()
	h, ok := hostPorts{}.Holder(t.Context(), strconv.Itoa(ln.Addr().(*net.TCPAddr).Port))
	if !ok {
		t.Skipf("no tool on this %s machine names the program on a port", runtime.GOOS)
	}
	if h.PID != os.Getpid() || h.Name == "" {
		t.Errorf("holder = %+v, want pid %d", h, os.Getpid())
	}
}
