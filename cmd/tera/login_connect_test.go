package main

import (
	"bytes"
	"context"
	"errors"
	"io"
	"strings"
	"testing"
	"time"

	"github.com/teraflock/flockd/internal/localapi/gen"
)

func TestClaimCodeFromInput(t *testing.T) {
	for in, want := range map[string]string{
		"ABCD-1234":                               "ABCD-1234",
		"  ABCD-1234\r\n":                         "ABCD-1234",
		"`ABCD-1234`":                             "ABCD-1234",
		"tera login --claim-code ABCD-1234":       "ABCD-1234",
		"tera login --claim-code=ABCD-1234":       "ABCD-1234",
		"teraflock://enroll?code=ABCD-1234":       "ABCD-1234",
		"teraflock://enroll?code=ABCD-1234&x=1":   "ABCD-1234",
		"teraflock://enroll?v=1&code=abcd_1234 ":  "abcd_1234",
		"teraflock://enroll?code=ABCD%2D1234":     "ABCD-1234",
		"":                                        "",
		"   ":                                     "",
		"short":                                   "",
		"yes please":                              "",
		"https://app.teraflock.com/connect":       "",
		"teraflock://enroll?code=has%20space-123": "",
		strings.Repeat("a", 65):                   "",
	} {
		if got := claimCodeFromInput(in); got != want {
			t.Errorf("claimCodeFromInput(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestPromptClaimCode(t *testing.T) {
	t.Run("a pasted code is returned and the console is named", func(t *testing.T) {
		var out bytes.Buffer
		opened := ""
		code, err := promptClaimCode(strings.NewReader("ABCD-1234\n"), &out, func(u string) error {
			opened = u
			return nil
		})
		if err != nil || code != "ABCD-1234" {
			t.Fatalf("code=%q err=%v", code, err)
		}
		if opened != consoleConnectURL || !strings.Contains(out.String(), consoleConnectURL) {
			t.Fatalf("opened %q; output:\n%s", opened, out.String())
		}
	})
	t.Run("no trailing newline is still a code", func(t *testing.T) {
		code, err := promptClaimCode(strings.NewReader("ABCD-1234"), &bytes.Buffer{}, nil)
		if err != nil || code != "ABCD-1234" {
			t.Fatalf("code=%q err=%v", code, err)
		}
	})
	t.Run("one bad line gets a second try", func(t *testing.T) {
		var out bytes.Buffer
		code, err := promptClaimCode(strings.NewReader("\nteraflock://enroll?code=ABCD-1234\n"), &out, nil)
		if err != nil || code != "ABCD-1234" {
			t.Fatalf("code=%q err=%v", code, err)
		}
		code, err = promptClaimCode(strings.NewReader("nope\nABCD-1234\n"), &out, nil)
		if err != nil || code != "ABCD-1234" {
			t.Fatalf("code=%q err=%v", code, err)
		}
		if !strings.Contains(out.String(), "does not look like a claim code") {
			t.Fatalf("no hint after a bad line:\n%s", out.String())
		}
	})
	t.Run("nothing to read ends with the two commands that work", func(t *testing.T) {
		for _, in := range []string{"", "nope\nstill nope\nABCD-1234\n"} {
			_, err := promptClaimCode(strings.NewReader(in), &bytes.Buffer{}, nil)
			if !errors.Is(err, errNoClaimCode) {
				t.Fatalf("input %q: err = %v", in, err)
			}
		}
		for _, want := range []string{"--claim-code", "--url", consoleConnectURL} {
			if !strings.Contains(errNoClaimCode.Error(), want) {
				t.Errorf("remedy does not mention %s: %s", want, errNoClaimCode)
			}
		}
	})
	t.Run("a browser that will not open is not an error", func(t *testing.T) {
		code, err := promptClaimCode(strings.NewReader("ABCD-1234\n"), &bytes.Buffer{}, func(string) error {
			return errors.New("no browser")
		})
		if err != nil || code != "ABCD-1234" {
			t.Fatalf("code=%q err=%v", code, err)
		}
	})
}

func TestRemoteSession(t *testing.T) {
	env := func(m map[string]string) func(string) string { return func(k string) string { return m[k] } }
	if remoteSession(env(nil)) {
		t.Error("a local terminal read as remote")
	}
	for _, k := range []string{"SSH_CONNECTION", "SSH_TTY", "SSH_CLIENT"} {
		if !remoteSession(env(map[string]string{k: "x"})) {
			t.Errorf("%s set but not read as remote", k)
		}
	}
}

type fakeBrowserDaemon struct {
	states []gen.BrowserEnroll
	i      int
}

func (*fakeBrowserDaemon) StartBrowserEnroll(context.Context) (gen.BrowserEnroll, error) {
	return gen.BrowserEnroll{}, nil
}

func (f *fakeBrowserDaemon) BrowserEnroll(context.Context) (gen.BrowserEnroll, error) {
	st := f.states[min(f.i, len(f.states)-1)]
	f.i++
	return st, nil
}

func (*fakeBrowserDaemon) Status(context.Context) (gen.Status, error) {
	return gen.Status{NodeId: "node-7"}, nil
}

func TestWaitDaemonLogin(t *testing.T) {
	msg := "claim code rejected"
	for _, tc := range []struct {
		name     string
		states   []gen.BrowserEnroll
		enrolled bool
		errHas   string
	}{
		{"enrolls", []gen.BrowserEnroll{{State: gen.Waiting}, {State: gen.Enrolling}, {State: gen.Enrolled}}, true, ""},
		{"fails", []gen.BrowserEnroll{{State: gen.Waiting}, {State: gen.Failed, Error: &msg}}, false, msg},
		{"runs out", []gen.BrowserEnroll{{State: gen.Waiting}, {State: gen.Idle}}, false, "not finished"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var out bytes.Buffer
			got, err := waitDaemonLogin(context.Background(), &out, &fakeBrowserDaemon{states: tc.states}, time.Millisecond)
			if got.enrolled != tc.enrolled {
				t.Fatalf("enrolled = %v (err %v)", got.enrolled, err)
			}
			if tc.errHas == "" {
				if err != nil || !strings.Contains(out.String(), "node-7") {
					t.Fatalf("err = %v, out = %q", err, out.String())
				}
			} else if err == nil || !strings.Contains(err.Error(), tc.errHas) {
				t.Fatalf("err = %v, want it to mention %q", err, tc.errHas)
			}
		})
	}

	// Ctrl-C or the deadline ends the wait with the same remedy.
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := waitDaemonLogin(ctx, io.Discard, &fakeBrowserDaemon{states: []gen.BrowserEnroll{{State: gen.Waiting}}}, time.Millisecond); !errors.Is(err, errLoginTimedOut) {
		t.Fatalf("cancelled wait = %v", err)
	}
}
