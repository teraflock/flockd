package main

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"io"
	"net/url"
	"strings"
	"time"

	"github.com/teraflock/flockd/internal/browser"
	"github.com/teraflock/flockd/internal/enroll"
	"github.com/teraflock/flockd/internal/localapi/gen"
)

// consoleConnectURL is where a signed-in account connects a machine. A
// plain `tera login` at a local terminal opens it with the loopback
// parameters (browserLogin): the page asks for one confirmation and sends
// the browser back with a claim code bound to this machine. Over SSH, or
// with no terminal, the same page shows a code to paste instead
// (promptClaimCode), because the browser doing the sign-in is then on
// another machine and cannot reach this one's loopback.
const consoleConnectURL = "https://app.teraflock.com/connect"

// claimCodeFromInput pulls the claim code out of what an operator pastes
// from the console page: the code itself, the whole
// `tera login --claim-code <code>` line the page shows, or its
// "Open in the Teraflock app" link (teraflock://enroll?code=<code>).
// It returns "" when nothing in the input has the shape of a code.
func claimCodeFromInput(s string) string {
	s = strings.TrimSpace(s)
	if s == "" {
		return ""
	}
	cand := s
	if i := strings.Index(s, "code="); i >= 0 && strings.Contains(s[:i], "://") {
		cand = s[i+len("code="):]
		if j := strings.IndexAny(cand, "& \t#"); j >= 0 {
			cand = cand[:j]
		}
		if u, err := url.QueryUnescape(cand); err == nil {
			cand = u
		}
	} else if f := strings.Fields(s); len(f) > 0 {
		cand = f[len(f)-1]
		if eq := strings.LastIndex(cand, "="); eq >= 0 { // --claim-code=<code>
			cand = cand[eq+1:]
		}
	}
	cand = strings.Trim(cand, "\"'`")
	if !validClaimCode(cand) {
		return ""
	}
	return cand
}

// validClaimCode is the shape the desktop app accepts from an invite link
// (desktop src-tauri/src/deeplink.rs): 8 to 64 characters, letters,
// digits, '-' or '_'. Loose on purpose, so a new code format needs no CLI
// release; tight enough that a pasted sentence or URL is not sent to the
// coordinator as a code.
func validClaimCode(code string) bool {
	if len(code) < 8 || len(code) > 64 {
		return false
	}
	for _, c := range []byte(code) {
		ok := c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || c >= '0' && c <= '9' || c == '-' || c == '_'
		if !ok {
			return false
		}
	}
	return true
}

// errNoClaimCode is returned when the prompt ends without a usable code.
// Its text is the whole remedy: both forms it names work without a prompt.
var errNoClaimCode = errors.New("no claim code entered: get one at " + consoleConnectURL +
	" and run `tera login --claim-code <code>`, or, with an invite link, `tera login --url '<invite link>'`")

// promptClaimCode sends the operator to the console for a code and reads
// it back from in. openBrowser is tried only when asked to (an interactive
// terminal); the address is printed either way, so it can be opened on
// another machine. One retry on input that is not a code: a stray Enter
// or a half-selected paste should not end the command.
func promptClaimCode(in io.Reader, out io.Writer, openBrowser func(string) error) (string, error) {
	fmt.Fprintln(out, "Connect this machine to your Teraflock account:")
	fmt.Fprintln(out, "  1. Open", consoleConnectURL, "and sign in")
	fmt.Fprintln(out, "  2. Press \"Get a code for this computer\" and paste the code here")
	if openBrowser != nil {
		// Non-fatal: the address is on screen.
		_ = openBrowser(consoleConnectURL)
	}
	r := bufio.NewReader(in)
	for attempt := 0; attempt < 2; attempt++ {
		fmt.Fprint(out, "Code: ")
		line, err := r.ReadString('\n')
		if code := claimCodeFromInput(line); code != "" {
			return code, nil
		}
		if err != nil { // EOF: nothing was piped in, or the terminal closed
			fmt.Fprintln(out)
			return "", errNoClaimCode
		}
		if strings.TrimSpace(line) != "" {
			fmt.Fprintln(out, styleWarn.Render("!"), "that does not look like a claim code (it is 8 or more letters, digits and dashes)")
		}
	}
	return "", errNoClaimCode
}

// remoteSession reports an SSH login: the person's browser is on another
// machine, so a loopback redirect would land nowhere.
func remoteSession(getenv func(string) string) bool {
	return getenv("SSH_CONNECTION") != "" || getenv("SSH_TTY") != "" || getenv("SSH_CLIENT") != ""
}

// browserLoginTimeout is how long `tera login` waits for the browser.
const browserLoginTimeout = 10 * time.Minute

// loginOutcome is what a browser sign-in leaves for cmdLogin: either the
// running daemon enrolled itself (enrolled), or a code and verifier for
// the file handoff a daemon start consumes.
type loginOutcome struct {
	enrolled            bool
	claimCode, verifier string
}

// browserDaemon is the part of the local API client browserLogin uses.
type browserDaemon interface {
	StartBrowserEnroll(ctx context.Context) (gen.BrowserEnroll, error)
	BrowserEnroll(ctx context.Context) (gen.BrowserEnroll, error)
	Status(ctx context.Context) (gen.Status, error)
}

// browserLogin signs in through the console in a browser. With a running
// daemon that has the browser endpoint, the daemon holds the listener and
// enrolls itself live. Otherwise (daemon down, or older than the
// endpoint) this process runs the same flow and returns the code for the
// daemon's next start.
func browserLogin(ctx context.Context, out io.Writer) (loginOutcome, error) {
	ctx, cancel := context.WithTimeout(ctx, browserLoginTimeout)
	defer cancel()
	if cl, err := newClient(); err == nil {
		if st, err := cl.StartBrowserEnroll(ctx); err == nil && st.Url != nil && *st.Url != "" {
			announceLogin(out, *st.Url)
			_ = browser.Open(*st.Url)
			return waitDaemonLogin(ctx, out, cl, time.Second)
		}
	}
	flow := &enroll.LoginFlow{
		LoginURL: consoleConnectURL,
		Done:     "the terminal",
		OnURL:    func(u string) { announceLogin(out, u) },
	}
	res, _, err := flow.Run(ctx)
	if err != nil {
		if ctx.Err() != nil {
			return loginOutcome{}, errLoginTimedOut
		}
		return loginOutcome{}, err
	}
	return loginOutcome{claimCode: res.ClaimCode, verifier: res.Verifier}, nil
}

var errLoginTimedOut = errors.New("sign-in was not finished in the browser: run `tera login` again, or get a code at " +
	consoleConnectURL + " and run `tera login --claim-code <code>`")

func announceLogin(out io.Writer, u string) {
	fmt.Fprintln(out, "Opening your browser to connect this machine to your Teraflock account.")
	fmt.Fprintln(out, "Sign in and press \"Connect this computer\". If the browser did not open, visit:")
	fmt.Fprintln(out, " ", u)
	fmt.Fprintln(out, styleDim.Render("  waiting… (Ctrl-C to stop; `tera login --claim-code <code>` works without a browser)"))
}

// waitDaemonLogin polls the daemon's sign-in until it ends.
func waitDaemonLogin(ctx context.Context, out io.Writer, cl browserDaemon, every time.Duration) (loginOutcome, error) {
	t := time.NewTicker(every)
	defer t.Stop()
	for {
		select {
		case <-ctx.Done():
			return loginOutcome{}, errLoginTimedOut
		case <-t.C:
		}
		st, err := cl.BrowserEnroll(ctx)
		if err != nil {
			continue // the daemon restarts its tunnel around enrollment; keep asking
		}
		switch st.State {
		case gen.Enrolled:
			id := ""
			if s, err := cl.Status(ctx); err == nil {
				id = s.NodeId
			}
			fmt.Fprintln(out, styleOK.Render("✓"), "connected — node id", id)
			return loginOutcome{enrolled: true}, nil
		case gen.Failed:
			msg := "enrollment failed"
			if st.Error != nil {
				msg = *st.Error
			}
			return loginOutcome{}, errors.New(msg)
		case gen.Idle:
			return loginOutcome{}, errLoginTimedOut
		}
	}
}
