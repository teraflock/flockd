package enroll

import (
	"context"
	"crypto/rand"
	"crypto/sha256"
	"crypto/subtle"
	"encoding/base64"
	"fmt"
	"html"
	"net"
	"net/http"
	"net/url"
	"sync"
	"time"

	"github.com/teraflock/flockd/internal/browser"
)

// LoginFlow implements the browser handoff: a PKCE-style loopback callback
// that receives the claim code from a signed-in web page. Two pages speak
// it: the console's connect page (app.teraflock.com/connect, any signed-in
// account) and the invite page (teraflock.ai/claim?token=…).
//
//  1. generate code_verifier + S256 challenge
//  2. open <login_url>?redirect_uri=http://127.0.0.1:<port>/callback&code_challenge=...
//  3. the web page (after sign-in) redirects to the loopback with
//     ?claim_code=...&state=...
//  4. the claim code and the verifier go to the coordinator in the Enroll
//     RPC; it refuses the code unless SHA256(verifier) matches the
//     challenge the page stored with it (control-plane#6).
//
// The listener is loopback-only and answers one valid callback. A request
// with the wrong state is refused and the flow keeps waiting: any local
// page can reach the port, and only the browser tab that was sent to the
// sign-in page knows the state.
type LoginFlow struct {
	// LoginURL is the browser page to open.
	LoginURL string
	// OpenBrowser launches the URL; overridable in tests. Nil = browser.Open.
	OpenBrowser func(url string) error
	// OnURL, if set, is called with the login URL as soon as it's built —
	// before the browser is opened and before Run blocks on the callback —
	// so a caller on a headless/remote box can print it immediately instead
	// of only learning it after the whole flow finishes or times out.
	OnURL func(url string)
	// Redeem, if set, runs inside the callback with the code that came
	// back, before the browser gets its answer: the page then says what
	// actually happened ("connected", or why not) instead of only that a
	// code arrived. Its error becomes the flow's error.
	Redeem func(ctx context.Context, r Result) error
	// Done names where the person goes next, for the page shown after a
	// successful callback ("the Teraflock app", "the terminal").
	Done string
}

// Result of a completed login flow.
type Result struct {
	ClaimCode string
	// Verifier is the PKCE code_verifier whose S256 hash the claim page
	// received; it must reach the coordinator with the claim code.
	Verifier string
}

// redeemTimeout bounds Redeem: the browser tab is waiting on it.
const redeemTimeout = 60 * time.Second

// randB64 returns n random bytes, base64url without padding.
func randB64(n int) (string, error) {
	b := make([]byte, n)
	if _, err := rand.Read(b); err != nil {
		return "", fmt.Errorf("enroll: entropy: %w", err)
	}
	return base64.RawURLEncoding.EncodeToString(b), nil
}

// Pending is a started flow: the loopback listener is up and URL is ready
// to be opened in a browser. Wait for the outcome, then Close.
type Pending struct {
	// URL is the sign-in page with the loopback parameters.
	URL string

	srv  *http.Server
	once sync.Once
	done chan struct{}
	res  *Result
	err  error
}

// Start opens the loopback listener and builds the URL. It does not open
// a browser and does not block; the caller opens p.URL (or shows it) and
// calls Wait. The listener stays up until Close.
func (f *LoginFlow) Start(ctx context.Context) (*Pending, error) {
	verifier, err := randB64(32)
	if err != nil {
		return nil, err
	}
	state, err := randB64(16)
	if err != nil {
		return nil, err
	}
	sum := sha256.Sum256([]byte(verifier))
	challenge := base64.RawURLEncoding.EncodeToString(sum[:])

	u, err := url.Parse(f.LoginURL)
	if err != nil || u.Host == "" {
		return nil, fmt.Errorf("enroll: bad login url %q", f.LoginURL)
	}

	lis, err := (&net.ListenConfig{}).Listen(ctx, "tcp", "127.0.0.1:0")
	if err != nil {
		return nil, fmt.Errorf("enroll: loopback listener: %w", err)
	}

	q := u.Query()
	q.Set("redirect_uri", fmt.Sprintf("http://%s/callback", lis.Addr().String()))
	q.Set("code_challenge", challenge)
	q.Set("code_challenge_method", "S256")
	q.Set("state", state)
	u.RawQuery = q.Encode()

	p := &Pending{URL: u.String(), done: make(chan struct{})}
	finish := func(res *Result, err error) {
		p.once.Do(func() {
			p.res, p.err = res, err
			close(p.done)
		})
	}
	// One callback is redeemed; a second arrival (a reload, a duplicated
	// tab) gets the page for a finished flow instead of redeeming twice.
	var mu sync.Mutex
	claimed := false

	mux := http.NewServeMux()
	mux.HandleFunc("/callback", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet {
			http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
			return
		}
		got := r.URL.Query().Get("state")
		if subtle.ConstantTimeCompare([]byte(got), []byte(state)) != 1 {
			writePage(w, http.StatusBadRequest, "This sign-in link does not match",
				"It did not come from the sign-in this computer started. Go back to "+doneName(f.Done)+" and start again.")
			return
		}
		code := r.URL.Query().Get("claim_code")
		if code == "" {
			writePage(w, http.StatusBadRequest, "Nothing came back from sign-in",
				"The page returned without a code. Go back to "+doneName(f.Done)+" and start again.")
			finish(nil, fmt.Errorf("enroll: callback missing claim_code"))
			return
		}
		mu.Lock()
		if claimed {
			mu.Unlock()
			writePage(w, http.StatusOK, "Already done",
				"This sign-in was already used. You can close this tab and go back to "+doneName(f.Done)+".")
			return
		}
		claimed = true
		mu.Unlock()

		res := &Result{ClaimCode: code, Verifier: verifier}
		if f.Redeem != nil {
			// Not the request's context: closing the tab must not abandon
			// an enrollment that is half done.
			rctx, cancel := context.WithTimeout(context.Background(), redeemTimeout)
			err := f.Redeem(rctx, *res)
			cancel()
			if err != nil {
				writePage(w, http.StatusBadGateway, "This computer could not be connected",
					err.Error()+" — go back to "+doneName(f.Done)+" and try again.")
				finish(nil, err)
				return
			}
			writePage(w, http.StatusOK, "This computer is connected",
				"It is on your Teraflock account now. You can close this tab and go back to "+doneName(f.Done)+".")
		} else {
			writePage(w, http.StatusOK, "Signed in",
				"You can close this tab and go back to "+doneName(f.Done)+".")
		}
		finish(res, nil)
	})
	p.srv = &http.Server{Handler: mux, ReadHeaderTimeout: 10 * time.Second}
	go func() { _ = p.srv.Serve(lis) }()
	return p, nil
}

// Wait blocks until the callback has been handled (including Redeem) or
// ctx ends. It does not close the listener.
func (p *Pending) Wait(ctx context.Context) (*Result, error) {
	select {
	case <-p.done:
		return p.res, p.err
	case <-ctx.Done():
		return nil, fmt.Errorf("enroll: login cancelled: %w", ctx.Err())
	}
}

// Close stops the loopback listener. Safe to call more than once.
func (p *Pending) Close() {
	// Shutdown, not Close: the browser is usually still reading the page
	// the callback just wrote.
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	if err := p.srv.Shutdown(ctx); err != nil {
		_ = p.srv.Close()
	}
}

// Run executes the flow, blocking until the callback arrives or ctx ends.
// It returns the URL it opened (for "visit this URL" fallback output).
func (f *LoginFlow) Run(ctx context.Context) (*Result, string, error) {
	p, err := f.Start(ctx)
	if err != nil {
		return nil, "", err
	}
	defer p.Close()
	if f.OnURL != nil {
		f.OnURL(p.URL)
	}
	open := f.OpenBrowser
	if open == nil {
		open = browser.Open
	}
	// Non-fatal: the caller prints the URL for manual visiting.
	_ = open(p.URL)

	res, err := p.Wait(ctx)
	return res, p.URL, err
}

func doneName(s string) string {
	if s == "" {
		return "where you started"
	}
	return s
}

// writePage answers the browser tab with a small self-contained page: no
// scripts, no outside assets, everything escaped.
func writePage(w http.ResponseWriter, status int, title, body string) {
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	w.Header().Set("Cache-Control", "no-store")
	w.Header().Set("Content-Security-Policy", "default-src 'none'; style-src 'unsafe-inline'")
	w.Header().Set("X-Content-Type-Options", "nosniff")
	w.Header().Set("Referrer-Policy", "no-referrer")
	w.WriteHeader(status)
	_, _ = fmt.Fprintf(w, `<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Teraflock</title>
<style>
body{margin:0;min-height:100vh;display:flex;align-items:center;justify-content:center;
background:#0b0d12;color:#e7e9ee;font:16px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
main{max-width:28rem;padding:2rem;text-align:center}
h1{font-size:1.25rem;margin:0 0 .5rem}
p{margin:0;color:#9aa3b2}
</style></head>
<body><main><h1>%s</h1><p>%s</p></main></body></html>
`, html.EscapeString(title), html.EscapeString(body))
}
