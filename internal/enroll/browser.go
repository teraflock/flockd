package enroll

import (
	"context"
	"errors"
	"sync"
	"time"
)

// Browser sign-in for a running daemon (POST /api/v1/enroll/browser): the
// daemon holds the loopback listener and the PKCE verifier, the desktop
// app (or `tera login`) only opens the URL. When the console sends the
// browser back with a claim code the daemon enrolls itself, live. Nobody
// copies a code, and the code is useless to anything but this daemon.

// Browser sign-in states, as the local API reports them.
const (
	BrowserIdle      = "idle"      // nothing started, or the last one ran out
	BrowserWaiting   = "waiting"   // URL handed out; waiting for the browser
	BrowserEnrolling = "enrolling" // code received; talking to the coordinator
	BrowserEnrolled  = "enrolled"  // done
	BrowserFailed    = "failed"    // see Error
)

// DefaultBrowserTTL is how long a started sign-in waits for the browser.
const DefaultBrowserTTL = 10 * time.Minute

// ErrBrowserBusy: a code is being redeemed right now.
var ErrBrowserBusy = errors.New("enrollment already in progress")

// BrowserStatus is one sign-in attempt as seen from outside.
type BrowserStatus struct {
	State string
	// URL is set while waiting: the page to open in a browser.
	URL string
	// ExpiresAt is set while waiting: when the listener gives up.
	ExpiresAt time.Time
	// Error says why the last attempt failed or ran out.
	Error string
}

// BrowserEnroller runs at most one browser sign-in at a time.
type BrowserEnroller struct {
	// ConnectURL is the console page (config enroll.connect_url).
	ConnectURL string
	// Enroll redeems the claim code with its PKCE verifier and brings the
	// tunnel up.
	Enroll func(ctx context.Context, claimCode, verifier string) error
	// TTL overrides DefaultBrowserTTL (tests).
	TTL time.Duration

	mu      sync.Mutex
	st      BrowserStatus
	pending *Pending
	gen     int // attempt counter: a finished attempt only reports if still current
}

// Status returns the current attempt.
func (b *BrowserEnroller) Status() BrowserStatus {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.st.State == "" {
		return BrowserStatus{State: BrowserIdle}
	}
	return b.st
}

// Start begins a sign-in and returns its URL. While one is waiting, Start
// returns that same one (a second click opens the same page again) unless
// it is about to run out; while a code is being redeemed it returns
// ErrBrowserBusy.
func (b *BrowserEnroller) Start(ctx context.Context) (BrowserStatus, error) {
	ttl := b.TTL
	if ttl <= 0 {
		ttl = DefaultBrowserTTL
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	switch b.st.State {
	case BrowserEnrolling:
		return b.st, ErrBrowserBusy
	case BrowserWaiting:
		if time.Until(b.st.ExpiresAt) > ttl/5 {
			return b.st, nil
		}
		// Nearly out of time: replace it rather than hand out a page
		// that dies while the person is signing in.
		b.pending.Close()
		b.pending = nil
	}

	b.gen++
	gen := b.gen
	flow := &LoginFlow{
		LoginURL: b.ConnectURL,
		Done:     "the Teraflock app",
		Redeem: func(rctx context.Context, r Result) error {
			b.mu.Lock()
			if b.gen == gen {
				b.st = BrowserStatus{State: BrowserEnrolling}
			}
			b.mu.Unlock()
			return b.Enroll(rctx, r.ClaimCode, r.Verifier)
		},
	}
	p, err := flow.Start(ctx)
	if err != nil {
		b.st = BrowserStatus{State: BrowserFailed, Error: err.Error()}
		return b.st, err
	}
	b.pending = p
	b.st = BrowserStatus{State: BrowserWaiting, URL: p.URL, ExpiresAt: time.Now().Add(ttl)}

	go func() {
		wctx, cancel := context.WithTimeout(context.Background(), ttl)
		_, err := p.Wait(wctx)
		timedOut := wctx.Err() != nil && err != nil
		cancel()
		if timedOut {
			// The code arrived just before the deadline: let the
			// redemption finish (it has its own bound) and report that.
			b.mu.Lock()
			redeeming := b.gen == gen && b.st.State == BrowserEnrolling
			b.mu.Unlock()
			if redeeming {
				_, err = p.Wait(context.Background())
				timedOut = false
			}
		}
		p.Close()

		b.mu.Lock()
		defer b.mu.Unlock()
		if b.gen != gen {
			return // replaced by a newer attempt
		}
		b.pending = nil
		switch {
		case err == nil:
			b.st = BrowserStatus{State: BrowserEnrolled}
		case timedOut && b.st.State == BrowserWaiting:
			b.st = BrowserStatus{State: BrowserIdle, Error: "sign-in was not finished in time"}
		default:
			b.st = BrowserStatus{State: BrowserFailed, Error: err.Error()}
		}
	}()
	return b.st, nil
}

// Close stops a waiting sign-in (daemon shutdown).
func (b *BrowserEnroller) Close() {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.pending != nil {
		b.gen++
		b.pending.Close()
		b.pending = nil
		b.st = BrowserStatus{State: BrowserIdle}
	}
}
