package enroll

import (
	"context"
	"crypto/sha256"
	"encoding/base64"
	"errors"
	"net/http"
	"net/url"
	"testing"
	"time"
)

// callback plays the console: it sends the "browser" back to the daemon's
// loopback listener with a claim code.
func callback(t *testing.T, raw, code string) int {
	t.Helper()
	u, err := url.Parse(raw)
	if err != nil {
		t.Fatal(err)
	}
	resp, err := http.Get(u.Query().Get("redirect_uri") + "?claim_code=" + code + "&state=" + u.Query().Get("state"))
	if err != nil {
		t.Fatal(err)
	}
	_ = resp.Body.Close()
	return resp.StatusCode
}

func waitState(t *testing.T, b *BrowserEnroller, want string) BrowserStatus {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for {
		st := b.Status()
		if st.State == want {
			return st
		}
		if time.Now().After(deadline) {
			t.Fatalf("state = %+v, want %s", st, want)
		}
		time.Sleep(5 * time.Millisecond)
	}
}

func TestBrowserEnrollerHappyPath(t *testing.T) {
	var gotCode, gotVerifier string
	b := &BrowserEnroller{
		ConnectURL: "https://console.test/connect",
		Enroll: func(_ context.Context, code, verifier string) error {
			gotCode, gotVerifier = code, verifier
			return nil
		},
	}
	if st := b.Status(); st.State != BrowserIdle {
		t.Fatalf("initial = %+v", st)
	}
	st, err := b.Start(context.Background())
	if err != nil || st.State != BrowserWaiting || st.URL == "" || st.ExpiresAt.IsZero() {
		t.Fatalf("start = %+v, %v", st, err)
	}
	u, _ := url.Parse(st.URL)
	if u.Host != "console.test" || u.Path != "/connect" || u.Query().Get("code_challenge_method") != "S256" {
		t.Fatalf("url = %s", st.URL)
	}
	// A second Start while waiting hands out the same page.
	again, err := b.Start(context.Background())
	if err != nil || again.URL != st.URL {
		t.Fatalf("second start = %+v, %v", again, err)
	}

	if code := callback(t, st.URL, "claim-abc"); code != http.StatusOK {
		t.Fatalf("callback = %d", code)
	}
	done := waitState(t, b, BrowserEnrolled)
	if done.URL != "" || done.Error != "" {
		t.Fatalf("enrolled status = %+v", done)
	}
	sum := sha256.Sum256([]byte(gotVerifier))
	if gotCode != "claim-abc" || base64.RawURLEncoding.EncodeToString(sum[:]) != u.Query().Get("code_challenge") {
		t.Fatalf("enroll got code %q and a verifier that does not match the challenge", gotCode)
	}
	// The listener is gone once the attempt is over.
	if _, err := http.Get(u.Query().Get("redirect_uri")); err == nil {
		t.Fatal("loopback listener still up after enrollment")
	}
}

func TestBrowserEnrollerFailureThenRetry(t *testing.T) {
	fail := true
	b := &BrowserEnroller{
		ConnectURL: "https://console.test/connect",
		Enroll: func(context.Context, string, string) error {
			if fail {
				return errors.New("coordinator said no")
			}
			return nil
		},
	}
	st, err := b.Start(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if code := callback(t, st.URL, "claim-1"); code != http.StatusBadGateway {
		t.Fatalf("callback = %d", code)
	}
	failed := waitState(t, b, BrowserFailed)
	if failed.Error != "coordinator said no" {
		t.Fatalf("failed status = %+v", failed)
	}

	fail = false
	st2, err := b.Start(context.Background())
	if err != nil || st2.URL == st.URL {
		t.Fatalf("retry = %+v, %v (must be a fresh sign-in)", st2, err)
	}
	callback(t, st2.URL, "claim-2")
	waitState(t, b, BrowserEnrolled)
}

func TestBrowserEnrollerBusyWhileEnrolling(t *testing.T) {
	entered, release := make(chan struct{}), make(chan struct{})
	b := &BrowserEnroller{
		ConnectURL: "https://console.test/connect",
		Enroll: func(context.Context, string, string) error {
			close(entered)
			<-release
			return nil
		},
	}
	st, err := b.Start(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	cbDone := make(chan int, 1)
	u, _ := url.Parse(st.URL)
	go func() {
		resp, err := http.Get(u.Query().Get("redirect_uri") + "?claim_code=claim-1&state=" + u.Query().Get("state"))
		if err != nil {
			cbDone <- 0
			return
		}
		_ = resp.Body.Close()
		cbDone <- resp.StatusCode
	}()
	<-entered
	if _, err := b.Start(context.Background()); !errors.Is(err, ErrBrowserBusy) {
		t.Fatalf("start while enrolling = %v", err)
	}
	if got := b.Status().State; got != BrowserEnrolling {
		t.Fatalf("state = %s", got)
	}
	close(release)
	if code := <-cbDone; code != http.StatusOK {
		t.Fatalf("callback = %d", code)
	}
	waitState(t, b, BrowserEnrolled)
}

func TestBrowserEnrollerTimesOut(t *testing.T) {
	b := &BrowserEnroller{
		ConnectURL: "https://console.test/connect",
		TTL:        80 * time.Millisecond,
		Enroll:     func(context.Context, string, string) error { return nil },
	}
	st, err := b.Start(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	idle := waitState(t, b, BrowserIdle)
	if idle.Error == "" {
		t.Fatalf("timed-out status = %+v", idle)
	}
	u, _ := url.Parse(st.URL)
	if _, err := http.Get(u.Query().Get("redirect_uri")); err == nil {
		t.Fatal("loopback listener still up after the sign-in ran out")
	}
}

func TestBrowserEnrollerBadURL(t *testing.T) {
	b := &BrowserEnroller{ConnectURL: "not a url", Enroll: func(context.Context, string, string) error { return nil }}
	if st, err := b.Start(context.Background()); err == nil || st.State != BrowserFailed {
		t.Fatalf("start = %+v, %v", st, err)
	}
}
