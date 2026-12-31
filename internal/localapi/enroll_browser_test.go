package localapi

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"net/url"
	"testing"
	"time"

	"github.com/teraflock/flockd/internal/engine"
	"github.com/teraflock/flockd/internal/enroll"
)

type browserEnrollJSONBody struct {
	State     string     `json:"state"`
	URL       string     `json:"url"`
	ExpiresAt *time.Time `json:"expires_at"`
	Error     string     `json:"error"`
}

func decodeBrowser(t *testing.T, resp *http.Response) browserEnrollJSONBody {
	t.Helper()
	defer resp.Body.Close()
	var b browserEnrollJSONBody
	if err := json.NewDecoder(resp.Body).Decode(&b); err != nil {
		t.Fatal(err)
	}
	return b
}

// The whole hand-off through the real handlers: start, a "browser" comes
// back from the console to the daemon's loopback, the daemon enrolls.
func TestBrowserEnrollEndpoint(t *testing.T) {
	var gotCode, gotVerifier string
	be := &enroll.BrowserEnroller{
		ConnectURL: "https://console.test/connect",
		Enroll: func(_ context.Context, code, verifier string) error {
			gotCode, gotVerifier = code, verifier
			return nil
		},
	}
	t.Cleanup(be.Close)
	s := New(Deps{
		Engine: engine.New(nil, nil, nil), Log: quietLog(), NodeID: "fp", Version: "test", Token: testToken,
		BrowserEnroll: be,
	})
	srv := httptest.NewServer(s.Handler())
	t.Cleanup(srv.Close)

	// Both routes need the bearer token.
	for _, m := range []string{http.MethodGet, http.MethodPost} {
		req, _ := http.NewRequest(m, srv.URL+"/api/v1/enroll/browser", nil)
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		_ = resp.Body.Close()
		if resp.StatusCode != http.StatusUnauthorized {
			t.Fatalf("%s without token = %d", m, resp.StatusCode)
		}
	}

	if b := decodeBrowser(t, apiGet(t, srv, "/api/v1/enroll/browser")); b.State != "idle" || b.URL != "" {
		t.Fatalf("initial = %+v", b)
	}
	resp := apiPost(t, srv, "/api/v1/enroll/browser", "")
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("start = %d", resp.StatusCode)
	}
	b := decodeBrowser(t, resp)
	if b.State != "waiting" || b.URL == "" || b.ExpiresAt == nil || !b.ExpiresAt.After(time.Now()) {
		t.Fatalf("start body = %+v", b)
	}
	u, err := url.Parse(b.URL)
	if err != nil {
		t.Fatal(err)
	}
	cb, err := http.Get(u.Query().Get("redirect_uri") + "?claim_code=claim-xyz&state=" + u.Query().Get("state"))
	if err != nil {
		t.Fatal(err)
	}
	_ = cb.Body.Close()
	if cb.StatusCode != http.StatusOK {
		t.Fatalf("callback = %d", cb.StatusCode)
	}
	deadline := time.Now().Add(5 * time.Second)
	for {
		got := decodeBrowser(t, apiGet(t, srv, "/api/v1/enroll/browser"))
		if got.State == "enrolled" {
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("never enrolled: %+v", got)
		}
		time.Sleep(10 * time.Millisecond)
	}
	if gotCode != "claim-xyz" || gotVerifier == "" {
		t.Fatalf("enroll got %q / %q", gotCode, gotVerifier)
	}
}

func TestBrowserEnrollUnavailableStandalone(t *testing.T) {
	s := New(Deps{Engine: engine.New(nil, nil, nil), Log: quietLog(), NodeID: "fp", Version: "test", Token: testToken})
	srv := httptest.NewServer(s.Handler())
	t.Cleanup(srv.Close)
	for _, resp := range []*http.Response{
		apiGet(t, srv, "/api/v1/enroll/browser"),
		apiPost(t, srv, "/api/v1/enroll/browser", ""),
	} {
		_ = resp.Body.Close()
		if resp.StatusCode != http.StatusNotImplemented {
			t.Fatalf("standalone = %d, want 501", resp.StatusCode)
		}
	}
}
