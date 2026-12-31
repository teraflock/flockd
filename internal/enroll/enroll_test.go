package enroll

import (
	"context"
	"crypto/sha256"
	"encoding/base64"
	"errors"
	"io"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/teraflock/flockd/internal/tunnel/fakecoord"
	tunnelv1 "github.com/teraflock/proto/gen/go/flock/tunnel/v1"
	typesv1 "github.com/teraflock/proto/gen/go/flock/types/v1"
)

func TestIdentityPersistence(t *testing.T) {
	dir := t.TempDir()
	id1, err := LoadOrGenerateIdentity(dir)
	if err != nil {
		t.Fatal(err)
	}
	id2, err := LoadOrGenerateIdentity(dir)
	if err != nil {
		t.Fatal(err)
	}
	if id1.Fingerprint() != id2.Fingerprint() {
		t.Fatal("identity not stable across loads")
	}
	if runtime.GOOS != "windows" {
		fi, err := os.Stat(filepath.Join(dir, keyFile))
		if err != nil {
			t.Fatal(err)
		}
		if fi.Mode().Perm() != 0o600 {
			t.Errorf("key perms = %o, want 600", fi.Mode().Perm())
		}
	}
}

func TestCSRIsValid(t *testing.T) {
	id, err := LoadOrGenerateIdentity(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	csr, err := id.CSR()
	if err != nil {
		t.Fatal(err)
	}
	if len(csr) == 0 {
		t.Fatal("empty CSR")
	}
}

func TestEnrollAgainstFakeCoordinator(t *testing.T) {
	coord, err := fakecoord.New()
	if err != nil {
		t.Fatal(err)
	}
	defer coord.Stop()

	conn, err := coord.Dialer().Dial(context.Background(), coord.Addr())
	if err != nil {
		t.Fatal(err)
	}
	defer conn.Close()
	client := tunnelv1.NewTunnelServiceClient(conn)

	dir := t.TempDir()
	id, _ := LoadOrGenerateIdentity(dir)
	prof := &typesv1.CapabilityProfile{Os: "darwin", Arch: "arm64"}

	creds, err := Enroll(context.Background(), client, id, "claim-123", "verifier-xyz", prof, dir)
	if err != nil {
		t.Fatal(err)
	}
	if creds.NodeID == "" || len(creds.ClientCertPEM) == 0 || len(creds.CACertPEM) == 0 {
		t.Fatalf("creds = %+v", creds)
	}
	if string(creds.CoordinatorPubKey) != string(coord.PubKey()) {
		t.Fatal("coordinator pubkey not pinned")
	}
	if got := coord.LastEnrollVerifier(); got != "verifier-xyz" {
		t.Errorf("coordinator saw pkce_verifier %q, want verifier-xyz", got)
	}

	// Round-trip through disk.
	loaded, err := LoadCredentials(dir)
	if err != nil {
		t.Fatal(err)
	}
	if loaded.NodeID != creds.NodeID {
		t.Errorf("node id = %q vs %q", loaded.NodeID, creds.NodeID)
	}
	if string(loaded.CoordinatorPubKey) != string(creds.CoordinatorPubKey) {
		t.Error("pubkey lost in round trip")
	}
	if loaded.CertExpiresAt.IsZero() {
		t.Error("expiry lost in round trip")
	}
	if !Enrolled(dir) {
		t.Error("Enrolled() = false after enroll")
	}
}

func TestLoginFlowCallback(t *testing.T) {
	var challenge string
	f := &LoginFlow{
		LoginURL: "https://teraflock.dev/claim",
		OpenBrowser: func(u string) error {
			// Simulate the human+webapp: hit the loopback callback with the
			// same state and a claim code.
			go func() {
				parsed := mustParse(t, u)
				redirect := parsed.Query().Get("redirect_uri")
				state := parsed.Query().Get("state")
				if parsed.Query().Get("code_challenge_method") != "S256" {
					t.Error("missing S256 challenge method")
				}
				challenge = parsed.Query().Get("code_challenge")
				time.Sleep(20 * time.Millisecond)
				resp, err := http.Get(redirect + "?claim_code=cc-42&state=" + state)
				if err == nil {
					_ = resp.Body.Close()
				}
			}()
			return nil
		},
	}
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	res, openURL, err := f.Run(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if res.ClaimCode != "cc-42" {
		t.Errorf("claim code = %q", res.ClaimCode)
	}
	// The verifier the daemon keeps must be the preimage of the challenge
	// the page saw — that is the whole proof of possession.
	sum := sha256.Sum256([]byte(res.Verifier))
	if res.Verifier == "" || base64.RawURLEncoding.EncodeToString(sum[:]) != challenge {
		t.Errorf("verifier %q does not hash to the challenge %q", res.Verifier, challenge)
	}
	if openURL == "" {
		t.Error("open URL empty")
	}
}

func TestLoginFlowOnURLFiresBeforeCallback(t *testing.T) {
	var onURLSeen string
	f := &LoginFlow{
		LoginURL: "https://teraflock.dev/claim",
		OnURL: func(u string) {
			onURLSeen = u
		},
		OpenBrowser: func(u string) error {
			// By the time the "browser" would open, OnURL must already have
			// fired — that's the whole point: a remote/headless operator
			// needs the URL before the flow blocks on the callback, not
			// only after Run returns.
			if onURLSeen == "" {
				t.Error("OnURL had not fired before OpenBrowser was called")
			}
			go func() {
				parsed := mustParse(t, u)
				redirect := parsed.Query().Get("redirect_uri")
				state := parsed.Query().Get("state")
				time.Sleep(20 * time.Millisecond)
				resp, err := http.Get(redirect + "?claim_code=cc-42&state=" + state)
				if err == nil {
					_ = resp.Body.Close()
				}
			}()
			return nil
		},
	}
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	res, openURL, err := f.Run(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if onURLSeen == "" {
		t.Fatal("OnURL never fired")
	}
	if onURLSeen != openURL {
		t.Errorf("OnURL saw %q, Run returned %q", onURLSeen, openURL)
	}
	if res.ClaimCode != "cc-42" {
		t.Errorf("claim code = %q", res.ClaimCode)
	}
}

// A callback with the wrong state is refused and changes nothing: any
// local page can reach the loopback port, so a stray or hostile request
// must not end the sign-in the person is in the middle of.
func TestLoginFlowIgnoresStateMismatch(t *testing.T) {
	f := &LoginFlow{LoginURL: "https://teraflock.dev/claim"}
	p, err := f.Start(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	parsed := mustParse(t, p.URL)
	redirect := parsed.Query().Get("redirect_uri")
	state := parsed.Query().Get("state")

	resp, err := http.Get(redirect + "?claim_code=evil&state=wrong")
	if err != nil {
		t.Fatal(err)
	}
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusBadRequest {
		t.Fatalf("wrong state = %d, want 400", resp.StatusCode)
	}
	short, cancel := context.WithTimeout(context.Background(), 100*time.Millisecond)
	if _, err := p.Wait(short); err == nil {
		t.Fatal("a wrong-state callback finished the flow")
	}
	cancel()

	resp, err = http.Post(redirect+"?claim_code=cc&state="+state, "text/plain", nil)
	if err != nil {
		t.Fatal(err)
	}
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusMethodNotAllowed {
		t.Fatalf("POST = %d, want 405", resp.StatusCode)
	}

	resp, err = http.Get(redirect + "?claim_code=cc-good&state=" + state)
	if err != nil {
		t.Fatal(err)
	}
	_ = resp.Body.Close()
	ctx, cancel2 := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel2()
	res, err := p.Wait(ctx)
	if err != nil || res.ClaimCode != "cc-good" {
		t.Fatalf("res = %+v, err = %v", res, err)
	}
}

// Redeem runs before the browser is answered, once, and its outcome is
// what the page and the flow report.
func TestLoginFlowRedeem(t *testing.T) {
	for _, tc := range []struct {
		name    string
		fail    error
		status  int
		contain string
	}{
		{"ok", nil, http.StatusOK, "This computer is connected"},
		{"refused", errors.New("claim code <b>refused</b>"), http.StatusBadGateway, "claim code &lt;b&gt;refused&lt;/b&gt;"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			calls := 0
			f := &LoginFlow{
				LoginURL: "https://teraflock.dev/connect",
				Done:     "the Teraflock app",
				Redeem: func(_ context.Context, r Result) error {
					calls++
					if r.ClaimCode != "cc-1" || r.Verifier == "" {
						t.Errorf("redeem got %+v", r)
					}
					return tc.fail
				},
			}
			p, err := f.Start(context.Background())
			if err != nil {
				t.Fatal(err)
			}
			defer p.Close()
			parsed := mustParse(t, p.URL)
			cb := parsed.Query().Get("redirect_uri") + "?claim_code=cc-1&state=" + parsed.Query().Get("state")
			resp, err := http.Get(cb)
			if err != nil {
				t.Fatal(err)
			}
			body, _ := io.ReadAll(resp.Body)
			_ = resp.Body.Close()
			if resp.StatusCode != tc.status || !strings.Contains(string(body), tc.contain) {
				t.Fatalf("status %d body %s", resp.StatusCode, body)
			}
			_, err = p.Wait(context.Background())
			if (err != nil) != (tc.fail != nil) {
				t.Fatalf("wait err = %v", err)
			}
			// A reload of the callback does not redeem again.
			resp, err = http.Get(cb)
			if err != nil {
				t.Fatal(err)
			}
			_ = resp.Body.Close()
			if calls != 1 {
				t.Fatalf("redeem ran %d times", calls)
			}
		})
	}
}

func mustParse(t *testing.T, raw string) *url.URL {
	t.Helper()
	u, err := url.Parse(raw)
	if err != nil {
		t.Fatalf("parse %q: %v", raw, err)
	}
	return u
}
