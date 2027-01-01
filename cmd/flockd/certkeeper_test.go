package main

import (
	"context"
	"crypto/ed25519"
	"crypto/rand"
	"crypto/tls"
	"crypto/x509"
	"crypto/x509/pkix"
	"encoding/pem"
	"errors"
	"math/big"
	"net"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"testing/synctest"
	"time"

	tunnelv1 "github.com/teraflock/proto/gen/go/flock/tunnel/v1"
	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials"
	"google.golang.org/grpc/keepalive"
	"google.golang.org/grpc/peer"
	"google.golang.org/grpc/test/bufconn"
	"google.golang.org/protobuf/types/known/timestamppb"

	"github.com/teraflock/flockd/internal/enroll"
	"github.com/teraflock/flockd/internal/tunnel"
)

const day = 24 * time.Hour

// mtlsCoord is a coordinator that judges certificates the way the real one
// does: 30-day client certificates, checked in the TLS handshake of every
// new connection and never again on an open one. It runs in memory, so a
// synctest bubble's clock drives it, expiry included.
type mtlsCoord struct {
	tunnelv1.UnimplementedTunnelServiceServer

	caCert  *x509.Certificate
	caKey   ed25519.PrivateKey
	caPEM   []byte
	signPub ed25519.PublicKey
	lis     *bufconn.Listener

	mu       sync.Mutex
	enrolls  int
	refuse   error
	sessions []time.Time // expiry of the certificate each session presented
	kick     chan struct{}
}

func newMTLSCoord(t *testing.T) *mtlsCoord {
	t.Helper()
	pub, priv, err := ed25519.GenerateKey(rand.Reader)
	if err != nil {
		t.Fatal(err)
	}
	c := &mtlsCoord{caKey: priv, lis: bufconn.Listen(1 << 20), kick: make(chan struct{})}
	if c.signPub, _, err = ed25519.GenerateKey(rand.Reader); err != nil {
		t.Fatal(err)
	}
	tmpl := &x509.Certificate{
		SerialNumber: big.NewInt(1), Subject: pkix.Name{CommonName: "mesh CA"},
		NotBefore: time.Now().Add(-time.Hour), NotAfter: time.Now().Add(3650 * day),
		IsCA: true, BasicConstraintsValid: true, KeyUsage: x509.KeyUsageCertSign,
	}
	der, err := x509.CreateCertificate(rand.Reader, tmpl, tmpl, pub, priv)
	if err != nil {
		t.Fatal(err)
	}
	if c.caCert, err = x509.ParseCertificate(der); err != nil {
		t.Fatal(err)
	}
	c.caPEM = pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: der})

	spub, spriv, err := ed25519.GenerateKey(rand.Reader)
	if err != nil {
		t.Fatal(err)
	}
	sder, err := c.sign(spub, "coordinator", 3650*day, x509.ExtKeyUsageServerAuth)
	if err != nil {
		t.Fatal(err)
	}
	pool := x509.NewCertPool()
	pool.AddCert(c.caCert)
	srv := grpc.NewServer(
		grpc.Creds(credentials.NewTLS(&tls.Config{
			MinVersion:   tls.VersionTLS13,
			Certificates: []tls.Certificate{{Certificate: [][]byte{sder}, PrivateKey: spriv}},
			ClientCAs:    pool, ClientAuth: tls.VerifyClientCertIfGiven,
		})),
		grpc.KeepaliveEnforcementPolicy(keepalive.EnforcementPolicy{MinTime: 10 * time.Second, PermitWithoutStream: true}))
	tunnelv1.RegisterTunnelServiceServer(srv, c)
	go func() { _ = srv.Serve(c.lis) }()
	t.Cleanup(srv.Stop)
	return c
}

func (c *mtlsCoord) sign(pub any, cn string, life time.Duration, use x509.ExtKeyUsage) ([]byte, error) {
	return x509.CreateCertificate(rand.Reader, &x509.Certificate{
		SerialNumber: big.NewInt(time.Now().UnixNano()), Subject: pkix.Name{CommonName: cn},
		NotBefore: time.Now().Add(-time.Hour), NotAfter: time.Now().Add(life),
		DNSNames: []string{"coordinator"}, KeyUsage: x509.KeyUsageDigitalSignature, ExtKeyUsage: []x509.ExtKeyUsage{use},
	}, c.caCert, pub, c.caKey)
}

func (c *mtlsCoord) Enroll(_ context.Context, req *tunnelv1.EnrollRequest) (*tunnelv1.EnrollResponse, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.enrolls++
	if c.refuse != nil {
		return nil, c.refuse
	}
	der, err := c.sign(ed25519.PublicKey(req.GetPubkey()), "node-1", 30*day, x509.ExtKeyUsageClientAuth)
	if err != nil {
		return nil, err
	}
	return &tunnelv1.EnrollResponse{
		NodeId: "node-1", CaCertPem: c.caPEM, CoordinatorPubkey: c.signPub,
		ClientCertPem: pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: der}),
		CertExpiresAt: timestamppb.New(time.Now().Add(30 * day)),
	}, nil
}

func (c *mtlsCoord) Session(stream grpc.BidiStreamingServer[tunnelv1.NodeMessage, tunnelv1.CoordinatorMessage]) error {
	p, _ := peer.FromContext(stream.Context())
	ti, ok := p.AuthInfo.(credentials.TLSInfo)
	if !ok || len(ti.State.VerifiedChains) == 0 {
		return errors.New("session requires a mesh client certificate")
	}
	if _, err := stream.Recv(); err != nil {
		return err
	}
	c.mu.Lock()
	c.sessions = append(c.sessions, ti.State.VerifiedChains[0][0].NotAfter)
	kick := c.kick
	c.mu.Unlock()
	if err := stream.Send(&tunnelv1.CoordinatorMessage{Msg: &tunnelv1.CoordinatorMessage_HelloAck{
		HelloAck: &tunnelv1.HelloAck{SessionId: "s"},
	}}); err != nil {
		return err
	}
	select {
	case <-stream.Context().Done():
	case <-kick:
	}
	return nil
}

// drop ends the open session, as a coordinator restart would.
func (c *mtlsCoord) drop() {
	c.mu.Lock()
	defer c.mu.Unlock()
	close(c.kick)
	c.kick = make(chan struct{})
}

func (c *mtlsCoord) setRefuse(err error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.refuse = err
}

func (c *mtlsCoord) seen() (enrolls int, sessions []time.Time) {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.enrolls, append([]time.Time(nil), c.sessions...)
}

// bufTLS dials the in-memory listener with a TLS config.
type bufTLS struct {
	lis *bufconn.Listener
	tls *tls.Config
}

func (d bufTLS) Dial(context.Context, string) (*grpc.ClientConn, error) {
	cfg := d.tls.Clone()
	cfg.ServerName = "coordinator"
	return grpc.NewClient("passthrough:///coordinator", append(tunnel.DialOptions(),
		grpc.WithContextDialer(func(ctx context.Context, _ string) (net.Conn, error) { return d.lis.DialContext(ctx) }),
		grpc.WithTransportCredentials(credentials.NewTLS(cfg)))...)
}

// enrolledNode enrolls a node with c and returns the keeper a daemon would
// run for it.
func enrolledNode(t *testing.T, c *mtlsCoord) *certKeeper {
	t.Helper()
	dir := t.TempDir()
	id, err := enroll.LoadOrGenerateIdentity(dir)
	if err != nil {
		t.Fatal(err)
	}
	roots := x509.NewCertPool()
	roots.AddCert(c.caCert)
	// Like rotateIfNeeded: server-authenticated only, the node key is the
	// credential.
	withClient := func(ctx context.Context, f func(context.Context, tunnelv1.TunnelServiceClient) (*enroll.Credentials, error)) (*enroll.Credentials, error) {
		conn, err := bufTLS{c.lis, &tls.Config{MinVersion: tls.VersionTLS13, RootCAs: roots}}.Dial(ctx, "")
		if err != nil {
			return nil, err
		}
		defer conn.Close()
		ctx, cancel := context.WithTimeout(ctx, 30*time.Second)
		defer cancel()
		return f(ctx, tunnelv1.NewTunnelServiceClient(conn))
	}
	creds, err := withClient(t.Context(), func(ctx context.Context, cl tunnelv1.TunnelServiceClient) (*enroll.Credentials, error) {
		return enroll.Enroll(ctx, cl, id, "code", "", nil, dir)
	})
	if err != nil {
		t.Fatal(err)
	}
	return &certKeeper{
		dataDir: dir, mesh: &meshRunner{creds: creds}, log: discardLog(),
		rotate: func(ctx context.Context, cur *enroll.Credentials) (*enroll.Credentials, error) {
			fresh, err := withClient(ctx, func(ctx context.Context, cl tunnelv1.TunnelServiceClient) (*enroll.Credentials, error) {
				return enroll.RotateIfNeeded(ctx, cl, id, cur, nil, dir)
			})
			if err != nil {
				return cur, err
			}
			return fresh, nil
		},
		dialer: func(creds *enroll.Credentials) (tunnel.Dialer, error) {
			cfg, err := enroll.ClientTLSConfig(id, creds, nil, false)
			return bufTLS{c.lis, cfg}, err
		},
		reconnectLocked: func(*enroll.Credentials) error {
			t.Error("the tunnel was restarted")
			return nil
		},
	}
}

// startSessions runs a real tunnel client that dials through k.
func startSessions(ctx context.Context, t *testing.T, k *certKeeper) {
	t.Helper()
	client, err := tunnel.NewClient(tunnel.Options{
		Dialer: k, Addr: "coordinator", NodeID: "node-1", CoordinatorPubKey: k.mesh.creds.CoordinatorPubKey,
		Engine: struct{ tunnel.Engine }{}, Log: discardLog(), // nothing is dispatched
		Heartbeat:         func() *tunnelv1.Heartbeat { return &tunnelv1.Heartbeat{} },
		HeartbeatInterval: 1000 * day, ReconnectMin: time.Second, ReconnectMax: time.Minute,
	})
	if err != nil {
		t.Fatal(err)
	}
	go client.Run(ctx)
}

// flockd#71: a daemon that is never restarted stays on the mesh past the
// expiry of the certificate it started with, and the renewal does not
// interrupt the session that is open.
func TestCertificateIsRenewedWhileTheDaemonRuns(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		c := newMTLSCoord(t)
		k := enrolledNode(t, c)
		first := k.mesh.credentials().CertExpiresAt
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		go k.run(ctx)
		startSessions(ctx, t, k)

		time.Sleep(22 * day)
		synctest.Wait()
		if n, _ := c.seen(); n != 1 {
			t.Fatalf("day 22: %d enroll calls, want only the first: renewal is not due yet", n)
		}
		time.Sleep(2 * day)
		synctest.Wait()
		n, sessions := c.seen()
		if n != 2 || len(sessions) != 1 {
			t.Fatalf("day 24: %d enroll calls and %d sessions, want 2 and the first session still open", n, len(sessions))
		}
		fresh := k.mesh.credentials()
		if left := time.Until(fresh.CertExpiresAt); left < 28*day {
			t.Fatalf("renewed certificate has %s left", left)
		}
		if disk, err := enroll.LoadCredentials(k.dataDir); err != nil || !disk.CertExpiresAt.Equal(fresh.CertExpiresAt.Truncate(time.Second)) {
			t.Fatalf("credentials on disk: %+v, %v", disk, err)
		}

		// Past the first certificate's expiry, the coordinator restarts.
		time.Sleep(7 * day)
		if time.Now().Before(first) {
			t.Fatal("the first certificate should have expired by now")
		}
		c.drop()
		time.Sleep(10 * time.Second)
		synctest.Wait()
		if _, sessions = c.seen(); len(sessions) != 2 || !sessions[1].After(time.Now()) {
			t.Fatalf("day 31: sessions presented certificates expiring %v, want a second one still valid", sessions)
		}
	})
}

// A machine that slept through the whole window wakes up with an expired
// certificate and no check due for up to an hour: reconnecting renews it.
func TestReconnectRenewsAnExpiredCertificate(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		c := newMTLSCoord(t)
		k := enrolledNode(t, c)
		time.Sleep(31 * day) // asleep: neither the check nor the tunnel ran
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()

		c.setRefuse(errors.New("not now"))
		startSessions(ctx, t, k)
		time.Sleep(10 * time.Second)
		if _, sessions := c.seen(); len(sessions) != 0 {
			t.Fatal("the coordinator accepted an expired certificate")
		}
		c.setRefuse(nil)
		time.Sleep(5 * time.Minute)
		synctest.Wait()
		if _, sessions := c.seen(); len(sessions) != 1 {
			t.Fatalf("%d sessions, want 1 with the renewed certificate", len(sessions))
		}
		if k.mesh.rotationErr != nil {
			t.Fatalf("rotation error still shown: %v", k.mesh.rotationErr)
		}
	})
}

func TestFailedRenewalIsShownAndRetried(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		c := newMTLSCoord(t)
		k := enrolledNode(t, c)
		before := k.mesh.credentials()
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		go k.run(ctx)

		c.setRefuse(errors.New("down for maintenance"))
		time.Sleep(24 * day)
		synctest.Wait()
		k.mesh.mu.Lock()
		rotationErr := k.mesh.rotationErr
		k.mesh.mu.Unlock()
		if rotationErr == nil || !strings.Contains(rotationErr.Error(), "down for maintenance") {
			t.Fatalf("rotation error = %v", rotationErr)
		}
		if k.mesh.credentials() != before {
			t.Fatal("a failed renewal replaced the credentials")
		}

		c.setRefuse(nil)
		time.Sleep(certCheckInterval)
		synctest.Wait()
		k.mesh.mu.Lock()
		defer k.mesh.mu.Unlock()
		if k.mesh.rotationErr != nil || k.mesh.creds == before {
			t.Fatalf("not renewed within one interval: err %v", k.mesh.rotationErr)
		}
	})
}

// `tera login --force` removes the credentials and then restarts the
// daemon; a renewal in between must not bring them back.
func TestRenewalLeavesRemovedCredentialsRemoved(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		c := newMTLSCoord(t)
		k := enrolledNode(t, c)
		time.Sleep(25 * day)
		if err := enroll.RemoveCredentials(k.dataDir); err != nil {
			t.Fatal(err)
		}
		k.renewIfDue(t.Context())
		if n, _ := c.seen(); n != 1 || enroll.Enrolled(k.dataDir) {
			t.Fatalf("%d enroll calls, enrolled %v; want the removal respected", n, enroll.Enrolled(k.dataDir))
		}
	})
}

// The tunnel client checks dispatches against the signing key it was
// started with, so a new key needs a new client.
func TestRenewalWithANewSigningKeyRestartsTheTunnel(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		c := newMTLSCoord(t)
		k := enrolledNode(t, c)
		var with *enroll.Credentials
		k.reconnectLocked = func(creds *enroll.Credentials) error { with = creds; return nil }
		time.Sleep(25 * day)
		c.signPub = append(ed25519.PublicKey{c.signPub[0] ^ 1}, c.signPub[1:]...)
		k.renewIfDue(t.Context())
		if with == nil || !with.CoordinatorPubKey.Equal(c.signPub) {
			t.Fatalf("tunnel restarted with %+v, want the new signing key", with)
		}
	})
}

func TestCredentialsAreReplacedWhole(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		k := enrolledNode(t, newMTLSCoord(t))
		// Writing the new file fails; the old one must survive.
		if err := os.Mkdir(filepath.Join(k.dataDir, "node_creds.pem.tmp"), 0o700); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(k.dataDir, "node_creds.pem.tmp", "x"), nil, 0o600); err != nil {
			t.Fatal(err)
		}
		if err := enroll.SaveCredentials(k.dataDir, &enroll.Credentials{NodeID: "other"}); err == nil {
			t.Fatal("expected the write to fail")
		}
		if got, err := enroll.LoadCredentials(k.dataDir); err != nil || got.NodeID != "node-1" {
			t.Fatalf("credentials after a failed save: %+v, %v", got, err)
		}
	})
}
