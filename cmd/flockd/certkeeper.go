package main

import (
	"bytes"
	"context"
	"log/slog"
	"sync"
	"time"

	"google.golang.org/grpc"

	"github.com/teraflock/flockd/internal/enroll"
	"github.com/teraflock/flockd/internal/tunnel"
)

// certCheckInterval is how often a running daemon asks whether its client
// certificate is due for renewal. Nearly every check is a comparison of two
// times; once the certificate is due it is also the retry interval, which
// leaves a failing renewal some 170 attempts before the expiry.
const certCheckInterval = time.Hour

// certKeeper keeps the node's client certificate valid while the daemon
// runs (flockd#71): certificates last 30 days, and a node may stay up for
// longer than that.
//
// It is also the tunnel's Dialer. Every session dials anew, so handing out
// the certificate at that moment means a renewal touches no live session:
// the one that is open carries on, with its requests, and the next one
// presents the new certificate.
type certKeeper struct {
	dataDir string
	mesh    *meshRunner
	log     *slog.Logger

	// rotate renews creds if they are due and returns the ones to use from
	// here on; with an error, those are the current ones.
	rotate func(context.Context, *enroll.Credentials) (*enroll.Credentials, error)
	// dialer builds the session dialer that presents creds.
	dialer func(*enroll.Credentials) (tunnel.Dialer, error)
	// reconnectLocked restarts the tunnel with creds. Called with mesh.mu
	// held.
	reconnectLocked func(*enroll.Credentials) error

	// mu serializes whatever replaces the credentials: a renewal here, an
	// enrollment over the API. Taken before mesh.mu, never while holding it.
	mu sync.Mutex
}

// run renews the certificate whenever it is due, until ctx ends.
func (k *certKeeper) run(ctx context.Context) {
	t := time.NewTicker(certCheckInterval)
	defer t.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-t.C:
			k.renewIfDue(ctx)
		}
	}
}

// renewIfDue renews the certificate when it is inside the rotation window.
// A failure is logged and shown in status, and the next call tries again.
func (k *certKeeper) renewIfDue(ctx context.Context) {
	k.mu.Lock()
	defer k.mu.Unlock()

	cur := k.mesh.credentials()
	if cur == nil || time.Until(cur.CertExpiresAt) > enroll.RotationWindow {
		return
	}
	// `tera login --force` and `tera logout` remove the credentials and then
	// restart the daemon. Renewing in between would write them back.
	if !enroll.Enrolled(k.dataDir) {
		return
	}
	fresh, err := k.rotate(ctx, cur)
	if ctx.Err() != nil && err != nil {
		return // shutting down, or the tunnel was replaced: not a failure
	}

	k.mesh.mu.Lock()
	defer k.mesh.mu.Unlock()
	if err != nil {
		k.mesh.rotationErr = err
		return
	}
	if fresh.NodeID != cur.NodeID || !bytes.Equal(fresh.CoordinatorPubKey, cur.CoordinatorPubKey) {
		// The tunnel client pins both for its lifetime, so these take a new
		// client. Not expected from a renewal.
		if err := k.reconnectLocked(fresh); err != nil {
			k.log.Error("certificate renewed, but the tunnel could not be restarted with it", "err", err)
			k.mesh.rotationErr = err
		}
		return
	}
	k.mesh.creds, k.mesh.rotationErr = fresh, nil
}

// Dial opens the connection for one tunnel session, with the certificate
// that is current now. One that has expired (the machine slept through the
// whole window, or every renewal failed) is renewed first: the coordinator
// would refuse it. If that fails too the dial still goes ahead, because the
// clock that is wrong may be this machine's.
func (k *certKeeper) Dial(ctx context.Context, addr string) (*grpc.ClientConn, error) {
	if c := k.mesh.credentials(); c != nil && time.Until(c.CertExpiresAt) <= 0 {
		k.renewIfDue(ctx)
	}
	d, err := k.dialer(k.mesh.credentials())
	if err != nil {
		return nil, err
	}
	return d.Dial(ctx, addr)
}
