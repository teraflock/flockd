package main

import (
	"context"
	"fmt"
	"log/slog"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"

	typesv1 "github.com/teraflock/proto/gen/go/flock/types/v1"
	"google.golang.org/protobuf/proto"

	"github.com/teraflock/flockd/internal/config"
	"github.com/teraflock/flockd/internal/hardware"
	rt "github.com/teraflock/flockd/internal/runtime"
	"github.com/teraflock/flockd/internal/runtime/llamacpp"
	"github.com/teraflock/flockd/internal/runtime/media"
)

// Runtime families (proto design note 2026-11-30-media-output). A node
// runs llama.cpp and whichever further families its config enables
// ([runtime.families.<name>]): today the runtime that serves image
// models. Each is an adapter in one registry, which loads a model with
// the adapter of the model's family; the node tells the coordinator which
// families it can run, and a model is only placed where its family is.

// capMu guards the fields of the node's CapabilityProfile that change
// while the daemon runs (the runtime builds): model loads write them from
// their own goroutines while the tunnel reads the profile for a Hello.
var capMu sync.Mutex

// setRuntimeBuild records the build of a runtime family the node can run.
// runtime_build_id stays what it always was, the llama.cpp build (or the
// mock's): the fingerprint tuple and everything keyed on it are unchanged
// by a node that also runs other families.
func setRuntimeBuild(hw *typesv1.CapabilityProfile, family, buildID string) {
	capMu.Lock()
	defer capMu.Unlock()
	if family == rt.FamilyLlamaCpp || family == rt.FamilyMock {
		hw.RuntimeBuildId = buildID
	}
	for _, r := range hw.Runtimes {
		if r.GetRuntime() == family {
			r.BuildId = buildID
			return
		}
	}
	hw.Runtimes = append(hw.Runtimes, &typesv1.RuntimeBuild{Runtime: family, BuildId: buildID})
	sort.Slice(hw.Runtimes, func(i, j int) bool { return hw.Runtimes[i].GetRuntime() < hw.Runtimes[j].GetRuntime() })
}

// capabilitySnapshot is the profile as it stands, safe to hand to a
// goroutine that marshals it.
func capabilitySnapshot(hw *typesv1.CapabilityProfile) *typesv1.CapabilityProfile {
	capMu.Lock()
	defer capMu.Unlock()
	return proto.Clone(hw).(*typesv1.CapabilityProfile)
}

// mediaAdapters builds the adapter of every family the config enables. A
// family this daemon has no descriptor for refuses start-up: the operator
// asked for a runtime that cannot be run, and a node that silently
// offered less than its config says would be worse.
func mediaAdapters(cfg config.Config, hw *typesv1.CapabilityProfile, signingKey []byte, log *slog.Logger) (map[string]*media.Adapter, error) {
	out := map[string]*media.Adapter{}
	for name, fc := range cfg.Runtime.Families {
		desc, ok := media.Lookup(name)
		if !ok {
			return nil, fmt.Errorf("runtime.families.%s: this daemon has no runtime family %q (it knows: %s)", name, name, strings.Join(media.Families(), ", "))
		}
		if desc.Provisional {
			log.Warn("runtime family enabled with a provisional descriptor: its command line and endpoints have not been verified against the runtime",
				"runtime", name, "binary", desc.Binary)
		}
		out[name] = &media.Adapter{
			Desc: desc,
			Fetcher: &llamacpp.Fetcher{
				Family:           name,
				Binary:           desc.Binary,
				Sidecars:         desc.Sidecars,
				ManifestURL:      cfg.Runtime.FamilyManifestURL(name),
				BinaryPath:       fc.BinaryPath,
				CacheDir:         filepath.Join(cfg.DataDir, "runtimes"),
				SigningKeyPEM:    signingKey,
				RequireSignature: cfg.Runtime.RequireSignature,
				Log:              log,
			},
			Accels: hardware.AccelPreference(hw),
			Log:    log,
			KeyDir: filepath.Join(cfg.DataDir, "run"),
		}
	}
	return out, nil
}

// familyResolver says which build of a family this node would run,
// without fetching it (*media.Adapter).
type familyResolver interface {
	Resolve(ctx context.Context) (buildID string, err error)
}

// advertiseFamilies puts every enabled family that has a build for this
// machine into the capability profile. Only the manifest is read: a
// family's runtime is downloaded the first time a model of the family is
// loaded. The families are asked together and boot waits for them at most
// timeout in all. A family that did not resolve in that time (no network
// yet, a manifest host that is slow or down, no build for this platform)
// is not advertised, so nothing is placed here for it, and is asked again
// in the background, with backoff from retryMin, until it resolves or ctx
// ends: the profile then has it, and the next Hello carries it (the
// session protocol has no capability update of its own). Loading a model
// of the family by hand puts it on the profile too (reportRuntimeBuild).
func advertiseFamilies[R familyResolver](ctx context.Context, hw *typesv1.CapabilityProfile, families map[string]R, timeout, retryMin time.Duration, log *slog.Logger) {
	resolve := func(name string, wait time.Duration) error {
		rctx, cancel := context.WithTimeout(ctx, wait)
		defer cancel()
		id, err := families[name].Resolve(rctx)
		if err != nil {
			return err
		}
		setRuntimeBuild(hw, name, id)
		log.Info("runtime family available", "runtime", name, "runtime_build_id", id)
		return nil
	}
	var first sync.WaitGroup
	for name := range families {
		first.Add(1)
		go func() {
			err := resolve(name, timeout)
			first.Done()
			if err == nil {
				return
			}
			log.Warn("runtime family not advertised yet: no usable build for this node; asking again in the background", "runtime", name, "err", err)
			for backoff := retryMin; ; backoff = min(backoff*2, familyRetryMax) {
				select {
				case <-ctx.Done():
					return
				case <-time.After(backoff):
				}
				if err := resolve(name, familyRetryTimeout); err == nil {
					return
				} else {
					log.Debug("runtime family still not resolved", "runtime", name, "err", err)
				}
			}
		}()
	}
	first.Wait()
}

// familyRetryMax is the longest pause between two attempts to resolve a
// family, and familyRetryTimeout how long one such attempt may take.
const (
	familyRetryMax     = 10 * time.Minute
	familyRetryTimeout = 30 * time.Second
)
