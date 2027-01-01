// Command flockd is the Teraflock node daemon: hardware detection, model
// management, a supervised llama.cpp runtime, resource governance, the
// loopback OpenAI-compatible API, and the coordinator tunnel (in-process
// fake coordinator in --standalone / Phase 0 mode).
package main

import (
	"context"
	"crypto/tls"
	"errors"
	"flag"
	"fmt"
	"io"
	"log/slog"
	"os"
	"os/signal"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"time"

	"github.com/teraflock/flockd/internal/activity"
	"github.com/teraflock/flockd/internal/assign"
	"github.com/teraflock/flockd/internal/config"
	"github.com/teraflock/flockd/internal/engine"
	"github.com/teraflock/flockd/internal/enroll"
	"github.com/teraflock/flockd/internal/events"
	"github.com/teraflock/flockd/internal/governor"
	"github.com/teraflock/flockd/internal/hardware"
	"github.com/teraflock/flockd/internal/localapi"
	"github.com/teraflock/flockd/internal/logging"
	"github.com/teraflock/flockd/internal/memory"
	"github.com/teraflock/flockd/internal/modelops"
	"github.com/teraflock/flockd/internal/models"
	rt "github.com/teraflock/flockd/internal/runtime"
	"github.com/teraflock/flockd/internal/runtime/llamacpp"
	"github.com/teraflock/flockd/internal/runtime/media"
	"github.com/teraflock/flockd/internal/telemetry"
	"github.com/teraflock/flockd/internal/tunnel"
	"github.com/teraflock/flockd/internal/tunnel/fakecoord"
	"github.com/teraflock/flockd/internal/update"
	"github.com/teraflock/flockd/web"
	tunnelv1 "github.com/teraflock/proto/gen/go/flock/tunnel/v1"
	typesv1 "github.com/teraflock/proto/gen/go/flock/types/v1"
)

// version is stamped by GoReleaser via -ldflags.
var version = "dev"

func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, "flockd:", err)
		os.Exit(1)
	}
}

func run() error {
	var (
		configPath   = flag.String("config", "", "path to config.toml (default <data_dir>/config.toml)")
		standalone   = flag.Bool("standalone", false, "run with the in-process fake coordinator (no control plane needed)")
		runtimeKind  = flag.String("runtime", "", "runtime adapter: llamacpp|mock (overrides config)")
		listen       = flag.String("listen", "", "local API listen address (overrides config)")
		dataDir      = flag.String("data-dir", "", "data directory (overrides config)")
		logLevel     = flag.String("log-level", "", "debug|info|warn|error (overrides config)")
		logFile      = flag.String("log-file", "", "also append logs to this file (overrides config; the Windows logon task's only sink)")
		defaultModel = flag.String("default-model", "", "model to load at startup (overrides models.default; \"none\" = load nothing, serve what the mesh places)")
		showVersion  = flag.Bool("version", false, "print version and exit")
	)
	flag.Parse()

	if *showVersion {
		fmt.Println("flockd", version)
		return nil
	}

	cfg, err := config.Load(*configPath)
	if err != nil {
		return err
	}
	if *runtimeKind != "" {
		cfg.Runtime.Kind = *runtimeKind
	}
	if *listen != "" {
		cfg.LocalAPI.Listen = *listen
	}
	if *dataDir != "" {
		cfg.DataDir = *dataDir
	}
	if *logLevel != "" {
		cfg.Log.Level = *logLevel
	}
	if *logFile != "" {
		cfg.Log.File = *logFile
	}
	if *defaultModel != "" {
		cfg.Models.Default = config.NormalizeDefaultModel(*defaultModel)
	}
	if *standalone {
		cfg.Tunnel.Standalone = true
	}
	// Which settings limits.toml already holds, so a save through the
	// limits API carries them forward.
	overlayExtra, err := config.LoadLimitsExtra(cfg.DataDir)
	if err != nil {
		return err
	}
	if err := cfg.Validate(); err != nil {
		return err
	}

	var sink io.Writer = os.Stderr
	if cfg.Log.File != "" {
		if err := os.MkdirAll(filepath.Dir(cfg.Log.File), 0o700); err != nil {
			return fmt.Errorf("create log dir: %w", err)
		}
		f, err := os.OpenFile(cfg.Log.File, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o600)
		if err != nil {
			return fmt.Errorf("open log file: %w", err)
		}
		defer f.Close()
		// File first: a service without a console has an invalid stderr
		// and MultiWriter stops at the first failed writer.
		sink = io.MultiWriter(f, os.Stderr)
	}
	log, ring := logging.NewTo(sink, cfg.Log.Level, cfg.Log.Format)
	slog.SetDefault(log)
	hardware.Version = version
	// limits.toml (written by the API and the app) wins over config.toml.
	// Name every line of config.toml that is therefore not in force.
	for _, sk := range cfg.Shadowed {
		log.Info("limits.toml overrides config.toml", "key", sk.Key, "config_toml", sk.ConfigValue,
			"in_force", sk.LimitsValue, "limits_file", config.LimitsPath(cfg.DataDir))
	}

	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()

	if err := os.MkdirAll(cfg.DataDir, 0o700); err != nil {
		return fmt.Errorf("create data dir: %w", err)
	}

	// ---- hardware ----
	hw, err := hardware.Detect(ctx, cfg.DataDir)
	if err != nil {
		return err
	}
	log.Info("hardware detected",
		"os", hw.GetOs(), "arch", hw.GetArch(),
		"cpu", hw.GetCpuModel(), "cores", hw.GetCpuCores(),
		"ram_mb", hw.GetRamTotalMb(), "gpus", len(hw.GetGpus()),
		"accel", hardware.BestAccel(hw),
		"accel_chain", strings.Join(hardware.AccelPreference(hw), ">"))

	// ---- identity & token ----
	identity, err := enroll.LoadOrGenerateIdentity(cfg.DataDir)
	if err != nil {
		return err
	}
	token, err := localapi.LoadOrCreateToken(cfg.DataDir)
	if err != nil {
		return err
	}
	log.Info("node identity", "fingerprint", identity.Fingerprint())

	// ---- governor ----
	windows, err := governor.ParseWindows(cfg.Governor.Schedule)
	if err != nil {
		return err
	}
	gov := governor.New(governor.Policy{
		Serve:          cfg.Governor.ServePolicy,
		IdleAfter:      cfg.Governor.IdleAfter,
		YieldGrace:     cfg.Governor.YieldGrace,
		PollInterval:   cfg.Governor.PollInterval,
		ServeOnBattery: cfg.Governor.ServeOnBattery,
		MaxTempCelsius: cfg.Governor.MaxTempCelsius,
		Schedule:       windows,
		KeepAwake:      cfg.Governor.KeepAwake,
	}, governor.NewPlatformIdleSource(), governor.NewPlatformPowerSource(), nil, log)
	// Sleep policy (docs/sleep.md): the governor owns the one power
	// assertion flockd ever takes, and run's return drops it whatever
	// else is still winding down — a stopped daemon never keeps a
	// machine awake.
	gov.SetSleepInhibitor(governor.NewPlatformSleepInhibitor(log))
	defer gov.Close()
	go gov.Run(ctx)

	// ---- event bus (SSE) ----
	hub := events.NewHub()
	go func() {
		ch := gov.Subscribe()
		for {
			select {
			case <-ctx.Done():
				return
			case st := <-ch:
				hub.Publish("state_change", map[string]string{"state": st.String()})
			}
		}
	}()

	// ---- activity feed (plan 17) ----
	// What the daemon did to the model store and runtimes, for the
	// operator: downloads the mesh started, evictions, declines, updates.
	act := activity.New(activity.DefaultCapacity)
	act.Events = hub

	// ---- models & runtime ----
	stats := telemetry.NewStats()
	// Lifetime counters (status.stats.total_*) continue across restarts:
	// restored here, saved every 30 s and once more on shutdown.
	statsFile := &telemetry.Persister{Stats: stats, DataDir: cfg.DataDir, Log: log}
	statsFile.Restore()
	statsDone := make(chan struct{})
	go func() {
		defer close(statsDone)
		statsFile.Run(ctx, 0)
	}()
	defer func() {
		// run returns when ctx ends (or on a start-up error): wait for the
		// final write so a graceful stop never loses the last interval.
		stop()
		<-statsDone
	}()
	var mgr *models.Manager
	if cfg.Runtime.Kind == "llamacpp" {
		mgr, err = models.NewManager(filepath.Join(cfg.DataDir, "models"), cfg.Models.MaxDiskMB, log)
		if err != nil {
			return err
		}
		mgr.SetRetentionDays(cfg.Models.RetentionDays)
		mgr.Activity = act
	}
	touch := func(string) {}
	if mgr != nil {
		touch = mgr.Touch
		mgr.OnProgress = func(id string, received, total int64) {
			hub.Publish("model_progress", map[string]any{
				"model": id, "received_bytes": received, "total_bytes": total,
			})
		}
	}
	eng := engine.New(gov, stats, touch)
	// Live activity: request_started / request_finished on the event bus.
	eng.Requests().Events = hub

	// The slot ceiling: the operator's number, or the hardware default
	// (flockd#46). It is the per-model --parallel ceiling, the dispatch
	// cap the tunnel enforces, and the figure advertised to the
	// coordinator as the most it may ask for.
	maxConc := cfg.Budget.MaxConcurrent
	if maxConc <= 0 {
		maxConc = memory.DefaultSlots(hw)
	}
	// slotCap is the resolved ceiling as it stands now: the limits API can
	// change budget.max_concurrent on a running daemon (flockd#55).
	var slotCap atomic.Int64
	slotCap.Store(int64(maxConc))
	budget := rt.ResourceBudget{
		MaxVRAMPercent: cfg.Budget.MaxVRAMPercent,
		MaxRAMMB:       cfg.Budget.MaxRAMMB,
		MaxConcurrent:  maxConc,
	}
	log.Info("slot ceiling", "max_concurrent", maxConc, "auto", cfg.Budget.MaxConcurrent <= 0)

	// modelops backs both startup model loading and the local API's
	// on-demand download/load/switch routes (llamacpp only: the mock
	// runtime has no catalog or artifact cache to operate on).
	var ops *modelops.Service
	// runtimeAccel reports the accel of the llama-server build in use for
	// /api/v1/status (nil for the mock runtime).
	var runtimeAccel func() string
	// prepareRuntime resolves the llama-server build ahead of the tunnel
	// (nil for the mock runtime).
	var prepareRuntime func(context.Context) (string, error)
	// families are the runtime families enabled beyond llama.cpp
	// (runtime.families), by name; empty for the mock runtime.
	var families map[string]*media.Adapter
	if cfg.Runtime.Kind == "llamacpp" {
		// Resolve the runtime signing key pin up front so a bad
		// runtime.artifact_signing_key refuses boot with a clear message
		// instead of failing at the first artifact fetch.
		signingKey, err := cfg.Runtime.ArtifactSigningKeyPEM()
		if err != nil {
			return err
		}
		if signingKey != nil {
			if _, err := llamacpp.ParseVerifier(signingKey); err != nil {
				return fmt.Errorf("runtime.artifact_signing_key: %w", err)
			}
		}
		adapter := &llamacpp.Adapter{
			Fetcher: &llamacpp.Fetcher{
				ManifestURL:      cfg.Runtime.ArtifactManifestURL,
				BinaryPath:       cfg.Runtime.LlamaServerPath,
				CacheDir:         filepath.Join(cfg.DataDir, "runtimes"),
				SigningKeyPEM:    signingKey,
				RequireSignature: cfg.Runtime.RequireSignature,
				Log:              log,
			},
			Accels:        hardware.AccelPreference(hw),
			VRAMMB:        hardware.BestVRAMMB(hw),
			Log:           log,
			ContextLength: cfg.Runtime.ContextLength,
			MaxContext:    cfg.Runtime.MaxContext,
		}
		runtimeAccel = adapter.SelectedAccel
		prepareRuntime = adapter.Prepare
		// One registry over every family the node runs: a model is loaded
		// by the adapter of its family, and one of a family that is not
		// here is refused before anything is downloaded for it.
		if families, err = mediaAdapters(cfg, hw, signingKey, log); err != nil {
			return err
		}
		registry := rt.NewRegistry()
		registry.Register(rt.FamilyLlamaCpp, adapter)
		for name, fam := range families {
			registry.Register(name, fam)
		}
		ops = &modelops.Service{
			Mgr:           mgr,
			Eng:           eng,
			Loader:        registry,
			Budget:        budget,
			Log:           log,
			ManifestPath:  cfg.Models.ManifestPath,
			ManifestURL:   cfg.Models.ManifestURL,
			OnLoaded:      func(inst rt.Instance) { reportRuntimeBuild(hw, inst, log) },
			Events:        hub,
			Activity:      act,
			Hardware:      hw,
			ContextLength: cfg.Runtime.ContextLength,
			MaxContext:    cfg.Runtime.MaxContext,
			MinContext:    cfg.Runtime.MinContext,
			MinConcurrent: cfg.Budget.MinConcurrent,
		}
		// Memory admission (plan 17 A): loads must fit budget.max_ram_mb
		// (0 = auto: half of unified memory); idle instances are unloaded
		// to make room, then after models.idle_unload_s of silence.
		ops.SetMemoryBudgetMB(cfg.Budget.MaxRAMMB)
		ops.SetIdleUnload(time.Duration(cfg.Models.IdleUnloadS) * time.Second)
		log.Info("model memory budget",
			"budget_mb", ops.MemoryBudgetMB(), "configured_mb", cfg.Budget.MaxRAMMB,
			"total_mb", hw.GetRamTotalMb(), "unified", memory.Unified(hw),
			"idle_unload", (time.Duration(cfg.Models.IdleUnloadS) * time.Second).String())
		// Retention must never take a model that is loaded or on its way
		// into memory (the window between the store handing out the path
		// and the engine registering the instance).
		// Disk-budget eviction (evictForLocked) asks the same question:
		// on 2026-10-31 it deleted qwen3-4b-instruct's weights under a
		// running llama-server because it never did. A model the engine
		// knows is loaded or serving; one modelops is still bringing in
		// counts too.
		mgr.IsLoaded = func(id string) bool {
			if _, ok := eng.Usage(id); ok {
				return true
			}
			return ops.Loading(id)
		}
	}

	// The runtime binary is resolved before anything connects so the
	// session Hello carries runtime_build_id (fingerprint challenges key
	// on it) even while the first model is still downloading. Cached after
	// the first boot; a failure is logged and retried by the first load.
	if prepareRuntime != nil {
		pctx, pcancel := context.WithTimeout(ctx, 5*time.Minute)
		if id, err := prepareRuntime(pctx); err != nil {
			log.Warn("runtime not resolved yet; the first model load retries", "err", err)
		} else {
			setRuntimeBuild(hw, rt.FamilyLlamaCpp, id)
			log.Info("runtime build identified", "runtime_build_id", id)
		}
		pcancel()
	}
	// The other families the node can run go into the capability profile
	// too (CapabilityProfile.runtimes), from their manifests alone.
	// Boot does not wait long for them: a family that is slow to resolve
	// is asked again in the background.
	advertiseFamilies(ctx, hw, families, 5*time.Second, 15*time.Second, log)

	// The default model is not on the boot path (flockd#48): the API and
	// the tunnel come up now and the model is fetched and loaded behind
	// them, with retry; until then the node reports `starting`. The mock
	// runtime keeps its synchronous fake load. Store hygiene (stale
	// .partial GC, retention) starts after the first load attempt: its
	// first pass runs immediately and must not see the default model's
	// file as unused while the load is about to open it.
	boot := &bootState{model: cfg.Models.Default}
	switch {
	case cfg.Runtime.Kind != "llamacpp":
		if err := loadDefaultModel(ctx, cfg, hw, ops, mgr, eng, budget, log); err != nil {
			return err
		}
	case cfg.Models.Default == "":
		log.Info("no default model; serving what the mesh places or the operator loads")
		if mgr != nil {
			go mgr.RunHousekeeping(ctx)
		}
	default:
		boot.pending.Store(true)
		go func() {
			first := true
			// The default may be one the operator chose through the API
			// (limits.toml). If that choice can no longer be used — the
			// model left the catalog, the runtime cannot serve it, it is
			// not a chat model — start-up falls back to the configured
			// default instead of retrying a load that cannot succeed.
			want := cfg.Models.Default
			err := retryUntilLoaded(ctx, want, func(ctx context.Context) error {
				c := cfg
				c.Models.Default = want
				err := loadDefaultModel(ctx, c, hw, ops, mgr, eng, budget, log)
				if first && mgr != nil {
					first = false
					go mgr.RunHousekeeping(ctx)
				}
				// The start-up model is THE default, whatever was loaded
				// before it finished (a mesh placement): say so explicitly.
				// A decision or embedding model is refused here.
				notChat := false
				if err == nil {
					notChat = errors.Is(eng.SetDefault(want), engine.ErrNotChatModel)
				}
				if next, why := defaultFallback(want, cfg.Models.BaseDefault, err, notChat); next != "" {
					log.Warn("the chosen default model cannot be the default; falling back to the configured one",
						"chosen", want, "fallback", next, "reason", why)
					want = next
					return errors.New(why)
				}
				return err
			}, log, sleepCtx)
			boot.pending.Store(false)
			switch {
			case err != nil:
			case eng.DefaultModel() == want:
				log.Info("default model ready", "model", want)
			default:
				// Loaded, but it is a decision or embedding model: the
				// node serves it, with no default until a chat model is
				// loaded or chosen.
				log.Warn("the start-up model is loaded but is not a chat model, so it is not the default",
					"model", want, "default", eng.DefaultModel())
			}
		}()
	}

	// ---- mesh placement (plan 05) ----
	// The coordinator may place models here inside the operator's consent:
	// the mesh_managed switch (live-editable from the dashboard, persisted
	// in the limits overlay), max_disk_mb, pin and exclude. Mock nodes
	// decline everything with a reason so the coordinator backs off.
	var meshManaged atomic.Bool
	meshManaged.Store(cfg.Models.MeshManaged)
	// models.exclude is live-editable too.
	var exclude atomic.Pointer[[]string]
	initialExclude := slices.Clone(cfg.Models.Exclude)
	exclude.Store(&initialExclude)
	asg := &assign.Service{
		Ops: ops, Mgr: mgr, Eng: eng, Events: hub, Activity: act, Log: log,
		OnBattery: func() bool { return gov.Power().OnBattery },
		Policy: func() assign.Policy {
			return assign.Policy{
				MeshManaged: meshManaged.Load(),
				Exclude:     slices.Clone(*exclude.Load()),
				Pinned:      slices.Clone(cfg.Models.Pin),
			}
		},
	}
	go asg.Run(ctx)
	if ops != nil {
		// Anything that leaves memory but stays on disk is `cached` to the
		// coordinator: warmable with a load, not a download. Wired before
		// the idle-unload loop starts so the loop never reads a hook that
		// is being written.
		ops.OnUnloaded = asg.Unloaded
		go ops.RunHousekeeping(ctx)
		// A catalog promoted while the daemon runs is picked up without
		// a restart (conditional refetch every few minutes).
		go ops.RunCatalogRefresh(ctx, 0)
		// Slots follow demand between budget.min_concurrent and
		// budget.max_concurrent (flockd#54).
		applyDevScaleTimings(log)
		go ops.RunSlotScaling(ctx)
	}

	// ---- update check (plan 17 D.2) ----
	upd := &update.Checker{
		FeedURL: cfg.Update.FeedURL, Current: version, Log: log, Events: hub, Activity: act,
	}
	go upd.Run(ctx)

	defer func() {
		shutCtx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		for _, m := range eng.Models() {
			_ = m.Instance.Shutdown(shutCtx)
		}
	}()

	// ---- tunnel ----
	// The node ID is assigned by the coordinator at enrollment, not derived
	// locally: the key fingerprint identifies the *key*, the node ID
	// identifies the enrolled node, and only the latter is what a session
	// may announce. Unenrolled daemons serve locally under the fingerprint.
	nodeID := identity.Fingerprint()
	mesh := &meshRunner{}
	keeper := &certKeeper{
		dataDir: cfg.DataDir, mesh: mesh, log: log,
		rotate: func(ctx context.Context, creds *enroll.Credentials) (*enroll.Credentials, error) {
			return rotateIfNeeded(ctx, cfg, identity, creds, hw, log)
		},
		dialer: func(creds *enroll.Credentials) (tunnel.Dialer, error) {
			return meshDialer(cfg, identity, creds)
		},
	}
	// connectLocked (re)starts the tunnel client for creds; the previous
	// client, if any, is stopped first. Callers hold mesh.mu.
	connectLocked := func(creds *enroll.Credentials) error {
		// The client dials through keeper, which builds this again for each
		// session; here it only catches unusable credentials now.
		if _, err := meshDialer(cfg, identity, creds); err != nil {
			return err
		}
		tctx, cancel := context.WithCancel(ctx)
		client, err := startTunnel(tctx, cfg, keeper, cfg.Tunnel.CoordinatorAddr, creds.CoordinatorPubKey, creds.NodeID, identity, hw, gov, stats, eng, mgr, ops, asg, upd, &slotCap, log)
		if err != nil {
			cancel()
			return err
		}
		if mesh.stop != nil {
			mesh.stop()
		}
		mesh.stop = cancel
		mesh.creds = creds
		mesh.rotationErr = nil
		mesh.client = client
		// Enrolled and serving is the "serve the mesh while you sleep"
		// case: from here the governor keeps the system (not the display)
		// awake while it serves. Standalone never counts as enrolled —
		// `make run` on a laptop must not change its sleep.
		gov.SetEnrolled(true)
		return nil
	}
	keeper.reconnectLocked = connectLocked

	var enrollNow func(ctx context.Context, code string) error
	var browserEnroll localapi.BrowserEnroller // nil interface in standalone mode
	if cfg.Tunnel.Standalone {
		coord, err := fakecoord.New()
		if err != nil {
			return err
		}
		defer coord.Stop()
		creds, err := standaloneEnroll(ctx, cfg, coord.Dialer(), coord.Addr(), identity, hw)
		if err != nil {
			return err
		}
		if _, err := startTunnel(ctx, cfg, coord.Dialer(), coord.Addr(), coord.PubKey(), creds.NodeID, identity, hw, gov, stats, eng, mgr, ops, asg, upd, &slotCap, log); err != nil {
			return err
		}
		nodeID = creds.NodeID
		log.Info("standalone mode: in-process fake coordinator running", "node_id", nodeID, "hint", "OPENAI_BASE_URL=http://"+cfg.LocalAPI.Listen+"/v1")
	} else {
		creds, rotationErr, err := ensureEnrolled(ctx, cfg, identity, hw, log)
		if err != nil {
			return err
		}
		switch {
		case creds != nil:
			mesh.mu.Lock()
			err := connectLocked(creds)
			mesh.rotationErr = rotationErr
			mesh.mu.Unlock()
			if err != nil {
				return err
			}
			log.Info("tunnel client started", "coordinator", cfg.Tunnel.CoordinatorAddr, "node_id", creds.NodeID)
			nodeID = creds.NodeID
		default:
			log.Warn("node not enrolled: serving locally only", "hint", "run `tera login` to join the mesh, use the desktop app, or start with --standalone")
		}
		go keeper.run(ctx)

		// Enrollment over the API (POST /api/v1/enroll): enroll — or
		// re-enroll, which the startup path can't do while old credentials
		// exist — and swap the tunnel live, no restart.
		enrollWith := func(rctx context.Context, code, verifier string) error {
			mesh.mu.Lock()
			if mesh.enrolling {
				mesh.mu.Unlock()
				return localapi.ErrEnrollInProgress
			}
			mesh.enrolling = true
			mesh.mu.Unlock()
			defer func() {
				mesh.mu.Lock()
				mesh.enrolling = false
				mesh.mu.Unlock()
			}()

			// Not while a certificate renewal is under way: whichever wrote
			// its credentials last would win.
			keeper.mu.Lock()
			defer keeper.mu.Unlock()

			bd, err := bootstrapDialer(cfg, nil)
			if err != nil {
				return err
			}
			conn, err := bd.Dial(rctx, cfg.Tunnel.CoordinatorAddr)
			if err != nil {
				return fmt.Errorf("enrollment dial %s: %w", cfg.Tunnel.CoordinatorAddr, err)
			}
			defer conn.Close()
			ectx, cancel := context.WithTimeout(rctx, 30*time.Second)
			defer cancel()
			// Codes pasted into the API (desktop app, `--claim-code`) carry
			// no PKCE challenge and come with an empty verifier; a browser
			// sign-in's code is bound to the verifier this daemon made.
			creds, err := enroll.Enroll(ectx, tunnelv1.NewTunnelServiceClient(conn), identity, code, verifier, capabilitySnapshot(hw), cfg.DataDir)
			if err != nil {
				return err
			}

			mesh.mu.Lock()
			err = connectLocked(creds)
			mesh.mu.Unlock()
			if err != nil {
				return fmt.Errorf("enrolled (node %s) but tunnel start failed: %w", creds.NodeID, err)
			}
			log.Info("enrolled via API", "node_id", creds.NodeID, "cert_expires", creds.CertExpiresAt.Format(time.RFC3339))
			// SSE subscribers get a fresh status snapshot immediately —
			// it now carries enrolled=true and the new node id.
			hub.Publish("state_change", map[string]string{"state": gov.State().String()})
			return nil
		}
		enrollNow = func(rctx context.Context, code string) error { return enrollWith(rctx, code, "") }
		be := &enroll.BrowserEnroller{ConnectURL: cfg.Enroll.ConnectURL, Enroll: enrollWith}
		defer be.Close()
		browserEnroll = be
	}

	// ---- local API ----
	webFS, err := web.Dist()
	if err != nil {
		log.Warn("embedded dashboard unavailable", "err", err)
		webFS = nil
	}
	srv := localapi.New(localapi.Deps{
		Engine:       eng,
		Governor:     gov,
		Models:       mgr,
		ModelOps:     ops,
		Events:       hub,
		DataDir:      cfg.DataDir,
		LogRing:      ring,
		Hardware:     hw,
		RuntimeAccel: runtimeAccel,
		Log:          log,
		WebFS:        webFS,
		NodeID:       nodeID,
		Version:      version,
		Standalone:   cfg.Tunnel.Standalone,
		BootPending:  boot.DefaultPending,
		Mesh: func() localapi.MeshStatus {
			mesh.mu.Lock()
			defer mesh.mu.Unlock()
			if mesh.creds != nil {
				ms := localapi.MeshStatus{
					Enrolled:      true,
					NodeID:        mesh.creds.NodeID,
					CertExpiresAt: mesh.creds.CertExpiresAt,
				}
				if mesh.rotationErr != nil {
					ms.RotationError = mesh.rotationErr.Error()
				}
				return ms
			}
			return localapi.MeshStatus{NodeID: nodeID}
		},
		// The coordinator's ledger snapshot for /api/v1/earnings
		// (docs#24); absent until the tunnel has delivered one.
		Earnings: func() (localapi.LedgerEarnings, bool) {
			mesh.mu.Lock()
			client := mesh.client
			mesh.mu.Unlock()
			if client == nil {
				return localapi.LedgerEarnings{}, false
			}
			st, ok := client.Earnings()
			if !ok {
				return localapi.LedgerEarnings{}, false
			}
			return ledgerEarningsFrom(st), true
		},
		Enroll:        enrollNow,
		BrowserEnroll: browserEnroll,
		Assign:        asg,
		MeshManaged:   meshManaged.Load,
		SetMeshManaged: func(on bool) {
			meshManaged.Store(on)
			log.Info("mesh-managed models switched", "on", on)
		},
		Defaults: config.LiveLimits{
			MeshManaged: cfg.Models.MeshManaged, MaxDiskMB: cfg.Models.MaxDiskMB,
			RetentionDays: cfg.Models.RetentionDays, IdleUnloadS: cfg.Models.IdleUnloadS,
			MaxRAMMB: cfg.Budget.MaxRAMMB,
		},
		Activity:      act,
		Update:        upd,
		RequireAuthV1: cfg.LocalAPI.RequireAuthV1,
		Token:         token,
		Settings: localapi.SettingsDeps{
			Boot: localapi.SettingsValues{
				MaxConcurrent: cfg.Budget.MaxConcurrent, MinConcurrent: cfg.Budget.MinConcurrent, MaxVRAMPercent: cfg.Budget.MaxVRAMPercent,
				MaxContext: cfg.Runtime.MaxContext, MinContext: cfg.Runtime.MinContext, ContextLength: cfg.Runtime.ContextLength,
				Exclude: slices.Clone(cfg.Models.Exclude), DefaultModel: cfg.Models.Default, LogLevel: cfg.Log.Level,
			},
			Overlay: overlayExtra,
			SetLogLevel: func(level string) {
				logging.SetLevel(level)
				log.Info("log level changed", "level", level)
			},
			SetExclude: func(ids []string) {
				exclude.Store(&ids)
				log.Info("models.exclude changed", "exclude", ids)
			},
			// A budget field moved (or may have): the coordinator's copy
			// follows now, not at the next reconnect.
			BudgetChanged: func() {
				mesh.mu.Lock()
				client := mesh.client
				mesh.mu.Unlock()
				if client == nil {
					return
				}
				if err := client.SendBudget(); err != nil {
					log.Debug("budget update not sent", "err", err)
				}
			},
			// Slots and context: later loads plan with the new limits, the
			// mesh dispatch cap follows the slot ceiling, and loaded
			// models that are idle are restarted now so the change shows
			// without a daemon restart (busy ones at their next load).
			ApplyPlan: func(l modelops.PlanLimits) {
				resolved := l.MaxConcurrent
				if resolved <= 0 {
					resolved = memory.DefaultSlots(hw)
				}
				slotCap.Store(int64(resolved))
				mesh.mu.Lock()
				client := mesh.client
				mesh.mu.Unlock()
				if client != nil {
					client.SetMaxConcurrent(resolved)
				}
				if ops == nil {
					return
				}
				ops.SetPlanLimits(l)
				go func() {
					reloaded, busy := ops.ReloadStale(ctx)
					log.Info("plan limits applied", "reloaded", reloaded, "busy_until_next_load", busy)
				}()
			},
		},
	})
	log.Info("flockd ready",
		"local_api", "http://"+cfg.LocalAPI.Listen,
		"dashboard", "http://"+cfg.LocalAPI.Listen+"/",
		"openai_base_url", "http://"+cfg.LocalAPI.Listen+"/v1")
	return srv.ListenAndServe(ctx, cfg.LocalAPI.Listen)
}

// applyDevScaleTimings shortens the slot-scaling windows for scratch
// daemons and measurements: TERAFLOCK_DEV_SCALE_TIMINGS="grow,shrink,cooldown"
// as Go durations ("2s,20s,5s"). Not a setting: production uses the
// defaults in internal/modelops/scale.go.
func applyDevScaleTimings(log *slog.Logger) {
	v := os.Getenv("TERAFLOCK_DEV_SCALE_TIMINGS")
	if v == "" {
		return
	}
	parts := strings.Split(v, ",")
	if len(parts) != 3 {
		log.Warn("TERAFLOCK_DEV_SCALE_TIMINGS ignored: want grow,shrink,cooldown")
		return
	}
	var d [3]time.Duration
	for i, p := range parts {
		var err error
		if d[i], err = time.ParseDuration(strings.TrimSpace(p)); err != nil {
			log.Warn("TERAFLOCK_DEV_SCALE_TIMINGS ignored", "err", err)
			return
		}
	}
	modelops.SetScaleTimings(d[0], d[1], d[2])
	log.Warn("slot scaling timings overridden (development)", "grow", d[0], "shrink", d[1], "cooldown", d[2])
}

// meshRunner owns the live tunnel-client lifecycle so enrollment over the
// API can start or replace it without a daemon restart.
type meshRunner struct {
	mu        sync.Mutex
	creds     *enroll.Credentials
	client    *tunnel.Client
	stop      context.CancelFunc
	enrolling bool
	// rotationErr is why the last due cert rotation did not happen
	// (surfaced in /api/v1/status as cert_rotation_error); nil once a
	// rotation or re-enrollment lands fresh credentials.
	rotationErr error
}

// credentials returns the current enrollment, nil when there is none.
func (m *meshRunner) credentials() *enroll.Credentials {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.creds
}

// ledgerEarningsFrom maps the tunnel's cached snapshot onto the local
// API's view of it. Dollars are never computed here: the peg travels
// with the snapshot and the API divides by it.
func ledgerEarningsFrom(st tunnel.EarningsState) localapi.LedgerEarnings {
	s := st.Snapshot
	le := localapi.LedgerEarnings{
		Settled:       s.GetAvailableCredits(),
		Pending:       s.GetEscrowCredits(),
		EarnedToday:   s.GetEarnedTodayCredits(),
		Earned7d:      s.GetEarned_7DCredits(),
		Lifetime:      s.GetLifetimePayoutCredits(),
		CreditsPerUSD: int64(s.GetCreditsPerUsd()),
		ReceivedAt:    st.ReceivedAt,
		PushInterval:  time.Duration(s.GetPushIntervalSeconds()) * time.Second,
	}
	if s.GetAsOf() != nil {
		le.AsOf = s.GetAsOf().AsTime()
	}
	if s.GetNextVestAt() != nil {
		le.NextVestAt = s.GetNextVestAt().AsTime()
	}
	return le
}

// loadDefaultModel makes one model servable at startup. Further models
// arrive on demand through the local API (modelops) or the coordinator's
// ModelAssignment.
func loadDefaultModel(ctx context.Context, cfg config.Config, hw *typesv1.CapabilityProfile, ops *modelops.Service, mgr *models.Manager, eng *engine.Engine, budget rt.ResourceBudget, log *slog.Logger) error {
	switch cfg.Runtime.Kind {
	case "mock":
		mock := rt.NewMockRuntime(cfg.Runtime.MockTokensPerSec)
		mock.ImageDelay = cfg.Runtime.MockImageDelay
		// The mock is a fake in-memory model — Models.Default names a real
		// GGUF in the hosted catalog and is only meaningful on the llamacpp
		// path. Use a dedicated fixture id here so README/smoke examples
		// (mock-8b-instruct) hold no matter what the config default is.
		// A plain chat model as far as the catalog flags go (the mock
		// answers embeddings whatever the spec says): only a chat model
		// can be the node's default.
		spec := rt.ModelSpec{ID: "mock-8b-instruct", ContextLength: 8192}
		inst, err := mock.Load(ctx, spec, budget)
		if err != nil {
			return err
		}
		eng.Register(spec, inst)
		reportRuntimeBuild(hw, inst, log)
		log.Info("mock runtime loaded", "model", spec.ID, "tok_per_sec", cfg.Runtime.MockTokensPerSec)
		// A second fixture so /v1/systemone has something to answer in
		// standalone demos and the smoke test: a decision model serves
		// typed decisions only, so it cannot be the chat fixture too.
		// Registered second: the chat fixture stays the default model.
		dspec := rt.ModelSpec{ID: "mock-decision", ContextLength: 8192, Decision: true}
		dinst, err := mock.Load(ctx, dspec, budget)
		if err != nil {
			return err
		}
		eng.Register(dspec, dinst)
		// And one fixture per media kind, so /v1/audio/speech and
		// /v1/images/generations answer in standalone demos: a tone whose
		// length follows the text, and an image of the requested size
		// after runtime.mock_image_delay. One request at a time each, as
		// a real media model is loaded.
		for _, mspec := range []rt.ModelSpec{rt.MockSpeechSpec(), rt.MockImageSpec()} {
			minst, err := mock.Load(ctx, mspec, budget)
			if err != nil {
				return err
			}
			eng.RegisterSlots(mspec, minst, 1)
		}
		return nil

	case "llamacpp":
		// Catalog fetch + artifact ensure + runtime load + registration all
		// live in modelops now, shared with the on-demand API routes.
		// OnLoaded stamps the runtime build id (reportRuntimeBuild).
		log.Info("ensuring default model", "model", cfg.Models.Default)
		// LoadDefault, not LoadInstance: a model that finished loading
		// while this one was downloading must not keep it out.
		if _, err := ops.LoadDefault(ctx, cfg.Models.Default); err != nil {
			return fmt.Errorf("load default model %q: %w", cfg.Models.Default, err)
		}
		for _, pin := range cfg.Models.Pin {
			if pin == cfg.Models.Default {
				_ = mgr.Pin(pin, true)
			}
		}
		log.Info("llama-server loaded", "model", cfg.Models.Default)
		return nil
	default:
		return fmt.Errorf("unknown runtime kind %q", cfg.Runtime.Kind)
	}
}

// reportRuntimeBuild stamps the loaded runtime's build id into the
// capability profile. The coordinator uses it to pick fingerprint challenges
// whose expected outputs were generated on this exact build; without it the
// node cannot be fingerprint-verified at all (SPEC §2.2).
//
// An instance of another runtime family reports that family's build into
// CapabilityProfile.runtimes and leaves runtime_build_id alone: it stays
// the llama.cpp build (setRuntimeBuild).
func reportRuntimeBuild(hw *typesv1.CapabilityProfile, inst rt.Instance, log *slog.Logger) {
	b, ok := inst.(rt.BuildIdentified)
	if !ok {
		return
	}
	family, id := rt.FamilyOf(inst), b.RuntimeBuildID()
	setRuntimeBuild(hw, family, id)
	log.Info("runtime build identified", "runtime", family, "runtime_build_id", id)
}

// startTunnel runs the session client in the background. nodeID must be the
// coordinator-assigned ID from enrollment — the session is rejected
// otherwise.
func startTunnel(ctx context.Context, cfg config.Config, dialer tunnel.Dialer, addr string, coordKey []byte, nodeID string, _ *enroll.Identity, hw *typesv1.CapabilityProfile, gov *governor.Governor, stats *telemetry.Stats, eng *engine.Engine, mgr *models.Manager, ops *modelops.Service, asg *assign.Service, upd *update.Checker, slotCap *atomic.Int64, log *slog.Logger) (*tunnel.Client, error) {
	// Built per use from the live owners of each knob, never the config
	// file's startup values: the limits API changes them under a running
	// daemon, the coordinator reads them from the Hello, and a settings
	// change pushes the same object as a BudgetUpdate (design note
	// 2026-11-01).
	protoBudget := func() *typesv1.ResourceBudget {
		pol := gov.Policy()
		b := &typesv1.ResourceBudget{
			MaxVramPercent: uint32(cfg.Budget.MaxVRAMPercent), // restart-only setting
			MaxRamMb:       uint64(max(cfg.Budget.MaxRAMMB, 0)),
			// The resolved ceiling, never the raw 0 of "auto": this is the
			// most the coordinator may set max_concurrent_requests to.
			MaxConcurrentRequests: uint32(slotCap.Load()),
			MaxDiskMb:             uint64(max(cfg.Models.MaxDiskMB, 0)),
			ServeOnBattery:        pol.ServeOnBattery,
			MaxTempCelsius:        uint32(pol.MaxTempCelsius),
			ServePolicy:           pol.Serve,
		}
		if ops != nil {
			b.MaxRamMb = uint64(max(ops.ConfiguredMemoryBudgetMB(), 0))
		}
		if mgr != nil {
			b.MaxDiskMb = uint64(max(mgr.MaxDiskMB(), 0))
		}
		return b
	}
	// ready / cached / assigned / downloading, each with its origin; see
	// assign.ModelStates for the contract.
	modelStates := asg.ModelStates
	// Measured model memory (physical footprint of the runtime children),
	// so placement can read real headroom. Unified memory: VRAM = RAM.
	// Discrete GPUs: RAM is the host footprint, VRAM the nvidia-smi
	// sample when one exists (else the estimate admission charges).
	memUsed := func() (ram, vram uint64) {
		if ops == nil {
			return 0, 0
		}
		snap := ops.Memory()
		used := uint64(max(snap.UsedMB, 0))
		if !memory.Discrete(hw) {
			return used, used
		}
		vram = used
		if snap.VRAMMeasured {
			vram = uint64(max(snap.VRAMMB, 0))
		}
		return uint64(max(snap.HostMB, 0)), vram
	}

	client, err := tunnel.NewClient(tunnel.Options{
		Dialer:            dialer,
		Addr:              addr,
		NodeID:            nodeID,
		CoordinatorPubKey: coordKey,
		Engine:            eng,
		Admit:             gov,
		MaxConcurrent:     int(slotCap.Load()),
		Budget:            protoBudget,
		HeartbeatInterval: cfg.Tunnel.HeartbeatInterval,
		ReconnectMin:      cfg.Tunnel.ReconnectMin,
		ReconnectMax:      cfg.Tunnel.ReconnectMax,
		Log:               log,
		Hello: func() *tunnelv1.Hello {
			return &tunnelv1.Hello{
				NodeId:        nodeID,
				DaemonVersion: version,
				Capability:    capabilitySnapshot(hw),
				Models:        modelStates(),
				Budget:        protoBudget(),
			}
		},
		Heartbeat: func() *tunnelv1.Heartbeat {
			power := gov.Power()
			ram, vram := memUsed()
			return stats.BuildHeartbeat(telemetry.HeartbeatInput{
				State:      gov.State().NodeState(),
				QueueDepth: gov.Inflight(),
				GPUTempC:   power.TempCelsius,
				OnBattery:  power.OnBattery,
				RAMUsedMB:  ram,
				VRAMUsedMB: vram,
				Models:     modelStates(),
			})
		},
		// The coordinator's release channel (latest / minimum / url) is the
		// authoritative version source; the public feed stays the fallback.
		Releases: upd,
		OnModelAssignment: func(ctx context.Context, ma *tunnelv1.ModelAssignment) {
			log.Info("model assignment received", "assign", len(ma.GetAssign()), "stage", len(ma.GetStage()), "evict", len(ma.GetEvictModelIds()))
			asg.Apply(ctx, ma)
		},
	})
	if err != nil {
		return nil, err
	}
	// Assignment progress reports ride this session; a reconnect installs
	// the new client's send (Hello/heartbeats carry live states anyway).
	asg.SetReporter(client.SendModelState)
	go client.Run(ctx)
	return client, nil
}

// standaloneEnroll enrolls against the in-process fake coordinator. Its
// credentials live in a `standalone/` subdirectory so that running
// `flockd --standalone` on a machine that has really joined the mesh cannot
// overwrite that node's mesh identity. The fake is ephemeral, so this
// re-enrolls on every start.
func standaloneEnroll(ctx context.Context, cfg config.Config, dialer tunnel.Dialer, addr string, identity *enroll.Identity, hw *typesv1.CapabilityProfile) (*enroll.Credentials, error) {
	conn, err := dialer.Dial(ctx, addr)
	if err != nil {
		return nil, err
	}
	defer conn.Close()
	creds, err := enroll.Enroll(ctx, tunnelv1.NewTunnelServiceClient(conn), identity, "standalone", "",
		capabilitySnapshot(hw), filepath.Join(cfg.DataDir, "standalone"))
	if err != nil {
		return nil, fmt.Errorf("standalone enrollment: %w", err)
	}
	return creds, nil
}

// ensureEnrolled returns the node's mesh credentials, performing enrollment
// first when `tera login` has left a claim code behind. It returns nil
// credentials and no error when the node has neither credentials nor a
// pending claim code — that is the ordinary "serving locally only" state.
// rotationErr is why a due cert rotation did not happen (the returned
// credentials are then the current, expiring ones); it is not fatal.
func ensureEnrolled(ctx context.Context, cfg config.Config, identity *enroll.Identity, hw *typesv1.CapabilityProfile, log *slog.Logger) (creds *enroll.Credentials, rotationErr error, err error) {
	if enroll.Enrolled(cfg.DataDir) {
		creds, err := enroll.LoadCredentials(cfg.DataDir)
		if err != nil {
			return nil, nil, err
		}
		creds, rotationErr := rotateIfNeeded(ctx, cfg, identity, creds, hw, log)
		return creds, rotationErr, nil
	}

	code, err := enroll.ReadClaimCode(cfg.DataDir)
	if errors.Is(err, os.ErrNotExist) {
		return nil, nil, nil
	}
	if err != nil {
		return nil, nil, err
	}
	// `tera login`'s browser flow leaves the PKCE verifier beside the code;
	// the coordinator refuses a browser-flow code without it.
	verifier, err := enroll.ReadClaimVerifier(cfg.DataDir)
	if err != nil {
		return nil, nil, err
	}

	// Bootstrap dial: the node has no client cert yet, so this leg is
	// server-authenticated only. The credentials it returns (CA + pinned
	// coordinator key) are what make every later connection mTLS.
	log.Info("claim code found: enrolling with coordinator", "coordinator", cfg.Tunnel.CoordinatorAddr)
	bd, err := bootstrapDialer(cfg, nil)
	if err != nil {
		return nil, nil, err
	}
	conn, err := bd.Dial(ctx, cfg.Tunnel.CoordinatorAddr)
	if err != nil {
		return nil, nil, fmt.Errorf("enrollment dial %s: %w", cfg.Tunnel.CoordinatorAddr, err)
	}
	defer conn.Close()

	enrollCtx, cancel := context.WithTimeout(ctx, 30*time.Second)
	defer cancel()
	creds, err = enroll.Enroll(enrollCtx, tunnelv1.NewTunnelServiceClient(conn), identity, code, verifier, capabilitySnapshot(hw), cfg.DataDir)
	if err != nil {
		// Keep the claim code: a coordinator that is merely unreachable
		// should not cost the operator their code. A rejected code is
		// reported plainly so they know to get a fresh one.
		return nil, nil, fmt.Errorf("enrollment failed (claim code kept at %s): %w", enroll.ClaimCodePath(cfg.DataDir), err)
	}
	// Claim codes are one-shot at the coordinator; a spent one would only
	// produce confusing failures on later restarts.
	if err := enroll.ClearClaimCode(cfg.DataDir); err != nil {
		log.Warn("could not remove spent claim code", "err", err)
	}
	log.Info("enrolled with mesh", "node_id", creds.NodeID, "cert_expires", creds.CertExpiresAt.Format(time.RFC3339))
	return creds, nil, nil
}

// rotateIfNeeded refreshes the client certificate when it is near expiry
// (SPEC §6: 30-day certs, rotate in the last 7 days). Rotation reuses the
// Enroll RPC over the bootstrap (server-auth) dial — possession of the node
// key is the credential, not a claim code — so it also works after the cert
// has expired, and a failure here must never take the node down: it keeps
// serving on the old cert, and certKeeper tries again within the hour. That
// failure is returned (with the current credentials) so it shows in status
// rather than only in the log: if nothing changes, it ends with the node
// dropping off the mesh when the cert expires.
func rotateIfNeeded(ctx context.Context, cfg config.Config, identity *enroll.Identity, creds *enroll.Credentials, hw *typesv1.CapabilityProfile, log *slog.Logger) (*enroll.Credentials, error) {
	if time.Until(creds.CertExpiresAt) > enroll.RotationWindow {
		return creds, nil
	}
	log.Info("client cert near expiry: rotating", "expires", creds.CertExpiresAt.Format(time.RFC3339))
	fail := func(stage string, err error) (*enroll.Credentials, error) {
		err = fmt.Errorf("cert rotation %s: %w", stage, err)
		log.Error("cert rotation failed; keeping the current cert and trying again within the hour — the node leaves the mesh when it expires unless rotation succeeds or the node is re-enrolled",
			"err", err, "expires", creds.CertExpiresAt.Format(time.RFC3339),
			"hours_left", int(time.Until(creds.CertExpiresAt).Hours()),
			"hint", "a self-hosted coordinator with a mesh-CA cert needs tunnel.ca_cert")
		return creds, err
	}
	// The mesh CA from enrollment is trusted for this dial: a self-hosted
	// coordinator serves a mesh-CA-issued cert, which system roots alone
	// would reject and silently leave the node to expire (flockd#4).
	bd, err := bootstrapDialer(cfg, creds)
	if err != nil {
		return fail("dialer", err)
	}
	conn, err := bd.Dial(ctx, cfg.Tunnel.CoordinatorAddr)
	if err != nil {
		return fail("dial", err)
	}
	defer conn.Close()
	rotateCtx, cancel := context.WithTimeout(ctx, 30*time.Second)
	defer cancel()
	fresh, err := enroll.RotateIfNeeded(rotateCtx, tunnelv1.NewTunnelServiceClient(conn), identity, creds, capabilitySnapshot(hw), cfg.DataDir)
	if err != nil {
		return fail("rpc", err)
	}
	log.Info("client cert rotated", "expires", fresh.CertExpiresAt.Format(time.RFC3339))
	return fresh, nil
}

// bootstrapDialer dials the coordinator server-authenticated only: for
// enrollment, when the node holds no client cert yet (creds nil), and for
// cert rotation, which rides the Enroll RPC with the node key as the
// credential (creds set). Plaintext in dev; otherwise TLS against
// bootstrapTLSConfig's roots.
func bootstrapDialer(cfg config.Config, creds *enroll.Credentials) (tunnel.Dialer, error) {
	if cfg.Tunnel.Insecure {
		return tunnel.InsecureDialer{}, nil
	}
	tlsCfg, err := bootstrapTLSConfig(cfg, creds)
	if err != nil {
		return nil, err
	}
	return &tunnel.TLSDialer{TLS: tlsCfg}, nil
}

// bootstrapTLSConfig verifies the coordinator against the system roots
// plus tunnel.ca_cert when the operator pinned one and, when creds are in
// hand (rotation), the mesh CA the node enrolled with — so a self-hosted
// coordinator presenting a mesh-CA-issued cert can be enrolled with given
// the pinned CA, and rotated against even without it. A genuinely
// untrusted cert still fails: nothing here skips verification.
func bootstrapTLSConfig(cfg config.Config, creds *enroll.Credentials) (*tls.Config, error) {
	pinned, err := cfg.Tunnel.CACertPEM()
	if err != nil {
		return nil, err
	}
	var meshCA []byte
	if creds != nil {
		meshCA = creds.CACertPEM
	}
	roots, err := enroll.RootPool(pinned, meshCA)
	if err != nil {
		return nil, fmt.Errorf("%w (tunnel.ca_cert, or the coordinator CA from enrollment)", err)
	}
	return &tls.Config{
		MinVersion:         tls.VersionTLS13,
		RootCAs:            roots,
		InsecureSkipVerify: cfg.Tunnel.InsecureSkipVerify, //nolint:gosec // dev flag, documented
	}, nil
}

// meshDialer builds the session dialer from enrollment credentials: mTLS
// with the coordinator CA (and tunnel.ca_cert, if set) trusted alongside
// the system roots.
func meshDialer(cfg config.Config, identity *enroll.Identity, creds *enroll.Credentials) (tunnel.Dialer, error) {
	if cfg.Tunnel.Insecure {
		return tunnel.InsecureDialer{}, nil
	}
	pinned, err := cfg.Tunnel.CACertPEM()
	if err != nil {
		return nil, err
	}
	tlsCfg, err := enroll.ClientTLSConfig(identity, creds, pinned, cfg.Tunnel.InsecureSkipVerify)
	if err != nil {
		return nil, err
	}
	return &tunnel.TLSDialer{TLS: tlsCfg}, nil
}
