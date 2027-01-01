// Command tera is the operator CLI/TUI for the Teraflock node daemon. All
// commands are clients of the daemon's local API on localhost:7777.
package main

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"time"

	"github.com/charmbracelet/lipgloss"
	"github.com/spf13/cobra"
	"github.com/teraflock/flockd/internal/browser"
	"github.com/teraflock/flockd/internal/config"
	"github.com/teraflock/flockd/internal/enroll"
	"github.com/teraflock/flockd/internal/hardware"
	"github.com/teraflock/flockd/internal/localapi/client"
	"github.com/teraflock/flockd/internal/localapi/gen"
	"github.com/teraflock/flockd/internal/quietexec"
	"github.com/teraflock/flockd/internal/runtime/llamacpp"
	"github.com/teraflock/flockd/internal/svc"
)

var version = "dev"

var (
	flagAPI     string
	flagDataDir string
	flagToken   string
)

// Brand palette v1 (website/docs/brand.md): gold for the brand voice,
// orange (never gold) for warnings. Hex degrades to ANSI where needed.
var (
	styleTitle = lipgloss.NewStyle().Foreground(lipgloss.Color("#f5b60d")).Bold(true)
	styleOK    = lipgloss.NewStyle().Foreground(lipgloss.Color("#34d399"))
	styleWarn  = lipgloss.NewStyle().Foreground(lipgloss.Color("#fb923c"))
	styleDim   = lipgloss.NewStyle().Foreground(lipgloss.Color("#8b95a9"))
)

func main() {
	root := &cobra.Command{
		Use:           "tera",
		Short:         "Teraflock node CLI — earn credits serving open-weight LLM inference on idle hardware",
		SilenceUsage:  true,
		SilenceErrors: true,
	}
	root.PersistentFlags().StringVar(&flagAPI, "api", "http://127.0.0.1:7777", "daemon local API base URL")
	root.PersistentFlags().StringVar(&flagDataDir, "data-dir", "", "daemon data directory (for the auth token)")
	root.PersistentFlags().StringVar(&flagToken, "token", "", "local API bearer token (default: $TERA_TOKEN, else <data-dir>/local_api_token)")

	root.AddCommand(
		cmdUp(), cmdDown(), cmdStatus(), cmdLogin(), cmdUnenroll(), cmdModels(), cmdLimits(),
		cmdEarnings(), cmdRedeem(), cmdDashboard(), cmdLogs(), cmdTop(), cmdChat(), cmdMCP(), cmdToken(), cmdVersion(), cmdUninstall(),
		cmdDoctor(),
	)

	if err := root.Execute(); err != nil {
		// `tera doctor` already printed its report; a failed check only
		// sets the exit status.
		if errors.Is(err, errDoctorFailed) {
			os.Exit(1)
		}
		fmt.Fprintln(os.Stderr, styleWarn.Render("error:"), err)
		// The client knows the fix for the errors it produces (daemon
		// down, governor holding back, model not installed): say it.
		if r := client.Remedy(err); r != "" && !strings.Contains(err.Error(), r) {
			fmt.Fprintln(os.Stderr, styleDim.Render("  "+r))
		}
		var down *client.UnreachableError
		if errors.As(err, &down) {
			fmt.Fprintln(os.Stderr, styleDim.Render("  `tera doctor` checks why the node is not running"))
		}
		os.Exit(1)
	}
}

// findFlockd locates the daemon binary (next to tera, then PATH).
func findFlockd() (string, error) {
	self, err := os.Executable()
	if err == nil {
		cand := filepath.Join(filepath.Dir(self), "flockd"+exeSuffix())
		if _, err := os.Stat(cand); err == nil {
			return cand, nil
		}
	}
	return exec.LookPath("flockd")
}

// exeSuffix is the binary suffix for a sibling lookup (LookPath handles
// PATHEXT on its own).
func exeSuffix() string {
	if runtime.GOOS == "windows" {
		return ".exe"
	}
	return ""
}

// daemonStartWait bounds how long `tera up` waits for the local API. The
// API opens after the default model has loaded, so this must cover a real
// load: the laptop's 3B at a 262k-token context takes ~13 s on Metal.
const daemonStartWait = 60 * time.Second

func cmdUp() *cobra.Command {
	var standalone bool
	var defaultModel string
	c := &cobra.Command{
		Use:   "up",
		Short: "Install and start the flockd service (launchd / systemd --user / Windows logon task)",
		RunE: func(cmd *cobra.Command, _ []string) error {
			bin, err := findFlockd()
			if err != nil {
				return fmt.Errorf("flockd binary not found (install it next to tera or on PATH): %w", err)
			}
			daemonArgs := []string{}
			if standalone {
				daemonArgs = append(daemonArgs, "--standalone")
			}
			if defaultModel != "" {
				daemonArgs = append(daemonArgs, "--default-model", defaultModel)
			}
			logPath := filepath.Join(dataDir(), "flockd.log")
			ctx := cmd.Context()
			// Refuse to install a service that will crash-loop: fetch the
			// pinned runtime manifest and confirm a build exists for this
			// box. Skipped for the mock runtime (no artifacts needed).
			if err := preflightRuntime(ctx); err != nil {
				return err
			}
			m := svc.NewManager()
			opts := svc.Options{
				LogPath: logPath,
				// Platform notes from the installer (Linux lingering): shown
				// after the success line so they read as footnotes, not
				// failures.
				Warn: func(msg string) { fmt.Println(styleWarn.Render("!"), msg) },
				Info: func(msg string) { fmt.Println(styleDim.Render("  " + msg)) },
			}
			if err := m.Install(ctx, bin, daemonArgs, opts); err != nil {
				return err
			}
			if err := m.Start(ctx); err != nil {
				return err
			}
			// The service manager returns as soon as the process exec'd —
			// a daemon that dies during boot (missing runtime, bad config)
			// looks identical to a healthy start. Poll the local API until
			// it answers, so `tera up` fails loudly instead of leaving a
			// crash-looping unit behind.
			waitCtx, cancel := context.WithTimeout(ctx, daemonStartWait)
			defer cancel()
			if err := waitForDaemon(waitCtx, flagAPI); err != nil {
				// Not answering yet is not the same as dead. The local API
				// opens once the default model is loaded, and a big model or
				// a large context plan (flockd#46) can take longer than we
				// wait; a boot failure, by contrast, logs an error and
				// launchd/systemd restart it. A loaded unit whose log shows
				// no error gets the benefit of the doubt.
				tail := tailFlockdLogs(ctx, logPath)
				st, _ := m.Status(ctx)
				if st == svc.StatusRunning && !logLooksBroken(tail) {
					fmt.Println(styleWarn.Render("…"), "flockd started but is not answering yet on", flagAPI, "(still loading its model)")
					fmt.Println(styleDim.Render("  check it in a moment with `tera status`, or follow along with `tera logs -f`"))
					return nil
				}
				fmt.Println(styleWarn.Render("✗"), "flockd installed but not responding on", flagAPI)
				if tail != "" {
					fmt.Println(styleDim.Render("  last log lines:"))
					for _, line := range strings.Split(strings.TrimRight(tail, "\n"), "\n") {
						fmt.Println(styleDim.Render("    " + line))
					}
				}
				fmt.Println(styleDim.Render("  `tera doctor` checks the install, the service and the runtime one by one"))
				return fmt.Errorf("daemon did not come up within %s (try `tera down` to stop the restart loop): %w", daemonStartWait, err)
			}
			fmt.Println(styleOK.Render("✓"), "flockd service installed and started")
			fmt.Println(styleDim.Render("  check it with `tera status` or `tera dashboard`"))
			return nil
		},
	}
	c.Flags().BoolVar(&standalone, "standalone", false, "run the daemon with the in-process fake coordinator")
	c.Flags().StringVar(&defaultModel, "default-model", "", "model the daemon loads at startup (\"none\" = nothing: serve what the mesh places or you pick later; default: the daemon's models.default)")
	return c
}

// preflightRuntime refuses to install a service unit that would crash-loop
// because no llama-server build exists for this OS/arch/accel in the pinned
// catalog. Cheap: one JSON fetch + a pure pick(). Skipped for the mock
// runtime and when a local llama_server_path is already configured.
func preflightRuntime(ctx context.Context) error {
	cfg, err := config.Load("")
	if err != nil {
		return fmt.Errorf("preflight: load config: %w", err)
	}
	if cfg.Runtime.Kind != "llamacpp" {
		return nil
	}
	preCtx, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()
	hw, err := hardware.Detect(preCtx, cfg.DataDir)
	if err != nil {
		return fmt.Errorf("preflight: hardware detect: %w", err)
	}
	f, err := runtimeFetcher(cfg)
	if err != nil {
		return fmt.Errorf("preflight: %w", err)
	}
	if err := f.Preflight(preCtx, hardware.AccelPreference(hw)...); err != nil {
		return fmt.Errorf("%w\n\n"+
			"Options:\n"+
			"  · set runtime.kind = \"mock\" in ~/.teraflock/config.toml for a\n"+
			"    quick smoke test (deterministic tokens, no artifacts needed)\n"+
			"  · set runtime.llama_server_path to a locally built llama-server\n"+
			"  · set runtime.require_signature = false to run unsigned runtime\n"+
			"    builds (not recommended)\n"+
			"  · wait for a matching build to publish in the runtime catalog", err)
	}
	return nil
}

// runtimeFetcher builds the llama-server fetcher from the configuration,
// the way the daemon does: `tera up` preflights with it and `tera doctor`
// resolves the build with it, so both judge the manifest by one rule.
func runtimeFetcher(cfg config.Config) (*llamacpp.Fetcher, error) {
	signingKey, err := cfg.Runtime.ArtifactSigningKeyPEM()
	if err != nil {
		return nil, err
	}
	return &llamacpp.Fetcher{
		ManifestURL:      cfg.Runtime.ArtifactManifestURL,
		BinaryPath:       cfg.Runtime.LlamaServerPath,
		CacheDir:         filepath.Join(cfg.DataDir, "runtimes"),
		SigningKeyPEM:    signingKey,
		RequireSignature: cfg.Runtime.RequireSignature,
	}, nil
}

// waitForDaemon polls the local API until it answers or ctx expires. Any
// HTTP response counts as "up" — 401 from the auth wall is fine, we only
// need to know the listener is bound. The daemon binds the port as the very
// last step of boot, so a successful probe proves it got past hardware
// detection, model load, and runtime fetch.
func waitForDaemon(ctx context.Context, base string) error {
	url := strings.TrimSuffix(base, "/") + "/api/v1/status"
	client := &http.Client{Timeout: 500 * time.Millisecond}
	ticker := time.NewTicker(200 * time.Millisecond)
	defer ticker.Stop()
	var lastErr error
	for {
		req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
		if err != nil {
			return err
		}
		resp, err := client.Do(req)
		if err == nil {
			_ = resp.Body.Close()
			return nil
		}
		lastErr = err
		select {
		case <-ctx.Done():
			return lastErr
		case <-ticker.C:
		}
	}
}

// tailFlockdLogs returns the last ~20 lines of daemon output for the
// current platform: journalctl on Linux, the LogPath the service was
// pointed at on macOS (launchd StandardOutPath) and Windows (the logon
// task passes it as flockd --log-file). Best-effort — an empty return
// means "we couldn't get anything," not an error to surface to the user.
// logLooksBroken reports whether the daemon's recent log lines show a boot
// failure: an ERROR record, or the "flockd: <err>" line main prints on
// stderr before exiting (stderr goes to the same file).
func logLooksBroken(tail string) bool {
	for _, line := range strings.Split(tail, "\n") {
		if strings.HasPrefix(line, "flockd: ") || strings.Contains(line, "level=ERROR") {
			return true
		}
	}
	return false
}

func tailFlockdLogs(ctx context.Context, logPath string) string {
	if runtime.GOOS == "linux" {
		out, err := quietexec.CommandContext(ctx,
			"journalctl", "--user", "-u", "flockd", "-n", "20", "--no-pager", "--output=cat",
		).Output()
		if err == nil {
			return string(out)
		}
	}
	// launchd (macOS) and any fallback path: read the log file the service
	// was pointed at. Read the whole file — startup crash logs are small.
	if logPath == "" {
		return ""
	}
	raw, err := os.ReadFile(logPath)
	if err != nil {
		return ""
	}
	lines := strings.Split(strings.TrimRight(string(raw), "\n"), "\n")
	if len(lines) > 20 {
		lines = lines[len(lines)-20:]
	}
	return strings.Join(lines, "\n")
}

func cmdDown() *cobra.Command {
	return &cobra.Command{
		Use:   "down",
		Short: "Stop the flockd service",
		RunE: func(cmd *cobra.Command, _ []string) error {
			if err := svc.NewManager().Stop(cmd.Context()); err != nil {
				return err
			}
			fmt.Println(styleOK.Render("✓"), "flockd stopped")
			return nil
		},
	}
}

func cmdStatus() *cobra.Command {
	return &cobra.Command{
		Use:   "status",
		Short: "Show node status",
		RunE: func(cmd *cobra.Command, _ []string) error {
			c, err := newClient()
			if err != nil {
				return err
			}
			st, err := c.Status(cmd.Context())
			if err != nil {
				return err
			}
			stateStyle := styleWarn
			if st.State == "serving" {
				stateStyle = styleOK
			}
			fmt.Println(styleTitle.Render("/// Teraflock node"), styleDim.Render(st.NodeId))
			fmt.Printf("  state      %s\n", stateStyle.Render(stateLabel(st.State)))
			fmt.Printf("  version    %s%s\n", st.Version, map[bool]string{true: " (standalone)", false: ""}[st.Standalone])
			fmt.Printf("  uptime     %s\n", (time.Duration(st.UptimeSeconds) * time.Second).String())
			fmt.Printf("  model      %s (%d loaded)\n", st.DefaultModel, st.ModelsLoaded)
			fmt.Printf("  tok/s(1m)  %.1f   in-flight %d   total reqs %d\n",
				st.Stats.TokensPerSec1m, st.Inflight, st.Stats.TotalRequests)
			// What it is doing right now, per model (`tera top` for the
			// live view with every request).
			fmt.Printf("  now        %s\n", nowLine(st.Activity))
			if st.Hardware != nil {
				gpus := make([]string, 0, len(st.Hardware.Gpus))
				for _, g := range st.Hardware.Gpus {
					gpus = append(gpus, fmt.Sprintf("%s (%s, %dGB)", g.Model, g.Accel, g.VramMb/1024))
				}
				fmt.Printf("  hardware   %s/%s · %s · %dGB RAM\n             %s\n",
					st.Hardware.Os, st.Hardware.Arch, st.Hardware.CpuModel,
					st.Hardware.RamMb/1024, strings.Join(gpus, ", "))
			}
			if st.RuntimeAccel != nil && *st.RuntimeAccel != "" {
				fmt.Printf("  runtime    llama-server %s build\n", *st.RuntimeAccel)
			}
			power := "AC power"
			if st.OnBattery {
				power = styleWarn.Render("on battery")
			}
			fmt.Printf("  power      %s\n", power)
			if st.Memory.BudgetMb > 0 || st.Memory.UsedMb > 0 {
				fmt.Printf("  memory     %.1fGB of %.1fGB budget used by models (%.0fGB total)\n",
					float64(st.Memory.UsedMb)/1024, float64(st.Memory.BudgetMb)/1024, float64(st.Memory.TotalMb)/1024)
			}
			if st.Disk.Dir != "" {
				budget := "unlimited"
				if st.Disk.BudgetBytes > 0 {
					budget = gb(st.Disk.BudgetBytes) + " budget"
				}
				partial := ""
				if st.Disk.PartialBytes > 0 {
					partial = fmt.Sprintf(" · %s partial", gb(st.Disk.PartialBytes))
				}
				fmt.Printf("  disk       %s models · %s · %s free%s\n             %s\n",
					gb(st.Disk.ModelsBytes), budget, gb(st.Disk.FreeBytes), partial, styleDim.Render(st.Disk.Dir))
			}
			if line := certLine(&st, time.Now()); line != "" {
				fmt.Printf("  mesh cert  %s\n", styleWarn.Render(line))
			}
			if line := updateLine(st.Update); line != "" {
				fmt.Printf("  update     %s\n", styleWarn.Render(line))
			}
			return nil
		},
	}
}

func cmdLogin() *cobra.Command {
	var loginURL, claimCode, verifier string
	var force bool
	c := &cobra.Command{
		Use:   "login",
		Short: "Connect this node to your Teraflock account",
		Long: `Connect this node to your Teraflock account.

With no flags, tera login opens the console (` + consoleConnectURL + `)
in your browser; sign in, press "Connect this computer", and the node
joins the mesh. Over SSH or in a script it asks you to paste a claim code
from that page instead.

  tera login --claim-code <code>     use a code you already have (no prompt)
  tera login --url '<invite link>'   open an invite link and receive the code
                                     through the browser (same machine only)`,
		RunE: func(cmd *cobra.Command, _ []string) error {
			alreadyEnrolled := enroll.Enrolled(dataDir())
			// A bare re-run of `tera login` on an already-enrolled node used
			// to blindly replay the whole claim flow, which the coordinator
			// then rejects (an "expired" link, from its point of view) —
			// dead end for someone who just wants to confirm they're still
			// connected. Show what's already here instead, unless the
			// operator explicitly asks to re-claim.
			if alreadyEnrolled && !force {
				if creds, err := enroll.LoadCredentials(dataDir()); err == nil {
					fmt.Println(styleOK.Render("✓"), "this node is already enrolled")
					fmt.Printf("  node id       %s\n", creds.NodeID)
					fmt.Printf("  cert expires  %s\n", creds.CertExpiresAt.Local().Format(time.RFC3339))
					fmt.Println(styleDim.Render("  run `tera login --force` to re-claim this node (e.g. under a different account)"))
					return nil
				}
			}
			// --claim-code skips the browser entirely: headless boxes, SSH
			// sessions, and dev meshes have no browser to hand off to.
			//
			// Without it, and without an explicit --url, the code comes from
			// the console's connect page by paste (login_connect.go): the
			// default login URL is the invite page, which answers only a
			// link that carries an invite token, so opening it bare was a
			// dead end.
			if claimCode == "" && !cmd.Flags().Changed("url") {
				in := cmd.InOrStdin()
				// At a terminal on this machine, sign in through the
				// browser: no code to copy. Over SSH, or piped, the
				// browser that signs in cannot reach this machine's
				// loopback, so the code comes back by paste instead.
				if stdinIsTerminal(in) && !remoteSession(os.Getenv) {
					done, err := browserLogin(cmd.Context(), cmd.OutOrStdout())
					if err != nil {
						return err
					}
					if done.enrolled {
						return nil
					}
					claimCode, verifier = done.claimCode, done.verifier
				}
			}
			if claimCode == "" && !cmd.Flags().Changed("url") {
				in := cmd.InOrStdin()
				open := browser.Open
				if !stdinIsTerminal(in) || remoteSession(os.Getenv) {
					open = nil // scripted, piped or remote: print the address, open nothing
				}
				code, err := promptClaimCode(in, cmd.OutOrStdout(), open)
				if err != nil {
					return err
				}
				claimCode = code
			}
			if claimCode == "" {
				if strings.TrimSpace(loginURL) == "" {
					return fmt.Errorf("--url needs the invite link, e.g. `tera login --url 'https://teraflock.ai/claim?token=…'`")
				}
				flow := &enroll.LoginFlow{
					LoginURL: loginURL,
					OnURL: func(url string) {
						// Fires before the browser opens and before Run
						// blocks on the callback, so it's here to copy into
						// another (e.g. SSH) session right away — not just
						// after the whole flow finishes or times out.
						fmt.Println(styleDim.Render("Login URL (visit if the browser didn't open, or from another session):\n  " + url))
					},
				}
				ctx, cancel := context.WithTimeout(cmd.Context(), 5*time.Minute)
				defer cancel()
				fmt.Println("Opening browser to claim this node…")
				res, _, err := flow.Run(ctx)
				if err != nil {
					return err
				}
				claimCode, verifier = res.ClaimCode, res.Verifier
			}
			// Re-enrolling a node that already has credentials, with a code
			// that carries no PKCE verifier (only possible via
			// --claim-code — the browser flow always binds one): the
			// running daemon's local API can swap credentials live, no
			// restart. It is the *only* path that works while old
			// credentials exist — flockd's own startup path refuses to
			// re-enroll over them (internal/localapi/enroll.go:30-32).
			if alreadyEnrolled && verifier == "" {
				if cl, err := newClient(); err == nil {
					resp, err := cl.Enroll(cmd.Context(), claimCode)
					if err != nil {
						return fmt.Errorf("re-enroll: %w", err)
					}
					fmt.Println(styleOK.Render("✓"), "re-enrolled — node id", resp.NodeId)
					return nil
				}
				// Daemon not reachable: fall through to the file-based path
				// below, which needs the stale credentials cleared first.
			}
			if alreadyEnrolled {
				// The file-based path below only gets read by flockd's
				// startup enrollment when the node is *not* already
				// enrolled (see the comment above) — clear the stale
				// credentials so a restart actually picks up the new code
				// instead of silently keeping the old identity.
				if err := enroll.RemoveCredentials(dataDir()); err != nil {
					return err
				}
			}
			// The daemon consumes these on its next start (`tera`/`flockd` are
			// separate processes, so the data dir is the handoff). The
			// verifier is what makes a browser-flow code redeemable by this
			// machine only; --claim-code writes none (and clears a stale one).
			if err := enroll.SaveClaimCode(dataDir(), claimCode); err != nil {
				return err
			}
			if err := enroll.SaveClaimVerifier(dataDir(), verifier); err != nil {
				return err
			}
			fmt.Println(styleOK.Render("✓"), "claim code stored")
			// When the service is already installed and running, finish the
			// job: enrollment happens on daemon start, so restart it now
			// instead of telling the operator to.
			m := svc.NewManager()
			if st, err := m.Status(cmd.Context()); err == nil && st == svc.StatusRunning {
				fmt.Println("  restarting flockd to complete enrollment…")
				if err := m.Stop(cmd.Context()); err != nil {
					return fmt.Errorf("stop service: %w (run `tera down && tera up` manually)", err)
				}
				if err := m.Start(cmd.Context()); err != nil {
					return fmt.Errorf("start service: %w (run `tera up` manually)", err)
				}
				fmt.Println(styleOK.Render("✓"), "daemon restarted — check `tera status` in a moment")
				return nil
			}
			fmt.Println(styleDim.Render("  run `tera up` to start the daemon and complete enrollment"))
			return nil
		},
	}
	c.Flags().StringVar(&loginURL, "url", "", "invite link to open; the code comes back through the browser")
	c.Flags().StringVar(&claimCode, "claim-code", "", "enroll with this claim code, without a prompt or a browser")
	c.Flags().BoolVar(&force, "force", false, "re-run the claim flow even if this node is already enrolled")
	return c
}

func cmdUnenroll() *cobra.Command {
	return &cobra.Command{
		Use:   "unenroll",
		Short: "Remove this node's enrollment (keeps device identity, models, and config)",
		RunE: func(cmd *cobra.Command, _ []string) error {
			if !enroll.Enrolled(dataDir()) {
				fmt.Println(styleDim.Render("this node is not enrolled — nothing to do"))
				return nil
			}
			if err := enroll.RemoveCredentials(dataDir()); err != nil {
				return err
			}
			fmt.Println(styleOK.Render("✓"), "enrollment removed — device identity, models, and config are kept")
			// The running daemon still holds the old credentials and tunnel
			// in memory; there's no live "drop enrollment" API (only live
			// re-enroll — internal/localapi/enroll.go:30-32), so a restart
			// is what actually takes it off the mesh.
			m := svc.NewManager()
			if st, err := m.Status(cmd.Context()); err == nil && st == svc.StatusRunning {
				fmt.Println("  restarting flockd so it drops the old enrollment…")
				if err := m.Stop(cmd.Context()); err != nil {
					return fmt.Errorf("stop service: %w (run `tera down` manually)", err)
				}
				if err := m.Start(cmd.Context()); err != nil {
					return fmt.Errorf("start service: %w (run `tera up` manually)", err)
				}
				fmt.Println(styleOK.Render("✓"), "daemon restarted — run `tera login` to claim this node again")
				return nil
			}
			fmt.Println(styleDim.Render("  run `tera login` to claim this node again"))
			return nil
		},
	}
}

func cmdModels() *cobra.Command {
	c := &cobra.Command{Use: "models", Short: "Manage local models"}
	c.AddCommand(
		&cobra.Command{
			Use:   "list",
			Short: "List cached/loaded models",
			RunE: func(cmd *cobra.Command, _ []string) error {
				cl, err := newClient()
				if err != nil {
					return err
				}
				mr, err := cl.Models(cmd.Context())
				if err != nil {
					return err
				}
				if len(mr.Models) == 0 {
					fmt.Println(styleDim.Render("no models cached"))
					return nil
				}
				fmt.Println(modelsHeader())
				for _, m := range mr.Models {
					fmt.Println(modelRowLine(m))
				}
				return nil
			},
		},
		&cobra.Command{
			Use:   "pin <model-id>",
			Short: "Pin a model (exempt from LRU eviction)",
			Args:  cobra.ExactArgs(1),
			RunE: func(cmd *cobra.Command, args []string) error {
				cl, err := newClient()
				if err != nil {
					return err
				}
				if err := cl.PinModel(cmd.Context(), args[0], true); err != nil {
					return err
				}
				fmt.Println(styleOK.Render("✓"), "pinned", args[0])
				return nil
			},
		},
		cmdModelsPull(), cmdModelsLoad(), cmdModelsUnload(), cmdModelsDefault(),
		&cobra.Command{
			Use:   "rm <model-id>",
			Short: "Remove a model from the local cache",
			Args:  cobra.ExactArgs(1),
			RunE: func(cmd *cobra.Command, args []string) error {
				cl, err := newClient()
				if err != nil {
					return err
				}
				if err := cl.DeleteModel(cmd.Context(), args[0]); err != nil {
					return err
				}
				fmt.Println(styleOK.Render("✓"), "removed", args[0])
				return nil
			},
		},
	)
	return c
}

func cmdLimits() *cobra.Command {
	var (
		policy     string
		battery    bool
		maxTemp    float64
		schedule   []string
		maxDisk    int64
		maxRAM     int64
		retention  int
		idleUnload int
		setAny     bool
		maxConc    int
		maxCtx     int
	)
	c := &cobra.Command{
		Use:   "limits",
		Short: "Show or set resource-governance limits",
		RunE: func(cmd *cobra.Command, _ []string) error {
			cl, err := newClient()
			if err != nil {
				return err
			}
			lim, err := cl.Limits(cmd.Context())
			if err != nil {
				return err
			}
			setAny = cmd.Flags().Changed("serve") || cmd.Flags().Changed("serve-on-battery") ||
				cmd.Flags().Changed("max-temp") || cmd.Flags().Changed("schedule") ||
				cmd.Flags().Changed("max-disk-mb") || cmd.Flags().Changed("max-ram-mb") ||
				cmd.Flags().Changed("retention-days") || cmd.Flags().Changed("idle-unload") ||
				cmd.Flags().Changed("max-concurrent") || cmd.Flags().Changed("max-context")
			// PUT only what changes: the daemon keeps every omitted
			// optional field, and a field that is sent moves into
			// limits.toml, where it overrides config.toml from then on.
			lim.Settings = nil
			lim.MaxConcurrent, lim.MaxContext, lim.MinContext, lim.ContextLength = nil, nil, nil, nil
			lim.MaxVramPercent, lim.Exclude, lim.DefaultModel, lim.RequireAuthV1, lim.LogLevel = nil, nil, nil, nil, nil
			if setAny {
				if cmd.Flags().Changed("max-concurrent") {
					lim.MaxConcurrent = &maxConc
				}
				if cmd.Flags().Changed("max-context") {
					lim.MaxContext = &maxCtx
				}
				if cmd.Flags().Changed("max-disk-mb") {
					lim.MaxDiskMb = &maxDisk
				}
				if cmd.Flags().Changed("max-ram-mb") {
					lim.MaxRamMb = &maxRAM
				}
				if cmd.Flags().Changed("retention-days") {
					lim.RetentionDays = &retention
				}
				if cmd.Flags().Changed("idle-unload") {
					lim.IdleUnloadSeconds = &idleUnload
				}
				if cmd.Flags().Changed("serve") {
					lim.ServePolicy = policy
				}
				if cmd.Flags().Changed("serve-on-battery") {
					lim.ServeOnBattery = battery
				}
				if cmd.Flags().Changed("max-temp") {
					lim.MaxTempCelsius = maxTemp
				}
				if cmd.Flags().Changed("schedule") {
					lim.Schedule = schedule
				}
				if lim, err = cl.UpdateLimits(cmd.Context(), lim); err != nil {
					return err
				}
				fmt.Println(styleOK.Render("✓"), "limits updated")
			}
			fmt.Printf("  serve policy       %s\n", lim.ServePolicy)
			fmt.Printf("  idle after         %ds\n", lim.IdleAfterSeconds)
			fmt.Printf("  yield grace        %ds\n", lim.YieldGraceSeconds)
			fmt.Printf("  serve on battery   %v\n", lim.ServeOnBattery)
			fmt.Printf("  max temp           %.0f°C\n", lim.MaxTempCelsius)
			fmt.Printf("  schedule           %s\n", strings.Join(lim.Schedule, ", "))
			if lim.MeshManaged != nil {
				fmt.Printf("  mesh managed       %v\n", *lim.MeshManaged)
			}
			if lim.MaxDiskMb != nil {
				fmt.Printf("  max disk           %d MB (0 = unlimited)\n", *lim.MaxDiskMb)
			}
			if lim.RetentionDays != nil {
				fmt.Printf("  retention          %d days (0 = never)\n", *lim.RetentionDays)
			}
			if lim.MaxRamMb != nil {
				fmt.Printf("  max ram            %d MB (0 = auto)\n", *lim.MaxRamMb)
			}
			if lim.IdleUnloadSeconds != nil {
				fmt.Printf("  idle unload        %ds (0 = never)\n", *lim.IdleUnloadSeconds)
			}
			// The rest (flockd#55), from the daemon's own metadata: value,
			// what the daemon is really running with, how a change applies.
			if lim.Settings != nil {
				shown := map[string]bool{"serve_policy": true, "idle_after_seconds": true, "yield_grace_seconds": true,
					"serve_on_battery": true, "max_temp_celsius": true, "schedule": true, "mesh_managed": true,
					"max_disk_mb": true, "retention_days": true, "max_ram_mb": true, "idle_unload_seconds": true}
				for _, m := range *lim.Settings {
					if shown[m.Key] {
						continue
					}
					line := fmt.Sprintf("  %-18s %v", strings.ReplaceAll(m.Key, "_", " "), m.Configured)
					var notes []string
					if m.ZeroMeans != nil {
						notes = append(notes, "0 = "+*m.ZeroMeans)
					}
					if m.PendingRestart {
						notes = append(notes, fmt.Sprintf("running with %v until the daemon restarts", m.Effective))
					} else if m.Effective != nil {
						notes = append(notes, fmt.Sprintf("now %v", m.Effective))
					}
					if len(notes) > 0 {
						line += " " + styleDim.Render("("+strings.Join(notes, "; ")+")")
					}
					fmt.Println(line)
				}
			}
			return nil
		},
	}
	c.Flags().StringVar(&policy, "serve", "", "serve policy: always|idle-only|scheduled")
	c.Flags().Int64Var(&maxDisk, "max-disk-mb", 0, "model store budget in MB (0 = unlimited)")
	c.Flags().Int64Var(&maxRAM, "max-ram-mb", 0, "memory budget for loaded models in MB (0 = auto)")
	c.Flags().IntVar(&retention, "retention-days", 0, "evict unpinned models unused for N days (0 = never)")
	c.Flags().IntVar(&idleUnload, "idle-unload", 0, "unload idle models after N seconds (0 = never)")
	c.Flags().IntVar(&maxConc, "max-concurrent", 0, "most concurrent requests (slots) per model (0 = auto); idle models are restarted to apply it")
	c.Flags().IntVar(&maxCtx, "max-context", 0, "largest context per request in tokens (0 = the model's window); applied like --max-concurrent")
	c.Flags().BoolVar(&battery, "serve-on-battery", false, "allow serving on battery")
	c.Flags().Float64Var(&maxTemp, "max-temp", 90, "thermal pause threshold °C (0 disables)")
	c.Flags().StringSliceVar(&schedule, "schedule", nil, "serving windows, e.g. 22:00-08:00")
	return c
}

func cmdEarnings() *cobra.Command {
	return &cobra.Command{
		Use:   "earnings",
		Short: "Show credits earned",
		RunE: func(cmd *cobra.Command, _ []string) error {
			cl, err := newClient()
			if err != nil {
				return err
			}
			e, err := cl.Earnings(cmd.Context())
			if err != nil {
				return err
			}
			fmt.Println(styleTitle.Render("Earnings"))
			if e.Source == gen.Ledger {
				// Ledger-backed: the operator account's position, in the
				// coordinator's credits at its own peg.
				perUSD := float64(deref(e.CreditsPerUsd))
				if perUSD <= 0 {
					perUSD = 1e6
				}
				fmt.Printf("  source           ledger (your account, all nodes)\n")
				fmt.Printf("  settled          %d credits  $%.4f  (vested, redeemable)\n", deref(e.SettledCredits), float64(deref(e.SettledCredits))/perUSD)
				fmt.Printf("  pending          %d credits  $%.4f  (in escrow)\n", deref(e.PendingCredits), float64(deref(e.PendingCredits))/perUSD)
				fmt.Printf("  earned today     %d credits  $%.4f\n", deref(e.EarnedTodayCredits), float64(deref(e.EarnedTodayCredits))/perUSD)
				fmt.Printf("  earned 7 days    %d credits  $%.4f  (est $%.4f/day)\n", deref(e.Earned7dCredits), float64(deref(e.Earned7dCredits))/perUSD, e.EstUsdPerDay)
				fmt.Printf("  lifetime payout  %d credits  $%.4f\n", deref(e.LifetimePayoutCredits), float64(deref(e.LifetimePayoutCredits))/perUSD)
				if e.NextVestAt != nil {
					fmt.Printf("  next vest        %s\n", e.NextVestAt.Local().Format(time.RFC1123))
				}
				fmt.Printf("  lifetime tokens  %d  (this node)\n", e.LifetimeTokens)
				if e.AsOf != nil {
					fmt.Println(styleDim.Render("  as of " + e.AsOf.Local().Format(time.RFC1123)))
				}
			} else {
				fmt.Printf("  source           estimated\n")
				fmt.Printf("  credits          %.6f\n", e.EarnedCredits)
				fmt.Printf("  est USD          $%.6f\n", e.EstUsd)
				fmt.Printf("  est USD/day      $%.4f\n", e.EstUsdPerDay)
				fmt.Printf("  lifetime tokens  %d\n", e.LifetimeTokens)
			}
			if e.Note != "" {
				fmt.Println(styleDim.Render("  note: " + e.Note))
			}
			return nil
		},
	}
}

// deref reads an optional int64 field as 0 when absent.
func deref(p *int64) int64 {
	if p == nil {
		return 0
	}
	return *p
}

// defaultRedeemURL is the customer console's redeem page (app.teraflock.com,
// plan 12). The page carries the current truth about payouts — the CLI only
// says where to go, so it never advertises a minimum or a rail that does
// not exist yet (flockd#32).
const defaultRedeemURL = "https://app.teraflock.com/redeem"

func cmdRedeem() *cobra.Command {
	var redeemURL string
	c := &cobra.Command{
		Use:   "redeem",
		Short: "Redeem earned credits (opens the console's redeem page)",
		RunE: func(cmd *cobra.Command, _ []string) error {
			fmt.Fprintln(cmd.OutOrStdout(), "Redeem earned credits at", redeemURL)
			openOrPrint(cmd, redeemURL)
			return nil
		},
	}
	c.Flags().StringVar(&redeemURL, "url", defaultRedeemURL, "redeem page URL")
	return c
}

// openOrPrint opens url in the browser; when that fails (headless box, SSH
// session, no launcher) it says so and prints the URL to open by hand
// instead of silently doing nothing.
func openOrPrint(cmd *cobra.Command, url string) {
	if err := browser.Open(url); err != nil {
		fmt.Fprintln(cmd.OutOrStdout(), styleWarn.Render("could not open a browser:"), err)
		fmt.Fprintln(cmd.OutOrStdout(), styleDim.Render("  open "+url+" manually"))
	}
}

// cmdToken prints the local API bearer token. The web dashboard needs it
// pasted in, and every 401 from the CLI points here.
func cmdToken() *cobra.Command {
	return &cobra.Command{
		Use:   "token",
		Short: "Print the local API bearer token (for the web dashboard)",
		RunE: func(_ *cobra.Command, _ []string) error {
			dir := dataDir()
			path := filepath.Join(dir, client.TokenFile)
			raw, err := os.ReadFile(path)
			if err != nil {
				return fmt.Errorf("no token at %s — is this the data dir flockd uses? "+
					"Override with --data-dir or FLOCKD_DATA_DIR", path)
			}
			// Bare token on stdout so `tera token | pbcopy` works; the hint
			// goes to stderr so it never pollutes a pipe.
			fmt.Fprintln(os.Stderr, styleDim.Render("token from "+path+" — paste into http://127.0.0.1:7777"))
			fmt.Println(strings.TrimSpace(string(raw)))
			return nil
		},
	}
}

func cmdVersion() *cobra.Command {
	return &cobra.Command{
		Use:   "version",
		Short: "Print version",
		Run: func(_ *cobra.Command, _ []string) {
			fmt.Println("tera", version)
		},
	}
}

// uninstallScriptCmd removes everything Teraflock installs — binaries,
// service, desktop app, data — however it got there (teraflock/website
// web/static/uninstall.sh).
const uninstallScriptCmd = "curl -fsSL https://teraflock.ai/uninstall.sh | sh"

func cmdUninstall() *cobra.Command {
	var purge bool
	c := &cobra.Command{
		Use:   "uninstall",
		Short: "Stop and remove the flockd service (for everything, run: " + uninstallScriptCmd + ")",
		RunE: func(cmd *cobra.Command, _ []string) error {
			if err := svc.NewManager().Uninstall(cmd.Context()); err != nil {
				return err
			}
			fmt.Println(styleOK.Render("✓"), "flockd service removed")
			if purge {
				dd := dataDir()
				if err := os.RemoveAll(dd); err != nil {
					return fmt.Errorf("purge %s: %w", dd, err)
				}
				fmt.Println(styleOK.Render("✓"), "data directory removed:", dd)
			} else {
				fmt.Println(styleDim.Render("  models, keys and config kept in " + dataDir() + " (use --purge to delete)"))
			}
			// The service is all this removes: the binaries (however they
			// were installed) and the desktop app stay, and so does the
			// machine's place on the operator's account.
			fmt.Println(styleDim.Render("  flockd and tera are still installed; to remove everything Teraflock put on this machine:"))
			fmt.Println(styleDim.Render("    " + uninstallScriptCmd))
			fmt.Println(styleDim.Render("  this machine stays on your account until you unlink it on its page under My Nodes (app.teraflock.com/nodes)"))
			return nil
		},
	}
	c.Flags().BoolVar(&purge, "purge", false, "also delete the data directory (models, node key, token)")
	return c
}
