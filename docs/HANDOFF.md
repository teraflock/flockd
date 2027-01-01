# HANDOFF — implemented vs stubbed vs TODO

Status as of v0.5.0 — the hosted mesh is live and the daemon's defaults
enroll against it. `make build && make test` are green; `scripts/smoke.sh`
proves the end-to-end standalone path.

## Fully implemented and tested

- **Config** (`internal/config`): koanf defaults ← TOML ← `FLOCKD_*` env;
  validation; every knob documented in `docs/config.md`.
- **Runtime interface** (`internal/runtime`): exactly SPEC §A1.3.
  - **mock runtime**: deterministic by seed, configurable tok/s,
    embeddings, cancellation; used by tests, fakecoord path and
    `--standalone --runtime=mock`.
  - **llamacpp adapter**: artifact manifest fetch + SHA256-verified
    download of a pinned `llama-server`; supervisor with health-gating and
    crash-restart w/ backoff (tested via re-exec helper process); ephemeral
    loopback port; OpenAI-HTTP/SSE translation (tested against a fake
    llama-server). *Not yet run against a real llama-server binary in CI.
    The pinned artifact manifest is published for darwin/arm64 Metal
    (`runtime.artifact_manifest_url` default, `teraflock-downloads` S3);
    set `runtime.llama_server_path` to a local build on other platforms.*
- **Governor** (`internal/governor`): idle-only/always/scheduled policies,
  battery + thermal guards, schedule windows w/ midnight wrap, instant
  yield (drain-or-cancel within `yield_grace`), admission API, live policy
  swap, race-clean. 16-test suite incl. fake-clock yield-latency proofs and
  a real-clock <1s end-to-end latency bound. Idle sources are real on all
  three platforms: Darwin `ioreg` HIDIdleTime; Linux systemd-logind
  `IdleHint`/`IdleSinceHint` via `loginctl show-session` on
  `$XDG_SESSION_ID` or the first active seat session (no logind / no seat
  session → `ErrNoIdleSource`, assume idle, one log line; a desktop
  without an idle daemon never sets IdleHint — use `always`/`scheduled`);
  Windows user32 `GetLastInputInfo` vs `GetTickCount64` through
  `x/sys/windows` lazy DLLs (per-session: the daemon must run in the
  operator's session, which `tera up` / the desktop app do). Parsers are
  build-tag free with fixture tests. Battery: `pmset` (macOS), sysfs
  (Linux), `GetSystemPowerStatus` (Windows; no temperature source).
- **Models manager** (`internal/models`): YAML/JSON catalog, resumable
  downloads (Range/206), SHA256 verify with refusal + poisoned-partial
  cleanup, LRU eviction under budget, pin survival, state persistence.
- **Tunnel** (`internal/tunnel`): full session client (Hello/HelloAck,
  heartbeats, Dispatch with Ed25519 signature verification, TokenChunk
  streaming, EmbeddingResult, Cancel mid-stream, Challenge with output
  sha256, Drain, Goodbye) + jittered-backoff reconnect. Tested end-to-end
  over bufconn incl. corrupted-signature rejection and reconnect-after-kick.
- **Fake coordinator** (`internal/tunnel/fakecoord`): real gRPC service
  over bufconn, Enroll with actual CA/CSR signing, driver API for tests,
  session kick. Runs inside `flockd --standalone`.
- **Enrollment** (`internal/enroll`): Ed25519 identity (0600), CSR, Enroll
  RPC + credential persistence + pinned coordinator key, mTLS client
  config, PKCE-style loopback login flow (state + S256 challenge) with
  tests.
- **Local API** (`internal/localapi`): `/v1/chat/completions` (SSE +
  non-stream), `/v1/completions`, `/v1/embeddings`, `/v1/models`;
  `/api/v1/{status,models,earnings,limits,logs}` + SSE `/api/v1/events`;
  bearer-token auth (per-install token file, 0600); loopback-bind warning;
  OpenAI error shapes; 503 on yield. 12-test suite.
- **Telemetry**: rolling 1-minute tok/s window, counters, heartbeat
  assembly.
- **CLI/TUI** (`cmd/tera`): up/down/status/login/models(list|pin|rm)/
  limits/earnings/redeem/dashboard(TUI + --web)/version/uninstall(--purge).
  Bubbletea dashboard with sparkline, earnings ticker, model slots.
- **Web dashboard** (`web/`): React+TS+Tailwind(4)+TanStack Query source,
  built successfully; `dist/` committed and embedded via `go:embed`.
- **svc**: launchd LaunchAgent (real, plist render tested) and systemd
  user unit (real) management.
- **Daemon** (`cmd/flockd`): full wiring, graceful shutdown, structured
  logging with in-memory ring for `/api/v1/logs`.

## Stubbed (compiles, documented, returns useful errors)

- **Windows**: host memory footprint (estimate stays; `nvidia-smi` VRAM
  sampling works when on PATH). Service management is real (flockd#28):
  a per-user **Task Scheduler logon task** named `flockd` (not an SCM
  service — session 0 would blind the per-session `GetLastInputInfo`
  idle source; an SCM "headless server" mode is a later issue), rendered
  as task XML and registered with `schtasks /Create /XML`, no UAC;
  `RestartOnFailure` 5 × 1 min is the restart-storm cap; `tera down`
  ends + disables it, `tera up` re-enables + runs it; Status via
  PowerShell `Get-ScheduledTask` (locale-invariant enum). The task passes
  `--log-file <data_dir>\flockd.log` (new flag / `log.file`, appended,
  not rotated) and `tera up` tails that file on a failed start. Verified
  on the `windows-latest` runner with a batch-file stand-in for
  flockd.exe; a real `tera up` with the daemon still needs a Windows box
  plus the Windows runtime artifact. Process control is real (flockd#31):
  every llama-server joins a kill-on-close job object so a dead daemon
  (crash, `taskkill /F`) takes the child with it; the child is created in
  its own process group, with `CREATE_NO_WINDOW` when the daemon has no
  console; `terminate` sends `CTRL_BREAK` when a console is shared, else
  relies on the supervisor's 5 s grace + `TerminateProcess` — llama-server
  only maps `CTRL_C` to SIGINT, so there is no signal-driven drain on
  Windows; the drain happens before stop (governor yield grace). Only the
  fake child from the test suite has run under it: a real
  `llama-server.exe` needs the Windows runtime artifact (docs#8). Idle
  source is real (`GetLastInputInfo`); power source is real
  (flockd#30: `GetSystemPowerStatus`, battery when the AC line is offline
  on a machine with a battery; temperature stays unknown, so
  `max_temp_celsius` is inert). Hardware detection is real (flockd#29):
  `GlobalMemoryStatusEx` RAM, registry `ProcessorNameString` CPU name,
  NVIDIA GPUs + VRAM via `nvidia-smi` (shared with Linux, `hw_nvidia.go`,
  System32 fallback), other adapters listed via `Win32_VideoController`
  (PowerShell/CIM) with VRAM 0 and no accel until a Windows vulkan lane
  exists. Verified only on the CPU-only `windows-latest` CI runner so
  far — a real NVIDIA box still needs a manual `tera status` check.
- **Reputation panel** in the TUI: placeholder until the trust engine
  exists (Phase 3).
- **ModelAssignment handling**: DONE (plan 05, 2026-09-01) —
  `internal/assign` runs coordinator placements under the operator's
  consent: `[models] mesh_managed` (default on; live toggle via
  `PUT /api/v1/limits`, persisted in the limits overlay), `max_disk_mb`
  (a placement that cannot fit after evicting other *mesh-placed* models is
  declined), `pin`/`exclude`, and cache **origin** (`operator` vs `mesh`;
  the mesh can only evict what it placed — `models.Manager.EnsureOrigin`
  scopes LRU eviction to mesh-origin entries for mesh fetches). Downloads
  wait for AC power. Every step is reported as a `ModelState`
  (`assigned`/`downloading`/`ready`, one-shot `declined`/`failed`,
  `evicted`) and surfaces in `/api/v1/models` (`origin`, `assignment`)
  and the `model_assignment` SSE event. Mock-runtime nodes decline with a
  reason so the coordinator backs off.
- **ConfigUpdate** from coordinator: DONE — heartbeat cadence re-arms the
  running loop; `max_concurrent_requests` becomes a ceiling
  (min(operator budget, coordinator)) enforced at dispatch admission
  (`over-capacity` reject); `latest_version`/`minimum_version`/
  `release_url` go to `update.Checker.ApplyMesh` (see "Update check").
- **Enroll-without-restart**: DONE — `POST /api/v1/enroll` enrolls (or
  re-enrolls after a mesh-CA rotation, which the startup path cannot do)
  and swaps the tunnel client live. `tera login`'s claim-code file +
  restart flow still works for the CLI.
- **Cert rotation**: DONE — `rotateIfNeeded` (cmd/flockd) runs before the
  session dial; within 7 days of the 30-day cert's expiry it calls
  `enroll.RotateIfNeeded`, which re-enrolls over the server-authenticated
  bootstrap dial with the `rotate:<nodeID>` sentinel (possession of the
  node key is the credential, no claim code). While the daemon runs,
  `certKeeper` makes the same check every hour (flockd#71) and hands the
  tunnel its certificate per session, so a renewal interrupts nothing; an
  expired cert is also renewed before a reconnect. A failed rotation keeps
  the current cert and is retried; it never takes the node down. The coordinator side (`rotateCert`) is live on the hosted mesh.

## TODO for the next developer (rough priority)

1. **Real llama-server E2E**: stand up the `runtimes/` build CI, publish an
   artifact manifest, and add an opt-in integration test
   (`FLOCKD_TEST_LLAMA_SERVER_PATH=… go test -tags realllama`).
2. **Phase 1 tunnel remainder**: QUIC `Dialer` (quic-go). (ModelAssignment,
   ConfigUpdate and cert rotation are done; enrollment against the hosted
   coordinator is the default path — see below.)
3. **Limits persistence**: DONE — PUT /api/v1/limits persists to a
   daemon-owned `<data_dir>/limits.toml` overlay (config.toml untouched).
4. **Keychain**: move `node.key` and `local_api_token` to
   Keychain/DPAPI/secret-service (files are 0600 today, documented).
5. **Windows**: an SCM session-0 mode for headless servers needs a
   session-aware idle source first. (Idle source, hardware detection,
   battery, job-object child management, logon-task service management,
   GetProcessMemoryInfo footprint: DONE — end-to-end on a real Windows box
   is still pending the Windows runtime artifact.)
6. **Governor extras**: foreground-GPU-usage signal, screen-lock signal
   (macOS `CGSession`, logind `LockedHint`).
7. **VRAM on AMD**: DONE (flockd#16) — amdgpu sysfs `mem_info_vram_used`
   first, `rocm-smi --showmeminfo vram --json` as the fallback; fixture
   tests only, no AMD box has run it yet.
8. **SSE auth for EventSource**: browsers can't set headers on
   EventSource; support `?token=` query param (constant-time compare) or
   cookie for `/api/v1/events` so the React dash can use SSE instead of
   polling.
9. **Release eng**: wire real signing (cosign, notarytool) into
   `.goreleaser.yaml` — the config carries `TODO(keys)` markers; brew tap +
   winget publish once orgs/certs exist.
10. **OpenAPI spec**: DONE — `api/openapi.yaml` *generates* the management
    router and wire types (oapi-codegen, `make gen`, CI-guarded via
    `make gen-check`) plus the dashboard's and desktop app's TS types.
    Never edit `internal/localapi/gen/` by hand.

## Memory admission, idle unload and the `cached` state (plan 17 A/E)

The daemon now budgets memory and tells the coordinator the truth about
what is loaded versus merely on disk.

- **Budget**: `budget.max_ram_mb` (0 = auto: half of physical RAM on
  unified memory / CPU-only, `vram × max_vram_percent` on discrete GPUs).
  `internal/memory` owns the derivation, the pre-load estimate
  (`EstimateMB`: file × 1.15 + ctx × file/65536 + 256 MB, or catalog
  `min_ram_mb` if larger — the KV term uses the *total* `--ctx-size` once,
  since llama-server splits it across slots; it was wrongly × parallel
  before) and per-process measurement (`proc_pid_rusage`
  `ri_phys_footprint` on macOS via a cgo-free libSystem trampoline — the
  same mechanism x/sys/unix uses; `smaps_rollup` Pss on Linux; unsupported
  on Windows, estimate stays). The llama.cpp adapter fills
  `Stats.MemUsedMB` from it in `Health()`; modelops samples every 30 s and
  replaces estimates with measurements. On discrete GPUs the host
  footprint misses VRAM, so `memory.VRAMSampler` runs `nvidia-smi
  --query-gpu=memory.used` once per tick (3 s timeout, summed across
  cards, failures keep the previous figure); that card-wide sample — plus
  the estimate of any model loaded since it — is what admission charges
  and what the heartbeat's `vram_used_mb` carries, while `ram_used_mb` is
  the host footprint. AMD goes through `AMDVRAMUsedMB` (amdgpu sysfs,
  then `rocm-smi --showmeminfo vram`); no source available is one log line
  and the estimates stay.
- **Admission** (`modelops.LoadInstanceOrigin`): download first (inside
  `max_disk_mb`), then, under `admitMu`, if `used + estimate > budget`
  unload idle instances — mesh-placed before operator-placed (the *store's*
  origin, so a coordinator re-send of a model the operator installed does
  not make it mesh-placed), LRU by last request within each group, never
  the default model, never one with requests in flight — and if still
  over, fail with `modelops.ErrOverMemory`. The artifact stays on disk.
  "In flight" is decided by `engine.UnregisterIdle`, which checks and
  removes under the same lock the request path routes with (a request
  counts from lookup, including its wait in governor admission), so a
  daemon-initiated unload can never hit a request; the operator's explicit
  unload stays forced.
- **Idle unload**: `models.idle_unload_s` (default 900, 0 = never, default
  model exempt); `modelops.RunHousekeeping` unloads instances idle past it.
  `ModelRow.idle_since` shows when an idle instance last served.
- **`cached` (the coordinator contract)**: `ModelState.state` is a free
  string, so no proto change. The node reports `cached` for any complete
  artifact on disk that is not loaded — mesh *and* operator origin, since
  both are legitimately serveable — provided the policy would let a mesh
  assignment load it (`assign.Cacheable`: `mesh_managed` on and not in
  `models.exclude`; otherwise the assignment could only be declined) — in
  Hello/heartbeat model lists, and as a one-shot `ModelStateUpdate` when a
  placement could not be admitted for memory (`assign` maps
  `ErrOverMemory` → `cached`, never `declined`) and when a model is
  idle-unloaded (`modelops.OnUnloaded → assign.Unloaded`). A model being
  deleted (operator `DELETE`, mesh eviction) goes through
  `modelops.Remove`, which never reports `cached` on the way out.
  `ready` in a heartbeat now strictly means loaded and serving. When the
  coordinator re-sends a `ModelAssignment` for a `cached` model the node
  loads it from disk (no `downloading` report) and reports `ready`; the
  usual `assigned → downloading → ready` sequence is unchanged for new
  models. The coordinator should count `cached` as a warm candidate that
  costs a load, not a live replica, and read `ram_used_mb` /
  `vram_used_mb` (now filled from measured footprints; equal on unified
  memory) for real headroom. A placement is never declined for memory
  alone; `max_disk_mb` declines (`does not fit in max_disk_mb`) still are.
- **Staged placements** (`ModelAssignment.stage`, plan 17 follow-up): the
  floor pass stages models that fit disk but not memory. The node applies
  the *same* consent rules as `assign` (`mesh_managed`, `exclude`, catalog
  membership, sha pinning, `max_disk_mb` with mesh-only eviction) and the
  same AC-power wait, reports `assigned → downloading → cached`, and never
  starts the runtime. A stage for a model already on disk is a single
  `cached` ack (no `assigned`/`downloading`); a stage for a loaded model
  answers `ready`. An `assign` for a staged model — before, during or
  after its download — loads it: an assign arriving while the staged
  download runs upgrades it in place (the sequence is then `assigned →
  downloading → ready`), and a stage never downgrades a queued assign.
  `modelops.Fetch` is the download-only primitive; the local API shows a
  staged model as `downloading` then `cached` with `origin: mesh`.
- **`ModelState.origin`**: every ModelState the daemon sends — Hello and
  heartbeat lists (`assign.ModelStates`, which replaced the closure in
  `cmd/flockd`), in-flight `States()`, and one-shot `ModelStateUpdate`s —
  carries `origin`: the cache's record (`operator` for what the operator
  installed, adopted or a coordinator re-send of such a model; `mesh` for
  coordinator placements) or, when the artifact is not indexed, `operator`
  for a loaded file://-or-mock model and `mesh` for a placement that is
  queued, declined or already evicted (only the mesh could have asked).
- **Disk store**: `Manager.List()` stats files (`missing` state, dropped
  from the budget), `Stats()` sizes the store for `status.disk`,
  `GCPartials` (7 days; a download registers its progress row before it
  opens the `.partial`, so a resume is never collected under it) and
  `Retain` (`models.retention_days`; never a loaded or *loading* model)
  run once the default model is loaded and then hourly, `Reconcile` adopts
  unindexed `<id>.gguf` files whose name, size and — when the catalog has
  a real hash — sha256 match a catalog entry (verified outside the lock,
  once per distinct file), and complete `<id>/` multi-file sets the same
  way. Multi-file artifacts (`internal/models/parts.go`): a spec with
  `parts` and/or `mmproj` resolves to an `artifactSet` laid out in
  `<Dir>/<id>/` under the upstream basenames; `EnsureArtifact` downloads
  the files in order through the same per-file `.partial` + Range + sha256
  path (`downloadSet`), skipping a file already in place that verifies,
  reports summed progress, and hands modelops an `Artifact{Path,
  MmprojPath, SizeBytes}` — `Path` is part 1, the llamacpp adapter adds
  `--mmproj`. `cacheEntry.Parts`/`Mmproj` persist the layout; `SHA256`
  is then the composite id (`CompositeSHA256`, same definition as
  models/tools/validate and the registry), verified never against a file. `max_disk_mb`, `retention_days`, `max_ram_mb` and
  `idle_unload_seconds` are live via `PUT /api/v1/limits` and persist in
  `limits.toml`.
- **Activity feed** (`internal/activity`): a 200-row ring of what happened
  (download_started/downloaded/download_failed/loaded/unloaded/evicted/
  declined/missing/assignment/update_available with actor mesh|operator|
  daemon), `GET /api/v1/activity` newest first, SSE `activity`.
- **Update check** (`internal/update`): two sources. The coordinator's
  release channel — `ConfigUpdate.latest_version`/`minimum_version`/
  `release_url`, delivered to `Checker.ApplyMesh` by the tunnel client's
  `Releases` hook — is authoritative: non-empty mesh versions override the
  feed's from then on (the mesh knows the minimum it drains below),
  `release_url` replaces the feed's URL only when set, empty versions
  change nothing, and the result is recorded at once so
  `status.update.below_minimum` flips the moment the coordinator says so
  (`Result.Source` = `mesh`|`feed`). The public `update.feed_url` is polled
  30 s after start and hourly and remains the fallback (no session yet;
  the URL when the mesh sends none). Semver compare against the build
  version (dev builds never nag); `status.update`, `POST
  /api/v1/update/check` (502 when the feed is unreachable — the background
  loop stays silent), SSE `update_available` once per discovered version,
  `tera status` line, TUI notice. No self-update.

## Mesh enrollment (Phase 1, working)

A real daemon now joins a real coordinator end to end:

```sh
tera login --claim-code <code>     # or the browser PKCE flow
FLOCKD_TUNNEL__COORDINATOR_ADDR=coordinator:9090 flockd
```

- `enroll.{Save,Read,Clear}ClaimCode` own the `<data_dir>/claim_code`
  handoff between the `tera` and `flockd` processes. The browser flow's
  PKCE verifier rides beside it in `<data_dir>/claim_verifier`
  (`enroll.{Save,Read}ClaimVerifier`) and goes out as
  `EnrollRequest.pkce_verifier`; the coordinator refuses a browser-flow
  code without the matching one (control-plane#6). A separate file so
  daemons that predate it still parse the code.
- `ensureEnrolled` (cmd/flockd) exchanges the code for credentials over a
  server-authenticated bootstrap dial, persists them, and clears the spent
  code. A failed enrollment keeps the code (an unreachable coordinator must
  not cost the operator their code).
- **The node ID is the coordinator-assigned one**, not the key fingerprint.
  This bit us on the first live mesh: the daemon announced its fingerprint
  and every session was rejected with "unknown node". `fakecoord` now
  enforces the same rule so the test suite catches it
  (`TestSessionRejectsUnenrolledNodeID`).
- `tera` resolves `data_dir` through the same config chain as `flockd`, so a
  moved data dir cannot silently break the handoff.
- `--standalone` enrolls into `<data_dir>/standalone/` so it can never
  overwrite a real mesh identity.
- `tunnel.insecure = true` (config or `FLOCKD_TUNNEL__INSECURE`) dials the
  coordinator over plaintext gRPC — only for the kind/dev coordinator,
  whose tunnel listener is plaintext by default. The hosted mesh
  terminates TLS in the coordinator (public cert for the Enroll leg, mesh
  client cert required on every session); the default
  `tunnel.coordinator_addr` is `tunnel.teraflock.ai:443`.
- The daemon reports `runtime_build_id` in its CapabilityProfile
  (`mock-runtime-v1`, or the pinned llama.cpp build id). The coordinator
  needs it to pick fingerprint challenges calibrated for that runtime;
  without it a node cannot be fingerprint-verified at all.

## Local models and real llama.cpp

`artifact_url` accepts `file://` paths (and bare absolute paths), so a node
serves an existing GGUF collection **in place** — no download, no copy, and
the LRU never evicts a file the daemon does not own (`internal/models/
local.go`). A real 64-hex `sha256` is verified before serving; `TODO-verify`
or empty serves with a loud unverified warning.

Verified against a real `llama-server` for the first time (Homebrew
llama.cpp b10360, M3 Max/Metal): Qwen3.5-9B Q4_K_M ~50 tok/s, a 20GB Q4_K_M
~64 tok/s, SHA verification 2.3s and 11s respectively.

**Reasoning models** (plan 17 follow-up): the adapter passes
`--reasoning-format deepseek`, so llama.cpp splits chain-of-thought into
`reasoning_content` deltas, and `parseSSE` relays *both* streams —
`rt.Chunk.Reasoning` and `rt.Chunk.Delta`, one token each in `TokenCount`.
The guarantee that mattered under the old `--reasoning-format none` setting
still holds: every token the model produces reaches the tunnel
(`TokenChunk.reasoning` / `.delta`), the customer is billed for reasoning
tokens (`completion_tokens` includes them, `stats.RecordTokens` counts every
chunk) and canary comparison sees the whole stream. Consequences: `<think>`
tags no longer appear inline in `content` for models llama.cpp knows how to
parse; models it cannot parse still come through as plain content, so
clients keep their `<think>` splitter for those. The local OpenAI API emits
`delta.reasoning_content` on stream chunks and `message.reasoning_content`
on non-stream chat responses (absent when empty); `/v1/completions` has no
such field and folds reasoning into `text`. Fingerprint challenges go
through `/v1/completions` (raw prompt, no chat template), where llama.cpp
does no reasoning parsing — challenge outputs are unchanged. The mock
runtime emits reasoning when `MockRuntime.ReasoningTokens > 0`.

**Tool calling and structured output** (flockd#82; contract in proto design
note 2026-12-31-tool-calling-structured-output). `rt.CompletionRequest`
carries `Tools` and `ResponseFormat`, `rt.Message` carries `ToolCalls` /
`ToolCallID`, and an answer's calls come back as `rt.Chunk.ToolCalls`
(`rt.ToolCallDelta`) ending in finish reason `tool_calls`. The tunnel maps
them to and from `DispatchRequest.tools` / `.response_format` and
`TokenChunk.tool_calls`, and declines a dispatch that uses them for a model
whose instance does not report `rt.ServesTools` (`model-not-ready`, as for
images). `ModelState.tools` is that report: a llama.cpp chat model whose
template renders tool calls and has a call-opening token the adapter can
forbid, and every mock chat model. What the adapter does per mode, and why
the runtime's own `tool_choice` is not enough, is written at the top of
`internal/runtime/llamacpp/tools.go`; `TestToolsLive` there runs every
mode against a real llama-server (`FLOCKD_TOOLS_LIVE=http://127.0.0.1:<port>`).
Things to know:

- A forced choice streams each call whole, in one delta, when its JSON
  closes; the chunks before it carry a token count and no text.
- A schema llama-server cannot compile comes back as
  `rt.InvalidInputError` whose message starts `JSON schema error` (the
  runtime's own wording varies by template; the adapter cuts it to that
  start). On the tunnel it ends the request with `FINISH_REASON_ERROR`
  and `TokenChunk.invalid_request`, so the coordinator neither retries it
  nor holds it against the node; on the local API it is a 400. The flag
  goes with every `rt.InvalidInputError` of a chat request (also the tool
  requests the gateway refuses before they reach a node), never with a
  failure of the node or an answer that broke its mode.
- The local API validates what the gateway validates
  (`internal/localapi/tools.go`), plus one rule of its own: the arguments
  of a call in the conversation must be a JSON object, because the
  template reads them as one and llama-server answers anything else with
  a 500.
- The mock's tool behaviour (markers `[tool]` / `[tools]`) is in
  `internal/runtime/mock_tools.go` and in the README.

## Local API auth

Bearer parsing tolerates surrounding whitespace and a case-insensitive
scheme: the token is pasted by hand out of a file or terminal, and a stray
leading space produced an "invalid token" indistinguishable from a wrong
one. `/api/v1/events` additionally accepts `?token=` because EventSource
cannot set headers; every other route rejects query tokens.

`tera token` prints the token (bare on stdout, hint on stderr, so
`| pbcopy` works). The CLI resolves it from `--token`, then `$TERA_TOKEN`,
then `<data_dir>/local_api_token`, and a 401 names the path it searched —
a data-dir mismatch between `tera` and `flockd` is the usual cause.

## Deviations from SPEC (deliberate, Phase 0)

- Tunnel transport is gRPC over H2/TLS behind the `Dialer` seam; QUIC is
  documented as the production transport but not implemented (SPEC allows
  the fallback; quic-go adds a lot of surface for zero Phase 0 value).
- `tera up` installs a **user-level** service (LaunchAgent / systemd
  --user), not a system daemon — no root, loopback only, simpler uninstall.
- Earnings numbers in standalone mode are explicitly labelled simulated
  (55 µcredits/completion token ≈ SPEC §7 "small" payout class).
