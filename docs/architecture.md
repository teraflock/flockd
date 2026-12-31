# flockd architecture

`flockd` is a single static Go binary; `tera` (CLI/TUI) is its sibling.
Everything platform-specific is isolated behind build-tagged files or
well-marked stubs. llama.cpp runs as a **supervised subprocess**, never
cgo (SPEC §A1.3).

```
                          ┌────────────────────────────────────────────┐
                          │                   flockd                    │
                          │                                            │
   OpenAI SDKs ──HTTP──▶  │  localapi ───────┐                         │
   (localhost:7777/v1)    │   /v1 (OpenAI)   │                         │
                          │   /api/v1 (mgmt) │        ┌─────────────┐  │
   tera CLI/TUI ──────▶   │   / (web dash,   ├──▶ engine ──▶ runtime │  │
   web dashboard          │      go:embed)   │   │  ▲      │ (iface) │  │
                          │                  │   │  │      └──┬──────┘  │
                          │                  │  governor      │ subprocess
                          │  tunnel ─────────┘   │  ▲      llama-server │
                          │   │ ▲ dispatches     │  │      (or mock)    │
                          │   │ │ heartbeats   idle/power                │
                          │   │ │              sources                   │
                          └───┼─┼────────────────────────────────────── ┘
                              │ │ gRPC (H2/TLS today, QUIC planned)
                              ▼ │
                    hosted coordinator (tunnel.teraflock.ai:443, mTLS) or in-process
                    fake coordinator (--standalone, Phase 0)
```

## Package map

| package | role |
|---|---|
| `internal/config` | koanf config: defaults ← TOML ← `FLOCKD_*` env. Every knob in [config.md](config.md). |
| `internal/hardware` | CapabilityProfile detection. Real on macOS (`system_profiler`/`sysctl`), nvidia-smi on Linux and Windows (`hw_nvidia.go`), plus `GlobalMemoryStatusEx` / registry CPU name / `Win32_VideoController` on Windows. |
| `internal/governor` | The make-or-break piece. Polls `IdleSource` (macOS `ioreg` HIDIdleTime, Linux logind `IdleHint` via `loginctl`, Windows `GetLastInputInfo`) / `PowerSource`, applies `serve: always\|idle-only\|scheduled`, battery/thermal guards, and **instant-yield**: on activity, in-flight requests get `yield_grace` (2s) to drain, then are cancelled; the node reports YIELDED. Also owns the one power assertion flockd takes (system-required, never the display) while a request is in flight or while serving and enrolled — the rule is [sleep.md](sleep.md). Heavily tested with a fake clock and fake signal sources. |
| `internal/runtime` | The `Runtime`/`Instance` interfaces (SPEC §A1.3 verbatim) + deterministic mock. |
| `internal/runtime/llamacpp` | Artifact fetcher (pinned manifest, SHA256-verify, cosign signature verification of the tarball and of `<manifest>.sig` against a pinned ECDSA P-256 key via the stdlib — `trust.go`; `runtime.artifact_signing_key` overrides the pin, `runtime.require_signature` refuses unsigned builds; the `.tarball.verified` stamp records which policy a cached extract was trusted under), and the HTTP/SSE translation to llama-server's OpenAI API on an ephemeral loopback port (the process itself is run by `internal/runtime/supervise`). The fetcher serves every runtime family: `Family` / `Binary` select another family's manifest, binary and cache directory. |
| `internal/runtime/supervise` | The child-process supervisor every runtime family shares: spawn on a loopback port, health wait, crash-restart with backoff, graceful stop, the Windows kill-on-close job object, the child's last output for a failed start. |
| `internal/runtime/media` | The adapter for speech and image runtimes (proto `docs/design-notes/2026-11-30-media-output.md`). Everything such runtimes share is here: fetch the family's pinned build (the llama.cpp `Fetcher`, parameterised by family), start and supervise the server, translate a request, turn the answer into a media stream (data in pieces of at most 256 KiB, progress while there is none, usage in characters / audio ms / pixels), stop a cancelled request at the runtime. What differs is a `Descriptor` per family (`families.go`): binary, command line from the model's files by role, health check, request style (one synchronous OpenAI call, or a job that is submitted, polled and cancelled), quirks. `runtime.Registry` holds every family a node runs and loads a model with its family's adapter. |
| `internal/models` | Catalog client (teraflock/models YAML/JSON), resumable GGUF downloads (Range), SHA256 verification (refuses mismatches), pin/exclude, LRU eviction under `max_disk_mb`; each cache entry carries an origin (`operator`/`mesh`) so mesh-triggered eviction never touches the operator's own models. Store hygiene (plan 17): `List()` stats files and reports `missing`, `Stats()` sizes the store, stale `.partial` GC, `retention_days` eviction, reconciliation of unindexed catalog files. |
| `internal/memory` | Model-memory accounting: auto budget (half of unified memory / `vram × max_vram_percent`), pre-load footprint estimate, per-process physical footprint measurement (`proc_pid_rusage` on macOS without cgo, `smaps_rollup` Pss on Linux). |
| `internal/modelops` | On-demand model operations (catalog, downloads, load/unload/default) and the load path's memory admission: unload idle instances (mesh first, LRU, never the default or an in-flight model) to fit the budget, else `ErrOverMemory`; idle unload loop; measured footprints (host, plus `nvidia-smi` VRAM on discrete GPUs) for status and heartbeats. |
| `internal/assign` | Coordinator placement executor (plan 05): applies `ModelAssignment` pushes (`assign`, `stage`, `evict_model_ids`) under the operator's consent (`mesh_managed`, budget, pin/exclude), waits for AC power, reports `assigned`/`downloading`/`ready`/`cached`/`declined`/`failed`/`evicted` — each with `origin` operator\|mesh — over the tunnel and as `model_assignment` SSE events, and builds the Hello/heartbeat model list. `cached` = on disk, not loaded (memory budget full, idle-unloaded, or only staged); a placement is never declined for memory alone. |
| `internal/activity` | 200-row ring of operator-facing events (downloads the mesh started, loads/unloads, evictions, declines, missing files, updates) behind `GET /api/v1/activity` and the `activity` SSE event. |
| `internal/update` | Hourly version-feed check (`update.feed_url`), semver compare against the build, `status.update` + `update_available` SSE. Never self-updates. |
| `internal/engine` | Single serving funnel: model lookup → governor admission → runtime → telemetry metering. Shared by localapi and tunnel so both paths behave identically. |
| `internal/tunnel` | Node side of `flock.tunnel.v1.TunnelService`: Hello/HelloAck, heartbeat loop, Dispatch (signature-verified against the pinned coordinator Ed25519 key), TokenChunk streaming, Cancel, Challenge (fingerprint probes), Drain, jittered-backoff reconnect. Transport is behind a `Dialer` interface — gRPC/H2 now, QUIC (quic-go) is the planned production transport. |
| `internal/tunnel/fakecoord` | In-process fake coordinator over bufconn implementing the same proto service: Enroll (real CSR signing with a throwaway CA), Session, and a driver API to push dispatches/challenges. Powers `--standalone` and the tunnel test-suite. |
| `internal/enroll` | Ed25519 identity (0600, never leaves the device), CSR, Enroll RPC, credential storage, mTLS client config, PKCE-style loopback login flow, cert rotation (last 7 days of the 30-day cert, via the `rotate:` Enroll sentinel). |
| `internal/decision` | Typed decisions (TypeSafe "System One", `POST /v1/systemone`): validates the public request into an ordered `runtime.DecisionInput`, builds the llama-server body with an order-preserving writer (never a marshalled map), maps the runtime's answers back in question order and writes the public response (`legend` rebuilt from the request). Contract: proto `docs/design-notes/2026-10-03-decision-models.md`. |
| `internal/live` | Live activity: requests in flight per model (kind, origin, elapsed, tokens so far) and a 200-row ring of finished ones (duration, tokens, outcome), fed by the engine; behind `GET /api/v1/requests`, `status.activity`, the `request_started` / `request_finished` SSE events and `tera top`. Facts only, never request content. |
| `internal/localapi` | Loopback HTTP: OpenAI-compatible `/v1/*`, typed decisions `/v1/systemone`, management `/api/v1/*` (bearer token), SSE `/api/v1/events`, embedded web dashboard. |
| `internal/telemetry` | Rolling tok/s window, request counters, heartbeat assembly. Also the throughput series behind `GET /api/v1/throughput`: tokens generated and requests finished per 10-second bucket over the last 30 minutes, in memory, counts only. |
| `internal/svc` | launchd LaunchAgent (macOS), systemd user unit (Linux), Task Scheduler logon task (Windows, `schtasks /Create /XML`; per-user so the per-session idle source works). |
| `web/` | Vite+React+TS+Tailwind dashboard, TanStack Query polling `/api/v1`; `dist/` committed and embedded via `go:embed`. |

## Key seams

- **`runtime.Runtime`** — llamacpp, the media adapter and mock implement
  the same three methods; `runtime.Registry` is a `Runtime` over all of a
  node's families, so nothing that loads models knows how many there are.
- **`media.Descriptor`** — a new speech or image runtime is a descriptor,
  not an adapter.
- **`tunnel.Dialer`** — swap gRPC/H2 for QUIC without touching session
  logic.
- **`engine.Engine`** — the local API and coordinator dispatch share one
  code path, so governor yields, metering and model routing can't drift
  apart.
- **fakecoord** — the daemon is fully exercisable with zero control-plane
  infrastructure; the control-plane team codes against the same proto.

## Request flow (standalone chat completion)

1. SDK POSTs `/v1/chat/completions` with `stream: true`.
2. localapi builds a `runtime.CompletionRequest` (seed always set).
3. engine: governor `Admit` (503 if yielded/paused) → instance (and the
   per-model last-used / in-flight bookkeeping that idle unload and memory
   admission read).
4. mock or llama-server generates; chunks flow back as SSE
   `chat.completion.chunk` frames, final chunk carries usage, then
   `data: [DONE]`.
5. telemetry records tokens (tok/s ticker) and the simulated payout that
   the earnings endpoints report.

The same request arriving as a coordinator `DispatchRequest` is
signature-verified, acked, run through the identical engine path, and
streamed back as `TokenChunk`s.
