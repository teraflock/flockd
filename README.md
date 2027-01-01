# ⬡ Teraflock — `flockd`

**Turn idle GPUs into an inference mesh.** `flockd` is the open-source node
daemon for [Teraflock](https://teraflock.com): install it on a Mac, a gaming
PC, or a homelab box, and your idle silicon serves open-weight LLM
inference — earning credits you can spend on the network's OpenAI-compatible
API or redeem for cash.

- 🖥 **One binary, three OSes.** Go daemon + CLI/TUI. llama.cpp (Metal,
  CUDA, ROCm, Vulkan, CPU) runs as a supervised subprocess.
- 🛡 **Your machine comes first.** Serves only when idle (configurable),
  never on battery by default, thermal guards, and **instant-yield**: touch
  the keyboard and in-flight work drains or cancels within 2 seconds.
  Guaranteed by tests, not vibes.
- 🔍 **Nothing to hide.** Apache-2.0, no request persistence, one outbound
  mTLS connection, hash-verified models and runtimes. Read
  [docs/privacy.md](docs/privacy.md) for exactly what the daemon can and
  cannot see — including the honest part about what node operators could
  theoretically observe.
- 💰 **Earnings you can watch tick.** `tera dashboard` (terminal) and a
  built-in web dashboard at `localhost:7777`.

> **Status: beta, hosted mesh live.** Nodes enroll against the hosted
> coordinator at `tunnel.teraflock.ai` and serve traffic that arrives at
> `api.teraflock.ai` (see the roadmap below). Standalone mode still works
> without an account.

## Install

macOS / Linux:

```sh
brew install teraflock/tap/tera                   # macOS (cask)
curl -fsSL https://teraflock.ai/install.sh | sh   # Linux, or anything else
```

We publish a Homebrew **cask**, which Homebrew supports only on macOS — on
Linux use `install.sh`, or the `.deb` / `.rpm` on the release.

On macOS the cask installs a signed, notarized, **stapled** installer
package (`teraflock_<version>_darwin_all.pkg`, also on the release page)
into `/usr/local/bin`, so `brew` asks for your password once. That is
deliberate: files placed by an installer carry no quarantine attribute, so
neither the install nor the daemon's first launch under launchd ever waits
on a Gatekeeper dialog (flockd#47). The tarball on the release page is the
same signed binaries without the package; if you install from it by hand,
run `flockd -version` once from your terminal before `tera up` so macOS
asks you there rather than in the background.

Windows: grab the zip from the [latest release](https://github.com/teraflock/flockd/releases/latest)
(`winget install Teraflock.tera` coming later). On Windows `tera up`
registers a per-user Task Scheduler logon task named `flockd` (no admin
prompt; logs go to `%USERPROFILE%\.teraflock\flockd.log`; the release
`flockd.exe` is a GUI-subsystem binary, so the task opens no console
window), hardware
detection is real — RAM, CPU name, NVIDIA GPUs with VRAM via `nvidia-smi`
(`cuda12`), other adapters listed on the CPU lane — and the battery guard
works. The published Windows llama-server build is CPU only for now
(`cpu-avx2`); an NVIDIA card is detected but served by that build until
the CUDA one is published ([epic](https://github.com/teraflock/docs/issues/9)).

Signing: on macOS the binaries and the installer package are Developer ID
signed and notarized. The Windows binaries are not code-signed yet. Every
release carries `checksums.txt`, signed with the Teraflock release key
([how to check it](#verifying-a-release)).

Joining the mesh needs an invite from [teraflock.ai](https://teraflock.ai) —
then `tera login`, `tera up`, `tera dashboard`.

Build from source today:

```sh
git clone https://github.com/teraflock/proto ../proto   # sibling checkout (see Development)
go build ./cmd/flockd ./cmd/tera
```

## Quickstart (standalone, no account needed)

Run the daemon with the in-process fake coordinator and the deterministic
mock model — the whole serving path (governor, tunnel, telemetry, API) is
real:

```sh
flockd --standalone --runtime=mock
```

Point any OpenAI SDK at it:

```sh
export OPENAI_BASE_URL=http://localhost:7777/v1
export OPENAI_API_KEY=anything   # loopback is keyless by default
```

Python:

```python
from openai import OpenAI
client = OpenAI()  # reads OPENAI_BASE_URL / OPENAI_API_KEY

stream = client.chat.completions.create(
    model="mock-8b-instruct",
    messages=[{"role": "user", "content": "hello, mesh"}],
    stream=True,
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

Node:

```js
import OpenAI from "openai";
const client = new OpenAI();

const stream = await client.chat.completions.create({
  model: "mock-8b-instruct",
  messages: [{ role: "user", content: "hello, mesh" }],
  stream: true,
});
for await (const chunk of stream) {
  process.stdout.write(chunk.choices[0]?.delta?.content ?? "");
}
```

`/v1/completions` and `/v1/embeddings` work too.

### Tool calling and structured output

`/v1/chat/completions` takes OpenAI's `tools`, `tool_choice` (`"auto"`,
`"none"`, `"required"`, or `{"type":"function","function":{"name":...}}`),
`parallel_tool_calls` and `response_format` (`json_object`, `json_schema`),
with the mesh gateway's rules and limits, and answers with OpenAI's
`tool_calls` and `finish_reason: "tool_calls"`, streamed or not:

```python
tools = [{"type": "function", "function": {
    "name": "get_weather", "description": "Current weather for a city",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
}}]
first = client.chat.completions.create(
    model="mock-8b-instruct", tools=tools, tool_choice="required",
    messages=[{"role": "user", "content": "What is the weather in Paris?"}],
)
call = first.choices[0].message.tool_calls[0]   # .id, .function.name, .function.arguments
```

What each choice promises, and what the node does to keep it on llama.cpp
(the runtime alone does not: see `internal/runtime/llamacpp/tools.go`):

| `tool_choice` | The answer | How |
|---|---|---|
| `"auto"` (default with tools) | text, calls, or both | llama-server's own `tools`; arguments stream in fragments |
| `"required"` | at least one call | the answer is held to a JSON schema built from the definitions and converted to calls; each call arrives whole, in one delta |
| a named function | exactly one call, to it | the same, with only that function allowed |
| `"none"` | text, no call, no tool markup | no `tools` go to llama-server: the definitions are system text that says they cannot be called in this reply, the template's call-opening and call-closing tokens are forbidden, and a marker the model spells out anyway is taken out of the text |
| `parallel_tool_calls: false` | at most one call | the runtime's switch; a second call the model makes anyway is left out |

A forced choice always calls, with arguments that match the function's
`parameters`, `strict` or not. An answer cut off by `max_tokens` inside a
call ends with `finish_reason: "length"` and the partial call. Ids are
opaque and differ between runs. `response_format` constrains `content`
only (reasoning is never constrained) and cannot be combined with `tools`.

A forced tool choice (`"required"` or a named function) is served with
reasoning off unless the request sets `reasoning_effort`: the answer is a
call whose shape is fixed, and a model that reasons at length can use up
`max_tokens` before the call begins.
A schema may not use `not`, `patternProperties` or a remote `$ref` (400
`unsupported_json_schema`); one the runtime cannot compile is a 400
`invalid_json_schema` whose message starts `JSON schema error`. The full list of rules and error codes
is in `api/openapi.yaml` under `/v1/chat/completions`.

A model serves all of this when its row in `GET /api/v1/models` has
`tools: true`, which is also what the node reports to the mesh
(`ModelState.tools`): a chat model whose template renders tool calls and
has a known call-opening token (`<tool_call>` for the Qwen family, checked
on real models; `[TOOL_CALLS]` for Mistral, listed but not yet checked on
one), looked up in the model's own vocabulary at load. Other chat models are still served locally, with one difference:
under `"none"` the definitions are left out of the prompt and earlier
calls in the conversation are written as prose.

The **mock runtime** answers deterministically, so the whole path can be
tested without a model: under `"auto"` it calls the first function when
the last user message contains `[tool]`, every function when it contains
`[tools]` (one with `parallel_tool_calls: false`), and answers in text
otherwise and after a tool result; `"required"` and a named choice always
call; `"none"` never does. Arguments are the smallest value the
parameters schema allows, each call streams as two deltas, and ids follow
the request's `seed`. `json_object` returns `{"mock": "..."}` and
`json_schema` the smallest value the schema allows; a schema with an
unknown `type` or a remote `$ref` is refused with `JSON schema error ...`
as llama-server refuses it.

### Speech and images

Two more OpenAI endpoints answer with a file instead of text: text to
speech and image generation. The mock serves a fixture for each
(`mock-speech`, `mock-image`), so both can be tried at once:

```sh
# Text to speech: the response body is the audio file, streamed.
curl -s http://localhost:7777/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"mock-speech","input":"Hello from the mesh.","voice":"af_heart"}' \
  -o hello.wav

# Image generation: one image, base64 in data[0].b64_json.
curl -s http://localhost:7777/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"model":"mock-image","prompt":"a lighthouse at dusk","size":"512x512","seed":7}' \
  | python3 -c 'import sys,json,base64; open("lighthouse.png","wb").write(base64.b64decode(json.load(sys.stdin)["data"][0]["b64_json"]))'
```

```python
speech = client.audio.speech.create(model="mock-speech", voice="af_heart", input="Hello from the mesh.")
speech.write_to_file("hello.wav")

image = client.images.generate(model="mock-image", prompt="a lighthouse at dusk", size="512x512")
```

`GET /v1/models` says what each model is for (`kind`) and what a request
may ask of it: a speech model's `voices` and `formats`, an image model's
`sizes`, `default_size` and `formats`. The contract is the mesh gateway's, validation
and error codes included:

| | `POST /v1/audio/speech` | `POST /v1/images/generations` |
|---|---|---|
| required | `model`, `input` (1 to 4096 characters), `voice` | `model`, `prompt` (1 to 4000 characters) |
| optional | `response_format` (default `mp3` if the model produces it, else `wav`), `speed` (0.25 to 4.0) | `size` (default the model's), `seed` (1 to 2^53-1; omitted or 0, one is picked), `negative_prompt` (at most 4000 characters), `output_format` (`png`, `jpeg`), `n` (only 1), `response_format` (only `b64_json`) |
| answer | the audio file, written as it is produced | `{"created", "data":[{"b64_json"}], "seed", "usage":{"images","megapixels"}}` |
| 400 codes | `input_too_long`, `invalid_voice`, `unsupported_format`, `invalid_speed` | `prompt_too_long`, `unsupported_size`, `unsupported_n`, `unsupported_response_format`, `unsupported_format` |

Both answer `404 model_not_found` for a model of another kind (the message
names the endpoint that serves it; the chat endpoints answer the same way
for a speech or image model) and `422 invalid_input` when the runtime
itself refuses the input. `usage.megapixels` is exact (1024x1024 is
1.048576). The audio's `Content-Type` is that of the format asked for,
and a failure after the first bytes closes the connection mid-transfer. An image's steps and guidance are the model's
and cannot be set. Closing the connection cancels the generation.

Real image models do not run under llama.cpp: they need their own
**runtime family** (stable-diffusion.cpp's server), enabled per node in
the config; see [Runtime families](docs/config.md#runtime-families).
Speech models run under llama.cpp itself (`llama-server` from tag b12494
serves Kokoro-82M); see
[Speech under llama.cpp](docs/config.md#speech-under-llamacpp).

To serve a **real model**,
point the daemon at a llama-server binary and a model catalog:

```toml
# ~/.teraflock/config.toml
[runtime]
kind = "llamacpp"
llama_server_path = "/opt/homebrew/bin/llama-server"

[models]
manifest_path = "/path/to/catalog.yaml"   # teraflock/models format; artifact_url
                                          # may be a local file:///... (C:/... on Windows)
default = "llama-3.1-8b-instruct-q4_k_m"
```

Downloads land in `<data_dir>/models/`: a single-file model as
`<id>.gguf`; a sharded model (catalog `parts`) or one with a vision
projector (`mmproj`) in its own `<id>/` directory under the upstream file
names (`<name>-00001-of-0000N.gguf` ... and `mmproj-*.gguf`), because
llama-server discovers the sibling shards from the name of part 1, which
it is given as `-m`, and takes the projector via `--mmproj`. Every file is
verified against its own pinned sha256 as it arrives; shards download one
at a time, resume individually, and a finished shard is never fetched
twice. `models.json` next to them is the daemon's index.

Then watch it work:

```sh
tera dashboard        # gorgeous terminal dashboard: tok/s sparkline, earnings ticker
tera dashboard --web  # browser dashboard (prints the auth token to paste)
tera status           # one-shot status
tera doctor           # why is this node not serving? checks that change nothing, each with its fix
tera logs -f          # follow the daemon's log ring (same source as the dashboards)
tera chat             # streaming REPL against the node's own model (SSH boxes, headless nodes)
echo "hi" | tera chat -m <id>   # one-shot: answers once and exits (scriptable)
tera limits --serve idle-only   # resource policy
tera models pull <id>           # download a catalog model (progress bar, resumes)
tera models load <id>           # load / unload / default — the daemon does the work
scripts/smoke.sh      # the whole Phase 0 exit criterion as a script
```

## Use it from your agent tooling

`tera mcp` is a local [MCP](https://modelcontextprotocol.io) server over
stdio: Claude Code, Claude Desktop and Cursor can chat with the models on
this node and manage them, through the same loopback API and token as the
CLI. No port is opened; the client spawns `tera` as you.

```sh
claude mcp add --scope user teraflock -- tera mcp   # Claude Code
tera mcp --describe                                 # the 6 tools + 3 resources
```

Config for Claude Desktop and Cursor, the macOS PATH gotcha, and
troubleshooting: [docs/mcp.md](docs/mcp.md). Tools that speak the OpenAI
API instead need only `OPENAI_BASE_URL=http://127.0.0.1:7777/v1` (above).

## Joining the mesh

The hosted mesh is live: a node dials out to `tunnel.teraflock.ai:443` over
mTLS and serves requests that arrive at `api.teraflock.ai`. Any account at
[app.teraflock.com](https://app.teraflock.com) can connect a machine:

```sh
tera login                     # opens app.teraflock.com/connect: sign in, press "Connect this computer"
tera login --claim-code CODE   # no browser (SSH, scripts): the code that page shows
tera up                        # install + start the service (launchd / systemd --user / Windows logon task)
tera dashboard                 # watch it serve
```

**Linux, headless / over SSH:** the service is a `systemd --user` unit,
which systemd stops when your last session ends. `tera up` runs
`loginctl enable-linger` for you so the node survives logout; if that
needs a password (polkit), `tera up` still succeeds and prints the hint —
run `sudo loginctl enable-linger $USER` once. `tera down` never disables
lingering.

With the daemon running, `tera login` has it enroll on the spot. Otherwise
it stores the claim code (plus, for the browser flow, the PKCE verifier
that makes the code redeemable from this machine only) and on its next
start the daemon exchanges it for a 30-day client certificate from the mesh CA (rotated automatically in
its last 7 days) and then holds one outbound session to the coordinator.
The defaults already point at the hosted coordinator, the published
runtime manifest and the model catalog, so a fresh install needs no config
file. The coordinator may ask the node to download and serve catalog
models that fit the budget you set with `tera limits` — every such
placement is reported in `tera dashboard` and the activity feed, and
`mesh_managed = false` turns it off.

### When a node is not serving

`tera doctor` runs a fixed list of checks and prints one line for each:
pass, warning or fail, with a plain explanation and, when something is
wrong, the command that fixes it. It goes in the order you would debug by
hand:

1. **Install**: `tera` and `flockd` are both present and the same version,
   and the configuration loads.
2. **Service**: the launchd agent, systemd user unit or Windows logon task
   is installed and running. On Linux it also checks lingering, without
   which the node stops when you log out.
3. **Daemon**: the local API answers with this install's token, and what
   the daemon says it is doing. A node that is paused because you are at
   the keyboard, on battery or outside its schedule is working as
   configured; the line says so and names the `tera limits` flag that
   changes it. A node that stays at "starting" or does not come up gets the
   reason: another program on the port (by name), a refused claim code, a
   full disk, a runtime that does not start.
4. **Enrollment**: the node is claimed, as which node, and when its client
   certificate expires.
5. **Mesh**: DNS, TCP and a TLS handshake to the coordinator, whether
   the running daemon's own session looks alive, whether this machine's
   clock is right, and which proxy the service uses.
6. **Hardware and runtime**: the CPU, memory and GPUs as detected, the
   accelerator lanes in order of preference, and which llama-server build
   the pinned manifest has for this machine. When that build is already
   downloaded, doctor starts it for a moment: a build that cannot run here
   (an OS that is too old, a CPU without AVX2, a missing library) or finds
   no GPU (an old driver) fails the check with the reason.
7. **Models**: the default model, what is loaded, and free disk space.
8. **Requests**: one small request to each kind of model that is loaded
   (chat, embedding, decision, speech, image). It loads and downloads
   nothing; the kinds it did not try are named.
9. **Update**: whether a newer `flockd` is out, or required by the mesh.

```sh
tera doctor          # the report; exit status 1 when a check failed
tera doctor --json   # the same as an array of {id, title, status, detail, remedy}
tera doctor --bundle # also write a zip file to send along when you ask for help
```

`tera doctor` changes nothing. It installs nothing, restarts nothing and
writes no configuration. Its network traffic is the runtime manifest, the
date of the server that holds it, and one TLS handshake with the
coordinator, to which it presents no certificate: the node key is never
opened. A check that does not apply (the mesh check on a
standalone node, the update check while the daemon is down) is reported as
skipped, with the reason. Warnings leave the exit status at 0.

`--bundle` writes `teraflock-doctor-<time>.zip` in the current directory
(`-o <file>` chooses another place). It holds the report, the end of the
daemon's log, `config.toml` and `limits.toml`, the list of models, the
service definition, and facts about the OS, CPU, GPU and drivers. It works
while the daemon is down. The node key, the certificate, the local API
token and claim codes are never added; tokens, passwords and keys are
removed from every file, and your home directory is written as `~`. The
node id is in it. Look through it before you send it to anyone.

If `tera` is not on your PATH, run it by its full path. The desktop app
installs `tera` and `flockd` in `~/.teraflock/bin`, which is not on PATH,
so there it is `~/.teraflock/bin/tera doctor`; the fixes `tera doctor`
prints are spelled with that full path.

### Residential ISP terms

Many residential internet plans have terms that restrict running
"servers" or "commercial" services on the connection. Read yours before
you enroll. What a Teraflock node actually does on the network:

- It opens **one outbound, client-initiated mTLS connection** to
  `tunnel.teraflock.ai:443` and does all of its work over it. It never
  listens on a public port, never needs port forwarding, and is not
  reachable from the internet — the only listener is the loopback
  dashboard on `localhost:7777`.
- The traffic is tokens, not media. A completion token is a few bytes,
  so a node serving flat out for an hour moves on the order of tens of
  megabytes, not gigabytes; while idle the tunnel exchanges a keepalive
  ping about every 20 seconds. The one large transfer is the one-time
  **model download** (a few GB to tens of GB per model, from the
  `teraflock-downloads` S3 bucket, and only while on AC power by default).
- We have not yet published measured per-day totals from a production
  node; when we have them, they will go here.

Whether that fits your plan is between you and your ISP: **you are
responsible for complying with your own ISP's terms of service**, and
Teraflock does not represent that any particular ISP permits it. This is
a description of the daemon's behaviour, not legal advice.

## Resource governance promises

The whole project dies if the daemon ever makes your machine feel slow, so
these are hard rules, enforced by the governor and its test suite:

| promise | mechanism |
|---|---|
| never serve while you're using the machine | `serve = idle-only` (default), input-idle detection; a locked screen counts as idle immediately (macOS, Linux) |
| get out of the way *fast* | instant-yield: in-flight requests drain-or-cancel within `yield_grace` (2s default) |
| never drain your battery | `serve_on_battery = false` by default |
| never cook your laptop | `max_temp_celsius` pause threshold (Linux thermal zones; no temperature source on macOS or Windows yet, so it is inert there) |
| you set the schedule | `serve = scheduled` + windows like `22:00-08:00` |
| clean exit | `curl -fsSL https://teraflock.ai/uninstall.sh \| sh` removes everything (`tera uninstall --purge` removes the service and its data, not the programs) |

## Hardware support

Detection runs once at boot (`internal/hardware`) and picks the
accelerator the runtime artifact is fetched for. Nothing here needs cgo or
a vendor SDK: the daemon reads sysfs / shells out to the vendor tool.

| platform | GPU detection | accel |
|---|---|---|
| macOS (Apple Silicon) | `system_profiler`; unified memory counts as VRAM | `metal` |
| Linux, NVIDIA | `nvidia-smi` CSV | `cuda12` |
| Linux, AMD | sysfs (`/sys/class/drm/card*/device`, amdgpu driver) for id/VRAM, `pci.ids` for the retail name, `rocm-smi` (optional) to enrich | `rocm` |
| Linux, any GPU with a Vulkan driver | `libvulkan.so.1` + a hardware ICD in `/usr/share/vulkan/icd.d` (RADV/AMDVLK, NVIDIA, ANV; lavapipe does not count) | `vulkan` (secondary lane) |
| Linux, no usable GPU | — | `cpu-avx2` (amd64) / `cpu` |
| Windows, NVIDIA | `nvidia-smi` CSV | `cuda12` |
| Windows, other adapters | `Win32_VideoController` (listed; no VRAM/accel until a Windows Vulkan lane exists) | `cpu-avx2` |

NVIDIA cards older than the RTX 20-series / GTX 16-series (compute
capability below 7.5: GTX 10-series, Volta) cannot run the published CUDA
build. A box with only such cards is taken off the `cuda12` lane at
detection, serves on `vulkan` when the NVIDIA Vulkan driver is installed
and on the CPU build otherwise, and logs why; `tera doctor` shows the
card's driver version and compute capability with the same explanation.
Drivers too old to report the capability are left on `cuda12`, as before.

Intel Macs are not supported: no llama-server build is published for
darwin/amd64, and `tera up` refuses to install a service that could never
load a model (`tera doctor` reports the same). The macOS binaries stay
universal, so the CLI itself runs there.

The `accel` column is what the profile reports; the build that actually
runs is the first lane of the preference chain
**`cuda12` > `rocm` > `vulkan` > `cpu-avx2`/`cpu`** that the pinned
runtime manifest publishes (`hardware.AccelPreference`). An AMD box with
Mesa's RADV therefore serves on `vulkan` until a ROCm build ships, and
`tera status` / `GET /api/v1/status` (`runtime_accel`) show which lane is
live. The daemon logs `runtime accel selected accel=… reason=…` on the
first model load.

AMD notes: a mixed NVIDIA+AMD box serves on CUDA (NVIDIA is probed first);
APUs whose VRAM carveout is under 2 GB are logged at debug and the node is
placed as CPU-only; an AMD card with no `amdgpu` driver bound is logged
and skipped. Whether a matching runtime build is published is a separate
question (`tera up` preflight says so before installing the service);
ROCm/Vulkan lanes are tracked in [teraflock/runtimes](https://github.com/teraflock/runtimes).

## Architecture

```
OpenAI SDKs ──▶ localhost:7777/v1 ─┐
tera CLI/TUI ─▶ /api/v1 ───────────┼─▶ engine ─▶ governor ─▶ runtime (llama-server subprocess / mock)
web dashboard ▶ / (go:embed) ──────┘        ▲
coordinator ◀── mTLS tunnel (outbound only) ┘   (in-process fake coordinator in --standalone)
```

More in [docs/architecture.md](docs/architecture.md). Protocol contracts
live in [teraflock/proto](https://github.com/teraflock/proto)
(`flock.tunnel.v1`, `flock.types.v1`).

## Development

`flockd` expects the proto repo as a **sibling checkout** (there's a
`replace github.com/teraflock/proto => ../proto` in `go.mod`):

```
teraflock/
├── proto/    git clone https://github.com/teraflock/proto
└── flockd/    this repo
```

```sh
go build ./... && go vet ./... && go test ./...   # everything
scripts/smoke.sh                                  # end-to-end standalone check
cd web && npm install && npm run build            # rebuild the dashboard
```

Note: `web/dist/` is **committed on purpose** so `go build` works from a
fresh clone without Node installed (it's embedded via `go:embed`). Rebuild
it when you touch `web/src`.

`make build|test|lint|smoke` is the canonical interface (`make build`
regenerates the management API from `api/openapi.yaml` first — never edit
`internal/localapi/gen/` by hand); a `justfile` mirrors the same verbs.
`make lint` installs and runs the lint policy CI gates on: revive with the
strict `revive.toml` (a verbatim copy of control-plane's canonical one —
change it there first), staticcheck, bodyclose + noctx, and govulncheck.

### Verifying a release

`checksums.txt` lists the SHA-256 of every archive and Linux package, and
`checksums.txt.sigstore.json` is its signature (from 0.6.3 on). Save the
Teraflock release key as `teraflock-release.pub`:

```
-----BEGIN PUBLIC KEY-----
MFkwEwYHKoZIzj0CAQYIKoZIzj0DAQcDQgAEW24PNaVshWhqlboDdqx0SjJJF5QG
vl4fl1HGx8Aw+Zu6FsrrXVYveDsizVLBYJrujeIxnnblvIn6c04vx4iJVg==
-----END PUBLIC KEY-----
```

Then, in the folder with the downloaded files, check the signature with
[cosign](https://docs.sigstore.dev/cosign/system_config/installation/) and
the files against the list:

```sh
cosign verify-blob --bundle checksums.txt.sigstore.json --key teraflock-release.pub checksums.txt
sha256sum -c --ignore-missing checksums.txt   # macOS: shasum -a 256 -c --ignore-missing checksums.txt
```

The macOS installer package is not in the list. Apple's signature covers
it: `pkgutil --check-signature teraflock_<version>_darwin_all.pkg`.

### Release signing

Tags are released by the `release` job in `.github/workflows/ci.yml`
(goreleaser). Four signing legs are wired and each keys on its own
secrets, so a tag publishes unsigned until the keys exist and signed the
moment they do — no config change in this repo:

| leg | tool | needs |
|---|---|---|
| macOS Developer ID + notarization of `flockd`/`tera` | `rcodesign` (Linux job) | `APPLE_CERTIFICATE` (base64 .p12), `APPLE_CERTIFICATE_PASSWORD`, `APPLE_API_KEY_ID`, `APPLE_API_ISSUER`, `APPLE_API_KEY` (base64 .p8) |
| macOS installer `.pkg`: Developer ID **Installer** signature, notarized, stapled; the cask then installs it | `pkgbuild` + `rcodesign` (the `pkg` job, on a Mac) | the macOS leg above, plus `APPLE_INSTALLER_CERTIFICATE` (base64 .p12 of the *Installer* certificate — a different type from the Application one), `APPLE_INSTALLER_CERTIFICATE_PASSWORD` |
| Windows Authenticode on `flockd.exe`/`tera.exe` | `jsign` + Azure Trusted Signing | secrets `AZURE_TENANT_ID`, `AZURE_CLIENT_ID`, `AZURE_CLIENT_SECRET`; variables `AZURE_SIGNING_ENDPOINT`, `AZURE_SIGNING_ACCOUNT`, `AZURE_SIGNING_PROFILE` |
| the same leg, fallback backend (`AZURE_SIGNING_BACKEND=keyvault`) | `jsign` + an OV certificate in Azure Key Vault | the same three secrets; variables `AZURE_SIGNING_BACKEND`, `AZURE_KEYVAULT_NAME`, `AZURE_KEYVAULT_CERT` (optional `AZURE_KEYVAULT_TSA_URL`) |
| cosign bundle over `checksums.txt` | `cosign` | variable `COSIGN_MODE=keyless` or `COSIGN_MODE=kms` + `COSIGN_KMS_KEY` (+ `AWS_ROLE_TO_ASSUME`) |

The `SIGNING_REQUIRED` variable turns "skip when missing" into "fail when
missing": `true` requires every leg, `macos,cosign` a subset. Secrets that
are present are always used, and a signing or notarization failure always
fails the job, so a published release is never half-signed; the release
notes state what was signed and how to verify it. Policy and scripts:
`scripts/release/` (`lib.sh` is the contract). Contributors without keys
build the same way as before:

```sh
goreleaser check
goreleaser release --snapshot --skip=publish,sign
```

### Windows signing fallback: an OV certificate in Key Vault

Only needed if Azure will not validate the organization for Trusted Signing
(teraflock/docs#37). The CA must accept a key generated in Azure Key Vault
Premium; ask before buying. The key is created in the vault's HSM and cannot be
exported.

```sh
VAULT=<globally-unique-name>
az keyvault create -g <resource-group> -n $VAULT -l eastus --sku premium --enable-purge-protection true
VAULT_ID=$(az keyvault show -n $VAULT --query id -o tsv)

# you, to create the certificate; then CI, to sign with it
az role assignment create --scope $VAULT_ID --role "Key Vault Certificates Officer" \
  --assignee "$(az ad signed-in-user show --query id -o tsv)"
for role in "Key Vault Crypto User" "Key Vault Certificate User"; do
  az role assignment create --scope $VAULT_ID --role "$role" --assignee "$AZURE_CLIENT_ID"
done

cat > policy.json <<'JSON'
{
  "issuerParameters": { "name": "Unknown" },
  "keyProperties": { "keyType": "RSA-HSM", "keySize": 3072, "exportable": false, "reuseKey": false },
  "secretProperties": { "contentType": "application/x-pem-file" },
  "x509CertificateProperties": {
    "subject": "CN=<legal name>, O=<legal name>, L=<city>, S=<state>, C=US",
    "keyUsage": ["digitalSignature"],
    "ekus": ["1.3.6.1.5.5.7.3.3"],
    "validityInMonths": 12
  }
}
JSON
az keyvault certificate create --vault-name $VAULT -n codesign --policy @policy.json
# the CSR body for the CA, without its BEGIN/END CERTIFICATE REQUEST lines
az keyvault certificate pending show --vault-name $VAULT -n codesign --query csr -o tsv
# once the CA has issued it
az keyvault certificate pending merge --vault-name $VAULT -n codesign --file issued.p7b
```

Then set `AZURE_KEYVAULT_NAME`, `AZURE_KEYVAULT_CERT=codesign` and, last,
`AZURE_SIGNING_BACKEND=keyvault`. Renewals reuse the name, so only the
create, CSR and merge steps repeat. To go back, delete `AZURE_SIGNING_BACKEND`.

## Roadmap

- [x] **Phase 0 — single-node vertical slice.** Hardware detection,
  supervised runtime, model manager, governor with instant-yield, OpenAI
  endpoint on localhost, TUI + web dashboards, fake coordinator.
  *Exit criterion met: `OPENAI_BASE_URL=http://localhost:7777/v1` works
  with the OpenAI SDKs (`scripts/smoke.sh`).*
- [x] **Phase 1 — mesh MVP.** Hosted coordinator (`tunnel.teraflock.ai`),
  enrollment with one-shot claim codes + mTLS and cert rotation,
  heterogeneous nodes behind the hosted gateway (`api.teraflock.ai`),
  coordinator-driven model placement under the operator's budget. Still
  open: QUIC transport (the tunnel is gRPC over H2/TLS).
- [x] **Phase 2 — money.** Double-entry ledger, prepaid credits, earnings
  accrual + 7-day escrow, slashing.
- [ ] **Phase 3 — trust (partial).** Canary duplication, timing envelopes,
  reputation and slashing are live. The daemon answers fingerprint
  challenges, but real expected-output sets are not generated yet, so
  fingerprint verification is not active on the hosted mesh.
- [ ] **Phase 4 — product (partial).** Batch API and the hosted console
  ([app.teraflock.com](https://app.teraflock.com)) shipped; redemption
  moves credits but the payout leg is a stub; signed auto-update of the
  daemon is open.

What's implemented vs stubbed, in detail: [docs/HANDOFF.md](docs/HANDOFF.md).

## License

Apache-2.0. The daemon runs on machines we don't control; you deserve to
read every line of what it does.
