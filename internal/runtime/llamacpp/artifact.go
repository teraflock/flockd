// Package llamacpp adapts a supervised llama-server subprocess to the
// runtime.Runtime interface (SPEC §A1.3: subprocess, never cgo).
package llamacpp

import (
	"archive/tar"
	"bytes"
	"compress/gzip"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"os"
	"path"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"time"
)

// ArtifactManifest mirrors teraflock/runtimes manifests/schema.json: one
// manifest per runtime_build_id, published alongside the tarballs. The
// build id participates in the fingerprint trust tuple
// (model_sha, quant, runtime_build_id) — SPEC §2.2. Fields the daemon does
// not act on (upstream_tag, created_at, …) are ignored rather than
// modelled, so a manifest format addition never requires a daemon release.
type ArtifactManifest struct {
	RuntimeBuildID string     `json:"runtime_build_id"`
	Artifacts      []Artifact `json:"artifacts"`
}

type Artifact struct {
	OS     string `json:"os"`    // darwin|linux|windows
	Arch   string `json:"arch"`  // arm64|amd64
	Accel  string `json:"accel"` // metal|cuda12|rocm|vulkan|cpu-avx2
	URL    string `json:"url"`
	SHA256 string `json:"sha256"` // of the tarball
	Size   int64  `json:"size_bytes"`
	// CosignSignatureURL is the detached `cosign sign-blob` signature over
	// the tarball: a bare base64 DER ECDSA signature over its SHA-256
	// (.sig) or a Sigstore bundle carrying the same (.sigstore.json); see
	// trust.go. Verified against the pinned key before anything is
	// unpacked; optional until every published manifest carries one
	// (runtime.require_signature).
	CosignSignatureURL string `json:"cosign_signature_url"`
	// CosignCertificateURL is modelled because the runtimes schema defines
	// it, but unused: key-mode signatures have no certificate, and a
	// certificate served by the artifact host proves nothing on its own.
	// Only a keyless (Fulcio) custody decision would make it load-bearing;
	// see trust.go.
	CosignCertificateURL string `json:"cosign_certificate_url"`
}

// Trust stamps (.tarball.verified): the policy under which an extracted
// build was trusted. A cached extract is reused only when its stamp
// satisfies the current policy, so a build unpacked under sha256-only
// is re-fetched and signature-verified once require_signature flips.
const (
	trustSHA256Only = "sha256-only"
	trustCosign     = "cosign"

	stampSHA256   = ".tarball.sha256"
	stampVerified = ".tarball.verified"
)

// Fetcher downloads, SHA-verifies, signature-verifies and unpacks the
// pinned build of a runtime: llama-server, or the server binary of
// another runtime family (Family, Binary). The manifest format, the
// sha256 and signature checks, the trust stamps and the cache are the
// same for every family.
type Fetcher struct {
	// Family is the runtime family this Fetcher serves; "" is llama.cpp.
	// Another family's builds are published under their own manifest
	// (.../runtimes/<family>/manifest.json) and cached under
	// CacheDir/<family>/, so two families can never collide on a build id.
	Family string
	// Binary is the base name of the family's server executable inside
	// the tarball, without ".exe"; "" is llama-server.
	Binary string
	// Sidecars are base-name patterns (path.Match) of further files a
	// family's tarball carries beside the binary and cannot run without
	// (a shared library it links). They are covered by the same tarball
	// sha256 and signature as the binary. Unused by llama.cpp.
	Sidecars []string

	// ManifestURL points at the ArtifactManifest JSON. Required unless
	// BinaryPath overrides fetching entirely.
	ManifestURL string
	// BinaryPath, when set, skips download and uses an existing binary
	// (config runtime.llama_server_path).
	BinaryPath string
	CacheDir   string // e.g. <data_dir>/runtimes
	HTTPClient *http.Client

	// SigningKeyPEM is the resolved public key (PKIX PEM) that artifact and
	// manifest signatures are verified against (config
	// runtime.artifact_signing_key). nil falls back to the daemon's
	// embedded pin (trust.go); when that is empty too there is no verifier
	// and signatures cannot be checked.
	SigningKeyPEM []byte
	// RequireSignature refuses manifests and artifacts that advertise no
	// cosign signature, refuses cached extracts trusted by sha256 only, and
	// refuses to run at all without a pinned key (config
	// runtime.require_signature).
	RequireSignature bool
	// Log receives the one-time trust warnings and the "runtime signature
	// verified" line; nil uses slog.Default().
	Log *slog.Logger

	warnUnsignedOnce   sync.Once
	warnNoVerifierOnce sync.Once
}

// Preflight checks that a runtime binary is *resolvable* for this
// (GOOS, GOARCH) and accelerator chain without actually downloading the
// tarball. Used by `tera up` to refuse installing a service unit that
// would crash-loop on first start when the pinned catalog has no build
// for this machine. Returns nil when either f.BinaryPath is present on
// disk or f.ManifestURL advertises a matching artifact (cpu fallback
// included, same rule as Ensure) that satisfies the signature policy.
func (f *Fetcher) Preflight(ctx context.Context, accels ...string) error {
	_, err := f.Resolve(ctx, accels...)
	return err
}

// Resolve reports which build EnsureSelection would run for the
// accelerator chain, without downloading or unpacking anything: the
// configured local binary, or the manifest's pick for this (GOOS, GOARCH)
// under the signature policy. It is the read-only half of EnsureSelection
// (`tera up` preflight, `tera doctor`). Selection.Path is set only when
// that build is already usable on disk: the local binary, or an extract of
// the picked build in CacheDir that EnsureSelection would reuse as is.
func (f *Fetcher) Resolve(ctx context.Context, accels ...string) (Selection, error) {
	sel, art, err := f.resolve(ctx, accels...)
	if err != nil || art == nil {
		return sel, err
	}
	if f.CacheDir != "" {
		if path, _, ok := f.cachedExtract(sel.BuildID, *art); ok {
			sel.Path = path
		}
	}
	return sel, nil
}

// resolve is the shared, network-only front of Resolve and
// EnsureSelection. art is nil for a configured local binary (the
// Selection is then complete); otherwise it is the manifest's pick and
// Selection.Path is still empty.
func (f *Fetcher) resolve(ctx context.Context, accels ...string) (Selection, *Artifact, error) {
	if f.BinaryPath != "" {
		if _, err := os.Stat(f.BinaryPath); err != nil {
			return Selection{}, nil, f.errorf("configured %s: %w", f.binaryPathKey(), err)
		}
		return Selection{Path: f.BinaryPath, BuildID: localBinaryBuildID, Reason: "configured " + f.binaryPathKey()}, nil, nil
	}
	if f.ManifestURL == "" {
		if f.llama() {
			return Selection{}, nil, errNoRuntimeConfigured
		}
		return Selection{}, nil, f.errorf("no runtime binary available: set runtime.families.%s.binary_path to an existing %s binary or runtime.families.%s.artifact_manifest_url to a pinned build manifest", f.Family, f.binaryName(), f.Family)
	}
	man, err := f.fetchManifest(ctx)
	if err != nil {
		return Selection{}, nil, err
	}
	art, err := man.pick(runtime.GOOS, runtime.GOARCH, accels...)
	if err != nil {
		return Selection{}, nil, f.retag(err)
	}
	if err := f.checkAdvertisedSignature(art); err != nil {
		return Selection{}, nil, err
	}
	return Selection{
		BuildID: man.RuntimeBuildID,
		Accel:   art.Accel,
		Reason:  pickReason(runtime.GOOS, runtime.GOARCH, accels, art.Accel),
	}, &art, nil
}

// cachedExtract looks for a verified extract of art in CacheDir. The
// stored SHA is of the tarball, not the binary, so reuse is gated on a
// stamp written after a verified extract. ok is true only when the extract
// was trusted under a policy at least as strict as today's; trust is
// reported whenever an extract is present, for the re-fetch log line.
func (f *Fetcher) cachedExtract(buildID string, art Artifact) (path, trust string, ok bool) {
	dir := f.buildDir(buildID)
	path = filepath.Join(dir, f.binaryName())
	sha, err := os.ReadFile(filepath.Join(dir, stampSHA256))
	if err != nil || strings.TrimSpace(string(sha)) != art.SHA256 {
		return path, "", false
	}
	if _, err := os.Stat(path); err != nil {
		return path, "", false
	}
	trust = readTrustStamp(dir)
	return path, trust, !f.RequireSignature || trust == trustCosign
}

// localBinaryBuildID is the build id reported for runtime.llama_server_path.
const localBinaryBuildID = "local-binary"

// ErrNoBuild marks a manifest that publishes no build this OS/arch can
// run (not even a CPU one), as opposed to a manifest that could not be
// fetched or trusted. Test with errors.Is.
var ErrNoBuild = errors.New("llamacpp: no runtime build for this platform")

// noBuildError carries pick's message and matches ErrNoBuild.
type noBuildError struct{ msg string }

func (e *noBuildError) Error() string { return e.msg }

// Is makes errors.Is(err, ErrNoBuild) true.
func (*noBuildError) Is(target error) bool { return target == ErrNoBuild }

var errNoRuntimeConfigured = fmt.Errorf("llamacpp: no runtime binary available: set runtime.llama_server_path to an existing llama-server binary or runtime.artifact_manifest_url to a pinned build manifest")

var errNoSigningKey = errors.New("llamacpp: runtime.require_signature is true but no runtime signing key is pinned: set runtime.artifact_signing_key to the publisher's public key (PEM), or use a daemon release that embeds the Teraflock key (SPEC §A3 Key custody, teraflock/docs#34)")

// Selection is the llama-server build Ensure resolved for this node.
type Selection struct {
	Path    string
	BuildID string
	// Accel is the backend of the build actually chosen — the first entry
	// of the requested chain the manifest publishes, or the CPU build.
	// Empty for a configured local binary (runtime.llama_server_path),
	// whose backend the daemon cannot know.
	Accel string
	// Reason says why that build was chosen, for the "runtime accel
	// selected" log line: "preferred", "no cuda12 artifact for linux/amd64",
	// "configured llama_server_path".
	Reason string
}

// Ensure returns the path to a verified llama-server binary and its build
// id for the accelerator chain (hardware.AccelPreference order: the first
// accel with a published build wins, then the CPU build).
func (f *Fetcher) Ensure(ctx context.Context, accels ...string) (path, buildID string, err error) {
	sel, err := f.EnsureSelection(ctx, accels...)
	return sel.Path, sel.BuildID, err
}

// EnsureSelection is Ensure plus which accel the build actually is.
func (f *Fetcher) EnsureSelection(ctx context.Context, accels ...string) (Selection, error) {
	sel, art, err := f.resolve(ctx, accels...)
	if err != nil || art == nil {
		return sel, err
	}
	path, trust, ok := f.cachedExtract(sel.BuildID, *art)
	sel.Path = path
	if ok {
		return sel, nil
	}
	if trust != "" {
		f.log().Info("cached runtime was trusted by sha256 only; re-fetching to verify its signature",
			"runtime_build_id", sel.BuildID, "cached_trust", trust)
	}
	if err := f.fetchAndUnpack(ctx, *art, filepath.Dir(path), sel.BuildID); err != nil {
		return Selection{}, err
	}
	return sel, nil
}

// readTrustStamp reports the policy an extract in dir was trusted under.
// Extracts from before the stamp existed count as sha256-only.
func readTrustStamp(dir string) string {
	b, err := os.ReadFile(filepath.Join(dir, stampVerified))
	if err != nil {
		return trustSHA256Only
	}
	if s := strings.TrimSpace(string(b)); s == trustCosign {
		return trustCosign
	}
	return trustSHA256Only
}

// checkAdvertisedSignature enforces the require_signature half of the
// policy that needs no network: a manifest that advertises no signature
// for the chosen build is refused outright. Shared by Preflight (so
// `tera up` reports it before installing a unit) and EnsureSelection.
func (f *Fetcher) checkAdvertisedSignature(a Artifact) error {
	if f.RequireSignature && a.CosignSignatureURL == "" {
		return f.errorf("manifest advertises no cosign signature for %s/%s %s (%s); refusing (runtime.require_signature=true)", a.OS, a.Arch, a.Accel, a.URL)
	}
	return nil
}

// verifier resolves the pinned key: the config override first, then the
// embedded release pin. (nil, nil) means no key is pinned at all.
func (f *Fetcher) verifier() (*Verifier, error) {
	pemBytes := f.SigningKeyPEM
	if len(pemBytes) == 0 && embeddedRuntimeSigningKeyPEM != "" {
		pemBytes = []byte(embeddedRuntimeSigningKeyPEM)
	}
	if len(pemBytes) == 0 {
		return nil, nil
	}
	return ParseVerifier(pemBytes)
}

func (f *Fetcher) log() *slog.Logger {
	if f.Log != nil {
		return f.Log
	}
	return slog.Default()
}

func (f *Fetcher) client() *http.Client {
	if f.HTTPClient != nil {
		return f.HTTPClient
	}
	return &http.Client{Timeout: 10 * time.Minute}
}

// fetchManifest downloads and decodes the manifest. When a key is pinned
// it also fetches `<manifest-url>.sig` and verifies the manifest body
// against it, so a swapped manifest cannot point at an attacker's tarball
// no matter what that tarball's own signature says. 404 and 403 (S3's
// answer for a missing key) mean "unsigned manifest": fatal under
// RequireSignature, tolerated otherwise.
func (f *Fetcher) fetchManifest(ctx context.Context) (*ArtifactManifest, error) {
	v, err := f.verifier()
	if err != nil {
		return nil, err
	}
	if v == nil && f.RequireSignature {
		return nil, errNoSigningKey
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodGet, f.ManifestURL, nil)
	if err != nil {
		return nil, f.errorf("manifest request: %w", err)
	}
	resp, err := f.client().Do(req)
	if err != nil {
		return nil, f.errorf("fetch manifest: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, f.errorf("fetch manifest: unexpected status %s", resp.Status)
	}
	body, err := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if err != nil {
		return nil, f.errorf("read manifest: %w", err)
	}

	if v != nil {
		sig, present, err := f.fetchSignature(ctx, f.ManifestURL+".sig", true)
		if err != nil {
			return nil, f.errorf("manifest signature: %w", err)
		}
		switch {
		case present:
			digest := sha256.Sum256(body)
			if err := v.Verify(digest[:], sig); err != nil {
				return nil, f.errorf("manifest signature invalid: %w (refusing to run unverified runtime)", err)
			}
			f.log().Debug("runtime manifest signature verified", "url", f.ManifestURL)
		case f.RequireSignature:
			return nil, f.errorf("manifest at %s has no signature (%s.sig missing); refusing (runtime.require_signature=true)", f.ManifestURL, f.ManifestURL)
		default:
			f.log().Debug("runtime manifest is unsigned; trusting its artifact sha256 pins only", "url", f.ManifestURL)
		}
	}

	var m ArtifactManifest
	if err := json.NewDecoder(bytes.NewReader(body)).Decode(&m); err != nil {
		return nil, f.errorf("decode manifest: %w", err)
	}
	if m.RuntimeBuildID == "" || len(m.Artifacts) == 0 {
		return nil, f.errorf("manifest at %s has no runtime_build_id/artifacts (wrong URL or format?)", f.ManifestURL)
	}
	return &m, nil
}

// fetchSignature GETs a detached .sig (bounded read). With optional set,
// 404/403 report (nil, false, nil) instead of an error; any other
// non-200 status is an error either way.
func (f *Fetcher) fetchSignature(ctx context.Context, url string, optional bool) (sig []byte, present bool, err error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return nil, false, fmt.Errorf("request %s: %w", url, err)
	}
	resp, err := f.client().Do(req)
	if err != nil {
		return nil, false, fmt.Errorf("fetch %s: %w", url, err)
	}
	defer resp.Body.Close()
	if optional && (resp.StatusCode == http.StatusNotFound || resp.StatusCode == http.StatusForbidden) {
		return nil, false, nil
	}
	if resp.StatusCode != http.StatusOK {
		return nil, false, fmt.Errorf("fetch %s: unexpected status %s", url, resp.Status)
	}
	sig, err = io.ReadAll(io.LimitReader(resp.Body, maxSignatureBytes+1))
	if err != nil {
		return nil, false, fmt.Errorf("read %s: %w", url, err)
	}
	if len(sig) > maxSignatureBytes {
		return nil, false, fmt.Errorf("%s is larger than %d bytes, not a signature", url, maxSignatureBytes)
	}
	return sig, true, nil
}

// verifyArtifactSignature applies the artifact half of the trust policy
// to a tarball whose sha256 already matched the manifest, and returns the
// trust stamp to record for the extract. digest is that sha256 — the
// exact bytes cosign sign-blob signed.
func (f *Fetcher) verifyArtifactSignature(ctx context.Context, a Artifact, digest []byte, buildID string) (string, error) {
	v, err := f.verifier()
	if err != nil {
		return "", err
	}
	if a.CosignSignatureURL == "" {
		if f.RequireSignature {
			return "", f.checkAdvertisedSignature(a)
		}
		f.warnUnsignedOnce.Do(func() {
			f.log().Warn("runtime artifact advertises no cosign signature; trusting sha256 only (set runtime.require_signature=true to refuse unsigned builds)",
				"runtime_build_id", buildID, "url", a.URL)
		})
		return trustSHA256Only, nil
	}
	if v == nil {
		if f.RequireSignature {
			return "", errNoSigningKey
		}
		f.warnNoVerifierOnce.Do(func() {
			f.log().Warn("runtime artifact is signed but no verifier is pinned (docs#34); trusting sha256 only",
				"runtime_build_id", buildID, "signature_url", a.CosignSignatureURL)
		})
		return trustSHA256Only, nil
	}
	sig, _, err := f.fetchSignature(ctx, a.CosignSignatureURL, false)
	if err != nil {
		return "", f.errorf("artifact signature invalid: %w (refusing to run unverified runtime)", err)
	}
	if err := v.Verify(digest, sig); err != nil {
		return "", f.errorf("artifact signature invalid: %w (refusing to run unverified runtime)", err)
	}
	f.log().Info("runtime signature verified", "runtime_build_id", buildID, "accel", a.Accel)
	return trustCosign, nil
}

// pick walks the accelerator chain in order and returns the first
// published build for this OS/arch; the CPU build (cpu-avx2 or cpu) is the
// implicit last entry, so a chain whose GPU lanes are all unpublished
// still resolves. Error only when not even a CPU build exists.
func (m *ArtifactManifest) pick(goos, goarch string, accels ...string) (Artifact, error) {
	var cpuFallback *Artifact
	for i, a := range m.Artifacts {
		if a.OS == goos && a.Arch == goarch && isCPUAccel(a.Accel) && cpuFallback == nil {
			cpuFallback = &m.Artifacts[i]
		}
	}
	for _, accel := range accels {
		for _, a := range m.Artifacts {
			if a.OS == goos && a.Arch == goarch && a.Accel == accel {
				return a, nil
			}
		}
	}
	if cpuFallback != nil {
		return *cpuFallback, nil
	}
	return Artifact{}, &noBuildError{fmt.Sprintf("llamacpp: manifest %s has no build for %s/%s accel=%s", m.RuntimeBuildID, goos, goarch, strings.Join(accels, ">"))}
}

func isCPUAccel(accel string) bool { return accel == "cpu" || accel == "cpu-avx2" }

// pickReason explains a pick for the log: which preferred lanes were
// skipped because the manifest does not publish them.
func pickReason(goos, goarch string, accels []string, chosen string) string {
	var skipped []string
	for _, a := range accels {
		if a == chosen {
			break
		}
		if !isCPUAccel(a) {
			skipped = append(skipped, a)
		}
	}
	if len(skipped) == 0 {
		return "preferred"
	}
	return fmt.Sprintf("no %s artifact for %s/%s", strings.Join(skipped, "/"), goos, goarch)
}

// fetchAndUnpack downloads the tarball, verifies its SHA-256, verifies its
// cosign signature per the trust policy, and only then extracts
// llama-server (plus LICENSE/BUILDINFO, and on Windows any *.dll the build
// needs) into dir. The tarball layout is
// llama-server-<tag>-<os>-<arch>-<accel>/{llama-server,LICENSE.llama.cpp,BUILDINFO}
// plus, for lanes that cannot link their GPU runtime statically, DLLs
// beside the binary; entries are extracted by basename to fixed paths, so
// hostile archive paths cannot escape dir.
func (f *Fetcher) fetchAndUnpack(ctx context.Context, a Artifact, dir, buildID string) error {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return f.errorf("mkdir: %w", err)
	}
	// A previous extract's trust stamp must not outlive it: drop it before
	// anything in dir changes so an interrupted re-fetch counts as
	// sha256-only at most.
	_ = os.Remove(filepath.Join(dir, stampVerified))

	req, err := http.NewRequestWithContext(ctx, http.MethodGet, a.URL, nil)
	if err != nil {
		return f.errorf("artifact request: %w", err)
	}
	resp, err := f.client().Do(req)
	if err != nil {
		return f.errorf("download artifact: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return f.errorf("download artifact: unexpected status %s", resp.Status)
	}

	// Stage the whole tarball first: nothing is unpacked before the hash
	// over the complete file matches the manifest.
	tarball := filepath.Join(dir, ".download.tar.gz")
	out, err := os.OpenFile(tarball, os.O_CREATE|os.O_TRUNC|os.O_WRONLY, 0o644)
	if err != nil {
		return f.errorf("create temp: %w", err)
	}
	h := sha256.New()
	_, cpErr := io.Copy(io.MultiWriter(out, h), resp.Body)
	closeErr := out.Close()
	if cpErr != nil {
		_ = os.Remove(tarball)
		return f.errorf("write artifact: %w", cpErr)
	}
	if closeErr != nil {
		return f.errorf("close artifact: %w", closeErr)
	}
	digest := h.Sum(nil)
	got := hex.EncodeToString(digest)
	if got != a.SHA256 {
		_ = os.Remove(tarball)
		return f.errorf("artifact sha256 mismatch: got %s want %s (refusing to run unverified runtime)", got, a.SHA256)
	}
	// The signature covers the tarball digest, so it is checked here —
	// after the hash matched the manifest and before a single byte is
	// unpacked.
	trust, err := f.verifyArtifactSignature(ctx, a, digest, buildID)
	if err != nil {
		_ = os.Remove(tarball)
		return err
	}
	if err := f.extract(tarball, dir); err != nil {
		_ = os.Remove(tarball)
		return err
	}
	_ = os.Remove(tarball)
	// Stamps last: the sha256 stamp's presence means "verified tarball,
	// complete extract"; the trust stamp records under which policy.
	if err := os.WriteFile(filepath.Join(dir, stampVerified), []byte(trust+"\n"), 0o644); err != nil {
		return f.errorf("write trust stamp: %w", err)
	}
	if err := os.WriteFile(filepath.Join(dir, stampSHA256), []byte(a.SHA256+"\n"), 0o644); err != nil {
		return f.errorf("write verify stamp: %w", err)
	}
	return nil
}

// extractRuntime unpacks the known members of a llama.cpp runtimes
// tarball into dir.
func extractRuntime(tarball, dir string) error {
	return (&Fetcher{}).extract(tarball, dir)
}

// extract unpacks the known members of the family's tarball into dir:
// the binary, its licence and build info, and the libraries it cannot
// run without.
func (f *Fetcher) extract(tarball, dir string) error {
	file, err := os.Open(tarball)
	if err != nil {
		return err
	}
	defer file.Close()
	gz, err := gzip.NewReader(file)
	if err != nil {
		return f.errorf("artifact is not gzip: %w", err)
	}
	defer gz.Close()

	found := false
	libs := 0
	tr := tar.NewReader(gz)
	for {
		hdr, err := tr.Next()
		if err == io.EOF {
			break
		}
		if err != nil {
			return f.errorf("read tar: %w", err)
		}
		if hdr.Typeflag != tar.TypeReg {
			continue
		}
		var dest string
		var mode os.FileMode
		base := filepath.Base(hdr.Name)
		switch {
		case base == f.binaryName():
			dest, mode, found = filepath.Join(dir, f.binaryName()), 0o755, true
		case f.isNotice(base):
			dest, mode = filepath.Join(dir, base), 0o644
		case isWindowsDLL(base) || f.isSidecar(base):
			// NVIDIA ships no static cuBLAS for Windows, so the CUDA
			// tarball must carry cublas64_12.dll and cublasLt64_12.dll
			// beside the exe; dropping them leaves a binary that cannot
			// start (teraflock/flockd#45, teraflock/runtimes#3). A DLL
			// next to the exe is loaded by that exe, so it is exactly as
			// trusted as the exe — and it is covered by the same tarball
			// sha256 and signature, which is what makes this acceptable.
			// The same holds for the libraries another family names as
			// sidecars.
			if libs++; libs > maxRuntimeDLLs {
				return f.errorf("tarball carries more than %d DLLs", maxRuntimeDLLs)
			}
			dest, mode = filepath.Join(dir, base), 0o644
		default:
			continue
		}
		w, err := os.OpenFile(dest, os.O_CREATE|os.O_TRUNC|os.O_WRONLY, mode)
		if err != nil {
			return f.errorf("extract %s: %w", filepath.Base(hdr.Name), err)
		}
		_, cpErr := io.Copy(w, tr) //nolint:gosec // size bounded by verified tarball
		if closeErr := w.Close(); cpErr != nil || closeErr != nil {
			return f.errorf("extract %s: copy=%v close=%v", filepath.Base(hdr.Name), cpErr, closeErr)
		}
	}
	if !found {
		return f.errorf("tarball contains no %s", f.binaryName())
	}
	return nil
}

// maxRuntimeDLLs bounds what a tarball can drop next to the binary. The
// CUDA lane needs two; the cap is defence in depth behind the sha256 and
// signature checks, not the primary control.
const maxRuntimeDLLs = 16

// isWindowsDLL reports whether a tar member is a DLL this platform should
// keep. Only on Windows: a Linux or macOS node has no use for one, and the
// narrower rule keeps the tarball contract tight.
func isWindowsDLL(base string) bool {
	if runtime.GOOS != "windows" {
		return false
	}
	return strings.EqualFold(filepath.Ext(base), ".dll")
}

func binaryName() string { return exeName("llama-server") }

// exeName is a server binary's file name on this platform.
func exeName(base string) string {
	if runtime.GOOS == "windows" {
		return base + ".exe"
	}
	return base
}

// llama reports whether this Fetcher serves llama.cpp, the family every
// Fetcher served before there were others.
func (f *Fetcher) llama() bool { return f.Family == "" || f.Family == "llamacpp" }

// tag opens the Fetcher's errors: the family it failed for.
func (f *Fetcher) tag() string {
	if f.llama() {
		return "llamacpp"
	}
	return f.Family
}

func (f *Fetcher) errorf(format string, a ...any) error {
	return fmt.Errorf(f.tag()+": "+format, a...)
}

// retag renames a llama.cpp-worded error from code shared by every
// family, keeping what it matches (ErrNoBuild).
func (f *Fetcher) retag(err error) error {
	var nb *noBuildError
	if f.llama() || !errors.As(err, &nb) {
		return err
	}
	return &noBuildError{msg: f.Family + strings.TrimPrefix(nb.msg, "llamacpp")}
}

// binaryName is the family's server executable on this platform.
func (f *Fetcher) binaryName() string {
	if f.Binary == "" {
		return binaryName()
	}
	return exeName(f.Binary)
}

// binaryPathKey is the config key that names a local binary.
func (f *Fetcher) binaryPathKey() string {
	if f.llama() {
		return "llama_server_path"
	}
	return "runtime.families." + f.Family + ".binary_path"
}

// buildDir is where a build is unpacked: CacheDir/<build id> for
// llama.cpp, as it always was, and CacheDir/<family>/<build id> for any
// other family.
func (f *Fetcher) buildDir(buildID string) string {
	if f.llama() {
		return filepath.Join(f.CacheDir, buildID)
	}
	return filepath.Join(f.CacheDir, f.Family, buildID)
}

// isNotice reports whether a tar member is a licence or build-info file
// to keep beside the binary. llama.cpp's tarball has exactly two; another
// family's licence files are whatever its upstream calls them.
func (f *Fetcher) isNotice(base string) bool {
	if base == "BUILDINFO" {
		return true
	}
	if f.llama() {
		return base == "LICENSE.llama.cpp"
	}
	return strings.HasPrefix(base, "LICENSE") || strings.HasPrefix(base, "NOTICE")
}

// isSidecar reports whether a tar member is one of the family's sidecars.
func (f *Fetcher) isSidecar(base string) bool {
	for _, pattern := range f.Sidecars {
		if ok, _ := path.Match(pattern, base); ok {
			return true
		}
	}
	return false
}
