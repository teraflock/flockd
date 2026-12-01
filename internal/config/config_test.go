package config

import (
	"crypto/ed25519"
	"crypto/rand"
	"crypto/x509"
	"crypto/x509/pkix"
	"encoding/pem"
	"fmt"
	"math/big"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestDefaultsValid(t *testing.T) {
	if err := Default().Validate(); err != nil {
		t.Fatalf("defaults must validate: %v", err)
	}
}

func TestLoadTOMLAndEnv(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "config.toml")
	tomlBody := `
data_dir = "/tmp/flocktest"

[governor]
serve_policy = "always"
yield_grace = "5s"

[local_api]
listen = "127.0.0.1:8811"

[models]
pin = ["llama-3.1-8b-instruct-q4_k_m"]
`
	if err := os.WriteFile(path, []byte(tomlBody), 0o600); err != nil {
		t.Fatal(err)
	}
	t.Setenv("FLOCKD_LOCAL_API__LISTEN", "127.0.0.1:9999")
	t.Setenv("FLOCKD_RUNTIME__KIND", "mock")

	cfg, err := Load(path)
	if err != nil {
		t.Fatal(err)
	}
	if cfg.DataDir != "/tmp/flocktest" {
		t.Errorf("data_dir = %q", cfg.DataDir)
	}
	if cfg.Governor.ServePolicy != "always" {
		t.Errorf("serve_policy = %q", cfg.Governor.ServePolicy)
	}
	if cfg.Governor.YieldGrace != 5*time.Second {
		t.Errorf("yield_grace = %v", cfg.Governor.YieldGrace)
	}
	// env overrides file
	if cfg.LocalAPI.Listen != "127.0.0.1:9999" {
		t.Errorf("listen = %q", cfg.LocalAPI.Listen)
	}
	if cfg.Runtime.Kind != "mock" {
		t.Errorf("runtime.kind = %q", cfg.Runtime.Kind)
	}
	if len(cfg.Models.Pin) != 1 {
		t.Errorf("pin = %v", cfg.Models.Pin)
	}
	// untouched default survives
	if cfg.Budget.MaxVRAMPercent != 80 {
		t.Errorf("max_vram_percent = %d", cfg.Budget.MaxVRAMPercent)
	}
}

func TestValidateRejectsBadPolicy(t *testing.T) {
	c := Default()
	c.Governor.ServePolicy = "sometimes"
	if err := c.Validate(); err == nil {
		t.Fatal("expected error for bad serve_policy")
	}
}

func TestLimitsOverlayRoundTrip(t *testing.T) {
	dir := t.TempDir()
	cfgPath := filepath.Join(dir, "config.toml")
	// dir contains raw backslashes on Windows (t.TempDir()); %q escapes them
	// the way TOML basic strings require, unlike naive quote-wrapping.
	data := fmt.Sprintf("data_dir = %q\n[governor]\nserve_policy = \"idle-only\"\n", dir)
	if err := os.WriteFile(cfgPath, []byte(data), 0o600); err != nil {
		t.Fatal(err)
	}

	// Without an overlay, config.toml wins.
	cfg, err := Load(cfgPath)
	if err != nil {
		t.Fatal(err)
	}
	if cfg.Governor.ServePolicy != "idle-only" {
		t.Fatalf("serve_policy = %q", cfg.Governor.ServePolicy)
	}

	// SaveLimits then reload: the overlay wins.
	if err := SaveLimits(dir, Governor{
		ServePolicy:    "always",
		IdleAfter:      90 * time.Second,
		YieldGrace:     3 * time.Second,
		ServeOnBattery: true,
		MaxTempCelsius: 85,
		Schedule:       []string{"22:00-08:00"},
	}, LiveLimits{MeshManaged: false, MaxDiskMB: 12345, RetentionDays: 14, IdleUnloadS: 600, MaxRAMMB: 8192}, LimitsExtra{}); err != nil {
		t.Fatal(err)
	}
	cfg, err = Load(cfgPath)
	if err != nil {
		t.Fatal(err)
	}
	g := cfg.Governor
	if g.ServePolicy != "always" || g.IdleAfter != 90*time.Second || g.YieldGrace != 3*time.Second ||
		!g.ServeOnBattery || g.MaxTempCelsius != 85 || len(g.Schedule) != 1 || g.Schedule[0] != "22:00-08:00" {
		t.Fatalf("overlay not applied: %+v", g)
	}
	// The mesh_managed switch rides the same overlay (default is on).
	if cfg.Models.MeshManaged {
		t.Fatal("overlay mesh_managed=false not applied")
	}
	if cfg.Models.MaxDiskMB != 12345 || cfg.Models.RetentionDays != 14 || cfg.Models.IdleUnloadS != 600 || cfg.Budget.MaxRAMMB != 8192 {
		t.Fatalf("overlay model/budget limits not applied: %+v %+v", cfg.Models, cfg.Budget)
	}
}

func TestRuntimeSigningKeys(t *testing.T) {
	dir := t.TempDir()
	keyFile := filepath.Join(dir, "runtime-signing.pub")
	const pemKey = "-----BEGIN PUBLIC KEY-----\nMFkwEwYHKoZIzj0CAQYIKoZIzj0DAQcDQgAE\n-----END PUBLIC KEY-----\n"
	if err := os.WriteFile(keyFile, []byte(pemKey), 0o600); err != nil {
		t.Fatal(err)
	}

	// Defaults: no pin override (the embedded key is the pin), signatures
	// required (flockd#25 stage 2).
	def := Default()
	if def.Runtime.ArtifactSigningKey != "" || !def.Runtime.RequireSignature {
		t.Fatalf("defaults: key=%q require=%v", def.Runtime.ArtifactSigningKey, def.Runtime.RequireSignature)
	}
	if b, err := def.Runtime.ArtifactSigningKeyPEM(); err != nil || b != nil {
		t.Fatalf("unset key resolves to (%q, %v), want (nil, nil)", b, err)
	}

	// TOML: path form.
	path := filepath.Join(dir, "config.toml")
	body := fmt.Sprintf("[runtime]\nartifact_signing_key = %q\nrequire_signature = true\n", keyFile)
	if err := os.WriteFile(path, []byte(body), 0o600); err != nil {
		t.Fatal(err)
	}
	cfg, err := Load(path)
	if err != nil {
		t.Fatal(err)
	}
	if !cfg.Runtime.RequireSignature {
		t.Error("require_signature not loaded")
	}
	if b, err := cfg.Runtime.ArtifactSigningKeyPEM(); err != nil || string(b) != pemKey {
		t.Errorf("path form resolved to (%q, %v)", b, err)
	}

	// Env: inline PEM form (double-underscore section separator), and it
	// overrides the file.
	t.Setenv("FLOCKD_RUNTIME__ARTIFACT_SIGNING_KEY", pemKey)
	t.Setenv("FLOCKD_RUNTIME__REQUIRE_SIGNATURE", "false")
	cfg, err = Load(path)
	if err != nil {
		t.Fatal(err)
	}
	if cfg.Runtime.RequireSignature {
		t.Error("env must override require_signature")
	}
	if b, err := cfg.Runtime.ArtifactSigningKeyPEM(); err != nil || !strings.HasPrefix(string(b), "-----BEGIN PUBLIC KEY-----") || !strings.HasSuffix(string(b), "-----END PUBLIC KEY-----\n") {
		t.Errorf("inline form resolved to (%q, %v)", b, err)
	}

	// A missing file is a load-time error, not a silent "no pin".
	cfg.Runtime.ArtifactSigningKey = filepath.Join(dir, "missing.pub")
	if _, err := cfg.Runtime.ArtifactSigningKeyPEM(); err == nil || !strings.Contains(err.Error(), "artifact_signing_key") {
		t.Errorf("missing key file: want error naming the key, got %v", err)
	}
}

// testCAPEM is a self-signed CA certificate for the tunnel.ca_cert tests.
func testCAPEM(t *testing.T) []byte {
	t.Helper()
	pub, priv, err := ed25519.GenerateKey(rand.Reader)
	if err != nil {
		t.Fatal(err)
	}
	tmpl := &x509.Certificate{
		SerialNumber:          big.NewInt(1),
		Subject:               pkix.Name{CommonName: "test mesh CA"},
		NotBefore:             time.Now().Add(-time.Hour),
		NotAfter:              time.Now().Add(time.Hour),
		IsCA:                  true,
		BasicConstraintsValid: true,
		KeyUsage:              x509.KeyUsageCertSign,
	}
	der, err := x509.CreateCertificate(rand.Reader, tmpl, tmpl, pub, priv)
	if err != nil {
		t.Fatal(err)
	}
	return pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: der})
}

func TestTunnelCACert(t *testing.T) {
	caPEM := testCAPEM(t)
	dir := t.TempDir()
	caPath := filepath.Join(dir, "mesh-ca.pem")
	if err := os.WriteFile(caPath, caPEM, 0o600); err != nil {
		t.Fatal(err)
	}

	c := Default()
	if got, err := c.Tunnel.CACertPEM(); err != nil || got != nil {
		t.Fatalf("unset: %q, %v; want nil, nil", got, err)
	}
	// A file path resolves to the file's contents.
	c.Tunnel.CACert = caPath
	if got, err := c.Tunnel.CACertPEM(); err != nil || string(got) != string(caPEM) {
		t.Fatalf("path: %q, %v", got, err)
	}
	if err := c.Validate(); err != nil {
		t.Fatalf("validate with a CA file: %v", err)
	}
	// Inline PEM is used as-is.
	c.Tunnel.CACert = "\n" + string(caPEM) + "\n"
	if got, err := c.Tunnel.CACertPEM(); err != nil || string(got) != strings.TrimSpace(string(caPEM)) {
		t.Fatalf("inline: %q, %v", got, err)
	}
	if err := c.Validate(); err != nil {
		t.Fatalf("validate with inline CA: %v", err)
	}
	// A pinned CA that cannot be used fails validation rather than being
	// ignored — the setting exists for a coordinator system roots reject.
	c.Tunnel.CACert = filepath.Join(dir, "missing.pem")
	if err := c.Validate(); err == nil || !strings.Contains(err.Error(), "tunnel.ca_cert") {
		t.Fatalf("missing file: %v", err)
	}
	garbage := filepath.Join(dir, "garbage.pem")
	if err := os.WriteFile(garbage, []byte("not a certificate\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	c.Tunnel.CACert = garbage
	if err := c.Validate(); err == nil || !strings.Contains(err.Error(), "tunnel.ca_cert") {
		t.Fatalf("garbage file: %v", err)
	}
	c.Tunnel.CACert = "-----BEGIN CERTIFICATE-----\nbm9wZQ==\n-----END CERTIFICATE-----\n"
	if err := c.Validate(); err == nil {
		t.Fatal("inline garbage accepted")
	}

	// Round trip through the file and the environment.
	cfgPath := filepath.Join(dir, "config.toml")
	if err := os.WriteFile(cfgPath, []byte("[tunnel]\nca_cert = \""+filepath.ToSlash(caPath)+"\"\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	cfg, err := Load(cfgPath)
	if err != nil {
		t.Fatal(err)
	}
	if filepath.ToSlash(cfg.Tunnel.CACert) != filepath.ToSlash(caPath) {
		t.Errorf("ca_cert from toml = %q, want %q", cfg.Tunnel.CACert, caPath)
	}
	t.Setenv("FLOCKD_TUNNEL__CA_CERT", string(caPEM))
	cfg, err = Load(cfgPath)
	if err != nil {
		t.Fatal(err)
	}
	if cfg.Tunnel.CACert != string(caPEM) {
		t.Errorf("env did not override ca_cert: %q", cfg.Tunnel.CACert)
	}
	t.Setenv("FLOCKD_TUNNEL__CA_CERT", filepath.Join(dir, "missing.pem"))
	if _, err := Load(cfgPath); err == nil {
		t.Fatal("Load accepted an unreadable tunnel.ca_cert")
	}
}

func TestDefaultModelNoneMeansNothing(t *testing.T) {
	for _, in := range []string{"none", "None", " NONE ", ""} {
		if got := NormalizeDefaultModel(in); got != "" {
			t.Fatalf("NormalizeDefaultModel(%q) = %q, want empty", in, got)
		}
	}
	if got := NormalizeDefaultModel("llama-3.2-3b-instruct-q4_k_m"); got != "llama-3.2-3b-instruct-q4_k_m" {
		t.Fatalf("real id changed: %q", got)
	}
	dir := t.TempDir()
	path := filepath.Join(dir, "config.toml")
	if err := os.WriteFile(path, []byte("data_dir = \""+strings.ReplaceAll(dir, `\`, `\\`)+"\"\n[models]\ndefault = \"none\"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	cfg, err := Load(path)
	if err != nil {
		t.Fatal(err)
	}
	if cfg.Models.Default != "" {
		t.Fatalf("models.default = %q after \"none\", want empty", cfg.Models.Default)
	}
}

// The flockd#55 settings ride the overlay only once they were set through
// the API: an unset one leaves config.toml in charge, a set one overrides
// it, and LoadLimitsExtra reports exactly which are held.
func TestLimitsExtraOverlay(t *testing.T) {
	dir := t.TempDir()
	cfgPath := filepath.Join(dir, "config.toml")
	toml := "data_dir = \"" + filepath.ToSlash(dir) + "\"\n" +
		"[budget]\nmax_concurrent = 4\n[runtime]\nmax_context = 4096\n[models]\nexclude = [\"a\"]\ndefault = \"from-file\"\n"
	if err := os.WriteFile(cfgPath, []byte(toml), 0o600); err != nil {
		t.Fatal(err)
	}
	g := Default().Governor
	g.Schedule = []string{}
	ll := LiveLimits{MeshManaged: true, MaxDiskMB: 1}

	// Nothing set through the API: config.toml decides, the overlay holds none.
	if err := SaveLimits(dir, g, ll, LimitsExtra{}); err != nil {
		t.Fatal(err)
	}
	cfg, err := Load(cfgPath)
	if err != nil {
		t.Fatal(err)
	}
	if cfg.Budget.MaxConcurrent != 4 || cfg.Runtime.MaxContext != 4096 || cfg.Models.Default != "from-file" || len(cfg.Models.Exclude) != 1 {
		t.Fatalf("config.toml values lost: %+v %+v %+v", cfg.Budget, cfg.Runtime, cfg.Models)
	}
	if e, err := LoadLimitsExtra(dir); err != nil || e != (LimitsExtra{}) {
		t.Fatalf("empty overlay extra = %+v %v", e, err)
	}

	// Set through the API: limits.toml overrides config.toml.
	two, ctx, minCtx, pin, vram := 2, 8192, 2048, 0, 70
	none, auth, lvl := "", true, "debug"
	ex := []string{}
	extra := LimitsExtra{MaxConcurrent: &two, MinConcurrent: &two, MaxContext: &ctx, MinContext: &minCtx, ContextLength: &pin,
		MaxVRAMPercent: &vram, Exclude: &ex, DefaultModel: &none, RequireAuthV1: &auth, LogLevel: &lvl}
	if err := SaveLimits(dir, g, ll, extra); err != nil {
		t.Fatal(err)
	}
	cfg, err = Load(cfgPath)
	if err != nil {
		t.Fatal(err)
	}
	if cfg.Budget.MaxConcurrent != 2 || cfg.Budget.MaxVRAMPercent != 70 || cfg.Runtime.MaxContext != 8192 ||
		cfg.Runtime.MinContext != 2048 || cfg.Runtime.ContextLength != 0 || len(cfg.Models.Exclude) != 0 ||
		cfg.Models.Default != "" || !cfg.LocalAPI.RequireAuthV1 || cfg.Log.Level != "debug" {
		t.Fatalf("overlay did not override: %+v %+v %+v %+v %+v", cfg.Budget, cfg.Runtime, cfg.Models, cfg.LocalAPI, cfg.Log)
	}
	got, err := LoadLimitsExtra(dir)
	if err != nil {
		t.Fatal(err)
	}
	if cfg.Budget.MinConcurrent != 2 || got.MinConcurrent == nil || *got.MinConcurrent != 2 {
		t.Fatalf("min_concurrent overlay: cfg=%d extra=%v", cfg.Budget.MinConcurrent, got.MinConcurrent)
	}
	if got.MaxConcurrent == nil || *got.MaxConcurrent != 2 || got.MaxContext == nil || *got.MaxContext != 8192 ||
		got.MinContext == nil || *got.MinContext != 2048 || got.ContextLength == nil || *got.ContextLength != 0 ||
		got.MaxVRAMPercent == nil || *got.MaxVRAMPercent != 70 || got.Exclude == nil || len(*got.Exclude) != 0 ||
		got.DefaultModel == nil || *got.DefaultModel != "" || got.RequireAuthV1 == nil || !*got.RequireAuthV1 ||
		got.LogLevel == nil || *got.LogLevel != "debug" {
		t.Fatalf("LoadLimitsExtra = %+v", got)
	}
	// A partial set carries only what it holds.
	if err := SaveLimits(dir, g, ll, LimitsExtra{MaxConcurrent: &two}); err != nil {
		t.Fatal(err)
	}
	got, _ = LoadLimitsExtra(dir)
	if got.MaxConcurrent == nil || got.MaxContext != nil || got.Exclude != nil || got.LogLevel != nil {
		t.Fatalf("partial overlay = %+v", got)
	}
	if e, err := LoadLimitsExtra(t.TempDir()); err != nil || e != (LimitsExtra{}) {
		t.Fatalf("no overlay file = %+v %v", e, err)
	}
}

// A config.toml line that limits.toml overrides is reported, so start-up
// can say which lines of config.toml are not the values in force. The
// laptop ran for weeks with `max_concurrent = 4` in config.toml and 16 in
// force, because the app had saved "auto" to limits.toml.
func TestLoadReportsKeysShadowedByLimits(t *testing.T) {
	dir := t.TempDir()
	cfgPath := filepath.Join(dir, "config.toml")
	data := fmt.Sprintf("data_dir = %q\n[governor]\nserve_policy = \"always\"\nidle_after = \"2m\"\n[budget]\nmax_concurrent = 4\n", dir)
	if err := os.WriteFile(cfgPath, []byte(data), 0o600); err != nil {
		t.Fatal(err)
	}
	cfg, err := Load(cfgPath)
	if err != nil {
		t.Fatal(err)
	}
	if len(cfg.Shadowed) != 0 {
		t.Fatalf("no overlay, nothing shadowed: %+v", cfg.Shadowed)
	}

	// Same serve_policy, the same idle_after spelled differently, a
	// different max_concurrent, and a key config.toml does not set.
	overlay := "[governor]\nserve_policy = \"always\"\nidle_after = \"2m0s\"\n[models]\nmax_disk_mb = 61440\n[budget]\nmax_concurrent = 0\n"
	if err := os.WriteFile(LimitsPath(dir), []byte(overlay), 0o600); err != nil {
		t.Fatal(err)
	}
	cfg, err = Load(cfgPath)
	if err != nil {
		t.Fatal(err)
	}
	if cfg.Budget.MaxConcurrent != 0 {
		t.Fatalf("limits.toml should win: max_concurrent = %d", cfg.Budget.MaxConcurrent)
	}
	want := []ShadowedKey{{Key: "budget.max_concurrent", ConfigValue: "4", LimitsValue: "0"}}
	if fmt.Sprint(cfg.Shadowed) != fmt.Sprint(want) {
		t.Fatalf("shadowed = %+v, want %+v", cfg.Shadowed, want)
	}
}

// Runtime families beyond llama.cpp are enabled per family: a table under
// [runtime.families], empty or with a local binary or its own manifest.
func TestRuntimeFamilies(t *testing.T) {
	if got := Default().Runtime.Families; len(got) != 0 {
		t.Fatalf("no family is enabled by default, got %v", got)
	}
	// The mock's image takes long enough to watch its progress in a demo.
	if got := Default().Runtime.MockImageDelay; got != 2*time.Second {
		t.Errorf("default mock_image_delay = %s, want 2s", got)
	}
	dir := t.TempDir()
	path := filepath.Join(dir, "config.toml")
	body := `
data_dir = "` + filepath.ToSlash(dir) + `"

[runtime]
mock_image_delay = "250ms"

[runtime.families.kokoro]

[runtime.families.sdcpp]
binary_path = "/opt/sd/sd-server"

[runtime.families.other]
artifact_manifest_url = "https://builds.example.test/other/manifest.json"
`
	if err := os.WriteFile(path, []byte(body), 0o600); err != nil {
		t.Fatal(err)
	}
	t.Setenv("FLOCKD_RUNTIME__FAMILIES__FROMENV__BINARY_PATH", "/opt/env/server")
	cfg, err := Load(path)
	if err != nil {
		t.Fatal(err)
	}
	fams := cfg.Runtime.Families
	if len(fams) != 4 {
		t.Fatalf("families = %+v, want kokoro (an empty table enables it), sdcpp, other and fromenv", fams)
	}
	if _, ok := fams["kokoro"]; !ok {
		t.Error("an empty [runtime.families.kokoro] table did not enable the family")
	}
	if fams["sdcpp"].BinaryPath != "/opt/sd/sd-server" || fams["fromenv"].BinaryPath != "/opt/env/server" {
		t.Errorf("binary paths: %+v", fams)
	}
	if cfg.Runtime.MockImageDelay != 250*time.Millisecond {
		t.Errorf("mock_image_delay = %s", cfg.Runtime.MockImageDelay)
	}

	// The manifest of a family is published beside llama.cpp's unless
	// the family names its own.
	for name, want := range map[string]string{
		"kokoro": "https://teraflock-downloads.s3.amazonaws.com/runtimes/kokoro/manifest.json",
		"sdcpp":  "https://teraflock-downloads.s3.amazonaws.com/runtimes/sdcpp/manifest.json",
		"other":  "https://builds.example.test/other/manifest.json",
	} {
		if got := cfg.Runtime.FamilyManifestURL(name); got != want {
			t.Errorf("manifest URL of %s = %q, want %q", name, got, want)
		}
	}
	// A self-hosted llama.cpp manifest with another layout gives nothing
	// to derive from.
	custom := cfg.Runtime
	custom.ArtifactManifestURL = "https://internal.example.test/llama-builds.json"
	if got := custom.FamilyManifestURL("kokoro"); got != "" {
		t.Errorf("derived %q from a manifest URL of another shape", got)
	}
	if got := custom.FamilyManifestURL("other"); got != "https://builds.example.test/other/manifest.json" {
		t.Errorf("a family's own manifest URL = %q", got)
	}
}

func TestRuntimeFamilyNamesAreValidated(t *testing.T) {
	for _, name := range []string{"llamacpp", "mock", "Kokoro", "sd cpp", "../x", "-x", ""} {
		cfg := Default()
		cfg.Runtime.Families = map[string]RuntimeFamily{name: {}}
		if err := cfg.Validate(); err == nil || !strings.Contains(err.Error(), "runtime.families") {
			t.Errorf("family %q: err = %v", name, err)
		}
	}
	cfg := Default()
	cfg.Runtime.Families = map[string]RuntimeFamily{"kokoro": {}, "sd-cpp_2": {}}
	if err := cfg.Validate(); err != nil {
		t.Errorf("valid names refused: %v", err)
	}
	cfg.Runtime.MockImageDelay = -time.Second
	if err := cfg.Validate(); err == nil {
		t.Error("a negative mock_image_delay validated")
	}
}
