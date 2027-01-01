package main

import (
	"archive/zip"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"unicode/utf16"
)

func readZip(t *testing.T, file string) map[string]string {
	t.Helper()
	zr, err := zip.OpenReader(file)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = zr.Close() }()
	out := map[string]string{}
	for _, f := range zr.File {
		r, err := f.Open()
		if err != nil {
			t.Fatal(err)
		}
		raw, err := io.ReadAll(r)
		if err != nil {
			t.Fatal(err)
		}
		out[strings.TrimPrefix(f.Name, "teraflock-doctor/")] = string(raw)
	}
	return out
}

func utf16LE(s string) []byte {
	out := []byte{0xFF, 0xFE}
	for _, u := range utf16.Encode([]rune(s)) {
		out = append(out, byte(u), byte(u>>8))
	}
	return out
}

// Secrets of every sort in every place the bundle reads from, on a node
// whose daemon keeps failing at start-up: none of them lands in the
// archive, and the log and the configuration do.
func TestBundleHasTheLogAndNoSecret(t *testing.T) {
	env, d := healthyEnv(t)
	d.statusErr = daemonDownErr()
	env.logs = stubLogs("flockd: listen tcp 127.0.0.1:7777: bind: address already in use\n")
	home := t.TempDir()
	env.home, env.goos = home, runtime.GOOS
	env.dataDir = filepath.Join(home, ".teraflock")
	env.cfgPath = filepath.Join(env.dataDir, "config.toml")
	env.cfg.Log.File = filepath.Join(home, "other.log")

	const (
		token    = "flock_0123456789abcdef0123456789abcdef"
		claim    = "WXYZ-7788-claim"
		verifier = "verifier-abcdefghijklmnop"
		nodeKey  = "MC4CAQAwBQYDK2VwBCIEIHsecretnodekey"
		certKey  = "MIIEsecretcertificatebody"
		password = "hunter2hunter2"
		signed   = "deadbeefsignature"
		apiKey   = "sk-live-aaaabbbbccccdddd"
	)
	secrets := []string{token, claim, verifier, nodeKey, certKey, password, signed, apiKey, filepath.Base(home) + "/"}
	pem := "-----BEGIN PRIVATE KEY-----\n" + nodeKey + "\n-----END PRIVATE KEY-----\n"
	write := func(name, text string) {
		p := filepath.Join(home, name)
		if err := os.MkdirAll(filepath.Dir(p), 0o700); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, []byte(text), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	write(".teraflock/local_api_token", token+"\n")
	write(".teraflock/claim_code", claim+"\n")
	write(".teraflock/claim_verifier", verifier+"\n")
	write(".teraflock/node.key", pem)
	write(".teraflock/node_creds.pem", "-----BEGIN CERTIFICATE-----\n"+certKey+"\n-----END CERTIFICATE-----\n")
	write(".teraflock/flockd.log", "level=INFO msg=start data="+home+"/.teraflock\n"+
		"level=WARN msg=enrolling code "+claim+" verifier="+verifier+"\n"+
		"Authorization: Bearer "+token+"\n"+pem+
		"level=WARN msg=proxy url=http://ada:"+password+"@proxy:3128/\n"+
		"level=WARN msg=get url=https://host/f?X-Amz-Signature="+signed+"&x=1\n"+
		"flockd: listen tcp 127.0.0.1:7777: bind: address already in use\n")
	write("other.log", "api_key="+apiKey+" done\n")
	write(".teraflock/config.toml", "[local_api]\nlisten = \"127.0.0.1:7777\"\napi_token = \""+password+"\"\n")
	write(".teraflock/limits.toml", "max_concurrent = 2\n")
	write(".teraflock/models/models.json", `{"m":{"path":"`+home+`/.teraflock/models/m.gguf"}}`)
	t.Setenv("TERA_TOKEN", "")

	src := bundleSources{
		journal: func(context.Context) (string, error) {
			return "journal: claim " + claim + " token=" + password + "\n", nil
		},
		service: func(context.Context) []bundleFile {
			return []bundleFile{{"service/flockd.task.xml", utf16LE("<Arguments>--claim-code " + claim + " --token " + password + "</Arguments><Command>flockd</Command>")}}
		},
		system: func(context.Context) []string {
			return []string{"os: TestOS 1", "HTTPS_PROXY=http://u:" + password + "@p:1"}
		},
	}
	file := filepath.Join(t.TempDir(), "b.zip")
	results := runDoctor(t.Context(), env, doctorChecks())
	size, err := saveBundle(t.Context(), env, results, src, file)
	if err != nil || size == 0 {
		t.Fatalf("saveBundle: %d, %v", size, err)
	}

	got := readZip(t, file)
	for name, text := range got {
		for _, s := range secrets {
			if strings.Contains(text, s) {
				t.Errorf("%s contains %q:\n%s", name, s, text)
			}
		}
	}
	for name, want := range map[string]string{
		"README.txt": "support bundle", "doctor.txt": "Another program uses the port", "machine.txt": "os: TestOS 1",
		"logs/flockd.log": "address already in use", "logs/journal.log": "journal: claim", "logs/configured.log": "done",
		"config/config.toml": "listen = \"127.0.0.1:7777\"", "config/limits.toml": "max_concurrent = 2",
		"models.json": "~/.teraflock/models/m.gguf", "files.txt": "node.key", "service/flockd.task.xml": "<Command>flockd</Command>",
	} {
		if !strings.Contains(got[name], want) {
			t.Errorf("%s lacks %q:\n%s", name, want, got[name])
		}
	}
	if _, ok := got["status.json"]; ok {
		t.Error("a daemon that is down has a status")
	}
	var parsed []doctorResult
	if err := json.Unmarshal([]byte(got["doctor.json"]), &parsed); err != nil || len(parsed) != len(results) {
		t.Errorf("doctor.json: %d results, %v", len(parsed), err)
	}

	if fi, err := os.Stat(file); err != nil || (runtime.GOOS != "windows" && fi.Mode().Perm() != 0o600) {
		t.Errorf("mode = %v, %v", fi.Mode(), err)
	}
	if _, err := saveBundle(t.Context(), env, results, src, file); !errors.Is(err, os.ErrExist) {
		t.Errorf("a second bundle replaced the first: %v", err)
	}
}

// Redaction leaves the text around a secret usable, and ordinary lines
// alone.
func TestRedactorKeepsTheRest(t *testing.T) {
	r := newRedactor(t.TempDir(), "/Users/ada", "darwin")
	for in, want := range map[string]string{
		`{"token":"abc123","n":1}`:                            `{"token":"[removed]","n":1}`,
		`auth_token = 'abc123' # mine`:                        `auth_token = '[removed]' # mine`,
		`{"Authorization":"Bearer abcdefgh"}`:                 `{"Authorization":"[removed]"}`,
		`tokens=45 tokens_per_sec=3.2 max_tokens=8`:           `tokens=45 tokens_per_sec=3.2 max_tokens=8`,
		`kv_kb_per_token=36 estimate_mb=6054`:                 `kv_kb_per_token=36 estimate_mb=6054`,
		`claim code found: enrolling with coordinator`:        `claim code found: enrolling with coordinator`,
		`/Users/adam/x and /Users/ada/x and /Users/ada`:       `/Users/adam/x and ~/x and ~`,
		`get https://host/f.gguf?download=true`:               `get https://host/f.gguf?download=true`,
		`<string>--token</string> <string>abc</string>`:       `<string>--token</string> <string>[removed]</string>`,
		`claim code kept at /Users/ada/.teraflock/claim_code`: `claim code kept at ~/.teraflock/claim_code`,
	} {
		if got := string(r.clean([]byte(in))); got != want {
			t.Errorf("clean(%q)\n got %q\nwant %q", in, got, want)
		}
	}
	win := newRedactor(t.TempDir(), `C:\Users\Ada`, "windows")
	if got := string(win.clean([]byte(`c:\users\ada\.teraflock "C:\\Users\\Ada\\x" C:/Users/Ada/y`))); strings.Contains(strings.ToLower(got), "ada") {
		t.Errorf("windows home stays: %q", got)
	}
}

func TestTailFile(t *testing.T) {
	p := filepath.Join(t.TempDir(), "log")
	if err := os.WriteFile(p, []byte("first line\nsecond line\nthird line\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	if got, err := tailFile(p, 100); err != nil || !bytes.HasPrefix(got, []byte("first")) {
		t.Errorf("whole file = %q, %v", got, err)
	}
	if got, err := tailFile(p, 15); err != nil || string(got) != "third line\n" {
		t.Errorf("tail = %q, %v", got, err)
	}
}

func TestDefaultBundleSourcesAnswer(t *testing.T) {
	src := hostBundleSources()
	if facts := src.system(t.Context()); len(facts) == 0 {
		t.Error("nothing is known about this OS")
	}
	if files := src.service(t.Context()); len(files) == 0 {
		t.Error("no service state")
	}
}
