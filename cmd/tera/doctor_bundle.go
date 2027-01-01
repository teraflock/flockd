package main

// `tera doctor --bundle`: one zip with what is needed to help with a node
// that does not work. It reads files, not the daemon, wherever it can: a
// daemon that keeps failing at start-up is the common case, and its log
// then exists only on disk or in the journal.

import (
	"archive/zip"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path"
	"path/filepath"
	"runtime"
	"strings"
	"time"

	"github.com/teraflock/flockd/internal/config"
	"github.com/teraflock/flockd/internal/hardware"
	"github.com/teraflock/flockd/internal/quietexec"
	"github.com/teraflock/flockd/internal/svc"
)

const (
	// bundleLogBytes is how much of the end of a log goes in.
	bundleLogBytes = 5 << 20
	// bundleListMax bounds the listing of the data directory.
	bundleListMax = 5000
	// bundleStep is how long one source may take.
	bundleStep = 15 * time.Second
)

// bundleFile is one entry of the bundle, before redaction.
type bundleFile struct {
	name string
	data []byte
}

// bundleSources are the parts that come from the OS. Tests replace them.
type bundleSources struct {
	// journal is the service's log where the OS keeps it ("" elsewhere).
	journal func(ctx context.Context) (string, error)
	// service is the service's definition and what the service manager
	// says about it.
	service func(ctx context.Context) []bundleFile
	// system is plain facts about the OS, one "name: value" per line.
	system func(ctx context.Context) []string
}

func hostBundleSources() bundleSources {
	return bundleSources{journal: readJournal, service: serviceFiles, system: systemFacts}
}

const bundleReadme = `Teraflock support bundle, written by "tera doctor --bundle".

doctor.txt, doctor.json   what the checks found
machine.txt               the OS, CPU, GPU, drivers, disk and versions
status.json               what the running daemon says (absent when it does not answer)
logs/                     the end of the daemon's log
config/                   config.toml and limits.toml
models.json               which models are on this node
files.txt                 names and sizes of the files in the data directory
service/                  how the service is set up

Not in here: the node key, the node's certificate, the local API token and
claim codes. Tokens, passwords and keys are removed from every file, and
your home directory is written as ~. The node id is in here. Teraflock
does not log prompts or answers. Please look through the files before you
send them to anyone.
`

// collectBundle gathers every entry. A source that fails leaves a note in
// its place, so a missing file is never mistaken for an empty one.
func collectBundle(ctx context.Context, env *doctorEnv, results []doctorResult, src bundleSources) []bundleFile {
	files := []bundleFile{{"README.txt", []byte(bundleReadme)}}
	add := func(name string, data []byte, err error) {
		switch {
		case errors.Is(err, fs.ErrNotExist):
			return // files.txt shows that it is not there
		case err != nil:
			name, data = name+".error.txt", []byte(err.Error()+"\n")
		}
		files = append(files, bundleFile{name, data})
	}
	step := func(f func(ctx context.Context)) {
		sctx, cancel := context.WithTimeout(ctx, bundleStep)
		defer cancel()
		f(sctx)
	}

	var txt, js bytes.Buffer
	renderDoctor(&txt, env.headline(), results, doctorLook{})
	add("doctor.txt", txt.Bytes(), nil)
	jerr := renderDoctorJSON(&js, results)
	add("doctor.json", js.Bytes(), jerr)

	step(func(ctx context.Context) { add("machine.txt", machineFacts(ctx, env, src), nil) })
	if snap := env.daemonState(); snap.up() {
		raw, err := json.MarshalIndent(snap.Status, "", "  ")
		add("status.json", raw, err)
	}

	step(func(ctx context.Context) {
		if src.journal == nil {
			return
		}
		if out, err := src.journal(ctx); out != "" || err != nil {
			add("logs/journal.log", []byte(out), err)
		}
	})
	raw, err := tailFile(filepath.Join(env.dataDir, "flockd.log"), bundleLogBytes)
	add("logs/flockd.log", raw, err)
	if p := env.extraLogPath(); p != "" {
		raw, err = tailFile(p, bundleLogBytes)
		add("logs/configured.log", raw, err)
	}

	raw, err = os.ReadFile(env.cfgPath)
	add("config/config.toml", raw, err)
	raw, err = os.ReadFile(config.LimitsPath(env.dataDir))
	add("config/limits.toml", raw, err)
	raw, err = os.ReadFile(filepath.Join(env.dataDir, "models", "models.json"))
	add("models.json", raw, err)
	add("files.txt", listDir(env.dataDir), nil)
	if src.service != nil {
		step(func(ctx context.Context) { files = append(files, src.service(ctx)...) })
	}
	return files
}

// writeBundle zips the entries into w, each through the redactor.
func writeBundle(w io.Writer, files []bundleFile, r *redactor, now time.Time) error {
	zw := zip.NewWriter(w)
	for _, f := range files {
		fw, err := zw.CreateHeader(&zip.FileHeader{Name: path.Join("teraflock-doctor", f.name), Method: zip.Deflate, Modified: now})
		if err != nil {
			return err
		}
		if _, err := fw.Write(r.clean(f.data)); err != nil {
			return err
		}
	}
	return zw.Close()
}

// saveBundle writes the bundle to a new file only this user can read. It
// never replaces a file.
func saveBundle(ctx context.Context, env *doctorEnv, results []doctorResult, src bundleSources, file string) (size int64, err error) {
	files := collectBundle(ctx, env, results, src)
	f, err := os.OpenFile(file, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0o600)
	if err != nil {
		return 0, fmt.Errorf("write the bundle: %w (choose another place with --output <file>)", err)
	}
	err = writeBundle(f, files, newRedactor(env.dataDir, env.home, env.goos, flagToken, os.Getenv("TERA_TOKEN")), env.clock())
	if cerr := f.Close(); err == nil {
		err = cerr
	}
	if err != nil {
		_ = os.Remove(file) // half a bundle helps nobody
		return 0, fmt.Errorf("write the bundle: %w", err)
	}
	fi, err := os.Stat(file)
	if err != nil {
		return 0, err
	}
	return fi.Size(), nil
}

// bundleName is the default file name, in the current directory.
func bundleName(now time.Time) string {
	return "teraflock-doctor-" + now.Format("20060102-150405") + ".zip"
}

// tailFile is the last limit bytes of a file, from the start of a line.
func tailFile(name string, limit int64) ([]byte, error) {
	f, err := os.Open(name)
	if err != nil {
		return nil, err
	}
	defer func() { _ = f.Close() }()
	fi, err := f.Stat()
	if err != nil {
		return nil, err
	}
	skip := fi.Size() - limit
	if skip <= 0 {
		return io.ReadAll(io.LimitReader(f, limit))
	}
	raw, err := io.ReadAll(io.NewSectionReader(f, skip, limit))
	if i := bytes.IndexByte(raw, '\n'); i >= 0 {
		raw = raw[i+1:]
	}
	return raw, err
}

// listDir lists names, sizes and dates below dir, and reads no file.
func listDir(dir string) []byte {
	var b bytes.Buffer
	n := 0
	err := filepath.WalkDir(dir, func(p string, d fs.DirEntry, err error) error {
		if n++; n > bundleListMax {
			fmt.Fprintln(&b, "(more files are not listed)")
			return fs.SkipAll
		}
		rel, _ := filepath.Rel(dir, p)
		if err != nil {
			fmt.Fprintf(&b, "%s: %v\n", rel, err)
			return nil
		}
		fi, ierr := d.Info()
		if ierr != nil {
			fmt.Fprintf(&b, "%s: %v\n", rel, ierr)
			return nil
		}
		fmt.Fprintf(&b, "%s %12d %s %s\n", fi.Mode(), fi.Size(), fi.ModTime().UTC().Format(time.RFC3339), filepath.ToSlash(rel))
		return nil
	})
	if err != nil {
		fmt.Fprintln(&b, err)
	}
	return b.Bytes()
}

// machineFacts is machine.txt.
func machineFacts(ctx context.Context, env *doctorEnv, src bundleSources) []byte {
	var b bytes.Buffer
	say := func(name, format string, args ...any) {
		fmt.Fprintf(&b, "%s: %s\n", name, strings.TrimSpace(fmt.Sprintf(format, args...)))
	}
	say("written", "%s", env.clock().UTC().Format(time.RFC3339))
	say("tera", "%s", env.teraVersion)
	if v, err := env.flockdVersion(); err == nil {
		say("flockd", "%s", v)
	} else {
		say("flockd", "version not known (%v)", err)
	}
	say("platform", "%s/%s", env.goos, env.goarch)
	if env.goarch == "amd64" {
		say("avx2", "%v", env.avx2)
	}
	if hw, err := env.hardware.Detect(ctx); err == nil && hw != nil {
		for _, line := range hardwareLines(hw) {
			say("hardware", "%s", line)
		}
		say("lanes", "%s", strings.Join(env.hardware.Lanes(hw), " > "))
	} else {
		say("hardware", "detection failed (%v)", err)
	}
	for _, g := range env.hardware.NVIDIA(ctx) {
		say("nvidia", "%s, driver %s, compute capability %s", g.Name, g.DriverVersion, g.ComputeCap)
	}
	if free, err := env.disk.FreeBytes(existingDir(env.dataDir)); err == nil {
		say("free disk", "%s", gb(int64(min(free, 1<<62))))
	}
	if env.proxy != nil {
		say("proxy in this terminal", "%s", orNone(proxyText(env.proxy.Shell())))
		if vars, known := env.proxy.Service(ctx); known {
			say("proxy in the service", "%s", orNone(proxyText(vars)))
		} else {
			say("proxy in the service", "not known")
		}
	}
	if src.system != nil {
		for _, line := range src.system(ctx) {
			fmt.Fprintln(&b, line)
		}
	}
	return b.Bytes()
}

func orNone(s string) string {
	if s == "" {
		return "none"
	}
	return s
}

// ---- the OS side ----

// commandText is a command's output, with its error when it failed.
func commandText(ctx context.Context, name string, args ...string) string {
	out, err := quietexec.CommandContext(ctx, name, args...).CombinedOutput()
	s := strings.TrimSpace(string(out))
	if err != nil {
		s = strings.TrimSpace(s + "\n(" + name + ": " + err.Error() + ")")
	}
	return s
}

// readJournal is the systemd journal of the service, without the host
// name that journalctl puts on each line.
func readJournal(ctx context.Context) (string, error) {
	if runtime.GOOS != "linux" {
		return "", nil
	}
	out, err := quietexec.CommandContext(ctx, "journalctl", "--user", "-u", "flockd",
		"-n", "20000", "--no-pager", "--no-hostname", "--output=short-iso").Output()
	if len(out) > bundleLogBytes {
		out = out[len(out)-bundleLogBytes:]
		if i := bytes.IndexByte(out, '\n'); i >= 0 {
			out = out[i+1:]
		}
	}
	if err != nil {
		err = fmt.Errorf("journalctl: %w", err)
	}
	return string(out), err
}

func serviceFiles(ctx context.Context) []bundleFile {
	var files []bundleFile
	if p, err := svc.DefinitionPath(); err == nil {
		raw, rerr := os.ReadFile(p)
		switch {
		case rerr == nil:
			files = append(files, bundleFile{"service/" + filepath.Base(p), raw})
		case !errors.Is(rerr, fs.ErrNotExist):
			files = append(files, bundleFile{"service/error.txt", []byte(rerr.Error() + "\n")})
		}
	}
	state := ""
	switch runtime.GOOS {
	case "linux":
		state = commandText(ctx, "systemctl", "--user", "show", "flockd.service",
			"--property=LoadState,ActiveState,SubState,Result,NRestarts,ExecMainStatus,ExecMainCode,UnitFileState")
	case "darwin":
		state = commandText(ctx, "launchctl", "list", strings.TrimSuffix(launchdPlistName(), ".plist"))
	case "windows":
		state = commandText(ctx, "schtasks", "/query", "/tn", "flockd", "/fo", "list")
	}
	return append(files, bundleFile{"service/state.txt", []byte(state + "\n")})
}

func launchdPlistName() string {
	p, err := svc.DefinitionPath()
	if err != nil {
		return ""
	}
	return filepath.Base(p)
}

func systemFacts(ctx context.Context) []string {
	var out []string
	say := func(name, text string) {
		for _, line := range strings.Split(text, "\n") {
			if line = strings.TrimSpace(line); line != "" {
				out = append(out, name+": "+line)
			}
		}
	}
	switch runtime.GOOS {
	case "darwin":
		say("os", commandText(ctx, "sw_vers"))
	case "windows":
		say("os", commandText(ctx, "cmd", "/c", "ver"))
	case "linux":
		if raw, err := os.ReadFile("/etc/os-release"); err == nil {
			for _, line := range strings.Split(string(raw), "\n") {
				if strings.HasPrefix(line, "PRETTY_NAME=") || strings.HasPrefix(line, "VERSION_ID=") {
					say("os", line)
				}
			}
		}
		say("kernel", commandText(ctx, "uname", "-r"))
		say("c library", commandText(ctx, "getconf", "GNU_LIBC_VERSION"))
		loader, drivers := hardware.VulkanFiles()
		say("vulkan loader", orNone(loader))
		say("vulkan drivers", orNone(strings.Join(drivers, ", ")))
	}
	return out
}
