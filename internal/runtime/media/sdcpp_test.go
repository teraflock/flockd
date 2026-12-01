package media

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	rt "github.com/teraflock/flockd/internal/runtime"
)

// The sdcpp family, run for real against the fake media server, which
// speaks sd-server's job API and takes sd-server's flags: the command
// line, the key, the warm-up, the job protocol and the cancel are the
// descriptor's own, not a test double's.

// sdcppFamily is the registered descriptor, started as the fake, polling
// fast. env sets the fake's knobs.
func sdcppFamily(t *testing.T, env ...string) Descriptor {
	t.Helper()
	d, ok := Lookup("sdcpp")
	if !ok {
		t.Fatal("no sdcpp family")
	}
	jobs := *d.Image.Jobs
	jobs.PollInterval = 20 * time.Millisecond
	d.Image.Jobs = &jobs
	d.StartTimeout = 30 * time.Second
	d.Env = func(Launch) []string { return append([]string{"FLOCKD_FAKE_MEDIA_SERVER=1"}, env...) }
	return d
}

// kleinModel is shaped like the first real image models: a diffusion GGUF,
// a VAE and an LLM text encoder.
func kleinModel(t *testing.T) rt.ModelSpec {
	f := writeFiles(t, "flux-2-klein-4b-Q4_0.gguf", "flux2-vae.safetensors", "Qwen3-4B-Q4_K_M.gguf")
	return rt.ModelSpec{
		ID: "flux.2-klein-4b-q4_0", Runtime: "sdcpp", Path: f["flux-2-klein-4b-Q4_0.gguf"],
		Files: []rt.ModelFile{{Role: RoleVAE, Path: f["flux2-vae.safetensors"]}, {Role: RoleLLM, Path: f["Qwen3-4B-Q4_K_M.gguf"]}},
		Image: &rt.ImageModel{Sizes: []string{"640x480", "64x64", "128x128"}, DefaultSize: "640x480", Steps: 4, Guidance: 1, Formats: []string{"png", "jpeg"}},
	}
}

func flagValue(args []string, flag string) (string, bool) {
	at := slices.Index(args, flag)
	if at < 0 || at+1 >= len(args) {
		return "", false
	}
	return args[at+1], true
}

func TestSdcppEndToEnd(t *testing.T) {
	m := kleinModel(t)
	inst := load(t, fakeAdapter(t, sdcppFamily(t, "FAKE_MEDIA_IMAGE_DELAY=240ms", "FAKE_MEDIA_LAZY_LOAD=150ms")), m)

	// The command line: a split model by role, loopback, a key of its
	// own, flash attention pinned, and no global steps or cfg scale.
	st := stats(t, inst)
	for flag, want := range map[string]string{
		"--diffusion-model": m.Path, "--vae": m.FilePath(RoleVAE), "--llm": m.FilePath(RoleLLM),
		"--listen-ip": "127.0.0.1", "--flash-attn": "on",
	} {
		if got, ok := flagValue(st.Args, flag); !ok || got != want {
			t.Errorf("args %v: %s = %q, want %q", st.Args, flag, got, want)
		}
	}
	// The key reaches the server in a file only this user can read, never
	// on the command line, where `ps` shows it to everybody.
	keyFile, ok := flagValue(st.Args, "--api-key-file")
	if !ok {
		t.Fatalf("no --api-key-file on the command line: %v", st.Args)
	}
	key, err := os.ReadFile(keyFile)
	if err != nil || len(strings.TrimSpace(string(key))) < 32 || slices.Contains(st.Args, strings.TrimSpace(string(key))) {
		t.Errorf("key file %s: %d bytes, %v; the key must be in the file and not in the arguments", keyFile, len(key), err)
	}
	if runtime.GOOS != "windows" {
		fi, _ := os.Stat(keyFile)
		di, _ := os.Stat(filepath.Dir(keyFile))
		if fi.Mode().Perm() != 0o600 || di.Mode().Perm() != 0o700 {
			t.Errorf("key file mode %v in a directory of mode %v, want 0600 in 0700", fi.Mode().Perm(), di.Mode().Perm())
		}
	}
	t.Cleanup(func() {
		// Registered after load's own cleanup, so it runs first: shut the
		// instance down here and see the key file go with it.
		_ = inst.Shutdown(context.Background())
		if _, err := os.Stat(filepath.Dir(keyFile)); !os.IsNotExist(err) {
			t.Errorf("the key file's directory outlives the instance: %v", err)
		}
	})
	for _, never := range []string{"-m", "--api-key", "--steps", "--cfg-scale"} {
		if slices.Contains(st.Args, never) {
			t.Errorf("args carry %s: %v", never, st.Args)
		}
	}
	// Loading ended with the weights in memory: the warm-up generation,
	// the smallest the model allows, has run.
	if !st.Loaded || len(st.Jobs) != 1 {
		t.Fatalf("after Load: loaded=%v, %d jobs; want the warm-up to have run", st.Loaded, len(st.Jobs))
	}
	if w := st.Jobs[0]; w["width"] != 64.0 || w["height"] != 64.0 || w["sample_params"].(map[string]any)["sample_steps"] != 1.0 {
		t.Errorf("warm-up job %v, want the smallest size and one step", w)
	}
	if st.Unauthorized != 0 {
		t.Errorf("%d requests went out without the key", st.Unauthorized)
	}

	stream, err := inst.Complete(context.Background(), picture("a lighthouse at dusk, four steps", 640, 480, "png"))
	if err != nil {
		t.Fatal(err)
	}
	var progress []int
	var data []byte
	var usage *rt.Usage
	var first *rt.MediaPiece
	for {
		c, err := stream.Recv()
		if err != nil {
			t.Fatal(err)
		}
		if c.Err != "" {
			t.Fatal(c.Err)
		}
		if p := c.Media; p != nil {
			if len(p.Data) == 0 {
				progress = append(progress, p.ProgressPermille)
			} else {
				if first == nil {
					first = p
				}
				data = append(data, p.Data...)
			}
		}
		if c.Done {
			usage = c.Usage
			break
		}
	}
	_ = stream.Close()
	if !bytes.Equal(data, fakePNG(640, 480)) {
		t.Fatal("the image differs from what the runtime made")
	}
	if first.MIME != "image/png" || first.Info.Width != 640 || first.Info.Height != 480 || usage.OutputImages != 1 || usage.OutputPixels != 640*480 {
		t.Errorf("mime %q info %+v usage %+v", first.MIME, first.Info, usage)
	}
	// The runtime's own progress: it moves through the sampling steps and
	// never goes back.
	if len(progress) < 2 || !slices.IsSorted(progress) || progress[len(progress)-1] <= 100 || progress[len(progress)-1] > 1000 {
		t.Errorf("progress = %v, want the runtime's steps, rising", progress)
	}

	// The job as submitted: every setting in the body, per request.
	st = stats(t, inst)
	job := st.Jobs[len(st.Jobs)-1]
	sample, _ := job["sample_params"].(map[string]any)
	guidance, _ := sample["guidance"].(map[string]any)
	for key, want := range map[string]any{
		"prompt": "a lighthouse at dusk, four steps", "negative_prompt": "blurry", "width": 640.0, "height": 480.0, "seed": 7.0,
		"batch_count": 1.0, "output_format": "png", "embed_image_metadata": false, "preview": "none",
	} {
		if job[key] != want {
			t.Errorf("job body: %s = %v, want %v", key, job[key], want)
		}
	}
	if sample["sample_steps"] != 4.0 || guidance["txt_cfg"] != 1.0 {
		t.Errorf("sample_params %v", sample)
	}
	// A model with no distilled guidance sends none: the server's own
	// stays in force.
	if _, sent := guidance["distilled_guidance"]; sent {
		t.Errorf("distilled_guidance sent for a model that has none: %v", guidance)
	}
	// A guidance-distilled model's value travels with every request.
	distilled := picture("a lighthouse, distilled", 64, 64, "png")
	distilled.Image.DistilledGuidance = 3.5
	if _, err := drain(t, inst, distilled); err != nil {
		t.Fatal(err)
	}
	st = stats(t, inst)
	sample, _ = st.Jobs[len(st.Jobs)-1]["sample_params"].(map[string]any)
	if guidance, _ = sample["guidance"].(map[string]any); guidance["txt_cfg"] != 1.0 || guidance["distilled_guidance"] != 3.5 {
		t.Errorf("a guidance-distilled model's guidance: %v", guidance)
	}
	if st.Unauthorized != 0 || st.ImageStarted != 0 {
		t.Errorf("unauthorized %d, OpenAI-route generations %d: want neither", st.Unauthorized, st.ImageStarted)
	}
}

// A single-file model is passed with -m and nothing else.
func TestSdcppSingleFileModel(t *testing.T) {
	f := writeFiles(t, "sd15.safetensors")
	m := rt.ModelSpec{ID: "sd15", Runtime: "sdcpp", Path: f["sd15.safetensors"],
		Image: &rt.ImageModel{Sizes: []string{"64x64"}, DefaultSize: "64x64", Steps: 2, Guidance: 7, Formats: []string{"png"}}}
	inst := load(t, fakeAdapter(t, sdcppFamily(t)), m)
	args := stats(t, inst).Args
	if got, ok := flagValue(args, "-m"); !ok || got != m.Path || slices.Contains(args, "--diffusion-model") {
		t.Errorf("args %v, want -m %s", args, m.Path)
	}
	if _, err := drain(t, inst, picture("x", 64, 64, "png")); err != nil {
		t.Fatal(err)
	}
}

// Only .gguf and .safetensors reach the runtime (its loader would also
// take pickle files, which run code), and only roles it has a slot for.
func TestSdcppRefusesFilesItMustNotLoad(t *testing.T) {
	d, _ := Lookup("sdcpp")
	launch := func(main string, files ...rt.ModelFile) Launch {
		return Launch{Model: rt.ModelSpec{Path: main, Files: files, Image: &rt.ImageModel{}}, Host: "127.0.0.1", Port: 1, APIKey: "k"}
	}
	for name, l := range map[string]Launch{
		"a pickle checkpoint": launch("/m/model.ckpt"),
		"a pickle vae":        launch("/m/model.gguf", rt.ModelFile{Role: RoleVAE, Path: "/m/vae.pt"}),
		"an onnx file":        launch("/m/model.onnx"),
	} {
		if _, err := d.Args(l); err == nil || !strings.Contains(err.Error(), ".gguf or .safetensors") {
			t.Errorf("%s: err = %v", name, err)
		}
	}
	if _, err := d.Args(launch("/m/model.gguf", rt.ModelFile{Role: "voices", Path: "/m/voices.safetensors"})); err == nil || !strings.Contains(err.Error(), `"voices"`) {
		t.Errorf("a role sdcpp has no slot for: err = %v", err)
	}
	args, err := d.Args(launch("/m/MODEL.GGUF",
		rt.ModelFile{Role: RoleClipL, Path: "/m/clip_l.safetensors"}, rt.ModelFile{Role: RoleClipG, Path: "/m/clip_g.safetensors"},
		rt.ModelFile{Role: RoleT5XXL, Path: "/m/t5xxl.gguf"}, rt.ModelFile{Role: RoleVAE, Path: "/m/ae.safetensors"}))
	if err != nil {
		t.Fatal(err)
	}
	for flag, want := range map[string]string{"--clip_l": "/m/clip_l.safetensors", "--clip_g": "/m/clip_g.safetensors", "--t5xxl": "/m/t5xxl.gguf", "--vae": "/m/ae.safetensors", "--diffusion-model": "/m/MODEL.GGUF"} {
		if got, _ := flagValue(args, flag); got != want {
			t.Errorf("%s = %q, want %q (args %v)", flag, got, want, args)
		}
	}
}

// Cancelling a request cancels its job at the runtime, through the job
// API: the generation stops there at once, whether the caller closed the
// stream or its context ended, and the server keeps running.
func TestSdcppCancelCancelsTheJob(t *testing.T) {
	inst := load(t, fakeAdapter(t, sdcppFamily(t)), kleinModel(t))
	for n, cancelBy := range []func(context.CancelFunc, rt.TokenStream){
		func(_ context.CancelFunc, s rt.TokenStream) { _ = s.Close() },
		func(cancel context.CancelFunc, _ rt.TokenStream) { cancel() },
	} {
		ctx, cancel := context.WithCancel(context.Background())
		stream, err := inst.Complete(ctx, picture("slow", 640, 480, "png"))
		if err != nil {
			t.Fatal(err)
		}
		// It is generating, and says so.
		if c, err := stream.Recv(); err != nil || c.Media == nil || len(c.Media.Data) != 0 {
			t.Fatalf("want a progress piece from a running job, got %+v, %v", c, err)
		}
		cancelBy(cancel, stream)
		waitFor(t, "the job to be cancelled at the runtime", func() bool { return stats(t, inst).JobsCancelled == n+1 })
		waitFor(t, "the instance to be idle", func() bool {
			st, _ := inst.Health(context.Background())
			return st.QueueDepth == 0
		})
		cancel()
		_ = stream.Close()
	}
	st := stats(t, inst)
	if st.JobsCompleted != 1 || inst.sup.Restarts() != 0 { // the warm-up only
		t.Errorf("completed %d jobs, restarted %d times; want the cancelled jobs stopped and the server left alone", st.JobsCompleted, inst.sup.Restarts())
	}

	// A cancelled job is still generating at the runtime until its next
	// checkpoint. A request that follows at once is not sent until the
	// cancelled one has really stopped: the runtime never holds two.
	stream, err := inst.Complete(context.Background(), picture("slow", 640, 480, "png"))
	if err != nil {
		t.Fatal(err)
	}
	if c, err := stream.Recv(); err != nil || c.Media == nil {
		t.Fatalf("no sign of life from the job: %+v, %v", c, err)
	}
	_ = stream.Close()
	if _, err := drain(t, inst, picture("a boat", 64, 64, "png")); err != nil {
		t.Fatalf("the request after a cancel: %v", err)
	}
	if st := stats(t, inst); st.MaxOpenJobs != 1 || st.JobsCancelled != 3 {
		t.Errorf("most jobs at the runtime at once: %d (want 1), cancelled %d (want 3)", st.MaxOpenJobs, st.JobsCancelled)
	}
}

// A job is asked about soon after it is submitted, not one whole poll
// interval later: an image that takes a moment comes back in a moment,
// at the family's own (one second) interval.
func TestSdcppFastJobIsNotHeldByThePollInterval(t *testing.T) {
	d := sdcppFamily(t)
	registered, _ := Lookup("sdcpp")
	d.Image.Jobs = registered.Image.Jobs // the family's own interval, not the tests' short one
	inst := load(t, fakeAdapter(t, d), kleinModel(t))
	start := time.Now()
	if _, err := drain(t, inst, picture("a boat", 64, 64, "png")); err != nil {
		t.Fatal(err)
	}
	if took := time.Since(start); took > 600*time.Millisecond {
		t.Errorf("an instant job took %s with a %s poll interval", took, time.Second)
	}
}

// The runtime's port is somebody else's: it answers, and it does not
// know this load's key. The load fails within moments, on every port it
// tries, instead of waiting out the start timeout; and the front page,
// which answers anybody, fools nobody.
func TestSdcppForeignServerOnThePortFailsFast(t *testing.T) {
	starts := filepath.Join(t.TempDir(), "starts")
	d := sdcppFamily(t, "FAKE_MEDIA_WRONG_KEY=1", "FAKE_MEDIA_START_LOG="+starts)
	d.StartTimeout = time.Minute
	began := time.Now()
	_, err := fakeAdapter(t, d).Load(context.Background(), kleinModel(t), rt.ResourceBudget{})
	if err == nil || !strings.Contains(err.Error(), "another process answers on the runtime's port") {
		t.Fatalf("err = %v", err)
	}
	if took := time.Since(began); took > 20*time.Second {
		t.Errorf("the load took %s to notice", took)
	}
	if raw, _ := os.ReadFile(starts); strings.Count(string(raw), "\n") != startAttempts {
		t.Errorf("the server was started %d times, want %d (a fresh port each time)", strings.Count(string(raw), "\n"), startAttempts)
	}
}

// The real server, when it cannot bind its port, prints that it is
// listening and exits 0. The load notices the exit at once and starts
// the server again on another port.
func TestSdcppQuietBindFailureIsRetried(t *testing.T) {
	dir := t.TempDir()
	starts := filepath.Join(dir, "starts")
	d := sdcppFamily(t, "FAKE_MEDIA_FAIL_FIRST="+filepath.Join(dir, "failed"), "FAKE_MEDIA_START_LOG="+starts)
	d.StartTimeout = time.Minute
	began := time.Now()
	inst := load(t, fakeAdapter(t, d), kleinModel(t))
	if took := time.Since(began); took > 20*time.Second {
		t.Errorf("the load took %s", took)
	}
	raw, _ := os.ReadFile(starts)
	ports := strings.Fields(string(raw))
	if len(ports) != 2 || ports[0] == ports[1] {
		t.Errorf("starts on ports %v, want two starts on two ports", ports)
	}
	if _, err := drain(t, inst, picture("a boat", 64, 64, "png")); err != nil {
		t.Fatal(err)
	}
}

// A deadline cancels the job like any other end of the request.
func TestSdcppDeadlineCancelsTheJob(t *testing.T) {
	inst := load(t, fakeAdapter(t, sdcppFamily(t)), kleinModel(t))
	ctx, cancel := context.WithTimeout(context.Background(), 150*time.Millisecond)
	defer cancel()
	stream, err := inst.Complete(ctx, picture("slow", 640, 480, "png"))
	if err != nil {
		t.Fatal(err)
	}
	defer stream.Close()
	for {
		if _, err := stream.Recv(); err != nil {
			break
		}
	}
	waitFor(t, "the job to be cancelled at the runtime", func() bool { return stats(t, inst).JobsCancelled == 1 })
}

func TestSdcppFailuresAndRefusals(t *testing.T) {
	inst := load(t, fakeAdapter(t, sdcppFamily(t)), kleinModel(t))
	for name, tc := range map[string]struct {
		prompt  string
		invalid bool
		message string
	}{
		"validation at submit": {"refuse", true, "width and height must be multiples of 16"},
		"queue full":           {"busy", false, "queue is full"},
		"generation failed":    {"boom", false, "out of memory while decoding"},
		"a snapped size":       {"wrong-size", false, "produced a 8x8 image"},
	} {
		_, err := drain(t, inst, picture(tc.prompt, 64, 64, "png"))
		if err == nil || rt.IsInvalidInput(err) != tc.invalid || !strings.Contains(err.Error(), tc.message) {
			t.Errorf("%s: err = %v (invalid input %v), want %q with invalid input %v", name, err, rt.IsInvalidInput(err), tc.message, tc.invalid)
		}
	}
	if _, err := drain(t, inst, picture("refuse", 64, 64, "png")); err == nil || err.Error() != "width and height must be multiples of 16" {
		t.Errorf("the runtime's validation message = %v", err)
	}
	// The server's seed is a signed 64-bit integer: a larger one is its
	// 400, the input's fault.
	big := picture("a boat", 64, 64, "png")
	big.Image.Seed = 1 << 63
	if _, err := drain(t, inst, big); !rt.IsInvalidInput(err) || err.Error() != "invalid generation parameters" {
		t.Errorf("seed 2^63: err = %v, want the server's refusal as invalid input", err)
	}
	// JPEG asked of a runtime that answered PNG is converted, as ever.
	if res, err := drain(t, inst, picture("a boat", 64, 64, "jpeg")); err != nil || res.MIME != "image/jpeg" || !bytes.HasPrefix(res.Data, []byte{0xff, 0xd8}) {
		t.Errorf("jpeg: %v, mime %q", err, res.MIME)
	}
}

// The runtime works on one generation at a time, so the adapter sends it
// one at a time: the second request waits here, alive, and both finish.
func TestSdcppOneGenerationAtATime(t *testing.T) {
	inst := load(t, fakeAdapter(t, sdcppFamily(t, "FAKE_MEDIA_IMAGE_DELAY=200ms")), kleinModel(t))
	var wg sync.WaitGroup
	errs := make([]error, 3)
	for n := range errs {
		wg.Add(1)
		go func() {
			defer wg.Done()
			_, errs[n] = drain(t, inst, picture("a boat", 64, 64, "png"))
		}()
	}
	wg.Wait()
	for n, err := range errs {
		if err != nil {
			t.Errorf("request %d: %v", n, err)
		}
	}
	st := stats(t, inst)
	// Not merely one generating at a time (the server sees to that): one
	// job submitted at a time. The others never sat in its queue.
	if st.MaxOpenJobs != 1 || st.JobsCompleted != 4 { // the warm-up and the three
		t.Errorf("most jobs at the runtime at once: %d (want 1); completed %d (want 4)", st.MaxOpenJobs, st.JobsCompleted)
	}
}

// sd-server's job states, as the adapter reads them.
func TestSdcppJobState(t *testing.T) {
	state := func(raw string) JobState {
		t.Helper()
		st, err := sdState([]byte(raw))
		if err != nil {
			t.Fatalf("%s: %v", raw, err)
		}
		return st
	}
	last := -1
	for _, raw := range []string{
		`{"status":"queued","queue_position":1,"progress":{"stage":"queued","completed":null,"total":null,"unit":null}}`,
		`{"status":"generating","progress":{"stage":"waiting","detail":"","completed":null,"total":null,"unit":null}}`,
		`{"status":"generating","progress":{"stage":"loading","detail":"","completed":null,"total":null,"unit":null}}`,
		`{"status":"generating","progress":{"stage":"preparing","completed":null,"total":null}}`,
		`{"status":"generating","progress":{"stage":"conditioning"}}`,
		`{"status":"generating","progress":{"stage":"sampling","completed":0,"total":4,"unit":"step"}}`,
		`{"status":"generating","progress":{"stage":"sampling","completed":2,"total":4}}`,
		`{"status":"generating","progress":{"stage":"sampling","completed":4,"total":4}}`,
		`{"status":"generating","progress":{"stage":"vae_decode"}}`,
		`{"status":"generating","progress":{"stage":"encoding","detail":"image","completed":0,"total":1,"unit":"images"}}`,
	} {
		st := state(raw)
		if st.Status != JobRunning || st.Permille < last || st.Permille > 1000 {
			t.Errorf("%s: %+v after %d", raw, st, last)
		}
		last = st.Permille
	}
	if st := state(`{"status":"generating","progress":{"stage":"sampling","completed":2,"total":4}}`); st.Permille != 500 {
		t.Errorf("half the steps = %d permille, want 500", st.Permille)
	}
	// A finished job: the image, and nothing of the generation_info that
	// names files on this machine.
	done := state(`{"status":"completed","result":{"output_format":"png","images":[{"index":0,"b64_json":"aGVsbG8=","generation_info":"/Users/op/models/flux.gguf"}]}}`)
	if done.Status != JobDone || done.Image != "aGVsbG8=" || strings.Contains(done.Error+done.Image, "/Users") {
		t.Errorf("completed: %+v", done)
	}
	if st := state(`{"status":"failed","error":{"code":"generation_failed","message":"out of memory"}}`); st.Status != JobFailed || st.Error != "out of memory" {
		t.Errorf("failed: %+v", st)
	}
	// A stage this daemon has never heard of is no reason to fail a job.
	if st := state(`{"status":"generating","progress":{"stage":"adetailer","detail":"sampling"}}`); st.Status != JobRunning || st.Permille != 0 {
		t.Errorf("an unknown stage: %+v", st)
	}
	if st := state(`{"status":"cancelled","error":{"code":"cancelled","message":"job cancelled by client"}}`); st.Status != JobCancelled {
		t.Errorf("cancelled: %+v", st)
	}
	for _, bad := range []string{`{"status":"completed","result":{"images":[]}}`, `{"status":"paused"}`, `not json`} {
		if _, err := sdState([]byte(bad)); err == nil {
			t.Errorf("%s: read as a state", bad)
		}
	}
}

// Every request carries the key of the process the adapter started, the
// health probe included; a server that does not know the key (another
// process on the port) is not healthy.
func TestBearerKeyOnEveryRequest(t *testing.T) {
	var mu sync.Mutex
	seen := map[string]string{}
	mux := http.NewServeMux()
	mux.HandleFunc("/", func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		seen[r.Method+" "+r.URL.Path] = r.Header.Get("Authorization")
		mu.Unlock()
		if r.URL.Path == "/" {
			return // the front page answers anybody, as the real one does
		}
		if r.Header.Get("Authorization") != "Bearer right-key" {
			w.WriteHeader(http.StatusUnauthorized)
			return
		}
		switch {
		case r.URL.Path == "/sdcpp/v1/jobs/j1/cancel":
			_, _ = w.Write([]byte(`{"cancel_requested":true,"status":"cancelled"}`))
		case r.URL.Path == "/sdcpp/v1/img_gen":
			w.WriteHeader(http.StatusAccepted)
			_, _ = w.Write([]byte(`{"id":"j1","status":"queued"}`))
		case r.URL.Path == "/sdcpp/v1/jobs/j1":
			_, _ = w.Write([]byte(`{"status":"generating","progress":{"stage":"sampling","completed":1,"total":4}}`))
		default:
			_, _ = w.Write([]byte("ok"))
		}
	})
	srv := httptest.NewServer(mux)
	defer srv.Close()

	d := sdcppFamily(t)
	ours := direct(srv.URL, d, kleinModel(t))
	ours.apiKey = "right-key"
	if st, _ := ours.Health(context.Background()); !st.Healthy {
		t.Error("our own server is not healthy")
	}
	stream, err := ours.Complete(context.Background(), picture("a boat", 64, 64, "png"))
	if err != nil {
		t.Fatal(err)
	}
	if c, err := stream.Recv(); err != nil || c.Media == nil || c.Media.ProgressPermille != 300 {
		t.Fatalf("first chunk %+v, %v; want the job's progress", c, err)
	}
	_ = stream.Close()
	waitFor(t, "the cancel call", func() bool {
		mu.Lock()
		defer mu.Unlock()
		_, ok := seen["POST /sdcpp/v1/jobs/j1/cancel"]
		return ok
	})
	mu.Lock()
	for _, call := range []string{"GET /sdcpp/v1/capabilities", "POST /sdcpp/v1/img_gen", "GET /sdcpp/v1/jobs/j1", "POST /sdcpp/v1/jobs/j1/cancel"} {
		if seen[call] != "Bearer right-key" {
			t.Errorf("%s went out with Authorization %q", call, seen[call])
		}
	}
	mu.Unlock()

	theirs := direct(srv.URL, d, kleinModel(t))
	theirs.apiKey = "another-process-key"
	if st, _ := theirs.Health(context.Background()); st.Healthy {
		t.Error("a server that answers 401 to our key passes for our child")
	}
	if err := theirs.checkHealth(context.Background()); !errors.Is(err, errForeignServer) {
		t.Errorf("health of a port that refuses our key: %v", err)
	}
}

// Shutting an instance down cancels the job in flight at the runtime
// before the process is terminated: the server has no signal handlers.
func TestSdcppShutdownCancelsTheJobFirst(t *testing.T) {
	log := filepath.Join(t.TempDir(), "cancelled")
	inst := load(t, fakeAdapter(t, sdcppFamily(t, "FAKE_MEDIA_CANCEL_LOG="+log)), kleinModel(t))
	slow, err := inst.Complete(context.Background(), picture("slow", 640, 480, "png"))
	if err != nil {
		t.Fatal(err)
	}
	defer slow.Close()
	waitFor(t, "the job to be submitted", func() bool { return len(stats(t, inst).Jobs) == 2 })
	if err := inst.Shutdown(context.Background()); err != nil {
		t.Fatal(err)
	}
	raw, err := os.ReadFile(log)
	if err != nil || strings.TrimSpace(string(raw)) != "job-2" {
		t.Fatalf("cancel log %q, %v: the job was not cancelled before the server was stopped", raw, err)
	}
	if resp, err := http.Get(inst.baseURL + "/debug/stats"); err == nil {
		_ = resp.Body.Close()
		t.Error("the server still answers after Shutdown")
	}
}

// What a file is called is not what it is: sd-server reads the content
// and would unpickle a zip named model.safetensors. Only a GGUF magic or
// a safetensors header gets a file past the node, and nothing is started
// for anything else.
func TestSdcppRefusesFilesByContent(t *testing.T) {
	dir := t.TempDir()
	write := func(name string, content []byte) string {
		p := filepath.Join(dir, name)
		if err := os.WriteFile(p, content, 0o644); err != nil {
			t.Fatal(err)
		}
		return p
	}
	st := func(headerLen uint64, rest string) []byte {
		return append(binary.LittleEndian.AppendUint64(nil, headerLen), rest...)
	}
	good := write("good.gguf", modelBytes("good.gguf"))
	for name, content := range map[string][]byte{
		"a zip (a torch checkpoint)":         []byte("PK\x03\x04\x14\x00\x00\x00\x08\x00 archive/data.pkl"),
		"a pickle":                           []byte("\x80\x02}q\x00(X\x0a\x00\x00\x00state_dict"),
		"an empty file":                      nil,
		"a header longer than the file":      st(1000, `{"a":1}`),
		"a header that is not a JSON object": st(7, `[1,2,3]`),
		"a header of absurd length":          st(1<<40, `{"a":1}`),
		"text":                               []byte("this is not a model at all"),
	} {
		for _, ext := range []string{".safetensors", ".gguf"} {
			bad := write("bad"+ext, content)
			if err := sdVetFiles(rt.ModelSpec{Path: bad}); err == nil || !strings.Contains(err.Error(), "neither GGUF nor safetensors") {
				t.Errorf("%s named bad%s as the model: err = %v", name, ext, err)
			}
			if err := sdVetFiles(rt.ModelSpec{Path: good, Files: []rt.ModelFile{{Role: RoleVAE, Path: bad}}}); err == nil {
				t.Errorf("%s named bad%s as the vae was accepted", name, ext)
			}
		}
	}
	if err := sdVetFiles(rt.ModelSpec{Path: good, Files: []rt.ModelFile{{Role: RoleVAE, Path: write("ae.safetensors", modelBytes("ae.safetensors"))}}}); err != nil {
		t.Errorf("a GGUF model with a safetensors vae: %v", err)
	}
	if err := sdVetFiles(rt.ModelSpec{Path: filepath.Join(dir, "missing.gguf")}); err == nil {
		t.Error("a missing file was accepted")
	}

	// And the load itself refuses before the server is started.
	a := fakeAdapter(t, sdcppFamily(t))
	m := kleinModel(t)
	if err := os.WriteFile(m.Files[0].Path, []byte("PK\x03\x04 a zip under an honest name"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := a.Load(context.Background(), m, rt.ResourceBudget{}); err == nil || !strings.Contains(err.Error(), "neither GGUF nor safetensors") {
		t.Errorf("load of a model with a zip among its files: err = %v", err)
	}
}

// A request cancelled while its job is being submitted: the runtime has
// the job, so the adapter must learn its name and cancel it there.
func TestSdcppCancelDuringSubmitCancelsTheJob(t *testing.T) {
	var submitted, cancelled atomic.Int32
	mux := http.NewServeMux()
	mux.HandleFunc("POST /sdcpp/v1/img_gen", func(w http.ResponseWriter, _ *http.Request) {
		submitted.Add(1) // the job exists from here on
		time.Sleep(100 * time.Millisecond)
		_, _ = w.Write([]byte(`{"id":"job-1"}`))
	})
	mux.HandleFunc("GET /sdcpp/v1/jobs/{id}", func(w http.ResponseWriter, _ *http.Request) {
		status := "generating"
		if cancelled.Load() > 0 {
			status = "cancelled"
		}
		_, _ = w.Write([]byte(`{"status":"` + status + `","progress":{"stage":"sampling","completed":1,"total":20}}`))
	})
	mux.HandleFunc("POST /sdcpp/v1/jobs/{id}/cancel", func(w http.ResponseWriter, r *http.Request) {
		if r.PathValue("id") == "job-1" {
			cancelled.Add(1)
		}
		_, _ = w.Write([]byte(`{}`))
	})
	srv := httptest.NewServer(mux)
	defer srv.Close()

	inst := direct(srv.URL, stableDiffusionCpp(), imageModel(t))
	inst.sem = make(chan struct{}, 1)
	ctx, cancel := context.WithCancel(context.Background())
	stream, err := inst.Complete(ctx, picture("a boat", 64, 64, "png"))
	if err != nil {
		t.Fatal(err)
	}
	for submitted.Load() == 0 {
		time.Sleep(time.Millisecond)
	}
	cancel()
	for {
		if _, err := stream.Recv(); err != nil {
			break
		}
	}
	deadline := time.Now().Add(5 * time.Second)
	for (cancelled.Load() == 0 || len(inst.sem) != 0) && time.Now().Before(deadline) {
		time.Sleep(5 * time.Millisecond)
	}
	if cancelled.Load() != 1 || len(inst.sem) != 0 {
		t.Errorf("cancel calls for the job: %d, slot still held: %v; want the job cancelled and the slot free", cancelled.Load(), len(inst.sem) != 0)
	}
}

// The key file is kept where the adapter is told to: the daemon's own
// directory, closed to others, and gone with the instance.
func TestSdcppKeyFileLivesInTheKeyDir(t *testing.T) {
	a := fakeAdapter(t, sdcppFamily(t))
	a.KeyDir = filepath.Join(t.TempDir(), "run")
	inst := load(t, a, kleinModel(t))
	keyFile, ok := flagValue(stats(t, inst).Args, "--api-key-file")
	if !ok || !strings.HasPrefix(keyFile, a.KeyDir+string(filepath.Separator)) {
		t.Fatalf("--api-key-file %q is not under %s", keyFile, a.KeyDir)
	}
	if runtime.GOOS != "windows" {
		for _, p := range []string{a.KeyDir, filepath.Dir(keyFile)} {
			if st, err := os.Stat(p); err != nil || st.Mode().Perm() != 0o700 {
				t.Errorf("%s: %v, mode %v; want 0700", p, err, st.Mode().Perm())
			}
		}
	}
	_ = inst.Shutdown(context.Background())
	if _, err := os.Stat(keyFile); !os.IsNotExist(err) {
		t.Errorf("the key file outlived its instance: %v", err)
	}
}
