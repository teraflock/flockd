package media

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"flag"
	"fmt"
	"image"
	"image/color"
	"image/png"
	"io"
	"net"
	"net/http"
	"os"
	"strings"
	"sync"
	"testing"
	"time"
	"unicode/utf8"

	rt "github.com/teraflock/flockd/internal/runtime"
)

// TestMain doubles as the fake media runtime: re-exec'd with
// FLOCKD_FAKE_MEDIA_SERVER set, the test binary is a small server that
// behaves like an OpenAI-style speech and image runtime (the standard
// helper-process pattern, as the supervisor's own tests use). The adapter
// starts it exactly as it starts a real runtime: a binary, a command line
// built by a Descriptor, a health route.
func TestMain(m *testing.M) {
	if os.Getenv("FLOCKD_FAKE_MEDIA_SERVER") != "" {
		runFakeMediaServer(os.Args[1:])
		return
	}
	os.Exit(m.Run())
}

// fakeStats is what the fake reports about itself at /debug/stats.
type fakeStats struct {
	PID           int            `json:"pid"`
	Args          []string       `json:"args"`
	Speech        int            `json:"speech"`
	ImageStarted  int            `json:"image_started"`
	ImageAborted  int            `json:"image_aborted"`
	ImageFinished int            `json:"image_finished"`
	LastSpeech    map[string]any `json:"last_speech"`
	LastImage     map[string]any `json:"last_image"`
	// The job API (the sd-server way of generating).
	Jobs          []map[string]any `json:"jobs"` // every submitted body, in order
	JobsCancelled int              `json:"jobs_cancelled"`
	JobsCompleted int              `json:"jobs_completed"`
	MaxGenerating int              `json:"max_generating"` // most generations running at once
	MaxOpenJobs   int              `json:"max_open_jobs"`  // most jobs submitted and not yet ended
	Loaded        bool             `json:"loaded"`         // the weights have been read
	Unauthorized  int              `json:"unauthorized"`   // requests refused for their key
}

// fakeSampleRate is the fake's audio: 16-bit mono, 20 ms per character.
const (
	fakeSampleRate = 24000
	fakeMSPerChar  = 20
)

func fakeSpeechPCM(text string) []byte {
	pcm := make([]byte, fakeSampleRate*2*utf8.RuneCountInString(text)*fakeMSPerChar/1000)
	for n := range pcm {
		pcm[n] = byte(n * 7)
	}
	return pcm
}

func runFakeMediaServer(args []string) {
	fs := flag.NewFlagSet("fake-media", flag.ExitOnError)
	host := fs.String("host", "127.0.0.1", "")
	port := fs.Int("port", 0, "")
	model := fs.String("model", "", "")
	voices := fs.String("voices", "", "")
	vae := fs.String("vae", "", "")
	encoder := fs.String("encoder", "", "")
	loadDelay := fs.Duration("load-delay", 0, "how long the model takes to load")
	imageDelay := fs.Duration("image-delay", 0, "how long an image takes")
	ignoreCancel := fs.Bool("ignore-cancel", false, "finish a generation whoever is listening")
	// sd-server's own flags, so its real descriptor can start this fake.
	fs.StringVar(model, "m", "", "")
	fs.StringVar(model, "diffusion-model", "", "")
	fs.StringVar(host, "listen-ip", "127.0.0.1", "")
	fs.IntVar(port, "listen-port", 0, "")
	apiKey := fs.String("api-key", "", "")
	apiKeyFile := fs.String("api-key-file", "", "")
	_ = fs.String("flash-attn", "", "")
	llm := fs.String("llm", "", "")
	clipL := fs.String("clip_l", "", "")
	clipG := fs.String("clip_g", "", "")
	t5 := fs.String("t5xxl", "", "")
	_ = fs.Parse(args)
	// The knobs of a test, for a descriptor whose command line is not the
	// test's to extend.
	if v, err := time.ParseDuration(os.Getenv("FAKE_MEDIA_IMAGE_DELAY")); err == nil {
		*imageDelay = v
	}
	lazyLoad, _ := time.ParseDuration(os.Getenv("FAKE_MEDIA_LAZY_LOAD"))
	cancelLog := os.Getenv("FAKE_MEDIA_CANCEL_LOG")
	// A running job that is cancelled stops at its next checkpoint, not
	// at once: this is how long that takes here.
	cancelLag := 120 * time.Millisecond
	if *apiKeyFile != "" {
		raw, err := os.ReadFile(*apiKeyFile)
		if err != nil {
			fmt.Fprintln(os.Stderr, "fake-media: cannot read the api key file:", err)
			os.Exit(2)
		}
		*apiKey = strings.TrimSpace(string(raw))
	}
	// Every start leaves a line, so a test can count them.
	if path := os.Getenv("FAKE_MEDIA_START_LOG"); path != "" {
		if f, err := os.OpenFile(path, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644); err == nil {
			fmt.Fprintln(f, *port)
			_ = f.Close()
		}
	}
	// The real server, when it cannot bind its port, says it is listening
	// and exits 0. The first start does that when asked to.
	if marker := os.Getenv("FAKE_MEDIA_FAIL_FIRST"); marker != "" {
		if _, err := os.Stat(marker); err != nil {
			_ = os.WriteFile(marker, []byte("failed once\n"), 0o644)
			fmt.Printf("[I] listening on: http://%s:%d\n", *host, *port)
			os.Exit(0)
		}
	}
	// Another process on the port: it has a key, and it is not ours.
	if os.Getenv("FAKE_MEDIA_WRONG_KEY") != "" {
		*apiKey = "the-key-of-another-process"
	}

	// A runtime refuses to start without its files, and says so on stderr.
	for role, path := range map[string]string{"model": *model, "voices": *voices, "vae": *vae, "encoder": *encoder,
		"llm": *llm, "clip_l": *clipL, "clip_g": *clipG, "t5xxl": *t5} {
		if path == "" && role != "model" {
			continue
		}
		if _, err := os.Stat(path); err != nil {
			fmt.Fprintf(os.Stderr, "fake-media: cannot open %s file %q\n", role, path)
			os.Exit(2)
		}
	}
	time.Sleep(*loadDelay)

	var (
		mu       sync.Mutex
		stats    = fakeStats{PID: os.Getpid(), Args: args}
		genStart time.Time
		running  int // generations on the OpenAI route right now
	)
	fail := func(w http.ResponseWriter, status int, body string) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(status)
		_, _ = w.Write([]byte(body))
	}
	mux := http.NewServeMux()
	mux.HandleFunc("GET /health", func(w http.ResponseWriter, _ *http.Request) { _, _ = w.Write([]byte(`{"status":"ok"}`)) })
	mux.HandleFunc("GET /{$}", func(w http.ResponseWriter, _ *http.Request) { _, _ = w.Write([]byte("listening")) })
	mux.HandleFunc("GET /sdcpp/v1/capabilities", func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte(`{"current_mode":"img_gen"}`))
	})

	// ---- the job API, as sd-server has it ----
	type job struct {
		status          string
		stage           string
		completed, step int
		image           string
		errMsg          string
		cancel          chan struct{}
		cancelled       bool
	}
	var (
		jobs       = map[string]*job{}
		jobSeq     int
		openJobs   int
		generating int
		oneAtATime sync.Mutex
	)
	mux.HandleFunc("POST /sdcpp/v1/img_gen", func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		var req map[string]any
		if err := json.Unmarshal(raw, &req); err != nil {
			fail(w, http.StatusBadRequest, `{"error":"bad json"}`)
			return
		}
		// The seed is a signed 64-bit integer: anything else is refused.
		var typed struct {
			Seed *int64 `json:"seed"`
		}
		if json.Unmarshal(raw, &typed) != nil {
			fail(w, http.StatusBadRequest, `{"error":"invalid generation parameters"}`)
			return
		}
		prompt, _ := req["prompt"].(string)
		switch {
		case strings.HasPrefix(prompt, "refuse"):
			fail(w, http.StatusBadRequest, `{"error":"width and height must be multiples of 16"}`)
			return
		case strings.HasPrefix(prompt, "busy"):
			fail(w, http.StatusTooManyRequests, `{"error":"queue is full"}`)
			return
		}
		steps := 1
		if sp, ok := req["sample_params"].(map[string]any); ok {
			if n, ok := sp["sample_steps"].(float64); ok && n > 0 {
				steps = int(n)
			}
		}
		width, _ := req["width"].(float64)
		height, _ := req["height"].(float64)
		mu.Lock()
		jobSeq++
		id := fmt.Sprintf("job-%d", jobSeq)
		j := &job{status: "queued", stage: "waiting", step: steps, cancel: make(chan struct{})}
		jobs[id] = j
		stats.Jobs = append(stats.Jobs, req)
		first := !stats.Loaded
		if first {
			j.stage = "waiting"
		}
		openJobs++
		stats.MaxOpenJobs = max(stats.MaxOpenJobs, openJobs)
		mu.Unlock()

		go func() {
			defer func() {
				mu.Lock()
				openJobs--
				mu.Unlock()
			}()
			set := func(f func()) {
				mu.Lock()
				f()
				mu.Unlock()
			}
			// A cancel is noticed at the next checkpoint: the job is still
			// "generating" for a moment after it was asked to stop.
			wait := func(d time.Duration) bool {
				select {
				case <-time.After(d):
					return true
				case <-j.cancel:
					time.Sleep(cancelLag)
					set(func() {
						j.status = "cancelled"
						stats.JobsCancelled++
					})
					return false
				}
			}
			oneAtATime.Lock()
			defer oneAtATime.Unlock()
			select {
			case <-j.cancel:
				return // cancelled while queued: already marked
			default:
			}
			set(func() {
				j.status, j.stage = "generating", "preparing"
				if first {
					j.stage = "loading"
				}
				generating++
				stats.MaxGenerating = max(stats.MaxGenerating, generating)
			})
			defer set(func() { generating-- })
			// The weights are read by the first generation, not at start.
			if first && !wait(lazyLoad) {
				return
			}
			set(func() { stats.Loaded = true })
			set(func() { j.stage = "preparing" })
			// A prompt that starts with "slow" is a generation that will
			// not finish within any test.
			delay := *imageDelay
			if strings.HasPrefix(prompt, "slow") {
				delay = time.Minute
			}
			for n := 1; n <= steps; n++ {
				if !wait(delay / time.Duration(steps)) {
					return
				}
				// Sampling shows from the first finished step on; a
				// one-step job goes straight to decoding.
				if n < steps {
					set(func() { j.stage, j.completed = "sampling", n })
				}
			}
			set(func() { j.stage = "vae_decode" })
			if strings.HasPrefix(prompt, "boom") {
				set(func() { j.status, j.errMsg = "failed", "out of memory while decoding" })
				return
			}
			w, h := int(width), int(height)
			if strings.HasPrefix(prompt, "wrong-size") {
				w, h = 8, 8
			}
			set(func() {
				j.image = base64.StdEncoding.EncodeToString(fakePNG(w, h))
				j.status, j.stage = "completed", "encoding"
				stats.JobsCompleted++
			})
		}()
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusAccepted)
		fmt.Fprintf(w, `{"id":%q,"kind":"img_gen","status":"queued","created":%d,"poll_url":"/sdcpp/v1/jobs/%s"}`, id, time.Now().UnixMilli(), id)
	})
	mux.HandleFunc("GET /sdcpp/v1/jobs/{id}", func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		defer mu.Unlock()
		j, ok := jobs[r.PathValue("id")]
		if !ok {
			fail(w, http.StatusNotFound, `{"error":"no such job"}`)
			return
		}
		// Counts are null outside the stages that count something.
		progress := map[string]any{"stage": j.stage, "detail": "", "completed": nil, "total": nil, "unit": nil}
		if j.stage == "sampling" {
			progress["completed"], progress["total"], progress["unit"] = j.completed, j.step, "steps"
		}
		out := map[string]any{"id": r.PathValue("id"), "status": j.status, "progress": progress}
		if j.status == "completed" {
			// generation_info is what the real server adds: paths on this machine.
			out["result"] = map[string]any{"output_format": "png", "images": []map[string]any{
				{"index": 0, "b64_json": j.image, "generation_info": "Model: " + *model}}}
		}
		if j.status == "failed" {
			out["error"] = map[string]any{"code": "generation_failed", "message": j.errMsg}
		}
		_ = json.NewEncoder(w).Encode(out)
	})
	mux.HandleFunc("POST /sdcpp/v1/jobs/{id}/cancel", func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		defer mu.Unlock()
		j, ok := jobs[r.PathValue("id")]
		if !ok {
			fail(w, http.StatusNotFound, `{"error":"no such job"}`)
			return
		}
		if !j.cancelled && j.status != "completed" && j.status != "failed" {
			j.cancelled = true
			if j.status == "queued" {
				// Not started: gone at once.
				j.status = "cancelled"
				stats.JobsCancelled++
			}
			close(j.cancel)
			if cancelLog != "" {
				f, err := os.OpenFile(cancelLog, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
				if err == nil {
					fmt.Fprintln(f, r.PathValue("id"))
					_ = f.Close()
				}
			}
		}
		fmt.Fprintf(w, `{"cancel_requested":true,"status":%q}`, j.status)
	})
	mux.HandleFunc("GET /debug/stats", func(w http.ResponseWriter, _ *http.Request) {
		mu.Lock()
		defer mu.Unlock()
		_ = json.NewEncoder(w).Encode(stats)
	})
	mux.HandleFunc("GET /debug/die", func(http.ResponseWriter, *http.Request) { os.Exit(3) })
	mux.HandleFunc("GET /progress", func(w http.ResponseWriter, _ *http.Request) {
		mu.Lock()
		defer mu.Unlock()
		permille := 0
		if !genStart.IsZero() && *imageDelay > 0 {
			permille = int(min(time.Since(genStart)*1000 / *imageDelay, 999))
		}
		fmt.Fprintf(w, `{"permille":%d}`, permille)
	})

	mux.HandleFunc("POST /v1/audio/speech", func(w http.ResponseWriter, r *http.Request) {
		var req map[string]any
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			fail(w, http.StatusBadRequest, `{"error":{"message":"bad json"}}`)
			return
		}
		mu.Lock()
		stats.Speech++
		stats.LastSpeech = req
		mu.Unlock()
		text, _ := req["input"].(string)
		switch {
		case req["voice"] == "ghost":
			fail(w, http.StatusBadRequest, `{"error":{"message":"voice ghost not found","type":"invalid_request_error"}}`)
			return
		case text == "boom":
			fail(w, http.StatusInternalServerError, `{"error":"synthesis failed"}`)
			return
		}
		pcm := fakeSpeechPCM(text)
		data, ctype := rt.PCM16WAV(pcm, fakeSampleRate, 1), "audio/x-wav"
		if req["response_format"] == "pcm" {
			data, ctype = pcm, ""
		}
		if ctype != "" {
			w.Header().Set("Content-Type", ctype)
		}
		// Streamed: the first half, a pause, the rest.
		half := len(data) / 2
		_, _ = w.Write(data[:half])
		w.(http.Flusher).Flush()
		time.Sleep(30 * time.Millisecond)
		_, _ = w.Write(data[half:])
	})

	mux.HandleFunc("POST /v1/images/generations", func(w http.ResponseWriter, r *http.Request) {
		var req map[string]any
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			fail(w, http.StatusBadRequest, `{"error":{"message":"bad json"}}`)
			return
		}
		prompt, _ := req["prompt"].(string)
		mu.Lock()
		stats.ImageStarted++
		stats.LastImage = req
		genStart = time.Now()
		running++
		stats.MaxGenerating = max(stats.MaxGenerating, running)
		mu.Unlock()
		defer func() {
			mu.Lock()
			running--
			mu.Unlock()
		}()
		switch {
		case strings.HasPrefix(prompt, "refuse"):
			fail(w, http.StatusUnprocessableEntity, `{"detail":"this prompt cannot be drawn"}`)
			return
		case strings.HasPrefix(prompt, "boom"):
			fail(w, http.StatusInternalServerError, `{"error":{"message":"CUDA out of memory"}}`)
			return
		}
		// The generation: it stops when the client goes away, unless this
		// runtime is one that does not look.
		select {
		case <-time.After(*imageDelay):
		case <-r.Context().Done():
			if !*ignoreCancel {
				mu.Lock()
				stats.ImageAborted++
				mu.Unlock()
				return
			}
			time.Sleep(*imageDelay)
		}
		mu.Lock()
		stats.ImageFinished++
		mu.Unlock()

		width, height, _ := rt.ParseSize(fmt.Sprint(req["size"]))
		if strings.HasPrefix(prompt, "wrong-size") {
			width, height = 8, 8
		}
		b64 := base64.StdEncoding.EncodeToString(fakePNG(width, height))
		switch {
		case strings.HasPrefix(prompt, "garbage"):
			b64 = base64.StdEncoding.EncodeToString([]byte("this is not an image"))
		case strings.HasPrefix(prompt, "data-url"):
			b64 = "data:image/png;base64," + b64
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{"created": time.Now().Unix(), "data": []map[string]string{{"b64_json": b64}}})
	})

	l, err := net.Listen("tcp", net.JoinHostPort(*host, fmt.Sprint(*port)))
	if err != nil {
		fmt.Fprintln(os.Stderr, "fake-media:", err)
		os.Exit(1)
	}
	// With a key, everything but the test's own back door needs it.
	handler := http.Handler(mux)
	if *apiKey != "" {
		handler = http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			// As on the real server, the front page answers anybody.
			open := r.URL.Path == "/" || strings.HasPrefix(r.URL.Path, "/debug/")
			if !open && r.Header.Get("Authorization") != "Bearer "+*apiKey {
				mu.Lock()
				stats.Unauthorized++
				mu.Unlock()
				fail(w, http.StatusUnauthorized, `{"error":{"code":401,"message":"Invalid API Key","type":"authentication_error"}}`)
				return
			}
			mux.ServeHTTP(w, r)
		})
	}
	_ = http.Serve(l, handler) //nolint:gosec // test helper
	os.Exit(0)
}

// fakePNG is what the fake draws: always a PNG, whatever was asked for,
// like a runtime that only writes one format.
func fakePNG(width, height int) []byte {
	img := image.NewNRGBA(image.Rect(0, 0, width, height))
	for y := range height {
		for x := range width {
			img.SetNRGBA(x, y, color.NRGBA{R: uint8(x), G: uint8(y), B: uint8(x ^ y), A: 255})
		}
	}
	var buf bytes.Buffer
	_ = png.Encode(&buf, img)
	return buf.Bytes()
}
