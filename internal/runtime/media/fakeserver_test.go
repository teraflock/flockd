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
}

// fakeSampleRate is the fake's audio: 16-bit mono, 20 ms per character.
const (
	fakeSampleRate = 24000
	fakeMSPerChar  = 20
)

func fakeSpeechPCM(text string) []byte {
	return make([]byte, fakeSampleRate*2*utf8.RuneCountInString(text)*fakeMSPerChar/1000)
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
	_ = fs.Parse(args)

	// A runtime refuses to start without its files, and says so on stderr.
	for role, path := range map[string]string{"model": *model, "voices": *voices, "vae": *vae, "encoder": *encoder} {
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
	)
	fail := func(w http.ResponseWriter, status int, body string) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(status)
		_, _ = w.Write([]byte(body))
	}
	mux := http.NewServeMux()
	mux.HandleFunc("GET /health", func(w http.ResponseWriter, _ *http.Request) { _, _ = w.Write([]byte(`{"status":"ok"}`)) })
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
		mu.Unlock()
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
	_ = http.Serve(l, mux) //nolint:gosec // test helper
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
