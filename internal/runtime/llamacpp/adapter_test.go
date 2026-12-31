package llamacpp

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"image"
	"image/color"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	rt "github.com/teraflock/flockd/internal/runtime"
	"github.com/teraflock/flockd/internal/runtime/supervise"
)

// fakeLlamaServer emulates the subset of llama-server's OpenAI-compatible
// API the adapter uses.
func fakeLlamaServer(t *testing.T) *httptest.Server {
	t.Helper()
	mux := http.NewServeMux()
	mux.HandleFunc("/health", func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte(`{"status":"ok","slots_idle":4,"slots_processing":1}`))
	})
	stream := func(w http.ResponseWriter, deltas []string, completionStyle bool) {
		w.Header().Set("Content-Type", "text/event-stream")
		fl := w.(http.Flusher)
		for _, d := range deltas {
			if completionStyle {
				fmt.Fprintf(w, "data: {\"choices\":[{\"text\":%q,\"finish_reason\":null}]}\n\n", d)
			} else {
				fmt.Fprintf(w, "data: {\"choices\":[{\"delta\":{\"content\":%q},\"finish_reason\":null}]}\n\n", d)
			}
			fl.Flush()
		}
		fmt.Fprint(w, "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":7,\"completion_tokens\":3}}\n\n")
		fmt.Fprint(w, "data: [DONE]\n\n")
		fl.Flush()
	}
	mux.HandleFunc("/v1/chat/completions", func(w http.ResponseWriter, r *http.Request) {
		var req oaChatRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil || !req.Stream {
			http.Error(w, "bad request", http.StatusBadRequest)
			return
		}
		if req.Seed == nil {
			http.Error(w, "seed must always be set", http.StatusBadRequest)
			return
		}
		stream(w, []string{"Hello", " from", " llama"}, false)
	})
	mux.HandleFunc("/v1/completions", func(w http.ResponseWriter, _ *http.Request) {
		stream(w, []string{"one", " two"}, true)
	})
	mux.HandleFunc("/v1/embeddings", func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte(`{"data":[{"embedding":[0.1,0.2]},{"embedding":[0.3,0.4]}],"usage":{"prompt_tokens":5}}`))
	})
	return httptest.NewServer(mux)
}

func testInstance(t *testing.T, url string) *instance {
	t.Helper()
	return &instance{
		spec:    rt.ModelSpec{ID: "test-model"},
		sup:     supervise.New(supervise.Options{Name: "llama-server", Prefix: "llamacpp", Bin: "/bin/false", URL: url}),
		baseURL: url,
		client:  &http.Client{},
	}
}

func TestAdapterChatStreaming(t *testing.T) {
	srv := fakeLlamaServer(t)
	defer srv.Close()
	inst := testInstance(t, srv.URL)

	ts, err := inst.Complete(context.Background(), rt.CompletionRequest{
		Kind:     rt.KindChat,
		Messages: []rt.Message{{Role: "user", Content: "hi"}},
		Params:   rt.GenerationParams{Seed: 7, MaxTokens: 16},
	})
	if err != nil {
		t.Fatal(err)
	}
	text, usage, finish, err := rt.Drain(ts)
	if err != nil {
		t.Fatal(err)
	}
	if text != "Hello from llama" {
		t.Errorf("text = %q", text)
	}
	if finish != "stop" || usage.PromptTokens != 7 || usage.CompletionTokens != 3 {
		t.Errorf("finish=%q usage=%+v", finish, usage)
	}
}

func TestAdapterCompletionStreaming(t *testing.T) {
	srv := fakeLlamaServer(t)
	defer srv.Close()
	inst := testInstance(t, srv.URL)

	ts, err := inst.Complete(context.Background(), rt.CompletionRequest{
		Kind:   rt.KindCompletion,
		Prompt: "count:",
		Params: rt.GenerationParams{Seed: 1},
	})
	if err != nil {
		t.Fatal(err)
	}
	text, _, _, err := rt.Drain(ts)
	if err != nil || text != "one two" {
		t.Errorf("text = %q, err = %v", text, err)
	}
}

func TestAdapterEmbeddings(t *testing.T) {
	srv := fakeLlamaServer(t)
	defer srv.Close()
	inst := testInstance(t, srv.URL)

	ts, err := inst.Complete(context.Background(), rt.CompletionRequest{
		Kind:           rt.KindEmbedding,
		EmbeddingInput: []string{"a", "b"},
	})
	if err != nil {
		t.Fatal(err)
	}
	c, err := ts.Recv()
	if err != nil {
		t.Fatal(err)
	}
	if len(c.Embeddings) != 2 || c.Embeddings[1][1] != 0.4 {
		t.Errorf("embeddings = %v", c.Embeddings)
	}
	if c.Usage == nil || c.Usage.PromptTokens != 5 {
		t.Errorf("usage = %+v", c.Usage)
	}
}

func TestAdapterServerError(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		http.Error(w, `{"error":"model exploded"}`, http.StatusInternalServerError)
	}))
	defer srv.Close()
	inst := testInstance(t, srv.URL)
	_, err := inst.Complete(context.Background(), rt.CompletionRequest{
		Kind:     rt.KindChat,
		Messages: []rt.Message{{Role: "user", Content: "hi"}},
	})
	if err == nil || !strings.Contains(err.Error(), "500") {
		t.Fatalf("want 500 error, got %v", err)
	}
}

func TestAdapterHealth(t *testing.T) {
	srv := fakeLlamaServer(t)
	defer srv.Close()
	inst := testInstance(t, srv.URL)
	st, err := inst.Health(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if !st.Healthy || st.QueueDepth != 1 || st.ModelID != "test-model" {
		t.Errorf("stats = %+v", st)
	}
}

// A reasoning model's chain-of-thought arrives as reasoning_content deltas
// (--reasoning-format deepseek); both streams are relayed, one token per
// delta, so billing and canary diffs see everything the model produced.
func TestAdapterRelaysReasoningContent(t *testing.T) {
	mux := http.NewServeMux()
	mux.HandleFunc("/v1/chat/completions", func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		fl := w.(http.Flusher)
		frames := []string{
			`{"choices":[{"delta":{"role":"assistant","reasoning_content":"Let me"},"finish_reason":null}]}`,
			`{"choices":[{"delta":{"reasoning_content":" think."},"finish_reason":null}]}`,
			`{"choices":[{"delta":{"content":"Four"},"finish_reason":null}]}`,
			`{"choices":[{"delta":{"content":"."},"finish_reason":null}]}`,
			`{"choices":[{"delta":{},"finish_reason":"length"}],"usage":{"prompt_tokens":9,"completion_tokens":4}}`,
		}
		for _, f := range frames {
			fmt.Fprintf(w, "data: %s\n\n", f)
			fl.Flush()
		}
		fmt.Fprint(w, "data: [DONE]\n\n")
		fl.Flush()
	})
	srv := httptest.NewServer(mux)
	defer srv.Close()
	inst := testInstance(t, srv.URL)

	ts, err := inst.Complete(context.Background(), rt.CompletionRequest{
		Kind:     rt.KindChat,
		Messages: []rt.Message{{Role: "user", Content: "2+2?"}},
		Params:   rt.GenerationParams{Seed: 1},
	})
	if err != nil {
		t.Fatal(err)
	}
	tokens := 0
	var text, reasoning string
	for {
		c, rerr := ts.Recv()
		if rerr != nil {
			break
		}
		tokens += c.TokenCount
		text += c.Delta
		reasoning += c.Reasoning
		if c.Done {
			if c.FinishReason != "length" || c.Usage == nil || c.Usage.CompletionTokens != 4 {
				t.Errorf("final chunk = %+v", c)
			}
			break
		}
	}
	if reasoning != "Let me think." || text != "Four." {
		t.Errorf("reasoning=%q text=%q", reasoning, text)
	}
	if tokens != 4 {
		t.Errorf("relayed %d tokens, want 4 (reasoning tokens count)", tokens)
	}
}

// The accel that governs GPU offload is the one the Fetcher resolved, not
// the one detection preferred: a chain that fell through to the CPU build
// must not pass --n-gpu-layers (flockd#21).
func TestAdapterSelectedAccelFollowsTheResolvedBuild(t *testing.T) {
	a := &Adapter{Accels: []string{"rocm", "vulkan", "cpu-avx2"}, VRAMMB: 24560, Log: slog.New(slog.DiscardHandler)}
	if got := a.SelectedAccel(); got != "rocm" {
		t.Fatalf("before Load: SelectedAccel = %q, want the preferred lane", got)
	}
	a.record(Selection{Accel: "vulkan", BuildID: "b1", Reason: "no rocm artifact for linux/amd64"})
	if got := a.SelectedAccel(); got != "vulkan" {
		t.Errorf("after vulkan pick: SelectedAccel = %q", got)
	}
	if ngl := a.gpuLayers(rt.ModelSpec{Path: "nope"}, rt.ResourceBudget{}); ngl != 999 {
		t.Errorf("vulkan build: gpuLayers = %d, want full offload", ngl)
	}
	a.record(Selection{Accel: "cpu-avx2", BuildID: "b1", Reason: "no rocm/vulkan artifact for linux/amd64"})
	if ngl := a.gpuLayers(rt.ModelSpec{Path: "nope"}, rt.ResourceBudget{}); ngl != 0 {
		t.Errorf("cpu build: gpuLayers = %d, want 0", ngl)
	}
	// A local binary has no known backend: assume the preferred lane.
	a.record(Selection{Accel: "", BuildID: "local-binary", Reason: "configured llama_server_path"})
	if got := a.SelectedAccel(); got != "rocm" {
		t.Errorf("local binary: SelectedAccel = %q, want preferred", got)
	}
	// Legacy single-accel construction still works.
	legacy := &Adapter{Accel: "metal"}
	if got := legacy.SelectedAccel(); got != "metal" || len(legacy.chain()) != 1 {
		t.Errorf("legacy Accel field: SelectedAccel = %q, chain = %v", got, legacy.chain())
	}
	if got := (&Adapter{}).SelectedAccel(); got != "" {
		t.Errorf("empty adapter: SelectedAccel = %q", got)
	}
}

// llama-server closes kept-alive connections after a few idle seconds; a
// POST that picks such a connection must be resent, not failed.
func TestPostSurvivesAClosedKeepAliveConnection(t *testing.T) {
	var hits int
	srv := httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		hits++
		_, _ = w.Write([]byte(`{"data":[{"embedding":[0.1]}],"usage":{"prompt_tokens":1}}`))
	}))
	srv.Start()
	defer srv.Close()
	inst := testInstance(t, srv.URL)
	embed := func() error {
		ts, err := inst.Complete(context.Background(), rt.CompletionRequest{Kind: rt.KindEmbedding, EmbeddingInput: []string{"a"}})
		if err != nil {
			return err
		}
		_, err = ts.Recv()
		return err
	}
	if err := embed(); err != nil {
		t.Fatal(err)
	}
	// The server drops its idle connections; the client still holds one.
	srv.CloseClientConnections()
	for n := range 20 {
		if err := embed(); err != nil {
			t.Fatalf("request %d after the server closed the idle connection: %v", n, err)
		}
		srv.CloseClientConnections()
	}
	if hits != 21 {
		t.Fatalf("server saw %d requests, want 21", hits)
	}
}

// A request with no token cap must reach llama-server with no max_tokens
// at all: that is what makes it generate until the model stops or the
// context is full. A zero sent as a number would be a different request.
func TestNoMaxTokensIsNotSent(t *testing.T) {
	for _, tc := range []struct {
		name string
		max  int
		want any
	}{
		{"no cap", 0, nil},
		{"capped", 16, float64(16)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var got map[string]any
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if err := json.NewDecoder(r.Body).Decode(&got); err != nil {
					t.Errorf("decode: %v", err)
				}
				w.Header().Set("Content-Type", "text/event-stream")
				_, _ = io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"length\"}]}\n\ndata: [DONE]\n\n")
			}))
			defer srv.Close()
			ts, err := testInstance(t, srv.URL).Complete(context.Background(), rt.CompletionRequest{
				Kind:     rt.KindChat,
				Messages: []rt.Message{{Role: "user", Content: "hi"}},
				Params:   rt.GenerationParams{Seed: 7, MaxTokens: tc.max},
			})
			if err != nil {
				t.Fatal(err)
			}
			_, _, finish, err := rt.Drain(ts)
			if err != nil {
				t.Fatal(err)
			}
			if finish != "length" {
				t.Errorf("finish = %q, want the runtime's own (length)", finish)
			}
			if v, sent := got["max_tokens"]; tc.want == nil && sent {
				t.Errorf("max_tokens sent as %v, want it left out", v)
			} else if tc.want != nil && v != tc.want {
				t.Errorf("max_tokens = %v, want %v", v, tc.want)
			}
		})
	}
}

// llama-server, asked with timings_per_token, puts the counts so far on
// every chunk: prompt_n evaluated plus cache_n reused is the prompt, and
// predicted_n the completion. The adapter asks for them and hands them on
// as Chunk.Running; the final Usage still comes from the usage frame.
func TestRunningUsageComesFromPerChunkTimings(t *testing.T) {
	var asked map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if err := json.NewDecoder(r.Body).Decode(&asked); err != nil {
			t.Errorf("decode: %v", err)
		}
		w.Header().Set("Content-Type", "text/event-stream")
		// Shapes recorded from llamacpp-b11382-3: a role chunk with no
		// timings, token chunks with them, the finish chunk without,
		// then the usage frame.
		_, _ = io.WriteString(w, `data: {"choices":[{"delta":{"role":"assistant","content":null},"finish_reason":null}]}

data: {"choices":[{"delta":{"content":"Aug"},"finish_reason":null}],"timings":{"prompt_n":1,"cache_n":30,"predicted_n":1}}

data: {"choices":[{"delta":{"content":"ustus"},"finish_reason":null}],"timings":{"prompt_n":1,"cache_n":30,"predicted_n":2}}

data: {"choices":[{"delta":{"content":"."},"finish_reason":null}]}

data: {"choices":[{"delta":{},"finish_reason":"stop"}]}

data: {"choices":[],"usage":{"prompt_tokens":31,"completion_tokens":3},"timings":{"prompt_n":1,"cache_n":30,"predicted_n":3}}

data: [DONE]

`)
	}))
	defer srv.Close()
	ts, err := testInstance(t, srv.URL).Complete(context.Background(), rt.CompletionRequest{
		Kind:     rt.KindChat,
		Messages: []rt.Message{{Role: "user", Content: "hi"}},
		Params:   rt.GenerationParams{Seed: 7},
	})
	if err != nil {
		t.Fatal(err)
	}
	defer ts.Close()
	if asked["timings_per_token"] != true {
		t.Errorf("timings_per_token = %v, want it asked for", asked["timings_per_token"])
	}
	var running []*rt.Usage
	var final *rt.Usage
	for {
		c, rerr := ts.Recv()
		if rerr != nil {
			break
		}
		if c.Done {
			final = c.Usage
			if c.Running != nil {
				t.Errorf("done chunk has a running count %+v", c.Running)
			}
			continue
		}
		running = append(running, c.Running)
	}
	if len(running) != 3 {
		t.Fatalf("%d token chunks, want 3", len(running))
	}
	for i, want := range []rt.Usage{{PromptTokens: 31, CompletionTokens: 1}, {PromptTokens: 31, CompletionTokens: 2}} {
		if running[i] == nil || *running[i] != want {
			t.Errorf("chunk %d running = %+v, want %+v", i, running[i], want)
		}
	}
	if running[2] != nil {
		t.Errorf("a chunk without timings got a running count %+v", running[2])
	}
	if final == nil || final.PromptTokens != 31 || final.CompletionTokens != 3 {
		t.Errorf("final usage = %+v", final)
	}
}

// Reasoning effort reaches llama-server as chat-template arguments (both
// catalogued runtime builds read those; only the newer reads a top-level
// reasoning_effort). No effort sends none, and a raw completion, which
// has no template, never does.
func TestReasoningEffortIsSentAsTemplateArguments(t *testing.T) {
	for _, tc := range []struct {
		name   string
		kind   rt.Kind
		effort string
		want   map[string]any
	}{
		{"default", rt.KindChat, "", nil},
		{"none", rt.KindChat, rt.ReasoningNone, map[string]any{"enable_thinking": false, "reasoning_effort": "low"}},
		{"low", rt.KindChat, rt.ReasoningLow, map[string]any{"reasoning_effort": "low"}},
		{"medium", rt.KindChat, rt.ReasoningMedium, map[string]any{"reasoning_effort": "medium"}},
		{"high", rt.KindChat, rt.ReasoningHigh, map[string]any{"reasoning_effort": "high"}},
		{"unknown value", rt.KindChat, "maximum", nil},
		{"completion", rt.KindCompletion, rt.ReasoningNone, nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var got map[string]any
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.Method != http.MethodPost {
					// /props: a build that reports nothing about its template.
					http.NotFound(w, r)
					return
				}
				if err := json.NewDecoder(r.Body).Decode(&got); err != nil {
					t.Errorf("decode: %v", err)
				}
				w.Header().Set("Content-Type", "text/event-stream")
				_, _ = io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"},\"text\":\"ok\",\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n")
			}))
			defer srv.Close()
			ts, err := testInstance(t, srv.URL).Complete(context.Background(), rt.CompletionRequest{
				Kind:     tc.kind,
				Prompt:   "hi",
				Messages: []rt.Message{{Role: "user", Content: "hi"}},
				Params:   rt.GenerationParams{Seed: 7, ReasoningEffort: tc.effort},
			})
			if err != nil {
				t.Fatal(err)
			}
			if _, _, _, err := rt.Drain(ts); err != nil {
				t.Fatal(err)
			}
			kw, sent := got["chat_template_kwargs"]
			if tc.want == nil {
				if sent {
					t.Fatalf("chat_template_kwargs sent as %v, want none", kw)
				}
				return
			}
			have, _ := kw.(map[string]any)
			if len(have) != len(tc.want) {
				t.Fatalf("chat_template_kwargs = %v, want %v", kw, tc.want)
			}
			for k, v := range tc.want {
				if have[k] != v {
					t.Errorf("chat_template_kwargs[%q] = %v, want %v", k, have[k], v)
				}
			}
		})
	}
}

// An image part with transparency goes to the runtime flattened.
func TestTransparentImagePartsAreFlattenedOnTheWayToTheRuntime(t *testing.T) {
	src := image.NewNRGBA(image.Rect(0, 0, 2, 2))
	src.SetNRGBA(0, 0, color.NRGBA{A: 255})
	raw := encodePNG(t, src)
	msgs := oaMessages([]rt.Message{{Role: "user", Parts: []rt.ContentPart{
		{Text: "what is this?"},
		{Image: &rt.Image{Data: raw, MIME: "image/png"}},
	}}})
	parts, ok := msgs[0].Content.([]oaContentPart)
	if !ok || len(parts) != 2 || parts[1].ImageURL == nil {
		t.Fatalf("content = %#v", msgs[0].Content)
	}
	b64, found := strings.CutPrefix(parts[1].ImageURL.URL, "data:image/png;base64,")
	if !found {
		t.Fatalf("url = %.40s", parts[1].ImageURL.URL)
	}
	data, err := base64.StdEncoding.DecodeString(b64)
	if err != nil {
		t.Fatal(err)
	}
	if bytes.Equal(data, raw) {
		t.Fatal("the transparent PNG was sent as it came")
	}
	if got := rgbAt(decodePNG(t, data), 1, 1); got != [4]uint8{255, 255, 255, 255} {
		t.Errorf("transparent pixel reached the runtime as %v, want white", got)
	}
}

// A failure after the stream opened is an event with `error` and no
// choices, under HTTP 200. It must end the stream as an error, never as
// an empty completion that stopped normally.
func TestParseSSEErrorEventIsAnError(t *testing.T) {
	for name, body := range map[string]string{
		"object":           "data: {\"error\":{\"code\":500,\"message\":\"Compute error.\",\"type\":\"server_error\"}}\n\n",
		"string":           "data: {\"error\":\"Compute error.\"}\n\n",
		"after some text":  "data: {\"choices\":[{\"delta\":{\"content\":\"Hel\"}}]}\n\ndata: {\"error\":{\"message\":\"Compute error.\"}}\n\ndata: [DONE]\n\n",
		"followed by done": "data: {\"error\":{\"message\":\"Compute error.\"}}\n\ndata: [DONE]\n\n",
	} {
		ch := make(chan rt.Chunk, 8)
		resp := &http.Response{Body: io.NopCloser(strings.NewReader(body))}
		parseSSE(context.Background(), resp, ch, nil)
		close(ch)
		var last rt.Chunk
		for c := range ch {
			last = c
		}
		if !last.Done || last.FinishReason != "error" || !strings.Contains(last.Err, "Compute error.") {
			t.Errorf("%s: last chunk = %+v, want Done with finish_reason error carrying the message", name, last)
		}
	}
}

// A null or absent `error` is not one.
func TestParseSSEWithoutErrorStops(t *testing.T) {
	body := "data: {\"error\":null,\"choices\":[{\"delta\":{\"content\":\"Hi\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n"
	ch := make(chan rt.Chunk, 8)
	parseSSE(context.Background(), &http.Response{Body: io.NopCloser(strings.NewReader(body))}, ch, nil)
	close(ch)
	var text string
	var last rt.Chunk
	for c := range ch {
		text += c.Delta
		last = c
	}
	if text != "Hi" || last.FinishReason != "stop" || last.Err != "" {
		t.Errorf("text %q, last chunk %+v", text, last)
	}
}
