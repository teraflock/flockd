package main

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	"github.com/teraflock/flockd/internal/localapi/client"
	"github.com/teraflock/flockd/internal/localapi/client/clienttest"
	"github.com/teraflock/flockd/internal/localapi/gen"
)

type stubRequests struct {
	mu   sync.Mutex
	got  map[string]string
	errs map[string]error
}

func (s *stubRequests) Try(_ context.Context, kind string, m gen.ModelRow) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.got == nil {
		s.got = map[string]string{}
	}
	s.got[kind] = m.Id
	return s.errs[kind]
}

func row(id, kind string, loaded bool, size int64) gen.ModelRow {
	return gen.ModelRow{Id: id, Kind: &kind, Loaded: loaded, State: "ready", SizeBytes: size}
}

func TestCheckRequests(t *testing.T) {
	five := []gen.ModelRow{
		row("big", "chat", true, 9), row("small", "chat", true, 2), row("tiny-not-loaded", "chat", false, 1),
		row("emb", "embedding", true, 1), row("dec", "decision", true, 1), row("voice", "speech", true, 1), row("img", "image", true, 1),
	}
	paused := &client.APIError{Status: http.StatusServiceUnavailable, Message: "node is not serving right now"}
	stub := &stubRequests{}
	runDoctorCases(t, checkRequests, []doctorCase{
		{name: "every kind", want: doctorPass,
			mutate: func(env *doctorEnv, d *stubDaemon) { d.models, env.requests = five, stub },
			detail: []string{"chat: small answered", "embedding: emb", "decision: dec", "speech: voice", "image: img"}, absent: []string{"Not tried"}},
		{name: "names what it did not try", want: doctorPass,
			mutate: func(env *doctorEnv, d *stubDaemon) { d.models, env.requests = five[:4], &stubRequests{} },
			detail: []string{"no such model is loaded: decision, speech, image"}},
		{name: "one kind fails", want: doctorFail,
			mutate: func(env *doctorEnv, d *stubDaemon) {
				d.models = five
				env.requests = &stubRequests{errs: map[string]error{"speech": errors.New("the answer has no sound")}}
			}, detail: []string{"chat: small answered", "speech: a small request to voice failed: the answer has no sound."}, remedy: []string{"logs"}},
		{name: "slow is a warning", want: doctorWarn,
			mutate: func(env *doctorEnv, d *stubDaemon) {
				d.models, env.requests = five, &stubRequests{errs: map[string]error{"image": context.DeadlineExceeded}}
			}, detail: []string{"image: img did not finish"}},
		{name: "paused is not a failure", want: doctorSkip,
			mutate: func(env *doctorEnv, d *stubDaemon) {
				d.models, env.requests = five[:1], &stubRequests{errs: map[string]error{"chat": paused}}
			}, detail: []string{"paused"}},
		{name: "nothing loaded", want: doctorSkip,
			mutate: func(env *doctorEnv, d *stubDaemon) { d.models, env.requests = five[2:3], &stubRequests{} },
			detail: []string{"never loads or downloads"}},
		{name: "daemon down", want: doctorSkip,
			mutate: func(env *doctorEnv, d *stubDaemon) { d.statusErr, env.requests = daemonDownErr(), &stubRequests{} }},
	})
	if stub.got["chat"] != "small" {
		t.Errorf("chat went to %q, want the smallest loaded model", stub.got["chat"])
	}
}

// The production requests: chat against the real local API, and each
// other kind's route and body against a recorder.
func TestAPIRequests(t *testing.T) {
	srv := clienttest.New(t, clienttest.Options{})
	cl, err := client.New(client.Options{API: srv.URL, DataDir: t.TempDir(), Token: srv.Token})
	if err != nil {
		t.Fatal(err)
	}
	if err := (apiRequests{cl}).Try(t.Context(), "chat", gen.ModelRow{Id: clienttest.Model}); err != nil {
		t.Errorf("chat against the local API: %v", err)
	}
	if err := (apiRequests{cl}).Try(t.Context(), "chat", gen.ModelRow{Id: "no-such-model"}); err == nil {
		t.Error("an unknown model passed")
	}

	answers := map[string]string{
		"/v1/embeddings":         `{"data":[{"embedding":[0.1]}]}`,
		"/v1/systemone":          `{"answers":{"on":{"type":"noul","noul":0.9}}}`,
		"/v1/audio/speech":       "RIFF",
		"/v1/images/generations": `{"data":[{"b64_json":"aGk="}]}`,
	}
	bodies := map[string]map[string]any{}
	empty := false
	fake := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		_ = json.NewDecoder(r.Body).Decode(&body)
		bodies[r.URL.Path] = body
		switch {
		case !empty:
			_, _ = io.WriteString(w, answers[r.URL.Path])
		case r.URL.Path != "/v1/audio/speech":
			_, _ = io.WriteString(w, "{}")
		}
	}))
	defer fake.Close()
	cl, err = client.New(client.Options{API: fake.URL, DataDir: t.TempDir(), Token: "x"})
	if err != nil {
		t.Fatal(err)
	}
	m := gen.ModelRow{Id: "m", Voices: &[]string{"ada", "bob"}, Sizes: &[]string{"1024x1024", "512x512", "odd"}}
	for _, kind := range requestKinds[1:] {
		empty = false
		if err := (apiRequests{cl}).Try(t.Context(), kind, m); err != nil {
			t.Errorf("%s: %v", kind, err)
		}
		empty = true
		if err := (apiRequests{cl}).Try(t.Context(), kind, m); err == nil {
			t.Errorf("%s: an empty answer passed", kind)
		}
	}
	if b := bodies["/v1/audio/speech"]; b["voice"] != "ada" || b["model"] != "m" {
		t.Errorf("speech body = %v", b)
	}
	if b := bodies["/v1/images/generations"]; b["size"] != "512x512" {
		t.Errorf("image body = %v", b)
	}
	if q := bodies["/v1/systemone"]["questions"]; q == nil || !strings.Contains(bodies["/v1/systemone"]["state"].(string), "light") {
		t.Errorf("decision body = %v", bodies["/v1/systemone"])
	}
}
