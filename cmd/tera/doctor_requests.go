package main

// One small request for every kind of model that is loaded, sent to the
// local API the way an application on this machine would. Nothing is
// loaded or downloaded for it.

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/teraflock/flockd/internal/localapi/client"
	"github.com/teraflock/flockd/internal/localapi/gen"
)

// doctorRequests sends one request of a kind to a loaded model. A nil
// error means the answer was complete and of the right shape.
type doctorRequests interface {
	Try(ctx context.Context, kind string, m gen.ModelRow) error
}

// requestKinds are the kinds the local API serves, in the order reported.
var requestKinds = []string{"chat", "embedding", "decision", "speech", "image"}

const (
	doctorRequestTimeout = 30 * time.Second
	// An image or a sentence of speech on a slow machine takes longer.
	doctorMediaTimeout = 50 * time.Second
)

// kindOf is a row's kind; the daemon omits it for a model it does not
// know from the catalog, which can only be a chat model.
func kindOf(m gen.ModelRow) string {
	if m.Kind == nil || *m.Kind == "" {
		return "chat"
	}
	return *m.Kind
}

// checkRequests: does every kind of model that is loaded answer.
func checkRequests(ctx context.Context, env *doctorEnv) doctorResult {
	snap := env.daemonState()
	switch {
	case !snap.up():
		return doctorSkipped("The daemon is not answering, so no request can be tried.")
	case snap.ModelsErr != nil:
		return doctorSkipped("The daemon did not list its models, so no request was tried.")
	case env.requests == nil:
		return doctorSkipped("No request was tried.")
	}
	// The smallest loaded model of each kind.
	pick := map[string]gen.ModelRow{}
	for _, m := range snap.Models {
		k := kindOf(m)
		if cur, ok := pick[k]; m.Loaded && (!ok || m.SizeBytes < cur.SizeBytes) {
			pick[k] = m
		}
	}
	var kinds, absent []string
	for _, k := range requestKinds {
		if _, ok := pick[k]; ok {
			kinds = append(kinds, k)
		} else {
			absent = append(absent, k)
		}
	}
	if len(kinds) == 0 {
		return doctorSkipped("No model is loaded right now, so no request was tried. This check never loads or downloads one.")
	}

	type answer struct {
		err     error
		elapsed time.Duration
	}
	answers := make([]answer, len(kinds))
	var wg sync.WaitGroup
	for i, k := range kinds {
		wg.Add(1)
		go func() {
			defer wg.Done()
			defer func() {
				if r := recover(); r != nil {
					answers[i].err = fmt.Errorf("the check crashed: %v", r)
				}
			}()
			limit := doctorRequestTimeout
			if k == "speech" || k == "image" {
				limit = doctorMediaTimeout
			}
			rctx, cancel := context.WithTimeout(ctx, limit)
			defer cancel()
			start := time.Now()
			err := env.requests.Try(rctx, k, pick[k])
			answers[i] = answer{err, time.Since(start)}
		}()
	}
	wg.Wait()

	var f finding
	paused := 0
	for i, k := range kinds {
		id, a := pick[k].Id, answers[i]
		var apiErr *client.APIError
		switch {
		case a.err == nil:
			f.note("%s: %s answered in %.1f s.", k, id, a.elapsed.Seconds())
		case errors.As(a.err, &apiErr) && apiErr.NotServing():
			paused++
			f.note("%s: not tried, because the node is paused right now (see Daemon).", k)
		case errors.Is(a.err, context.DeadlineExceeded):
			f.raise(doctorWarn,
				"Run "+env.cmd("doctor")+" again when the node is less busy. If it stays this way, restart the node: "+env.restart()+".",
				"%s: %s did not finish within %.0f s. It may be busy with other work.", k, id, a.elapsed.Seconds())
		default:
			f.raise(doctorFail,
				"Look for the cause in "+env.cmd("logs")+", then restart the node: "+env.restart()+".",
				"%s: a small request to %s failed: %s.", k, id, shorten(strings.TrimSuffix(a.err.Error(), "."), 300))
		}
	}
	if paused == len(kinds) {
		return doctorSkipped("The node is paused right now (see Daemon), so it takes no requests.")
	}
	if len(absent) > 0 {
		f.note("Not tried, because no such model is loaded: %s.", strings.Join(absent, ", "))
	}
	return f.result()
}

// apiRequests is the production doctorRequests.
type apiRequests struct{ cl *client.Client }

func (a apiRequests) Try(ctx context.Context, kind string, m gen.ModelRow) error {
	switch kind {
	case "chat":
		res, err := a.cl.Chat(ctx, client.ChatRequest{
			Model: m.Id, MaxTokens: 8,
			Messages: []client.Message{{Role: "user", Content: "Say hello."}},
		})
		if err == nil && res.Content == "" && res.Reasoning == "" && res.Usage.CompletionTokens == 0 {
			err = errors.New("the answer is empty")
		}
		return err
	case "embedding":
		var out struct {
			Data []struct {
				Embedding []float64 `json:"embedding"`
			} `json:"data"`
		}
		if err := a.post(ctx, "/v1/embeddings", map[string]any{"model": m.Id, "input": "hello"}, &out); err != nil {
			return err
		}
		if len(out.Data) == 0 || len(out.Data[0].Embedding) == 0 {
			return errors.New("the answer has no embedding")
		}
	case "decision":
		var out struct {
			Answers map[string]json.RawMessage `json:"answers"`
		}
		body := map[string]any{"model": m.Id, "state": "The light is on.", "questions": map[string]any{
			"on": map[string]any{"type": "noul", "instructions": "Is the light on?"},
		}}
		if err := a.post(ctx, "/v1/systemone", body, &out); err != nil {
			return err
		}
		if len(out.Answers["on"]) == 0 {
			return errors.New("the answer has no decision")
		}
	case "speech":
		if m.Voices == nil || len(*m.Voices) == 0 {
			return errors.New("the model lists no voice")
		}
		raw, err := a.cl.PostV1(ctx, "/v1/audio/speech", map[string]any{"model": m.Id, "input": "Hello.", "voice": (*m.Voices)[0]})
		if err != nil {
			return err
		}
		if len(raw) == 0 {
			return errors.New("the answer has no sound")
		}
	case "image":
		body := map[string]any{"model": m.Id, "prompt": "a red circle"}
		if s := smallestSize(m.Sizes); s != "" {
			body["size"] = s
		}
		var out struct {
			Data []struct {
				B64 string `json:"b64_json"`
			} `json:"data"`
		}
		if err := a.post(ctx, "/v1/images/generations", body, &out); err != nil {
			return err
		}
		if len(out.Data) == 0 || out.Data[0].B64 == "" {
			return errors.New("the answer has no image")
		}
	default:
		return fmt.Errorf("unknown kind %q", kind)
	}
	return nil
}

func (a apiRequests) post(ctx context.Context, path string, body, out any) error {
	raw, err := a.cl.PostV1(ctx, path, body)
	if err != nil {
		return err
	}
	if err := json.NewDecoder(bytes.NewReader(raw)).Decode(out); err != nil {
		return fmt.Errorf("the answer cannot be read: %w", err)
	}
	return nil
}

// smallestSize picks the "<width>x<height>" with the fewest pixels.
func smallestSize(sizes *[]string) string {
	best, bestArea := "", 0
	if sizes == nil {
		return ""
	}
	for _, s := range *sizes {
		ws, hs, _ := strings.Cut(s, "x")
		w, err1 := strconv.Atoi(ws)
		h, err2 := strconv.Atoi(hs)
		if err1 == nil && err2 == nil && (best == "" || w*h < bestArea) {
			best, bestArea = s, w*h
		}
	}
	return best
}
