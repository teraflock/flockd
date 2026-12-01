package media

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"time"

	rt "github.com/teraflock/flockd/internal/runtime"
)

// maxPollFailures is how many polls in a row may fail before a job is
// given up: one lost poll is a blip, a runtime that stopped answering
// has crashed (the supervisor restarts it, and the job is gone with it).
const maxPollFailures = 5

// paintJob generates an image through the runtime's job API
// (ImageQuirks.Jobs): submit, poll for progress and the result, and, if
// the request ends before the job does, cancel it at the runtime. The
// stream opens at once; progress follows the runtime's own, and goes out
// at least every progressEvery even when it does not move.
func (i *instance) paintJob(ctx context.Context, req *rt.ImageRequest) rt.TokenStream {
	jobs := i.desc.Image.Jobs
	genCtx, cancel := i.requestContext(ctx)
	ch := make(chan rt.Chunk, 8)
	i.inflight.Add(1)
	go func() {
		defer close(ch)
		defer i.inflight.Add(-1)
		// One generation at a time on a runtime that says so: the wait
		// is here, where it reports progress, not in the runtime's queue.
		if !i.acquire(genCtx, ch) {
			return
		}
		defer i.release()

		fail := func(err error) {
			if genCtx.Err() == nil {
				rt.SendChunk(genCtx, ch, rt.MediaError(err))
			}
		}
		path, body := jobs.Submit(i.spec, req)
		status, raw, err := i.call(genCtx, http.MethodPost, path, body)
		switch {
		case err != nil:
			fail(fmt.Errorf("%s: %s: %w", i.desc.Family, path, err))
			return
		case status < 200 || status > 299:
			fail(i.refusal(path, status, raw))
			return
		}
		id, err := jobs.Started(raw)
		if err != nil {
			fail(fmt.Errorf("%s: %s: %w", i.desc.Family, path, err))
			return
		}
		// The job now exists at the runtime. However this function is
		// left, a job that has not ended there is cancelled there: a
		// cancelled request, a deadline, a client that went away or a
		// shutdown must not leave the GPU generating for nobody.
		ended := false
		defer func() {
			if !ended {
				i.cancelJob(id)
			}
		}()

		interval := jobs.PollInterval
		if interval <= 0 {
			interval = time.Second
		}
		poll := time.NewTicker(interval)
		defer poll.Stop()
		permille, failures, lastSent := 0, 0, time.Now()
		for {
			select {
			case <-genCtx.Done():
				return
			case <-poll.C:
			}
			pollPath := jobs.PollPath(id)
			status, raw, err := i.call(genCtx, http.MethodGet, pollPath, nil)
			if err == nil && status != http.StatusOK {
				err = fmt.Errorf("status %d: %s", status, runtimeErrorMessage(raw))
			}
			var st JobState
			if err == nil {
				st, err = jobs.State(raw)
			}
			if err != nil {
				if genCtx.Err() != nil {
					return
				}
				if failures++; failures >= maxPollFailures {
					fail(fmt.Errorf("%s: %s: %w", i.desc.Family, pollPath, err))
					return
				}
				continue
			}
			failures = 0
			switch st.Status {
			case JobDone:
				ended = true
				data, err := imageFromBase64(st.Image, req)
				if err != nil {
					fail(fmt.Errorf("%s: %s: %w", i.desc.Family, pollPath, err))
					return
				}
				w := rt.NewMediaWriter(genCtx, ch, rt.MediaMIME(req.Format), &rt.MediaInfo{Width: req.Width, Height: req.Height})
				if !w.Write(data) {
					return
				}
				rt.SendChunk(genCtx, ch, rt.Chunk{Done: true, FinishReason: "stop",
					Usage: &rt.Usage{OutputImages: 1, OutputPixels: int64(req.Width) * int64(req.Height)}})
				return
			case JobFailed:
				ended = true
				reason := st.Error
				if reason == "" {
					reason = "the generation failed"
				}
				fail(fmt.Errorf("%s: %s", i.desc.Family, reason))
				return
			case JobCancelled:
				ended = true
				fail(errors.New(i.desc.Family + ": the runtime cancelled the generation"))
				return
			}
			// Still queued or generating: say so when it moved, and in
			// any case often enough to count as a sign of life.
			if p := min(max(st.Permille, 0), 1000); p > permille || time.Since(lastSent) >= i.progressEvery {
				permille = max(permille, p)
				if !rt.SendChunk(genCtx, ch, rt.Chunk{Media: &rt.MediaPiece{ProgressPermille: permille}}) {
					return
				}
				lastSent = time.Now()
			}
		}
	}()
	return rt.NewChanStream(ch, cancel)
}

// cancelJob tells the runtime to stop a job. It runs when the request's
// own context has already ended, so it has a short one of its own.
func (i *instance) cancelJob(id string) {
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	path := i.desc.Image.Jobs.CancelPath(id)
	status, raw, err := i.call(ctx, http.MethodPost, path, nil)
	switch {
	case err != nil:
		i.log.Warn("could not cancel the generation at the runtime", "job", id, "err", err)
	case status < 200 || status > 299:
		i.log.Warn("the runtime refused to cancel the generation", "job", id, "status", status, "answer", runtimeErrorMessage(raw))
	default:
		i.log.Info("generation cancelled at the runtime", "job", id)
	}
}

// call makes one small request to the runtime and reads the whole answer.
func (i *instance) call(ctx context.Context, method, path string, body any) (status int, raw []byte, err error) {
	req, err := i.newRequest(ctx, method, path, body)
	if err != nil {
		return 0, nil, err
	}
	resp, err := i.client.Do(req)
	if err != nil {
		return 0, nil, err
	}
	defer resp.Body.Close()
	raw, err = io.ReadAll(io.LimitReader(resp.Body, maxImageResponse+1))
	if err != nil {
		return resp.StatusCode, nil, fmt.Errorf("read response: %w", err)
	}
	if len(raw) > maxImageResponse {
		return resp.StatusCode, nil, fmt.Errorf("the runtime's answer is larger than %d MiB", maxImageResponse>>20)
	}
	return resp.StatusCode, raw, nil
}
