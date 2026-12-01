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
		// The submit is not tied to the request: cancelled while it is in
		// flight, the runtime would have the job and the adapter would
		// not know its name to cancel it. It is short either way.
		path, body := jobs.Submit(i.spec, req)
		subCtx, subDone := context.WithTimeout(i.lifeCtx(), submitTimeout)
		status, raw, err := i.call(subCtx, http.MethodPost, path, body)
		subDone()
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

		// The first polls come quickly and then space out to the
		// family's interval: a small model is done in half a second and
		// should not wait out a whole interval for somebody to notice,
		// and a large one is not asked sixty times a second for a minute.
		ceiling := jobs.PollInterval
		if ceiling <= 0 {
			ceiling = time.Second
		}
		wait := min(firstPoll, ceiling)
		permille, failures, lastSent := 0, 0, time.Now()
		for {
			select {
			case <-genCtx.Done():
				return
			case <-time.After(wait):
			}
			wait = min(wait*3/2, ceiling)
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

// firstPoll is how soon a job is first asked about.
const firstPoll = 50 * time.Millisecond

// submitTimeout bounds the submit of a job, which the runtime answers at
// once: it only queues.
const submitTimeout = 30 * time.Second

// lifeCtx is the instance's own context: it ends at shutdown, not with
// any one request.
func (i *instance) lifeCtx() context.Context {
	if i.life == nil {
		return context.Background()
	}
	return i.life
}

// cancelSettle bounds the wait for a cancelled job to actually stop.
const cancelSettle = 30 * time.Second

// cancelJob tells the runtime to stop a job and waits until it has. A
// running job is only asked to stop: it goes on to its next checkpoint
// (the end of the sampling step it is in) and is "generating" until
// then. The caller holds the runtime's one slot meanwhile, so the next
// request is not queued behind work that is still winding down. It runs
// when the request's own context has already ended, so it has one of its
// own.
func (i *instance) cancelJob(id string) {
	ctx, cancel := context.WithTimeout(context.Background(), cancelSettle)
	defer cancel()
	jobs := i.desc.Image.Jobs
	start := time.Now()
	status, raw, err := i.call(ctx, http.MethodPost, jobs.CancelPath(id), nil)
	switch {
	case err != nil:
		i.log.Warn("could not cancel the generation at the runtime", "job", id, "err", err)
		return
	case status < 200 || status > 299:
		i.log.Warn("the runtime refused to cancel the generation", "job", id, "status", status, "answer", runtimeErrorMessage(raw))
		return
	}
	for wait := firstPoll; ; wait = min(wait*3/2, time.Second) {
		status, raw, err := i.call(ctx, http.MethodGet, jobs.PollPath(id), nil)
		if err != nil || status != http.StatusOK {
			break // the runtime is gone or has forgotten the job: nothing is running
		}
		if st, err := jobs.State(raw); err != nil || st.Status != JobRunning {
			break
		}
		select {
		case <-ctx.Done():
			i.log.Warn("the generation is still running at the runtime after it was cancelled", "job", id, "waited", cancelSettle)
			return
		case <-i.ending():
			return // shutting down: the process is about to be stopped anyway
		case <-time.After(wait):
		}
	}
	i.log.Info("generation cancelled at the runtime", "job", id, "took", time.Since(start).Round(time.Millisecond))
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

// ending is closed when the instance shuts down (never, for an instance
// that has no lifetime of its own).
func (i *instance) ending() <-chan struct{} {
	if i.life == nil {
		return nil
	}
	return i.life.Done()
}
