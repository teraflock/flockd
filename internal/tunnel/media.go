package tunnel

import (
	"context"
	"errors"
	"io"
	"sync"
	"time"

	rt "github.com/teraflock/flockd/internal/runtime"
	tunnelv1 "github.com/teraflock/proto/gen/go/flock/tunnel/v1"
	typesv1 "github.com/teraflock/proto/gen/go/flock/types/v1"
)

// Media output over the tunnel (kind=SPEECH, kind=IMAGE; proto design
// note 2026-11-30-media-output). The gateway resolved every default, so
// the dispatch says exactly what to produce. The answer is a file sent as
// MediaChunks: data in order in pieces of at most 256 KiB (the first
// carrying mime and info), a progress chunk whenever the node has been
// silent for a while with nothing sent yet, and one last chunk that is
// either done (with usage) or an error.

func speechFromProto(in *typesv1.SpeechInput) *rt.SpeechRequest {
	return &rt.SpeechRequest{
		Text:     in.GetText(),
		Voice:    in.GetVoice(),
		Format:   in.GetFormat(),
		Speed:    in.GetSpeed(),
		Language: in.GetLanguage(),
	}
}

func imageFromProto(in *typesv1.ImageInput) *rt.ImageRequest {
	return &rt.ImageRequest{
		Prompt:            in.GetPrompt(),
		NegativePrompt:    in.GetNegativePrompt(),
		Width:             int(in.GetWidth()),
		Height:            int(in.GetHeight()),
		Steps:             int(in.GetSteps()),
		Guidance:          in.GetGuidance(),
		DistilledGuidance: in.GetDistilledGuidance(),
		Seed:              in.GetSeed(),
		Format:            in.GetFormat(),
	}
}

func mediaUsageToProto(u *rt.Usage) *typesv1.Usage {
	if u == nil {
		return &typesv1.Usage{}
	}
	return &typesv1.Usage{
		InputCharacters: uint32(u.InputCharacters),
		OutputAudioMs:   uint32(u.OutputAudioMS),
		OutputImages:    uint32(u.OutputImages),
		OutputPixels:    uint64(u.OutputPixels),
	}
}

// mediaSender is the send side of one media dispatch. The relay loop and
// the keepalive timer both write through it, so it keeps the order rules:
// mime and info on the first data chunk, progress only while no data has
// gone out and never going back, nothing after the last chunk.
type mediaSender struct {
	ss *sessionStream
	id string

	mu       sync.Mutex
	sentData bool
	closed   bool
	permille uint32
	last     time.Time
}

func (m *mediaSender) sendLocked(c *tunnelv1.MediaChunk) {
	c.RequestId = m.id
	m.last = time.Now()
	// A dead session ends the dispatch through its context; nothing to do
	// with the error here.
	_ = m.ss.send(&tunnelv1.NodeMessage{Msg: &tunnelv1.NodeMessage_MediaChunk{MediaChunk: c}})
}

// data sends one piece of the file, split so that no message carries more
// than rt.MediaPieceMax whatever size the runtime produced.
func (m *mediaSender) data(p *rt.MediaPiece) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.closed {
		return
	}
	for b := p.Data; len(b) > 0; {
		n := min(len(b), rt.MediaPieceMax)
		c := &tunnelv1.MediaChunk{Data: b[:n]}
		if !m.sentData {
			c.Mime = p.MIME
			if i := p.Info; i != nil {
				c.Info = &typesv1.MediaInfo{Width: uint32(i.Width), Height: uint32(i.Height),
					DurationMs: uint32(i.DurationMS), SampleRate: uint32(i.SampleRate)}
			}
			m.sentData = true
		}
		m.sendLocked(c)
		b = b[n:]
	}
}

// progress reports how far along the runtime is. Once data flows the
// data is the sign of life, and progress chunks stop.
func (m *mediaSender) progress(permille int) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.closed || m.sentData {
		return
	}
	m.permille = max(m.permille, uint32(min(max(permille, 0), 1000)))
	m.sendLocked(&tunnelv1.MediaChunk{ProgressPermille: m.permille})
}

// keepalive sends a progress chunk when nothing has gone out for half an
// interval and no data has been sent: the runtime gave no progress of its
// own, or the request is still waiting for the model's one slot.
func (m *mediaSender) keepalive(interval time.Duration) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.closed || m.sentData || time.Since(m.last) < interval/2 {
		return
	}
	m.sendLocked(&tunnelv1.MediaChunk{ProgressPermille: m.permille})
}

// done is the last chunk of a result.
func (m *mediaSender) done(u *rt.Usage) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.closed {
		return
	}
	m.closed = true
	m.sendLocked(&tunnelv1.MediaChunk{Done: true, Usage: mediaUsageToProto(u)})
}

// fail is the last chunk of a dispatch that produced no (whole) result.
// invalid marks input the runtime itself refused (a voice the model does
// not have, a size it cannot produce): the same on every node, so the
// coordinator neither retries it nor charges this node.
func (m *mediaSender) fail(msg string, invalid bool) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.closed {
		return
	}
	m.closed = true
	m.sendLocked(&tunnelv1.MediaChunk{Error: msg, InvalidInput: invalid})
}

// runMedia executes a kind=SPEECH or kind=IMAGE dispatch. Every outcome
// is a MediaChunk; a coordinator never sees a TokenChunk for these kinds.
// ctx ends when the coordinator cancels the request, its deadline passes
// or the governor yields: the engine stream is closed, which stops the
// request at the runtime.
func (c *Client) runMedia(ctx context.Context, ss *sessionStream, req rt.CompletionRequest) {
	out := &mediaSender{ss: ss, id: req.ID, last: time.Now()}
	interval := c.o.MediaProgressInterval
	stop := make(chan struct{})
	defer close(stop)
	go func() {
		// The tick is the interval and a chunk goes out when the last one
		// is at least half an interval old, so the longest silence is one
		// and a half intervals: 7.5 s against the contract's 10.
		t := time.NewTicker(interval)
		defer t.Stop()
		for {
			select {
			case <-stop:
				return
			case <-ctx.Done():
				return
			case <-t.C:
				out.keepalive(interval)
			}
		}
	}()

	// Complete may wait: for the governor, and for the model's slot when
	// another generation is running. The keepalive covers that wait too.
	stream, err := c.o.Engine.Complete(ctx, req)
	if err != nil {
		out.fail(mediaErrorText(ctx, err), rt.IsInvalidInput(err))
		return
	}
	defer stream.Close()
	for {
		chunk, rerr := stream.Recv()
		if rerr != nil {
			if errors.Is(rerr, io.EOF) {
				// The runtime stopped without a final chunk: the request
				// was cancelled under it, or it broke its own contract.
				rerr = errors.New("the runtime ended the stream without a result")
			}
			out.fail(mediaErrorText(ctx, rerr), false)
			return
		}
		if chunk.Err != "" {
			out.fail(chunk.Err, chunk.InvalidInput)
			return
		}
		if p := chunk.Media; p != nil {
			if len(p.Data) > 0 {
				out.data(p)
			} else {
				out.progress(p.ProgressPermille)
			}
		}
		if chunk.Done {
			out.done(chunk.Usage)
			return
		}
	}
}

// mediaErrorText is the error a failed media dispatch reports. A request
// whose context ended says so plainly rather than with whatever the
// runtime made of being interrupted.
func mediaErrorText(ctx context.Context, err error) string {
	switch {
	case errors.Is(ctx.Err(), context.DeadlineExceeded):
		return "deadline exceeded"
	case ctx.Err() != nil:
		return "cancelled"
	}
	return err.Error()
}
