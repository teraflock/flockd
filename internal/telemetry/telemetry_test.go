package telemetry

import (
	"testing"
	"time"

	typesv1 "github.com/teraflock/proto/gen/go/flock/types/v1"
)

func TestRollingTokensPerSec(t *testing.T) {
	now := time.Unix(1000000, 0)
	s := NewStatsWithClock(func() time.Time { return now })

	s.RecordTokens(120) // 120 tokens right now
	snap := s.Snapshot()
	if snap.TokensPerSec1m != 2.0 { // 120 tokens / 60s window
		t.Errorf("tok/s = %v, want 2.0", snap.TokensPerSec1m)
	}

	// Advance past the window: rate decays to zero.
	now = now.Add(2 * time.Minute)
	if got := s.Snapshot().TokensPerSec1m; got != 0 {
		t.Errorf("tok/s after window = %v, want 0", got)
	}
	if s.Snapshot().TotalTokens != 120 {
		t.Errorf("total tokens = %d", s.Snapshot().TotalTokens)
	}
}

func TestInflightAndRequests(t *testing.T) {
	s := NewStats()
	s.RequestStarted()
	s.RequestStarted()
	s.RequestFinished()
	snap := s.Snapshot()
	if snap.Inflight != 1 {
		t.Errorf("inflight = %d", snap.Inflight)
	}
	s.RecordRequest(10, 55)
	if got := s.Snapshot(); got.TotalRequests != 1 || got.EarnedMicrocred != 55 {
		t.Errorf("snapshot = %+v", got)
	}
}

func TestBuildHeartbeat(t *testing.T) {
	now := time.Unix(2000000, 0)
	s := NewStatsWithClock(func() time.Time { return now })
	s.RecordTokens(60)
	hb := s.BuildHeartbeat(HeartbeatInput{
		State:      typesv1.NodeState_NODE_STATE_READY,
		QueueDepth: 3,
		OnBattery:  true,
	})
	if hb.State != typesv1.NodeState_NODE_STATE_READY || hb.QueueDepth != 3 || !hb.OnBattery {
		t.Errorf("heartbeat = %+v", hb)
	}
	if hb.TokensPerSec_1M != 1.0 {
		t.Errorf("tok/s = %v", hb.TokensPerSec_1M)
	}
	if !hb.At.AsTime().Equal(now) {
		t.Errorf("at = %v", hb.At.AsTime())
	}
}

func TestSeries(t *testing.T) {
	now := time.Unix(1_000_003, 0) // 3s into a bucket
	s := NewStatsWithClock(func() time.Time { return now })

	// A fresh process: one bucket, the one in progress, empty.
	if got := s.Series(); len(got) != 1 || got[0].Tokens != 0 || !got[0].Start.Equal(time.Unix(1_000_000, 0)) {
		t.Fatalf("fresh series = %+v", got)
	}

	s.RecordTokens(40)
	s.RecordTokens(0)
	now = now.Add(4 * time.Second) // same bucket
	s.RecordTokens(2)
	s.RecordRequest(42, 0)
	now = now.Add(25 * time.Second) // two buckets on, one empty between
	s.RecordTokens(7)

	got := s.Series()
	if len(got) != 4 {
		t.Fatalf("series = %+v", got)
	}
	want := []Bucket{{Tokens: 42, Requests: 1}, {}, {}, {Tokens: 7}}
	for i, b := range got {
		if b.Tokens != want[i].Tokens || b.Requests != want[i].Requests {
			t.Errorf("bucket %d = %+v, want %+v", i, b, want[i])
		}
		if !b.Start.Equal(time.Unix(1_000_000+int64(i)*10, 0)) {
			t.Errorf("bucket %d starts %s", i, b.Start)
		}
	}

	// Past the window: a full window of buckets, the old work gone, and a
	// slot that is reused does not carry what it held before.
	now = now.Add(SeriesWindow + time.Minute)
	got = s.Series()
	if len(got) != int(SeriesWindow/SeriesBucket) {
		t.Fatalf("len = %d", len(got))
	}
	for _, b := range got {
		if b.Tokens != 0 || b.Requests != 0 {
			t.Fatalf("stale bucket %+v", b)
		}
	}
	s.RecordTokens(5)
	if last := s.Series()[len(got)-1]; last.Tokens != 5 || last.Requests != 0 {
		t.Fatalf("reused slot = %+v", last)
	}
	// The totals are untouched by any of it.
	if snap := s.Snapshot(); snap.TotalTokens != 54 || snap.TotalRequests != 1 {
		t.Fatalf("totals = %+v", snap)
	}
}
