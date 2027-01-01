package main

import (
	"strings"
	"testing"
	"time"

	"github.com/teraflock/flockd/internal/localapi/gen"
)

func TestCertLine(t *testing.T) {
	now := time.Date(2026, 11, 25, 12, 0, 0, 0, time.UTC)
	day := 24 * time.Hour
	for _, tc := range []struct {
		name string
		left time.Duration
		err  string
		mut  func(*gen.Status)
		want []string // nil: no line
	}{
		{name: "healthy", left: 20 * day},
		{name: "due", left: 5 * day, want: []string{"expires in 5 days", "renewal is due"}},
		{name: "failing", left: 5 * day, err: "cert rotation dial: timeout", want: []string{"expires in 5 days", "renewing it failed", "timeout"}},
		{name: "expired", left: -2 * day, want: []string{"expired on 23 Nov 2026", "the mesh refuses this node"}},
		{name: "not enrolled", left: -day, mut: func(s *gen.Status) { s.Enrolled = false }},
		{name: "standalone", left: -day, mut: func(s *gen.Status) { s.Standalone = true }},
		{name: "expiry unknown", mut: func(s *gen.Status) { s.CertExpiresAt = nil }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			exp := now.Add(tc.left)
			st := gen.Status{Enrolled: true, CertExpiresAt: &exp}
			if tc.err != "" {
				st.CertRotationError = &tc.err
			}
			if tc.mut != nil {
				tc.mut(&st)
			}
			got := certLine(&st, now)
			if (got == "") != (tc.want == nil) {
				t.Fatalf("certLine = %q", got)
			}
			for _, w := range tc.want {
				if !strings.Contains(got, w) {
					t.Errorf("certLine = %q, want %q in it", got, w)
				}
			}
		})
	}
}
