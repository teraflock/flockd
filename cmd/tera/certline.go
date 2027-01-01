package main

import (
	"fmt"
	"time"

	"github.com/teraflock/flockd/internal/enroll"
	"github.com/teraflock/flockd/internal/localapi/gen"
)

// certLine says what is wrong with the node's mesh certificate, for `tera
// status`. Empty while there is nothing to say: the daemon renews it by
// itself, so a healthy one needs no line.
func certLine(st *gen.Status, now time.Time) string {
	if !st.Enrolled || st.Standalone || st.CertExpiresAt == nil {
		return ""
	}
	left := st.CertExpiresAt.Sub(now)
	failed := st.CertRotationError != nil && *st.CertRotationError != ""
	if left > enroll.RotationWindow && !failed {
		return ""
	}
	line := "expired on " + st.CertExpiresAt.Local().Format(doctorDateLayout) + ", so the mesh refuses this node"
	if left > 0 {
		line = "expires in " + humanSpan(left)
	}
	if failed {
		return fmt.Sprintf("%s; renewing it failed, trying again every hour: %s", line, *st.CertRotationError)
	}
	return line + "; renewal is due"
}
