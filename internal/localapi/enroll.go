package localapi

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"strings"
	"time"

	"github.com/teraflock/flockd/internal/enroll"
	"github.com/teraflock/flockd/internal/localapi/gen"
)

// BrowserEnroller is the browser sign-in the daemon runs for a local
// client (enroll.BrowserEnroller in production).
type BrowserEnroller interface {
	Start(ctx context.Context) (enroll.BrowserStatus, error)
	Status() enroll.BrowserStatus
}

// ErrEnrollInProgress is returned by the Enroll dep while another enrollment
// is running; the handler maps it to 409.
var ErrEnrollInProgress = errors.New("enrollment already in progress")

// MeshStatus is the node's mesh membership, surfaced in /api/v1/status.
// Before enrollment NodeID is the key fingerprint; after, the
// coordinator-assigned id.
type MeshStatus struct {
	Enrolled      bool
	NodeID        string
	CertExpiresAt time.Time
	// RotationError is why the last due client-cert rotation failed; ""
	// when rotation is not due or succeeded. The node keeps serving on
	// the current cert and drops off the mesh when it expires.
	RotationError string
}

// EnrollNode implements gen.ServerInterface: submit a claim code to the
// running daemon — enrollment (or re-enrollment, the one path that works
// while old credentials exist) plus a tunnel (re)start, no restart required.
func (s *Server) EnrollNode(w http.ResponseWriter, r *http.Request) {
	if s.deps.Enroll == nil {
		writeOpenAIError(w, http.StatusNotImplemented, "invalid_request_error",
			"enrollment is not available on this node (standalone mode)")
		return
	}
	var body gen.EnrollRequest
	if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
		writeOpenAIError(w, http.StatusBadRequest, "invalid_request_error", "invalid body: "+err.Error())
		return
	}
	code := strings.TrimSpace(body.ClaimCode)
	if code == "" {
		writeOpenAIError(w, http.StatusBadRequest, "invalid_request_error", "claim_code is required")
		return
	}
	if err := s.deps.Enroll(r.Context(), code); err != nil {
		if errors.Is(err, ErrEnrollInProgress) {
			writeOpenAIError(w, http.StatusConflict, "invalid_request_error", err.Error())
			return
		}
		// The coordinator rejected the code, or is unreachable — either
		// way the message is operator-actionable as-is.
		writeOpenAIError(w, http.StatusBadGateway, "server_error", err.Error())
		return
	}
	resp := gen.EnrollResponse{Ok: true}
	if s.deps.Mesh != nil {
		m := s.deps.Mesh()
		resp.NodeId = m.NodeID
		resp.CertExpiresAt = m.CertExpiresAt
	}
	writeJSON(w, http.StatusOK, resp)
}

func browserEnrollJSON(st enroll.BrowserStatus) gen.BrowserEnroll {
	out := gen.BrowserEnroll{State: gen.BrowserEnrollState(st.State)}
	if st.URL != "" {
		out.Url = &st.URL
	}
	if !st.ExpiresAt.IsZero() {
		out.ExpiresAt = &st.ExpiresAt
	}
	if st.Error != "" {
		out.Error = &st.Error
	}
	return out
}

// GetBrowserEnroll implements gen.ServerInterface: the browser sign-in in
// progress, if any.
func (s *Server) GetBrowserEnroll(w http.ResponseWriter, _ *http.Request) {
	if s.deps.BrowserEnroll == nil {
		writeOpenAIError(w, http.StatusNotImplemented, "invalid_request_error",
			"enrollment is not available on this node (standalone mode)")
		return
	}
	writeJSON(w, http.StatusOK, browserEnrollJSON(s.deps.BrowserEnroll.Status()))
}

// StartBrowserEnroll implements gen.ServerInterface: open the loopback
// listener and answer with the console URL for the caller to open. The
// daemon does not open a browser itself: it may be a service with no
// desktop session, and the caller is the thing the person is looking at.
func (s *Server) StartBrowserEnroll(w http.ResponseWriter, _ *http.Request) {
	if s.deps.BrowserEnroll == nil {
		writeOpenAIError(w, http.StatusNotImplemented, "invalid_request_error",
			"enrollment is not available on this node (standalone mode)")
		return
	}
	// Not the request's context: the listener outlives this request.
	st, err := s.deps.BrowserEnroll.Start(context.Background())
	if err != nil {
		if errors.Is(err, enroll.ErrBrowserBusy) {
			writeOpenAIError(w, http.StatusConflict, "invalid_request_error", err.Error())
			return
		}
		writeOpenAIError(w, http.StatusInternalServerError, "server_error", err.Error())
		return
	}
	writeJSON(w, http.StatusOK, browserEnrollJSON(st))
}
