// Package svc installs and controls flockd as a per-user OS service:
// launchd LaunchAgent (macOS), systemd --user unit (Linux) and a Task
// Scheduler logon task (Windows). `tera up|down|uninstall` drive this.
package svc

import (
	"context"
	"errors"
)

// Status of the managed service.
type Status string

const (
	StatusRunning      Status = "running"
	StatusStopped      Status = "stopped"
	StatusNotInstalled Status = "not-installed"
	StatusUnknown      Status = "unknown"
)

// Options tune the installed service definition.
type Options struct {
	// LogPath receives the daemon's stdout+stderr where the platform has no
	// native log sink (launchd; on Windows it becomes flockd --log-file).
	// systemd ignores it — journalctl already captures the unit's output.
	LogPath string
	// Notice receives non-fatal, operator-facing notes from Install
	// (e.g. Linux lingering). Warn is for things the operator should act
	// on; Info for confirmations. Either may be nil.
	Warn func(msg string)
	Info func(msg string)
}

// Manager is the platform-specific service controller.
type Manager interface {
	// Install writes the service definition pointing at binPath with args.
	Install(ctx context.Context, binPath string, args []string, opts Options) error
	Uninstall(ctx context.Context) error
	Start(ctx context.Context) error
	Stop(ctx context.Context) error
	Status(ctx context.Context) (Status, error)
}

// ErrUnsupported marks platforms whose integration is still a stub.
var ErrUnsupported = errors.New("svc: service management not implemented on this platform")

// NewManager returns the manager for the current OS (svc_*.go).
func NewManager() Manager { return newPlatformManager() }

// DefinitionPath is where Install keeps the service's definition: the
// launchd plist, the systemd unit, or the copy of the Task Scheduler XML.
// The file exists only once the service was installed.
func DefinitionPath() (string, error) { return definitionPath() }
