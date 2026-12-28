//go:build darwin

package memory

import (
	"fmt"
	"syscall"
	"unsafe"
)

// proc_pid_rusage(pid, RUSAGE_INFO_V0, &info) is the libproc call behind
// Activity Monitor's memory column, `footprint`, `vmmap -summary` and
// modern `top`. It is not a raw syscall, so unix/syscall cannot expose it —
// but it does not need cgo either: libSystem functions are reachable
// through the same dynamic-import trampoline golang.org/x/sys/unix uses
// for every darwin libc call (the runtime exports syscall.syscall for
// exactly this, see runtime/sys_darwin.go). Release builds are
// CGO_ENABLED=0 (.goreleaser.yaml) and stay that way.
//
// The footprint is the larger of two of its counters:
//
//   - ri_phys_footprint: what Activity Monitor shows. It holds the KV
//     cache, the compute buffers and anything else the process allocated,
//     and it does not shrink under memory pressure.
//   - ri_resident_size: resident pages including file-backed ones, which
//     is where mmap'd GGUF weights are when the Metal backend uses the
//     mapping in place instead of copying it. Those pages are not in the
//     footprint at all, and the kernel drops them when the model sits
//     idle or memory is short.
//
// Which counter holds the weights depends on the llama.cpp build. On an
// M3 Max, llamacpp-b9892 held a 14 GB model in the footprint while
// `ps -o rss=` said 1.5 MB; llamacpp-b13368-1 holds a 21 GB model in the
// resident size (20.5 GB) while the footprint says 1.8 GB (2026-12-28).
// Reading only the footprint charged three large models 9 GB between
// them, admission let all three load on a 64 GB machine, and every
// request then timed out. Taking the larger counter is right for both,
// and matches the choice on Windows (footprint_windows.go). Because the
// resident size falls when a model idles, admission charges the highest
// figure seen for a load, not the latest (modelops.footprintLocked).
//
// Alternatives measured: `top -l 1 -pid` takes ~0.7 s per sample and
// rounds to whole GB above 10 GB, `vmmap -summary` takes ~6 s.

//go:cgo_import_dynamic libc_proc_pid_rusage proc_pid_rusage "/usr/lib/libSystem.B.dylib"

// Both names below are fixed by the runtime/x/sys linkname convention
// (the .s trampolines and cgo_import_dynamic refer to them verbatim), so
// revive's var-naming is switched off for exactly these two lines.
//
//revive:disable-next-line:var-naming
var libc_proc_pid_rusage_trampoline_addr uintptr

//go:linkname syscall_syscall syscall.syscall
//revive:disable-next-line:var-naming
func syscall_syscall(fn, a1, a2, a3 uintptr) (r1, r2, err uintptr)

const rusageInfoV0 = 0

// rusageInfoV0 layout (sys/resource.h): uuid[16] then 10 uint64 fields;
// ri_phys_footprint is the 8th of them.
type rusageInfo struct {
	UUID           [16]byte
	UserTime       uint64
	SystemTime     uint64
	PkgIdleWkups   uint64
	InterruptWkups uint64
	Pageins        uint64
	WiredSize      uint64
	ResidentSize   uint64
	PhysFootprint  uint64
	ProcStart      uint64
	ProcExit       uint64
}

func processFootprintBytes(pid int) (uint64, error) {
	var info rusageInfo
	r1, _, e := syscall_syscall(libc_proc_pid_rusage_trampoline_addr, uintptr(pid), rusageInfoV0, uintptr(unsafe.Pointer(&info)))
	if int32(r1) != 0 || e != 0 {
		if e == 0 {
			return 0, fmt.Errorf("memory: proc_pid_rusage(%d) failed", pid)
		}
		return 0, fmt.Errorf("memory: proc_pid_rusage(%d): %w", pid, syscall.Errno(e))
	}
	return footprintOf(info), nil
}

// footprintOf is what a process is charged: see the note at the top.
func footprintOf(info rusageInfo) uint64 {
	return max(info.PhysFootprint, info.ResidentSize)
}
