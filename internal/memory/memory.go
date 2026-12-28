// Package memory is the daemon's model-memory accounting: the budget loaded
// models may use, the footprint estimate for a model before it is loaded,
// and the measured physical footprint of a running runtime process.
//
// Measurement is deliberately *not* RSS. llama.cpp mmaps GGUF weights, so
// RSS counts clean file-backed pages the kernel can drop at will and
// double counts the page cache; the numbers that matter are what macOS
// calls the physical footprint (proc_pid_rusage ri_phys_footprint, the
// figure Activity Monitor's "Memory" column and `footprint` show) and what
// Linux calls the proportional set size (/proc/<pid>/smaps_rollup Pss).
package memory

import (
	"errors"

	typesv1 "github.com/teraflock/proto/gen/go/flock/types/v1"
)

// ErrUnsupported means footprint measurement is not implemented on this
// platform; callers keep the pre-load estimate.
var ErrUnsupported = errors.New("memory: footprint measurement not supported on this platform")

// MiB is one mebibyte in bytes.
const MiB = 1024 * 1024

// Estimate parameters.
const (
	// weightsFactor covers weights plus the runtime's compute buffers and
	// allocator slack over the raw file size (measured 1.10–1.18x on
	// quantized GGUFs at moderate context on Metal).
	weightsFactor = 1.15
	// kvBytesPerTokenDivisor approximates KV-cache bytes per context token
	// from the weight file size: file_bytes / 65536. That reproduces the
	// f16 KV of GQA models within ~2x across the catalog's size range
	// (Llama-3 8B Q4: 75 KB/token estimated vs 128 KB real; Llama-3 70B
	// Q4: 610 KB vs 655 KB) — but 2–4x low on small GQA models (Llama-3.2
	// 3B: 30 KB vs 112 KB). It is the fallback only: loads read the exact
	// figure from the GGUF header (internal/gguf) and pass it in.
	kvBytesPerTokenDivisor = 65536
	// runtimeOverheadMB is the fixed cost of a llama-server process
	// (binary, Metal/CUDA context, tokenizer, HTTP server).
	runtimeOverheadMB = 256
	// DefaultContext is the context length assumed when neither the catalog
	// nor the operator sets one. llama-server's own default is 4096; the
	// larger figure errs on the side of not overfilling the machine.
	DefaultContext = 8192
	// unifiedFraction is the auto budget on unified-memory machines: the
	// GPU and the operator's own apps share one pool, and half of it is the
	// most a laptop can give to inference and still be a laptop.
	unifiedFraction = 0.5
)

// onDemandResidentFraction is how much of a table the runtime reads from
// disk on demand is charged as held in memory. Rows are paged in as
// tokens touch them and the kernel can drop them again; on an M3 Max,
// Qwen4 35B (Q4_K_M, 11.5 GB table) stayed under the size of its other
// weights after long generations and an image (2026-12-27). A tenth
// leaves room for a workload that touches far more of it than that.
const onDemandResidentFraction = 0.1

// ResidentBytes is the part of a model's files the estimate treats as
// held in memory: everything but nine tenths of the bytes its catalog
// entry says are read on demand. An on-demand figure that is not smaller
// than the file is ignored: the entry is wrong, and the whole file is the
// safe reading.
func ResidentBytes(fileBytes, onDemandBytes int64) int64 {
	if onDemandBytes <= 0 || onDemandBytes >= fileBytes {
		return fileBytes
	}
	return fileBytes - int64(float64(onDemandBytes)*(1-onDemandResidentFraction))
}

// EstimateMB predicts the physical footprint of loading a model before it
// is loaded:
//
//	estimate = file_bytes × 1.15 + ctx × (file_bytes / 65536) + 256 MB
//
// ctx is the total --ctx-size handed to llama-server. It is *not*
// multiplied by the slot count: llama-server splits --ctx-size across its
// --parallel slots (each slot gets ctx / parallel), so the KV cache is
// sized by the total context exactly once. The 1.15 weights factor and the
// 256 MB overhead keep the figure slightly conservative.
//
// When the catalog states min_ram_mb the larger of the two wins: the
// catalog value is authoritative for the weights but was written for a
// specific context, so a much larger operator-configured context still
// raises the estimate. ctx <= 0 uses DefaultContext.
// ResolveContext is the context window a runtime is launched with: the
// operator's explicit override if set, else the model's own length, then
// capped by maxCtx (0 = no cap). Both the llama.cpp adapter and the
// admission estimate go through it so they agree on the KV-cache size.
func ResolveContext(override, model, maxCtx int) int {
	ctx := override
	if ctx <= 0 {
		ctx = model
	}
	if maxCtx > 0 && (ctx <= 0 || ctx > maxCtx) {
		// Unknown model window: pin the cap rather than let llama-server
		// pick (recent builds default to the model's full training window).
		ctx = maxCtx
	}
	return ctx
}

func EstimateMB(fileBytes int64, minRAMMB int64, ctx int) int64 {
	return estimateMB(fileBytes, minRAMMB, ctx, 0)
}

// estimateMB is EstimateMB with the model's real KV cost per token when
// the GGUF header supplied one (kvBytes > 0); 0 keeps the heuristic.
func estimateMB(fileBytes, minRAMMB int64, ctx int, kvBytes int64) int64 {
	if ctx <= 0 {
		ctx = DefaultContext
	}
	weights := float64(fileBytes) * weightsFactor
	kv := float64(ctx) * kvPerToken(fileBytes, kvBytes)
	est := int64((weights+kv)/MiB) + runtimeOverheadMB
	if minRAMMB > est {
		return minRAMMB
	}
	return est
}

// hardwareProfile is the capability profile as the planner sees it
// (nil-safe: proto getters on a nil profile return zero values).
type hardwareProfile = *typesv1.CapabilityProfile

// Unified reports whether the node's GPU shares system memory (Apple
// Silicon). On such machines the RAM budget is the whole story: there is no
// separate VRAM to fill.
func Unified(hw *typesv1.CapabilityProfile) bool {
	for _, g := range hw.GetGpus() {
		if g.GetUnifiedMemory() {
			return true
		}
	}
	return false
}

// Discrete reports whether the node has a discrete (non-unified) GPU, where
// weights live in VRAM that host-side footprint measurement cannot see.
func Discrete(hw *typesv1.CapabilityProfile) bool {
	if Unified(hw) {
		return false
	}
	for _, g := range hw.GetGpus() {
		if g.GetVendor() != "none" && g.GetVramMb() > 0 {
			return true
		}
	}
	return false
}

// AutoBudgetMB derives the model-memory budget when budget.max_ram_mb is 0:
// half of physical RAM on unified-memory (and CPU-only) machines, and
// vram × max_vram_percent on discrete GPUs, where the weights live on the
// card and host RAM is not the constraint.
func AutoBudgetMB(hw *typesv1.CapabilityProfile, maxVRAMPercent int) int64 {
	ram := int64(hw.GetRamTotalMb())
	if !Unified(hw) {
		var vram int64
		for _, g := range hw.GetGpus() {
			if g.GetVendor() != "none" && int64(g.GetVramMb()) > vram {
				vram = int64(g.GetVramMb())
			}
		}
		if vram > 0 {
			if maxVRAMPercent <= 0 || maxVRAMPercent > 100 {
				maxVRAMPercent = 80
			}
			return vram * int64(maxVRAMPercent) / 100
		}
	}
	return int64(float64(ram) * unifiedFraction)
}

// BudgetMB resolves the configured budget: configured > 0 wins, else auto.
func BudgetMB(configured int64, hw *typesv1.CapabilityProfile, maxVRAMPercent int) int64 {
	if configured > 0 {
		return configured
	}
	return AutoBudgetMB(hw, maxVRAMPercent)
}

// ProcessFootprintMB measures the physical footprint of a process in MiB.
// Returns ErrUnsupported where no implementation exists; callers then keep
// their estimate.
func ProcessFootprintMB(pid int) (int64, error) {
	b, err := processFootprintBytes(pid)
	if err != nil {
		return 0, err
	}
	return int64(b / MiB), nil
}

// kvPerToken is the KV-cache bytes one context token costs: the header's
// figure when known, else file_bytes / kvBytesPerTokenDivisor.
func kvPerToken(fileBytes, known int64) float64 {
	if known > 0 {
		return float64(known)
	}
	return float64(fileBytes) / kvBytesPerTokenDivisor
}

// mediaFallbackFactor sizes a media model nobody declared a footprint
// for: its files plus a fifth for what a runtime holds beside the weights.
const mediaFallbackFactor = 1.2

// MediaFootprintMB is what a speech or image model is charged against the
// memory budget: the loaded footprint its catalog entry declares, the
// larger of min_ram_mb and min_vram_mb, which is the figure placement
// budgets too (proto design note 2026-11-30-media-output). Nothing is
// derived from the file's metadata, a context length or a slot count:
// such a model has no KV cache and its file need not be a GGUF.
//
// A model that declares neither (an operator's own entry) is charged its
// files and a margin, so admission is never blind.
func MediaFootprintMB(minRAMMB, minVRAMMB, fileBytes int64) int64 {
	if declared := max(minRAMMB, minVRAMMB); declared > 0 {
		return declared
	}
	return max(int64(float64(fileBytes)*mediaFallbackFactor/MiB), 1)
}
