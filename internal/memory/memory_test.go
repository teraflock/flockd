package memory

import (
	"os"
	"runtime"
	"testing"

	typesv1 "github.com/teraflock/proto/gen/go/flock/types/v1"
)

func TestEstimateMB(t *testing.T) {
	const gb = 1024 * MiB
	// 5 GB Q4 8B at a total --ctx-size of 8k: 5.75 GB weights + 8192 ×
	// 80 KB KV (the context is split across slots, so it is counted once,
	// whatever --parallel is) + 256 MB overhead — about 6.7 GB.
	got := EstimateMB(5*gb, 0, 8192)
	if got < 6600 || got > 7000 {
		t.Fatalf("EstimateMB(5GB, 8k) = %d MB, want ~6.7 GB", got)
	}
	// Catalog min_ram_mb wins when larger.
	if got := EstimateMB(5*gb, 12288, 8192); got != 12288 {
		t.Fatalf("min_ram_mb not honoured: %d", got)
	}
	// Bigger context costs more, and the catalog floor cannot hide it.
	if EstimateMB(5*gb, 0, 65536) <= EstimateMB(5*gb, 0, 8192) {
		t.Fatal("context length has no effect on the estimate")
	}
	// Unknown context falls back to DefaultContext, not zero KV.
	if EstimateMB(5*gb, 0, 0) <= int64(5*gb*115/100/MiB)+runtimeOverheadMB {
		t.Fatal("zero context produced no KV term")
	}
}

func TestAutoBudget(t *testing.T) {
	unified := &typesv1.CapabilityProfile{RamTotalMb: 65536, Gpus: []*typesv1.GpuInfo{{Vendor: "apple", VramMb: 65536, UnifiedMemory: true}}}
	if got := AutoBudgetMB(unified, 80); got != 32768 {
		t.Fatalf("unified auto budget = %d, want half of RAM", got)
	}
	discrete := &typesv1.CapabilityProfile{RamTotalMb: 32768, Gpus: []*typesv1.GpuInfo{{Vendor: "nvidia", VramMb: 24576}}}
	if got := AutoBudgetMB(discrete, 80); got != 24576*80/100 {
		t.Fatalf("discrete auto budget = %d", got)
	}
	cpu := &typesv1.CapabilityProfile{RamTotalMb: 16384, Gpus: []*typesv1.GpuInfo{{Vendor: "none", Model: "cpu"}}}
	if got := AutoBudgetMB(cpu, 80); got != 8192 {
		t.Fatalf("cpu-only auto budget = %d", got)
	}
	if got := BudgetMB(4096, unified, 80); got != 4096 {
		t.Fatalf("configured budget ignored: %d", got)
	}
}

func TestProcessFootprintSelf(t *testing.T) {
	mb, err := ProcessFootprintMB(os.Getpid())
	switch runtime.GOOS {
	case "darwin", "linux", "windows":
		if err != nil {
			t.Fatal(err)
		}
		if mb < 1 {
			t.Fatalf("footprint of the test binary = %d MB, want >= 1", mb)
		}
		// Sanity: a Go test binary is nowhere near a gigabyte.
		if mb > 2048 {
			t.Fatalf("footprint = %d MB, implausible", mb)
		}
	default:
		if err == nil {
			t.Fatal("expected ErrUnsupported")
		}
	}
	if _, err := ProcessFootprintMB(-1); err == nil {
		t.Fatal("bogus pid measured without error")
	}
}

func TestResolveContext(t *testing.T) {
	cases := []struct{ override, model, maxCtx, want int }{
		{0, 131072, 16384, 16384}, // catalog window capped
		{0, 8192, 16384, 8192},    // small model keeps its own window
		{4096, 131072, 16384, 4096},
		{65536, 131072, 16384, 16384}, // override is capped too
		{0, 131072, 0, 131072},        // no cap
		{0, 0, 16384, 16384},          // unknown model window: pin the cap
	}
	for _, c := range cases {
		if got := ResolveContext(c.override, c.model, c.maxCtx); got != c.want {
			t.Errorf("ResolveContext(%d,%d,%d) = %d, want %d", c.override, c.model, c.maxCtx, got, c.want)
		}
	}
}

func TestMediaFootprintMB(t *testing.T) {
	const gb = 1 << 30
	for name, tc := range map[string]struct {
		ram, vram, file int64
		want            int64
	}{
		// The larger of the two declared figures, as placement budgets it.
		"ram larger":  {9000, 8000, 5 * gb, 9000},
		"vram larger": {600, 900, 5 * gb, 900},
		"only ram":    {9000, 0, 5 * gb, 9000},
		"only vram":   {0, 8000, 5 * gb, 8000},
		// The file never moves a declared figure, however large it is.
		"declared beats the file": {600, 500, 50 * gb, 600},
		// Nothing declared: the files and a margin.
		"undeclared":       {0, 0, 5 * gb, 6144},
		"undeclared, tiny": {0, 0, 10, 1},
	} {
		if got := MediaFootprintMB(tc.ram, tc.vram, tc.file); got != tc.want {
			t.Errorf("%s: %d MB, want %d", name, got, tc.want)
		}
	}
}

func TestResidentBytes(t *testing.T) {
	const (
		qwen4File  = 32897838496 // Qwen4 35B A3B Q4_K_M, three parts
		qwen4Table = 11520258048 // per_layer_token_embd.weight
	)
	// Nine tenths of the table are not charged.
	if got, want := ResidentBytes(qwen4File, qwen4Table), int64(qwen4File-10368232243); got != want {
		t.Errorf("ResidentBytes(qwen4) = %d, want %d", got, want)
	}
	// No on-demand part: the whole file.
	if got := ResidentBytes(qwen4File, 0); got != qwen4File {
		t.Errorf("no on-demand bytes: %d, want the file", got)
	}
	// A figure that cannot be right is ignored, never trusted.
	for _, bad := range []int64{-1, qwen4File, qwen4File + 1} {
		if got := ResidentBytes(qwen4File, bad); got != qwen4File {
			t.Errorf("ResidentBytes(file, %d) = %d, want the file", bad, got)
		}
	}
}

// The case the field exists for: an M3 Max with a 48 GB budget and a 35B
// model already charged 20.8 GB. Sized from its whole download, Qwen4 35B
// needs about 37 GB at the smallest layout and is refused; sized from what
// it holds in memory it fits, with a usable context.
func TestOnDemandTableLetsQwen4FitBesideAnother35B(t *testing.T) {
	const (
		file   = 32897838496
		table  = 11520258048
		kv     = 80 * 1024 // bytes per context token, from the GGUF header
		budget = 48 * 1024
		used   = 20800
	)
	whole := PlanInput{FileBytes: file, KVBytesPerToken: kv, Window: 1 << 20, Slots: 2, MaxCtx: 16384, BudgetMB: budget, UsedMB: used}
	if need := whole.EstimateAt(FloorContext(whole)); used+need <= budget {
		t.Fatalf("whole file: needs %d MB beside %d of %d; the test no longer shows the problem", need, used, budget)
	}
	lazy := whole
	lazy.FileBytes = ResidentBytes(file, table)
	need := lazy.EstimateAt(FloorContext(lazy))
	if used+need > budget {
		t.Fatalf("on-demand table counted: still needs %d MB beside %d of %d", need, used, budget)
	}
	p := PlanContext(lazy)
	if p.CtxPerSlot < 8192 || used+p.EstimateMB > budget {
		t.Errorf("plan beside the other model: %+v", p)
	}
}
