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
	unified := &typesv1.CapabilityProfile{RamTotalMb: 32000, Gpus: []*typesv1.GpuInfo{{Vendor: "apple", UnifiedMemory: true}}}
	discrete := &typesv1.CapabilityProfile{RamTotalMb: 64000, Gpus: []*typesv1.GpuInfo{{Vendor: "nvidia", VramMb: 24000}}}
	cpuOnly := &typesv1.CapabilityProfile{RamTotalMb: 16000}
	const gb = 1 << 30
	for name, tc := range map[string]struct {
		ram, vram, file int64
		hw              *typesv1.CapabilityProfile
		want            int64
	}{
		// The budget on a discrete GPU is VRAM: the declared VRAM is the charge.
		"discrete":               {9000, 8000, 5 * gb, discrete, 8000},
		"discrete, no vram said": {9000, 0, 5 * gb, discrete, 9000},
		// Everywhere else the model comes out of system memory.
		"unified":       {9000, 8000, 5 * gb, unified, 9000},
		"unified, vram": {600, 900, 5 * gb, unified, 900},
		"cpu only":      {9000, 8000, 5 * gb, cpuOnly, 9000},
		"no hardware":   {600, 500, 5 * gb, nil, 600},
		// The file never moves a declared figure, however large it is.
		"declared beats the file": {600, 500, 50 * gb, unified, 600},
		// Nothing declared: the files and a margin.
		"undeclared":       {0, 0, 5 * gb, unified, 6144},
		"undeclared, tiny": {0, 0, 10, unified, 1},
	} {
		if got := MediaFootprintMB(tc.ram, tc.vram, tc.file, tc.hw); got != tc.want {
			t.Errorf("%s: %d MB, want %d", name, got, tc.want)
		}
	}
}
