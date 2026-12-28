//go:build darwin

package memory

import (
	"os"
	"testing"
)

// The charge is the larger counter, whichever one the llama.cpp build puts
// the weights in: the footprint when Metal copies them, the resident size
// when it uses the mmap'd file in place.
func TestFootprintOfTakesTheLargerCounter(t *testing.T) {
	for _, tc := range []struct {
		name                string
		footprint, resident uint64
		want                uint64
	}{
		{"weights copied into the footprint (llamacpp-b9892)", 14 << 30, 2 << 20, 14 << 30},
		{"weights mmap'd, resident only (llamacpp-b13368-1)", 1832 << 20, 20992 << 20, 20992 << 20},
		{"idle: the kernel dropped the mapped pages", 1521 << 20, 16 << 20, 1521 << 20},
	} {
		got := footprintOf(rusageInfo{PhysFootprint: tc.footprint, ResidentSize: tc.resident})
		if got != tc.want {
			t.Errorf("%s: footprintOf = %d, want %d", tc.name, got, tc.want)
		}
	}
}

// The live call still answers for this process, with a figure at least as
// large as either counter alone could be small.
func TestProcessFootprintOfSelf(t *testing.T) {
	mb, err := ProcessFootprintMB(os.Getpid())
	if err != nil {
		t.Fatal(err)
	}
	if mb <= 0 {
		t.Fatalf("footprint of the test process = %d MB", mb)
	}
}
