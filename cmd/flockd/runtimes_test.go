package main

import (
	"context"
	"errors"
	"io"
	"log/slog"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	typesv1 "github.com/teraflock/proto/gen/go/flock/types/v1"

	"github.com/teraflock/flockd/internal/config"
	"github.com/teraflock/flockd/internal/engine"
	rt "github.com/teraflock/flockd/internal/runtime"
)

func discardLog() *slog.Logger { return slog.New(slog.NewTextHandler(io.Discard, nil)) }

type fixedResolver struct {
	id  string
	err error
}

func (f fixedResolver) Resolve(context.Context) (string, error) { return f.id, f.err }

func runtimesOf(hw *typesv1.CapabilityProfile) string {
	var parts []string
	for _, r := range hw.GetRuntimes() {
		parts = append(parts, r.GetRuntime()+"="+r.GetBuildId())
	}
	return strings.Join(parts, " ")
}

// The capability profile lists every family the node can run, and
// runtime_build_id stays the llama.cpp build whatever else is there: the
// fingerprint tuple is keyed on it.
func TestCapabilityListsEveryFamilyAndKeepsTheLlamaBuild(t *testing.T) {
	hw := &typesv1.CapabilityProfile{}
	setRuntimeBuild(hw, rt.FamilyLlamaCpp, "llamacpp-b11382-3")
	ctx, stop := context.WithCancel(context.Background())
	defer stop() // ends the background retry of the family that never resolves
	advertiseFamilies(ctx, hw, map[string]fixedResolver{
		"sdcpp":  {id: "sdcpp-1163-1"},
		"tts":    {id: "tts-0.1-1"},
		"absent": {err: errors.New("absent: manifest x has no build for this platform")},
	}, time.Second, time.Hour, discardLog())

	if got := runtimesOf(hw); got != "llamacpp=llamacpp-b11382-3 sdcpp=sdcpp-1163-1 tts=tts-0.1-1" {
		t.Errorf("runtimes = %s, want the three that resolve (a family with no build is not advertised)", got)
	}
	if hw.GetRuntimeBuildId() != "llamacpp-b11382-3" {
		t.Errorf("runtime_build_id = %q, want the llama.cpp build", hw.GetRuntimeBuildId())
	}
	// A newer llama.cpp build replaces its entry; nothing is duplicated.
	setRuntimeBuild(hw, rt.FamilyLlamaCpp, "llamacpp-b11400-1")
	if got := runtimesOf(hw); got != "llamacpp=llamacpp-b11400-1 sdcpp=sdcpp-1163-1 tts=tts-0.1-1" || hw.GetRuntimeBuildId() != "llamacpp-b11400-1" {
		t.Errorf("after an update: %s / %q", got, hw.GetRuntimeBuildId())
	}
	// The snapshot is a copy: a later change does not reach it.
	snap := capabilitySnapshot(hw)
	setRuntimeBuild(hw, "sdcpp", "sdcpp-1200-1")
	if runtimesOf(snap) == runtimesOf(hw) || !strings.Contains(runtimesOf(snap), "sdcpp-1163-1") {
		t.Errorf("snapshot %s follows the live profile %s", runtimesOf(snap), runtimesOf(hw))
	}
}

// familyInstance is a loaded model of some runtime family.
type familyInstance struct {
	rt.Instance
	family, build string
}

func (f familyInstance) RuntimeFamily() string  { return f.family }
func (f familyInstance) RuntimeBuildID() string { return f.build }

// A loaded media model reports its family's build without touching
// runtime_build_id; a llama.cpp model reports both, as before.
func TestLoadedInstancesReportTheirFamily(t *testing.T) {
	hw := &typesv1.CapabilityProfile{}
	reportRuntimeBuild(hw, familyInstance{family: rt.FamilyLlamaCpp, build: "llamacpp-b11382-3"}, discardLog())
	reportRuntimeBuild(hw, familyInstance{family: "sdcpp", build: "local-binary"}, discardLog())
	if hw.GetRuntimeBuildId() != "llamacpp-b11382-3" || runtimesOf(hw) != "llamacpp=llamacpp-b11382-3 sdcpp=local-binary" {
		t.Errorf("runtime_build_id %q, runtimes %s", hw.GetRuntimeBuildId(), runtimesOf(hw))
	}
}

// Enabling a family this daemon has no descriptor for refuses start-up,
// naming the ones it knows; the ones it knows get an adapter that fetches
// from the family's own manifest or runs the configured binary.
func TestMediaAdaptersFromConfig(t *testing.T) {
	cfg := config.Default()
	cfg.DataDir = t.TempDir()
	cfg.Runtime.Families = map[string]config.RuntimeFamily{"nope": {}}
	if _, err := mediaAdapters(cfg, &typesv1.CapabilityProfile{}, nil, discardLog()); err == nil ||
		!strings.Contains(err.Error(), "runtime.families.nope") || !strings.Contains(err.Error(), "it knows: sdcpp") {
		t.Fatalf("err = %v, want the unknown family and the known ones", err)
	}

	// With an empty table: the family's own manifest, signatures required.
	cfg.Runtime.Families = map[string]config.RuntimeFamily{"sdcpp": {}}
	got, err := mediaAdapters(cfg, &typesv1.CapabilityProfile{}, nil, discardLog())
	if err != nil || len(got) != 1 {
		t.Fatalf("adapters %v, %v", got, err)
	}
	f := got["sdcpp"].Fetcher
	if f.Family != "sdcpp" || f.Binary != "sd-server" || f.BinaryPath != "" || !f.RequireSignature ||
		f.ManifestURL != "https://teraflock-downloads.s3.amazonaws.com/runtimes/sdcpp/manifest.json" ||
		f.CacheDir != filepath.Join(cfg.DataDir, "runtimes") {
		t.Errorf("sdcpp fetcher: %+v", f)
	}
	// With a local binary: that one, nothing fetched.
	cfg.Runtime.Families = map[string]config.RuntimeFamily{"sdcpp": {BinaryPath: "/opt/sd/sd-server"}}
	got, err = mediaAdapters(cfg, &typesv1.CapabilityProfile{}, nil, discardLog())
	if err != nil || got["sdcpp"].Fetcher.BinaryPath != "/opt/sd/sd-server" {
		t.Errorf("sdcpp with a local binary: %+v, %v", got["sdcpp"], err)
	}
}

// The mock runtime serves a fixture of each media kind next to its chat
// and decision models, and says it is the mock, never llama.cpp.
func TestMockRuntimeLoadsMediaFixtures(t *testing.T) {
	cfg := config.Default()
	cfg.Runtime.Kind = "mock"
	cfg.Runtime.MockImageDelay = 0
	hw := &typesv1.CapabilityProfile{}
	eng := engine.New(nil, nil, nil)
	if err := loadDefaultModel(context.Background(), cfg, hw, nil, nil, eng, rt.ResourceBudget{MaxConcurrent: 4}, discardLog()); err != nil {
		t.Fatal(err)
	}
	kinds := map[string]string{}
	for _, m := range eng.Models() {
		kinds[m.Spec.ID] = m.Spec.ServedKind()
		if m.Spec.Media() && m.Slots() != 1 {
			t.Errorf("%s runs %d requests at once, want 1", m.Spec.ID, m.Slots())
		}
	}
	if kinds["mock-speech"] != rt.ServedSpeech || kinds["mock-image"] != rt.ServedImage || kinds["mock-8b-instruct"] != rt.ServedChat || kinds["mock-decision"] != rt.ServedDecision {
		t.Errorf("fixtures: %v", kinds)
	}
	if eng.DefaultModel() != "mock-8b-instruct" {
		t.Errorf("default = %q", eng.DefaultModel())
	}
	if hw.GetRuntimeBuildId() != rt.MockRuntimeBuildID || runtimesOf(hw) != "mock="+rt.MockRuntimeBuildID {
		t.Errorf("runtime_build_id %q, runtimes %s", hw.GetRuntimeBuildId(), runtimesOf(hw))
	}
	stream, err := eng.Complete(context.Background(), rt.CompletionRequest{Model: "mock-image", Kind: rt.KindImage,
		Image: &rt.ImageRequest{Prompt: "a boat", Width: 256, Height: 256, Steps: 4, Seed: 1, Format: "png"}})
	if err != nil {
		t.Fatal(err)
	}
	if res, err := rt.DrainMedia(stream); err != nil || len(res.Data) == 0 {
		t.Fatalf("image fixture: %v", err)
	}
}

// lateResolver is a family whose manifest cannot be read at boot (no
// network yet, a slow host) and can a little later.
type lateResolver struct {
	calls   *atomic.Int32
	failFor int32
	hang    bool // the first attempt hangs until its deadline
}

func (r lateResolver) Resolve(ctx context.Context) (string, error) {
	if n := r.calls.Add(1); n <= r.failFor {
		if r.hang && n == 1 {
			<-ctx.Done()
		}
		return "", errors.New("manifest host not reachable")
	}
	return "sdcpp-1163-1", nil
}

// A family that does not resolve at boot does not hold boot up for long,
// is not advertised meanwhile, and is on the profile (so in the next
// Hello) once it resolves.
func TestFamilyThatResolvesLateIsAdvertisedLate(t *testing.T) {
	hw := &typesv1.CapabilityProfile{}
	ctx, stop := context.WithCancel(context.Background())
	defer stop()
	slow, quick := lateResolver{calls: new(atomic.Int32), failFor: 2, hang: true}, lateResolver{calls: new(atomic.Int32)}
	start := time.Now()
	advertiseFamilies(ctx, hw, map[string]lateResolver{"sdcpp": slow, "tts": quick}, 100*time.Millisecond, 10*time.Millisecond, discardLog())
	if waited := time.Since(start); waited > 2*time.Second {
		t.Errorf("boot waited %s for a family that does not answer", waited)
	}
	if got := runtimesOf(hw); got != "tts=sdcpp-1163-1" {
		t.Errorf("runtimes right after boot = %q, want only the family that resolved", got)
	}
	deadline := time.Now().Add(10 * time.Second)
	for !strings.Contains(runtimesOf(capabilitySnapshot(hw)), "sdcpp=sdcpp-1163-1") {
		if time.Now().After(deadline) {
			t.Fatalf("the family was never advertised after it became resolvable (%d attempts): %s", slow.calls.Load(), runtimesOf(capabilitySnapshot(hw)))
		}
		time.Sleep(10 * time.Millisecond)
	}
	// Once resolved it is left alone.
	n := slow.calls.Load()
	time.Sleep(100 * time.Millisecond)
	if slow.calls.Load() != n {
		t.Error("a resolved family is still being asked")
	}
}
