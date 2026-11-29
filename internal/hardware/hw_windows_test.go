//go:build windows

package hardware

import (
	"context"
	"encoding/json"
	"os/exec"
	"sort"
	"strings"
	"testing"

	typesv1 "github.com/teraflock/proto/gen/go/flock/types/v1"
)

// Live probes: these run for real on the windows-latest CI lane. The
// runner is a CPU-only VM (Hyper-V), so the assertions are about the
// calls succeeding, not about any particular card.
func TestWindowsRAMAndCPULive(t *testing.T) {
	total, err := totalPhysicalRAM()
	if err != nil {
		t.Fatalf("GlobalMemoryStatusEx: %v", err)
	}
	if total < 512*1024*1024 {
		t.Errorf("total physical RAM = %d bytes, implausibly small", total)
	}
	name, err := readCPUNameRegistry()
	if err != nil {
		t.Fatalf("registry ProcessorNameString: %v", err)
	}
	if name == "" {
		t.Error("ProcessorNameString empty")
	}
	if cpuModel() == "" {
		t.Error("cpuModel() empty")
	}
}

func TestWindowsVideoControllersLive(t *testing.T) {
	gpus, err := detectVideoControllers()
	if err != nil {
		t.Fatalf("detectVideoControllers: %v", err)
	}
	// A Hyper-V runner lists only the Microsoft virtual adapter, which is
	// filtered out; the point is that the device listing ran.
	for _, g := range gpus {
		if g.Vendor == "" || g.Model == "" {
			t.Errorf("adapter with empty vendor/model: %+v", g)
		}
	}
	list, err := listVideoControllers()
	if err != nil {
		t.Fatal(err)
	}
	if len(list) == 0 {
		t.Fatal("no display adapter at all: every Windows machine has at least a basic one, so the listing is not working")
	}
	for _, vc := range list {
		if vc.Name == "" || vc.PNPDeviceID == "" {
			t.Errorf("adapter without a name or a device id: %+v", vc)
		}
	}
}

// The device listing replaced a PowerShell query for Win32_VideoController.
// This runs that query (in the test only) and checks that every adapter it
// reports is found by the new listing with the same name, driver version
// and device id, so the profile a node sends does not change.
func TestVideoControllersMatchWin32VideoController(t *testing.T) {
	const script = `Get-CimInstance Win32_VideoController | Select-Object Name,DriverVersion,PNPDeviceID | ConvertTo-Json -Compress`
	raw, err := exec.Command("powershell", "-NoProfile", "-NonInteractive", "-Command", script).Output()
	if err != nil {
		t.Skipf("PowerShell is not usable here: %v", err)
	}
	text := strings.TrimSpace(string(raw))
	if text == "" {
		t.Skip("Win32_VideoController lists no adapter here")
	}
	type cim struct{ Name, DriverVersion, PNPDeviceID string }
	var want []cim
	if strings.HasPrefix(text, "[") {
		err = json.Unmarshal([]byte(text), &want)
	} else {
		var one cim
		err = json.Unmarshal([]byte(text), &one)
		want = []cim{one}
	}
	if err != nil {
		t.Fatalf("parse %q: %v", text, err)
	}
	got, err := listVideoControllers()
	if err != nil {
		t.Fatal(err)
	}
	sort.Slice(got, func(i, j int) bool { return got[i].PNPDeviceID < got[j].PNPDeviceID })
	t.Logf("device listing: %+v", got)
	t.Logf("Win32_VideoController: %+v", want)
	byID := map[string]videoController{}
	for _, vc := range got {
		byID[strings.ToUpper(vc.PNPDeviceID)] = vc
	}
	for _, w := range want {
		vc, ok := byID[strings.ToUpper(w.PNPDeviceID)]
		if !ok {
			t.Errorf("Win32_VideoController has %q (%s); the device listing does not", w.Name, w.PNPDeviceID)
			continue
		}
		if strings.TrimSpace(vc.Name) != strings.TrimSpace(w.Name) {
			t.Errorf("%s: name %q, Win32_VideoController says %q", w.PNPDeviceID, vc.Name, w.Name)
		}
		if strings.TrimSpace(vc.DriverVersion) != strings.TrimSpace(w.DriverVersion) {
			t.Errorf("%s: driver version %q, Win32_VideoController says %q", w.PNPDeviceID, vc.DriverVersion, w.DriverVersion)
		}
	}
	if len(got) != len(want) {
		t.Errorf("the device listing has %d adapters, Win32_VideoController %d", len(got), len(want))
	}
}

func TestDetectPlatformLive(t *testing.T) {
	p := &typesv1.CapabilityProfile{}
	if err := detectPlatform(context.Background(), p); err != nil {
		t.Fatal(err)
	}
	if p.RamTotalMb == 0 {
		t.Error("RamTotalMb = 0 after detectPlatform")
	}
	if p.CpuModel == "" {
		t.Error("CpuModel empty after detectPlatform")
	}
}

func TestPickCPUModel(t *testing.T) {
	cases := []struct{ reg, env, want string }{
		{"  Intel(R) Core(TM) i9-13900K   ", "Intel64 Family 6", "Intel(R) Core(TM) i9-13900K"},
		{"AMD Ryzen 9 7950X 16-Core Processor            ", "", "AMD Ryzen 9 7950X 16-Core Processor"},
		{"", "Intel64 Family 6 Model 154 Stepping 3, GenuineIntel", "Intel64 Family 6 Model 154 Stepping 3, GenuineIntel"},
		{"", "", ""},
	}
	for _, c := range cases {
		if got := pickCPUModel(c.reg, c.env); got != c.want {
			t.Errorf("pickCPUModel(%q, %q) = %q, want %q", c.reg, c.env, got, c.want)
		}
	}
}

var (
	adapterIntel  = videoController{Name: "Intel(R) Iris(R) Xe Graphics", DriverVersion: "31.0.101.4502", PNPDeviceID: `PCI\VEN_8086&DEV_A7A0&SUBSYS_0B291028&REV_04\3&11583659&0&10`}
	adapterNvidia = videoController{Name: " NVIDIA GeForce RTX 4070 Laptop GPU ", DriverVersion: "31.0.15.3623 ", PNPDeviceID: `PCI\VEN_10DE&DEV_2820&SUBSYS_0B291028&REV_A1\4&2283F625&0&0008`}
	adapterHyperV = videoController{Name: "Microsoft Hyper-V Video", DriverVersion: "10.0.20348.1", PNPDeviceID: `VMBUS\{DA0A7802-E377-4AAA-8E77-0558EB1073F8}\{5620E0C7-8062-4DCE-AEB7-520C7EF76171}`}
	adapterAMD    = videoController{Name: "AMD Radeon RX 7900 XTX", DriverVersion: "31.0.24027.1012", PNPDeviceID: `PCI\VEN_1002&DEV_744C&SUBSYS_0E3A1002&REV_C8\6&2C5C6A4&0&00000019`}
)

func TestGPUsFromVideoControllers(t *testing.T) {
	gpus := gpusFromVideoControllers([]videoController{adapterIntel, adapterNvidia})
	if len(gpus) != 2 {
		t.Fatalf("gpus = %d, want 2: %+v", len(gpus), gpus)
	}
	if gpus[0].Vendor != "intel" || gpus[0].Model != "Intel(R) Iris(R) Xe Graphics" || gpus[0].DriverVersion != "31.0.101.4502" {
		t.Errorf("gpu[0] = %+v", gpus[0])
	}
	if gpus[1].Vendor != "nvidia" || gpus[1].Model != "NVIDIA GeForce RTX 4070 Laptop GPU" || gpus[1].DriverVersion != "31.0.15.3623" {
		t.Errorf("gpu[1] = %+v (padding must be trimmed)", gpus[1])
	}
	for _, g := range gpus {
		if g.VramMb != 0 || g.Accel != "" {
			t.Errorf("listed adapters must carry no VRAM/accel (Windows has no trustworthy figure for them): %+v", g)
		}
	}
	if gpus := gpusFromVideoControllers([]videoController{adapterHyperV}); len(gpus) != 0 {
		t.Errorf("Hyper-V adapter: gpus=%v, want none", gpus)
	}
	if gpus := gpusFromVideoControllers([]videoController{adapterAMD}); len(gpus) != 1 || gpus[0].Vendor != "amd" {
		t.Errorf("AMD adapter: gpus=%v", gpus)
	}
	if gpus := gpusFromVideoControllers(nil); gpus != nil {
		t.Errorf("no adapters: gpus=%v", gpus)
	}
}

func TestAdapterVendor(t *testing.T) {
	cases := []struct{ name, pnp, want string }{
		{"NVIDIA GeForce RTX 4090", `PCI\VEN_10DE&DEV_2684`, "nvidia"},
		{"Unknown", `pci\ven_10de&dev_2684`, "nvidia"},
		{"AMD Radeon(TM) Graphics", `PCI\VEN_1002&DEV_164E`, "amd"},
		{"Radeon RX 6800", "", "amd"},
		{"Intel(R) UHD Graphics 770", `PCI\VEN_8086&DEV_4680`, "intel"},
		{"Microsoft Basic Display Adapter", `ROOT\BasicDisplay\0000`, ""},
		{"Microsoft Remote Display Adapter", `SWD\REMOTEDISPLAYENUM\RDPIDD_INDIRECTDISPLAY`, ""},
	}
	for _, c := range cases {
		if got := adapterVendor(c.name, c.pnp); got != c.want {
			t.Errorf("adapterVendor(%q, %q) = %q, want %q", c.name, c.pnp, got, c.want)
		}
	}
}
