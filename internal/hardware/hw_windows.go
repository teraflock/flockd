//go:build windows

package hardware

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"unsafe"

	typesv1 "github.com/teraflock/proto/gen/go/flock/types/v1"
	"golang.org/x/sys/windows"
	"golang.org/x/sys/windows/registry"
)

// Windows probes (flockd#29), all cgo-free:
//   - RAM: kernel32 GlobalMemoryStatusEx (not wrapped by x/sys; lazy DLL).
//   - CPU: the marketing name from the registry
//     (HKLM\HARDWARE\DESCRIPTION\System\CentralProcessor\0\ProcessorNameString);
//     PROCESSOR_IDENTIFIER ("Intel64 Family 6 Model 154 ...") is the fallback.
//   - NVIDIA GPUs + VRAM: nvidia-smi (shared with Linux, hw_nvidia.go),
//     which the driver installs into System32 — on PATH for every box,
//     with the absolute path as a fallback for stripped-down services.
//   - Every other adapter (Intel iGPU, AMD): the display adapters that
//     are present, from the device installer (SetupAPI), so the admin
//     console can see the card. No program is started for it: this used
//     to be a hidden PowerShell asking CIM for Win32_VideoController,
//     which is slow, fails where PowerShell is locked down, and is the
//     kind of thing antivirus behaviour models flag in an unsigned
//     program. Windows has no trustworthy VRAM figure for these (the CIM
//     AdapterRAM field is 32-bit and caps at 4 GB), so they report VramMb
//     0 and no accel: they stay on the CPU lane until a Windows vulkan
//     lane exists. AMD VRAM is not sampled on Windows either (no rocm-smi
//     / sysfs there; flockd#16 covers Linux).
var (
	kernel32                 = windows.NewLazySystemDLL("kernel32.dll")
	procGlobalMemoryStatusEx = kernel32.NewProc("GlobalMemoryStatusEx")
)

// memoryStatusEx mirrors MEMORYSTATUSEX (sysinfoapi.h). dwLength must be
// set to the struct size before the call.
type memoryStatusEx struct {
	dwLength                uint32
	dwMemoryLoad            uint32
	ullTotalPhys            uint64
	ullAvailPhys            uint64
	ullTotalPageFile        uint64
	ullAvailPageFile        uint64
	ullTotalVirtual         uint64
	ullAvailVirtual         uint64
	ullAvailExtendedVirtual uint64
}

func detectPlatform(ctx context.Context, p *typesv1.CapabilityProfile) error {
	if total, err := totalPhysicalRAM(); err == nil {
		p.RamTotalMb = total / (1024 * 1024)
	}
	p.CpuModel = cpuModel()

	p.Gpus = detectNvidia(ctx, nvidiaSMICandidates()...)
	// Non-NVIDIA adapters are listed, never accelerated; an NVIDIA card that
	// nvidia-smi already reported is not repeated from the device listing (and
	// one nvidia-smi could not see, e.g. a stale driver, is listed without
	// VRAM like any other adapter).
	adapters, err := detectVideoControllers()
	if err != nil {
		return nil
	}
	seenNvidia := len(p.Gpus) > 0
	for _, a := range adapters {
		if a.Vendor == "nvidia" && seenNvidia {
			continue
		}
		p.Gpus = append(p.Gpus, a)
	}
	return nil
}

// totalPhysicalRAM returns the installed physical memory in bytes.
func totalPhysicalRAM() (uint64, error) {
	if err := procGlobalMemoryStatusEx.Find(); err != nil {
		return 0, err
	}
	var ms memoryStatusEx
	ms.dwLength = uint32(unsafe.Sizeof(ms))
	r, _, e := procGlobalMemoryStatusEx.Call(uintptr(unsafe.Pointer(&ms)))
	if r == 0 {
		return 0, fmt.Errorf("hardware: GlobalMemoryStatusEx: %w", e)
	}
	return ms.ullTotalPhys, nil
}

const cpuRegistryKey = `HARDWARE\DESCRIPTION\System\CentralProcessor\0`

// cpuModel prefers the registry's ProcessorNameString and falls back to
// the PROCESSOR_IDENTIFIER family string.
func cpuModel() string {
	name, _ := readCPUNameRegistry()
	return pickCPUModel(name, os.Getenv("PROCESSOR_IDENTIFIER"))
}

func readCPUNameRegistry() (string, error) {
	k, err := registry.OpenKey(registry.LOCAL_MACHINE, cpuRegistryKey, registry.QUERY_VALUE)
	if err != nil {
		return "", fmt.Errorf("hardware: open %s: %w", cpuRegistryKey, err)
	}
	defer k.Close()
	name, _, err := k.GetStringValue("ProcessorNameString")
	if err != nil {
		return "", fmt.Errorf("hardware: ProcessorNameString: %w", err)
	}
	return name, nil
}

// pickCPUModel is the pure half of cpuModel: the registry name when
// present (whitespace-collapsed: the value carries padding on some
// boards), else the environment family string.
func pickCPUModel(registryName, envIdentifier string) string {
	if n := strings.Join(strings.Fields(registryName), " "); n != "" {
		return n
	}
	return strings.TrimSpace(envIdentifier)
}

// nvidiaSMICandidates is where nvidia-smi is looked for: PATH, then the
// driver's own install location.
func nvidiaSMICandidates() []string { return []string{"nvidia-smi", nvidiaSMISystem32()} }

// nvidiaSMISystem32 is where the NVIDIA driver installs nvidia-smi.exe.
func nvidiaSMISystem32() string {
	root := os.Getenv("SystemRoot")
	if root == "" {
		root = `C:\Windows`
	}
	return filepath.Join(root, "System32", "nvidia-smi.exe")
}

// videoController is one present display adapter: the three facts the
// profile uses, under the names Win32_VideoController gives them.
type videoController struct {
	Name          string // device description, "NVIDIA GeForce RTX 4070"
	DriverVersion string // "32.0.15.6094"
	PNPDeviceID   string // device instance id, "PCI\VEN_10DE&DEV_2786&..."
}

// displayClass is GUID_DEVCLASS_DISPLAY, the device setup class of display
// adapters ({4d36e968-e325-11ce-bfc1-08002be10318}).
var displayClass = windows.GUID{
	Data1: 0x4d36e968, Data2: 0xe325, Data3: 0x11ce,
	Data4: [8]byte{0xbf, 0xc1, 0x08, 0x00, 0x2b, 0xe1, 0x03, 0x18},
}

// detectVideoControllers lists the display adapters that are present as
// profile GPUs.
func detectVideoControllers() ([]*typesv1.GpuInfo, error) {
	list, err := listVideoControllers()
	if err != nil {
		return nil, err
	}
	return gpusFromVideoControllers(list), nil
}

// listVideoControllers asks the device installer for the display adapters
// that are present right now (DIGCF_PRESENT: a card that was removed
// leaves its driver key behind, and is not listed).
func listVideoControllers() ([]videoController, error) {
	set, err := windows.SetupDiGetClassDevsEx(&displayClass, "", 0, windows.DIGCF_PRESENT, 0, "")
	if err != nil {
		return nil, fmt.Errorf("hardware: list display adapters: %w", err)
	}
	defer set.Close()
	var list []videoController
	for i := 0; ; i++ {
		dev, err := set.EnumDeviceInfo(i)
		if err != nil {
			if errors.Is(err, windows.ERROR_NO_MORE_ITEMS) {
				return list, nil
			}
			return list, fmt.Errorf("hardware: enumerate display adapters: %w", err)
		}
		vc := videoController{
			Name:          deviceString(set, dev, windows.SPDRP_DEVICEDESC),
			DriverVersion: driverVersion(set, dev),
		}
		if vc.Name == "" {
			vc.Name = deviceString(set, dev, windows.SPDRP_FRIENDLYNAME)
		}
		if id, err := set.DeviceInstanceID(dev); err == nil {
			vc.PNPDeviceID = id
		}
		list = append(list, vc)
	}
}

// deviceString reads one text property of a device, "" when it has none.
func deviceString(set windows.DevInfo, dev *windows.DevInfoData, prop windows.SPDRP) string {
	v, err := set.DeviceRegistryProperty(dev, prop)
	if err != nil {
		return ""
	}
	s, _ := v.(string)
	return s
}

// driverVersion reads DriverVersion from the device's driver key, "" when
// the device has no driver installed or the key cannot be read.
func driverVersion(set windows.DevInfo, dev *windows.DevInfoData) string {
	h, err := set.OpenDevRegKey(dev, windows.DICS_FLAG_GLOBAL, 0, windows.DIREG_DRV, registry.QUERY_VALUE)
	if err != nil {
		return ""
	}
	k := registry.Key(h)
	defer k.Close()
	v, _, err := k.GetStringValue("DriverVersion")
	if err != nil {
		return ""
	}
	return v
}

// gpusFromVideoControllers is the pure half: software and remote-display
// adapters (Microsoft Basic Display, RDP, Hyper-V) are dropped, since they
// are not GPUs.
func gpusFromVideoControllers(list []videoController) []*typesv1.GpuInfo {
	var gpus []*typesv1.GpuInfo
	for _, vc := range list {
		vendor := adapterVendor(vc.Name, vc.PNPDeviceID)
		if vendor == "" {
			continue
		}
		gpus = append(gpus, &typesv1.GpuInfo{
			Vendor:        vendor,
			Model:         strings.TrimSpace(vc.Name),
			DriverVersion: strings.TrimSpace(vc.DriverVersion),
			// VramMb stays 0 and Accel empty: see the file comment.
		})
	}
	return gpus
}

// adapterVendor maps a PnP id (PCI\VEN_xxxx) or, failing that, the adapter
// name to the vendor strings the profile uses. "" means not a GPU.
func adapterVendor(name, pnpDeviceID string) string {
	id := strings.ToUpper(pnpDeviceID)
	n := strings.ToLower(name)
	switch {
	case strings.Contains(id, "VEN_10DE") || strings.Contains(n, "nvidia"):
		return "nvidia"
	case strings.Contains(id, "VEN_1002") || strings.Contains(id, "VEN_1022") ||
		strings.Contains(n, "amd") || strings.Contains(n, "radeon"):
		return "amd"
	case strings.Contains(id, "VEN_8086") || strings.Contains(n, "intel"):
		return "intel"
	}
	return ""
}

func diskFreeBytes(path string) (uint64, error) {
	var free, total, avail uint64
	p, err := windows.UTF16PtrFromString(path)
	if err != nil {
		return 0, err
	}
	if err := windows.GetDiskFreeSpaceEx(p, &avail, &total, &free); err != nil {
		return 0, err
	}
	return avail, nil
}
