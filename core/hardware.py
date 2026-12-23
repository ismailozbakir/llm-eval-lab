from __future__ import annotations

import ctypes
import ctypes.wintypes
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

# torch is imported LAZILY inside _detect_gpu() (cold-start task, 2026-12-23):
# it is this module's only torch consumer and costs ~2.5 s to import — keeping
# it off the module top saves that latency for every `import core.hardware`
# (app.py, core.telemetry, both pages). Tests patch the real torch module via
# patch("torch.cuda...."); the function-local import picks those up from
# sys.modules exactly like the old top-level import did.

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0

_SMBIOS_MEM_TYPES: dict[int, str] = {
    20: "DDR",
    21: "DDR2",
    24: "DDR3",
    26: "DDR4",
    27: "LPDDR",
    28: "LPDDR2",
    29: "LPDDR3",
    30: "LPDDR4",
    34: "DDR5",
    35: "LPDDR5",
}


# ---------------------------------------------------------------------------
# Win32 ctypes prototypes — explicit argtypes/restype are MANDATORY on 64-bit
# Windows. Without them, ctypes' default marshaling corrupts the 64-bit
# FILETIME / MEMORYSTATUSEX pointers handed to GetSystemTimes /
# GlobalMemoryStatusEx (truncated to 32-bit ints under the x64 ABI), and the
# kernel writes through a garbage address -> 0xC0000005 access violation. The
# crash surfaced intermittently while Polars/torch threads allocated heavily
# during a telemetry poll (faulthandler trace 2026-12-23:
# telemetry.do_GET -> collect_live_metrics -> _detect_cpu_usage_pct).
# ---------------------------------------------------------------------------
_HW_LOCK = threading.RLock()  # RLock: telemetry.collect_live_metrics() nests into _detect_cpu_usage_pct()
_kernel32 = None              # configured WinDLL kernel32 handle (Windows only)


class FILETIME(ctypes.Structure):
    _fields_ = [
        ("dwLowDateTime", ctypes.c_ulong),
        ("dwHighDateTime", ctypes.c_ulong),
    ]


class MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def _init_win32_prototypes() -> None:
    """Declare explicit signatures for every kernel32 call in this module.

    Idempotent and thread-safe. ``ctypes.windll`` caches DLL AND function
    objects (verified: ``windll.kernel32.GetSystemTimes is`` the same object
    across accesses), so configuring here also makes the signatures visible
    through fresh ``ctypes.windll.kernel32.<fn>`` lookups — which is how the
    test suite audits them permanently.
    """
    global _kernel32
    if sys.platform != "win32":
        return
    with _HW_LOCK:
        if _kernel32 is not None:
            return
        k32 = ctypes.windll.kernel32
        k32.GetSystemTimes.argtypes = [
            ctypes.POINTER(FILETIME),
            ctypes.POINTER(FILETIME),
            ctypes.POINTER(FILETIME),
        ]
        k32.GetSystemTimes.restype = ctypes.wintypes.BOOL
        k32.GlobalMemoryStatusEx.argtypes = [ctypes.POINTER(MEMORYSTATUSEX)]
        k32.GlobalMemoryStatusEx.restype = ctypes.wintypes.BOOL
        _kernel32 = k32


_init_win32_prototypes()


@dataclass(frozen=True)
class HardwareProfile:
    tier: str                 # "high", "mid", "entry"
    tier_label: str           # "High-End GPU", "Mid-Range GPU", "Entry / CPU"
    gpu_name: str
    vram_total_gb: float
    vram_free_gb: float
    ram_total_gb: float
    ram_free_gb: float
    ram_type: str
    cpu_name: str
    cpu_cores: int
    cpu_usage_pct: float
    disk_mount: str
    disk_model: str
    disk_friendly_name: str
    disk_total_gb: float
    disk_free_gb: float
    net_label: str
    net_sub: str
    net_tooltip: str
    default_max_tokens: int
    thinking_max_tokens: int
    slider_max_tokens: int


def _detect_ram_gb() -> tuple[float, float]:
    """Return (total_ram_gb, free_ram_gb) across Windows, Linux, and macOS."""
    sys_name = platform.system().lower()
    try:
        if "windows" in sys_name:
            # Fix (2026-12-23): MEMORYSTATUSEX + GlobalMemoryStatusEx
            # prototypes are module-level now (see _init_win32_prototypes) —
            # explicit 64-bit argtypes/restype, declared once at import.
            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                gb = 1024 ** 3
                return round(stat.ullTotalPhys / gb, 1), round(stat.ullAvailPhys / gb, 1)

        if "linux" in sys_name and Path("/proc/meminfo").exists():
            info: dict[str, int] = {}
            for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                parts = line.split(":")
                if len(parts) == 2:
                    num = parts[1].strip().split()[0]
                    if num.isdigit():
                        info[parts[0].strip()] = int(num)
            tot_kb = info.get("MemTotal", 0)
            avail_kb = info.get("MemAvailable", info.get("MemFree", 0))
            if tot_kb > 0:
                return round(tot_kb / (1024 ** 2), 1), round(avail_kb / (1024 ** 2), 1)

        if "darwin" in sys_name:
            tot_bytes = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip())
            tot_gb = round(tot_bytes / (1024 ** 3), 1)
            vm = subprocess.check_output(["vm_stat"], text=True, timeout=1.5)
            page_m = re.search(r"page size of (\d+) bytes", vm)
            page_size = int(page_m.group(1)) if page_m else 16384
            pages: dict[str, int] = {}
            for line in vm.splitlines():
                if ":" in line:
                    k, v = line.split(":", 1)
                    digits = re.sub(r"[^\d]", "", v)
                    if digits:
                        pages[k.strip().lower()] = int(digits)
            free_pages = pages.get("pages free", 0) + pages.get("pages speculative", 0) + pages.get("pages inactive", 0)
            free_gb = round((free_pages * page_size) / (1024 ** 3), 1)
            return tot_gb, min(tot_gb, max(0.0, free_gb))
    except Exception:
        pass
    return 0.0, 0.0


def _detect_ram_type() -> str:
    """Detect RAM generation (DDR5, DDR4, Unified Memory, etc.)."""
    sys_name = platform.system().lower()
    try:
        if "windows" in sys_name:
            out = subprocess.check_output(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "(Get-CimInstance Win32_PhysicalMemory | Select-Object -First 1 -ExpandProperty SMBIOSMemoryType)",
                ],
                text=True,
                timeout=2.0,
                creationflags=_NO_WINDOW,
            ).strip()
            if out.isdigit():
                gen = _SMBIOS_MEM_TYPES.get(int(out))
                if gen:
                    return f"{gen} Memory"
        if "darwin" in sys_name:
            return "Unified Memory"
    except Exception:
        pass
    return "System Memory"


def _detect_disk_info(disk_mount: str) -> tuple[str, str]:
    """Return (bus_generation, friendly_drive_model) across Windows, Linux, and macOS."""
    sys_name = platform.system().lower()
    drive_letter = disk_mount.rstrip(":\\/").strip()
    try:
        if "windows" in sys_name and len(drive_letter) == 1 and drive_letter.isalpha():
            ps_cmd = (
                f"$d = Get-Partition -DriveLetter '{drive_letter}' | Get-Disk | Select-Object -First 1; "
                "$phys = Get-PhysicalDisk | Where-Object { $_.DeviceId -eq $d.Number } | Select-Object -First 1; "
                "$bus = $phys.BusType; $media = $phys.MediaType; $name = $d.FriendlyName; "
                "$spd = (Get-PnpDeviceProperty -InstanceId $d.InstanceId -KeyName 'DEVPKEY_Device_BusRelations','{83da6326-97a6-4088-9453-a1923f573b29} 10' -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty Data); "
                "Write-Output \"$bus|$media|$name|$spd\""
            )
            out = subprocess.check_output(
                ["powershell", "-NoProfile", "-Command", ps_cmd],
                text=True,
                timeout=2.5,
                creationflags=_NO_WINDOW,
            ).strip()
            if out:
                parts = [p.strip() for p in out.split("|")]
                bus = parts[0].upper() if len(parts) > 0 else ""
                media = parts[1].upper() if len(parts) > 1 else ""
                raw_name = parts[2] if len(parts) > 2 else ""
                name_up = raw_name.upper()
                spd = parts[3] if len(parts) > 3 else ""

                m = re.search(r"CT\d+(T\d+|P\d+|BX\d+|MX\d+)SSD\d*", raw_name, re.IGNORECASE)
                friendly = f"Crucial {m.group(1).upper()}" if m else (" ".join(raw_name.split()) or f"Workspace ({disk_mount})")

                if "NVME" in bus or "NVME" in name_up:
                    if spd == "5" or any(k in name_up for k in ("T700", "T705", "T710", "9100 PRO", "MP700", "SN8100", "SM2508", "E26")):
                        return "NVMe Gen5", friendly
                    if spd == "4":
                        return "NVMe Gen4", friendly
                    if spd == "3":
                        return "NVMe Gen3", friendly
                    return "NVMe SSD", friendly
                if "SATA" in bus or "RAID" in bus:
                    return ("HDD" if "HDD" in media else "SATA SSD"), friendly
                if "USB" in bus:
                    return "USB Drive", friendly
                return f"Workspace ({disk_mount})", friendly

        if "linux" in sys_name:
            src = subprocess.check_output(["findmnt", "-n", "-o", "SOURCE", disk_mount], text=True, timeout=1.5).strip()
            dev_name = Path(src).name
            base_dev = re.sub(r"p?\d+$", "", dev_name)
            model_file = Path(f"/sys/block/{base_dev}/device/model")
            friendly = model_file.read_text(encoding="utf-8").strip() if model_file.exists() else base_dev
            if base_dev.startswith("nvme"):
                return "NVMe SSD", friendly or "NVMe Drive"
            rot_file = Path(f"/sys/block/{base_dev}/queue/rotational")
            if rot_file.exists() and rot_file.read_text(encoding="utf-8").strip() == "1":
                return "HDD", friendly or "Hard Disk"
            return "SATA SSD", friendly or "Linux Disk"

        if "darwin" in sys_name:
            return "Apple NVMe", "Apple Fabric SSD"
    except Exception:
        pass
    return f"Workspace ({disk_mount})", f"Workspace ({disk_mount})"


def _detect_network_info() -> tuple[str, str, str]:
    """Return (hardware_net_label, active_connection_sublabel, adapter_tooltip) cross-platform."""
    sys_name = platform.system().lower()
    try:
        if "windows" in sys_name:
            # fix: WLAN servisi calismiyorsa / kablosuz kart yoksa netsh exception atar;
            # bu exception tum blogu oldurup Ethernet fallback'ine ulasmayi engelliyordu.
            try:
                wlan = subprocess.check_output(
                    ["netsh", "wlan", "show", "interfaces"],
                    text=True,
                    timeout=1.5,
                    creationflags=_NO_WINDOW,
                )
            except Exception:
                wlan = ""
            state_connected = any(
                ("connected" in line.lower() and "disconnected" not in line.lower())
                or ("bağlı" in line.lower() and "bağlı değil" not in line.lower())
                for line in wlan.splitlines()
                if "state" in line.lower() or "durum" in line.lower()
            )
            if state_connected:
                radio = ""
                band = ""
                desc = ""
                for line in wlan.splitlines():
                    low = line.lower()
                    if "radio type" in low or "radyo türü" in low:
                        radio = line.split(":", 1)[-1].strip().lower()
                    elif "band" in low or "bant" in low:
                        band = line.split(":", 1)[-1].strip()
                    elif "description" in low or "açıklama" in low:
                        desc = line.split(":", 1)[-1].strip()

                band_low = band.lower()
                if "802.11be" in radio or "wi-fi 7" in radio:
                    active_proto = "Wi-Fi 7"
                elif "802.11ax" in radio or "wi-fi 6" in radio:
                    active_proto = "Wi-Fi 6E" if "6 ghz" in band_low else "Wi-Fi 6"
                elif "802.11ac" in radio or "wi-fi 5" in radio:
                    active_proto = "Wi-Fi 5"
                elif "802.11n" in radio:
                    active_proto = "Wi-Fi 4"
                else:
                    active_proto = "Wi-Fi"

                drivers_out = ""
                try:
                    drivers_out = subprocess.check_output(
                        ["netsh", "wlan", "show", "drivers"],
                        text=True,
                        timeout=1.5,
                        creationflags=_NO_WINDOW,
                    ).lower()
                except Exception:
                    pass

                combined = f"{wlan.lower()}\n{drivers_out}"
                if "802.11be" in combined or "wi-fi 7" in combined or "be200" in combined or "be202" in combined:
                    hw_label = "Wi-Fi 7"
                elif "802.11ax" in combined or "wi-fi 6" in combined or "ax210" in combined or "ax211" in combined:
                    hw_label = "Wi-Fi 6E" if "6 ghz" in combined else "Wi-Fi 6"
                elif "802.11ac" in combined or "wi-fi 5" in combined:
                    hw_label = "Wi-Fi 5"
                else:
                    hw_label = active_proto

                tip_parts = [p for p in (desc, band) if p]
                tooltip = " • ".join(tip_parts) if tip_parts else f"{hw_label} ({active_proto})"
                return hw_label, f"Connected: {active_proto}", tooltip

            eth = subprocess.check_output(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "$a = Get-NetAdapter | Where-Object {$_.Status -eq 'Up' -and $_.Virtual -eq $false} | Select-Object -First 1; Write-Output \"$($a.LinkSpeed)|$($a.InterfaceDescription)\"",
                ],
                text=True,
                timeout=2.0,
                creationflags=_NO_WINDOW,
            ).strip()
            if eth and "|" in eth:
                spd, desc = [x.strip() for x in eth.split("|", 1)]
                tip = f"{desc} • {spd}" if desc else spd
                if "10 gbps" in spd.lower():
                    return "Ethernet 10G", f"Connected: {spd}", tip
                if "5 gbps" in spd.lower():
                    return "Ethernet 5G", f"Connected: {spd}", tip
                if "2.5 gbps" in spd.lower():
                    return "Ethernet 2.5G", f"Connected: {spd}", tip
                if "1 gbps" in spd.lower():
                    return "Ethernet 1G", f"Connected: {spd}", tip
                return f"Ethernet ({spd})", "Connected: Wired", tip

        if "linux" in sys_name:
            net_dir = Path("/sys/class/net")
            if net_dir.exists():
                for iface in net_dir.iterdir():
                    if iface.name == "lo":
                        continue
                    oper = (iface / "operstate").read_text(encoding="utf-8").strip() if (iface / "operstate").exists() else ""
                    if oper == "up":
                        if (iface / "wireless").exists():
                            return "Wi-Fi", f"Connected: {iface.name}", f"Linux Wireless ({iface.name})"
                        spd_file = iface / "speed"
                        spd = spd_file.read_text(encoding="utf-8").strip() if spd_file.exists() else ""
                        if spd.isdigit() and int(spd) >= 1000:
                            gbps = int(spd) // 1000
                            return f"Ethernet {gbps}G", f"Connected: {gbps} Gbps", f"Linux Ethernet ({iface.name})"
                        return "Ethernet", f"Connected: {iface.name}", f"Linux Ethernet ({iface.name})"

        if "darwin" in sys_name:
            port_out = subprocess.check_output(["networksetup", "-listallhardwareports"], text=True, timeout=1.5)
            if "Wi-Fi" in port_out:
                return "Wi-Fi", "Connected: Wi-Fi", "macOS Airport / Wi-Fi"
    except Exception:
        pass
    return "Network", "Live Traffic", "Active Network Interface"


def _detect_cpu_name() -> str:
    """Return a clean human-readable CPU model string."""
    sys_name = platform.system().lower()
    try:
        if "windows" in sys_name:
            import winreg
            key = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            )
            # Phase-3 hardening (2026-12-22): QueryValueEx can raise (missing
            # value, access denied, ...) — try/finally guarantees the registry
            # key handle is closed on EVERY path instead of leaking it.
            try:
                name, _ = winreg.QueryValueEx(key, "ProcessorNameString")
            finally:
                winreg.CloseKey(key)
            if str(name).strip():
                return " ".join(str(name).split())

        if "linux" in sys_name and Path("/proc/cpuinfo").exists():
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace").splitlines():
                if line.lower().startswith("model name"):
                    return " ".join(line.split(":", 1)[1].split())

        if "darwin" in sys_name:
            out = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
            if out:
                return out
    except Exception:
        pass
    return platform.processor() or platform.machine() or "Unknown CPU"


def _detect_cpu_usage_pct() -> float:
    """Sample instantaneous host CPU utilization (0-100%) across Windows, Linux, and macOS."""
    sys_name = platform.system().lower()
    try:
        if "windows" in sys_name:
            # Fix (2026-12-23): GetSystemTimes/FILETIME prototypes are declared
            # ONCE at module level with explicit 64-bit argtypes + restype
            # (_init_win32_prototypes). Without them ctypes truncates the
            # FILETIME pointers under the Win64 ABI and the kernel writes
            # through a garbage address -> 0xC0000005. The sample pair runs
            # under _HW_LOCK so concurrent telemetry HTTP polls
            # (ThreadingHTTPServer = one thread per request) + the Streamlit
            # rerun thread can never race.
            _init_win32_prototypes()

            def _ft_to_int(ft: FILETIME) -> int:
                return (ft.dwHighDateTime << 32) | ft.dwLowDateTime

            with _HW_LOCK:
                idle1, kern1, user1 = FILETIME(), FILETIME(), FILETIME()
                idle2, kern2, user2 = FILETIME(), FILETIME(), FILETIME()
                if ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle1), ctypes.byref(kern1), ctypes.byref(user1)):
                    time.sleep(0.08)
                    if ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle2), ctypes.byref(kern2), ctypes.byref(user2)):
                        idle_d = _ft_to_int(idle2) - _ft_to_int(idle1)
                        tot_d = (_ft_to_int(kern2) - _ft_to_int(kern1)) + (_ft_to_int(user2) - _ft_to_int(user1))
                        if tot_d > 0:
                            return round(max(0.0, min(100.0, (1.0 - idle_d / tot_d) * 100.0)), 1)

        if "linux" in sys_name and Path("/proc/stat").exists():
            def _read_stat() -> tuple[int, int]:
                vals = [int(x) for x in Path("/proc/stat").read_text(encoding="utf-8").splitlines()[0].split()[1:8]]
                idle = vals[3] + vals[4]
                return idle, sum(vals)

            i1, t1 = _read_stat()
            time.sleep(0.08)
            i2, t2 = _read_stat()
            if t2 > t1:
                return round(max(0.0, min(100.0, (1.0 - (i2 - i1) / (t2 - t1)) * 100.0)), 1)

        if "darwin" in sys_name:
            # fix: top -l 1'in ILK ornegi "boot'tan beri" ortalamasini gosterir;
            # -l 2 alip son eslesmeyi kullan -> gercek andaki kullanim
            out = subprocess.check_output(["top", "-l", "2", "-n", "0"], text=True, timeout=2.5)
            matches = re.findall(r"CPU usage:\s*([\d.]+)%\s*user,\s*([\d.]+)%\s*sys", out)
            if matches:
                u_pct, s_pct = matches[-1]
                return round(min(100.0, float(u_pct) + float(s_pct)), 1)
    except Exception:
        pass
    return 0.0


def _detect_gpu() -> tuple[str, float, float]:
    """Return (gpu_name, total_vram_gb, free_vram_gb)."""
    try:
        import torch  # lazy (cold-start task, 2026-12-23) — see module-top note

        if torch.cuda.is_available():
            idx = torch.cuda.current_device()
            name = torch.cuda.get_device_name(idx)
            free_b, total_b = torch.cuda.mem_get_info(idx)
            gb = 1024 ** 3
            return name, round(total_b / gb, 1), round(free_b / gb, 1)
    except Exception:
        pass

    try:
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            ram_tot, ram_free = _detect_ram_gb()
            return "Apple Silicon (MPS Unified)", ram_tot, ram_free
    except Exception:
        pass

    return "CPU Only (No CUDA / MPS GPU)", 0.0, 0.0


def detect_hardware(workspace_path: str | Path = ".") -> HardwareProfile:
    """Inspect system GPU, RAM, CPU, workspace disk, and active network type."""
    target = Path(workspace_path).resolve()
    disk = shutil.disk_usage(target)
    gb = 1024 ** 3
    disk_total_gb = round(disk.total / gb, 1)
    disk_free_gb = round(disk.free / gb, 1)
    disk_mount = target.drive or str(target.anchor) or "/"
    disk_model, disk_friendly_name = _detect_disk_info(disk_mount)
    net_label, net_sub, net_tooltip = _detect_network_info()

    ram_total_gb, ram_free_gb = _detect_ram_gb()
    ram_type = _detect_ram_type()
    gpu_name, vram_total_gb, vram_free_gb = _detect_gpu()
    cpu_name = _detect_cpu_name()
    cpu_cores = os.cpu_count() or 1
    cpu_usage_pct = _detect_cpu_usage_pct()

    if vram_total_gb >= 16.0:
        tier = "high"
        tier_label = "High-End GPU"
        default_tok = 512
        think_tok = 2048
        max_slider = 8192
    elif vram_total_gb >= 8.0:
        tier = "mid"
        tier_label = "Mid-Range GPU"
        default_tok = 384
        think_tok = 1024
        max_slider = 4096
    else:
        tier = "entry"
        tier_label = "Entry GPU / CPU"
        default_tok = 256
        think_tok = 512
        max_slider = 2048

    return HardwareProfile(
        tier=tier,
        tier_label=tier_label,
        gpu_name=gpu_name,
        vram_total_gb=vram_total_gb,
        vram_free_gb=vram_free_gb,
        ram_total_gb=ram_total_gb,
        ram_free_gb=ram_free_gb,
        ram_type=ram_type,
        cpu_name=cpu_name,
        cpu_cores=cpu_cores,
        cpu_usage_pct=cpu_usage_pct,
        disk_mount=disk_mount,
        disk_model=disk_model,
        disk_friendly_name=disk_friendly_name,
        disk_total_gb=disk_total_gb,
        disk_free_gb=disk_free_gb,
        net_label=net_label,
        net_sub=net_sub,
        net_tooltip=net_tooltip,
        default_max_tokens=default_tok,
        thinking_max_tokens=think_tok,
        slider_max_tokens=max_slider,
    )


def recommended_context_size(max_tokens: int, hw: HardwareProfile) -> int:
    """Compute a safe llama.cpp context window (-c) based on max_tokens and hardware tier."""
    cap = 16384 if hw.tier == "high" else (8192 if hw.tier == "mid" else 4096)
    base = 4096 if hw.tier == "high" else 2048
    needed = max(base, int(max_tokens) * 2)
    return min(cap, needed)
