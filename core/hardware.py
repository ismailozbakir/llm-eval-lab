from __future__ import annotations

import ctypes
import ctypes.wintypes
import importlib.util
import json
import logging
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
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

logger = logging.getLogger(__name__)

# --- Persistent static-hardware cache (.cache/hardware_profile.json) --------------------
# Cold-start task (2026-12-23): `app.get_hardware_profile()` runs on EVERY fresh
# Streamlit server start and used to re-probe the host from scratch each time —
# a lazy `import torch` (~2.4 s), a RAM SMBIOS WMI query (~0.8 s), a disk
# Get-Partition/Get-PhysicalDisk query (~2.5 s, which TIMED OUT on this host),
# two `netsh wlan` calls and a torch-backed GPU query: ~6.5 s of pure probing
# before the first paint, on every single restart.
#
# Almost none of that changes between restarts. The STATIC half of the profile
# (GPU model + VRAM totals, RAM total/type, CPU model/cores, disk bus + friendly
# name, network label/sublabel/tooltip, tier and the token budgets derived from
# the tier) is snapshotted to `.cache/hardware_profile.json`, keyed by HOSTNAME +
# WORKSPACE DISK MOUNT so one file can serve several machines/workspaces without
# colliding. A warm hit reads one small JSON file and refreshes ONLY the cheap
# live stats (GlobalMemoryStatusEx + shutil.disk_usage + a sleep-free
# GetSystemTimes delta), skipping PowerShell/WMI/netsh/nvidia-smi entirely.
#
# The live half (ram_free_gb, disk_free_gb, disk_total_gb, cpu_usage_pct) is NEVER
# read back from the file, so the cache can only make startup faster — it can
# never serve stale utilization numbers.
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
HARDWARE_CACHE_FILE = _PROJECT_ROOT / ".cache" / "hardware_profile.json"
# Bumped whenever the entry shape changes; a document written by an older build
# is discarded (and rewritten) instead of being mis-read.
HARDWARE_CACHE_SCHEMA = 1

# The HardwareProfile fields static enough to snapshot. `tier_label` and
# `disk_mount` are DERIVED on the way out (from the cached tier / the resolved
# workspace), and the live stats (ram_free_gb, disk_free_gb, disk_total_gb,
# cpu_usage_pct) are re-measured on every call.
_STATIC_FIELDS: tuple[str, ...] = (
    "gpu_name",
    "vram_total_gb",
    "vram_free_gb",
    "ram_total_gb",
    "ram_type",
    "cpu_name",
    "cpu_cores",
    "disk_model",
    "disk_friendly_name",
    "net_label",
    "net_sub",
    "net_tooltip",
    "tier",
    "default_max_tokens",
    "thinking_max_tokens",
    "slider_max_tokens",
)

# tier -> (tier_label, default_max_tokens, thinking_max_tokens, slider_max_tokens).
# These are EXACTLY the thresholds of the inline if/elif ladder the pre-cache
# `detect_hardware()` used, so a cached profile and a freshly probed one can
# never disagree about the tier or the token budgets.
_TIER_BUDGETS: dict[str, tuple[str, int, int, int]] = {
    "high": ("High-End GPU", 512, 2048, 8192),
    "mid": ("Mid-Range GPU", 384, 1024, 4096),
    "entry": ("Entry GPU / CPU", 256, 512, 2048),
}

# `nvidia-smi --query-gpu` is a ~0.1 s out-of-process query that needs NO Python
# ML import, while `import torch` costs ~2.4 s. The timeout is deliberately
# short: a wedged driver must fall through to the torch ladder instead of
# stalling the boot.
_NVIDIA_SMI_TIMEOUT_S = 1.5

# The combined cold-cache Windows probe folds the RAM (SMBIOSMemoryType) and disk
# (Get-Partition -> Get-Disk -> Get-PhysicalDisk) WMI queries into ONE PowerShell
# invocation: measured 3.7 s on an RTX 5090 host, of which ~0.6 s is bare
# PowerShell startup and ~0.8 s is WMI init that BOTH queries pay separately
# today. It runs only on a COLD cache (once per machine/workspace), so it earns
# a generous timeout — a warm start never reaches it.
_WINDOWS_PROBE_TIMEOUT_S = 6.0

# Shortest window (seconds) the sleep-free CPU sampler will measure over. Below
# it the two GetSystemTimes snapshots sit too close together for a meaningful
# ratio, so the sampler declines and the caller falls back to the two-shot
# `_detect_cpu_usage_pct()`.
_CPU_MIN_SAMPLE_WINDOW_S = 0.02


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


# --- macOS zero-subprocess RAM / CPU probes (2026-12-23 macos-latest CI fix) ----------------
# A warm-cache hit must spawn ZERO subprocesses on EVERY platform. Windows resolves
# the live half through GlobalMemoryStatusEx / GetSystemTimes and Linux through
# /proc/* — both pure libc/syscall paths. macOS used to shell out on EVERY warm
# hit: `sysctl -n hw.memsize` twice (cache validation + live refresh) and
# `top -l 2 -n 0` once (~1 s per spawn) — the three recorded subprocesses the
# macos-latest warm-cache tripwire tests caught. All three measurements now have
# a libc-level fast path; the old subprocess calls survive ONLY as last-resort
# fallbacks for hosts where the fast path is unavailable:
#
#   total RAM : os.sysconf(SC_PHYS_PAGES*SC_PAGE_SIZE) -> sysctlbyname("hw.memsize") -> `sysctl`
#   free RAM  : Mach host_statistics64(HOST_VM_INFO64)  -> os.sysconf(SC_AVPHYS_PAGES) -> `vm_stat`
#   CPU %     : Mach host_statistics(HOST_CPU_LOAD_INFO) two-shot                   -> `top`
#
# The Mach structs mirror XNU's osfmk/mach/{vm_statistics,host_info}.h field for
# field (verified: sizeof(vm_statistics64) == 160 bytes == 40 natural_t, the
# kernel's HOST_VM_INFO64_COUNT; host_cpu_load_info == natural_t cpu_ticks[4]).
# Explicit argtypes/restype are MANDATORY for the 64-bit Mach ABI — the same
# discipline the Win32 block above documents for kernel32.

_MACOS_LIBC = None  # libSystem handle, loaded lazily; False marks a failed load
_MACOS_HOST = None  # cached mach_host_self() handle (int)

_HOST_CPU_LOAD_INFO = 3  # mach/host_info.h: host_statistics()  flavor — CPU tick stats
_HOST_VM_INFO64 = 4  # mach/host_info.h: host_statistics64() flavor — 64-bit VM stats


class _VMStatistics64(ctypes.LittleEndianStructure):
    """ctypes mirror of XNU's ``struct vm_statistics64`` (160 bytes / 40 natural_t).

    Only ``free_count`` / ``inactive_count`` / ``speculative_count`` feed the
    available-RAM math, but the FULL layout is declared so ctypes marshals the
    kernel's struct byte-for-byte — a wrong offset would silently read garbage.
    """

    _fields_ = [
        ("free_count", ctypes.c_uint32),  # natural_t @ 0
        ("active_count", ctypes.c_uint32),  # @ 4
        ("inactive_count", ctypes.c_uint32),  # @ 8
        ("wire_count", ctypes.c_uint32),  # @ 12
        ("zero_fill_count", ctypes.c_uint64),  # @ 16
        ("reactivations", ctypes.c_uint64),
        ("pageins", ctypes.c_uint64),
        ("pageouts", ctypes.c_uint64),
        ("faults", ctypes.c_uint64),
        ("cow_faults", ctypes.c_uint64),
        ("lookups", ctypes.c_uint64),
        ("hits", ctypes.c_uint64),
        ("purges", ctypes.c_uint64),  # @ 80
        ("purgeable_count", ctypes.c_uint32),  # @ 88
        ("speculative_count", ctypes.c_uint32),  # @ 92
        ("decompressions", ctypes.c_uint64),  # @ 96
        ("compressions", ctypes.c_uint64),
        ("swapins", ctypes.c_uint64),
        ("swapouts", ctypes.c_uint64),  # @ 120
        ("compressor_page_count", ctypes.c_uint32),  # @ 128
        ("throttled_count", ctypes.c_uint32),  # @ 132
        ("external_page_count", ctypes.c_uint32),  # @ 136
        ("internal_page_count", ctypes.c_uint32),  # @ 140
        ("total_uncompressed_pages_in_compressor", ctypes.c_uint64),  # @ 144
        ("swapped_count", ctypes.c_uint64),  # @ 152
    ]


# natural_t units the kernel expects for HOST_VM_INFO64 (== HOST_VM_INFO64_COUNT).
_VM_INFO64_COUNT = ctypes.sizeof(_VMStatistics64) // 4


def _macos_libc():
    """libSystem handle with the Mach/sysctl prototypes declared, or ``None``.

    Lazy + cached (``False`` marks a failed load, so a non-macOS host — or a
    mocked-Darwin test running on one — never retries the dlopen per call).
    """
    global _MACOS_LIBC
    if _MACOS_LIBC is not None:
        return _MACOS_LIBC if _MACOS_LIBC is not False else None
    for soname in ("libSystem.B.dylib", "libSystem.dylib"):
        try:
            libc = ctypes.CDLL(soname)
            libc.mach_host_self.restype = ctypes.c_int  # mach_host_t is int
            libc.host_statistics.argtypes = [
                ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint),
            ]
            libc.host_statistics.restype = ctypes.c_int  # kern_return_t
            libc.host_statistics64.argtypes = libc.host_statistics.argtypes
            libc.host_statistics64.restype = ctypes.c_int
            libc.sysctlbyname.argtypes = [
                ctypes.c_char_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t),
                ctypes.c_void_p, ctypes.c_size_t,
            ]
            libc.sysctlbyname.restype = ctypes.c_int
            _MACOS_LIBC = libc
            return libc
        except (OSError, AttributeError):
            continue
    _MACOS_LIBC = False
    return None


def _macos_host_self() -> int:
    """``mach_host_self()`` (cached). Raises ``OSError`` when libSystem is absent."""
    global _MACOS_HOST
    if _MACOS_HOST is None:
        libc = _macos_libc()
        if libc is None:
            raise OSError("libSystem unavailable: no Mach host port")
        _MACOS_HOST = int(libc.mach_host_self())
    return _MACOS_HOST


def _macos_sysctl_int(name: str) -> int | None:
    """``sysctlbyname(name)`` as an int, or ``None`` when unavailable. Zero subprocesses.

    Reads into a uint64 with an 8-byte size: ``hw.memsize`` and the vm.stats
    counters are 64-bit sysctls, and a uint64 target never truncates a >2 GiB
    total the way a signed-32-bit read would (the classic 2147483648 cap).
    """
    libc = _macos_libc()
    if libc is None:
        return None
    try:
        value = ctypes.c_uint64(0)
        size = ctypes.c_size_t(ctypes.sizeof(value))
        if libc.sysctlbyname(name.encode("ascii"), ctypes.byref(value), ctypes.byref(size), None, 0) == 0:
            return int(value.value)
    except Exception:
        pass
    return None


def _macos_page_size() -> int:
    """Hardware page size in bytes; 16384 is the Apple Silicon default."""
    for name in ("SC_PAGE_SIZE", "SC_PAGESIZE"):
        try:
            value = os.sysconf(name)
        except (ValueError, OSError, AttributeError):
            continue
        if value > 0:
            return int(value)
    return 16384


def _macos_vm_page_counts() -> tuple[int, int, int] | None:
    """(free, speculative, inactive) page counts via Mach ``host_statistics64``.

    The very counters ``vm_stat`` formats — read in-process instead of spawning
    it. ``None`` when libSystem / the host port is unavailable.
    """
    libc = _macos_libc()
    if libc is None:
        return None
    try:
        stats = _VMStatistics64()
        cnt = ctypes.c_uint(_VM_INFO64_COUNT)
        rc = libc.host_statistics64(_macos_host_self(), _HOST_VM_INFO64, ctypes.byref(stats), ctypes.byref(cnt))
        if rc == 0 and cnt.value >= _VM_INFO64_COUNT:
            # free_count already includes speculative pages (XNU note), but the
            # `vm_stat` fallback below sums all three — keep the arithmetic
            # identical so the fast path and the fallback never disagree.
            return stats.free_count, stats.speculative_count, stats.inactive_count
    except Exception:
        pass
    return None


def _macos_cpu_ticks() -> tuple[int, int, int, int] | None:
    """Cumulative (user, system, idle, nice) ticks via Mach ``HOST_CPU_LOAD_INFO``.

    ``None`` when unavailable; the caller two-shots the counters ~80 ms apart
    (exactly like the Windows sampler) and keeps `top` as a last-resort fallback.
    """
    libc = _macos_libc()
    if libc is None:
        return None
    try:
        buf = (ctypes.c_uint32 * 4)()  # natural_t cpu_ticks[CPU_STATE_MAX]
        cnt = ctypes.c_uint(4)
        if libc.host_statistics(_macos_host_self(), _HOST_CPU_LOAD_INFO, buf, ctypes.byref(cnt)) == 0 and cnt.value == 4:
            return int(buf[0]), int(buf[1]), int(buf[2]), int(buf[3])
    except Exception:
        pass
    return None


def _macos_total_ram_bytes() -> int:
    """Total physical RAM in bytes — zero subprocesses whenever the host allows.

    Ladder: POSIX ``sysconf`` (pure libc) -> ``sysctlbyname("hw.memsize")``
    (pure libc) -> ``sysctl`` subprocess (legacy last resort). 0 = all failed.
    """
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page > 0:
            return int(pages) * int(page)
    except (ValueError, OSError, AttributeError):
        pass  # name absent from sysconf_names / platform without sysconf
    total = _macos_sysctl_int("hw.memsize")
    if total is not None and total > 0:
        return total
    try:
        return int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip())
    except Exception:
        return 0


def _macos_free_ram_bytes() -> int:
    """Available RAM in bytes — zero subprocesses whenever the host allows.

    Ladder: Mach ``HOST_VM_INFO64`` counters (the same free + speculative +
    inactive pages the ``vm_stat`` fallback sums) -> POSIX ``sysconf``
    available-pages -> ``vm_stat`` subprocess (legacy last resort). 0 = all failed.
    """
    counts = _macos_vm_page_counts()
    if counts is not None:
        free_pages, spec_pages, inactive_pages = counts
        return (free_pages + spec_pages + inactive_pages) * _macos_page_size()
    try:
        pages = os.sysconf("SC_AVPHYS_PAGES")
        page = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page > 0:
            return int(pages) * int(page)
    except (ValueError, OSError, AttributeError):
        pass
    try:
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
        return free_pages * page_size
    except Exception:
        return 0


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
            # Zero-subprocess ladder (see the macOS probes section above):
            # sysconf/sysctlbyname for the total, Mach host_statistics64 for
            # the free half — the `sysctl`/`vm_stat` subprocesses survive only
            # as last-resort fallbacks INSIDE the helpers, so a warm cache hit
            # on macOS spawns nothing (2026-12-23 macos-latest CI fix).
            tot_bytes = _macos_total_ram_bytes()
            if tot_bytes > 0:
                tot_gb = round(tot_bytes / (1024 ** 3), 1)
                free_gb = round(_macos_free_ram_bytes() / (1024 ** 3), 1)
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


def _query_nvidia_smi_gpu() -> tuple[str, float, float] | None:
    """Fast, torch-free GPU probe: ``(name, total_vram_gb, free_vram_gb)`` or ``None``.

    ``nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader,nounits``
    answers in ~0.1 s and needs no Python ML import, which is why it is tried
    BEFORE ``torch`` (whose ``import torch`` alone costs ~2.4 s — the single
    biggest line item in a cold ``detect_hardware()``). Returns ``None`` — the
    caller then falls back to the torch CUDA/MPS ladder — when nvidia-smi is not
    installed, times out, exits non-zero, or reports a non-NVIDIA/unreadable
    device. Every field is parsed defensively: a driver that answers ``[Not
    Supported]``/``N/A`` for one column degrades that column instead of throwing
    the whole probe away.
    """
    try:
        if shutil.which("nvidia-smi") is None:
            return None
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=_NVIDIA_SMI_TIMEOUT_S,
            creationflags=_NO_WINDOW,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        return None

    # First non-empty line = the first GPU (multi-GPU hosts report one line each;
    # the profile has always been a single-GPU shape).
    line = next((ln.strip() for ln in out.splitlines() if ln.strip()), "")
    if not line:
        return None
    parts = [p.strip() for p in line.split(",")]
    if len(parts) < 3 or not parts[0]:
        return None

    def _mib(value: str) -> float | None:
        """MiB -> GiB, or None when the driver answered N/A / [Not Supported]."""
        try:
            return float(value) / 1024.0
        except (TypeError, ValueError):
            return None

    total_gb = _mib(parts[1])
    if not total_gb or total_gb <= 0:
        return None  # no usable VRAM figure -> not a usable GPU profile
    free_gb = _mib(parts[2])
    if free_gb is None or free_gb < 0:
        free_gb = 0.0
    return parts[0], round(total_gb, 1), round(min(free_gb, total_gb), 1)


# NVMe model keywords that identify a Gen5 drive even when the PCIe link-speed
# DEVPKEY is unavailable (it answers empty on a fair number of hosts — on this
# one the disk probe used to fall all the way through to "Workspace (C:)").
_NVME_GEN5_KEYWORDS = ("T700", "T705", "T710", "9100 PRO", "MP700", "SN8100", "SM2508", "E26")


def _classify_disk(bus: str, media: str, raw_name: str, spd: str, disk_mount: str) -> tuple[str, str]:
    """Map raw WMI bus/media/model/link-speed fields to ``(bus_generation, friendly_name)``.

    Split out of the Windows branch of :func:`_detect_disk_info` VERBATIM so that
    the standalone detector and the single combined cold-cache probe
    (:func:`_probe_windows_static`) classify a disk through ONE code path and can
    never drift apart.
    """
    bus_up = (bus or "").upper()
    media_up = (media or "").upper()
    name_up = (raw_name or "").upper()

    m = re.search(r"CT\d+(T\d+|P\d+|BX\d+|MX\d+)SSD\d*", raw_name or "", re.IGNORECASE)
    friendly = f"Crucial {m.group(1).upper()}" if m else (" ".join((raw_name or "").split()) or f"Workspace ({disk_mount})")

    if "NVME" in bus_up or "NVME" in name_up:
        if spd == "5" or any(k in name_up for k in _NVME_GEN5_KEYWORDS):
            return "NVMe Gen5", friendly
        if spd == "4":
            return "NVMe Gen4", friendly
        if spd == "3":
            return "NVMe Gen3", friendly
        return "NVMe SSD", friendly
    if "SATA" in bus_up or "RAID" in bus_up:
        return ("HDD" if "HDD" in media_up else "SATA SSD"), friendly
    if "USB" in bus_up:
        return "USB Drive", friendly
    return f"Workspace ({disk_mount})", friendly


# One PowerShell invocation for BOTH cold-cache WMI probes. ``__DRIVE__`` is
# substituted with the single-letter workspace drive (the caller validates it).
# Output is one pipe-delimited line: <SMBIOSMemoryType>|<BusType>|<MediaType>|<FriendlyName>|<LinkSpeed>
# — the same field order ``_detect_disk_info`` already parsed, prefixed by the RAM
# generation code ``_detect_ram_type`` asked for separately.
_WINDOWS_STATIC_PROBE = (
    "$ErrorActionPreference = 'SilentlyContinue'; "
    "$m = (Get-CimInstance Win32_PhysicalMemory | Select-Object -First 1 -ExpandProperty SMBIOSMemoryType); "
    "$d = Get-Partition -DriveLetter '__DRIVE__' | Get-Disk | Select-Object -First 1; "
    "$phys = Get-PhysicalDisk | Where-Object { $_.DeviceId -eq $d.Number } | Select-Object -First 1; "
    "$spd = (Get-PnpDeviceProperty -InstanceId $d.InstanceId -KeyName 'DEVPKEY_Device_BusRelations','{83da6326-97a6-4088-9453-a1923f573b29} 10' -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty Data); "
    "Write-Output (\"{0}|{1}|{2}|{3}|{4}\" -f $m, $phys.BusType, $phys.MediaType, $d.FriendlyName, $spd)"
)


def _probe_windows_static(drive_letter: str) -> tuple[str, str, str]:
    """ONE PowerShell invocation -> ``(ram_type, disk_bus_generation, disk_friendly_name)``.

    Cold-cache only (see ``_WINDOWS_PROBE_TIMEOUT_S``). Two separate PowerShell
    processes used to pay PowerShell startup + WMI initialization twice; folding
    ``SMBIOSMemoryType`` and ``Get-Partition`` into one script halves that.
    Any field the probe could not resolve comes back EMPTY so the caller can
    fall back to the standalone detector for that field alone — a partial answer
    (e.g. RAM resolved, disk WMI unavailable) still saves a process spawn.
    """
    script = _WINDOWS_STATIC_PROBE.replace("__DRIVE__", drive_letter)
    try:
        out = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command", script],
            text=True,
            timeout=_WINDOWS_PROBE_TIMEOUT_S,
            creationflags=_NO_WINDOW,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "", "", ""
    if not out:
        return "", "", ""
    line = next((ln.strip() for ln in out.splitlines() if ln.strip()), "")
    parts = [p.strip() for p in line.split("|")] if line else []
    if not parts:
        return "", "", ""

    ram_type = ""
    if parts[0].isdigit():
        gen = _SMBIOS_MEM_TYPES.get(int(parts[0]))
        if gen:
            ram_type = f"{gen} Memory"

    bus = parts[1] if len(parts) > 1 else ""
    media = parts[2] if len(parts) > 2 else ""
    raw_name = parts[3] if len(parts) > 3 else ""
    spd = parts[4] if len(parts) > 4 else ""
    if not (bus or media or raw_name):
        return ram_type, "", ""
    disk_bus, disk_friendly = _classify_disk(bus, media, raw_name, spd, f"{drive_letter}:")
    return ram_type, disk_bus, disk_friendly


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
                spd = parts[3] if len(parts) > 3 else ""
                return _classify_disk(bus, media, raw_name, spd, disk_mount)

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
            # Zero-subprocess first: Mach HOST_CPU_LOAD_INFO ticks, two-shotted
            # ~80 ms apart exactly like the Windows sampler below. `top -l 2`
            # cost BOTH a ~1 s spawn and a real subprocess on every warm-cache
            # hit — it remains only as the last-resort fallback (2026-12-23).
            ticks1 = _macos_cpu_ticks()
            if ticks1 is not None:
                time.sleep(0.08)
                ticks2 = _macos_cpu_ticks()
                if ticks2 is not None:
                    idle_d = ticks2[2] - ticks1[2]
                    tot_d = sum(b - a for a, b in zip(ticks1, ticks2))
                    if tot_d > 0:
                        return round(max(0.0, min(100.0, (1.0 - idle_d / tot_d) * 100.0)), 1)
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


# --- Sleep-free CPU sampler (warm-cache path) ---------------------------------------------
# `_detect_cpu_usage_pct()` measures CPU% with TWO GetSystemTimes snapshots 80 ms
# apart, which is exactly right for a telemetry poll but costs 80 ms of dead time
# on the boot path — the one place a millisecond matters. On a warm cache hit the
# sampler below measures the SAME ratio over the window that ALREADY elapsed
# since the previous snapshot (baseline seeded at import, updated by every call),
# so it returns in microseconds. It declines (None) when there is no usable
# baseline or the window is shorter than `_CPU_MIN_SAMPLE_WINDOW_S`, and the
# caller then falls back to the well-tested two-shot sampler unchanged.
# (monotonic timestamp, idle ticks, total ticks) of the previous sample.
_PREV_CPU_SAMPLE: tuple[float, int, int] | None = None


def _read_system_times() -> tuple[int, int] | None:
    """``(idle, total)`` 100-ns ticks from ``GetSystemTimes``, or None.

    Windows-only helper shared by the sleep-free sampler. The kernel32
    prototypes are declared once at import (``_init_win32_prototypes``) with
    explicit 64-bit argtypes/restype — mandatory, see the header comment.
    """
    if sys.platform != "win32":
        return None
    _init_win32_prototypes()

    def _ft_to_int(ft: FILETIME) -> int:
        return (ft.dwHighDateTime << 32) | ft.dwLowDateTime

    try:
        with _HW_LOCK:  # RLock: telemetry poll threads race the boot path here
            idle, kern, user = FILETIME(), FILETIME(), FILETIME()
            if not ctypes.windll.kernel32.GetSystemTimes(
                ctypes.byref(idle), ctypes.byref(kern), ctypes.byref(user)
            ):
                return None
            return _ft_to_int(idle), _ft_to_int(kern) + _ft_to_int(user)
    except Exception:
        return None


def _seed_cpu_baseline() -> None:
    """Take the FIRST CPU sample at import so the boot path can measure for free.

    Costs one GetSystemTimes call (~1 µs) and buys a usable measurement window of
    however long the Streamlit boot takes between ``import core.hardware`` and
    the first ``detect_hardware()`` — typically a second or more.
    """
    global _PREV_CPU_SAMPLE
    sample = _read_system_times()
    if sample is not None:
        _PREV_CPU_SAMPLE = (time.monotonic(), sample[0], sample[1])


def _fast_cpu_usage_pct(min_window_s: float = _CPU_MIN_SAMPLE_WINDOW_S) -> float | None:
    """CPU% over the window since the previous sample, WITHOUT sleeping.

    Returns ``None`` when there is no baseline yet or the elapsed window is too
    short to be meaningful; the caller then falls back to the two-shot
    :func:`_detect_cpu_usage_pct`. The baseline is only advanced when a reading
    is actually produced (or seeded), so a burst of rapid calls widens the next
    window instead of resetting it — the same "decline rather than lie" contract
    ``psutil.cpu_percent(interval=None)`` uses.
    """
    global _PREV_CPU_SAMPLE
    sample = _read_system_times()
    if sample is None:
        return None
    now = time.monotonic()
    prev = _PREV_CPU_SAMPLE
    if prev is None:
        _PREV_CPU_SAMPLE = (now, sample[0], sample[1])
        return None
    if (now - prev[0]) < min_window_s:
        return None  # too fresh: keep the baseline so the next call measures wider
    _PREV_CPU_SAMPLE = (now, sample[0], sample[1])
    idle_delta = sample[0] - prev[1]
    total_delta = sample[1] - prev[2]
    if total_delta <= 0:
        return None
    pct = (1.0 - idle_delta / total_delta) * 100.0
    return round(max(0.0, min(100.0, pct)), 1)


# Most recent CPU% reading produced by the sampler above (or by the two-shot
# fallback), so a call that lands inside `_CPU_MIN_SAMPLE_WINDOW_S` of the
# previous one can reuse it instead of paying the two-shot sampler's 80 ms sleep.
_LAST_CPU_PCT: float | None = None

_seed_cpu_baseline()


def _live_cpu_pct() -> float:
    """CPU% for the profile path: sleep-free sampler -> last reading -> two-shot.

    :func:`_detect_cpu_usage_pct` sleeps 80 ms by design (two snapshots apart),
    which on a warm cache hit would be the single most expensive thing left in
    ``detect_hardware()``. A window that is too fresh to re-measure therefore
    reuses the previous reading; only a process that has NEVER sampled the
    counters pays the 80 ms.
    """
    global _LAST_CPU_PCT
    pct = _fast_cpu_usage_pct()
    if pct is None:
        pct = _LAST_CPU_PCT
    if pct is None:
        pct = _detect_cpu_usage_pct()
    _LAST_CPU_PCT = pct
    return pct


# --- Windows late-`import torch` DLL search-path hardening -------------------------------
# torch resolves its OWN native dependencies (libtorch_global_deps, c10, torch_cpu,
# ...) through the Windows DLL search path, which only carries ``torch/lib`` for
# as long as torch's ``__init__`` has registered it. Import torch EARLY (the old
# module-top import) and that is invisible; import it LATE — from a probe, from a
# background thread, or from a pytest session where the loader state has already
# moved on — and the resolution can fail with
#
#     FileNotFoundError: Could not find module '...\torch\lib\libtorch_global_deps.so'
#                        (or one of its dependencies)
#
# which is an ``OSError`` subclass, NOT the clean ``ImportError`` a naive
# ``except ImportError`` catches — so it used to escape into whatever called
# ``_detect_gpu()``. Registering ``site-packages/torch/lib`` with
# ``os.add_dll_directory`` BEFORE the import removes the ambiguity.
#
# ``importlib.util.find_spec("torch")`` locates the package WITHOUT executing it
# (it never runs ``torch/__init__.py`` and never populates ``sys.modules``), so
# this costs ~0 and leaves the lazy-import contract intact.
#
# The cookies returned by ``add_dll_directory`` are kept alive in a module list:
# garbage-collecting one REMOVES the directory from the search path again.
_TORCH_DLL_DIRS: list = []


def _ensure_torch_dll_path() -> None:
    """Put ``site-packages/torch/lib`` on the Windows DLL search path (idempotent).

    Safe to call unconditionally and repeatedly. No-ops on non-Windows hosts,
    when torch is not installed, when torch is ALREADY imported (its native libs
    are resolved, and ``sys.modules`` may hold a test stub without ``__spec__``),
    and swallows every loader error: a broken or partially installed CUDA wheel
    must never crash hardware detection — the caller degrades to "CPU Only".
    """
    if sys.platform != "win32" or not hasattr(os, "add_dll_directory"):
        return
    if "torch" in sys.modules:
        return  # already imported, or a test double: nothing to preload
    try:
        spec = importlib.util.find_spec("torch")
    except Exception:
        return  # ValueError/ImportError/AttributeError on a broken or partial install
    if spec is None or not getattr(spec, "origin", None):
        return  # torch not installed
    torch_lib = Path(spec.origin).resolve().parent / "lib"
    if not torch_lib.is_dir():
        return
    try:
        _TORCH_DLL_DIRS.append(os.add_dll_directory(str(torch_lib)))
    except OSError:
        pass  # sandboxed loader / already registered / unreadable directory


def _detect_gpu() -> tuple[str, float, float]:
    """Return (gpu_name, total_vram_gb, free_vram_gb).

    Detection ladder (cold-start task, 2026-12-23):

    1. :func:`_query_nvidia_smi_gpu` — ``nvidia-smi --query-gpu`` answers in
       ~0.1 s with NO Python ML import. This is the fast path on every NVIDIA
       host and the reason a cold ``detect_hardware()`` stopped paying torch's
       ~2.4 s ``import torch``.
    2. ``torch`` — imported LAZILY and ONLY when step 1 found nothing (AMD/Intel
       GPUs, Apple Silicon MPS, or a driver that ships without nvidia-smi).
       The function-local ``import`` still resolves ``torch`` from
       ``sys.modules``, so ``patch("torch.cuda....")``-style test doubles keep
       working exactly as they did when the import sat at module top — and so do
       the ``patch.dict(sys.modules, {"torch": fake})`` hermetic stubs, which
       :func:`_ensure_torch_dll_path` recognises and skips.
    """
    smi = _query_nvidia_smi_gpu()
    if smi is not None:
        return smi

    torch = None
    try:
        # Windows: torch/lib must be on the DLL search path BEFORE the import, or
        # a late import can die with a FileNotFoundError from the loader.
        _ensure_torch_dll_path()
        import torch  # lazy (cold-start task, 2026-12-23) — see module-top note
    except (ImportError, OSError) as exc:
        # A missing/mismatched CUDA wheel surfaces as FileNotFoundError/OSError
        # from the DLL load, not as ImportError — GPU probing must never crash
        # hardware detection over it.
        logger.debug("torch unavailable for GPU detection (%s); falling back.", exc)
        torch = None
    except Exception as exc:  # belt-and-braces: never let GPU probing break the boot
        logger.debug("torch GPU probe failed (%s); falling back.", exc)
        torch = None

    if torch is not None:
        try:
            if torch.cuda.is_available():
                idx = torch.cuda.current_device()
                name = torch.cuda.get_device_name(idx)
                free_b, total_b = torch.cuda.mem_get_info(idx)
                gb = 1024 ** 3
                return name, round(total_b / gb, 1), round(free_b / gb, 1)
        except Exception:
            pass

        try:
            if hasattr(torch, "backends") and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                ram_tot, ram_free = _detect_ram_gb()
                return "Apple Silicon (MPS Unified)", ram_tot, ram_free
        except Exception:
            pass

    return "CPU Only (No CUDA / MPS GPU)", 0.0, 0.0


# ---------------------------------------------------------------------------
# Persistent static-hardware cache (.cache/hardware_profile.json)
# ---------------------------------------------------------------------------
# Guards the read-modify-write of the document (the Streamlit boot thread and the
# telemetry server's `_get_static_hw()` can both reach `detect_hardware()`).
# Writes are ATOMIC (mkstemp in the same directory + os.replace), so a crash
# mid-write can never leave a half-written cache behind — the previous snapshot
# simply stays valid.
_CACHE_LOCK = threading.Lock()


def _disk_mount_of(target: Path) -> str:
    """Drive letter (Windows) / filesystem anchor (POSIX) a resolved path lives on."""
    return target.drive or str(target.anchor) or "/"


def _resolve_cache_file(cache_file: str | Path | None) -> Path:
    """Resolve the store at CALL time so tests can redirect it via monkeypatch."""
    return Path(cache_file) if cache_file is not None else HARDWARE_CACHE_FILE


# This machine's network name, resolved once. ``platform.node()`` is the canonical
# cross-platform source, but its FIRST call inside a process costs ~45 ms on
# Windows (it warms up ``platform.uname()``) — by itself more than the entire warm
# cache read. ``COMPUTERNAME`` / ``os.uname().nodename`` answer the identical
# string for free, so the slow canonical call is only a last-resort fallback.
# Hardware identity cannot change under a running process, hence the memo.
_HOSTNAME: str | None = None


def _hostname() -> str:
    """The host half of the cache key, memoized and subprocess-free."""
    global _HOSTNAME
    if _HOSTNAME is None:
        name = ""
        if sys.platform == "win32":
            name = str(os.environ.get("COMPUTERNAME") or "").strip()
        if not name:
            try:
                name = str(os.uname().nodename or "").strip()
            except (AttributeError, OSError, ValueError):
                name = ""
        if not name:
            try:
                name = str(platform.node() or "").strip()
            except Exception:
                name = ""
        _HOSTNAME = name or "localhost"
    return _HOSTNAME


def _key_for(hostname: str, mount: str) -> str:
    """Assemble a cache key from an already-resolved hostname + mount pair."""
    return f"{hostname}|{mount}"


def hardware_cache_key(workspace_path: str | Path = ".") -> str:
    """Cache key: ``<hostname>|<workspace disk mount>``.

    Keying on the HOSTNAME + MOUNT (rather than using one flat object) means a
    single ``hardware_profile.json`` can be shared by several machines and
    several workspaces without anyone reading a stranger's snapshot — and a
    profile copied between hosts re-probes instead of serving a wrong GPU model.
    """
    target = Path(workspace_path).resolve()
    return _key_for(_hostname(), _disk_mount_of(target))


def _read_cache_document(path: Path) -> dict:
    """Load the cache document; a missing OR corrupt file degrades to ``{}``."""
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}
    except OSError as exc:
        logger.debug("Hardware cache %s unreadable (%s); re-probing.", path, exc)
        return {}
    try:
        doc = json.loads(raw)
    except ValueError as exc:
        logger.warning("Corrupt hardware cache %s (%s); re-probing and rewriting.", path, exc)
        return {}
    return doc if isinstance(doc, dict) else {}


def _write_cache_document(doc: dict, path: Path) -> bool:
    """Atomically persist the cache document; failures degrade to a warning."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(json.dumps(doc, ensure_ascii=False, indent=2))
            os.replace(tmp_path, path)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise
        return True
    except OSError as exc:
        logger.warning("Could not write hardware cache %s: %s", path, exc)
        return False


def _cache_entries(doc: dict) -> dict:
    """The ``entries`` mapping of a document ({} when absent or malformed)."""
    entries = doc.get("entries")
    return entries if isinstance(entries, dict) else {}


def _store_cache_entry(key: str, entry: dict, path: Path) -> bool:
    """Merge ONE host+mount entry into the document, preserving every other one."""
    with _CACHE_LOCK:
        doc = _read_cache_document(path)
        if doc.get("schema") != HARDWARE_CACHE_SCHEMA or not isinstance(doc.get("entries"), dict):
            doc = {"schema": HARDWARE_CACHE_SCHEMA, "entries": {}}
        doc["entries"][key] = entry
        doc["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        return _write_cache_document(doc, path)


def load_hardware_cache(cache_file: str | Path | None = None) -> dict:
    """Return the whole ``.cache/hardware_profile.json`` document (``{}`` if none)."""
    return _read_cache_document(_resolve_cache_file(cache_file))


def save_hardware_cache(doc: dict, cache_file: str | Path | None = None) -> bool:
    """Atomically replace the whole cache document."""
    if not isinstance(doc, dict):
        raise TypeError(f"hardware cache document must be a dict, got {type(doc).__name__}")
    with _CACHE_LOCK:
        return _write_cache_document(doc, _resolve_cache_file(cache_file))


def get_cached_hardware_entry(workspace_path: str | Path = ".", cache_file: str | Path | None = None) -> dict | None:
    """The raw snapshot entry for this host+mount (``None`` when absent/corrupt).

    Unvalidated on purpose: :func:`detect_hardware` applies the cheap
    self-checks itself. Exposed for tests and for "what is actually cached?"
    debugging.
    """
    doc = _read_cache_document(_resolve_cache_file(cache_file))
    if not doc or doc.get("schema") != HARDWARE_CACHE_SCHEMA:
        return None
    entry = _cache_entries(doc).get(hardware_cache_key(workspace_path))
    return entry if isinstance(entry, dict) else None


def _static_fields_from_profile(profile: HardwareProfile) -> dict:
    """Extract the snapshot-able fields of a profile (see ``_STATIC_FIELDS``)."""
    return {name: getattr(profile, name) for name in _STATIC_FIELDS}


def _with_cache_identity(static: dict, target: Path, mount: str) -> dict:
    """Add the bookkeeping fields (host/mount/workspace/captured_at) to a snapshot."""
    entry = dict(static)
    entry.update({
        "host": _hostname(),
        "mount": mount,
        "workspace": str(target),
        "captured_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    })
    return entry


def set_cached_hardware_entry(profile: HardwareProfile, workspace_path: str | Path = ".", cache_file: str | Path | None = None) -> None:
    """Snapshot a profile's static fields under the host+mount key."""
    target = Path(workspace_path).resolve()
    mount = _disk_mount_of(target)
    entry = _with_cache_identity(_static_fields_from_profile(profile), target, mount)
    _store_cache_entry(hardware_cache_key(target), entry, _resolve_cache_file(cache_file))


def invalidate_hardware_cache(workspace_path: str | Path = ".", cache_file: str | Path | None = None) -> bool:
    """Drop ONE host+mount entry; ``True`` when something was actually removed."""
    path = _resolve_cache_file(cache_file)
    with _CACHE_LOCK:
        doc = _read_cache_document(path)
        entries = _cache_entries(doc)
        key = hardware_cache_key(workspace_path)
        if key not in entries:
            return False
        entries.pop(key, None)
        doc["entries"] = entries
        return _write_cache_document(doc, path)


def _tier_for_vram(vram_total_gb: float) -> str:
    """Map total VRAM to a tier — the pre-cache thresholds, unchanged."""
    if vram_total_gb >= 16.0:
        return "high"
    if vram_total_gb >= 8.0:
        return "mid"
    return "entry"


def _budgets_for_tier(tier: str) -> tuple[str, int, int, int]:
    """``(tier_label, default_max_tokens, thinking_max_tokens, slider_max_tokens)``."""
    return _TIER_BUDGETS.get(tier) or _TIER_BUDGETS["entry"]


def _validated_cache_entry(path: Path, mount: str) -> dict | None:
    """Return the cached static snapshot for this host+mount, or ``None``.

    ``None`` means "probe for real": no file, a foreign/old schema, a partial
    entry, or a CHEAP self-validation failure. The validation only uses facts
    that cost nothing to read (``GlobalMemoryStatusEx`` + ``os.cpu_count()``),
    so a machine that gained RAM or cores re-probes instead of serving a
    snapshot that no longer describes it.
    """
    doc = _read_cache_document(path)
    if not doc or doc.get("schema") != HARDWARE_CACHE_SCHEMA:
        return None
    entry = _cache_entries(doc).get(_key_for(_hostname(), mount))
    if not isinstance(entry, dict):
        return None
    if any(name not in entry for name in _STATIC_FIELDS):
        return None  # partial / foreign entry -> re-probe rather than guess

    ram_total, _ = _detect_ram_gb()
    if ram_total > 0:  # 0.0 = the API hiccuped; don't punish a good snapshot for it
        try:
            cached_ram = float(entry.get("ram_total_gb") or 0.0)
        except (TypeError, ValueError):
            return None
        if abs(cached_ram - ram_total) > 0.05:
            return None  # RAM changed since the snapshot -> re-probe
    try:
        cached_cores = int(entry.get("cpu_cores") or 0)
    except (TypeError, ValueError):
        return None
    if cached_cores != (os.cpu_count() or 1):
        return None  # CPU/topology changed -> re-probe
    return entry


def _probe_static(target: Path, mount: str) -> dict:
    """The expensive half of :func:`detect_hardware` — every subprocess-bound probe.

    Runs on a COLD cache only (once per machine/workspace). On Windows the RAM
    (``SMBIOSMemoryType``) and disk (``Get-Partition``) WMI queries are folded
    into ONE PowerShell invocation; any field that probe could not resolve falls
    back to its standalone detector, so a partial answer still saves a spawn.
    """
    drive = mount.rstrip(":\\/").strip()
    ram_type = ""
    disk_model = ""
    disk_friendly_name = ""
    if "windows" in platform.system().lower() and len(drive) == 1 and drive.isalpha():
        ram_type, disk_model, disk_friendly_name = _probe_windows_static(drive)
    if not ram_type:
        ram_type = _detect_ram_type()
    if not disk_model:
        disk_model, disk_friendly_name = _detect_disk_info(mount)

    net_label, net_sub, net_tooltip = _detect_network_info()
    gpu_name, vram_total_gb, vram_free_gb = _detect_gpu()
    ram_total_gb, _ram_free_gb = _detect_ram_gb()

    tier = _tier_for_vram(vram_total_gb)
    _tier_label, default_tok, think_tok, max_slider = _budgets_for_tier(tier)
    return {
        "gpu_name": gpu_name,
        "vram_total_gb": vram_total_gb,
        "vram_free_gb": vram_free_gb,
        "ram_total_gb": ram_total_gb,
        "ram_type": ram_type,
        "cpu_name": _detect_cpu_name(),
        "cpu_cores": os.cpu_count() or 1,
        "disk_model": disk_model,
        "disk_friendly_name": disk_friendly_name or f"Workspace ({mount})",
        "net_label": net_label,
        "net_sub": net_sub,
        "net_tooltip": net_tooltip,
        "tier": tier,
        "default_max_tokens": default_tok,
        "thinking_max_tokens": think_tok,
        "slider_max_tokens": max_slider,
    }


def _assemble_profile(static: dict, target: Path, mount: str) -> HardwareProfile:
    """Merge a static snapshot with the CHEAP live stats and build the profile.

    The live refresh is three primitives and nothing else —
    ``GlobalMemoryStatusEx``, ``shutil.disk_usage`` and the sleep-free
    ``GetSystemTimes`` sampler (falling back to the two-shot one when the window
    is too fresh to measure). No subprocess, no WMI, no PowerShell, no torch.

    The tier and the token budgets are DERIVED from the snapshot's
    ``vram_total_gb`` through the same thresholds the probes use, so a cached
    profile and a freshly probed one can never disagree.
    """
    ram_total_gb, ram_free_gb = _detect_ram_gb()
    if ram_total_gb <= 0:
        # GlobalMemoryStatusEx hiccup: keep the snapshotted total instead of
        # reporting a 0 GB machine.
        try:
            ram_total_gb = float(static.get("ram_total_gb") or 0.0)
        except (TypeError, ValueError):
            ram_total_gb = 0.0
        ram_free_gb = min(ram_free_gb, ram_total_gb) if ram_free_gb else 0.0

    disk = shutil.disk_usage(target)
    gb = 1024 ** 3
    disk_total_gb = round(disk.total / gb, 1)
    disk_free_gb = round(disk.free / gb, 1)

    cpu_usage_pct = _live_cpu_pct()

    def _num(name: str, cast) -> float | int:
        try:
            return cast(static.get(name))
        except (TypeError, ValueError):
            return cast(0)

    vram_total_gb = float(_num("vram_total_gb", float))
    tier = _tier_for_vram(vram_total_gb)
    tier_label, default_tok, think_tok, max_slider = _budgets_for_tier(tier)

    return HardwareProfile(
        tier=tier,
        tier_label=tier_label,
        gpu_name=str(static.get("gpu_name") or ""),
        vram_total_gb=vram_total_gb,
        vram_free_gb=float(_num("vram_free_gb", float)),
        ram_total_gb=ram_total_gb,
        ram_free_gb=ram_free_gb,
        ram_type=str(static.get("ram_type") or ""),
        cpu_name=str(static.get("cpu_name") or ""),
        cpu_cores=int(_num("cpu_cores", int)),
        cpu_usage_pct=cpu_usage_pct,
        disk_mount=mount,
        disk_model=str(static.get("disk_model") or ""),
        disk_friendly_name=str(static.get("disk_friendly_name") or ""),
        disk_total_gb=disk_total_gb,
        disk_free_gb=disk_free_gb,
        net_label=str(static.get("net_label") or ""),
        net_sub=str(static.get("net_sub") or ""),
        net_tooltip=str(static.get("net_tooltip") or ""),
        default_max_tokens=int(_num("default_max_tokens", int)),
        thinking_max_tokens=int(_num("thinking_max_tokens", int)),
        slider_max_tokens=int(_num("slider_max_tokens", int)),
    )


def detect_hardware(
    workspace_path: str | Path = ".",
    *,
    use_cache: bool = True,
    cache_file: str | Path | None = None,
) -> HardwareProfile:
    """Inspect system GPU, RAM, CPU, workspace disk, and active network type.

    Cold-start contract (2026-12-23): the STATIC half of the profile is served
    from ``.cache/hardware_profile.json`` — keyed by hostname + workspace mount —
    and only the cheap live stats are re-measured, so a warm start performs ZERO
    subprocesses (no PowerShell, no WMI, no netsh, no nvidia-smi) and never
    imports torch. The first call on a machine/workspace pays the full probe once
    and writes the snapshot.

    ``use_cache=False`` (or :func:`refresh_hardware_cache`) forces a re-probe and
    rewrites the snapshot; :func:`invalidate_hardware_cache` just drops it.
    """
    target = Path(workspace_path).resolve()
    mount = _disk_mount_of(target)
    path = _resolve_cache_file(cache_file)

    if use_cache:
        cached = _validated_cache_entry(path, mount)
        if cached is not None:
            return _assemble_profile(cached, target, mount)

    static = _probe_static(target, mount)
    _store_cache_entry(hardware_cache_key(target), _with_cache_identity(static, target, mount), path)
    return _assemble_profile(static, target, mount)


def refresh_hardware_cache(workspace_path: str | Path = ".", *, cache_file: str | Path | None = None) -> HardwareProfile:
    """Re-probe the host, OVERWRITE the snapshot, and return the fresh profile."""
    return detect_hardware(workspace_path, use_cache=False, cache_file=cache_file)


def recommended_context_size(max_tokens: int, hw: HardwareProfile) -> int:
    """Compute a safe llama.cpp context window (-c) based on max_tokens and hardware tier."""
    cap = 16384 if hw.tier == "high" else (8192 if hw.tier == "mid" else 4096)
    base = 4096 if hw.tier == "high" else 2048
    needed = max(base, int(max_tokens) * 2)
    return min(cap, needed)
