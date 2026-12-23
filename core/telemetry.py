from __future__ import annotations

import ctypes
import json
import logging
import platform
import shutil
import subprocess
import sys
import threading
import time
from ctypes import wintypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from core.hardware import HardwareProfile, _HW_LOCK, _detect_cpu_usage_pct, _detect_ram_gb, detect_hardware

logger = logging.getLogger(__name__)

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
_SERVER_LOCK = threading.Lock()
_NET_LOCK = threading.Lock()  # _PREV_NET, birden fazla HTTP handler thread'inden erisilebilir
_TELEMETRY_URL: str | None = None
_STATIC_HW: HardwareProfile | None = None
_PREV_NET: tuple[float, int, int] | None = None

if sys.platform == "win32":
    # Fix (2026-12-23): explicit 64-bit signatures for iphlpapi.GetIfTable —
    # the same Win64 pointer-truncation class as the kernel32.GetSystemTimes
    # access violation fixed in core.hardware. Untyped byref()/BOOL args
    # corrupt under the x64 ABI and can raise 0xC0000005 from telemetry poll
    # threads. windll caches function objects, so configuring here applies to
    # every later ctypes.windll.iphlpapi.GetIfTable(...) call in
    # _detect_net_bytes.
    try:
        _get_if_table = ctypes.windll.iphlpapi.GetIfTable
        _get_if_table.argtypes = [ctypes.c_void_p, ctypes.POINTER(wintypes.ULONG), wintypes.BOOL]
        _get_if_table.restype = wintypes.DWORD
    except OSError:  # pragma: no cover — iphlpapi is a core Windows system DLL
        _get_if_table = None


def _get_static_hw(workspace: str | Path = ".") -> HardwareProfile:
    global _STATIC_HW
    if _STATIC_HW is None:
        _STATIC_HW = detect_hardware(workspace)
    return _STATIC_HW


def _query_nvidia_smi() -> tuple[float, float, int] | None:
    """Fast GPU memory and utilization query via nvidia-smi."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=1.0,
            creationflags=_NO_WINDOW,
        ).strip()
        if not out:
            return None
        parts = [x.strip() for x in out.splitlines()[0].split(",")[:3]]
        used_mib, total_mib = float(parts[0]), float(parts[1])
        gpu_util = int(round(float(parts[2]))) if len(parts) >= 3 and parts[2].replace(".", "").isdigit() else 0
        return round(used_mib / 1024.0, 2), round(total_mib / 1024.0, 2), gpu_util
    except Exception:
        return None


def _detect_net_bytes() -> tuple[int, int]:
    """Return physical (rx_bytes, tx_bytes) across Windows, Linux, and macOS."""
    sys_name = platform.system().lower()
    try:
        if "windows" in sys_name:
            class _MIB_IFROW(ctypes.Structure):
                _fields_ = [
                    ("wszName", wintypes.WCHAR * 256),
                    ("dwIndex", wintypes.DWORD),
                    ("dwType", wintypes.DWORD),
                    ("dwMtu", wintypes.DWORD),
                    ("dwSpeed", wintypes.DWORD),
                    ("dwPhysAddrLen", wintypes.DWORD),
                    ("bPhysAddr", ctypes.c_ubyte * 8),
                    ("dwAdminStatus", wintypes.DWORD),
                    ("dwOperStatus", wintypes.DWORD),
                    ("dwLastChange", wintypes.DWORD),
                    ("dwInOctets", wintypes.DWORD),
                    ("dwInUcastPkts", wintypes.DWORD),
                    ("dwInNUcastPkts", wintypes.DWORD),
                    ("dwInDiscards", wintypes.DWORD),
                    ("dwInErrors", wintypes.DWORD),
                    ("dwInUnknownProtos", wintypes.DWORD),
                    ("dwOutOctets", wintypes.DWORD),
                    ("dwOutUcastPkts", wintypes.DWORD),
                    ("dwOutNUcastPkts", wintypes.DWORD),
                    ("dwOutDiscards", wintypes.DWORD),
                    ("dwOutErrors", wintypes.DWORD),
                    ("dwOutQLen", wintypes.DWORD),
                    ("dwDescrLen", wintypes.DWORD),
                    ("bDescr", ctypes.c_char * 256),
                ]

            iphlpapi = ctypes.windll.iphlpapi
            size = wintypes.ULONG(0)
            iphlpapi.GetIfTable(None, ctypes.byref(size), False)
            buf = ctypes.create_string_buffer(size.value)
            if iphlpapi.GetIfTable(buf, ctypes.byref(size), False) == 0:
                num_entries = ctypes.cast(buf, ctypes.POINTER(wintypes.DWORD)).contents.value
                offset = ctypes.sizeof(wintypes.DWORD)
                row_size = ctypes.sizeof(_MIB_IFROW)
                rx_tot, tx_tot = 0, 0
                for i in range(num_entries):
                    row = _MIB_IFROW.from_buffer_copy(buf, offset + i * row_size)
                    if row.dwType in (6, 71) and row.dwOperStatus == 5:
                        descr = bytes(row.bDescr[: row.dwDescrLen]).decode("mbcs", errors="ignore").lower()
                        if not any(
                            v in descr
                            for v in ("virtual", "hyper-v", "vmware", "virtualbox", "wsl", "loopback", "bluetooth", "wan miniport", "qos", "filter")
                        ):
                            rx_tot += int(row.dwInOctets)
                            tx_tot += int(row.dwOutOctets)
                if rx_tot > 0 or tx_tot > 0:
                    return rx_tot, tx_tot

        elif "linux" in sys_name and Path("/proc/net/dev").exists():
            rx_tot, tx_tot = 0, 0
            for line in Path("/proc/net/dev").read_text(encoding="utf-8").splitlines()[2:]:
                if ":" not in line:
                    continue
                iface, data = line.split(":", 1)
                if iface.strip() == "lo":
                    continue
                cols = data.split()
                if len(cols) >= 9:
                    rx_tot += int(cols[0])
                    tx_tot += int(cols[8])
            return rx_tot, tx_tot

        elif "darwin" in sys_name:
            out = subprocess.check_output(["netstat", "-ibn"], text=True, timeout=1.5)
            seen: set[str] = set()
            rx_tot, tx_tot = 0, 0
            for line in out.splitlines()[1:]:
                cols = line.split()
                if len(cols) >= 10 and cols[0].startswith(("en", "utun")) and "<Link#" in cols[2]:
                    iface = cols[0]
                    if iface in seen:
                        continue
                    seen.add(iface)
                    if cols[6].isdigit() and cols[9].isdigit():
                        rx_tot += int(cols[6])
                        tx_tot += int(cols[9])
            return rx_tot, tx_tot
    except Exception:
        pass
    return 0, 0


def _fmt_net_rate(bytes_per_sec: float) -> str:
    if bytes_per_sec >= 1024 * 1024:
        return f"{bytes_per_sec / (1024 * 1024):.1f} MB/s"
    if bytes_per_sec >= 1024:
        return f"{bytes_per_sec / 1024:.1f} KB/s"
    return f"{int(round(max(0.0, bytes_per_sec)))} B/s"


def collect_live_metrics(workspace: str | Path = ".") -> dict:
    """Fast cross-platform live telemetry reader.

    Serialized by ``core.hardware._HW_LOCK`` (an RLock, so the nested
    acquisition inside ``_detect_cpu_usage_pct`` is safe). Fix (2026-12-23):
    the endpoint is a ``ThreadingHTTPServer`` — one thread per HTTP poll — and
    concurrent polls used to race hardware sampling with the Streamlit rerun
    thread (faulthandler trace: do_GET -> collect_live_metrics ->
    _detect_cpu_usage_pct -> Windows 0xC0000005 access violation).
    """
    with _HW_LOCK:
        return _collect_live_metrics_impl(workspace)


def _collect_live_metrics_impl(workspace: str | Path = ".") -> dict:
    """Unlocked body of :func:`collect_live_metrics`; caller holds ``_HW_LOCK``."""
    global _PREV_NET

    hw = _get_static_hw(workspace)
    smi = _query_nvidia_smi()

    ram_tot, ram_free = _detect_ram_gb()
    ram_used = max(0.0, ram_tot - ram_free)
    ram_pct = min(100.0, (ram_used / max(ram_tot, 0.1)) * 100.0)

    if smi is not None:
        vram_used, vram_tot, gpu_util = smi
        vram_pct = min(100.0, (vram_used / max(vram_tot, 0.1)) * 100.0) if vram_tot > 0 else 0.0
        gpu_util_str = f"{gpu_util}%"
    elif "apple silicon" in hw.gpu_name.lower():
        vram_pct = ram_pct
        gpu_util_str = f"{int(round(ram_pct))}%"
    elif hw.vram_total_gb > 0:
        vram_tot = hw.vram_total_gb
        vram_used = max(0.0, hw.vram_total_gb - hw.vram_free_gb)
        vram_pct = min(100.0, (vram_used / max(vram_tot, 0.1)) * 100.0)
        gpu_util_str = "0%"
    else:
        vram_pct = 0.0
        gpu_util_str = "0%"

    cpu_pct = min(100.0, max(0.0, _detect_cpu_usage_pct()))

    disk = shutil.disk_usage(Path(workspace).resolve())
    gb = 1024 ** 3
    disk_tot = disk.total / gb
    disk_free = disk.free / gb
    disk_used = max(0.0, disk_tot - disk_free)
    disk_pct = min(100.0, (disk_used / max(disk_tot, 0.1)) * 100.0)
    disk_free_str = f"{disk_free / 1024.0:.2f} TB Free" if disk_free >= 1024.0 else f"{int(round(disk_free))} GB Free"

    now = time.monotonic()
    rx_now, tx_now = _detect_net_bytes()
    # fix: prev okuma + yeni prev yazma tek kilit altinda (es zamanli /metrics istekleri)
    with _NET_LOCK:
        prev_net = _PREV_NET
        if rx_now > 0 or tx_now > 0:
            _PREV_NET = (now, rx_now, tx_now)
    if prev_net is not None and (rx_now > 0 or tx_now > 0):
        prev_t, prev_rx, prev_tx = prev_net
        dt = max(now - prev_t, 0.1)
        rx_diff = rx_now - prev_rx if rx_now >= prev_rx else 0
        tx_diff = tx_now - prev_tx if tx_now >= prev_tx else 0
        rx_rate = rx_diff / dt
        tx_rate = tx_diff / dt
    else:
        rx_rate, tx_rate = 0.0, 0.0

    return {
        # NOT: "gpu_pct" = VRAM doluluk yuzdesi (bar dolgusu); isim eski, GPU
        # islemci kullanimi DEGIL. VRAM karti etiketi icin "vram_pct_str" kullanilir;
        # "gpu_util_str" (GPU islemci kullanimi) UI'da artik gosterilmiyor.
        "gpu_util_str": gpu_util_str,
        "gpu_pct": round(vram_pct, 1),
        "vram_pct_str": f"{int(round(vram_pct))}%",
        "ram_pct_str": f"{int(round(ram_pct))}%",
        "ram_pct": round(ram_pct, 1),
        "cpu_pct_str": f"{int(round(cpu_pct))}%",
        "cpu_pct": round(cpu_pct, 1),
        "disk_val": disk_free_str,
        "disk_pct_str": f"{int(round(disk_pct))}%",
        "disk_pct": round(disk_pct, 1),
        "net_in": _fmt_net_rate(rx_rate),
        "net_out": _fmt_net_rate(tx_rate),
    }


def ensure_telemetry_server(workspace: str | Path = ".") -> str:
    """Start a lightweight background HTTP endpoint once and return its URL."""
    global _TELEMETRY_URL
    with _SERVER_LOCK:
        if _TELEMETRY_URL is not None:
            return _TELEMETRY_URL

        ws_path = str(Path(workspace).resolve())
        _get_static_hw(ws_path)

        class _Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                if self.path.startswith("/metrics"):
                    try:
                        payload = json.dumps(collect_live_metrics(ws_path)).encode("utf-8")
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        # Phase-3 hardening (2026-12-22): no CORS header — the
                        # banner runs in a SAME-ORIGIN iframe on 127.0.0.1 and
                        # fetch() with default credentials needs no wildcard
                        # grant; dropping it keeps the endpoint strictly local.
                        self.send_header("Cache-Control", "no-store")
                        self.end_headers()
                        self.wfile.write(payload)
                    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                        pass
                else:
                    try:
                        self.send_response(404)
                        self.end_headers()
                    except OSError:
                        pass

            def log_message(self, format: str, *args) -> None:
                return

        # Phase-3 hardening (2026-12-22): bind the server DIRECTLY on port 0 and
        # read the OS-assigned port back from ``srv.server_address[1]``. The old
        # probe-then-rebind dance (bind a throwaway socket, read its port, close
        # it, rebind the SAME port) had a TOCTOU race — another process could
        # claim the port in between, or the rebind itself could fail. A failed
        # bind (OSError: port range exhausted, permission, ...) degrades to ""
        # — the banner's refresh JS guards an empty URL — instead of crashing
        # the whole page render.
        try:
            srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        except OSError as exc:
            logger.warning("Telemetry server could not bind on 127.0.0.1:0: %s", exc)
            return ""
        srv.daemon_threads = True
        port = int(srv.server_address[1])
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        _TELEMETRY_URL = f"http://127.0.0.1:{port}/metrics"
        return _TELEMETRY_URL
