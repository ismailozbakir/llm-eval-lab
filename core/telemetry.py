from __future__ import annotations

import ctypes
import json
import logging
import platform
import re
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
# (monotonic timestamp, rx bytes, tx bytes, adapter-selection key) of the PREVIOUS
# network sample. The 4th element is the 2026-12-23 re-baseline guard: when the
# set of adapters a sample is measured over changes (Wi-Fi <-> Ethernet, an
# adapter plugged in / removed / re-created with a new ifIndex) the two counter
# sets are UNRELATED, so the next sample re-baselines to 0 B/s instead of
# diffing them into a nonsense — negative, or 4 GiB-sized — rate.
_PREV_NET: tuple[float, int, int, str] | None = None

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


# --- Physical-adapter network sampling (2026-12-23) ---------------------------------------------
# ``GetIfTable`` reports EVERY interface the OS knows about, not just the NIC: on a
# developer machine that was 50 rows for two real adapters — the Hyper-V virtual
# switches, the WFP / QoS / "Native WiFi Filter" BINDINGS of the physical NIC
# (which repeat the SAME counters), the WAN miniports, the Teredo / 6to4 / SSTP /
# IKEv2 tunnels and the loopback pseudo-interface. Summing every oper-status-5 row
# therefore reported roughly 4-5x the real traffic (plus a Hyper-V adapter's idle
# bytes on top). :func:`_pick_net_rows` keeps ONLY the oper-up PHYSICAL adapters
# whose description is not a virtual / tunnel / loopback / miniport binding,
# preferring the ones whose counters are already non-zero.
#
# ``dwInOctets`` / ``dwOutOctets`` are 32-BIT counters: they wrap to zero every
# 4 GiB (a busy 1 GbE link does that within ~34 s of saturated traffic, and this
# host's Wi-Fi adapter was already past 4.14 GB when the fix landed). The old
# ``cur - prev if cur >= prev else 0`` guard answered that wrap with a silent
# 0 B/s; :func:`_net_delta_bytes` computes the real distance through the wrap
# instead, and ``_PREV_NET``'s selection key re-baselines when the adapter set
# itself changes (see :func:`_detect_net_sample`).
_NET_U32_MOD = 2 ** 32

# MIB_IF_TYPE values of PHYSICAL adapters: 6 = Ethernet 802.3 (CSMACD) and
# 71 = IEEE 802.11 (Wi-Fi) — the two this host actually reports — plus 62 / 69
# for the other wired physical-media variants Windows can expose. Everything
# else is a virtual or overlay binding (24 loopback, 23 PPP, 131 tunnel,
# 74 pseudo-interface, ...).
_NET_PHYSICAL_TYPES = frozenset({6, 62, 69, 71})
# IfOperStatus: 1 = up, 5 = unknown. "Unknown" stays in the set because Windows
# reports it for adapters whose media state it has not sampled yet, and dropping
# them would blank a live link for one poll.
_NET_OPER_STATUSES_UP = frozenset({1, 5})

# Lower-cased substrings marking a NON-physical binding (matched against the
# adapter description). Deliberately narrow and explicit: a real NIC name
# ("Killer(TM) Wi-Fi 7 BE1750x 320MHz Wireless Network Adapter (BE200NGW)",
# "Realtek Gaming 2.5GbE Family Controller") must never match one of these.
_NET_VIRTUAL_TOKENS = (
    # virtualization hosts, containers and bridges
    "virtual", "hyper-v", "hyperv", "vmware", "virtualbox", "veth", "wsl",
    "docker", "podman", "cni", "flannel", "bridge", "sandbox",
    # loopback pseudo-interfaces
    "loopback", "pseudo-interface",
    # tunnels and VPN overlays (WAN miniports included)
    "tunnel", "isatap", "teredo", "6to4", "ip-https", "utun", "pptp", "l2tp",
    "ikev2", "sstp", "wireguard", "tailscale", "zerotier", "wan miniport",
    "miniport",
    # Windows filter / scheduler / debug bindings of a physical NIC
    "qos", "filter", "scheduler", "kernel debug", "lightweight filter",
    "ndis", "rserv", "sun loginwise",
    # personal-area / Bluetooth PAN
    "bluetooth",
)

# Bare TUNNEL device NAMES (Linux / macOS / Windows TAP): ``tun0``, ``tap0``,
# ``utun3``, ``wg0``, ``ppp0``, ``gif0``, ``stf0``, ``sit1``, ``gre1``, ``zt5``.
# Matched as a WHOLE name on purpose — a loose "tun"/"tap" substring search would
# risk blanking a legitimate NIC description, while these names are unambiguous.
_NET_TUNNEL_NAME_RE = re.compile(
    r"^(?:tun|tap|utun|wg|ppp|gif|stf|sit|gre|ipsec|zt)\d*$", re.IGNORECASE
)


def _net_is_virtual(descr: str) -> bool:
    """True when an adapter DESCRIPTION marks a virtual/tunnel/loopback binding."""
    low = str(descr or "").strip().lower()
    if _NET_TUNNEL_NAME_RE.match(low):
        return True
    return any(tok in low for tok in _NET_VIRTUAL_TOKENS)


def _pick_net_rows(rows) -> list[dict]:
    """Select the adapters whose counters represent REAL throughput.

    ``rows`` is a sequence of mappings with ``key`` / ``type`` / ``oper`` /
    ``descr`` / ``rx`` / ``tx`` (see the per-platform ``_net_rows_*`` builders).
    A row survives when it is a PHYSICAL interface type, oper-up, and NOT a
    virtual/tunnel/loopback/miniport binding; when any survivor already carries
    non-zero counters THOSE win (an idle-but-plugged-in second NIC must not
    dilute the busy one), otherwise the whole candidate set is returned so the
    caller can still track its identity and report a zero rate.
    """
    picked = [
        r for r in rows
        if int(r.get("type") or 0) in _NET_PHYSICAL_TYPES
        and int(r.get("oper") or 0) in _NET_OPER_STATUSES_UP
        and not _net_is_virtual(str(r.get("descr") or ""))
    ]
    busy = [r for r in picked if int(r.get("rx") or 0) > 0 or int(r.get("tx") or 0) > 0]
    return busy or picked


def _net_selection_key(rows) -> str:
    """Stable identity of one sample's adapter set (sorted ``key`` values, joined).

    Stored next to the counters in ``_PREV_NET``: a change here means the next
    sample measures a DIFFERENT set of adapters, so its delta is meaningless and
    the reader re-baselines instead of reporting a bogus rate.
    """
    return "|".join(sorted(str(r.get("key") or "") for r in rows))


def _net_delta_bytes(prev: int, cur: int) -> int:
    """32-bit COUNTER-WRAP-AWARE byte delta between two samples of one counter.

    ``cur - prev`` normally; when the counter wrapped past 2**32 in the meantime
    (``cur < prev``) the transferred bytes are the distance THROUGH the wrap:
    ``cur + 2**32 - prev``. Never negative, never truncated to zero.
    """
    prev_i, cur_i = int(prev), int(cur)
    return cur_i - prev_i if cur_i >= prev_i else cur_i + _NET_U32_MOD - prev_i


def _net_rows_windows() -> list[dict]:
    """Every row of ``iphlpapi.GetIfTable`` as a plain mapping (empty on failure)."""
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

    try:
        iphlpapi = ctypes.windll.iphlpapi
        size = wintypes.ULONG(0)
        iphlpapi.GetIfTable(None, ctypes.byref(size), False)
        buf = ctypes.create_string_buffer(size.value)
        if iphlpapi.GetIfTable(buf, ctypes.byref(size), False) != 0:
            return []
        num_entries = ctypes.cast(buf, ctypes.POINTER(wintypes.DWORD)).contents.value
        offset = ctypes.sizeof(wintypes.DWORD)
        row_size = ctypes.sizeof(_MIB_IFROW)
        rows: list[dict] = []
        for i in range(num_entries):
            row = _MIB_IFROW.from_buffer_copy(buf, offset + i * row_size)
            rows.append({
                "key": str(row.dwIndex),  # ifIndex: the identity of ONE adapter
                "type": int(row.dwType),
                "oper": int(row.dwOperStatus),
                "descr": bytes(row.bDescr[: row.dwDescrLen]).decode("mbcs", errors="ignore"),
                "rx": int(row.dwInOctets),
                "tx": int(row.dwOutOctets),
            })
        return rows
    except Exception:
        return []


def _net_rows_linux() -> list[dict]:
    """``/proc/net/dev`` rows.

    The procfs file carries no type / oper state, so every non-loopback interface
    is reported as a physical, oper-up candidate and the DESCRIPTION filter does
    the virtual/tunnel work (``veth*``, ``docker*``, ``br-*``, ``tun*`` ...).
    """
    rows: list[dict] = []
    for line in Path("/proc/net/dev").read_text(encoding="utf-8").splitlines()[2:]:
        if ":" not in line:
            continue
        iface, data = line.split(":", 1)
        name = iface.strip()
        if not name or name.lower() == "lo":  # loopback (also covered by the tokens)
            continue
        cols = data.split()
        if len(cols) >= 9:
            rows.append({"key": name, "type": 6, "oper": 5, "descr": name,
                         "rx": int(cols[0]), "tx": int(cols[8])})
    return rows


def _net_rows_darwin() -> list[dict]:
    """``netstat -ibn`` rows.

    ``en*`` is the physical Wi-Fi / Ethernet family; ``utun*`` is an IPsec /
    WireGuard TUNNEL, so it is tagged with the L2-tunnel MIB type and
    :func:`_pick_net_rows` excludes it — a VPN overlay must not stand in for the
    physical NIC on the banner.
    """
    out = subprocess.check_output(["netstat", "-ibn"], text=True, timeout=1.5)
    seen: set[str] = set()
    rows: list[dict] = []
    for line in out.splitlines()[1:]:
        cols = line.split()
        if len(cols) >= 10 and cols[0].startswith(("en", "utun")) and "<Link#" in cols[2]:
            iface = cols[0]
            if iface in seen:
                continue
            seen.add(iface)
            if cols[6].isdigit() and cols[9].isdigit():
                rows.append({
                    "key": iface,
                    "type": 6 if iface.startswith("en") else 150,  # 150 = l2tunnel
                    "oper": 5,  # netstat -ibn exposes no oper state
                    "descr": iface,
                    "rx": int(cols[6]),
                    "tx": int(cols[9]),
                })
    return rows


def _collect_net_rows() -> list[dict]:
    """Raw interface rows of the current platform (empty list on any failure)."""
    sys_name = platform.system().lower()
    try:
        if "windows" in sys_name:
            return _net_rows_windows()
        if "linux" in sys_name and Path("/proc/net/dev").exists():
            return _net_rows_linux()
        if "darwin" in sys_name:
            return _net_rows_darwin()
    except Exception as exc:  # a sampling failure must never break a telemetry poll
        logger.debug("Network interface sampling failed: %s", exc)
    return []


def _detect_net_sample() -> tuple[int, int, str]:
    """``(rx_bytes, tx_bytes, selection_key)`` over the SELECTED physical adapters.

    The selection key is part of the sample so the reader can tell "the same
    adapters moved forward" (a valid delta) from "a different adapter set"
    (re-baseline — see ``_PREV_NET``).
    """
    picked = _pick_net_rows(_collect_net_rows())
    rx_tot = sum(int(r.get("rx") or 0) for r in picked)
    tx_tot = sum(int(r.get("tx") or 0) for r in picked)
    return rx_tot, tx_tot, _net_selection_key(picked)


def _detect_net_bytes() -> tuple[int, int]:
    """Return physical (rx_bytes, tx_bytes) across Windows, Linux, and macOS.

    Thin compatibility wrapper over :func:`_detect_net_sample` for callers (and
    tests) that only need the counters, not the adapter-set identity.
    """
    rx_tot, tx_tot, _key = _detect_net_sample()
    return rx_tot, tx_tot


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
    rx_now, tx_now, sel_now = _detect_net_sample()
    # fix: prev okuma + yeni prev yazma tek kilit altinda (es zamanli /metrics istekleri)
    with _NET_LOCK:
        prev_net = _PREV_NET
        if rx_now > 0 or tx_now > 0:
            _PREV_NET = (now, rx_now, tx_now, sel_now)
    # Same adapter set on both samples -> the counters are comparable. A CHANGED
    # selection key (Wi-Fi <-> Ethernet, adapter re-created, ...) re-baselines to
    # 0 B/s for this one sample rather than diffing two unrelated counter sets.
    if prev_net is not None and (rx_now > 0 or tx_now > 0) and prev_net[3] == sel_now:
        prev_t, prev_rx, prev_tx = prev_net[0], prev_net[1], prev_net[2]
        dt = max(now - prev_t, 0.1)
        # 32-bit WRAP-AWARE deltas: dwInOctets / dwOutOctets roll over every 4 GiB,
        # and the old ``cur >= prev`` guard turned that roll into a silent 0 B/s.
        rx_rate = _net_delta_bytes(prev_rx, rx_now) / dt
        tx_rate = _net_delta_bytes(prev_tx, tx_now) / dt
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
