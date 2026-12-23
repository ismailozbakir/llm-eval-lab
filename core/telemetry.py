from __future__ import annotations

import ctypes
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

# --- CORS + Private Network Access grant (2026-12-23 browser-freeze fix) --------------------
# st.iframe renders the hardware banner into a SANDBOXED srcdoc iframe: the frame's
# origin is "null" (fully sandboxed) or the Streamlit page origin
# (http://localhost:8501 with allow-same-origin) — NEVER this server's
# http://127.0.0.1:<ephemeral-port>. Every /metrics fetch is therefore
# CROSS-ORIGIN, and the loopback target additionally trips Chromium's
# Private Network Access check (a preflight OPTIONS carrying
# Access-Control-Request-Private-Network: true). Chromium/Edge DISCARD any
# response that lacks the grant below, so fetch() rejects, the banner's
# catch() swallowed it silently, and the Wi-Fi card froze at "0 B/s" even
# though collect_live_metrics() reported live rates in bare Python. The old
# "same-origin iframe, no CORS needed" assumption (Phase-3, 2026-12-22) was
# simply wrong for st.iframe — these headers are mandatory on BOTH the
# OPTIONS preflight and every GET. Kept in sync with
# tests/test_cross_platform_telemetry.py::test_telemetry_server_* and with
# _Handler._send_cors_and_pna_headers below.
_CORS_PNA_HEADERS: tuple[tuple[str, str], ...] = (
    ("Access-Control-Allow-Origin", "*"),
    ("Access-Control-Allow-Methods", "GET, OPTIONS"),
    ("Access-Control-Allow-Headers", "*"),
    ("Access-Control-Allow-Private-Network", "true"),
)
# (monotonic timestamp, rx bytes, tx bytes, adapter-selection key, counter width)
# of the PREVIOUS network sample. The 4th element is the 2026-12-23 re-baseline
# guard: when the set of adapters a sample is measured over changes (Wi-Fi <->
# Ethernet, an adapter plugged in / removed / re-created with a new ifIndex) the
# two counter sets are UNRELATED, so the next sample re-baselines to 0 B/s
# instead of diffing them into a nonsense — negative, or 4 GiB-sized — rate.
# The 5th element (64 for GetIfTable2 / Linux / macOS, 32 for the legacy
# GetIfTable v1 fallback) guards the OTHER way: a counter's width changing
# between two samples means the two readings are not comparable either, so a
# v2 -> v1 fallback re-baselines instead of differencing a 64-bit total against
# a wrapped 32-bit remainder.
_PREV_NET: tuple[float, int, int, str, int] | None = None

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

    # 64-bit successor (2026-12-23): GetIfTable2/FreeMibTable carry the SAME
    # untyped-ctypes hazard, and GetIfTable2 in particular takes a SINGLE
    # out-parameter (PMIB_IF_TABLE2*) — passing the v1 three-argument shape to
    # it is an immediate 0xC0000005 access violation, so the prototype is
    # declared here rather than guessed at the call site. FreeMibTable owns the
    # buffer GetIfTable2 allocates; leaking it once per 2.5 s poll would leak
    # ~1.6 MB/minute, so both are configured together.
    try:
        _get_if_table2 = ctypes.windll.iphlpapi.GetIfTable2
        _get_if_table2.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        _get_if_table2.restype = wintypes.DWORD
        _free_mib_table = ctypes.windll.iphlpapi.FreeMibTable
        _free_mib_table.argtypes = [ctypes.c_void_p]
        _free_mib_table.restype = None
    except (OSError, AttributeError):  # pragma: no cover — pre-Vista / non-Windows
        _get_if_table2 = None
        _free_mib_table = None
else:  # pragma: no cover — non-Windows hosts never reach the Win32 table APIs
    # Defined unconditionally so ``_net_rows_windows_if_table2`` degrades to a
    # clean empty list (and the legacy path) instead of raising NameError.
    _get_if_table2 = None
    _free_mib_table = None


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
# Counter widths a sample can carry. 64 = the counter cannot wrap in a
# process lifetime (GetIfTable2, /proc/net/dev, netstat -ibn); 32 = the legacy
# GetIfTable v1 ``DWORD`` counters, which wrap every 4 GiB and therefore need
# the wrap-aware delta. Recorded per sample and carried in ``_PREV_NET`` so the
# two are never differenced against each other.
_NET_COUNTER_BITS_64 = 64
_NET_COUNTER_BITS_32 = 32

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


def _net_delta_bytes(prev: int, cur: int, bits: int = _NET_COUNTER_BITS_64) -> int:
    """Byte delta between two samples of one counter, aware of its WIDTH.

    ``cur - prev`` normally. When ``cur < prev`` the meaning depends on the
    counter width (``bits``, see ``_NET_COUNTER_BITS_*``):

    * **32-bit** (legacy ``GetIfTable`` v1 ``DWORD``) — the counter wrapped past
      2**32, so the bytes transferred are the distance THROUGH the wrap:
      ``cur + 2**32 - prev``. Never negative, never truncated to zero.
    * **64-bit** (``GetIfTable2`` / procfs / netstat) — a 64-bit counter cannot
      realistically wrap, so a decrease means the adapter (or its statistics)
      was RESET. Reporting ``cur + 2**32 - prev`` there would invent ~4 GiB of
      phantom traffic, so the delta is clamped to 0 and the reader re-baselines.
    """
    prev_i, cur_i = int(prev), int(cur)
    if cur_i >= prev_i:
        return cur_i - prev_i
    if bits <= _NET_COUNTER_BITS_32:
        return cur_i + _NET_U32_MOD - prev_i
    return 0


# --- 64-bit interface table: GetIfTable2 / MIB_IF_ROW2 (2026-12-23) -------------------------------
# ``GetIfTable`` (v1) is the legacy NDIS-5-era API and its ``MIB_IFROW`` is lossy
# on a modern adapter in TWO independent ways, both measured on the dev host:
#
#   * ``dwInOctets`` / ``dwOutOctets`` are ``DWORD`` (32-bit). The Wi-Fi 7 card's
#     true cumulative rx was 34,380,770,827 bytes while v1 reported only the
#     wrapped remainder 21,032,459 — EIGHT full 32-bit laps of history gone, and
#     every poll since then is one rollover away from a bogus rate.
#   * ``dwOperStatus`` is an ``INTERNAL_IF_OPER_STATUS`` (1=Up .. 5=Unknown),
#     NOT the SNMP ``IF_OPER_STATUS`` enum, and the shim reports the live card as
#     "Unknown" (5) rather than Up (1).
#
# ``GetIfTable2`` returns ``MIB_IF_ROW2`` (netioapi.h + ifdef.h) with 64-bit
# ``InOctets`` / ``OutOctets``, the real ``IF_OPER_STATUS`` and
# ``InterfaceAndOperStatusFlags``. Field order and widths below are copied from
# the SDK headers; the layout was verified against a live table on this host
# (stride 1352, ``InterfaceAndOperStatusFlags`` packed by MSVC into ONE byte at
# +1152 so ``OperStatus`` sits at +1156 — the 8-byte reading mislabels the
# physically-disconnected Realtek/BT adapters as Up).
_IF_MAX_STRING_SIZE = 256          # ifdef.h: IF_MAX_STRING_SIZE (WCHAR[N + 1])
_IF_MAX_PHYS_ADDRESS_LENGTH = 32   # ifdef.h: IF_MAX_PHYS_ADDRESS_LENGTH

# ``MIB_IF_TABLE2`` is ``{ ULONG NumEntries; MIB_IF_ROW2 Table[1]; }``. The row
# array carries the struct's 8-byte alignment (MIB_IF_ROW2 holds ULONG64s), so
# the rows start 8 bytes INTO the buffer — reading them from offset 0 silently
# yields the header plus one stride of garbage per row.
_MIB_IF_TABLE2_HEADER_BYTES = 8

# IF_OPER_STATUS (ifdef.h) — the enum ``MIB_IF_ROW2.OperStatus`` uses.
_IF_OPER_STATUS_UP = 1
_IF_OPER_STATUS_UNKNOWN = 4

# ``InterfaceAndOperStatusFlags`` bit values (the 8 ``BOOLEAN x : 1`` members).
_IF_ROW_FLAG_HARDWARE_INTERFACE = 0x01
_IF_ROW_FLAG_FILTER_INTERFACE = 0x02
_IF_ROW_FLAG_CONNECTOR_PRESENT = 0x04
_IF_ROW_FLAG_NOT_AUTHENTICATED = 0x08
_IF_ROW_FLAG_NOT_MEDIA_CONNECTED = 0x10
_IF_ROW_FLAG_PAUSED = 0x20
_IF_ROW_FLAG_LOW_POWER = 0x40
_IF_ROW_FLAG_ENDPOINT_INTERFACE = 0x80

# ``_pick_net_rows`` filters ``oper`` on the INTERNAL_IF_OPER_STATUS convention
# the legacy v1 path already speaks (1 = up, 5 = unknown), so EVERY builder
# normalizes into it. The mapping is not a no-op: a raw ``5`` means "Unknown"
# on the v1 path but "Dormant" (passing no traffic) on the v2 path, so v2 rows
# are translated explicitly instead of being passed through.
_OPER_STATUS_INTERNAL_UP = 1
_OPER_STATUS_INTERNAL_UNKNOWN = 5


def _normalize_if_oper_status(status: int) -> int:
    """``IF_OPER_STATUS`` (v2) -> the internal {1=up, 5=unknown} convention.

    Up(1) and Unknown(4) are usable link states; everything else (Down, Testing,
    Dormant, NotPresent, LowerLayerDown) maps to 0, which no selector accepts.
    """
    if int(status) == _IF_OPER_STATUS_UP:
        return _OPER_STATUS_INTERNAL_UP
    if int(status) == _IF_OPER_STATUS_UNKNOWN:
        return _OPER_STATUS_INTERNAL_UNKNOWN
    return 0


class _MIB_IF_ROW2(ctypes.Structure):
    """``MIB_IF_ROW2`` — verbatim SDK field order/width (see the block comment)."""

    _fields_ = [
        ("InterfaceLuid", ctypes.c_ulonglong),          # NET_LUID
        ("InterfaceIndex", wintypes.ULONG),             # NET_IFINDEX
        ("InterfaceGuid", ctypes.c_ubyte * 16),         # GUID
        ("Alias", ctypes.c_wchar * (_IF_MAX_STRING_SIZE + 1)),
        ("Description", ctypes.c_wchar * (_IF_MAX_STRING_SIZE + 1)),
        ("PhysicalAddressLength", wintypes.ULONG),
        ("PhysicalAddress", ctypes.c_ubyte * _IF_MAX_PHYS_ADDRESS_LENGTH),
        ("PermanentPhysicalAddress", ctypes.c_ubyte * _IF_MAX_PHYS_ADDRESS_LENGTH),
        ("Mtu", wintypes.ULONG),
        ("Type", wintypes.ULONG),                       # IFTYPE
        ("TunnelType", wintypes.ULONG),                 # TUNNEL_TYPE
        ("MediaType", wintypes.ULONG),                  # NDIS_MEDIUM
        ("PhysicalMediumType", wintypes.ULONG),         # NDIS_PHYSICAL_MEDIUM
        ("AccessType", wintypes.ULONG),                 # NET_IF_ACCESS_TYPE
        ("DirectionType", wintypes.ULONG),              # NET_IF_DIRECTION_TYPE
        # 8 x ``BOOLEAN x : 1`` — MSVC packs them into ONE byte (verified against
        # a live table: OperStatus follows at +1156, i.e. 3 bytes of padding).
        ("InterfaceAndOperStatusFlags", ctypes.c_ubyte),
        ("OperStatus", wintypes.ULONG),                 # IF_OPER_STATUS
        ("AdminStatus", wintypes.ULONG),                # NET_IF_ADMIN_STATUS
        ("MediaConnectState", wintypes.ULONG),          # NET_IF_MEDIA_CONNECT_STATE
        ("NetworkGuid", ctypes.c_ubyte * 16),           # NET_IF_NETWORK_GUID
        ("ConnectionType", wintypes.ULONG),             # NET_IF_CONNECTION_TYPE
        ("TransmitLinkSpeed", ctypes.c_ulonglong),      # ULONG64
        ("ReceiveLinkSpeed", ctypes.c_ulonglong),       # ULONG64
        ("InOctets", ctypes.c_ulonglong),               # ULONG64 — the 64-bit win
        ("InUcastPkts", ctypes.c_ulonglong),
        ("InNUcastPkts", ctypes.c_ulonglong),
        ("InDiscards", ctypes.c_ulonglong),
        ("InErrors", ctypes.c_ulonglong),
        ("InUnknownProtos", ctypes.c_ulonglong),
        ("InUcastOctets", ctypes.c_ulonglong),
        ("InMulticastOctets", ctypes.c_ulonglong),
        ("InBroadcastOctets", ctypes.c_ulonglong),
        ("OutOctets", ctypes.c_ulonglong),              # ULONG64
        ("OutUcastPkts", ctypes.c_ulonglong),
        ("OutNUcastPkts", ctypes.c_ulonglong),
        ("OutDiscards", ctypes.c_ulonglong),
        ("OutErrors", ctypes.c_ulonglong),
        ("OutUcastOctets", ctypes.c_ulonglong),
        ("OutMulticastOctets", ctypes.c_ulonglong),
        ("OutBroadcastOctets", ctypes.c_ulonglong),
        ("OutQLen", ctypes.c_ulonglong),
    ]


def _net_rows_windows_if_table2() -> list[dict]:
    """64-bit rows from ``GetIfTable2`` — the modern NDIS 6.x path.

    Returns ``[]`` when the API is missing (pre-Vista), fails, or yields no rows
    so the caller can fall back to the legacy 32-bit ``GetIfTable``. The table
    buffer is OS-allocated and MUST be released with ``FreeMibTable`` — done in
    ``finally`` so a poll can never leak it.
    """
    if _get_if_table2 is None or _free_mib_table is None:
        return []
    table = ctypes.c_void_p()
    try:
        if int(_get_if_table2(ctypes.byref(table))) != 0 or not table.value:
            return []  # non-zero error -> caller falls back to GetIfTable v1
        count = ctypes.cast(table, ctypes.POINTER(wintypes.ULONG)).contents.value
        first_row = (
            ctypes.addressof(ctypes.cast(table, ctypes.POINTER(ctypes.c_ubyte)).contents)
            + _MIB_IF_TABLE2_HEADER_BYTES
        )
        stride = ctypes.sizeof(_MIB_IF_ROW2)
        rows: list[dict] = []
        for i in range(count):
            row = _MIB_IF_ROW2.from_address(first_row + i * stride)
            rows.append({
                "key": str(row.InterfaceIndex),  # InterfaceIndex == ifIndex
                "type": int(row.Type),
                "oper": _normalize_if_oper_status(row.OperStatus),
                "oper_status": int(row.OperStatus),   # raw IF_OPER_STATUS (tests/debug)
                "flags": int(row.InterfaceAndOperStatusFlags),
                "descr": str(row.Description or "").split("\x00", 1)[0],
                "rx": int(row.InOctets),   # 64-bit — no wrap
                "tx": int(row.OutOctets),  # 64-bit — no wrap
                "bits": _NET_COUNTER_BITS_64,
            })
        return rows
    except Exception as exc:  # a sampling failure must never break a telemetry poll
        logger.debug("GetIfTable2 sampling failed: %s", exc)
        return []
    finally:
        if table.value:
            try:
                _free_mib_table(table)
            except Exception:  # pragma: no cover — FreeMibTable cannot fail meaningfully
                pass


def _net_rows_windows() -> list[dict]:
    """Every row of the legacy ``iphlpapi.GetIfTable`` as a plain mapping.

    FALLBACK only (see :func:`_net_rows_windows_if_table2`): 32-bit counters and
    an ``INTERNAL_IF_OPER_STATUS`` link state, which is exactly the convention
    ``_pick_net_rows`` filters on, so the rows are passed through as-is.
    """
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
                # INTERNAL_IF_OPER_STATUS: 1 = Up .. 5 = Unknown (ifmib.h) — the
                # very convention _pick_net_rows filters on.
                "oper": int(row.dwOperStatus),
                "descr": bytes(row.bDescr[: row.dwDescrLen]).decode("mbcs", errors="ignore"),
                "rx": int(row.dwInOctets),    # DWORD: wraps every 4 GiB
                "tx": int(row.dwOutOctets),   # DWORD: wraps every 4 GiB
                "bits": _NET_COUNTER_BITS_32,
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
            # /proc/net/dev prints the kernel's 64-bit counters.
            rows.append({"key": name, "type": 6, "oper": 5, "descr": name,
                         "rx": int(cols[0]), "tx": int(cols[8]),
                         "bits": _NET_COUNTER_BITS_64})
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
                    "bits": _NET_COUNTER_BITS_64,  # if_data counters are 64-bit
                })
    return rows


def _collect_net_rows() -> list[dict]:
    """Raw interface rows of the current platform (empty list on any failure).

    Windows prefers the 64-bit ``GetIfTable2`` table and falls back to the
    legacy 32-bit ``GetIfTable`` whenever the v2 call is unavailable or returns
    a non-zero error code — the banner keeps working on a host where v2 fails,
    at the cost of the 32-bit counter wrap the v2 path eliminates.
    """
    sys_name = platform.system().lower()
    try:
        if "windows" in sys_name:
            rows = _net_rows_windows_if_table2()
            if rows:
                return rows
            return _net_rows_windows()  # GetIfTable2 unavailable / non-zero error
        if "linux" in sys_name and Path("/proc/net/dev").exists():
            return _net_rows_linux()
        if "darwin" in sys_name:
            return _net_rows_darwin()
    except Exception as exc:  # a sampling failure must never break a telemetry poll
        logger.debug("Network interface sampling failed: %s", exc)
    return []


def _detect_net_sample() -> tuple[int, int, str, int]:
    """``(rx_bytes, tx_bytes, selection_key, counter_bits)`` over SELECTED adapters.

    The selection key is part of the sample so the reader can tell "the same
    adapters moved forward" (a valid delta) from "a different adapter set"
    (re-baseline — see ``_PREV_NET``). ``counter_bits`` travels with it for the
    same reason across the v2 -> v1 boundary: a 64-bit total and a wrapped
    32-bit remainder must never be differenced against each other.
    """
    picked = _pick_net_rows(_collect_net_rows())
    rx_tot = sum(int(r.get("rx") or 0) for r in picked)
    tx_tot = sum(int(r.get("tx") or 0) for r in picked)
    # One platform yields one counter width per sample; the first selected row
    # carries it (rows without the key default to 64-bit).
    bits = int(picked[0].get("bits", _NET_COUNTER_BITS_64)) if picked else _NET_COUNTER_BITS_64
    return rx_tot, tx_tot, _net_selection_key(picked), bits


def _detect_net_bytes() -> tuple[int, int]:
    """Return physical (rx_bytes, tx_bytes) across Windows, Linux, and macOS.

    Thin compatibility wrapper over :func:`_detect_net_sample` for callers (and
    tests) that only need the counters, not the adapter-set identity.
    """
    rx_tot, tx_tot, _key, _bits = _detect_net_sample()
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
    rx_now, tx_now, sel_now, bits_now = _detect_net_sample()
    # fix: prev okuma + yeni prev yazma tek kilit altinda (es zamanli /metrics istekleri)
    with _NET_LOCK:
        prev_net = _PREV_NET
        if rx_now > 0 or tx_now > 0:
            _PREV_NET = (now, rx_now, tx_now, sel_now, bits_now)
    # Same adapter set AND the same counter width on both samples -> the readings
    # are comparable. A CHANGED selection key (Wi-Fi <-> Ethernet, adapter
    # re-created, ...) or a changed width (GetIfTable2 -> v1 fallback) re-baselines
    # to 0 B/s for this one sample rather than diffing two unrelated counter sets.
    if (prev_net is not None and (rx_now > 0 or tx_now > 0)
            and prev_net[3] == sel_now and prev_net[4] == bits_now):
        prev_t, prev_rx, prev_tx = prev_net[0], prev_net[1], prev_net[2]
        dt = max(now - prev_t, 0.1)
        # Width-aware deltas: the 64-bit path (GetIfTable2 / procfs / netstat)
        # never wraps, while the legacy 32-bit v1 counters roll over every 4 GiB
        # and the old ``cur >= prev`` guard turned that roll into a silent 0 B/s.
        rx_rate = _net_delta_bytes(prev_rx, rx_now, bits_now) / dt
        tx_rate = _net_delta_bytes(prev_tx, tx_now, bits_now) / dt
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
            def _send_cors_and_pna_headers(self) -> None:
                """Stamp the full CORS + Private Network Access grant (see the
                module-level ``_CORS_PNA_HEADERS`` comment for WHY: the sandboxed
                srcdoc banner iframe is a different origin from 127.0.0.1, so
                Chromium/Edge block the fetch without these headers)."""
                for name, value in _CORS_PNA_HEADERS:
                    self.send_header(name, value)

            def do_GET(self) -> None:
                if self.path.startswith("/metrics"):
                    try:
                        payload = json.dumps(collect_live_metrics(ws_path)).encode("utf-8")
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        # 2026-12-23 fix: the st.iframe banner is a CROSS-ORIGIN
                        # sandboxed srcdoc frame (origin "null" / the Streamlit
                        # page origin), so the response MUST carry the wildcard
                        # CORS grant — and the loopback target's Private Network
                        # Access grant — or Chromium/Edge discard it and the
                        # Wi-Fi card freezes at 0 B/s. Still local-only: the
                        # server binds 127.0.0.1 and nothing else can route here.
                        self._send_cors_and_pna_headers()
                        self.send_header("Content-Length", str(len(payload)))
                        self.send_header("Cache-Control", "no-store")
                        self.end_headers()
                        self.wfile.write(payload)
                    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                        pass
                else:
                    try:
                        self.send_response(404)
                        # Even the error path carries the CORS grant so the
                        # iframe's fetch() can READ the failure (and surface it
                        # in the card's tooltip) instead of dying opaquely in
                        # the browser's CORS layer.
                        self._send_cors_and_pna_headers()
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                    except OSError:
                        pass

            def do_OPTIONS(self) -> None:
                """CORS + Private Network Access preflight (2026-12-23 fix).

                Chromium sends this OPTIONS before the real GET when the
                sandboxed banner iframe (origin "null" / localhost page) fetches
                the 127.0.0.1 endpoint; it carries
                ``Access-Control-Request-Private-Network: true`` and is only
                accepted when the answer is 2xx WITH
                ``Access-Control-Allow-Private-Network: true`` plus the usual
                allow-origin/methods/headers grants. Path-agnostic on purpose:
                the banner only ever polls /metrics, and answering every OPTIONS
                keeps the preflight working if the URL ever changes.
                """
                try:
                    self.send_response(204)
                    self._send_cors_and_pna_headers()
                    self.send_header("Access-Control-Max-Age", "600")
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


# --- Live Monitor toggle persistence (2026-12-23 UX) ------------------------------------------
# The sidebar "Live Monitor" toggle remembers the user's choice across app
# restarts: the state lives in a tiny JSON store under the project's .cache/
# directory (the same convention as the pricing/judge caches in core.judge.py)
# and is restored on the next launch — app.init_session_state seeds
# show_hw_monitor from load_live_monitor_pref(), and render_sidebar() persists
# every change via save_live_monitor_pref(). Writes are ATOMIC: mkstemp in the
# target directory + os.replace (the same pattern as app._save_env_var), so a
# crash mid-save can never leave a half-written prefs file behind. A missing,
# unreadable, or corrupt store degrades to the historical default (monitor ON)
# instead of breaking startup — the prefs file is a UX convenience, never a
# hard dependency.
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_UI_PREFS_FILE = _PROJECT_ROOT / ".cache" / "ui_prefs.json"
_LIVE_MONITOR_KEY = "live_monitor"


def load_live_monitor_pref(path: str | Path | None = None) -> bool:
    """Return the persisted Live Monitor state (default ``True``).

    ``True`` is returned for EVERY degraded case — missing file, unreadable
    file, invalid JSON, a non-object payload, or a missing/non-boolean value —
    so the app always starts with the monitor visible unless the user
    explicitly turned it off. ``path`` defaults to ``.cache/ui_prefs.json``
    under the project root (module-level ``_UI_PREFS_FILE``, resolved at CALL
    time so tests can redirect it via monkeypatch).
    """
    prefs_path = Path(path) if path is not None else _UI_PREFS_FILE
    try:
        raw = prefs_path.read_text(encoding="utf-8")
    except OSError:  # missing file, no permission, path is a directory, ...
        return True
    try:
        data = json.loads(raw)
    except ValueError:  # json.JSONDecodeError subclasses ValueError
        return True
    if not isinstance(data, dict):
        return True
    value = data.get(_LIVE_MONITOR_KEY)
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):  # tolerate hand-edited 0/1
        return bool(value)
    return True


def save_live_monitor_pref(enabled: bool, path: str | Path | None = None) -> None:
    """Atomically persist the Live Monitor state to ``.cache/ui_prefs.json``.

    The payload is written to a temporary file in the SAME directory and
    swapped in with ``os.replace`` — a crash/power loss mid-save leaves either
    the old or the new file fully intact, never a partial one. The store is a
    shared JSON object: existing keys (future UI prefs) are preserved, the
    parent directory is created on demand, and on failure the temp file is
    removed so the original store stays untouched.
    """
    prefs_path = Path(path) if path is not None else _UI_PREFS_FILE
    prefs_path.parent.mkdir(parents=True, exist_ok=True)
    data: dict = {}
    try:
        loaded = json.loads(prefs_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            data = loaded
    except (OSError, ValueError):  # corrupt/legacy store self-heals on write
        data = {}
    data[_LIVE_MONITOR_KEY] = bool(enabled)
    payload = json.dumps(data, indent=2, sort_keys=True) + "\n"
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{prefs_path.name}.", suffix=".tmp", dir=str(prefs_path.parent)
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(payload)
        os.replace(tmp_path, prefs_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
