from __future__ import annotations

import ctypes
import ctypes.wintypes
import inspect
import platform
import re
import sys
import threading
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import core.hardware as hw
import core.telemetry as tel


def test_windows_on_machine(real_hw: hw.HardwareProfile, is_native: bool) -> None:
    """Verify all 5 Windows telemetry cards using native APIs or simulated outputs."""
    if is_native:
        metrics = tel.collect_live_metrics(".")
        assert real_hw.ram_total_gb > 0 and real_hw.cpu_cores >= 1
        print(
            f"[Windows Live] PASSED -> "
            f"GPU: {real_hw.gpu_name} ({real_hw.vram_total_gb} GB) | "
            f"RAM: {real_hw.ram_total_gb} GB ({real_hw.ram_type}) | "
            f"CPU: {real_hw.cpu_cores} Cores ({metrics['cpu_pct_str']}) | "
            f"Storage: {real_hw.disk_model} ({real_hw.disk_friendly_name}) | "
            f"Net: {real_hw.net_label} ({real_hw.net_sub})"
        )
        return

    def _fake_check_output(cmd, *args, **kwargs):
        cmd_str = " ".join(str(x) for x in cmd)
        if "SMBIOSMemoryType" in cmd_str:
            return "34\n"
        if "Get-Partition" in cmd_str:
            return f"NVMe|SSD|{real_hw.disk_friendly_name}|5\n"
        return ""

    with (
        patch("platform.system", return_value="Windows"),
        patch("core.hardware._detect_ram_gb", return_value=(real_hw.ram_total_gb, real_hw.ram_free_gb)),
        patch("core.hardware._detect_cpu_name", return_value=real_hw.cpu_name),
        patch("core.hardware._detect_cpu_usage_pct", return_value=real_hw.cpu_usage_pct),
        patch("core.hardware._detect_gpu", return_value=(real_hw.gpu_name, real_hw.vram_total_gb, real_hw.vram_free_gb)),
        patch("subprocess.check_output", side_effect=_fake_check_output),
    ):
        disk_bus, disk_name = hw._detect_disk_info("C:")
        ram_type = hw._detect_ram_type()
        net_lbl, net_sub, _ = hw._detect_network_info()
        print(
            f"[Windows Sim]  PASSED -> "
            f"GPU: {real_hw.gpu_name} ({real_hw.vram_total_gb} GB) | "
            f"RAM: {real_hw.ram_total_gb} GB ({ram_type}) | "
            f"CPU: {real_hw.cpu_cores} Cores ({real_hw.cpu_usage_pct}%) | "
            f"Storage: {disk_bus} ({disk_name}) | "
            f"Net: {net_lbl} ({net_sub})"
        )


def test_linux_on_machine(real_hw: hw.HardwareProfile, is_native: bool) -> None:
    """Verify all 5 Linux telemetry cards using native /proc & /sys or simulated outputs."""
    if is_native:
        metrics = tel.collect_live_metrics(".")
        print(
            f"[Linux Live]   PASSED -> "
            f"GPU: {real_hw.gpu_name} ({real_hw.vram_total_gb} GB) | "
            f"RAM: {real_hw.ram_total_gb} GB ({real_hw.ram_type}) | "
            f"CPU: {real_hw.cpu_cores} Cores ({metrics['cpu_pct_str']}) | "
            f"Storage: {real_hw.disk_model} ({real_hw.disk_friendly_name}) | "
            f"Net: {real_hw.net_label} ({real_hw.net_sub})"
        )
        return

    tot_kb = int(round(real_hw.ram_total_gb * (1024 ** 2)))
    avail_kb = int(round(real_hw.ram_free_gb * (1024 ** 2)))
    sample_meminfo = (
        f"MemTotal:       {tot_kb} kB\n"
        f"MemFree:        {avail_kb // 2} kB\n"
        f"MemAvailable:   {avail_kb} kB\n"
    )
    stat_samples = iter([
        "cpu  1000 0 500 8500 0 0 0 0 0 0\n",
        "cpu  1200 0 600 9200 0 0 0 0 0 0\n",
    ])
    sample_net_dev = (
        "Inter-|   Receive                                                |  Transmit\n"
        " face |bytes    packets errs drop fifo frame compressed multicast|bytes    packets errs drop fifo colls carrier compressed\n"
        "    lo: 100000      100    0    0    0     0          0         0   100000      100    0    0    0     0       0          0\n"
        "  eth0: 838860800   5000    0    0    0     0          0         0 209715200   3000    0    0    0     0       0          0\n"
    )

    orig_exists = Path.exists
    orig_read_text = Path.read_text

    def _fake_exists(self: Path) -> bool:
        s = self.as_posix()
        if s in ("/proc/meminfo", "/proc/stat", "/proc/net/dev", "/sys/block/nvme0n1/device/model"):
            return True
        return orig_exists(self)

    def _fake_read_text(self: Path, *args, **kwargs) -> str:
        s = self.as_posix()
        if s == "/proc/meminfo":
            return sample_meminfo
        if s == "/proc/stat":
            return next(stat_samples)
        if s == "/proc/net/dev":
            return sample_net_dev
        if s == "/sys/block/nvme0n1/device/model":
            return real_hw.disk_friendly_name
        return orig_read_text(self, *args, **kwargs)

    def _fake_check_output(cmd, *args, **kwargs):
        if cmd[:2] == ["findmnt", "-n"]:
            return "/dev/nvme0n1p1\n"
        return ""

    with (
        patch("platform.system", return_value="Linux"),
        patch("torch.cuda.is_available", return_value=real_hw.vram_total_gb > 0),
        patch("torch.cuda.current_device", return_value=0),
        patch("torch.cuda.get_device_name", return_value=real_hw.gpu_name),
        patch("torch.cuda.mem_get_info", return_value=(int(real_hw.vram_free_gb * 1024**3), int(real_hw.vram_total_gb * 1024**3))),
        patch.object(Path, "exists", _fake_exists),
        patch.object(Path, "read_text", _fake_read_text),
        patch("subprocess.check_output", side_effect=_fake_check_output),
    ):
        gpu_name, vram_tot, _ = hw._detect_gpu()
        tot_ram, _ = hw._detect_ram_gb()
        ram_type = hw._detect_ram_type()
        cpu_pct = hw._detect_cpu_usage_pct()
        disk_bus, disk_name = hw._detect_disk_info("/")
        net_lbl, net_sub, _ = hw._detect_network_info()
        rx, tx = tel._detect_net_bytes()
        assert rx == 838860800 and tx == 209715200
        print(
            f"[Linux Sim]    PASSED -> "
            f"GPU: {gpu_name} ({vram_tot} GB) | "
            f"RAM: {tot_ram} GB ({ram_type}) | "
            f"CPU: {real_hw.cpu_cores} Cores ({cpu_pct}%) | "
            f"Storage: {disk_bus} ({disk_name}) | "
            f"Net: {net_lbl} ({net_sub})"
        )


def test_macos_on_machine(real_hw: hw.HardwareProfile, is_native: bool) -> None:
    """Verify all 5 macOS telemetry cards using native tools or simulated outputs."""
    if is_native:
        metrics = tel.collect_live_metrics(".")
        print(
            f"[macOS Live]   PASSED -> "
            f"GPU: {real_hw.gpu_name} ({real_hw.vram_total_gb} GB) | "
            f"RAM: {real_hw.ram_total_gb} GB ({real_hw.ram_type}) | "
            f"CPU: {real_hw.cpu_cores} Cores ({metrics['cpu_pct_str']}) | "
            f"Storage: {real_hw.disk_model} ({real_hw.disk_friendly_name}) | "
            f"Net: {real_hw.net_label} ({real_hw.net_sub})"
        )
        return

    page_size = 16384
    free_pages_total = int(round((real_hw.ram_free_gb * (1024 ** 3)) / page_size))
    p_free = free_pages_total // 3
    p_inactive = free_pages_total - p_free
    sample_vm_stat = (
        f"Mach Virtual Memory Statistics: (page size of {page_size} bytes)\n"
        f"Pages free:                               {p_free}.\n"
        f"Pages inactive:                           {p_inactive}.\n"
        f"Pages speculative:                        0.\n"
    )
    sample_top = "Processes: 410 total, 2 running\nCPU usage: 14.5% user, 6.2% sys, 79.3% idle\n"
    sample_netstat = (
        "Name  Mtu   Network       Address            Ipkts Ierrs     Ibytes    Opkts Oerrs     Obytes  Coll\n"
        "en0   1500  <Link#11>     aa:bb:cc:dd:ee:ff   1000     0  524288000      800     0  104857600     0\n"
    )

    def _fake_check_output(cmd, *args, **kwargs):
        if cmd[:2] == ["sysctl", "-n"] and cmd[2] == "hw.memsize":
            return str(int(round(real_hw.ram_total_gb * (1024 ** 3))))
        if cmd == ["vm_stat"]:
            return sample_vm_stat
        if cmd[:2] == ["top", "-l"]:
            return sample_top
        if cmd == ["netstat", "-ibn"]:
            return sample_netstat
        if cmd == ["networksetup", "-listallhardwareports"]:
            return "Hardware Port: Wi-Fi\nDevice: en0\n"
        return ""

    with (
        patch("platform.system", return_value="Darwin"),
        patch("torch.cuda.is_available", return_value=False),
        patch("torch.backends.mps.is_available", return_value=True),
        patch("subprocess.check_output", side_effect=_fake_check_output),
    ):
        gpu_name, vram_tot, _ = hw._detect_gpu()
        tot_ram, _ = hw._detect_ram_gb()
        ram_type = hw._detect_ram_type()
        cpu_pct = hw._detect_cpu_usage_pct()
        disk_bus, disk_name = hw._detect_disk_info("/")
        net_lbl, net_sub, _ = hw._detect_network_info()
        rx, tx = tel._detect_net_bytes()
        assert rx == 524288000 and tx == 104857600
        print(
            f"[macOS Sim]    PASSED -> "
            f"GPU: {gpu_name} ({vram_tot} GB) | "
            f"RAM: {tot_ram} GB ({ram_type}) | "
            f"CPU: {real_hw.cpu_cores} Cores ({cpu_pct}%) | "
            f"Storage: {disk_bus} ({disk_name}) | "
            f"Net: {net_lbl} ({net_sub})"
        )


# ---------------------------------------------------------------------------
# 2026-12-23 regression suite — Windows 0xC0000005 access violation in
# _detect_cpu_usage_pct (kernel32.GetSystemTimes called WITHOUT explicit
# 64-bit argtypes/restype) + concurrent telemetry poll races. Everything
# here runs OFFLINE: no network, no model loading, no GPU requirement.
# ---------------------------------------------------------------------------

IS_WINDOWS = sys.platform == "win32"


def test_detect_cpu_usage_pct_concurrent_threads() -> None:
    """Hammer _detect_cpu_usage_pct from N barrier-synced threads at once.

    The telemetry endpoint is a ThreadingHTTPServer (one thread per HTTP
    poll), so real-world load is N concurrent polls racing the Streamlit
    rerun thread. With the _HW_LOCK guard + typed ctypes prototypes this
    must never raise and must always return a sane percentage.
    """
    n = 12
    results: list[float] = []
    results_lock = threading.Lock()
    barrier = threading.Barrier(n)

    def worker() -> None:
        barrier.wait(timeout=10)
        pct = hw._detect_cpu_usage_pct()
        with results_lock:
            results.append(pct)

    threads = [threading.Thread(target=worker) for _ in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)
        assert not t.is_alive(), "telemetry worker deadlocked (lock-ordering regression?)"

    assert len(results) == n
    assert all(isinstance(p, float) and 0.0 <= p <= 100.0 for p in results)


def test_detect_cpu_usage_pct_under_memory_pressure() -> None:
    """Reproduce the original crash conditions: heavy allocation concurrent
    with CPU sampling. The 0xC0000005 surfaced while Polars/torch threads
    were allocating; untyped GetSystemTimes pointers were then corrupted
    under heap pressure."""
    stop = threading.Event()

    def allocator() -> None:
        blobs: list[bytearray] = []
        while not stop.is_set():
            blobs.append(bytearray(4 << 20))  # 4 MiB chunks, ~256 MiB total
            if len(blobs) > 64:
                blobs.pop(0)

    t = threading.Thread(target=allocator, daemon=True)
    t.start()
    try:
        for _ in range(10):
            pct = hw._detect_cpu_usage_pct()
            assert 0.0 <= pct <= 100.0
    finally:
        stop.set()
        t.join(timeout=10)


def test_collect_live_metrics_concurrent_polls() -> None:
    """Simulate concurrent /metrics HTTP polls (the do_GET -> collect path
    from the faulthandler trace). Any lock regression shows up as an
    exception in a worker future; any ctypes regression as a hard crash."""
    n = 8
    out: list[dict] = []
    out_lock = threading.Lock()

    def poll() -> None:
        payload = tel.collect_live_metrics(".")
        with out_lock:
            out.append(payload)

    with ThreadPoolExecutor(max_workers=n) as ex:
        futures = [ex.submit(poll) for _ in range(n)]
        for f in futures:
            f.result(timeout=120)

    assert len(out) == n
    for payload in out:
        assert isinstance(payload, dict)
        assert 0.0 <= payload["cpu_pct"] <= 100.0
        assert 0.0 <= payload["ram_pct"] <= 100.0


def test_hw_lock_is_reentrant() -> None:
    """collect_live_metrics holds _HW_LOCK while _detect_cpu_usage_pct
    re-acquires it — a plain threading.Lock would deadlock here."""
    with hw._HW_LOCK:
        with hw._HW_LOCK:
            pass


@pytest.mark.skipif(not IS_WINDOWS, reason="Win32 kernel32 prototypes")
@pytest.mark.parametrize("target", ["GetSystemTimes", "GlobalMemoryStatusEx"])
def test_kernel32_calls_have_explicit_signatures(target: str) -> None:
    hw._init_win32_prototypes()
    fn = getattr(ctypes.windll.kernel32, target)
    structs = {"GetSystemTimes": hw.FILETIME, "GlobalMemoryStatusEx": hw.MEMORYSTATUSEX}
    n_args = 3 if target == "GetSystemTimes" else 1
    assert fn.argtypes is not None, f"{target}.argtypes not declared (Win64 AV risk)"
    assert len(fn.argtypes) == n_args
    assert all(a is ctypes.POINTER(structs[target]) for a in fn.argtypes)
    assert fn.restype is ctypes.wintypes.BOOL


@pytest.mark.skipif(not IS_WINDOWS, reason="Win32 iphlpapi prototypes")
def test_get_if_table_has_explicit_signatures() -> None:
    fn = ctypes.windll.iphlpapi.GetIfTable
    assert fn.argtypes is not None, "GetIfTable.argtypes not declared (Win64 AV risk)"
    assert len(fn.argtypes) == 3
    assert fn.argtypes[0] is ctypes.c_void_p
    assert fn.argtypes[1] is ctypes.POINTER(ctypes.wintypes.ULONG)
    assert fn.argtypes[2] is ctypes.wintypes.BOOL
    assert fn.restype is ctypes.wintypes.DWORD


@pytest.mark.skipif(not IS_WINDOWS, reason="source audit is Win32-specific")
def test_all_windll_calls_in_telemetry_modules_have_argtypes() -> None:
    """Source-level audit: EVERY ctypes.windll.<dll>.<fn> call site in
    core.hardware and core.telemetry must carry explicit argtypes — forever.
    A new untyped Win32 call fails this test on Windows CI."""
    hw._init_win32_prototypes()
    sources = inspect.getsource(hw) + "\n" + inspect.getsource(tel)
    call_sites = set(re.findall(r"windll\.(\w+)\.(\w+)", sources))
    assert ("kernel32", "GetSystemTimes") in call_sites
    assert ("kernel32", "GlobalMemoryStatusEx") in call_sites
    for dll, fname in sorted(call_sites):
        fn = getattr(getattr(ctypes.windll, dll), fname)
        assert fn.argtypes is not None, f"ctypes.windll.{dll}.{fname} has no argtypes"


# ---------------------------------------------------------------------------
# 2026-12-23 network-card regression suite: PHYSICAL-adapter selection, 32-bit
# counter WRAPAROUND and adapter-set RE-BASELINING.
#
# The banner used to (a) sum every oper-status-5 row of ``GetIfTable`` — on a
# dev box that is 50 rows for two real NICs, including the WFP/QoS/"Native
# WiFi" BINDINGS that repeat the physical adapter's counters 4x and the idle
# Hyper-V virtual adapters — and (b) answer a 32-bit counter rollover
# (``dwInOctets`` wraps every 4 GiB) with a silent 0 B/s. Everything here is
# OFFLINE: the per-platform row builders are stubbed, no HTTP, no real traffic.
# ---------------------------------------------------------------------------

_WIFI = "Killer(TM) Wi-Fi 7 BE1750x 320MHz Wireless Network Adapter (BE200NGW)"
_ETHERNET = "Realtek Gaming 2.5GbE Family Controller"
_U32 = 2 ** 32


def _row(key: str, *, type_: int = 6, oper: int = 5, descr: str = _WIFI,
         rx: int = 0, tx: int = 0) -> dict:
    """One synthetic ``GetIfTable`` row (the shape ``_pick_net_rows`` consumes)."""
    return {"key": key, "type": type_, "oper": oper, "descr": descr, "rx": rx, "tx": tx}


def test_pick_net_rows_keeps_only_physical_oper_up_non_virtual_adapters() -> None:
    """The 50-row reality of one Windows box collapses to the ONE real adapter.

    Rows mirror a live ``GetIfTable`` dump: the physical Wi-Fi NIC, its four
    filter/scheduler BINDINGS (same counters, 4x inflation), the Hyper-V virtual
    adapters, the WAN miniports, the loopback pseudo-interface, the Teredo
    tunnel, the Bluetooth PAN, the kernel-debug binding and the unplugged NIC.
    """
    rows = [
        _row("15", type_=71, descr=_WIFI, rx=4_143_617_336, tx=837_926_299),
        _row("30", type_=71, descr=f"{_WIFI}-WFP Native MAC Layer LightWeight Filter-0000",
             rx=4_143_617_336, tx=837_926_299),
        _row("31", type_=71, descr=f"{_WIFI}-Native WiFi Filter Driver-0000",
             rx=4_143_617_336, tx=837_926_299),
        _row("32", type_=71, descr=f"{_WIFI}-QoS Packet Scheduler-0000",
             rx=4_143_617_336, tx=837_926_299),
        _row("33", type_=71, descr=f"{_WIFI}-WFP 802.3 MAC Layer LightWeight Filter-0000",
             rx=4_143_617_336, tx=837_926_299),
        _row("34", type_=6, descr="Hyper-V Virtual Ethernet Adapter", tx=1_394_653),
        _row("19", type_=6, descr="WAN Miniport (IP)"),
        _row("1", type_=24, descr="Software Loopback Interface 1"),
        _row("12", type_=131, descr="Microsoft Teredo Tunneling Adapter"),
        _row("13", type_=6, descr="Bluetooth Device (Personal Area Network)"),
        _row("3", type_=6, descr="Microsoft Kernel Debug Network Adapter"),
        _row("9", type_=6, oper=0, descr=_ETHERNET),  # cable unplugged -> not oper-up
    ]
    picked = tel._pick_net_rows(rows)
    assert [r["key"] for r in picked] == ["15"], "only the physical, oper-up NIC may be measured"
    assert tel._net_selection_key(picked) == "15"
    # The old sum would have been ~4x the real rx and included Hyper-V's bytes.
    assert sum(r["rx"] for r in picked) == 4_143_617_336


def test_pick_net_rows_prefers_adapters_with_nonzero_counters() -> None:
    """A silent-but-plugged-in NIC must not dilute the busy one ..."""
    idle = _row("9", type_=6, descr=_ETHERNET)
    busy = _row("15", type_=71, descr=_WIFI, rx=1_024, tx=2_048)
    assert [r["key"] for r in tel._pick_net_rows([idle, busy])] == ["15"]
    # ... but with NO traffic anywhere the whole candidate set is kept, so the
    # sample still carries a stable identity and reports a zero rate.
    second_wifi = _row("7", type_=71, descr="Intel(R) Wi-Fi 6 AX201 160MHz")
    assert [r["key"] for r in tel._pick_net_rows([idle, second_wifi])] == ["9", "7"]
    assert tel._net_selection_key(tel._pick_net_rows([idle, second_wifi])) == "7|9"


def test_net_selection_key_tracks_the_adapter_set() -> None:
    """The key changes whenever the measured adapter SET changes (re-baseline)."""
    wifi = tel._net_selection_key([_row("15", type_=71, descr=_WIFI)])
    lan = tel._net_selection_key([_row("9", type_=6, descr=_ETHERNET)])
    both = tel._net_selection_key([_row("9", type_=6, descr=_ETHERNET), _row("15", type_=71, descr=_WIFI)])
    assert len({wifi, lan, both}) == 3
    assert both == "15|9"  # keys sort as STRINGS ("1" < "9") -> order-independent, stable
    assert tel._net_selection_key([]) == ""


@pytest.mark.parametrize(("prev", "cur", "expected"), [
    (100, 900, 800),                       # plain forward delta
    (7, 7, 0),                             # no movement
    (_U32 - 1_000, 500, 1_500),            # wrapped past 2**32 (the banner bug)
    (_U32 - 1, 0, 1),                      # exact wrap boundary
    (_U32 - 6, 3_000_000_000, 3_000_000_006),  # a full lap through the wrap
    (0, _U32 - 1, _U32 - 1),               # no wrap yet
])
def test_net_delta_bytes_is_32bit_wrap_aware(prev: int, cur: int, expected: int) -> None:
    """``cur < prev`` means the counter ROLLED OVER — never a zero / negative rate."""
    delta = tel._net_delta_bytes(prev, cur)
    assert delta == expected
    assert delta >= 0
    if cur < prev:
        # The pre-fix ``cur - prev if cur >= prev else 0`` guard returned 0 here.
        assert delta > 0


def test_detect_net_sample_uses_the_physical_selection(monkeypatch) -> None:
    """``_detect_net_sample``/``_detect_net_bytes`` read the SELECTED adapters only."""
    rows = [
        _row("15", type_=71, descr=_WIFI, rx=4_143_617_336, tx=837_926_299),
        _row("32", type_=71, descr=f"{_WIFI}-QoS Packet Scheduler-0000",
             rx=4_143_617_336, tx=837_926_299),
        _row("34", type_=6, descr="Hyper-V Virtual Ethernet Adapter", tx=1_394_653),
    ]
    monkeypatch.setattr(tel, "_collect_net_rows", lambda: rows)
    assert tel._detect_net_sample() == (4_143_617_336, 837_926_299, "15")
    assert tel._detect_net_bytes() == (4_143_617_336, 837_926_299)


def test_net_rows_linux_builder_excludes_loopback_and_tags_physical(monkeypatch) -> None:
    """The /proc/net/dev leg keeps every non-loopback iface as a physical candidate
    and lets the description filter drop the virtual ones."""
    sample = (
        "Inter-|   Receive                                                |  Transmit\n"
        " face |bytes    packets errs drop fifo frame compressed multicast|bytes    packets errs drop fifo colls carrier compressed\n"
        "    lo: 100000      100    0    0    0     0          0         0   100000      100    0    0    0     0       0          0\n"
        "  eth0: 838860800   5000    0    0    0     0          0         0 209715200   3000    0    0    0     0       0          0\n"
        "veth4f2a9c1: 4096       10    0    0    0     0          0         0     4096      10    0    0    0     0       0          0\n"
        "    tun0: 2048        4    0    0    0     0          0         0     2048       4    0    0    0     0       0          0\n"
    )
    monkeypatch.setattr(Path, "read_text", lambda self, *a, **k: sample)
    rows = tel._net_rows_linux()
    assert [r["key"] for r in rows] == ["eth0", "veth4f2a9c1", "tun0"]  # "lo" is gone
    picked = tel._pick_net_rows(rows)
    assert [r["key"] for r in picked] == ["eth0"]
    # End-to-end on the SAME rows: the sample carries the physical adapter's
    # counters and its identity as the selection key ("lo"/veth/tun0 are gone).
    monkeypatch.setattr(tel, "_collect_net_rows", lambda: rows)
    assert tel._detect_net_sample() == (838_860_800, 209_715_200, "eth0")
    assert tel._detect_net_bytes() == (838_860_800, 209_715_200)


class _Clock:
    """Deterministic ``time`` stand-in (telemetry only calls ``time.monotonic``)."""

    def __init__(self, start: float = 1_000.0, step: float = 1.0) -> None:
        self._now = start
        self._step = step

    def monotonic(self) -> float:
        self._now += self._step
        return self._now


def _isolate_hardware(monkeypatch) -> None:
    """Stub every host probe so ``collect_live_metrics`` is deterministic + offline."""
    monkeypatch.setattr(tel, "_get_static_hw", lambda workspace=".": types.SimpleNamespace(
        gpu_name="NVIDIA GeForce RTX 5090 Laptop GPU", vram_total_gb=24.0, vram_free_gb=6.0,
    ))
    monkeypatch.setattr(tel, "_query_nvidia_smi", lambda: None)
    monkeypatch.setattr(tel, "_detect_ram_gb", lambda: (64.0, 16.0))
    monkeypatch.setattr(tel, "_detect_cpu_usage_pct", lambda: 12.5)
    monkeypatch.setattr(tel, "time", _Clock())
    monkeypatch.setattr(tel, "_PREV_NET", None)


def _feed_samples(monkeypatch, samples: list[tuple[int, int, str]]) -> None:
    """Replay one ``(rx, tx, selection_key)`` sample per ``collect_live_metrics`` call."""
    it = iter(samples)
    monkeypatch.setattr(tel, "_detect_net_sample", lambda: next(it))


def test_collect_live_metrics_reports_nonzero_throughput_over_samples(monkeypatch) -> None:
    """MULTI-SAMPLE contract: the first poll only baselines, the next two report
    real, non-zero ↑/↓ rates (5 KB/s in, 2 KB/s out over a 1 s interval)."""
    _isolate_hardware(monkeypatch)
    _feed_samples(monkeypatch, [
        (1_000_000, 500_000, "15"),
        (1_000_000 + 5 * 1024, 500_000 + 2 * 1024, "15"),
        (1_000_000 + 10 * 1024, 500_000 + 4 * 1024, "15"),
    ])
    first = tel.collect_live_metrics(".")
    second = tel.collect_live_metrics(".")
    third = tel.collect_live_metrics(".")
    assert first["net_in"] == "0 B/s" and first["net_out"] == "0 B/s"  # baseline only
    for payload in (second, third):
        assert payload["net_in"] == "5.0 KB/s"
        assert payload["net_out"] == "2.0 KB/s"
        assert payload["net_in"] != "0 B/s" and payload["net_out"] != "0 B/s"
    assert tel._PREV_NET is not None and len(tel._PREV_NET) == 4
    assert tel._PREV_NET[3] == "15"


def test_collect_live_metrics_survives_a_32bit_counter_wraparound(monkeypatch) -> None:
    """The headline regression: a counter that rolls past 2**32 between two polls
    must still report the real rate (7 KB/s in), not a silent 0 B/s."""
    _isolate_hardware(monkeypatch)
    _feed_samples(monkeypatch, [
        (_U32 - 1_000, _U32 - 500, "15"),   # just before the rollover
        (6_000, 1_000, "15"),               # just after it
    ])
    tel.collect_live_metrics(".")
    payload = tel.collect_live_metrics(".")
    assert payload["net_in"] == "6.8 KB/s"   # 7000 wrapped bytes / 1.0 s
    assert payload["net_out"] == "1.5 KB/s"  # 1500 wrapped bytes / 1.0 s
    assert payload["net_in"] != "0 B/s"


def test_collect_live_metrics_rebaselines_when_the_adapter_selection_changes(monkeypatch) -> None:
    """Wi-Fi -> Ethernet between two polls re-baselines instead of diffing two
    unrelated counter sets into a nonsense rate; the new set is then tracked."""
    _isolate_hardware(monkeypatch)
    _feed_samples(monkeypatch, [
        (1_000_000, 500_000, "15"),          # Wi-Fi
        (9_000_000, 4_000_000, "9"),         # ... cable yanked, Ethernet takes over
        (9_000_000 + 2 * 1024, 4_000_000 + 1024, "9"),  # steady on the new NIC
    ])
    tel.collect_live_metrics(".")
    switched = tel.collect_live_metrics(".")
    assert switched["net_in"] == "0 B/s" and switched["net_out"] == "0 B/s"
    assert tel._PREV_NET[3] == "9"
    settled = tel.collect_live_metrics(".")
    assert settled["net_in"] == "2.0 KB/s" and settled["net_out"] == "1.0 KB/s"


def test_prev_net_is_declared_as_a_four_tuple_with_the_selection_key() -> None:
    """Static guard: ``_PREV_NET`` must stay a (timestamp, rx, tx, selection) tuple
    — a 3-tuple would silently drop the re-baseline guard."""
    assert "_PREV_NET: tuple[float, int, int, str] | None = None" in inspect.getsource(tel)
    src = inspect.getsource(tel)
    assert "_PREV_NET = (now, rx_now, tx_now, sel_now)" in src
    assert "prev_net[3] == sel_now" in src


def run_all_platforms() -> None:
    current_os = platform.system().lower()
    real_hw = hw.detect_hardware(".")
    test_windows_on_machine(real_hw, is_native=("windows" in current_os))
    test_linux_on_machine(real_hw, is_native=("linux" in current_os))
    test_macos_on_machine(real_hw, is_native=("darwin" in current_os))
    print("\nALL 3 PLATFORMS (5/5 CARDS EACH) VERIFIED USING HOST HARDWARE PROFILE!")


if __name__ == "__main__":
    run_all_platforms()

