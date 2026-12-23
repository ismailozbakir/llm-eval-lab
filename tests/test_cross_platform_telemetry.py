from __future__ import annotations

import ctypes
import ctypes.wintypes
import inspect
import json
import platform
import re
import sys
import threading
import types
import urllib.error
import urllib.request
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


def _fake_torch_module(
    *,
    cuda_available: bool,
    gpu_name: str = "",
    vram_free_gb: float = 0.0,
    vram_total_gb: float = 0.0,
    mps_available: bool = False,
) -> types.SimpleNamespace:
    """A stand-in ``torch`` module for the simulated-platform tests.

    Injected with ``patch.dict(sys.modules, {"torch": fake})`` so the Linux/macOS
    simulators stay HERMETIC. ``patch("torch.cuda.is_available", ...)`` used to
    trigger a REAL ``import torch``, which is unsafe here for two independent
    reasons:

    1. **It crashes on Windows.** ``torch._load_global_deps()`` early-returns only
       when ``platform.system() == "Windows"``; these tests patch that to
       ``"Linux"``/``"Darwin"`` BEFORE the import, so torch walks its POSIX branch
       and asks for ``libtorch_global_deps.so`` — a name that does not exist on
       Windows (the wheel ships ``torch_global_deps.dll``) — and
       ``ctypes.CDLL`` raises ``FileNotFoundError: Could not find module ...``.
       That is an ``OSError``, not an ``ImportError``, so it is not caught by the
       loader fallback either. On ``master`` the bug stayed hidden purely because
       the session-scoped ``real_hw`` fixture imported torch early, while
       ``platform.system`` was still the real ``"Windows"``; making
       ``detect_hardware()`` skip torch (nvidia-smi fast path) unmasked it.
    2. **It costs ~2.4 s** per simulated test — on the exact path the lazy-import
       refactor exists to keep free.

    A ``SimpleNamespace`` is enough: ``core.hardware._detect_gpu`` only touches
    ``torch.cuda.{is_available,current_device,get_device_name,mem_get_info}`` and
    ``torch.backends.mps.is_available``. It also keeps
    ``_ensure_torch_dll_path()`` a no-op, since that helper bails out as soon as
    ``torch`` is already present in ``sys.modules``.
    """

    return types.SimpleNamespace(
        cuda=types.SimpleNamespace(
            is_available=lambda: cuda_available,
            current_device=lambda: 0,
            get_device_name=lambda _idx=0: gpu_name,
            mem_get_info=lambda _idx=0: (int(vram_free_gb * 1024**3), int(vram_total_gb * 1024**3)),
        ),
        backends=types.SimpleNamespace(
            mps=types.SimpleNamespace(is_available=lambda: mps_available),
        ),
    )


def test_simulated_platform_probes_never_import_real_torch() -> None:
    """Regression guard for the root cause documented on :func:`_fake_torch_module`.

    ``_detect_gpu()`` must resolve the GPU through the injected stub — never by
    importing the real torch under a patched ``platform.system``, which raises
    ``FileNotFoundError`` on Windows (wrong native-library filename) and would
    take the whole simulated suite down with it.
    """
    fake = _fake_torch_module(cuda_available=True, gpu_name="Stub Sim GPU", vram_total_gb=12.0, vram_free_gb=3.0)
    with (
        patch("platform.system", return_value="Linux"),
        patch.dict(sys.modules, {"torch": fake}),
        patch("shutil.which", return_value=None),  # no nvidia-smi -> force the torch ladder
        patch("subprocess.check_output", side_effect=lambda *a, **k: ""),
    ):
        gpu_name, vram_total, vram_free = hw._detect_gpu()
        # Asserted INSIDE the context: patch.dict restores sys.modules on exit.
        assert sys.modules.get("torch") is fake, "the real torch module was imported by a simulated probe"
    assert (gpu_name, vram_total, vram_free) == ("Stub Sim GPU", 12.0, 3.0)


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

    # Hermetic torch stub (see _fake_torch_module): patch("torch.cuda....") would
    # import the REAL torch under a patched platform.system, which raises
    # FileNotFoundError on Windows and costs ~2.4 s.
    fake_torch = _fake_torch_module(
        cuda_available=real_hw.vram_total_gb > 0,
        gpu_name=real_hw.gpu_name,
        vram_free_gb=real_hw.vram_free_gb,
        vram_total_gb=real_hw.vram_total_gb,
    )

    with (
        patch("platform.system", return_value="Linux"),
        patch.dict(sys.modules, {"torch": fake_torch}),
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

    # Hermetic torch stub — same rationale as in test_linux_on_machine.
    fake_torch = _fake_torch_module(cuda_available=False, mps_available=True)

    with (
        patch("platform.system", return_value="Darwin"),
        patch.dict(sys.modules, {"torch": fake_torch}),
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
         rx: int = 0, tx: int = 0, bits: int = tel._NET_COUNTER_BITS_64) -> dict:
    """One synthetic interface row (the shape ``_pick_net_rows`` consumes)."""
    return {"key": key, "type": type_, "oper": oper, "descr": descr, "rx": rx, "tx": tx,
            "bits": bits}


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
    """32-bit counters: ``cur < prev`` means ROLLED OVER — never 0 / negative."""
    delta = tel._net_delta_bytes(prev, cur, tel._NET_COUNTER_BITS_32)
    assert delta == expected
    assert delta >= 0
    if cur < prev:
        # The pre-fix ``cur - prev if cur >= prev else 0`` guard returned 0 here.
        assert delta > 0


@pytest.mark.parametrize(("prev", "cur", "expected"), [
    (1_000, 900, 0),                     # a 64-bit decrease = adapter/stat RESET
    (_U32 * 8 + 500, 300, 0),            # ... even far past the 32-bit range
    (5_000, 9_000, 4_000),               # plain forward delta
    (34_411_923_002, 34_411_925_002, 2_000),  # the real Wi-Fi 7 counter range
])
def test_net_delta_bytes_clamps_a_64bit_decrease(prev: int, cur: int, expected: int) -> None:
    """64-bit counters NEVER wrap: applying the 32-bit rule would invent ~4 GiB.

    A decrease on a 64-bit counter means the adapter (or its statistics) was
    reset, so the delta is clamped to 0 and the reader re-baselines instead of
    reporting phantom traffic.
    """
    assert tel._net_delta_bytes(prev, cur, tel._NET_COUNTER_BITS_64) == expected
    # The default width is 64 (GetIfTable2 / procfs / netstat).
    assert tel._net_delta_bytes(prev, cur) == expected


def test_detect_net_sample_uses_the_physical_selection(monkeypatch) -> None:
    """``_detect_net_sample``/``_detect_net_bytes`` read the SELECTED adapters only."""
    rows = [
        _row("15", type_=71, descr=_WIFI, rx=4_143_617_336, tx=837_926_299),
        _row("32", type_=71, descr=f"{_WIFI}-QoS Packet Scheduler-0000",
             rx=4_143_617_336, tx=837_926_299),
        _row("34", type_=6, descr="Hyper-V Virtual Ethernet Adapter", tx=1_394_653),
    ]
    # The legacy v1 rows carry 32-bit counters; the width must travel with them.
    rows = [_row("15", type_=71, descr=_WIFI, rx=4_143_617_336, tx=837_926_299,
                 bits=tel._NET_COUNTER_BITS_32),
            _row("32", type_=71, descr=f"{_WIFI}-QoS Packet Scheduler-0000",
                 rx=4_143_617_336, tx=837_926_299, bits=tel._NET_COUNTER_BITS_32),
            _row("34", type_=6, descr="Hyper-V Virtual Ethernet Adapter", tx=1_394_653,
                 bits=tel._NET_COUNTER_BITS_32)]
    monkeypatch.setattr(tel, "_collect_net_rows", lambda: rows)
    assert tel._detect_net_sample() == (4_143_617_336, 837_926_299, "15", 32)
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
    assert tel._detect_net_sample() == (838_860_800, 209_715_200, "eth0", 64)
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


def _feed_samples(monkeypatch, samples: list[tuple[int, int, str, int]]) -> None:
    """Replay one ``(rx, tx, selection_key, counter_bits)`` sample per poll call."""
    it = iter(samples)
    monkeypatch.setattr(tel, "_detect_net_sample", lambda: next(it))


def test_collect_live_metrics_reports_nonzero_throughput_over_samples(monkeypatch) -> None:
    """MULTI-SAMPLE contract: the first poll only baselines, the next two report
    real, non-zero ↑/↓ rates (5 KB/s in, 2 KB/s out over a 1 s interval)."""
    _isolate_hardware(monkeypatch)
    _feed_samples(monkeypatch, [
        (1_000_000, 500_000, "15", 64),
        (1_000_000 + 5 * 1024, 500_000 + 2 * 1024, "15", 64),
        (1_000_000 + 10 * 1024, 500_000 + 4 * 1024, "15", 64),
    ])
    first = tel.collect_live_metrics(".")
    second = tel.collect_live_metrics(".")
    third = tel.collect_live_metrics(".")
    assert first["net_in"] == "0 B/s" and first["net_out"] == "0 B/s"  # baseline only
    for payload in (second, third):
        assert payload["net_in"] == "5.0 KB/s"
        assert payload["net_out"] == "2.0 KB/s"
        assert payload["net_in"] != "0 B/s" and payload["net_out"] != "0 B/s"
    assert tel._PREV_NET is not None and len(tel._PREV_NET) == 5
    assert tel._PREV_NET[3] == "15" and tel._PREV_NET[4] == 64


def test_collect_live_metrics_survives_a_32bit_counter_wraparound(monkeypatch) -> None:
    """The headline regression: a counter that rolls past 2**32 between two polls
    must still report the real rate (7 KB/s in), not a silent 0 B/s."""
    _isolate_hardware(monkeypatch)
    _feed_samples(monkeypatch, [
        (_U32 - 1_000, _U32 - 500, "15", 32),   # just before the rollover (v1 path)
        (6_000, 1_000, "15", 32),               # just after it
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
        (1_000_000, 500_000, "15", 64),                    # Wi-Fi
        (9_000_000, 4_000_000, "9", 64),                   # ... cable yanked, Ethernet takes over
        (9_000_000 + 2 * 1024, 4_000_000 + 1024, "9", 64),  # steady on the new NIC
    ])
    tel.collect_live_metrics(".")
    switched = tel.collect_live_metrics(".")
    assert switched["net_in"] == "0 B/s" and switched["net_out"] == "0 B/s"
    assert tel._PREV_NET[3] == "9"
    settled = tel.collect_live_metrics(".")
    assert settled["net_in"] == "2.0 KB/s" and settled["net_out"] == "1.0 KB/s"


def test_prev_net_is_declared_as_a_five_tuple_with_selection_and_width() -> None:
    """Static guard: ``_PREV_NET`` must stay a (timestamp, rx, tx, selection, bits)
    tuple — a 3/4-tuple would silently drop a re-baseline guard."""
    assert "_PREV_NET: tuple[float, int, int, str, int] | None = None" in inspect.getsource(tel)
    src = inspect.getsource(tel)
    assert "_PREV_NET = (now, rx_now, tx_now, sel_now, bits_now)" in src
    assert "prev_net[3] == sel_now" in src
    assert "prev_net[4] == bits_now" in src


# ---------------------------------------------------------------------------
# 2026-12-23 (part 2): 64-bit GetIfTable2 sampling — MIB_IF_ROW2 parsing, live
# rate calculation from 64-bit counters, and the fallback to the legacy 32-bit
# GetIfTable when GetIfTable2 returns a non-zero error code.
#
# The legacy v1 path is lossy on a modern adapter in TWO ways measured on this
# host: its DWORD counters had wrapped EIGHT laps (true cumulative rx
# 34,411,923,002 vs the 21,032,459 remainder v1 reported) and its
# INTERNAL_IF_OPER_STATUS reported the live Wi-Fi 7 card as "Unknown" (5)
# instead of Up (1). GetIfTable2 fixes both. Everything below is OFFLINE: a
# synthetic MIB_IF_TABLE2 buffer stands in for the OS-allocated one.
# ---------------------------------------------------------------------------

# Kept alive for the whole session: the fake API hands out a raw address, so the
# buffer must never be garbage-collected while a test parses it.
_LIVE_TABLE2_BUFFERS: list = []


def _if_table2_buffer(specs: list[dict]):
    """Build an in-memory ``MIB_IF_TABLE2`` (NumEntries + rows at +8 bytes)."""
    stride = ctypes.sizeof(tel._MIB_IF_ROW2)
    buf = ctypes.create_string_buffer(tel._MIB_IF_TABLE2_HEADER_BYTES + len(specs) * stride)
    ctypes.cast(buf, ctypes.POINTER(ctypes.wintypes.ULONG)).contents.value = len(specs)
    base = ctypes.addressof(buf) + tel._MIB_IF_TABLE2_HEADER_BYTES
    for i, spec in enumerate(specs):
        row = tel._MIB_IF_ROW2.from_address(base + i * stride)
        row.InterfaceIndex = int(spec.get("index", 0))
        row.Type = int(spec.get("type", 6))
        row.OperStatus = int(spec.get("oper_status", tel._IF_OPER_STATUS_UP))
        row.InterfaceAndOperStatusFlags = int(spec.get("flags", 0x05))
        row.Description = str(spec.get("descr", _WIFI))
        row.InOctets = int(spec.get("rx", 0))
        row.OutOctets = int(spec.get("tx", 0))
    _LIVE_TABLE2_BUFFERS.append(buf)
    return buf


def _stub_get_if_table2(monkeypatch, specs: list[dict] | None, *, rc: int = 0) -> list:
    """Point ``tel._get_if_table2`` at a synthetic table; returns the freed-ptr log.

    ``specs=None`` simulates a FAILED call (non-zero ``rc``): the out-parameter is
    left NULL, exactly like the real API on error.
    """
    freed: list[int] = []
    monkeypatch.setattr(tel, "_free_mib_table", lambda ptr: freed.append(int(ptr.value or 0)))
    if specs is None:
        monkeypatch.setattr(tel, "_get_if_table2", lambda out_ref: rc)
        return freed
    buf = _if_table2_buffer(specs)
    addr = ctypes.addressof(buf)

    def _fake(out_ref):
        # Write the table address through the byref() out-parameter.
        ctypes.cast(out_ref, ctypes.POINTER(ctypes.c_void_p))[0] = addr
        return rc

    monkeypatch.setattr(tel, "_get_if_table2", _fake)
    return freed


# A slice of the real 50-row table: the live physical Wi-Fi 7 card, its three
# filter/scheduler BINDINGS (same counters, must be rejected), the Hyper-V
# virtual adapter, the physically-disconnected Realtek and the loopback.
_V2_TABLE = [
    {"index": 15, "type": 71, "oper_status": 1, "flags": 0x05, "descr": _WIFI,
     "rx": 34_411_923_002, "tx": 847_519_818},
    {"index": 30, "type": 71, "oper_status": 1, "flags": 0x02,
     "descr": f"{_WIFI}-WFP Native MAC Layer LightWeight Filter-0000",
     "rx": 34_411_923_002, "tx": 847_519_818},
    {"index": 32, "type": 71, "oper_status": 1, "flags": 0x02,
     "descr": f"{_WIFI}-QoS Packet Scheduler-0000",
     "rx": 34_411_923_002, "tx": 847_519_818},
    {"index": 34, "type": 6, "oper_status": 1, "flags": 0x00,
     "descr": "Hyper-V Virtual Ethernet Adapter", "rx": 0, "tx": 1_407_373},
    {"index": 9, "type": 6, "oper_status": 2, "flags": 0x15, "descr": _ETHERNET},
    {"index": 1, "type": 24, "oper_status": 1, "flags": 0x00,
     "descr": "Software Loopback Interface 1"},
]


def test_get_if_table2_row_parsing_keeps_full_64bit_counters(monkeypatch) -> None:
    """The 64-bit win: a counter past 2**32 survives the parse intact.

    v1 could only ever report ``rx % 2**32`` (21 MB here) — eight laps of
    history silently discarded — so the parsed value MUST differ from that.
    """
    _stub_get_if_table2(monkeypatch, _V2_TABLE)
    rows = {r["key"]: r for r in tel._net_rows_windows_if_table2()}
    wifi = rows["15"]
    assert wifi["rx"] == 34_411_923_002, "the 64-bit InOctets must not be truncated"
    assert wifi["rx"] > _U32, "the fixture must exercise the past-2**32 range"
    assert wifi["rx"] % _U32 != wifi["rx"], "v1 would have reported only this remainder"
    assert wifi["tx"] == 847_519_818
    assert wifi["bits"] == tel._NET_COUNTER_BITS_64
    assert wifi["type"] == 71 and wifi["descr"] == _WIFI
    # The header offset matters: reading rows from +0 yields garbage keys.
    assert set(rows) == {"15", "30", "32", "34", "9", "1"}


def test_get_if_table2_rows_feed_the_existing_physical_selector(monkeypatch) -> None:
    """The v2 rows flow through ``_pick_net_rows`` UNCHANGED and select ONE adapter."""
    _stub_get_if_table2(monkeypatch, _V2_TABLE)
    monkeypatch.setattr(tel.platform, "system", lambda: "Windows")
    rows = tel._collect_net_rows()
    assert all(r["bits"] == 64 for r in rows)
    picked = tel._pick_net_rows(rows)
    assert [r["key"] for r in picked] == ["15"], (
        "filter bindings / Hyper-V / downed Realtek / loopback must all be rejected"
    )
    assert tel._detect_net_sample() == (34_411_923_002, 847_519_818, "15", 64)


@pytest.mark.parametrize(("if_oper_status", "expected_internal"), [
    (1, 1),   # Up           -> usable
    (4, 5),   # Unknown      -> usable (the v1 "Unknown" convention)
    (2, 0),   # Down         -> rejected
    (3, 0),   # Testing      -> rejected
    (5, 0),   # DORMANT on v2 — but 5 means "Unknown" on the v1 path!
    (6, 0),   # NotPresent   -> rejected
    (7, 0),   # LowerLayerDown -> rejected
])
def test_get_if_table2_oper_status_is_normalized_per_enum(if_oper_status: int,
                                                          expected_internal: int) -> None:
    """The two paths use DIFFERENT enums for the same field.

    ``MIB_IF_ROW2.OperStatus`` is IF_OPER_STATUS (1=Up .. 5=Dormant) while the
    legacy ``MIB_IFROW.dwOperStatus`` is INTERNAL_IF_OPER_STATUS (1=Up ..
    5=Unknown). ``_pick_net_rows`` filters on {1, 5}, so a raw v2 Dormant(5)
    would be mistaken for "Unknown" and a downed adapter could slip in — the
    normalization maps Up/Unknown through and everything else to an unusable 0.
    """
    assert tel._normalize_if_oper_status(if_oper_status) == expected_internal


def test_get_if_table2_dormant_adapter_is_never_selected(monkeypatch) -> None:
    """End-to-end guard for the enum collision: a Dormant(5) card is rejected."""
    _stub_get_if_table2(monkeypatch, [
        {"index": 15, "type": 71, "oper_status": 5, "descr": _WIFI, "rx": 9_000_000},
        {"index": 9, "type": 6, "oper_status": 2, "descr": _ETHERNET},
    ])
    monkeypatch.setattr(tel.platform, "system", lambda: "Windows")
    assert tel._pick_net_rows(tel._collect_net_rows()) == []
    assert tel._detect_net_sample() == (0, 0, "", 64)


def test_get_if_table2_parses_interface_and_oper_status_flags(monkeypatch) -> None:
    """``InterfaceAndOperStatusFlags`` (8 packed BOOLEAN:1 members) is exposed."""
    _stub_get_if_table2(monkeypatch, _V2_TABLE)
    rows = {r["key"]: r for r in tel._net_rows_windows_if_table2()}
    assert rows["15"]["flags"] & tel._IF_ROW_FLAG_HARDWARE_INTERFACE
    assert rows["15"]["flags"] & tel._IF_ROW_FLAG_CONNECTOR_PRESENT
    assert not rows["15"]["flags"] & tel._IF_ROW_FLAG_NOT_MEDIA_CONNECTED
    assert rows["30"]["flags"] & tel._IF_ROW_FLAG_FILTER_INTERFACE  # a binding, not a NIC
    assert rows["9"]["flags"] & tel._IF_ROW_FLAG_NOT_MEDIA_CONNECTED  # cable out
    assert rows["15"]["oper_status"] == tel._IF_OPER_STATUS_UP


def test_get_if_table2_frees_the_os_allocated_buffer(monkeypatch) -> None:
    """No leak: GetIfTable2 allocates the table, so FreeMibTable MUST run.

    At one poll per 2.5 s a leaked ~68 KB table would burn ~1.6 MB/minute.
    """
    freed = _stub_get_if_table2(monkeypatch, _V2_TABLE)
    assert tel._net_rows_windows_if_table2()
    assert freed, "FreeMibTable was never called — the table buffer leaks every poll"
    assert len(freed) == 1 and freed[0] != 0


def test_get_if_table2_nonzero_error_falls_back_to_get_if_table(monkeypatch) -> None:
    """A non-zero GetIfTable2 error code degrades to the legacy 32-bit path.

    The banner must keep working where v2 is unavailable (pre-Vista, a locked
   -down host, a driver that rejects the call) — at the cost of the 32-bit wrap.
    """
    v1_calls: list[int] = []
    freed = _stub_get_if_table2(monkeypatch, None, rc=5)  # ERROR_ACCESS_DENIED
    monkeypatch.setattr(tel, "_net_rows_windows",
                        lambda: (v1_calls.append(1), [_row("15", type_=71, descr=_WIFI,
                                                           rx=21_032_459, tx=1_000,
                                                           bits=tel._NET_COUNTER_BITS_32)])[1])
    monkeypatch.setattr(tel.platform, "system", lambda: "Windows")

    assert tel._net_rows_windows_if_table2() == []
    rows = tel._collect_net_rows()
    assert v1_calls == [1], "the legacy GetIfTable must take over"
    assert rows[0]["bits"] == tel._NET_COUNTER_BITS_32
    assert tel._detect_net_sample() == (21_032_459, 1_000, "15", 32)
    assert freed == [], "nothing to free when the table was never allocated"


def test_get_if_table2_missing_api_falls_back_to_get_if_table(monkeypatch) -> None:
    """``_get_if_table2 is None`` (pre-Vista / non-Windows) -> legacy path, no crash."""
    monkeypatch.setattr(tel, "_get_if_table2", None)
    monkeypatch.setattr(tel, "_free_mib_table", None)
    assert tel._net_rows_windows_if_table2() == []


def test_live_rate_is_calculated_from_64bit_counters(monkeypatch) -> None:
    """Live rate math on the 64-bit path, at the real Wi-Fi 7 counter magnitude.

    Two polls 1 s apart, 2 MB apart in rx: the rate must be ~2.0 MB/s and the
    recorded sample must carry width 64.
    """
    _isolate_hardware(monkeypatch)
    base_rx, base_tx = 34_411_923_002, 847_519_818  # past 2**32, like the real card
    _feed_samples(monkeypatch, [
        (base_rx, base_tx, "15", 64),
        (base_rx + 2 * 1024 * 1024, base_tx + 512 * 1024, "15", 64),
        (base_rx + 4 * 1024 * 1024, base_tx + 1024 * 1024, "15", 64),
    ])
    first = tel.collect_live_metrics(".")
    second = tel.collect_live_metrics(".")
    third = tel.collect_live_metrics(".")
    assert first["net_in"] == "0 B/s"            # the first poll only baselines
    for payload in (second, third):
        assert payload["net_in"] == "2.0 MB/s"
        assert payload["net_out"] == "512.0 KB/s"  # 512 KiB stays in the KB/s band
    assert tel._PREV_NET == (tel._PREV_NET[0], base_rx + 4 * 1024 * 1024,
                             base_tx + 1024 * 1024, "15", 64)


def test_live_rate_rebaselines_when_the_counter_width_changes(monkeypatch) -> None:
    """A v2 -> v1 fallback mid-session re-baselines instead of differencing a
    64-bit total against a wrapped 32-bit remainder."""
    _isolate_hardware(monkeypatch)
    _feed_samples(monkeypatch, [
        (34_411_923_002, 847_519_818, "15", 64),   # GetIfTable2
        (21_032_459, 1_000, "15", 32),             # ... v2 failed, legacy v1 took over
        (21_032_459 + 4096, 1_000 + 2048, "15", 32),  # steady on the v1 path
    ])
    tel.collect_live_metrics(".")
    switched = tel.collect_live_metrics(".")
    assert switched["net_in"] == "0 B/s" and switched["net_out"] == "0 B/s"
    assert tel._PREV_NET[4] == 32
    settled = tel.collect_live_metrics(".")
    assert settled["net_in"] == "4.0 KB/s" and settled["net_out"] == "2.0 KB/s"


@pytest.mark.skipif(not IS_WINDOWS, reason="Win32 iphlpapi prototypes")
def test_get_if_table2_and_free_mib_table_have_explicit_signatures() -> None:
    """The same Win64 ABI rule as GetIfTable: untyped pointers corrupt under x64.

    GetIfTable2 takes a SINGLE out-parameter (PMIB_IF_TABLE2*) — handing it the
    v1 three-argument shape is an immediate 0xC0000005 access violation.
    """
    get2 = ctypes.windll.iphlpapi.GetIfTable2
    assert get2.argtypes == [ctypes.POINTER(ctypes.c_void_p)]
    assert get2.restype is ctypes.wintypes.DWORD
    free_fn = ctypes.windll.iphlpapi.FreeMibTable
    assert free_fn.argtypes == [ctypes.c_void_p]
    assert free_fn.restype is None


# ---------------------------------------------------------------------------
# 2026-12-23 (part 3): the BROWSER-SIDE freeze — st.iframe renders the banner
# into a SANDBOXED srcdoc iframe whose origin is "null" (or the Streamlit page
# origin http://localhost:8501), so its fetch() to http://127.0.0.1:<port>/metrics
# is CROSS-ORIGIN, and the loopback target additionally trips Chromium's Private
# Network Access preflight. Without Access-Control-Allow-Origin +
# Access-Control-Allow-Private-Network on BOTH the OPTIONS preflight and the
# GET, Chromium/Edge discard the response; the banner's ``catch (e) {}`` then
# swallowed the failure silently and the Wi-Fi 7 card stayed frozen at
# "0 B/s" even though collect_live_metrics() reported live rates in bare
# Python. Everything below drives the REAL ThreadingHTTPServer over a real
# socket (stubbed metrics — fast, deterministic, offline) and pins the banner
# HTML's poller contract (2 s cadence, surfaced errors, clean URL embed).
# ---------------------------------------------------------------------------

_STUB_METRICS = {
    "gpu_util_str": "0%", "gpu_pct": 75.0, "vram_pct_str": "75%",
    "ram_pct_str": "25%", "ram_pct": 25.0, "cpu_pct_str": "13%", "cpu_pct": 12.5,
    "disk_val": "100 GB Free", "disk_pct_str": "80%", "disk_pct": 80.4,
    "net_in": "6.9 KB/s", "net_out": "1.2 KB/s",
}

# Servers booted by the CORS suite — shut down by the fixture below so the
# session doesn't leak listening sockets between tests.
_STARTED_SERVERS: list = []


@pytest.fixture
def stub_telemetry_servers():
    """Tear down every telemetry server the CORS/banner suite booted."""
    yield
    while _STARTED_SERVERS:
        srv = _STARTED_SERVERS.pop()
        srv.shutdown()
        srv.server_close()


def _http(url: str, method: str = "GET", timeout: float = 15.0):
    """One raw HTTP exchange -> (status, lowercased headers, body bytes).

    Plain urllib: the SAME wire-level contract Chromium's fetch() enforcement
    checks, with no browser and no extra dependency. HTTPError (4xx/5xx) still
    carries the response headers, which is exactly what the 404-CORS test needs.
    """
    req = urllib.request.Request(url, method=method)
    try:
        resp = urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as exc:
        resp = exc
    with resp:
        return resp.status, {k.lower(): v for k, v in resp.headers.items()}, resp.read()


def _start_stub_telemetry_server(monkeypatch) -> str:
    """Boot the REAL telemetry server with stubbed metrics; return its URL.

    ``collect_live_metrics`` is patched at the MODULE level, so the handler's
    late-bound global lookup picks up the stub (the endpoint answers instantly
    with the fixed payload). ``_TELEMETRY_URL`` is forced to None so a fresh
    server binds even if an earlier test cached one, and the server class is
    wrapped so the fixture can shut it down afterwards.
    """
    monkeypatch.setattr(tel, "_TELEMETRY_URL", None)
    monkeypatch.setattr(tel, "_get_static_hw", lambda ws: None)
    monkeypatch.setattr(tel, "collect_live_metrics", lambda ws: dict(_STUB_METRICS))
    real_server_cls = tel.ThreadingHTTPServer

    class _RecordingServer(real_server_cls):
        def __init__(self, server_address, handler_class):
            super().__init__(server_address, handler_class)
            _STARTED_SERVERS.append(self)

    monkeypatch.setattr(tel, "ThreadingHTTPServer", _RecordingServer)
    url = tel.ensure_telemetry_server(".")
    assert re.fullmatch(r"http://127\.0\.0\.1:\d+/metrics", url or ""), f"bad telemetry URL: {url!r}"
    # Singleton: repeated calls (Streamlit reruns / poller restarts) never move
    # the port — the URL embedded in the banner always matches the live server.
    assert tel.ensure_telemetry_server(".") == url
    return url


def test_telemetry_server_options_preflight_returns_cors_and_pna_grant(
    monkeypatch, stub_telemetry_servers
) -> None:
    """OPTIONS (the CORS + Private Network Access preflight) -> 204 + full grant.

    Chromium sends this OPTIONS — carrying ``Access-Control-Request-Private-
    Network: true`` — before the real GET when the sandboxed banner iframe
    (origin "null" / the localhost page) fetches the 127.0.0.1 endpoint. The
    preflight is only accepted when the answer carries ALL FOUR headers; checked
    on the /metrics URL AND on the server root (the preflight targets whatever
    URL the page fetches).
    """
    url = _start_stub_telemetry_server(monkeypatch)
    root = url[: -len("/metrics")] + "/"
    for target in (url, root):
        status, headers, body = _http(target, method="OPTIONS")
        assert status == 204, f"{target}: preflight must be 2xx, got {status}"
        assert headers.get("access-control-allow-origin") == "*", target
        methods = headers.get("access-control-allow-methods", "")
        assert "GET" in methods and "OPTIONS" in methods, target
        assert headers.get("access-control-allow-headers") == "*", target
        assert headers.get("access-control-allow-private-network") == "true", target
        assert body == b""


def test_telemetry_server_get_metrics_returns_cors_and_pna_grant(
    monkeypatch, stub_telemetry_servers
) -> None:
    """GET /metrics -> 200 JSON WITH ``Access-Control-Allow-Origin: *`` and
    ``Access-Control-Allow-Private-Network: true`` — the headers the sandboxed
    srcdoc banner iframe needs for Chromium/Edge to accept the response and
    update #net-out / #net-in. Every poll must be granted (the banner fires one
    every 2 s), so two consecutive polls are checked."""
    url = _start_stub_telemetry_server(monkeypatch)
    for _ in range(2):
        status, headers, body = _http(url)
        assert status == 200
        assert headers.get("access-control-allow-origin") == "*"
        assert headers.get("access-control-allow-private-network") == "true"
        assert headers.get("content-type") == "application/json"
        assert headers.get("cache-control") == "no-store"
        payload = json.loads(body)
        assert payload["net_in"] == "6.9 KB/s" and payload["net_out"] == "1.2 KB/s"


def test_telemetry_server_404_also_carries_the_cors_grant(
    monkeypatch, stub_telemetry_servers
) -> None:
    """Even the error path must be READABLE cross-origin: a 404 without the
    grant dies opaquely inside the browser's CORS layer instead of surfacing
    in the banner card's tooltip."""
    url = _start_stub_telemetry_server(monkeypatch)
    status, headers, _ = _http(url.replace("/metrics", "/nope"))
    assert status == 404
    assert headers.get("access-control-allow-origin") == "*"
    assert headers.get("access-control-allow-private-network") == "true"


def _app_module():
    """``app.py`` as a module — the same lazy bridge as tests/test_app_version.py.

    ``main()`` is ``__name__``-guarded, so importing app.py only runs the light
    top level (constants + defs); reuses ``sys.modules["app"]`` once any other
    module has loaded it.
    """
    mod = sys.modules.get("app")
    if mod is not None:
        return mod
    import importlib.util

    spec = importlib.util.spec_from_file_location("app", Path(__file__).resolve().parents[1] / "app.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["app"] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception:
        sys.modules.pop("app", None)
        raise
    return mod


def test_render_hardware_banner_embeds_the_active_telemetry_url(
    monkeypatch, stub_telemetry_servers
) -> None:
    """The banner HTML embeds the LIVE server URL cleanly — exactly once, in the
    ``const TELEMETRY_URL = "..."`` assignment — and that URL actually answers
    over the wire with the CORS + PNA grant the iframe's fetch() requires.

    Also pins the poller contract that keeps #net-out / #net-in alive in
    Chromium/Edge: the 2-second cadence, the DOM ids the updater writes to, and
    a catch block that SURFACES failures (tooltip + glyph) instead of the old
    silent ``catch (e) {}`` that froze the Wi-Fi card at 0 B/s.
    """
    url = _start_stub_telemetry_server(monkeypatch)
    app = _app_module()

    captured: list[str] = []
    # The banner's two runtime dependencies: the server URL (point it at the
    # live stub server) and st.iframe (capture the HTML instead of rendering).
    monkeypatch.setattr(app, "ensure_telemetry_server", lambda ws: url)
    monkeypatch.setattr(app.st, "iframe", lambda html, **kw: captured.append(html))
    # Fully offline banner render: stub the (cached) hardware profile so the
    # test never depends on the host's NIC/GPU inventory.
    monkeypatch.setattr(
        app, "get_hardware_profile",
        lambda: hw.HardwareProfile(
            tier="high", tier_label="High", gpu_name="NVIDIA GeForce RTX 5090 Laptop GPU",
            vram_total_gb=24.0, vram_free_gb=6.0, ram_total_gb=64.0, ram_free_gb=16.0,
            ram_type="DDR5", cpu_name="Intel Core Ultra 9 275HX", cpu_cores=24,
            cpu_usage_pct=12.5, disk_mount="C:", disk_model="NVMe",
            disk_friendly_name="Samsung 990 Pro", disk_total_gb=2000.0, disk_free_gb=1000.0,
            net_label="Wi-Fi 7", net_sub="Connected: Killer Wi-Fi 7", net_tooltip="wireless",
            default_max_tokens=256, thinking_max_tokens=512, slider_max_tokens=2048,
        ),
    )
    app._render_hardware_banner()

    assert len(captured) == 1, "the banner must render exactly one st.iframe"
    banner = captured[0]
    # Clean single embedding of the ACTIVE url ...
    assert banner.count(url) == 1
    assert f'const TELEMETRY_URL = "{url}";' in banner
    assert 'TELEMETRY_URL = "";' not in banner
    # ... and that URL is the live stub server's: a plain GET answers 200 with
    # the grant the iframe's fetch() requires (the whole point of the fix).
    status, headers, body = _http(url)
    assert status == 200
    assert headers.get("access-control-allow-origin") == "*"
    assert headers.get("access-control-allow-private-network") == "true"
    assert json.loads(body)["net_in"] == "6.9 KB/s"
    # Poller contract: 2-second cadence + the DOM ids it writes to.
    assert "setInterval(refreshHw, 2000);" in banner
    for dom_id in ("net-in", "net-out", "net-card", "net-status"):
        assert f'id="{dom_id}"' in banner, f"missing #{dom_id} hook in the banner"
    assert 'setText("net-in", d.net_in);' in banner
    assert 'setText("net-out", d.net_out);' in banner
    # Failures are SURFACED, never swallowed: the catch block must call
    # setNetStatus(...) (card tooltip + glyph), not sit empty.
    assert re.search(r"catch\s*\(e\)\s*\{[^{}]*setNetStatus\(", banner), (
        "the fetch catch block must surface the error via setNetStatus(...)"
    )
    assert "} catch (e) {}" not in banner


# ---------------------------------------------------------------------------
# Live Monitor toggle persistence (core.telemetry.load/save_live_monitor_pref)
# + the 60-second network sparkline in the hardware banner (2026-12-23 UX).
# Everything below is OFFLINE: tmp_path stores, monkeypatched module globals,
# and the captured st.iframe HTML — no browser, no network, no real prefs.
# ---------------------------------------------------------------------------


def test_ui_prefs_default_path_points_at_the_project_cache() -> None:
    """No-arg pref calls resolve to <project root>/.cache/ui_prefs.json."""
    assert tel._PROJECT_ROOT == Path(__file__).resolve().parents[1]
    assert tel._UI_PREFS_FILE == tel._PROJECT_ROOT / ".cache" / "ui_prefs.json"


def test_load_live_monitor_pref_defaults_true_when_missing(tmp_path: Path) -> None:
    """A first launch (no prefs file yet) must default the monitor to ON."""
    assert tel.load_live_monitor_pref(path=tmp_path / "ui_prefs.json") is True


def test_load_live_monitor_pref_defaults_true_on_corrupt_json(tmp_path: Path) -> None:
    """Garbage / non-object / keyless payloads degrade to True — never crash.

    The prefs file is a UX convenience, not a hard dependency: a corrupt store
    (truncated write, hand edit, legacy shape) must not stop the app from
    starting with its historical default.
    """
    corrupt = tmp_path / "ui_prefs.json"
    corrupt.write_text("{ this is not JSON !!", encoding="utf-8")
    assert tel.load_live_monitor_pref(path=corrupt) is True
    corrupt.write_text("[1, 2, 3]", encoding="utf-8")  # valid JSON, wrong shape
    assert tel.load_live_monitor_pref(path=corrupt) is True
    corrupt.write_text(json.dumps({"something_else": 1}), encoding="utf-8")
    assert tel.load_live_monitor_pref(path=corrupt) is True
    corrupt.write_text(json.dumps({"live_monitor": "yes please"}), encoding="utf-8")
    assert tel.load_live_monitor_pref(path=corrupt) is True
    corrupt.write_text("", encoding="utf-8")  # empty file == corrupt
    assert tel.load_live_monitor_pref(path=corrupt) is True


def test_live_monitor_pref_roundtrip_persists_false_then_true(tmp_path: Path) -> None:
    """save -> load round-trips both states; the writer is atomic + leaves no debris."""
    prefs = tmp_path / "ui_prefs.json"
    tel.save_live_monitor_pref(False, path=prefs)
    assert tel.load_live_monitor_pref(path=prefs) is False
    assert json.loads(prefs.read_text(encoding="utf-8"))["live_monitor"] is False
    tel.save_live_monitor_pref(True, path=prefs)
    assert tel.load_live_monitor_pref(path=prefs) is True
    # mkstemp + os.replace: after a successful save only the prefs file itself
    # remains in the directory (no .tmp debris from the atomic write).
    assert [p.name for p in prefs.parent.iterdir()] == ["ui_prefs.json"]


def test_save_live_monitor_pref_creates_dirs_and_preserves_foreign_keys(tmp_path: Path) -> None:
    """The store is a shared JSON object: nested dirs are created on demand and
    sibling keys (future UI prefs) survive a toggle write."""
    prefs = tmp_path / "nested" / "ui_prefs.json"
    tel.save_live_monitor_pref(False, path=prefs)
    data = json.loads(prefs.read_text(encoding="utf-8"))
    assert data == {"live_monitor": False}
    data["theme"] = "sky"
    prefs.write_text(json.dumps(data), encoding="utf-8")
    tel.save_live_monitor_pref(True, path=prefs)
    data = json.loads(prefs.read_text(encoding="utf-8"))
    assert data["live_monitor"] is True
    assert data["theme"] == "sky"


def test_live_monitor_pref_default_path_is_monkeypatchable(monkeypatch, tmp_path: Path) -> None:
    """The no-arg path is resolved at CALL time from tel._UI_PREFS_FILE, so the
    real app wiring (load on startup / save on toggle) is exercisable offline."""
    monkeypatch.setattr(tel, "_UI_PREFS_FILE", tmp_path / "ui_prefs.json")
    assert tel.load_live_monitor_pref() is True   # missing file -> default ON
    tel.save_live_monitor_pref(False)             # user turns the monitor off
    assert tel.load_live_monitor_pref() is False
    assert (tmp_path / "ui_prefs.json").exists()
    tel.save_live_monitor_pref(True)              # ... and back on again
    assert tel.load_live_monitor_pref() is True


def test_live_monitor_toggle_wired_to_the_persistence_helpers() -> None:
    """app.py wiring: init_session_state seeds show_hw_monitor from
    load_live_monitor_pref(), and render_sidebar() persists every toggle change
    via save_live_monitor_pref() so the choice survives app restarts."""
    app = _app_module()
    assert "load_live_monitor_pref()" in inspect.getsource(app.init_session_state)
    assert "save_live_monitor_pref(show_hw)" in inspect.getsource(app.render_sidebar)


def _stub_banner_hw() -> hw.HardwareProfile:
    """A fully-filled Wi-Fi-7 profile — the banner test never touches the host's
    NIC/GPU inventory (same stub values as the telemetry-URL test)."""
    return hw.HardwareProfile(
        tier="high", tier_label="High", gpu_name="NVIDIA GeForce RTX 5090 Laptop GPU",
        vram_total_gb=24.0, vram_free_gb=6.0, ram_total_gb=64.0, ram_free_gb=16.0,
        ram_type="DDR5", cpu_name="Intel Core Ultra 9 275HX", cpu_cores=24,
        cpu_usage_pct=12.5, disk_mount="C:", disk_model="NVMe",
        disk_friendly_name="Samsung 990 Pro", disk_total_gb=2000.0, disk_free_gb=1000.0,
        net_label="Wi-Fi 7", net_sub="Connected: Killer Wi-Fi 7", net_tooltip="wireless",
        default_max_tokens=256, thinking_max_tokens=512, slider_max_tokens=2048,
    )


def _stub_banner_html(monkeypatch, url: str) -> str:
    """Render ``_render_hardware_banner`` fully offline; return the iframe HTML.

    Same stubbing pattern as test_render_hardware_banner_embeds_the_active_
    telemetry_url: live stub server URL + captured st.iframe + cached hardware
    profile.
    """
    app = _app_module()
    captured: list[str] = []
    monkeypatch.setattr(app, "ensure_telemetry_server", lambda ws: url)
    monkeypatch.setattr(app.st, "iframe", lambda html, **kw: captured.append(html))
    monkeypatch.setattr(app, "get_hardware_profile", lambda: _stub_banner_hw())
    app._render_hardware_banner()
    assert len(captured) == 1, "the banner must render exactly one st.iframe"
    return captured[0]


def test_render_hardware_banner_embeds_the_net_sparkline(
    monkeypatch, stub_telemetry_servers
) -> None:
    """The rightmost Network card carries the compact inline SVG sparkline.

    Pins the DOM contract of the 2026-12-23 UX addition: the <svg> root,
    both direction polylines, the gradient area fill under download, and the
    tiny peak readout — all INSIDE #net-card, with the theme's layout rules
    (inlined into the iframe from assets/style_state_blue_sky_amber.css) so
    the row fits the fixed 160px banner without overflow or clipping.
    """
    url = _start_stub_telemetry_server(monkeypatch)
    banner = _stub_banner_html(monkeypatch, url)
    for dom_id in ("net-sparkline", "net-rx-line", "net-tx-line", "net-rx-area", "net-peak"):
        assert f'id="{dom_id}"' in banner, f"missing #{dom_id} in the banner"
    assert 'viewBox="0 0 150 40"' in banner
    assert 'fill="url(#net-rx-grad)"' in banner
    # The sparkline lives inside the rightmost #net-card (document order).
    assert banner.index('id="net-card"') < banner.index('id="net-sparkline"')
    # The stylesheet inlined into the iframe carries the sparkline layout rules
    # (the CSS file is read at render time, so this also proves the theme file
    # was updated in sync with app.py).
    assert ".hw-spark-box" in banner and ".hw-net-mid" in banner
    # 2026-12-23 follow-up (screenshot catch): the peak readout is a compact
    # header row ABOVE the SVG — it must come first in document order, and its
    # CSS rule must NOT float absolutely over the canvas again (the old chip
    # sat directly on the graph's upper peaks).
    assert banner.index('id="net-peak"') < banner.index('id="net-sparkline"'), (
        "#net-peak must be a header row ABOVE #net-sparkline in document order"
    )
    peak_rule = re.search(r"\.hw-net-peak\s*\{(.*?)\}", banner, re.S)
    assert peak_rule is not None, ".hw-net-peak rule missing from the inlined theme"
    assert "position: absolute" not in peak_rule.group(1), (
        "#net-peak must stay a header row above the SVG — never an overlay"
    )
    # Flat idle baseline: the server-rendered polylines/area start flat on the
    # baseline (y = SPARK_H - SPARK_PAD_B = 38) — the clean idle look before
    # the first sample arrives, whenever the feed is down, and right after the
    # Live Monitor toggle is switched back on.
    assert 'points="0,38 150,38"' in banner


def test_render_hardware_banner_sparkline_uses_a_30_sample_ring_buffer(
    monkeypatch, stub_telemetry_servers
) -> None:
    """Fixed 15-slot ring buffers (rxHist/txHist, zero-filled) fed by the
    EXISTING 2 s poll — zero extra HTTP requests — auto-scaled to the rolling
    peak with the tiny \"30s peak: ...\" readout."""
    url = _start_stub_telemetry_server(monkeypatch)
    banner = _stub_banner_html(monkeypatch, url)
    # Ring-buffer contract: fixed capacity 30 (~60 s at the 2 s cadence),
    # zero-initialized FIFO with shift-on-overflow.
    assert "const SPARK_N = 15;" in banner
    assert "const rxHist = new Array(SPARK_N).fill(0);" in banner
    assert "const txHist = new Array(SPARK_N).fill(0);" in banner
    assert "if (hist.length > SPARK_N) hist.shift();" in banner
    # Samples piggyback the existing /metrics poll: net_in (download ↓) -> rx,
    # net_out (upload ↑) -> tx, then one re-render of the SVG.
    assert "ringPush(rxHist, parseNetRate(d.net_in));" in banner
    assert "ringPush(txHist, parseNetRate(d.net_out));" in banner
    assert "renderSpark();" in banner
    # Auto-scaling to the rolling peak (peak 0 -> flat baseline via the same
    # code path) + the tiny "60s peak: ..." readout.
    assert "const scale = peak > 0 ? scaleBase / peak : 0;" in banner
    assert '"30s peak: "' in banner
    # ZERO extra HTTP requests: exactly one poller (2 s cadence) and exactly
    # one fetch call site in the whole document — the sparkline shares it.
    assert banner.count("setInterval(") == 1
    assert "setInterval(refreshHw, 2000);" in banner
    assert banner.count("fetch(") == 1


def run_all_platforms() -> None:
    current_os = platform.system().lower()
    real_hw = hw.detect_hardware(".")
    test_windows_on_machine(real_hw, is_native=("windows" in current_os))
    test_linux_on_machine(real_hw, is_native=("linux" in current_os))
    test_macos_on_machine(real_hw, is_native=("darwin" in current_os))
    print("\nALL 3 PLATFORMS (5/5 CARDS EACH) VERIFIED USING HOST HARDWARE PROFILE!")


if __name__ == "__main__":
    run_all_platforms()

