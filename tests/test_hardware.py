"""Offline unit tests for core.hardware — no GPU, network, or live probes required.

Covers the HardwareProfile contract, the cross-platform detectors' output
ranges, and — on Windows — the explicit ctypes prototypes that prevent the
2026-12-23 0xC0000005 access violation in _detect_cpu_usage_pct (the
faulthandler crash: telemetry.do_GET -> collect_live_metrics ->
_detect_cpu_usage_pct -> untyped kernel32.GetSystemTimes).

The 2026-12-23 cold-start work added two contracts that live here too, both
pinned OFFLINE (every subprocess entry point is stubbed, nothing shells out):

* **Fast GPU detection** — ``detect_hardware()`` resolves the GPU through
  ``nvidia-smi`` and must never drag ``torch`` into ``sys.modules``;
* **Persistent static cache** — ``.cache/hardware_profile.json`` round-trips,
  and a warm hit skips PowerShell/WMI/netsh/nvidia-smi entirely while still
  refreshing the live free-RAM / free-disk / CPU numbers.
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes
import dataclasses
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import types
from pathlib import Path

import pytest

import core.hardware as hw
from core.hardware import (
    HardwareProfile,
    _detect_cpu_usage_pct,
    _detect_ram_gb,
    _detect_ram_type,
    recommended_context_size,
)

IS_WINDOWS = sys.platform == "win32"

# The nvidia-smi CSV shape `--query-gpu=name,memory.total,memory.free
# --format=csv,noheader,nounits` produces: MiB, no header, no units.
_NVIDIA_SMI_CSV = "Fake NVIDIA GPU 9090, 24576, 12288"


def _make_profile(**overrides) -> HardwareProfile:
    """A valid HardwareProfile with every field filled; override as needed."""
    defaults = dict(
        tier="entry",
        tier_label="Entry GPU / CPU",
        gpu_name="CPU Only (No CUDA / MPS GPU)",
        vram_total_gb=0.0,
        vram_free_gb=0.0,
        ram_total_gb=16.0,
        ram_free_gb=8.0,
        ram_type="DDR4 Memory",
        cpu_name="Test CPU",
        cpu_cores=4,
        cpu_usage_pct=0.0,
        disk_mount="C:",
        disk_model="TestDisk",
        disk_friendly_name="TestDisk",
        disk_total_gb=512.0,
        disk_free_gb=256.0,
        net_label="Ethernet",
        net_sub="1 Gbps",
        net_tooltip="wired",
        default_max_tokens=256,
        thinking_max_tokens=512,
        slider_max_tokens=2048,
    )
    defaults.update(overrides)
    return HardwareProfile(**defaults)


def test_hardware_profile_is_frozen() -> None:
    profile = _make_profile()
    assert dataclasses.is_dataclass(profile)
    with pytest.raises(dataclasses.FrozenInstanceError):
        profile.tier = "high"  # type: ignore[misc]


def test_detect_ram_gb_returns_sane_pair() -> None:
    total_gb, free_gb = _detect_ram_gb()
    assert total_gb >= 0.0
    assert 0.0 <= free_gb <= max(total_gb, 0.0)


def test_detect_ram_type_returns_nonempty_str() -> None:
    ram_type = _detect_ram_type()
    assert isinstance(ram_type, str)
    assert ram_type  # never empty — worst case falls back to "System Memory"


def test_detect_cpu_usage_pct_returns_clamped_float() -> None:
    for _ in range(3):
        pct = _detect_cpu_usage_pct()
        assert isinstance(pct, float)
        assert 0.0 <= pct <= 100.0


def test_recommended_context_size_caps_by_tier() -> None:
    # entry tier caps at 4096; high tier allows up to 16384
    assert recommended_context_size(4096, _make_profile(tier="entry")) == 4096
    assert recommended_context_size(4096, _make_profile(tier="high")) == 8192


@pytest.mark.skipif(not IS_WINDOWS, reason="Win32 kernel32 prototypes")
def test_win32_prototypes_configured_at_import() -> None:
    assert hw._kernel32 is not None, "_init_win32_prototypes() did not run on Windows"
    k32 = ctypes.windll.kernel32

    gst = k32.GetSystemTimes
    assert gst.argtypes is not None, "GetSystemTimes.argtypes not declared (Win64 AV risk)"
    assert len(gst.argtypes) == 3
    assert all(a is ctypes.POINTER(hw.FILETIME) for a in gst.argtypes)
    assert gst.restype is ctypes.wintypes.BOOL

    gmse = k32.GlobalMemoryStatusEx
    assert gmse.argtypes is not None, "GlobalMemoryStatusEx.argtypes not declared (Win64 AV risk)"
    assert len(gmse.argtypes) == 1
    assert gmse.argtypes[0] is ctypes.POINTER(hw.MEMORYSTATUSEX)
    assert gmse.restype is ctypes.wintypes.BOOL


@pytest.mark.skipif(not IS_WINDOWS, reason="Win32 RLock guard")
def test_hw_lock_is_reentrant_rlock() -> None:
    # telemetry.collect_live_metrics holds _HW_LOCK while
    # _detect_cpu_usage_pct re-acquires it — a plain Lock would deadlock.
    with hw._HW_LOCK:
        with hw._HW_LOCK:
            pass


# ---------------------------------------------------------------------------
# 2026-12-23 cold-start task: nvidia-smi-first GPU detection + the persistent
# static-hardware cache. Everything below is OFFLINE.
# ---------------------------------------------------------------------------


def _stub_nvidia_smi(monkeypatch, csv: str = _NVIDIA_SMI_CSV) -> list:
    """Make ``nvidia-smi`` the only subprocess that "answers"; return the call log.

    ``shutil.which`` is stubbed so the fast path is reachable on hosts without
    an NVIDIA driver, and every OTHER command answers empty — the same trick the
    cross-platform telemetry simulators use.
    """
    calls: list[str] = []

    def _fake_which(name):
        return "C:/fake/nvidia-smi.exe" if str(name) == "nvidia-smi" else None

    def _fake_check_output(cmd, *args, **kwargs):
        joined = " ".join(str(c) for c in cmd)
        calls.append(joined)
        return csv if "nvidia-smi" in joined else ""

    monkeypatch.setattr(hw.shutil, "which", _fake_which)
    monkeypatch.setattr(subprocess, "check_output", _fake_check_output)
    return calls


def _make_live_profile(tmp_path: Path, **overrides) -> HardwareProfile:
    """A profile whose STATIC fields survive ``_validated_cache_entry``.

    The warm path re-checks the snapshot's RAM total and core count against the
    live host (both free to read), so a seeded entry has to carry the real
    values or it is — correctly — rejected as stale.
    """
    ram_total, _ram_free = _detect_ram_gb()
    defaults = dict(
        gpu_name="Fake NVIDIA GPU 9090",
        vram_total_gb=24.0,
        vram_free_gb=12.0,
        ram_total_gb=ram_total if ram_total > 0 else 16.0,
        cpu_cores=os.cpu_count() or 1,
        tier="high",
        tier_label="High-End GPU",
        default_max_tokens=512,
        thinking_max_tokens=2048,
        slider_max_tokens=8192,
    )
    defaults.update(overrides)
    return _make_profile(**defaults)


# --- (a) GPU resolution without importing torch ------------------------------------------


def test_detect_gpu_resolves_via_nvidia_smi_without_importing_torch(monkeypatch) -> None:
    """THE cold-start guard: the NVIDIA fast path never imports torch.

    ``import torch`` costs ~2.4 s and is the single largest line item in a cold
    ``detect_hardware()``. ``torch`` is deleted from ``sys.modules`` for the
    duration so the assertion is meaningful even when an earlier test module
    already imported it (monkeypatch puts it back at teardown).
    """
    calls = _stub_nvidia_smi(monkeypatch)
    monkeypatch.delitem(sys.modules, "torch", raising=False)

    gpu_name, vram_total, vram_free = hw._detect_gpu()

    assert (gpu_name, vram_total, vram_free) == ("Fake NVIDIA GPU 9090", 24.0, 12.0)
    assert "torch" not in sys.modules, "the GPU fast path dragged torch into sys.modules"
    assert len(calls) == 1 and "nvidia-smi" in calls[0]
    # The query must filter fields server-side: a bare `nvidia-smi` dumps the
    # whole table and costs several hundred ms more.
    assert "--query-gpu=name,memory.total,memory.free" in calls[0]
    assert "--format=csv,noheader,nounits" in calls[0]


def test_detect_hardware_end_to_end_uses_nvidia_smi_without_torch(tmp_path, monkeypatch) -> None:
    """Same contract one level up: a full ``detect_hardware()`` stays torch-free."""
    _stub_nvidia_smi(monkeypatch)
    monkeypatch.delitem(sys.modules, "torch", raising=False)

    # An explicit (empty) cache file: the shared default store may already hold a
    # valid snapshot for this host, which would legitimately skip the probe.
    profile = hw.detect_hardware(tmp_path, cache_file=tmp_path / "hw.json")

    assert profile.gpu_name == "Fake NVIDIA GPU 9090"
    assert profile.vram_total_gb == 24.0
    assert profile.tier == "high" and profile.tier_label == "High-End GPU"
    assert "torch" not in sys.modules, "detect_hardware() dragged torch into sys.modules"


def test_detect_gpu_falls_back_to_a_stubbed_torch(monkeypatch) -> None:
    """No nvidia-smi -> the lazy ``import torch`` ladder still works.

    ``sys.modules`` injection (rather than ``patch("torch.cuda....")``) is what
    the hermetic telemetry simulators do too: patching an attribute of a module
    that is not imported yet would import the REAL torch.
    """
    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(
            is_available=lambda: True,
            current_device=lambda: 0,
            get_device_name=lambda _idx=0: "Stub CUDA GPU",
            mem_get_info=lambda _idx=0: (int(6 * 1024**3), int(12 * 1024**3)),
        ),
        backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False)),
    )
    monkeypatch.setattr(hw.shutil, "which", lambda name: None)  # no nvidia-smi at all
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    assert hw._detect_gpu() == ("Stub CUDA GPU", 12.0, 6.0)


def test_query_nvidia_smi_gpu_degrades_on_unreadable_fields(monkeypatch) -> None:
    """A driver answering N/A must not take the whole probe down."""
    _stub_nvidia_smi(monkeypatch, csv="Fake GPU, [Not Supported], 12288")
    assert hw._query_nvidia_smi_gpu() is None  # no usable total -> not a GPU profile

    _stub_nvidia_smi(monkeypatch, csv="Fake GPU, 24576, [Not Supported]")
    assert hw._query_nvidia_smi_gpu() == ("Fake GPU", 24.0, 0.0)  # free degrades to 0

    _stub_nvidia_smi(monkeypatch, csv="")
    assert hw._query_nvidia_smi_gpu() is None


def test_detect_gpu_survives_a_broken_torch_dll(monkeypatch) -> None:
    """The Windows late-import hazard: a loader OSError must degrade, never crash.

    ``import torch`` on a broken/mismatched CUDA wheel raises
    ``FileNotFoundError: Could not find module ...libtorch_global_deps.so`` — an
    ``OSError``, NOT an ``ImportError`` — because ``torch._load_global_deps()``
    only skips the global-deps step when ``platform.system() == "Windows"``.
    Hardware detection sits on the boot path, so it must swallow that.
    """

    class _BrokenFinder:
        def find_spec(self, name, path=None, target=None):
            if name == "torch":
                raise FileNotFoundError("Could not find module 'libtorch_global_deps.so'")
            return None

    monkeypatch.setattr(hw.shutil, "which", lambda name: None)
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    monkeypatch.setattr(sys, "meta_path", [_BrokenFinder(), *list(sys.meta_path)])

    # Neither the DLL hint nor the import may propagate.
    assert hw._detect_gpu() == ("CPU Only (No CUDA / MPS GPU)", 0.0, 0.0)


def test_detect_gpu_survives_a_halted_torch_import(monkeypatch) -> None:
    """``sys.modules['torch'] = None`` (a halted import) -> ImportError -> CPU-only."""
    monkeypatch.setattr(hw.shutil, "which", lambda name: None)
    monkeypatch.setitem(sys.modules, "torch", None)
    assert hw._detect_gpu() == ("CPU Only (No CUDA / MPS GPU)", 0.0, 0.0)


# --- (c) _ensure_torch_dll_path ----------------------------------------------------------


def test_ensure_torch_dll_path_is_safe_on_every_branch(tmp_path, monkeypatch) -> None:
    """The Windows DLL hint must be a no-op-or-swallow on all four failure modes."""
    # 1. torch already imported (or stubbed): immediate return, find_spec untouched.
    seen: list[str] = []
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace())
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: seen.append(name))
    hw._ensure_torch_dll_path()
    assert seen == [], "a stubbed/already-imported torch must short-circuit the DLL hint"

    # 2. find_spec exploding on a broken install (ValueError when __spec__ is unset).
    monkeypatch.delitem(sys.modules, "torch", raising=False)

    def _boom(_name):
        raise ValueError("torch.__spec__ is not set")

    monkeypatch.setattr(importlib.util, "find_spec", _boom)
    hw._ensure_torch_dll_path()  # must not raise

    # 3. spec present but no lib/ directory next to it.
    monkeypatch.setattr(
        importlib.util, "find_spec", lambda _n: types.SimpleNamespace(origin=str(tmp_path / "torch.py"))
    )
    hw._ensure_torch_dll_path()  # must not raise

    # 4. a real lib/ dir, but the loader refuses to register it.
    pkg = tmp_path / "fakepkg"
    (pkg / "lib").mkdir(parents=True)
    monkeypatch.setattr(
        importlib.util, "find_spec", lambda _n: types.SimpleNamespace(origin=str(pkg / "__init__.py"))
    )

    def _refuse(_path):
        raise OSError("add_dll_directory refused")

    if hasattr(os, "add_dll_directory"):
        monkeypatch.setattr(os, "add_dll_directory", _refuse)
        hw._ensure_torch_dll_path()  # must not raise
    else:  # pragma: no cover — non-Windows
        hw._ensure_torch_dll_path()


def test_ensure_torch_dll_path_registers_torch_lib_on_windows(tmp_path, monkeypatch) -> None:
    """Positive path: a resolvable torch/lib is handed to os.add_dll_directory."""
    if not IS_WINDOWS or not hasattr(os, "add_dll_directory"):
        pytest.skip("os.add_dll_directory is Windows-only")

    pkg = tmp_path / "torchpkg"
    (pkg / "lib").mkdir(parents=True)
    registered: list[str] = []
    monkeypatch.setattr(
        importlib.util, "find_spec", lambda _n: types.SimpleNamespace(origin=str(pkg / "__init__.py"))
    )
    monkeypatch.setattr(os, "add_dll_directory", lambda p: registered.append(p) or object())
    monkeypatch.delitem(sys.modules, "torch", raising=False)

    hw._ensure_torch_dll_path()

    assert registered == [str((pkg / "lib").resolve())]


@pytest.mark.skipif(IS_WINDOWS, reason="the non-Windows branch of the guard")
def test_ensure_torch_dll_path_noops_off_windows(monkeypatch) -> None:
    seen: list[str] = []
    monkeypatch.setattr(hw.sys, "platform", "linux")
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: seen.append(name))
    hw._ensure_torch_dll_path()
    assert seen == []


# --- (b) the persistent static-hardware cache --------------------------------------------


def test_hardware_cache_key_is_host_plus_mount() -> None:
    key = hw.hardware_cache_key(".")
    host, sep, mount = key.partition("|")
    assert sep == "|" and host and mount
    assert host == hw._hostname()
    target = Path(".").resolve()
    assert mount == (target.drive or str(target.anchor) or "/")
    # Different hosts OR different volumes never share a snapshot.
    assert hw._key_for("hostA", "C:") != hw._key_for("hostB", "C:")
    assert hw._key_for("hostA", "C:") != hw._key_for("hostA", "D:")


def test_hardware_cache_round_trips_and_invalidates(tmp_path) -> None:
    cache = tmp_path / "hardware_profile.json"
    profile = _make_live_profile(tmp_path)

    hw.set_cached_hardware_entry(profile, workspace_path=tmp_path, cache_file=cache)

    doc = hw.load_hardware_cache(cache)
    assert doc["schema"] == hw.HARDWARE_CACHE_SCHEMA
    key = hw.hardware_cache_key(tmp_path)
    assert key in doc["entries"]

    entry = hw.get_cached_hardware_entry(tmp_path, cache_file=cache)
    assert entry is not None
    for field in hw._STATIC_FIELDS:
        assert entry[field] == getattr(profile, field), field
    assert entry["host"] == hw._hostname()
    assert entry["mount"] == hw._disk_mount_of(Path(tmp_path).resolve())

    # Invalidating drops exactly this entry, and a second call is a no-op.
    assert hw.invalidate_hardware_cache(tmp_path, cache_file=cache) is True
    assert hw.get_cached_hardware_entry(tmp_path, cache_file=cache) is None
    assert hw.invalidate_hardware_cache(tmp_path, cache_file=cache) is False


def test_hardware_cache_keyed_by_host_and_mount(tmp_path) -> None:
    """One document holds one entry per host+MOUNT — and siblings are preserved.

    Two workspaces on the same volume therefore SHARE a snapshot (the static
    hardware of a machine does not depend on which folder you opened), while a
    read-modify-write of one key must never drop another host's entry.
    """
    cache = tmp_path / "hardware_profile.json"
    ws_a, ws_b = tmp_path / "a", tmp_path / "b"
    ws_a.mkdir()
    ws_b.mkdir()

    hw.set_cached_hardware_entry(
        _make_live_profile(ws_a, gpu_name="GPU In A"), workspace_path=ws_a, cache_file=cache
    )
    # Same host AND same mount -> the SAME key, so ws_b is served that snapshot.
    assert hw.hardware_cache_key(ws_a) == hw.hardware_cache_key(ws_b)
    hw.set_cached_hardware_entry(
        _make_live_profile(ws_b, gpu_name="GPU In B"), workspace_path=ws_b, cache_file=cache
    )

    doc = hw.load_hardware_cache(cache)
    assert list(doc["entries"]) == [hw.hardware_cache_key(ws_a)]
    assert hw.get_cached_hardware_entry(ws_b, cache_file=cache)["gpu_name"] == "GPU In B"

    # A foreign host/volume entry survives the next read-modify-write.
    doc["entries"]["OTHERHOST|D:"] = {"gpu_name": "Someone Else's GPU"}
    assert hw.save_hardware_cache(doc, cache) is True
    hw.set_cached_hardware_entry(
        _make_live_profile(ws_a, gpu_name="Refreshed"), workspace_path=ws_a, cache_file=cache
    )
    after = hw.load_hardware_cache(cache)["entries"]
    assert after["OTHERHOST|D:"]["gpu_name"] == "Someone Else's GPU"
    assert after[hw.hardware_cache_key(ws_a)]["gpu_name"] == "Refreshed"

    # save_hardware_cache replaces the whole document wholesale.
    assert hw.save_hardware_cache({"schema": hw.HARDWARE_CACHE_SCHEMA, "entries": {}}, cache) is True
    assert hw.load_hardware_cache(cache)["entries"] == {}
    with pytest.raises(TypeError):
        hw.save_hardware_cache(["not", "a", "dict"], cache)


def _no_subprocesses(monkeypatch) -> list:
    """Tripwire every subprocess entry point; returns the (must stay empty) log."""
    calls: list = []

    def _boom(*args, **kwargs):
        calls.append(str(args[:1] or kwargs))
        raise AssertionError(f"subprocess on a warm cache hit: {args[:1]}")

    monkeypatch.setattr(subprocess, "check_output", _boom)
    monkeypatch.setattr(subprocess, "check_call", _boom)
    monkeypatch.setattr(subprocess, "run", _boom)
    monkeypatch.setattr(subprocess, "Popen", _boom)
    return calls


def test_warm_cache_hit_skips_subprocesses_but_refreshes_live_stats(tmp_path, monkeypatch) -> None:
    """The headline win: zero PowerShell/WMI/netsh/nvidia-smi, live stats still fresh."""
    cache = tmp_path / "hardware_profile.json"
    hw.set_cached_hardware_entry(_make_live_profile(tmp_path), workspace_path=tmp_path, cache_file=cache)

    calls = _no_subprocesses(monkeypatch)

    profile = hw.detect_hardware(tmp_path, cache_file=cache)

    assert calls == [], f"a warm cache hit spawned subprocesses: {calls}"
    # Statics come from the snapshot ...
    assert profile.gpu_name == "Fake NVIDIA GPU 9090"
    assert profile.vram_total_gb == 24.0
    assert profile.tier == "high" and profile.tier_label == "High-End GPU"
    assert profile.default_max_tokens == 512
    assert profile.slider_max_tokens == 8192
    assert profile.disk_mount == hw._disk_mount_of(Path(tmp_path).resolve())
    # ... while the live half is re-measured against THIS host.
    live_total, live_free = _detect_ram_gb()
    if live_total > 0:
        assert profile.ram_total_gb == live_total
    assert abs(profile.ram_free_gb - live_free) < 1.0
    disk = shutil.disk_usage(Path(tmp_path).resolve())
    assert abs(profile.disk_free_gb - round(disk.free / 1024**3, 1)) < 1.0
    assert profile.disk_total_gb == round(disk.total / 1024**3, 1)
    assert 0.0 <= profile.cpu_usage_pct <= 100.0


# --- (b2) macOS warm-cache parity: zero subprocesses on Darwin too -------------------------------
# 2026-12-23 macos-latest CI: the warm-cache tripwire above failed on Darwin
# with THREE recorded spawns — `sysctl -n hw.memsize` twice (cache validation +
# live refresh) and `top -l 2 -n 0` once (CPU sampler) — where Windows and
# Linux warm hits spawn none. The Darwin branches of `_detect_ram_gb` /
# `_detect_cpu_usage_pct` now resolve through os.sysconf / sysctlbyname /
# Mach host_statistics{,64} BEFORE any subprocess fallback. These tests mock
# that Darwin libc layer on ANY host (Windows CI included) and re-pin the
# zero-subprocess contract for both legs of the RAM ladder.


def _mock_darwin_sysconf(monkeypatch, table: dict[str, int]) -> None:
    """Patch ``os.sysconf`` with a fake table (absent on Windows -> raising=False)."""
    monkeypatch.setattr(os, "sysconf", lambda name: table.get(name, -1), raising=False)


def test_warm_cache_hit_on_mocked_darwin_sysconf_spawns_zero_subprocesses(tmp_path, monkeypatch) -> None:
    """A warm hit under a MOCKED Darwin (sysconf-answerable) spawns nothing.

    ``os.sysconf`` answers SC_PHYS_PAGES/SC_AVPHYS_PAGES (16 GiB total; 8 GiB
    available on a Windows/Linux test host, where the Mach leg is unavailable —
    on a real macOS host the Mach HOST_VM_INFO64 leg answers free RAM instead).
    Both legs are subprocess-free, which is the contract under test.
    """
    monkeypatch.setattr(hw.platform, "system", lambda: "Darwin")
    _mock_darwin_sysconf(monkeypatch, {
        "SC_PHYS_PAGES": 1048576,  # 1048576 * 16384 B = 16 GiB
        "SC_AVPHYS_PAGES": 524288,  # 524288 * 16384 B = 8 GiB
        "SC_PAGE_SIZE": 16384,
        "SC_PAGESIZE": 16384,
    })

    cache = tmp_path / "hardware_profile.json"
    hw.set_cached_hardware_entry(_make_live_profile(tmp_path), workspace_path=tmp_path, cache_file=cache)

    calls = _no_subprocesses(monkeypatch)
    profile = hw.detect_hardware(tmp_path, use_cache=True, cache_file=cache)

    assert calls == [], f"a mocked-Darwin warm hit spawned subprocesses: {calls}"
    assert profile.ram_total_gb == 16.0  # the sysconf leg, re-validated against the snapshot
    assert profile.ram_free_gb > 0.0  # re-measured live, never read back from the file
    assert 0.0 <= profile.cpu_usage_pct <= 100.0
    # The snapshot survived validation and still serves the statics.
    assert profile.gpu_name == "Fake NVIDIA GPU 9090"
    assert profile.tier == "high"


def test_warm_cache_hit_on_mocked_darwin_sysctlbyname_spawns_zero_subprocesses(tmp_path, monkeypatch) -> None:
    """The libc fallback leg: sysconf unsupported -> sysctlbyname + Mach seams.

    Mirrors a Darwin host whose libc does not implement SC_PHYS_PAGES /
    SC_AVPHYS_PAGES (``os.sysconf`` raises ValueError, exactly what CPython
    raises for names missing from ``sysconf_names``): total RAM must come from
    ``sysctlbyname("hw.memsize")`` (32 GiB here) and free RAM from the Mach
    HOST_VM_INFO64 counters, with zero subprocesses — the `sysctl` / `vm_stat`
    / `top` fallbacks stay tripwired and must never fire.
    """
    monkeypatch.setattr(hw.platform, "system", lambda: "Darwin")

    def _unsupported(name: str) -> int:
        raise ValueError(f"sysconf name not supported: {name}")

    monkeypatch.setattr(os, "sysconf", _unsupported, raising=False)
    monkeypatch.setattr(hw, "_macos_sysctl_int", lambda name: 32 * 1024 ** 3 if name == "hw.memsize" else None)
    # (free, speculative, inactive) pages = 6 GiB at the 16384-byte default page size.
    monkeypatch.setattr(hw, "_macos_vm_page_counts", lambda: (262144, 0, 131072))
    # Two-shot CPU sampler seam: cumulative ticks advancing per call (user, system, idle, nice).
    counter = {"n": 0}

    def _fake_ticks():
        n = counter["n"]
        counter["n"] = n + 1
        return (1_000_000 + 80 * n, 400_000 + 10 * n, 9_000_000 + 900 * n, 0)

    monkeypatch.setattr(hw, "_macos_cpu_ticks", _fake_ticks)

    cache = tmp_path / "hardware_profile.json"
    hw.set_cached_hardware_entry(_make_live_profile(tmp_path), workspace_path=tmp_path, cache_file=cache)

    calls = _no_subprocesses(monkeypatch)
    profile = hw.detect_hardware(tmp_path, use_cache=True, cache_file=cache)

    assert calls == [], f"a mocked-Darwin warm hit spawned subprocesses: {calls}"
    assert profile.ram_total_gb == 32.0  # the sysctlbyname("hw.memsize") leg
    assert profile.ram_free_gb == 6.0  # (262144 + 0 + 131072) pages * 16384 B
    assert 0.0 <= profile.cpu_usage_pct <= 100.0


def test_darwin_ram_ladder_falls_back_to_subprocesses_when_libc_goes_dark(monkeypatch) -> None:
    """Last-resort leg: no sysconf, no sysctlbyname, no Mach -> the legacy spawns.

    The fast paths must DEGRADE, not break: with every libc seam dark, the
    macOS RAM ladder still answers through `sysctl` + `vm_stat` subprocesses
    (pre-2026-12-23 behavior), parsed exactly as before.
    """
    monkeypatch.setattr(hw.platform, "system", lambda: "Darwin")

    def _unsupported(name: str) -> int:
        raise ValueError(f"sysconf name not supported: {name}")

    monkeypatch.setattr(os, "sysconf", _unsupported, raising=False)
    monkeypatch.setattr(hw, "_macos_sysctl_int", lambda name: None)
    monkeypatch.setattr(hw, "_macos_vm_page_counts", lambda: None)

    spawned: list = []

    def _fake_check_output(cmd, *a, **k):
        spawned.append(list(cmd))
        if cmd[0] == "sysctl":
            return "34359738368\n"  # 32 GiB in bytes
        if cmd[0] == "vm_stat":
            # No "page size of" line -> the legacy 16384 default kicks in.
            return "Pages free: 65536\nPages speculative: 0\nPages inactive: 196608\n"
        return ""

    monkeypatch.setattr(subprocess, "check_output", _fake_check_output)

    total, free = _detect_ram_gb()
    assert (total, free) == (32.0, 4.0)  # (65536 + 0 + 196608) pages * 16384 B = 4 GiB
    assert spawned == [["sysctl", "-n", "hw.memsize"], ["vm_stat"]]


def test_warm_cache_hit_never_reads_live_fields_back(tmp_path, monkeypatch) -> None:
    """The cache stores STATICS ONLY — utilization can never be served stale."""
    cache = tmp_path / "hardware_profile.json"
    stale = _make_live_profile(tmp_path, cpu_usage_pct=99.0, ram_free_gb=0.1, disk_free_gb=0.1)
    hw.set_cached_hardware_entry(stale, workspace_path=tmp_path, cache_file=cache)

    entry = hw.get_cached_hardware_entry(tmp_path, cache_file=cache)
    assert entry is not None
    for live_field in ("ram_free_gb", "disk_free_gb", "disk_total_gb", "cpu_usage_pct"):
        assert live_field not in entry, f"{live_field} must not be snapshotted"

    profile = hw.detect_hardware(tmp_path, cache_file=cache)
    assert profile.cpu_usage_pct != 99.0 or _detect_cpu_usage_pct() == 99.0
    assert profile.ram_free_gb != 0.1 or _detect_ram_gb()[1] == 0.1


def test_warm_cache_hit_is_orders_of_magnitude_faster_than_a_probe(tmp_path, monkeypatch) -> None:
    """A cold probe is simulated as 1 s of work; a warm hit must not pay any of it."""
    cache = tmp_path / "hardware_profile.json"
    hw.set_cached_hardware_entry(_make_live_profile(tmp_path), workspace_path=tmp_path, cache_file=cache)

    def _slow_probe(target, mount):
        time.sleep(1.0)
        raise AssertionError("a warm cache hit must never re-probe")

    monkeypatch.setattr(hw, "_probe_static", _slow_probe)

    started = time.perf_counter()
    hw.detect_hardware(tmp_path, cache_file=cache)
    elapsed = time.perf_counter() - started

    assert elapsed < 0.25, f"warm cache hit took {elapsed * 1000:.1f} ms"


def test_cold_cache_probes_once_then_writes_a_valid_document(tmp_path, monkeypatch) -> None:
    """Cache miss -> exactly one probe -> a schema-valid, JSON-clean document."""
    cache = tmp_path / "hardware_profile.json"
    probes: list[str] = []
    canned = {
        "gpu_name": "Probed GPU",
        "vram_total_gb": 8.0,
        "vram_free_gb": 2.0,
        "ram_total_gb": _detect_ram_gb()[0] or 16.0,
        "ram_type": "DDR5 Memory",
        "cpu_name": "Probed CPU",
        "cpu_cores": os.cpu_count() or 1,
        "disk_model": "NVMe Gen4",
        "disk_friendly_name": "Probed SSD",
        "net_label": "Ethernet 1G",
        "net_sub": "Connected: 1 Gbps",
        "net_tooltip": "wired",
        "tier": "mid",
        "default_max_tokens": 384,
        "thinking_max_tokens": 1024,
        "slider_max_tokens": 4096,
    }

    def _fake_probe(target, mount):
        probes.append(mount)
        return dict(canned)

    monkeypatch.setattr(hw, "_probe_static", _fake_probe)

    first = hw.detect_hardware(tmp_path, cache_file=cache)
    assert probes == [hw._disk_mount_of(Path(tmp_path).resolve())]
    assert (first.gpu_name, first.tier, first.tier_label) == ("Probed GPU", "mid", "Mid-Range GPU")
    assert (first.default_max_tokens, first.thinking_max_tokens, first.slider_max_tokens) == (384, 1024, 4096)

    doc = json.loads(cache.read_text(encoding="utf-8"))
    assert doc["schema"] == hw.HARDWARE_CACHE_SCHEMA
    assert set(hw._STATIC_FIELDS) <= set(doc["entries"][hw.hardware_cache_key(tmp_path)])

    # Second call is served from disk: the probe must not run again.
    second = hw.detect_hardware(tmp_path, cache_file=cache)
    assert len(probes) == 1
    assert second.gpu_name == first.gpu_name
    assert second.vram_total_gb == first.vram_total_gb


def test_corrupt_cache_file_is_ignored_and_rewritten(tmp_path, monkeypatch) -> None:
    cache = tmp_path / "hardware_profile.json"
    cache.write_text("{ this is not json", encoding="utf-8")
    monkeypatch.setattr(
        hw, "_probe_static", lambda target, mount: dict(_STATIC_SNAPSHOT := {
            "gpu_name": "Recovered GPU", "vram_total_gb": 0.0, "vram_free_gb": 0.0,
            "ram_total_gb": _detect_ram_gb()[0] or 16.0, "ram_type": "System Memory",
            "cpu_name": "CPU", "cpu_cores": os.cpu_count() or 1,
            "disk_model": "Workspace", "disk_friendly_name": "Workspace",
            "net_label": "Network", "net_sub": "Live Traffic", "net_tooltip": "tip",
            "tier": "entry", "default_max_tokens": 256, "thinking_max_tokens": 512,
            "slider_max_tokens": 2048,
        })
    )

    profile = hw.detect_hardware(tmp_path, cache_file=cache)

    assert profile.gpu_name == "Recovered GPU"
    assert json.loads(cache.read_text(encoding="utf-8"))["schema"] == hw.HARDWARE_CACHE_SCHEMA


def test_partial_and_stale_snapshots_force_a_reprobe(tmp_path, monkeypatch) -> None:
    """A missing field or a changed RAM total must never be served from cache."""
    cache = tmp_path / "hardware_profile.json"
    monkeypatch.setattr(
        hw,
        "_probe_static",
        lambda target, mount: {
            "gpu_name": "Reprobe GPU", "vram_total_gb": 24.0, "vram_free_gb": 1.0,
            "ram_total_gb": _detect_ram_gb()[0] or 16.0, "ram_type": "DDR5 Memory",
            "cpu_name": "CPU", "cpu_cores": os.cpu_count() or 1,
            "disk_model": "NVMe", "disk_friendly_name": "SSD",
            "net_label": "Wi-Fi", "net_sub": "Connected", "net_tooltip": "tip",
            "tier": "high", "default_max_tokens": 512, "thinking_max_tokens": 2048,
            "slider_max_tokens": 8192,
        },
    )

    # A PARTIAL entry (one static field missing) is rejected.
    hw.save_hardware_cache(
        {
            "schema": hw.HARDWARE_CACHE_SCHEMA,
            "entries": {hw.hardware_cache_key(tmp_path): {"gpu_name": "Partial GPU"}},
        },
        cache,
    )
    assert hw.detect_hardware(tmp_path, cache_file=cache).gpu_name == "Reprobe GPU"

    # A COMPLETE entry whose RAM total no longer matches the host is rejected.
    live_total = _detect_ram_gb()[0]
    hw.save_hardware_cache(
        {
            "schema": hw.HARDWARE_CACHE_SCHEMA,
            "entries": {
                hw.hardware_cache_key(tmp_path): {
                    field: (live_total + 8.0 if field == "ram_total_gb" else _default_static(field))
                    for field in hw._STATIC_FIELDS
                }
            },
        },
        cache,
    )
    assert hw.detect_hardware(tmp_path, cache_file=cache).gpu_name == "Reprobe GPU"

    # A FOREIGN schema version is rejected outright.
    hw.save_hardware_cache({"schema": hw.HARDWARE_CACHE_SCHEMA - 1, "entries": {}}, cache)
    assert hw.get_cached_hardware_entry(tmp_path, cache_file=cache) is None


def _default_static(field: str):
    """A plausible value for any static field (used to build synthetic snapshots)."""
    return {
        "gpu_name": "Cached GPU", "vram_total_gb": 24.0, "vram_free_gb": 1.0,
        "ram_total_gb": _detect_ram_gb()[0] or 16.0, "ram_type": "DDR5 Memory",
        "cpu_name": "CPU", "cpu_cores": os.cpu_count() or 1,
        "disk_model": "NVMe", "disk_friendly_name": "SSD",
        "net_label": "Wi-Fi", "net_sub": "Connected", "net_tooltip": "tip",
        "tier": "high", "default_max_tokens": 512, "thinking_max_tokens": 2048,
        "slider_max_tokens": 8192,
    }[field]


def test_use_cache_false_always_reprobes_and_rewrites(tmp_path, monkeypatch) -> None:
    cache = tmp_path / "hardware_profile.json"
    probes: list[str] = []

    def _probe(target, mount):
        probes.append(mount)
        return dict(_default_static(f) for f in ()) or {
            name: _default_static(name) for name in hw._STATIC_FIELDS
        }

    monkeypatch.setattr(hw, "_probe_static", _probe)

    hw.detect_hardware(tmp_path, cache_file=cache)
    hw.detect_hardware(tmp_path, cache_file=cache, use_cache=False)  # forced re-probe
    hw.refresh_hardware_cache(tmp_path, cache_file=cache)  # ... same via the helper
    assert len(probes) == 3

    # And a warm hit right after is served from the snapshot it just wrote.
    hw.detect_hardware(tmp_path, cache_file=cache)
    assert len(probes) == 3


def test_hardware_cache_survives_an_unwritable_store(tmp_path) -> None:
    """An unwritable .cache must slow the boot, never break it.

    The cache file's parent is a REGULAR FILE, so neither the read nor the atomic
    mkstemp can succeed on any platform (a POSIX chmod bit is not honoured by
    Windows ACLs, which would make the test host-dependent).
    """
    blocker = tmp_path / "not_a_directory"
    blocker.write_text("", encoding="utf-8")
    unwritable = blocker / "hardware_profile.json"

    # Must not raise, and must still return a fully populated, live profile.
    result = hw.detect_hardware(tmp_path, cache_file=unwritable)

    assert result.tier in hw._TIER_BUDGETS
    assert result.gpu_name and result.cpu_name
    assert 0.0 <= result.cpu_usage_pct <= 100.0
    assert not unwritable.exists(), "a failed write must not leave a half-written cache"
    # And the failure is contained: the store is still readable (as empty).
    assert hw.load_hardware_cache(unwritable) == {}


def test_fast_cpu_sampler_stays_bounded_and_never_blocks_for_long() -> None:
    """The sleep-free sampler: bounded 0-100, and far cheaper than the two-shot."""
    hw._fast_cpu_usage_pct(min_window_s=0.0)  # warm the baseline
    time.sleep(0.03)
    pct = hw._fast_cpu_usage_pct(min_window_s=0.01)
    assert pct is None or 0.0 <= pct <= 100.0

    started = time.perf_counter()
    for _ in range(20):
        hw._fast_cpu_usage_pct(min_window_s=0.0)
    assert time.perf_counter() - started < 0.5, "the sleep-free sampler must not sleep"

    # A too-fresh window declines instead of returning noise, and _live_cpu_pct
    # then reuses the last reading rather than paying the two-shot sampler.
    assert hw._fast_cpu_usage_pct(min_window_s=60.0) is None
    assert 0.0 <= hw._live_cpu_pct() <= 100.0
