"""Offline unit tests for core.hardware — no GPU, network, or mocks required.

Covers the HardwareProfile contract, the cross-platform detectors' output
ranges, and — on Windows — the explicit ctypes prototypes that prevent the
2026-12-23 0xC0000005 access violation in _detect_cpu_usage_pct (the
faulthandler crash: telemetry.do_GET -> collect_live_metrics ->
_detect_cpu_usage_pct -> untyped kernel32.GetSystemTimes).
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes
import dataclasses
import sys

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
