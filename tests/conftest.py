"""Shared pytest fixtures for the llm-eval-lab test suite.

Provides session- and test-level fixtures without modifying test modules:
    real_hw   -- `hw.HardwareProfile` of the host machine, detected once per
                 test session (hardware probing spawns subprocesses, so it is
                 deliberately expensive).
    is_native -- True when the current host OS is the platform under test,
                 i.e. the test exercises the NATIVE telemetry path; False
                 otherwise, in which case the test exercises its SIMULATED
                 path. The three platform tests share this single fixture
                 name, so the expected OS is resolved from the requesting
                 test's own name (see `_NATIVE_OS_BY_TEST`).
"""
from __future__ import annotations

import platform
import sys
from pathlib import Path

import pytest

# --- sys.path bootstrap ------------------------------------------------------
# conftest.py is imported by pytest before any test module, so the project
# root must be made importable here (regardless of the invocation cwd) for
# `core.*` to resolve.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import core.hardware as hw  # noqa: E402

# Not (2026-12-19): `test_core_real.py` and `test_runner_stream.py` are now
# pytest-native modules (converted from script suites), so a plain
# `uv run pytest` collects and runs ALL test modules with a single command.
# They remain runnable standalone via `uv run python tests/<name>.py`, which
# delegates to pytest.main(). No collect_ignore is needed anymore.


@pytest.fixture(scope="session")
def real_hw() -> hw.HardwareProfile:
    """Host hardware profile, detected once and shared across the session.

    Mirrors the `hw.detect_hardware(".")` call used by `run_all_platforms()`
    in script mode, but anchored to the project root so that the disk mount
    and telemetry results do not depend on the cwd pytest is invoked from.
    """
    return hw.detect_hardware(str(PROJECT_ROOT))


# Platform each cross-platform telemetry test targets: the test runs its
# native path only when the host OS matches; otherwise it runs simulated.
_NATIVE_OS_BY_TEST = {
    "test_windows_on_machine": "windows",
    "test_linux_on_machine": "linux",
    "test_macos_on_machine": "darwin",
}


def _resolve_is_native(base_name: str) -> bool:
    """Pure logic behind the `is_native` fixture (split out for testability)."""
    target_os = _NATIVE_OS_BY_TEST.get(base_name)
    if target_os is None:
        return False  # unknown test -> simulated path, which is always safe
    return platform.system().lower() == target_os


@pytest.fixture
def is_native(request) -> bool:
    """True iff the host OS matches the platform the requesting test targets."""
    base_name = request.node.name.split("[", 1)[0]  # strip parametrize suffix
    return _resolve_is_native(base_name)
