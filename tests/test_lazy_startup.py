"""Cold-start regression guards for the lazy heavy-import refactor (2026-12-23).

Pass 1 moved ``torch`` / ``transformers`` (and the ``Auto*``/``Stopping*``
classes resolved from them) out of the module-top imports of ``core.runner`` /
``core.hardware`` into lazy resolves; pass 2 moved ``openai`` out of
``core.judge`` / ``core.runner`` and ``pandas``/``polars`` out of
``core.data_engine`` (function-local). A cold ``import app`` used to pay ~13 s
of import time for libraries the first paint never touches (~14.6 s -> ~4.2 s
after pass 1 -> ~2 s after pass 2, measured).

These tests pin that contract:

* ``import app`` must NOT eagerly pull ``torch``/``transformers``/``openai``/
  ``pandas``/``polars``/``huggingface_hub`` into ``sys.modules``;
* ``core.hardware`` and ``core.runner`` must import torch-free on their own
  (they sit on the startup path of app.py AND both pages);
* ``core.runner`` / ``core.judge`` must KEEP the patchable module attributes
  (``torch``, ``transformers``, ``Auto*``, ``Stopping*``, ``OpenAI``, ``HfApi``,
  ``hf_hub_url``) that ``tests/test_runner.py::stub_ml_dependencies``,
  ``tests/test_anthropic_integration.py::_patch_module_openai`` and
  ``tests/test_runner.py``'s ``setattr(runner, "HfApi", fake)`` monkeypatch —
  the ``None`` placeholders are the compatibility contract.

Each ``import app`` probe runs in a FRESH subprocess: inside the pytest session
other modules (e.g. test_cross_platform_telemetry's real-torch patches) may
legitimately have ``torch`` in ``sys.modules`` already, which would make an
in-process assertion meaningless.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

BASE_DIR = Path(__file__).resolve().parents[1]

# A cold `import app` measures ~4 s post-refactor; the generous timeout only
# exists so a wedged subprocess (proxy/DNS stall) fails the test, not hangs CI.
_TIMEOUT_S = 300

# The heavy libraries the lazy-import refactor keeps off the cold startup path
# (pass 1: torch/transformers; pass 2: openai/pandas/polars; huggingface_hub
# rides along with pass 1's runner refactor). Anything re-adding a top-level
# import of these to app.py's chain re-fails these guards.
_HEAVY_LIBS = ("torch", "transformers", "openai", "pandas", "polars", "huggingface_hub")

_PROBE_TAIL = (
    "leaked = sorted(m for m in " + repr(_HEAVY_LIBS) + " if m in sys.modules)\n"
    "print('RESULT:' + ('LEAKED ' + ','.join(leaked) if leaked else 'CLEAN'))\n"
)


def _run_import_probe(import_stmt: str) -> subprocess.CompletedProcess:
    """Run ``import_stmt`` in a clean interpreter rooted at the project root."""
    code = "import sys\n" + import_stmt + "\n" + _PROBE_TAIL
    env = {
        **os.environ,
        # Belt-and-braces: even if a future refactor re-adds an eager import,
        # no probe may phone home to the Hub during the test run.
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "TRANSFORMERS_OFFLINE": "1",
    }
    return subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        cwd=str(BASE_DIR),  # `python -c` puts the cwd on sys.path -> app/core resolve
        timeout=_TIMEOUT_S,
        env=env,
    )


def test_import_app_does_not_eagerly_import_heavy_ml_libraries():
    """THE regression guard: cold ``import app`` stays torch/transformers/openai/
    pandas/polars/huggingface_hub-free.

    If this fails, someone re-added a top-level heavy import (directly or via a
    core module in app.py's chain) — cold page startup regresses by seconds.
    Use the lazy resolvers in ``core.runner`` (``_use_torch()`` /
    ``_use_transformers()`` / ``_use_hf_classes()`` / ``_use_hf_hub()`` /
    ``_use_openai()``), ``core.judge._use_openai()``, or a function-local
    import (``core.data_engine`` style) instead.
    """
    proc = _run_import_probe("import app")
    assert proc.returncode == 0, f"`import app` failed:\n{proc.stderr}"
    assert "RESULT:CLEAN" in proc.stdout, (
        "`import app` eagerly imported a heavy library into sys.modules "
        f"(cold-start regression): {proc.stdout!r}\n{proc.stderr}"
    )


@pytest.mark.parametrize("mod", ["core.hardware", "core.runner"])
def test_core_modules_import_torch_free(mod: str):
    """The two audited core modules must import without touching torch/transformers.

    ``core.hardware`` sits on app.py's AND telemetry's import path; ``core.runner``
    on app.py's and both pages'. Either one re-adding a top-level heavy import
    multiplies the startup cost across every entry script.
    """
    proc = _run_import_probe(f"import {mod}")
    assert proc.returncode == 0, f"`import {mod}` failed:\n{proc.stderr}"
    assert "RESULT:CLEAN" in proc.stdout, (
        f"`import {mod}` eagerly imported torch/transformers (cold-start "
        f"regression): {proc.stdout!r}\n{proc.stderr}"
    )


def test_runner_keeps_patchable_ml_module_attributes():
    """``tests/test_runner.py::stub_ml_dependencies`` does
    ``monkeypatch.setattr(runner, "torch", stub)`` etc., and
    ``test_ensure_hf_model_cached_truncated_download_rejected`` does
    ``monkeypatch.setattr(runner, "HfApi", fake)`` — ``setattr`` with the
    default ``raising=True`` requires the attribute to EXIST. The lazy refactor
    keeps ``torch``/``transformers``/``Auto*``/``Stopping*``/``OpenAI``/``HfApi``
    /``hf_hub_url`` as module attributes (``None`` placeholders until first
    resolve); this test fails loudly if one is ever dropped, instead of
    exploding inside every runner test fixture.
    """
    import core.runner as runner

    for attr in (
        "torch",
        "transformers",
        "AutoConfig",
        "AutoTokenizer",
        "AutoModelForCausalLM",
        "StoppingCriteria",
        "StoppingCriteriaList",
        "OpenAI",
        "HfApi",
        "hf_hub_url",
    ):
        assert hasattr(runner, attr), f"core.runner lost patchable attribute {attr!r}"


def test_judge_keeps_patchable_openai_attribute():
    """Same contract for ``core.judge``: pass 2 replaced its top-level
    ``from openai import OpenAI`` with a ``None`` placeholder + ``_use_openai()``
    resolver, and ``tests/test_anthropic_integration.py::_patch_judge_openai``
    does ``monkeypatch.setattr(cj, "OpenAI", factory)`` — the attribute must
    exist for ``setattr(raising=True)`` and the resolver must never clobber a
    patched value.
    """
    import core.judge as cj

    assert hasattr(cj, "OpenAI"), "core.judge lost patchable attribute 'OpenAI'"
    # The resolver is clobber-safe: a patched (non-None) global is returned as-is.
    sentinel = object()
    original = cj.OpenAI
    try:
        cj.OpenAI = sentinel
        assert cj._use_openai() is sentinel, "_use_openai() clobbered a patched global"
    finally:
        cj.OpenAI = original


# ---------------------------------------------------------------------------
# 2026-12-23 cold-start pass 3: nvidia-smi-first GPU detection + the persistent
# static-hardware cache (.cache/hardware_profile.json).
#
# Both contracts are probed in a FRESH subprocess for the same reason the
# module-top ``import app`` probe is: inside the pytest session other modules may
# legitimately have ``torch`` in ``sys.modules`` already, which would make an
# in-process ``"torch" not in sys.modules`` assertion meaningless. Every probe
# also stubs ``subprocess.check_output`` / ``shutil.which`` so the scripts run
# offline and deterministically on hosts with and without an NVIDIA driver.
# ---------------------------------------------------------------------------


def _run_probe_script(script: str) -> subprocess.CompletedProcess:
    """Run a standalone probe script in a clean interpreter rooted at the project."""
    env = {
        **os.environ,
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "TRANSFORMERS_OFFLINE": "1",
    }
    return subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        cwd=str(BASE_DIR),  # `python -c` puts the cwd on sys.path -> core.* resolve
        timeout=_TIMEOUT_S,
        env=env,
    )


# Phase 1 of both probes: seed a snapshot with nvidia-smi answering and every
# other command (PowerShell / netsh / WMI) answering empty.
_PROBE_HEADER = '''
import os, sys, tempfile, time
import subprocess as _sp
import shutil as _sh
import core.hardware as hw

_tmp = tempfile.mkdtemp(prefix="hw_probe_")
_cache = os.path.join(_tmp, "hardware_profile.json")
_real_which = _sh.which
_seen = []

def _fake_which(name):
    return "C:/fake/nvidia-smi.exe" if str(name) == "nvidia-smi" else _real_which(name)

def _seeded_check(cmd, *a, **k):
    joined = " ".join(str(c) for c in cmd)
    _seen.append(joined)
    if "nvidia-smi" in joined:
        return "ProbeFake GPU 9090, 24576, 12288" + chr(10)
    return ""

_sh.which = _fake_which
_sp.check_output = _seeded_check
'''

_PROBE_GPU_SCRIPT = _PROBE_HEADER + '''
profile = hw.detect_hardware(_tmp, cache_file=_cache)

print("TORCH:", "torch" in sys.modules)
print("GPU:", profile.gpu_name)
print("VRAM:", profile.vram_total_gb, profile.vram_free_gb)
print("TIER:", profile.tier, profile.tier_label)
print("SMI_CALLS:", sum(1 for s in _seen if "nvidia-smi" in s))
print("POWERSHELL_CALLS:", sum(1 for s in _seen if "powershell" in s.lower()))
print("CACHE_WRITTEN:", os.path.exists(_cache))
'''

# LIVE_RAM_REFRESHED determinism (2026-12-23, three-OS audit): the warm phase
# tripwires every subprocess entry point, so `warm.ram_free_gb > 0.0` only holds
# if the live RAM refresh is subprocess-free ON THE PROBE'S OWN OS. It now is,
# on all three: Windows -> GlobalMemoryStatusEx, Linux -> /proc/meminfo, macOS
# -> os.sysconf / sysctlbyname("hw.memsize") / Mach host_statistics64 (the
# `sysctl` / `vm_stat` / `top` subprocesses are last-resort fallbacks only).
# The seeded `_seeded_check` above therefore never feeds the RAM path on macOS
# (its "" answer for `sysctl` used to zero the snapshot's ram_total_gb there),
# and SUBPROC_CALLS: 0 is a real invariant on every platform, not a Windows-only
# accident.
_PROBE_WARM_SCRIPT = _PROBE_HEADER + '''
cold = hw.detect_hardware(_tmp, cache_file=_cache)

_calls = []
def _boom(*a, **k):
    _calls.append(repr(a[:1]))
    raise AssertionError("subprocess on a warm cache hit: " + repr(a[:1]))

_sp.check_output = _boom
_sp.check_call = _boom
_sp.run = _boom
_sp.Popen = _boom

_t0 = time.perf_counter()
warm = hw.detect_hardware(_tmp, cache_file=_cache)
_elapsed_ms = (time.perf_counter() - _t0) * 1000.0

_live_total, _live_free = hw._detect_ram_gb()
_disk = _sh.disk_usage(_tmp)
_doc = hw.load_hardware_cache(_cache)
_entry = _doc.get("entries", {}).get(hw.hardware_cache_key(_tmp), {})
_LIVE_FIELDS = {"ram_free_gb", "disk_free_gb", "disk_total_gb", "cpu_usage_pct"}

print("SUBPROC_CALLS:", len(_calls))
print("TORCH:", "torch" in sys.modules)
print("ELAPSED_MS:", round(_elapsed_ms, 3))
print("GPU:", warm.gpu_name)
print("TIER:", warm.tier, warm.tier_label)
print("STATICS_MATCH:", all(getattr(warm, f) == getattr(cold, f) for f in hw._STATIC_FIELDS))
print("LIVE_RAM_REFRESHED:", warm.ram_free_gb > 0.0)
print("LIVE_DISK_REFRESHED:", abs(warm.disk_free_gb - round(_disk.free / 1024.0 ** 3, 1)) < 1.0)
print("LIVE_CPU_REFRESHED:", 0.0 <= warm.cpu_usage_pct <= 100.0)
print("NO_LIVE_FIELDS_CACHED:", not (_LIVE_FIELDS & set(_entry)))
print("CACHE_BYTES:", os.path.getsize(_cache))
'''


def test_detect_hardware_resolves_gpu_via_nvidia_smi_without_importing_torch():
    """THE cold-start guard for GPU detection: nvidia-smi answers, torch never loads.

    ``import torch`` costs ~2.4 s and used to run on EVERY fresh server start,
    inside ``_detect_gpu()``. If this fails, someone re-ordered the detection
    ladder (or re-added a module-top torch import) and first paint regresses by
    seconds.
    """
    proc = _run_probe_script(_PROBE_GPU_SCRIPT)
    assert proc.returncode == 0, f"GPU probe failed:\n{proc.stderr}"
    out = proc.stdout

    assert "TORCH: False" in out, f"the nvidia-smi fast path imported torch:\n{out}\n{proc.stderr}"
    assert "GPU: ProbeFake GPU 9090" in out, out
    assert "VRAM: 24.0 12.0" in out, out  # MiB -> GiB, rounded like the torch path
    assert "TIER: high High-End GPU" in out, out
    assert "SMI_CALLS: 1" in out, "exactly one nvidia-smi query per detection"
    assert "CACHE_WRITTEN: True" in out, "a cold probe must persist the snapshot"


def test_warm_hardware_cache_skips_every_subprocess_and_still_refreshes_live_stats():
    """A warm ``.cache/hardware_profile.json`` hit must be instantaneous AND honest.

    Two halves, both required:

    * **Instant** — zero subprocesses of any kind (no PowerShell, no WMI, no
      netsh, no nvidia-smi), pinned by booby-trapping ``check_output`` /
      ``check_call`` / ``run`` / ``Popen`` AFTER the snapshot is written.
    * **Honest** — the live half (free RAM, free/total disk, CPU%) is re-measured
      against the host on every call and is never read back from the file, so a
      cache hit can only ever make startup faster, never serve stale utilization.
    """
    proc = _run_probe_script(_PROBE_WARM_SCRIPT)
    assert proc.returncode == 0, f"warm-cache probe failed:\n{proc.stderr}"
    out = proc.stdout

    assert "SUBPROC_CALLS: 0" in out, f"a warm cache hit spawned a subprocess:\n{out}\n{proc.stderr}"
    assert "TORCH: False" in out, f"the warm path imported torch:\n{out}"
    assert "GPU: ProbeFake GPU 9090" in out, out
    assert "TIER: high High-End GPU" in out, out
    assert "STATICS_MATCH: True" in out, "the snapshot did not round-trip the static fields"
    assert "LIVE_RAM_REFRESHED: True" in out, "free RAM was not re-measured"
    assert "LIVE_DISK_REFRESHED: True" in out, "free disk was not re-measured"
    assert "LIVE_CPU_REFRESHED: True" in out, "CPU% was not re-measured"
    assert "NO_LIVE_FIELDS_CACHED: True" in out, "a live field leaked into the snapshot"
    assert "CACHE_BYTES:" in out and int(out.split("CACHE_BYTES:")[1].split()[0]) > 0

    elapsed_ms = float(out.split("ELAPSED_MS:")[1].splitlines()[0].strip())
    assert elapsed_ms < 250.0, f"a warm cache hit took {elapsed_ms:.1f} ms (budget: 250 ms)"


def test_ensure_torch_dll_path_locates_torch_without_importing_it():
    """``importlib.util.find_spec`` must not execute ``torch/__init__.py``.

    The Windows DLL hint is called immediately before the lazy ``import torch``;
    if ``find_spec`` actually imported the package the whole cold-start refactor
    would be for nothing — and on Windows it would additionally walk torch's
    POSIX ``_load_global_deps()`` branch whenever ``platform.system`` is patched.
    """
    proc = _run_probe_script(
        "import sys\n"
        "import core.hardware as hw\n"
        "hw._ensure_torch_dll_path()\n"
        "print('TORCH:', 'torch' in sys.modules)\n"
        "print('DLL_DIRS:', len(hw._TORCH_DLL_DIRS))\n"
    )
    assert proc.returncode == 0, f"DLL-path probe failed:\n{proc.stderr}"
    assert "TORCH: False" in proc.stdout, f"_ensure_torch_dll_path imported torch:\n{proc.stdout}\n{proc.stderr}"


# ---------------------------------------------------------------------------
# 2026-12-23 cold-start pass 3 (pages): the page-level lazy-import contract.
#
# ``pages/1_Arena.py`` and ``pages/2_Eval_Lab.py`` used to pull ``openai`` (and,
# via ``core.eval_judge`` / ``core.eval_report`` / ``core.eval_runs`` /
# ``core.eval_runner`` / ``core.suites``, ``polars`` + ``pandas`` +
# ``rouge_score``) into ``sys.modules`` on a bare page import — seconds of
# cold-start cost the first paint never touches. Pass 3 moved them behind
# module-level ``None`` placeholders + clobber-safe resolvers (``_use_openai()``,
# ``_use_ej()``, ``_use_erep()``, ``_use_erun()``, ``_use_cs()``,
# ``_use_eval_runner()``); the placeholders keep every name a monkeypatchable
# module attribute (the ``setattr(raising=True)`` contract). Each probe runs in
# a FRESH subprocess for the same reason as the module-top ``import app`` probe.
# ---------------------------------------------------------------------------

_PAGE_IMPORT_SNIPPET = (
    "import importlib.util, sys\n"
    "spec = importlib.util.spec_from_file_location('page_under_probe', sys.argv[1])\n"
    "mod = importlib.util.module_from_spec(spec)\n"
    "sys.modules['page_under_probe'] = mod\n"
    "spec.loader.exec_module(mod)\n"
)


def _run_page_probe(rel: str, tail: str) -> subprocess.CompletedProcess:
    """Import ``rel`` (a page file) in a fresh interpreter and run ``tail`` after it."""
    code = "import sys\n" + _PAGE_IMPORT_SNIPPET + tail
    env = {
        **os.environ,
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "TRANSFORMERS_OFFLINE": "1",
    }
    return subprocess.run(
        [sys.executable, "-c", code, str(BASE_DIR / rel)],
        capture_output=True,
        text=True,
        cwd=str(BASE_DIR),  # `python -c` puts the cwd on sys.path -> app/core resolve
        timeout=_TIMEOUT_S,
        env=env,
    )


@pytest.mark.parametrize("rel", ["pages/1_Arena.py", "pages/2_Eval_Lab.py"])
def test_page_cold_import_does_not_eagerly_import_heavy_ml_libraries(rel: str):
    """THE pass-3 page guard: a cold import of either page stays
    torch/transformers/openai-free.

    If this fails, someone re-added a top-level heavy import to a page (or to a
    core module in a page's chain) — cold page startup regresses by seconds.
    Use the page-level resolvers (``_use_openai()`` etc.) or a function-local
    import instead. (``rouge_score`` still rides in via ``core.judge`` ->
    ``core.metrics``; that core-module deferral is a separate follow-up and is
    deliberately NOT part of this guard.)
    """
    leaked = sorted(m for m in ("torch", "transformers", "openai"))
    proc = _run_page_probe(
        rel,
        "leaked = sorted(m for m in " + repr(leaked) + " if m in sys.modules)\n"
        "print('RESULT:' + ('LEAKED ' + ','.join(leaked) if leaked else 'CLEAN'))\n",
    )
    assert proc.returncode == 0, f"`import {rel}` failed:\n{proc.stderr}"
    assert "RESULT:CLEAN" in proc.stdout, (
        f"{rel} eagerly imported a heavy library into sys.modules "
        f"(cold-start regression): {proc.stdout!r}\n{proc.stderr}"
    )


@pytest.mark.parametrize(("rel", "attrs"), [
    ("pages/1_Arena.py", ["OpenAI"]),
    ("pages/2_Eval_Lab.py", [
        "OpenAI", "ej", "erep", "erun", "cs",
        "NOT_JUDGED_REASON", "GenerationConfig", "build_model_meta", "run_evaluation",
    ]),
])
def test_pages_keep_lazy_placeholders_and_clobber_safe_resolvers(rel: str, attrs: list[str]):
    """Compatibility contract for the pass-3 lazy refactor.

    * Every deferred name EXISTS as a module attribute and starts as ``None``
      (``monkeypatch.setattr(page, "OpenAI", fake)`` with ``raising=True`` and
      the resolvers' clobber-safety both depend on the attribute existing);
    * ``_use_openai()`` returns a patched (non-None) global AS-IS instead of
      clobbering it with the real import — the same contract
      ``tests/test_lazy_startup.py::test_judge_keeps_patchable_openai_attribute``
      pins for ``core.judge``;
    * resolving nothing at import time keeps ``openai`` out of ``sys.modules``.
    """
    proc = _run_page_probe(
        rel,
        f"missing = [a for a in {attrs!r} if not hasattr(mod, a) or getattr(mod, a) is not None]\n"
        "print('MISSING:', missing)\n"
        "print('OPENAI_LOADED_AT_IMPORT:', 'openai' in sys.modules)\n"
        "sentinel = object()\n"
        "mod.OpenAI = sentinel\n"
        "assert mod._use_openai() is sentinel, '_use_openai() clobbered a patched global'\n"
        "print('OPENAI_LOADED_AFTER_PATCHED_RESOLVE:', 'openai' in sys.modules)\n",
    )
    assert proc.returncode == 0, f"placeholder probe for {rel} failed:\n{proc.stderr}"
    out = proc.stdout
    assert "MISSING: []" in out, f"{rel} lost/uninitialized lazy placeholders:\n{out}\n{proc.stderr}"
    assert "OPENAI_LOADED_AT_IMPORT: False" in out, f"{rel} imported openai eagerly:\n{out}"
    assert "OPENAI_LOADED_AFTER_PATCHED_RESOLVE: False" in out, (
        f"{rel}._use_openai() imported openai despite a patched global:\n{out}"
    )
