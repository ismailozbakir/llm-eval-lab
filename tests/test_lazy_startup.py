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
