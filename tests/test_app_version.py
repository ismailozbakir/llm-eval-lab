"""Unit tests for the app version helper + sidebar version caption (v0.2.0 bump).

Covers ``app.get_app_version()`` (dist-metadata lookup with the
``pyproject.toml``-derived fallback) and pins the subtle ``v<version>`` caption
at the foot of ``render_sidebar()``. Also pins the v0.2.0 follow-up: the
``core/`` outbound User-Agent strings resolve dynamically via
``core/version.py`` (zero hardcoded ``llm-eval-lab/0.1.0`` literals remain in
``core/``). Offline and static where possible; the live helper call exercises
the real ``importlib.metadata`` path (the project runs un-installed via
``[tool.uv] package = false``, so the fallback is what ships in dev/CI).

Every expectation here is DYNAMIC: the expected version is always read from
``pyproject.toml`` via :func:`_declared_version` (tomllib) — version literals
are never hardcoded in this file, so a future bump needs no test edits (the
project rule: "dynamic version assertions in tests — never hardcode version
literals in version-sync tests").
"""
from __future__ import annotations

import importlib.metadata
import os
import re
import sys
import tomllib
from pathlib import Path

os.environ.setdefault("POLARS_SKIP_CPU_CHECK", "1")

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))


def _declared_version() -> str:
    """The version ``pyproject.toml`` declares — the single source of truth.

    Every assertion in this module compares against this DYNAMIC read (tomllib)
    instead of a hardcoded literal, so ``scripts/bump.py`` releases never need
    test edits — a drifted fallback constant is the only thing that can fail.
    """
    data = tomllib.loads((BASE_DIR / "pyproject.toml").read_text(encoding="utf-8"))
    return str(data["project"]["version"])


def _app_module():
    """``app.py`` as a module (same lazy bridge pattern as test_eval_lab_ui).

    ``main()`` is ``__name__``-guarded, so importing app.py only runs the light
    top level (constants + defs); reuses ``sys.modules["app"]`` once any other
    module has loaded it.
    """
    mod = sys.modules.get("app")
    if mod is not None:
        return mod
    import importlib.util

    spec = importlib.util.spec_from_file_location("app", BASE_DIR / "app.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["app"] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception:
        sys.modules.pop("app", None)
        raise
    return mod


def test_get_app_version_matches_declared_version():
    """The version helper resolves to the version pyproject.toml declares: with
    the project un-installed (package = false) the dist-metadata lookup misses
    and the fallback constant — kept in sync with pyproject.toml — is what ships."""
    app = _app_module()
    declared = _declared_version()
    assert app.get_app_version() == declared
    assert app.APP_VERSION_FALLBACK == declared


def test_get_app_version_prefers_installed_metadata(monkeypatch):
    """When distribution metadata IS present, it wins over the fallback."""
    app = _app_module()
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "9.9.9-test")
    assert app.get_app_version() == "9.9.9-test"


def test_get_app_version_falls_back_on_missing_or_empty_metadata(monkeypatch):
    """PackageNotFoundError (uninstalled) and an empty/garbage metadata value
    both degrade to the pyproject-declared fallback instead of raising."""
    app = _app_module()
    declared = _declared_version()

    def _missing(name):
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(importlib.metadata, "version", _missing)
    assert app.get_app_version() == declared

    monkeypatch.setattr(importlib.metadata, "version", lambda name: "   ")
    assert app.get_app_version() == declared


def test_sidebar_renders_version_caption_at_bottom():
    """Static guard: render_sidebar ends with the subtle ``v<version>`` caption
    (Streamlit's built-in muted caption style) — the sidebar foot, not the top."""
    src = (BASE_DIR / "app.py").read_text(encoding="utf-8")
    assert 'st.caption(f"v{get_app_version()}")' in src
    fn_start = src.index("def render_sidebar(")
    fn_src = src[fn_start:src.index("\n@st.cache_data", fn_start)]
    assert fn_src.rstrip().endswith('st.caption(f"v{get_app_version()}")')


# --- core/ User-Agent sync (v0.2.0 bump follow-up, 2026-12-22) -------------------------

def test_no_stale_hardcoded_user_agent_left_in_core():
    """Zero ``llm-eval-lab/0.1.0`` literals remain anywhere in ``core/`` — every
    outbound User-Agent resolves dynamically via ``core/version.py``."""
    stale = [
        py.name
        for py in sorted((BASE_DIR / "core").rglob("*.py"))
        if "llm-eval-lab/0.1.0" in py.read_text(encoding="utf-8")
    ]
    assert stale == []


def test_core_user_agent_is_dynamic_with_fallback(monkeypatch):
    """``core.version`` resolves the UA token from dist metadata when present
    and falls back to the pyproject-declared version when the project runs
    un-installed (this venv). The cache is restored so no patched value leaks
    between tests."""
    import core.version as cv

    declared = _declared_version()
    saved = cv._VERSION_CACHE
    try:
        assert cv.get_package_version(refresh=True) == declared
        assert cv.user_agent() == f"llm-eval-lab/{declared}"

        monkeypatch.setattr(importlib.metadata, "version", lambda name: "9.9.9-test")
        assert cv.get_package_version(refresh=True) == "9.9.9-test"
        assert cv.user_agent() == "llm-eval-lab/9.9.9-test"
    finally:
        cv._VERSION_CACHE = saved


def test_core_http_modules_build_user_agent_dynamically():
    """installer.py + runner.py carry NO hardcoded version literal — both build
    the header through the shared ``core.version.user_agent()`` resolver."""
    for name in ("installer.py", "runner.py"):
        src = (BASE_DIR / "core" / name).read_text(encoding="utf-8")
        # Any numeric UA literal is stale (e.g. ``llm-eval-lab/0.1.0``) — the
        # header must always come from the dynamic resolver, whatever the
        # current version is.
        assert not re.search(r"llm-eval-lab/\d", src), (
            f"hardcoded UA version literal in {name}"
        )
        assert "user_agent()" in src, f"{name} does not use the dynamic resolver"


def test_version_constants_match_pyproject():
    """pyproject.toml is the single source of truth: both fallback constants
    (``app.APP_VERSION_FALLBACK`` + ``core.version.VERSION_FALLBACK``) must
    track it, so a future version bump cannot silently drift."""
    import core.version as cv

    declared = _declared_version()
    assert _app_module().APP_VERSION_FALLBACK == declared
    assert cv.VERSION_FALLBACK == declared
