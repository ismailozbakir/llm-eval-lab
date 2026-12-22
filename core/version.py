"""Project version resolution shared by ``core/`` (v0.2.0 bump, 2026-12-22).

Single offline-safe source for the distribution version string: the installed
package metadata (``importlib.metadata.version("llm-eval-lab")`` —
``pyproject.toml``'s ``version``) with a hardcoded fallback for the normal
dev/CI reality that the project runs UN-installed (``[tool.uv] package =
false`` -> ``PackageNotFoundError``).

Deliberately lives in ``core/`` with ZERO dependencies — core must never
import the Streamlit entry point (``app.py``) — so ``core/installer.py`` and
``core/runner.py`` stamp the same dynamic ``User-Agent`` on their outbound
HTTP requests. ``app.get_app_version()`` is the UI-side mirror of the same
contract (the sidebar ``v<version>`` caption).

Keep ``VERSION_FALLBACK`` (and ``app.APP_VERSION_FALLBACK``) in sync with
``pyproject.toml`` on every release — ``tests/test_app_version.py`` pins that.
"""
from __future__ import annotations

PACKAGE_NAME = "llm-eval-lab"
VERSION_FALLBACK = "0.3.1"

# Lazy memo: the metadata lookup scans sys.path and outbound-request headers
# are built per call, so resolve once per process. ``refresh=True`` re-resolves
# (tests monkeypatching importlib.metadata use it).
_VERSION_CACHE: str | None = None


def get_package_version(*, refresh: bool = False) -> str:
    """Return the distribution version; ``VERSION_FALLBACK`` when uninstalled."""
    global _VERSION_CACHE
    if refresh:
        _VERSION_CACHE = None
    if _VERSION_CACHE is None:
        try:
            from importlib.metadata import version as _metadata_version

            resolved = str(_metadata_version(PACKAGE_NAME)).strip()
        except Exception:
            resolved = ""  # uninstalled (PackageNotFoundError) or any metadata hiccup
        _VERSION_CACHE = resolved or VERSION_FALLBACK
    return _VERSION_CACHE


def user_agent() -> str:
    """The outbound ``User-Agent`` token: ``llm-eval-lab/<version>``."""
    return f"{PACKAGE_NAME}/{get_package_version()}"
