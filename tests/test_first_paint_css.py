"""First-paint (FOUC) guards for the dark theme + sidebar-nav CSS (2026-12-21).

On initial page load Streamlit paints the app shell BEFORE any Python executes,
while `app.py` / `pages/*.py` spend seconds on heavy imports (Polars, Torch,
Transformers, llama.cpp tooling). Three flashes/jumps used to follow:

1. **Gray background** — Streamlit's default light shell until the first Python
   element arrived. Fixed by `.streamlit/config.toml`: the server reads the
   `[theme]` palette (dark base, #131720 sidebar, #f8fafc text, #38bdf8 accent)
   at startup, so the exact dark theme is on screen from the very first frame.

2. **Small default sidebar-nav font** — the enlarged `[data-testid=
   "stSidebarNav"]` links used to be injected late, inside `render_sidebar()`,
   i.e. only after every heavy import had finished. Fixed by emitting
   `_SIDEBAR_NAV_CSS` as the FIRST Streamlit element of every entry script:
   immediately after `st.set_page_config(...)` in `app.py`, and at the top of
   each `pages/*.py` module body (where `set_page_config` runs via the
   `from app import ...` that executes app.py's module body). `render_sidebar`
   deliberately no longer injects the block — it stays idempotent, with exactly
   one `<style>` block per run.

3. **Undersized initial typography** — Streamlit's root font defaulted to 16px,
   so every rem-based token (page text, sidebar nav label `sm` = 0.875rem)
   painted undersized and re-scaled once the Python-side CSS landed. Fixed by
   `baseFontSize = 18` in `.streamlit/config.toml`: the frontend applies
   `html{font-size:18px}` before any Python runs, so the root — and every rem
   token derived from it — paints at final scale from millisecond zero; the
   `_SIDEBAR_NAV_CSS` override (1.08rem = 19.44px at that root) scales in
   lockstep instead of reflowing against a 16px default.

These are **static** source checks (no Streamlit runtime, no AppTest, no
network), mirroring the guard style of `tests/test_navigation_cutover.py`.
"""
from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest

BASE_DIR = Path(__file__).resolve().parents[1]
CONFIG_TOML = BASE_DIR / ".streamlit" / "config.toml"
APP_PY = BASE_DIR / "app.py"
PAGE_PATHS = {
    "pages/1_Arena.py": BASE_DIR / "pages" / "1_Arena.py",
    "pages/2_Eval_Lab.py": BASE_DIR / "pages" / "2_Eval_Lab.py",
}

# The exact pre-Python theme contract: the palette mirrors
# assets/style_state_blue_sky_amber.css, and `baseFontSize` sets the rem root
# (px) that every font token — including the 1.08rem nav override — scales
# against from the first paint.
EXPECTED_THEME = {
    "base": "dark",
    "secondaryBackgroundColor": "#131720",
    "textColor": "#f8fafc",
    "primaryColor": "#38bdf8",
    "baseFontSize": 18,
}

INJECTION = "st.markdown(_SIDEBAR_NAV_CSS, unsafe_allow_html=True)"


def test_theme_config_paints_dark_palette_before_python() -> None:
    """`.streamlit/config.toml` must carry the full dark palette.

    Streamlit's frontend applies `[theme]` before the script runner starts, so
    these four keys are what kills the gray-background flash.
    """
    assert CONFIG_TOML.is_file(), ".streamlit/config.toml must exist (pre-Python theme)"
    theme = tomllib.loads(CONFIG_TOML.read_text(encoding="utf-8"))["theme"]
    for key, value in EXPECTED_THEME.items():
        assert theme.get(key) == value, f"[theme].{key} must be {value!r}, got {theme.get(key)!r}"


def test_theme_config_is_not_gitignored() -> None:
    """The theme file must ship with the repo (only secrets.toml is ignored)."""
    gitignore = (BASE_DIR / ".gitignore").read_text(encoding="utf-8")
    ignored_dirs = {".streamlit", ".streamlit/", ".streamlit/*", ".streamlit/config.toml"}
    rules = {line.strip() for line in gitignore.splitlines()}
    assert not (rules & ignored_dirs), ".streamlit/config.toml must be committable, not gitignored"


def test_app_injects_nav_css_immediately_after_set_page_config() -> None:
    """`app.py` emits the nav CSS as the first element right after page config.

    Anchored on the real call (column-0 `st.set_page_config(`) — comment
    mentions of the API inside the file must not satisfy the guard.
    """
    src = APP_PY.read_text(encoding="utf-8")
    assert src.count(INJECTION) == 1, "app.py must inject the nav CSS exactly once"

    call_start = re.search(r"^st\.set_page_config\(", src, re.M).start()
    call_end = src.index(")\n", src.index('initial_sidebar_state="expanded",\n', call_start)) + len(")\n")
    inj_at = src.index(INJECTION)

    assert src.index('_SIDEBAR_NAV_CSS = """') < call_start, "the CSS constant must be defined before the call"
    assert call_end < inj_at, "the injection must follow st.set_page_config(...)"
    between = src[call_end:inj_at]
    assert all(
        not line.strip() or line.lstrip().startswith("#") for line in between.splitlines()
    ), f"only comments/blank lines may sit between set_page_config and the injection: {between!r}"
    assert inj_at < src.index("def _load_css("), "injection must precede the first helper definition"


def test_render_sidebar_does_not_re_inject_nav_css() -> None:
    """`render_sidebar` stays idempotent: no duplicate <style> block per run.

    The injection lives at module top (first paint); re-injecting from the
    sidebar would add a second, redundant <style> block to every run.
    """
    src = APP_PY.read_text(encoding="utf-8")
    rs = src.index("def render_sidebar(")
    sidebar_body = src[rs : src.index("\ndef ", rs + 1)]  # up to the next top-level def
    assert "st.markdown(_SIDEBAR_NAV_CSS" not in sidebar_body, (
        "render_sidebar must not inject _SIDEBAR_NAV_CSS — module top owns it"
    )


@pytest.mark.parametrize("rel", sorted(PAGE_PATHS))
def test_page_injects_nav_css_at_module_top(rel: str) -> None:
    """Every page re-injects the CSS itself, as its first statement.

    Each page must emit the block on EVERY run: app.py's module body only
    executes on first import (Streamlit caches `sys.modules` across reruns),
    and Streamlit rebuilds the element tree per run — so an injection that
    relied on the import alone would vanish on the first widget rerun.
    """
    src = PAGE_PATHS[rel].read_text(encoding="utf-8")
    assert src.count(INJECTION) == 1, f"{rel} must inject the nav CSS exactly once"

    import_list = src.split("from app import (", 1)[1].split(")", 1)[0]
    assert "_SIDEBAR_NAV_CSS," in import_list, f"{rel} must import the constant from app"

    inj_at = src.index(INJECTION)
    assert src.index("from app import (") < inj_at, (
        f"{rel}: injection must come after the app-import that runs set_page_config"
    )
    assert inj_at < src.index("\ndef "), f"{rel}: injection must precede the first function definition"
