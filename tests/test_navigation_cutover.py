"""Navigation cutover + rename guards for the live Eval Lab page.

History: the Step-7 cutover (2026-12-21) routed `app.py` from the retired v1
batch runner to the rebuilt page (developed as `pages/2_Eval_Lab_v2.py`); the
following same-day rename dropped the `_v2` development suffix project-wide, so
the live page ships as **`pages/2_Eval_Lab.py`** ("Eval Lab") and the retired
v1 page remains archived at `pages/_archive/2_Eval_Lab_legacy.py` (untouched
backup). The archive is LOCAL-ONLY (gitignored in the published repo), so the
archive guard skips on a fresh clone; every other guard runs everywhere.
These guards pin that end state.

These are **static** checks (no Streamlit runtime, no AppTest, no network): they
read the source tree and assert the routing contract that `app.py` and
Streamlit's multi-page discovery establish.

Why they exist
--------------
`app.py` does **not** use `st.navigation`/`st.Page`. The project therefore runs
in Streamlit's classic multi-page mode, where pages are discovered by a
**non-recursive** glob over the `pages/` directory:

    streamlit/runtime/scriptrunner/script_runner.py -> _mpa_v1()
        pages_folder.glob("*.py")   # every .py directly inside pages/ becomes
                                    # a sidebar entry; no per-file opt-out

Consequence: a backup file parked directly in `pages/` (e.g. the archived v1
`2_Eval_Lab_legacy.py`) would show up in end-user sidebars. The v1 page is
therefore archived one level down, in `pages/_archive/`, which the glob cannot
see. `test_pages_dir_exposes_only_live_pages` mirrors the discovery rule so the
invariant is enforced rather than assumed.
"""
from __future__ import annotations

from pathlib import Path

import pytest

BASE_DIR = Path(__file__).resolve().parents[1]
PAGES_DIR = BASE_DIR / "pages"
ARCHIVE_DIR = PAGES_DIR / "_archive"
APP_PY = BASE_DIR / "app.py"

# The complete set of pages Streamlit will register in the sidebar. Adding a
# page means adding it here on purpose (that is the point of the check).
LIVE_PAGES = {"1_Arena.py", "2_Eval_Lab.py"}

# Name fragments that mark a file as retired/backup rather than a live page.
BACKUP_MARKERS = ("legacy", "backup", "archiv", "_old", "_bak", "deprecated", "v1")


def _app_source() -> str:
    return APP_PY.read_text(encoding="utf-8")


def _discovered_pages() -> list[str]:
    """Replicate Streamlit's `_mpa_v1()` page discovery (non-recursive glob)."""
    return sorted(
        p.name
        for p in PAGES_DIR.glob("*.py")
        if p.name.endswith(".py")
        and not p.name.startswith(".")
        and p.name != "__init__.py"
    )


def test_app_routes_eval_lab_button_to_live_page() -> None:
    """The home page's 'Open Eval Lab' button must open the live `2_Eval_Lab.py`."""
    src = _app_source()
    assert 'st.switch_page("pages/2_Eval_Lab.py")' in src


def test_app_has_no_live_reference_to_the_archived_page() -> None:
    """No executable reference to the ARCHIVED v1 page may remain in `app.py`.

    The rename inverted the old guard (which forbade `pages/2_Eval_Lab.py`):
    that name is now the LIVE page, while the retired v1 batch runner is the
    archived `2_Eval_Lab_legacy.py`. Mentioning the archive location in a
    comment (`pages/_archive/...`) is fine — only a direct `pages/`-root
    reference to the archived file is an offence.
    """
    assert "pages/2_Eval_Lab_legacy.py" not in _app_source()


def test_live_page_ships_under_its_final_name() -> None:
    """The Eval Lab page is `pages/2_Eval_Lab.py`; the `_v2` dev name is retired.

    The Step-7 cutover page was developed as `2_Eval_Lab_v2.py` and renamed
    project-wide on 2026-12-21: the `_v2` file must be gone (no duplicate
    sidebar entry) and the final name must exist.
    """
    assert (PAGES_DIR / "2_Eval_Lab.py").is_file()
    assert not (PAGES_DIR / "2_Eval_Lab_v2.py").exists()


def test_legacy_backup_is_preserved_intact() -> None:
    """The v1 page is archived, never deleted (TASK_SPEC Sütun 5.2 / §9.3).

    `pages/_archive/` is local-only (gitignored), so it does not exist in a
    fresh clone: the guard skips there and pins the backup only in the working
    checkout that owns the archive.
    """
    if not ARCHIVE_DIR.is_dir():
        pytest.skip(
            "pages/_archive/ is local-only (gitignored); absent from a fresh clone"
        )
    legacy = ARCHIVE_DIR / "2_Eval_Lab_legacy.py"
    assert legacy.is_file(), "the retired v1 page must be kept as a reference backup"
    text = legacy.read_text(encoding="utf-8")
    # Sanity: it is still the original v1 implementation, not an empty stub.
    assert len(text) > 10_000
    assert "gguf_map" in text or "base_map" in text  # v1-era legacy naming
    assert (ARCHIVE_DIR / "README.md").is_file()      # why it lives here


def test_pages_dir_exposes_only_live_pages() -> None:
    """Streamlit's sidebar must never expose a backup/retired file.

    Mirrors `_mpa_v1()`'s discovery glob: anything matching ends up clickable in
    the sidebar, so the discovered set must be exactly the live pages.
    """
    discovered = _discovered_pages()

    leaked = [n for n in discovered if any(m in n.lower() for m in BACKUP_MARKERS)]
    assert not leaked, f"backup/retired page(s) would appear in the sidebar: {leaked}"

    assert set(discovered) == LIVE_PAGES, (
        "the sidebar page set changed — update LIVE_PAGES in this test if a page "
        f"was added or renamed on purpose (discovered={discovered})"
    )


def test_no_live_module_references_the_archived_page() -> None:
    """Dangling-reference guard across the shipped code (app + core + pages).

    Post-rename mirror of the old guard: live modules must reference the LIVE
    page (`2_Eval_Lab.py`) and must never point at the archived v1 file
    (`pages/2_Eval_Lab_legacy.py`) — the archive is only documented from
    `pages/_archive/README.md` and guard comments here.
    """
    candidates = [APP_PY, *sorted((BASE_DIR / "core").glob("*.py")),
                  *sorted(PAGES_DIR.glob("*.py"))]
    offenders = [
        str(p.relative_to(BASE_DIR))
        for p in candidates
        if "pages/2_Eval_Lab_legacy.py" in p.read_text(encoding="utf-8", errors="replace")
    ]
    assert not offenders, f"live modules still point at the archived page: {offenders}"


def test_pages_dir_holds_no_stray_artifacts() -> None:
    """Release hygiene: `pages/` ships source only (no logs, caches, run dumps)."""
    allowed_suffixes = {".py", ".md"}
    stray = [
        p.name
        for p in PAGES_DIR.iterdir()
        if p.is_file()
        and p.suffix.lower() not in allowed_suffixes
        and not p.name.startswith(".")
    ]
    assert not stray, f"stray files in pages/: {stray}"
