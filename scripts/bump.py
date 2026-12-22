#!/usr/bin/env python3
"""Reusable, industry-standard version bump utility for llm-eval-lab.

Usage
-----
::

    uv run python scripts/bump.py 0.3.0      # a leading "v" is tolerated

Every step is IDEMPOTENT, so re-running with the same target is always safe
(the changelog section is only scaffolded when the version heading is absent —
your detailed release notes are never clobbered).

Steps
-----
1. **Validate** the argument: strips an accidental leading ``v``/``V`` and
   requires strict ``MAJOR.MINOR.PATCH`` SemVer (no pre-release/build tags).
2. **Sync packaging**: ``uv version <ver>`` updates ``pyproject.toml`` and
   ``uv.lock`` in one shot; when the ``uv`` binary is unavailable the script
   falls back to a formatting-preserving ``version = "..."`` line edit plus
   ``uv lock``.
3. **Sync runtime fallbacks**: the constants that MUST track pyproject.toml on
   every release — ``VERSION_FALLBACK`` in ``core/version.py`` and
   ``APP_VERSION_FALLBACK`` in ``app.py``. (These are the fallback version
   constants the repo keeps in sync per release; ``tests/test_app_version.py``
   pins BOTH against the declared version, and the project ships un-installed
   in dev/CI where the fallback is what users actually see.)
4. **Scaffold the changelog**: prepends a Keep-a-Changelog section dated
   today to ``CHANGELOG.md`` — but ONLY when no ``## [v<ver>]`` heading
   exists yet, so custom detailed release notes can be edited in right before
   pushing. The notes are derived from the real commit log
   (``git log <latest-tag>..HEAD``, ``chore(release)`` commits excluded):
   ``feat`` commits -> ``### Added``, ``fix`` commits -> ``### Fixed``, every
   other commit -> ``### Changed``; empty subsections are omitted entirely and
   a release with nothing to list gets a single clean maintenance bullet.
   ``TODO:`` placeholders are NEVER written.
5. **Verify**: ``uv run pytest tests/test_app_version.py -q`` must pass.

Note
----
``tests/test_app_version.py`` reads its expectations DYNAMICALLY from
``pyproject.toml`` (tomllib) — never hardcoded — so a bump needs no test
edits there; step 5 fails loudly only if a fallback constant drifts.

Exit codes: ``0`` success · ``1`` bad version argument · ``2`` step failure.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tomllib
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Strict SemVer core: MAJOR.MINOR.PATCH, no leading zeros, no pre-release tags.
SEMVER_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

# (relative file, constant) pairs that must track the declared version.
FALLBACK_CONSTANTS = (
    ("core/version.py", "VERSION_FALLBACK"),
    ("app.py", "APP_VERSION_FALLBACK"),
)

VERIFY_CMD = ["uv", "run", "pytest", "tests/test_app_version.py", "-q"]

# Conventional-commit classification for the auto-generated changelog section:
#   feat[(!)(:scope)]: ... -> ### Added      fix[(!)(:scope)]: ... -> ### Fixed
#   chore(release): ...    -> excluded from the release notes entirely
#   every other commit     -> ### Changed
COMMIT_RE = re.compile(r"^(?P<type>[A-Za-z]+)\s*(?:\((?P<scope>[^)]*)\))?\s*!?\s*:")

# Keep-a-Changelog subsections in render order; empty ones are omitted.
SECTION_ORDER = ("Added", "Changed", "Fixed")


def fail(msg: str, code: int = 2) -> None:
    """Print an error and terminate with ``code`` (never returns)."""
    print(f"x {msg}", file=sys.stderr)
    raise SystemExit(code)


def parse_version_arg(raw: str) -> str:
    """Validate the CLI argument -> canonical ``MAJOR.MINOR.PATCH`` string."""
    ver = re.sub(r"^[vV]", "", str(raw).strip())
    if not SEMVER_RE.match(ver):
        fail(
            f"invalid version {raw!r}: expected MAJOR.MINOR.PATCH SemVer "
            "(e.g. 0.4.0). A leading 'v' is tolerated; pre-release/build "
            "tags and leading zeros are not.",
            code=1,
        )
    return ver  # type: ignore[return-value]


def read_declared_version() -> str:
    """The version pyproject.toml currently declares (single source of truth)."""
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    return str(data["project"]["version"])


def _run(cmd: list[str], *, capture: bool = False) -> subprocess.CompletedProcess:
    """Run ``cmd`` from the repo root (UTF-8-safe, never raises on rc)."""
    return subprocess.run(
        cmd, cwd=str(ROOT), capture_output=capture, text=True,
        encoding="utf-8", errors="replace", check=False,
    )


def sync_packaging(ver: str) -> None:
    """Sync ``pyproject.toml`` + ``uv.lock`` via ``uv version`` (fallback: line edit)."""
    try:
        proc = _run(["uv", "version", ver], capture=True)
    except FileNotFoundError:
        proc = None
    if proc is not None and proc.returncode == 0:
        last = (proc.stdout or "").strip().splitlines()
        print(f"+ uv version: {last[-1] if last else ver}")
        return
    if proc is not None:
        print(f"... 'uv version' failed (rc={proc.returncode}) — using direct-edit fallback")
        if proc.stderr:
            print(proc.stderr.strip()[:400])
    else:
        print("... 'uv' not on PATH — using direct-edit fallback")
    # Fallback: formatting-preserving single-line edit + uv lock.
    pyproject = ROOT / "pyproject.toml"
    text = pyproject.read_text(encoding="utf-8")
    new_text, n = re.subn(r'(?m)^version = "[^"]+"$', f'version = "{ver}"', text, count=1)
    if n != 1:
        fail('could not locate the top-level `version = "..."` line in pyproject.toml')
    pyproject.write_text(new_text, encoding="utf-8")
    try:
        lock = _run(["uv", "lock"], capture=True)
    except FileNotFoundError:
        fail("'uv' not found — run `uv lock` manually after this bump")
    if lock.returncode != 0:
        fail(f"`uv lock` failed:\n{lock.stderr}")
    print("+ pyproject.toml + uv.lock synced (direct-edit fallback)")


def sync_fallback_constants(ver: str) -> None:
    """Point every runtime fallback constant at ``ver`` (idempotent)."""
    for rel, name in FALLBACK_CONSTANTS:
        path = ROOT / rel
        text = path.read_text(encoding="utf-8")
        pattern = re.compile(rf'(?m)^({re.escape(name)}\s*=\s*)"[^"]*"')
        new_text, n = pattern.subn(rf'\g<1>"{ver}"', text, count=1)
        if n != 1:
            fail(f'could not locate `{name} = "..."` in {rel}')
        if new_text == text:
            print(f"+ {rel}: {name} already \"{ver}\"")
        else:
            path.write_text(new_text, encoding="utf-8")
            print(f"+ {rel}: {name} -> \"{ver}\"")


def classify_commit(subject: str) -> str | None:
    """Map one commit subject to its changelog bucket (``Added``/``Changed``/
    ``Fixed``), or ``None`` when the commit is a ``chore(release)`` version
    bump that must be excluded from the release notes entirely."""
    m = COMMIT_RE.match(subject.strip())
    if m:
        ctype = m.group("type").lower()
        scope = (m.group("scope") or "").strip().lower()
        if ctype == "chore" and scope == "release":
            return None  # version-bump chores never belong in the notes
        if ctype == "feat":
            return "Added"
        if ctype == "fix":
            return "Fixed"
    return "Changed"


def latest_tag() -> str | None:
    """The most recent tag reachable from HEAD (``None`` when no tag exists or
    git is unavailable — the caller then falls back to the maintenance bullet).
    """
    proc = _run(["git", "describe", "--tags", "--abbrev=0"], capture=True)
    if proc.returncode != 0:
        return None
    return (proc.stdout or "").strip() or None


def collect_release_commits(since_tag: str | None) -> list[str]:
    """Subjects of ``git log <since_tag>..HEAD`` (newest first) minus every
    ``chore(release)`` commit. Returns ``[]`` when there is no tag to diff
    against or the git call fails — the caller renders the maintenance bullet.
    """
    if not since_tag:
        return []
    proc = _run(["git", "log", f"{since_tag}..HEAD", "--pretty=format:%s"], capture=True)
    if proc.returncode != 0:
        print(f"... git log {since_tag}..HEAD failed (rc={proc.returncode}) — "
              "falling back to the maintenance bullet")
        return []
    subjects = [s.strip() for s in (proc.stdout or "").splitlines() if s.strip()]
    return [s for s in subjects if classify_commit(s) is not None]


def build_changelog_section(ver: str, today: str, commits: list[str],
                            since_tag: str | None) -> str:
    """Render the ``## [v<ver>]`` section from the collected commit subjects.

    ``feat`` -> ``### Added``, ``fix`` -> ``### Fixed``, every other
    non-release commit -> ``### Changed`` (Keep-a-Changelog order). Subsections
    with nothing to list are omitted entirely; when NO commit qualifies, a
    single clean maintenance bullet is rendered instead. ``TODO:`` placeholder
    lines are never written.
    """
    groups: dict[str, list[str]] = {key: [] for key in SECTION_ORDER}
    for subject in commits:
        bucket = classify_commit(subject)
        if bucket:
            groups[bucket].append(subject)

    lines: list[str] = [f"## [v{ver}] - {today}", ""]
    listed = False
    for key in SECTION_ORDER:
        if not groups[key]:
            continue  # omit empty subsections completely
        listed = True
        lines += [f"### {key}", ""]
        lines += [f"- {subject}" for subject in groups[key]]
        lines.append("")
    if not listed:
        since = f" since {since_tag}" if since_tag else ""
        lines += [f"- Maintenance release — no notable changes{since}.", ""]
    return "\n".join(lines).rstrip("\n") + "\n\n"


def insert_section(text: str, section: str, ver: str) -> str:
    """Pure transform: prepend an already-rendered changelog section (+ link
    footer).

    The section goes above the FIRST ``## [`` heading (newest-first order);
    the release link line is derived from the first existing ``[vX]: URL``
    footer entry (best effort — skipped when the file has no link footer).
    """
    headings = list(re.finditer(r"(?m)^## \[", text))
    if headings:
        new_text = text[: headings[0].start()] + section + text[headings[0].start():]
    else:
        new_text = text.rstrip("\n") + "\n\n" + section
    m = re.search(r"(?m)^\[v[^\]]+\]:\s*(\S+)\s*$", new_text)
    if m:
        url = re.sub(r"/v[^/\s]+$", f"/v{ver}", m.group(1))
        new_text = new_text[: m.start()] + f"[v{ver}]: {url}\n\n" + new_text[m.start():]
    return new_text


def sync_changelog(ver: str) -> None:
    """Scaffold the ``## [v<ver>]`` section ONLY when the heading is absent.

    The notes are collected from the real commit log (``git log
    <latest-tag>..HEAD``, ``chore(release)`` excluded) — never ``TODO:``
    placeholders. An existing hand-written section is never touched, so
    re-running the bump is always safe.
    """
    path = ROOT / "CHANGELOG.md"
    text = path.read_text(encoding="utf-8")
    if re.search(rf"(?m)^## \[v{re.escape(ver)}\]", text):
        print(f"+ CHANGELOG.md: `## [v{ver}]` section already present — existing notes kept")
        return
    since_tag = latest_tag()
    commits = collect_release_commits(since_tag)
    section = build_changelog_section(ver, date.today().isoformat(), commits, since_tag)
    path.write_text(insert_section(text, section, ver), encoding="utf-8")
    scope = f"since {since_tag}" if since_tag else "no previous tag found"
    print(f"+ CHANGELOG.md: `## [v{ver}]` section prepended — {len(commits)} commit(s) "
          f"{scope}, notes derived automatically (no TODO placeholders)")


def run_verification() -> int:
    """Step 5: the version-consistency guard must pass (stdio inherited)."""
    print(f"... verifying: {' '.join(VERIFY_CMD)}")
    return _run(VERIFY_CMD).returncode


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="bump.py",
        description="Bump the project version (pyproject + uv.lock + fallback "
        "constants + CHANGELOG notes derived from the commit log) and verify "
        "version consistency.",
    )
    parser.add_argument(
        "version", help="target version, e.g. 0.4.0 (a leading 'v' is tolerated)"
    )
    args = parser.parse_args(argv)

    ver = parse_version_arg(args.version)
    current = read_declared_version()
    print(f"version bump: {current} -> {ver}")
    if current == ver:
        print("... pyproject.toml already declares this version — "
              "re-running the remaining steps idempotently")

    sync_packaging(ver)
    declared = read_declared_version()  # re-read: report what ACTUALLY landed
    if declared != ver:
        fail(f"packaging sync did not take effect (declared={declared})")

    sync_fallback_constants(ver)
    sync_changelog(ver)

    rc = run_verification()
    if rc != 0:
        fail(
            f"verification failed — tests/test_app_version.py expects every "
            f"version surface to match pyproject.toml (v{ver}); fix the "
            "drift and re-run this script",
            code=rc or 2,
        )
    print(f"\n[ok] v{ver} finalized: pyproject.toml + uv.lock + fallback constants "
          "in sync, CHANGELOG ready, version tests green.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
