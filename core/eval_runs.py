"""Run data layer for Eval Lab (Step 1).

Owns everything related to persisted evaluation runs under ``runs/eval/<run_id>/``:

* **Schema v2** for ``meta.json`` (``build_meta`` / ``save_meta``) plus a read-only
  **v1 (legacy) -> v2 adapter** (``normalize_meta``) that never mutates files on disk.
* **Defensive readers** (audit P0#1): ``load_meta``, ``read_run_artifact`` and
  ``run_health`` degrade gracefully on missing/corrupt files (log a warning and
  return ``None`` / a report dataclass); they never raise on bad disk state.
* **Orphan run management** (audit P0#2): ``detect_orphans``, ``delete_all`` and
  ``migrate_legacy_runs`` make run folders without a usable ``meta.json`` visible
  and removable instead of silently accumulating on disk.
* **Run listing & informative labels** (audit P1#7): ``list_runs`` +
  ``format_run_label`` produce "date + models + quant + [Single]/[A/B] + [Judged]"
  labels for the run selector.
* **Cross-run analytics** (Pillar 4): ``collect_summaries`` flattens every
  ``meta.json`` into a Polars DataFrame (without opening the large JSONL
  artifacts), feeding ``personal_leaderboard``, ``quantization_history`` and
  ``regression_tracking``.

Naming convention: ``model_a`` / ``model_b`` everywhere (matching
``pages/1_Arena.py``). Legacy JSONL columns (``base_*`` / ``gguf_*`` prefixes and
``*_base`` / ``*_gguf`` suffixes) are aliased to ``model_a_*`` / ``model_b_*``
names **on read** by ``read_run_artifact``; files on disk are never rewritten.

Note: writing ``meta.json`` during an actual evaluation run is done by
``core/eval_runner.py`` (Step 4). This module defines the schema, reads,
normalizes, lists, deletes and summarizes runs; ``summary_metrics`` values are
computed upstream (Step 4) and only read here.
"""
from __future__ import annotations

import copy
import json
import logging
import math
import os
import re
import shutil
import tempfile
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Literal

import pandas as pd
import polars as pl

from core.data_engine import as_float, read_jsonl

logger = logging.getLogger(__name__)

EngineType = Literal["polars", "pandas"]

# --- Constants -----------------------------------------------------------------
# Project root = parent of the ``core/`` package directory.
BASE_DIR = Path(__file__).resolve().parents[1]
RUNS_DIR = BASE_DIR / "runs" / "eval"
LEGACY_RUNS_DIR = BASE_DIR / "runs"

SCHEMA_VERSION = 2
RUN_ID_PREFIX = "run_"

MODE_SINGLE = "single"
MODE_AB = "ab"
VALID_MODES = (MODE_SINGLE, MODE_AB)

# Artifact file names inside a run directory.
ARTIFACT_SUITE = "suite.jsonl"
ARTIFACT_MODEL_A = "model_a.jsonl"
ARTIFACT_MODEL_B = "model_b.jsonl"
ARTIFACT_NLP = "nlp.jsonl"
ARTIFACT_JUDGE = "judge.jsonl"
KNOWN_ARTIFACTS = (
    ARTIFACT_SUITE,
    ARTIFACT_MODEL_A,
    ARTIFACT_MODEL_B,
    ARTIFACT_NLP,
    ARTIFACT_JUDGE,
)
# Artifacts that MUST exist for a run of the given mode to be considered complete.
REQUIRED_ARTIFACTS: dict[str, tuple[str, ...]] = {
    MODE_SINGLE: (ARTIFACT_SUITE, ARTIFACT_MODEL_A),
    MODE_AB: (ARTIFACT_SUITE, ARTIFACT_MODEL_A, ARTIFACT_MODEL_B),
}

# Legacy (v1) JSONL column families aliased on read (see ``_alias_legacy_columns``).
_LEGACY_PREFIX_ALIASES = {"base_": "model_a_", "gguf_": "model_b_"}
_LEGACY_SUFFIX_ALIASES = {"_base": "_model_a", "_gguf": "_model_b"}

# v1 judge "model" placeholders written by the legacy page when judging was off.
_V1_JUDGE_MODEL_PLACEHOLDERS = (None, "", "None", "none")

_RUN_NAME_DATE_RE = re.compile(r"^run_(\d{8})_(\d{6})")

__all__ = [
    "BASE_DIR",
    "RUNS_DIR",
    "LEGACY_RUNS_DIR",
    "SCHEMA_VERSION",
    "RUN_ID_PREFIX",
    "MODE_SINGLE",
    "MODE_AB",
    "VALID_MODES",
    "KNOWN_ARTIFACTS",
    "REQUIRED_ARTIFACTS",
    "RunHealth",
    "RunInfo",
    "make_run_id",
    "build_meta",
    "save_meta",
    "normalize_meta",
    "load_meta",
    "read_run_artifact",
    "run_health",
    "detect_orphans",
    "list_runs",
    "format_run_label",
    "delete_run",
    "delete_all",
    "migrate_legacy_runs",
    "collect_summaries",
    "personal_leaderboard",
    "quantization_history",
    "regression_tracking",
]


# --- Data types -----------------------------------------------------------------
@dataclass
class RunHealth:
    """Artifact integrity + readability report for one run directory (P0#1).

    ``is_orphan`` is True when the directory exists but has no *usable*
    ``meta.json`` (missing, corrupt, or not a JSON object) — such runs cannot be
    identified or managed and are surfaced by ``detect_orphans`` (P0#2).
    """

    run_dir: Path
    exists: bool = False
    has_meta: bool = False
    meta: dict | None = None
    meta_corrupt: bool = False
    is_orphan: bool = False
    mode: str | None = None
    artifacts_present: list[str] = field(default_factory=list)
    missing_required: list[str] = field(default_factory=list)
    corrupt_artifacts: list[str] = field(default_factory=list)

    @property
    def is_healthy(self) -> bool:
        """True when the run is complete: meta readable, no missing/corrupt artifacts."""
        return (
            self.exists
            and not self.is_orphan
            and not self.missing_required
            and not self.corrupt_artifacts
        )


@dataclass
class RunInfo:
    """Lightweight listing record for one run directory (meta.json only, no JSONL reads)."""

    path: Path
    name: str
    mode: str | None = None
    is_orphan: bool = False
    is_judged: bool = False
    created_at: str | None = None
    label_a: str | None = None
    label_b: str | None = None
    quant_a: str | None = None
    quant_b: str | None = None
    num_questions: int | None = None
    schema_version: int | None = None
    meta: dict | None = None


# --- Small helpers ----------------------------------------------------------------
def make_run_id(now: datetime | None = None) -> str:
    """Generate a run id like ``run_20261221_120000`` (local time)."""
    return (now or datetime.now()).strftime(f"{RUN_ID_PREFIX}%Y%m%d_%H%M%S")


def _as_int(val: Any) -> int | None:
    """Coerce a JSON scalar to ``int``; ``None`` when missing/invalid (floats truncate)."""
    f = as_float(val)
    if f is None:
        return None
    try:
        return int(f)
    except (OverflowError, ValueError):
        return None


def _json_safe(obj: Any) -> Any:
    """Convert NaN/inf and NumPy scalars into RFC 8259 compliant JSON types.

    Mirrors ``core.data_engine._json_safe`` so ``meta.json`` never contains
    non-standard literals (``NaN``/``Infinity``).
    """
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, int):
        return int(obj)
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if hasattr(obj, "item") and callable(obj.item):
        return _json_safe(obj.item())
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _validate_artifact_name(name: str) -> str:
    """Reject anything that is not a plain file name (path traversal guard)."""
    if not isinstance(name, str) or not name or "/" in name or "\\" in name or Path(name).name != name:
        raise ValueError(f"Invalid artifact name: {name!r} (expected a plain file name like 'suite.jsonl')")
    return name


def _mtime_iso(path: Path) -> str | None:
    """ISO timestamp of a directory's mtime (fallback when meta.json is unusable)."""
    try:
        return datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="seconds")
    except OSError:
        return None


# --- Schema v2: builders -----------------------------------------------------------
_MODEL_DEFAULTS: dict[str, Any] = {
    "label": None,
    "short_name": None,
    "family_key": None,
    "quant_label": None,
    "param_count_b": None,
    "source_type": None,
    "profile": {},
}
_SUITE_DEFAULTS: dict[str, Any] = {
    "suite_id": None,
    "suite_source": None,
    "sample_mode": None,
    "seed": None,
    "num_questions": None,
    "test_types": [],
    "categories": [],
}
_SUMMARY_METRIC_KEYS = (
    "rouge1_mean",
    "rougeL_mean",
    "em_mean",
    "rule_pass_pct",
    "tok_per_sec_mean",
    "latency_sec_mean",
    "tokens_mean",
    "judge_score_mean",
    "error_count",
)
_MODEL_SUMMARY_DEFAULTS: dict[str, Any] = {k: None for k in _SUMMARY_METRIC_KEYS}
_AB_SUMMARY_DEFAULTS: dict[str, Any] = {
    "judge_score_diff": None,
    "rouge1_diff": None,
    "rule_pass_diff_pct": None,
    "bootstrap_ci_95": None,
}
_JUDGE_DEFAULTS: dict[str, Any] = {
    "enabled": False,
    "kind": None,
    "model": None,
    "lang": None,
    "route_note": "",
    "prompt_tokens": 0,
    "completion_tokens": 0,
    "total_tokens": 0,
}
_VALID_JUDGE_KINDS = (None, "pairwise", "pointwise")


def _norm_model_entry(entry: Any, role: str, *, strict: bool) -> dict | None:
    """Normalize one model descriptor to the v2 shape (missing fields -> None).

    ``None`` input yields ``None``. Unknown extra keys are preserved. With
    ``strict=True`` (writers) type errors raise; with ``strict=False`` (readers)
    malformed input is logged and replaced by an all-``None`` entry.
    """
    if entry is None:
        return None
    if not isinstance(entry, dict):
        if strict:
            raise TypeError(f"model_{role} must be a dict or None, got {type(entry).__name__}")
        logger.warning("normalize: model_%s is not a dict (%s); using empty entry", role, type(entry).__name__)
        return {**_MODEL_DEFAULTS, "profile": {}}
    out = {**_MODEL_DEFAULTS, "profile": {}}
    out.update(entry)
    profile = out.get("profile")
    if profile is None:
        out["profile"] = {}
    elif not isinstance(profile, dict):
        if strict:
            raise TypeError(f"model_{role}['profile'] must be a dict or None, got {type(profile).__name__}")
        logger.warning("normalize: model_%s['profile'] is not a dict; resetting to {}", role)
        out["profile"] = {}
    return out


def _norm_suite(info: Any, *, strict: bool) -> dict:
    """Normalize the ``suite`` block (missing fields -> defaults; extra keys preserved)."""
    if info is None:
        info = {}
    if not isinstance(info, dict):
        if strict:
            raise TypeError(f"suite_info must be a dict or None, got {type(info).__name__}")
        logger.warning("normalize: suite block is not a dict (%s); using defaults", type(info).__name__)
        info = {}
    out = {**_SUITE_DEFAULTS, "test_types": [], "categories": []}
    out.update(info)
    for key in ("test_types", "categories"):
        val = out.get(key)
        if val is None:
            out[key] = []
        elif isinstance(val, list):
            out[key] = [str(v) for v in val]
        else:
            out[key] = [str(val)]
    for key in ("seed", "num_questions"):
        raw_val = out.get(key)
        if raw_val is None:
            out[key] = None
            continue
        coerced = _as_int(raw_val)
        if coerced is None:
            if strict:
                raise ValueError(f"suite.{key} is not an integer: {raw_val!r}")
            logger.warning("normalize: suite.%s is not an integer (%r); nulling", key, raw_val)
            coerced = None
        out[key] = coerced
    return out


def _norm_summary(summary: Any, mode: str, *, strict: bool) -> dict:
    """Normalize ``summary_metrics``; enforce single-mode invariants (model_b/ab -> null)."""
    out: dict[str, Any] = {"model_a": None, "model_b": None, "ab": None}
    if summary is None:
        return out
    if not isinstance(summary, dict):
        if strict:
            raise TypeError(f"summary_metrics must be a dict or None, got {type(summary).__name__}")
        logger.warning("normalize: summary_metrics is not a dict (%s); nulling", type(summary).__name__)
        return out
    for role in ("model_a", "model_b"):
        block = summary.get(role)
        if block is None:
            continue
        if not isinstance(block, dict):
            if strict:
                raise TypeError(f"summary_metrics.{role} must be a dict or None, got {type(block).__name__}")
            logger.warning("normalize: summary_metrics.%s is not a dict; nulling", role)
            continue
        out[role] = {**_MODEL_SUMMARY_DEFAULTS, **block}
    ab = summary.get("ab")
    if ab is not None:
        if not isinstance(ab, dict):
            if strict:
                raise TypeError(f"summary_metrics.ab must be a dict or None, got {type(ab).__name__}")
            logger.warning("normalize: summary_metrics.ab is not a dict; nulling")
        else:
            out["ab"] = {**_AB_SUMMARY_DEFAULTS, **ab}
    if mode == MODE_SINGLE:  # schema invariant: single runs never carry B-side summaries
        out["model_b"] = None
        out["ab"] = None
    return out


def _norm_judge(info: Any, mode: str, *, strict: bool) -> dict:
    """Normalize the ``judge`` block (defaults filled; ``enabled`` coerced to bool)."""
    if info is None:
        info = {}
    if not isinstance(info, dict):
        if strict:
            raise TypeError(f"judge_info must be a dict or None, got {type(info).__name__}")
        logger.warning("normalize: judge block is not a dict (%s); using defaults", type(info).__name__)
        info = {}
    out = dict(_JUDGE_DEFAULTS)
    out.update(info)
    out["enabled"] = bool(out.get("enabled"))
    kind = out.get("kind")
    if kind not in _VALID_JUDGE_KINDS:
        if strict:
            raise ValueError(f"judge.kind must be one of {_VALID_JUDGE_KINDS}, got {kind!r}")
        logger.warning("normalize: invalid judge.kind %r; nulling", kind)
        kind = None
    if kind == "pairwise" and mode == MODE_SINGLE and strict:
        raise ValueError("judge.kind='pairwise' is only valid for mode='ab' (single runs use pointwise)")
    out["kind"] = kind
    note = out.get("route_note")
    out["route_note"] = "" if note is None else str(note)
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        raw = out.get(key)
        val = _as_int(raw)
        if raw is not None and val is None:
            if strict:
                raise ValueError(f"judge.{key} is not an integer: {raw!r}")
            val = 0
        out[key] = 0 if val is None else val
    return out


def _norm_artifacts(artifacts: Any, mode: str, *, strict: bool) -> list[str]:
    """Normalize the ``artifacts`` list (dedupe; single mode drops ``model_b.jsonl``).

    ``None`` means "not declared": writers default to the mode's required set,
    readers default to an empty list (disk state is authoritative for health).
    """
    if artifacts is None:
        return list(REQUIRED_ARTIFACTS[mode]) if strict else []
    if not isinstance(artifacts, (list, tuple)):
        if strict:
            raise TypeError(f"artifacts must be a list or None, got {type(artifacts).__name__}")
        logger.warning("normalize: artifacts is not a list (%s); using []", type(artifacts).__name__)
        return []
    seen: set[str] = set()
    out: list[str] = []
    for raw in artifacts:
        name = str(raw)
        try:
            _validate_artifact_name(name)
        except ValueError:
            if strict:
                raise
            logger.warning("normalize: dropping invalid artifact name %r", name)
            continue
        if name in seen:
            continue
        seen.add(name)
        out.append(name)
    if mode == MODE_SINGLE:  # schema invariant: model_b.jsonl never belongs to a single run
        out = [a for a in out if a != ARTIFACT_MODEL_B]
    return out


def build_meta(
    mode: str,
    model_a: dict,
    model_b: dict | None = None,
    suite_info: dict | None = None,
    summary_metrics: dict | None = None,
    judge_info: dict | None = None,
    *,
    run_id: str | None = None,
    created_at: str | None = None,
    artifacts: list[str] | None = None,
) -> dict:
    """Build a complete ``meta.json`` dict following schema v2 (TASK_SPEC §2).

    Enforces the mode invariants: ``mode='single'`` nulls ``model_b``,
    ``summary_metrics.model_b`` and ``summary_metrics.ab`` and drops
    ``model_b.jsonl`` from ``artifacts``; ``mode='ab'`` requires ``model_b``.
    Both model entries must carry a non-empty ``label``. Missing sub-fields
    fall back to schema defaults (``profile`` -> ``{}``); unknown extra keys
    are preserved for forward compatibility.
    """
    if mode not in VALID_MODES:
        raise ValueError(f"mode must be one of {VALID_MODES}, got {mode!r}")
    ma = _norm_model_entry(model_a, "a", strict=True)
    if ma is None or not ma.get("label"):
        raise ValueError("model_a is required and must contain a non-empty 'label'")
    if mode == MODE_SINGLE and model_b is not None:
        raise ValueError("mode='single' does not allow model_b")
    if mode == MODE_AB and model_b is None:
        raise ValueError("mode='ab' requires model_b")
    mb = _norm_model_entry(model_b, "b", strict=True) if mode == MODE_AB else None
    if mb is not None and not mb.get("label"):
        raise ValueError("model_b is required for mode='ab' and must contain a non-empty 'label'")
    return {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id or make_run_id(),
        "created_at": created_at or datetime.now().isoformat(timespec="seconds"),
        "mode": mode,
        "model_a": ma,
        "model_b": mb,
        "suite": _norm_suite(suite_info, strict=True),
        "summary_metrics": _norm_summary(summary_metrics, mode, strict=True),
        "judge": _norm_judge(judge_info, mode, strict=True),
        "artifacts": _norm_artifacts(artifacts, mode, strict=True),
    }


def save_meta(run_dir: str | Path, meta: dict) -> None:
    """Atomically write ``meta.json`` into ``run_dir`` (temp file + ``os.replace``).

    Creates ``run_dir`` when needed. Raises ``TypeError`` for non-dict input and
    ``ValueError`` for non-finite floats (meta must be JSON-safe; build with
    ``build_meta`` and compute metrics NaN-free upstream).
    """
    if not isinstance(meta, dict):
        raise TypeError(f"meta must be a dict, got {type(meta).__name__}")
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "meta.json"
    fd, tmp_name = tempfile.mkstemp(prefix=".meta.json.", suffix=".tmp", dir=str(run_dir))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(_json_safe(meta), indent=2, ensure_ascii=False, allow_nan=False))
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


# --- Schema v2: legacy adapter ------------------------------------------------------
def _detect_schema_version(raw: dict) -> int:
    """Best-effort schema version detection for a raw meta dict."""
    sv = raw.get("schema_version")
    if isinstance(sv, bool):
        sv = None
    if isinstance(sv, (int, float)) and sv >= 1:
        return int(sv)
    if isinstance(sv, str) and sv.strip().isdigit() and int(sv.strip()) >= 1:
        return int(sv.strip())
    # No usable version marker: infer from shape (v1 keys win over v2 shape).
    if "model_a_label" in raw or "judge_enabled" in raw or "model_b_label" in raw:
        return 1
    if isinstance(raw.get("model_a"), dict) or isinstance(raw.get("suite"), dict):
        return SCHEMA_VERSION
    return 1


def _v1_model_entry(label: Any) -> dict:
    """Build a v2 model entry from a v1 label string (derived fields stay None)."""
    entry = {**_MODEL_DEFAULTS, "profile": {}}
    entry["label"] = str(label) if label not in (None, "") else None
    return entry


def _v1_to_v2(v1: dict) -> dict:
    """Map a legacy v1 meta dict onto the v2 shape (read-only; no disk writes)."""
    label_b = v1.get("model_b_label")
    mode = MODE_AB if label_b not in (None, "") else MODE_SINGLE
    judge_enabled = bool(v1.get("judge_enabled"))
    judge_model = v1.get("judge_model")
    if not judge_enabled or judge_model in _V1_JUDGE_MODEL_PLACEHOLDERS:
        judge_model = None
    suite: dict[str, Any] = {
        "suite_id": None,
        "suite_source": None,
        "sample_mode": None,
        "seed": None,
        "num_questions": _as_int(v1.get("num_questions")),
        "test_types": [],
        "categories": [],
    }
    if v1.get("suite_summary"):
        suite["suite_summary"] = str(v1["suite_summary"])  # extra key: human-readable v1 summary
    judge = {
        "enabled": judge_enabled,
        "kind": "pairwise" if judge_enabled else None,
        "model": judge_model,
        "lang": v1.get("judge_lang"),
        "route_note": str(v1.get("judge_route_note") or ""),
        "prompt_tokens": _as_int(v1.get("judge_prompt_tokens")) or 0,
        "completion_tokens": _as_int(v1.get("judge_completion_tokens")) or 0,
        "total_tokens": _as_int(v1.get("judge_total_tokens")) or 0,
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "run_id": v1.get("run_id"),
        "created_at": v1.get("created_at"),
        "mode": mode,
        "model_a": _v1_model_entry(v1.get("model_a_label")),
        "model_b": _v1_model_entry(label_b) if mode == MODE_AB else None,
        "suite": suite,
        "summary_metrics": {"model_a": None, "model_b": None, "ab": None},
        "judge": judge,
        "artifacts": [],  # v1 metas do not declare artifacts; disk state is authoritative
    }


def _fill_v2(data: dict) -> dict:
    """Return a shape-complete v2 dict: fill missing keys, enforce mode invariants."""
    mode = data.get("mode")
    if mode not in VALID_MODES:
        inferred = MODE_AB if isinstance(data.get("model_b"), dict) else MODE_SINGLE
        logger.warning("normalize: invalid/missing mode %r; inferred %r", data.get("mode"), inferred)
        mode = inferred
    sv = data.get("schema_version")
    schema_version = sv if isinstance(sv, int) and not isinstance(sv, bool) and sv >= 2 else SCHEMA_VERSION
    return {
        "schema_version": schema_version,
        "run_id": data.get("run_id"),
        "created_at": data.get("created_at"),
        "mode": mode,
        "model_a": _norm_model_entry(data.get("model_a"), "a", strict=False) or {**_MODEL_DEFAULTS, "profile": {}},
        "model_b": _norm_model_entry(data.get("model_b"), "b", strict=False) if mode == MODE_AB else None,
        "suite": _norm_suite(data.get("suite"), strict=False),
        "summary_metrics": _norm_summary(data.get("summary_metrics"), mode, strict=False),
        "judge": _norm_judge(data.get("judge"), mode, strict=False),
        "artifacts": _norm_artifacts(data.get("artifacts"), mode, strict=False),
    }


def normalize_meta(raw: dict) -> dict:
    """Adapter mapping any stored meta dict to the complete v2 shape (read-only).

    * v1 (legacy) metas are mapped field-by-field (``model_a_label`` ->
      ``model_a.label``, ``judge_enabled`` -> ``judge.enabled``, ...); fields with
      no v1 counterpart become ``None``/defaults. Disk files are never mutated.
    * v2 metas pass through with missing keys filled from schema defaults.
    * Mode invariants are enforced on read: ``mode='single'`` yields ``model_b``
      ``None`` and no ``model_b.jsonl`` artifact entry.
    * The input dict is never modified (a deep copy is processed).

    Raises ``TypeError`` only when ``raw`` is not a dict; malformed *values*
    inside an otherwise valid meta are tolerated (logged, defaulted).
    """
    if not isinstance(raw, dict):
        raise TypeError(f"meta must be a dict, got {type(raw).__name__}")
    data = copy.deepcopy(raw)
    version = _detect_schema_version(data)
    if version < 2:
        return _fill_v2(_v1_to_v2(data))
    return _fill_v2(data)


# --- Defensive readers (P0#1) --------------------------------------------------------
def load_meta(run_dir: str | Path) -> dict | None:
    """Read ``<run_dir>/meta.json`` defensively and return the normalized v2 dict.

    Returns ``None`` (with a logged warning, never an exception) when the file
    is missing, unreadable, not valid JSON, not a JSON object, or cannot be
    normalized. ``None`` is the signal for "orphan/unusable run" (P0#2).
    """
    run_dir = Path(run_dir)
    path = run_dir / "meta.json"
    if not path.is_file():
        logger.warning("meta.json not found for run: %s", run_dir)
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        logger.warning("Corrupt meta.json in %s: %s", run_dir, exc)
        return None
    if not isinstance(raw, dict):
        logger.warning("meta.json in %s is not a JSON object (%s)", run_dir, type(raw).__name__)
        return None
    try:
        return normalize_meta(raw)
    except Exception:  # pragma: no cover - normalize_meta is tolerant by design
        logger.warning("Unreadable meta.json in %s", run_dir, exc_info=True)
        return None


def _df_height(df: pl.DataFrame | pd.DataFrame) -> int:
    return df.height if isinstance(df, pl.DataFrame) else len(df)


def _alias_legacy_columns(df: pl.DataFrame | pd.DataFrame, engine: EngineType) -> pl.DataFrame | pd.DataFrame:
    """Rename legacy v1 JSONL columns to the model_a/model_b convention (on read).

    Prefix rules: ``base_X`` -> ``model_a_X``, ``gguf_X`` -> ``model_b_X``.
    Suffix rules: ``X_base`` -> ``X_model_a``, ``X_gguf`` -> ``X_model_b``
    (e.g. ``score_base`` -> ``score_model_a``, ``rule_pass_base`` -> ``rule_pass_model_a``).
    Renames that would collide with an existing column are skipped with a warning.
    """
    columns = list(df.columns)
    existing = set(columns)
    rename: dict[str, str] = {}
    for col in columns:
        new = col
        for prefix, replacement in _LEGACY_PREFIX_ALIASES.items():
            if col.startswith(prefix) and len(col) > len(prefix):
                new = replacement + col[len(prefix):]
                break
        else:
            for suffix, replacement in _LEGACY_SUFFIX_ALIASES.items():
                if col.endswith(suffix) and len(col) > len(suffix):
                    new = col[: -len(suffix)] + replacement
                    break
        if new == col:
            continue
        if new in existing:
            logger.warning("legacy column alias skipped (target exists): %r -> %r", col, new)
            continue
        rename[col] = new
    if not rename:
        return df
    if engine == "polars":
        return df.rename(rename)
    return df.rename(columns=rename)


def read_run_artifact(
    run_dir: str | Path,
    name: str,
    engine: EngineType = "polars",
) -> pl.DataFrame | pd.DataFrame | None:
    """Read one run artifact (``suite.jsonl``, ``model_a.jsonl``, ...) defensively.

    Returns a DataFrame via ``core.data_engine.read_jsonl`` with legacy columns
    aliased to ``model_a_*``/``model_b_*``. Returns ``None`` (warning logged,
    never raises) when the artifact is missing, empty, or unparseable.
    ``ValueError`` is raised for an invalid ``name`` (path traversal guard) or
    an invalid ``engine`` — those are programming errors, not disk states.
    """
    _validate_artifact_name(name)
    if engine not in ("polars", "pandas"):
        raise ValueError(f"Invalid engine: {engine!r} (expected 'polars' or 'pandas')")
    path = Path(run_dir) / name
    if not path.is_file():
        logger.warning("Missing run artifact: %s", path)
        return None
    try:
        df = read_jsonl(path, engine)
    except Exception as exc:  # P0#1: corrupt/empty JSONL must not crash report views
        logger.warning("Corrupt or unreadable run artifact %s: %s", path, exc)
        return None
    if _df_height(df) == 0:
        logger.warning("Empty run artifact: %s", path)
        return None
    return _alias_legacy_columns(df, engine)


def run_health(run_dir: str | Path) -> RunHealth:
    """Report artifact completeness + readability for one run directory (P0#1).

    Never raises: a missing directory yields ``exists=False``; a missing or
    corrupt ``meta.json`` yields ``is_orphan=True``. Present artifacts are fully
    parsed to detect corruption (runs are lab-scale, so this stays cheap);
    artifacts of an unknown mode (orphans) are not required-checks.
    """
    run_dir = Path(run_dir)
    if not run_dir.is_dir():
        return RunHealth(run_dir=run_dir, exists=False)
    health = RunHealth(run_dir=run_dir, exists=True)
    if (run_dir / "meta.json").is_file():
        health.meta = load_meta(run_dir)
        health.has_meta = health.meta is not None
        health.meta_corrupt = not health.has_meta
    health.is_orphan = not health.has_meta
    if health.meta is not None:
        health.mode = health.meta.get("mode")
    health.artifacts_present = [a for a in KNOWN_ARTIFACTS if (run_dir / a).is_file()]
    required = REQUIRED_ARTIFACTS.get(health.mode or "", ())
    health.missing_required = [a for a in required if a not in health.artifacts_present]
    for artifact in health.artifacts_present:
        if read_run_artifact(run_dir, artifact) is None:
            health.corrupt_artifacts.append(artifact)
    return health


def detect_orphans(runs_dir: str | Path = RUNS_DIR) -> list[Path]:
    """List run folders without a usable ``meta.json`` (audit P0#2).

    A ``run_*`` directory is an orphan when ``meta.json`` is missing, corrupt,
    or not a JSON object — such runs are invisible to the legacy selector and
    accumulate on disk. Folders that do not use the ``run_`` prefix are never
    considered runs (and never touched by cleanup).
    """
    runs_dir = Path(runs_dir)
    if not runs_dir.is_dir():
        return []
    orphans: list[Path] = []
    for p in sorted(runs_dir.iterdir()):
        if p.is_dir() and p.name.startswith(RUN_ID_PREFIX) and load_meta(p) is None:
            orphans.append(p)
    return orphans


# --- Listing & labels (P1#7) -----------------------------------------------------------
def _run_info(path: Path, meta: dict) -> RunInfo:
    model_a = meta.get("model_a") or {}
    model_b = meta.get("model_b") or {}
    judge = meta.get("judge") or {}
    suite = meta.get("suite") or {}
    is_ab = meta.get("mode") == MODE_AB
    return RunInfo(
        path=path,
        name=path.name,
        mode=meta.get("mode"),
        is_orphan=False,
        is_judged=bool(judge.get("enabled")),
        created_at=meta.get("created_at") or _mtime_iso(path),
        label_a=model_a.get("label") or model_a.get("short_name"),
        label_b=(model_b.get("label") or model_b.get("short_name")) if is_ab else None,
        quant_a=model_a.get("quant_label"),
        quant_b=model_b.get("quant_label") if is_ab else None,
        num_questions=_as_int(suite.get("num_questions")),
        schema_version=_as_int(meta.get("schema_version")),
        meta=meta,
    )


def _orphan_info(path: Path) -> RunInfo:
    return RunInfo(
        path=path,
        name=path.name,
        mode=None,
        is_orphan=True,
        is_judged=(path / ARTIFACT_JUDGE).is_file(),
        created_at=_mtime_iso(path),
        meta=None,
    )


def list_runs(runs_dir: str | Path = RUNS_DIR, include_orphans: bool = True) -> list[RunInfo]:
    """List run directories (newest first) as ``RunInfo`` records.

    Only ``run_*`` directories are considered. Each record carries the
    normalized meta (``None`` for orphans); JSONL artifacts are never opened.
    With ``include_orphans=False`` unusable runs are hidden (the default keeps
    them visible so they can be surfaced and cleaned up, P0#2).
    """
    runs_dir = Path(runs_dir)
    if not runs_dir.is_dir():
        return []
    infos: list[RunInfo] = []
    for p in sorted(runs_dir.iterdir()):
        if not (p.is_dir() and p.name.startswith(RUN_ID_PREFIX)):
            continue
        meta = load_meta(p)
        if meta is None:
            if include_orphans:
                infos.append(_orphan_info(p))
        else:
            infos.append(_run_info(p, meta))
    # created_at is ISO-8601 -> lexicographic order is chronological; name breaks ties.
    infos.sort(key=lambda i: (i.created_at or "", i.name), reverse=True)
    return infos


def _format_created(created_at: str | None) -> str | None:
    """Format an ISO timestamp as 'YYYY-MM-DD HH:MM'; raw string when unparsable."""
    if not created_at:
        return None
    try:
        return datetime.fromisoformat(str(created_at)).strftime("%Y-%m-%d %H:%M")
    except ValueError:
        return str(created_at)


def _date_from_run_name(name: str) -> str | None:
    """Extract 'YYYY-MM-DD HH:MM' from a ``run_YYYYMMDD_HHMMSS`` folder name."""
    m = _RUN_NAME_DATE_RE.match(name)
    if not m:
        return None
    try:
        dt = datetime.strptime(f"{m.group(1)} {m.group(2)}", "%Y%m%d %H%M%S")
    except ValueError:
        return None
    return dt.strftime("%Y-%m-%d %H:%M")


def _model_with_quant(label: str | None, quant: str | None, fallback: str) -> str:
    name = str(label) if label else fallback
    return f"{name} ({quant})" if quant else name


def format_run_label(info: RunInfo) -> str:
    """Informative selector label (audit P1#7): date + models + quant + mode + judged.

    Examples::

        2026-12-21 12:00 · Qwen3.5-9B (BF16) vs KTS-Bilge (Q8_0) · [A/B] · [Judged]
        2026-12-20 22:46 · Unknown run · [Orphan]
    """
    date_part = _format_created(info.created_at) or _date_from_run_name(info.name) or "unknown date"
    if info.is_orphan:
        return " · ".join([date_part, "Unknown run", "[Orphan]"])
    models = [_model_with_quant(info.label_a, info.quant_a, "Model A")]
    if info.mode == MODE_AB and (info.label_b or info.quant_b):
        models.append(_model_with_quant(info.label_b, info.quant_b, "Model B"))
    if info.mode == MODE_SINGLE:
        mode_tag = "[Single]"
    elif info.mode == MODE_AB:
        mode_tag = "[A/B]"
    else:
        mode_tag = "[?]"
    tags = [mode_tag]
    if info.is_judged:
        tags.append("[Judged]")
    return " · ".join([date_part, " vs ".join(models), *tags])


# --- Deletion & migration (P0#2) --------------------------------------------------------
# Windows lock-safe deletion (2026-12-22 Phase-3 hardening): antivirus / search
# indexer / a still-closing file handle can hold a just-written run file for a
# few hundred ms, making the FIRST rmtree attempt fail with PermissionError or
# another OSError. Retry with exponential backoff before giving up. ``delete_all``
# keeps iterating across the remaining runs and reports stubborn paths through
# the optional ``failures_out`` list — the int return contract (how many runs
# were removed) is unchanged for existing callers.
_DELETE_RETRY_ATTEMPTS = 4
_DELETE_RETRY_BASE_DELAY_SEC = 0.05


def _rmtree_with_retry(path: Path, *, attempts: int = _DELETE_RETRY_ATTEMPTS) -> None:
    """``shutil.rmtree`` with exponential-backoff retries for transient locks.

    Raises the LAST OSError when every attempt failed (callers decide whether
    to surface it via ``failures_out`` or a log line).
    """
    attempts = max(1, int(attempts))
    last_exc: OSError | None = None
    for attempt in range(attempts):
        try:
            shutil.rmtree(path)
            return
        except OSError as exc:
            last_exc = exc
            if attempt + 1 < attempts:
                time.sleep(_DELETE_RETRY_BASE_DELAY_SEC * (2 ** attempt))
    assert last_exc is not None  # attempts >= 1 guarantees one recorded failure
    raise last_exc


def delete_run(run_dir: str | Path, *, failures_out: list | None = None) -> None:
    """Delete one run directory recursively. Missing directories are a no-op.

    Retry-with-backoff (Windows lock-safe, Phase-3): after all attempts fail
    the error is logged and recorded in ``failures_out`` (when given) — a
    stubborn file lock never crashes the caller.
    """
    run_dir = Path(run_dir)
    if not run_dir.is_dir():
        logger.warning("delete_run: not a directory, skipping: %s", run_dir)
        return
    try:
        _rmtree_with_retry(run_dir)
    except OSError as exc:
        logger.error("delete_run: could not delete %s after retries: %s", run_dir, exc)
        if failures_out is not None:
            failures_out.append(str(run_dir))
        return
    logger.info("Deleted run directory: %s", run_dir)


def delete_all(
    runs_dir: str | Path = RUNS_DIR,
    include_orphans: bool = True,
    *,
    failures_out: list | None = None,
) -> int:
    """Delete all ``run_*`` directories; return how many were removed.

    With ``include_orphans=True`` (default, P0#2) runs without a usable
    ``meta.json`` are removed too; with ``False`` only identifiable runs are.
    Anything not prefixed with ``run_`` is never touched. A run whose deletion
    keeps failing (Windows lock) does NOT abort the sweep: iteration continues
    with the remaining runs, the failed path is appended to ``failures_out``
    (when given) and excluded from the returned count.
    """
    runs_dir = Path(runs_dir)
    if not runs_dir.is_dir():
        return 0
    deleted = 0
    for p in sorted(runs_dir.iterdir()):
        if not (p.is_dir() and p.name.startswith(RUN_ID_PREFIX)):
            continue
        if not include_orphans and load_meta(p) is None:
            continue
        failures_before = len(failures_out) if failures_out is not None else 0
        delete_run(p, failures_out=failures_out)
        if failures_out is None or len(failures_out) == failures_before:
            deleted += 1
    return deleted


def migrate_legacy_runs(
    runs_dir: str | Path = RUNS_DIR,
    legacy_dir: str | Path = LEGACY_RUNS_DIR,
) -> None:
    """Move legacy ``run_*`` folders from ``runs/`` into ``runs/eval/``.

    Orphan folders (no ``meta.json``) are moved as well so they become visible
    to ``detect_orphans``/``delete_all`` instead of hiding in the root. An
    existing destination is never overwritten (warning + skip). Meta files are
    NOT rewritten: v1 -> v2 mapping happens at read time (``normalize_meta``).
    """
    runs_dir = Path(runs_dir)
    legacy_dir = Path(legacy_dir)
    if not legacy_dir.is_dir():
        return
    runs_dir.mkdir(parents=True, exist_ok=True)
    for p in sorted(legacy_dir.iterdir()):
        if not (p.is_dir() and p.name.startswith(RUN_ID_PREFIX)):
            continue
        dest = runs_dir / p.name
        if dest.exists():
            logger.warning("migrate_legacy_runs: destination exists, skipping: %s", dest)
            continue
        shutil.move(str(p), str(dest))
        logger.info("Migrated legacy run folder: %s -> %s", p, dest)


# --- Cross-run analytics (Pillar 4) -------------------------------------------------------
# Flat summary schema: one row per run, built ONLY from meta.json files.
_SUMMARY_SCHEMA: dict[str, pl.DataType] = {
    "run_id": pl.String,
    "path": pl.String,
    "created_at": pl.String,
    "mode": pl.String,
    "is_orphan": pl.Boolean,
    "is_judged": pl.Boolean,
    "schema_version": pl.Int64,
    "model_a_label": pl.String,
    "model_a_short_name": pl.String,
    "model_a_family": pl.String,
    "model_a_quant": pl.String,
    "model_a_params_b": pl.Float64,
    "model_a_source": pl.String,
    "model_b_label": pl.String,
    "model_b_short_name": pl.String,
    "model_b_family": pl.String,
    "model_b_quant": pl.String,
    "model_b_params_b": pl.Float64,
    "model_b_source": pl.String,
    "suite_id": pl.String,
    "suite_source": pl.String,
    "sample_mode": pl.String,
    "seed": pl.Int64,
    "num_questions": pl.Int64,
    "test_types": pl.List(pl.String),
    "categories": pl.List(pl.String),
    "rouge1_mean_a": pl.Float64,
    "rougeL_mean_a": pl.Float64,
    "em_mean_a": pl.Float64,
    "rule_pass_pct_a": pl.Float64,
    "tok_per_sec_mean_a": pl.Float64,
    "latency_sec_mean_a": pl.Float64,
    "tokens_mean_a": pl.Float64,
    "judge_score_mean_a": pl.Float64,
    "error_count_a": pl.Int64,
    "rouge1_mean_b": pl.Float64,
    "rougeL_mean_b": pl.Float64,
    "em_mean_b": pl.Float64,
    "rule_pass_pct_b": pl.Float64,
    "tok_per_sec_mean_b": pl.Float64,
    "latency_sec_mean_b": pl.Float64,
    "tokens_mean_b": pl.Float64,
    "judge_score_mean_b": pl.Float64,
    "error_count_b": pl.Int64,
    "judge_score_diff": pl.Float64,
    "rouge1_diff": pl.Float64,
    "rule_pass_diff_pct": pl.Float64,
    "bootstrap_ci_lo": pl.Float64,
    "bootstrap_ci_hi": pl.Float64,
    "judge_enabled": pl.Boolean,
    "judge_kind": pl.String,
    "judge_model": pl.String,
    "judge_lang": pl.String,
    "judge_route_note": pl.String,
    "judge_prompt_tokens": pl.Int64,
    "judge_completion_tokens": pl.Int64,
    "judge_total_tokens": pl.Int64,
}

_LEADERBOARD_SCHEMA: dict[str, pl.DataType] = {
    "rank": pl.Int64,
    "model": pl.String,
    "n_runs": pl.Int64,
    "best_judge_score": pl.Float64,
    "mean_rouge1": pl.Float64,
    "mean_rule_pass_pct": pl.Float64,
    "mean_tok_per_sec": pl.Float64,
    "first_seen": pl.String,
    "last_seen": pl.String,
}

_QUANT_HISTORY_SCHEMA: dict[str, pl.DataType] = {
    "model": pl.String,
    "family": pl.String,
    "param_count_b": pl.Float64,
    "quant_label": pl.String,
    "n_runs": pl.Int64,
    "best_judge_score": pl.Float64,
    "mean_rouge1": pl.Float64,
    "mean_rule_pass_pct": pl.Float64,
    "mean_tok_per_sec": pl.Float64,
    "last_seen": pl.String,
}

_REGRESSION_SCHEMA: dict[str, pl.DataType] = {
    "run_id": pl.String,
    "created_at": pl.String,
    "suite_id": pl.String,
    "model_a_label": pl.String,
    "model_b_label": pl.String,
    "baseline_run_id": pl.String,
    "baseline_created_at": pl.String,
    "rouge1_delta_a": pl.Float64,
    "rule_pass_delta_a": pl.Float64,
    "tok_per_sec_delta_a": pl.Float64,
    "judge_delta_a": pl.Float64,
    "rouge1_delta_b": pl.Float64,
    "rule_pass_delta_b": pl.Float64,
    "tok_per_sec_delta_b": pl.Float64,
    "is_regression": pl.Boolean,
}

# Intermediate long-format schema: one row per (run, model role) pair.
_MODEL_ROW_SCHEMA: dict[str, pl.DataType] = {
    "model": pl.String,
    "role": pl.String,
    "family": pl.String,
    "quant_label": pl.String,
    "param_count_b": pl.Float64,
    "run_id": pl.String,
    "created_at": pl.String,
    "judge_score": pl.Float64,
    "rouge1": pl.Float64,
    "rule_pass": pl.Float64,
    "tok_per_sec": pl.Float64,
}


def _model_fields(meta: dict, role: str) -> dict[str, Any]:
    """Flatten ``meta['model_<role>']`` (role: 'a' or 'b') into summary columns."""
    block = meta.get(f"model_{role}") if isinstance(meta, dict) else None
    m = block if isinstance(block, dict) else {}
    prefix = f"model_{role}_"
    return {
        f"{prefix}label": m.get("label"),
        f"{prefix}short_name": m.get("short_name"),
        f"{prefix}family": m.get("family_key"),
        f"{prefix}quant": m.get("quant_label"),
        f"{prefix}params_b": as_float(m.get("param_count_b")),
        f"{prefix}source": m.get("source_type"),
    }


def _suite_fields(meta: dict) -> dict[str, Any]:
    block = meta.get("suite") if isinstance(meta, dict) else None
    s = block if isinstance(block, dict) else {}
    return {
        "suite_id": s.get("suite_id"),
        "suite_source": s.get("suite_source"),
        "sample_mode": s.get("sample_mode"),
        "seed": _as_int(s.get("seed")),
        "num_questions": _as_int(s.get("num_questions")),
        "test_types": s.get("test_types") or [],
        "categories": s.get("categories") or [],
    }


def _summary_fields(meta: dict, role: str) -> dict[str, Any]:
    """Flatten ``meta['summary_metrics']['model_<role>']``; role: 'a' or 'b'."""
    block = meta.get("summary_metrics") if isinstance(meta, dict) else None
    inner = block if isinstance(block, dict) else {}
    sm = inner.get(f"model_{role}")
    sm = sm if isinstance(sm, dict) else {}
    out: dict[str, Any] = {}
    for key in _SUMMARY_METRIC_KEYS:
        col = f"{key}_{role}"
        out[col] = _as_int(sm.get(key)) if key == "error_count" else as_float(sm.get(key))
    return out


def _ab_fields(meta: dict) -> dict[str, Any]:
    block = meta.get("summary_metrics") if isinstance(meta, dict) else None
    inner = block if isinstance(block, dict) else {}
    ab = inner.get("ab")
    ab = ab if isinstance(ab, dict) else {}
    ci = ab.get("bootstrap_ci_95")
    lo, hi = (ci[0], ci[1]) if isinstance(ci, (list, tuple)) and len(ci) == 2 else (None, None)
    return {
        "judge_score_diff": as_float(ab.get("judge_score_diff")),
        "rouge1_diff": as_float(ab.get("rouge1_diff")),
        "rule_pass_diff_pct": as_float(ab.get("rule_pass_diff_pct")),
        "bootstrap_ci_lo": as_float(lo),
        "bootstrap_ci_hi": as_float(hi),
    }


def _judge_fields(meta: dict) -> dict[str, Any]:
    block = meta.get("judge") if isinstance(meta, dict) else None
    j = block if isinstance(block, dict) else {}
    return {
        "judge_enabled": bool(j.get("enabled")),
        "judge_kind": j.get("kind"),
        "judge_model": j.get("model"),
        "judge_lang": j.get("lang"),
        "judge_route_note": j.get("route_note"),
        "judge_prompt_tokens": _as_int(j.get("prompt_tokens")),
        "judge_completion_tokens": _as_int(j.get("completion_tokens")),
        "judge_total_tokens": _as_int(j.get("total_tokens")),
    }


def _flatten_run(info: RunInfo) -> dict[str, Any]:
    meta = info.meta or {}
    row: dict[str, Any] = {
        "run_id": meta.get("run_id") or info.name,
        "path": str(info.path),
        "created_at": info.created_at,
        "mode": info.mode,
        "is_orphan": bool(info.is_orphan),
        "is_judged": bool(info.is_judged),
        "schema_version": _as_int(meta.get("schema_version")),
    }
    row.update(_model_fields(meta, "a"))
    row.update(_model_fields(meta, "b"))
    row.update(_suite_fields(meta))
    row.update(_summary_fields(meta, "a"))
    row.update(_summary_fields(meta, "b"))
    row.update(_ab_fields(meta))
    row.update(_judge_fields(meta))
    return row


def collect_summaries(runs_dir: str | Path = RUNS_DIR) -> pl.DataFrame:
    """Flatten every run's ``meta.json`` into one Polars row per run (Pillar 4).

    Includes orphan runs (``is_orphan=True``) so the UI can surface them. Large
    JSONL artifacts are never opened — only the small meta files — which is what
    makes cross-run leaderboards cheap. The returned frame always has the full
    summary columns (an empty frame when there are no runs).
    """
    infos = list_runs(runs_dir, include_orphans=True)
    rows = [_flatten_run(info) for info in infos]
    return pl.DataFrame(rows, schema=_SUMMARY_SCHEMA) if rows else pl.DataFrame([], schema=_SUMMARY_SCHEMA)


def _require_pl_cols(df: pl.DataFrame, cols: Iterable[str], fn_name: str) -> None:
    if not isinstance(df, pl.DataFrame):
        raise TypeError(f"{fn_name} expects a Polars DataFrame (see collect_summaries), got {type(df).__name__}")
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{fn_name}: missing required column(s): {missing}")


_COMMON_MODEL_COLS = (
    "run_id",
    "created_at",
    "mode",
    "is_orphan",
    "model_a_label",
    "model_a_short_name",
    "model_a_family",
    "model_a_quant",
    "model_a_params_b",
    "model_b_label",
    "model_b_short_name",
    "model_b_family",
    "model_b_quant",
    "model_b_params_b",
)
_MODEL_METRIC_COLS = (
    "judge_score_mean_a",
    "rouge1_mean_a",
    "rule_pass_pct_a",
    "tok_per_sec_mean_a",
    "judge_score_mean_b",
    "rouge1_mean_b",
    "rule_pass_pct_b",
    "tok_per_sec_mean_b",
)


def _model_rows(df: pl.DataFrame) -> pl.DataFrame:
    """Explode run rows into per-model rows (role A and, for ab runs, role B)."""
    long_rows: list[dict[str, Any]] = []
    for row in df.to_dicts():
        if row.get("is_orphan"):
            continue
        entries: list[tuple[str, str | None, dict[str, Any]]] = [
            (
                "A",
                row.get("model_a_label") or row.get("model_a_short_name"),
                {
                    "family": row.get("model_a_family"),
                    "quant_label": row.get("model_a_quant"),
                    "param_count_b": row.get("model_a_params_b"),
                    "judge_score": row.get("judge_score_mean_a"),
                    "rouge1": row.get("rouge1_mean_a"),
                    "rule_pass": row.get("rule_pass_pct_a"),
                    "tok_per_sec": row.get("tok_per_sec_mean_a"),
                },
            )
        ]
        if row.get("mode") == "ab":
            entries.append(
                (
                    "B",
                    row.get("model_b_label") or row.get("model_b_short_name"),
                    {
                        "family": row.get("model_b_family"),
                        "quant_label": row.get("model_b_quant"),
                        "param_count_b": row.get("model_b_params_b"),
                        "judge_score": row.get("judge_score_mean_b"),
                        "rouge1": row.get("rouge1_mean_b"),
                        "rule_pass": row.get("rule_pass_pct_b"),
                        "tok_per_sec": row.get("tok_per_sec_mean_b"),
                    },
                )
            )
        for role, model, metrics in entries:
            if not model:
                continue
            long_rows.append(
                {
                    "model": str(model),
                    "role": role,
                    **metrics,
                    "run_id": row.get("run_id"),
                    "created_at": row.get("created_at"),
                }
            )
    if not long_rows:
        return pl.DataFrame([], schema=_MODEL_ROW_SCHEMA)
    return pl.DataFrame(long_rows, schema=_MODEL_ROW_SCHEMA)


def personal_leaderboard(df: pl.DataFrame) -> pl.DataFrame:
    """Cross-run personal leaderboard: one row per model, ranked (Pillar 4).

    Each run contributes a row for Model A and (in ``ab`` mode) Model B, so a
    model is ranked on every run it appeared in — as baseline or candidate.
    Aggregate columns: ``n_runs``, ``best_judge_score`` (max per-model judge
    mean), means of ROUGE-1 / Rule Pass % / tok/s, and first/last seen.
    Ordering follows the spec's metric priority: judge score, then ROUGE-1,
    then Rule Pass %, then speed — all descending with nulls last.
    """
    _require_pl_cols(df, (*_COMMON_MODEL_COLS, *_MODEL_METRIC_COLS), "personal_leaderboard")
    if df.height == 0:
        return pl.DataFrame([], schema=_LEADERBOARD_SCHEMA)
    ldf = _model_rows(df)
    if ldf.height == 0:
        return pl.DataFrame([], schema=_LEADERBOARD_SCHEMA)
    out = (
        ldf.group_by("model")
        .agg(
            [
                pl.len().alias("n_runs"),
                pl.col("judge_score").max().alias("best_judge_score"),
                pl.col("rouge1").mean().round(4).alias("mean_rouge1"),
                pl.col("rule_pass").mean().round(2).alias("mean_rule_pass_pct"),
                pl.col("tok_per_sec").mean().round(2).alias("mean_tok_per_sec"),
                pl.col("created_at").min().alias("first_seen"),
                pl.col("created_at").max().alias("last_seen"),
            ]
        )
        .sort(
            ["best_judge_score", "mean_rouge1", "mean_rule_pass_pct", "mean_tok_per_sec"],
            descending=True,
            nulls_last=True,
        )
        .with_row_index("rank", offset=1)
        .select(
            [
                "rank",
                "model",
                "n_runs",
                "best_judge_score",
                "mean_rouge1",
                "mean_rule_pass_pct",
                "mean_tok_per_sec",
                "first_seen",
                "last_seen",
            ]
        )
    )
    return out.cast(_LEADERBOARD_SCHEMA)


def quantization_history(df: pl.DataFrame) -> pl.DataFrame:
    """Quantization / size comparison history across runs (Pillar 4).

    One row per (model, family, quantization, param count) combination with
    aggregated metrics, sorted by model then larger param counts first. This is
    the backing table for "BF16 vs Q4_K_M/Q8_0" and "4B vs 9B vs 27B" tracking.
    Legacy runs carry ``None`` quant/family values (v1 metas did not record
    them) and group accordingly.
    """
    _require_pl_cols(df, (*_COMMON_MODEL_COLS, *_MODEL_METRIC_COLS), "quantization_history")
    if df.height == 0:
        return pl.DataFrame([], schema=_QUANT_HISTORY_SCHEMA)
    ldf = _model_rows(df)
    if ldf.height == 0:
        return pl.DataFrame([], schema=_QUANT_HISTORY_SCHEMA)
    out = (
        ldf.group_by(["model", "family", "quant_label", "param_count_b"])
        .agg(
            [
                pl.len().alias("n_runs"),
                pl.col("judge_score").max().alias("best_judge_score"),
                pl.col("rouge1").mean().round(4).alias("mean_rouge1"),
                pl.col("rule_pass").mean().round(2).alias("mean_rule_pass_pct"),
                pl.col("tok_per_sec").mean().round(2).alias("mean_tok_per_sec"),
                pl.col("created_at").max().alias("last_seen"),
            ]
        )
        .sort(["model", "param_count_b", "quant_label"], descending=[False, True, False], nulls_last=True)
        .select(
            [
                "model",
                "family",
                "param_count_b",
                "quant_label",
                "n_runs",
                "best_judge_score",
                "mean_rouge1",
                "mean_rule_pass_pct",
                "mean_tok_per_sec",
                "last_seen",
            ]
        )
    )
    return out.cast(_QUANT_HISTORY_SCHEMA)


# (regression delta column, tracked summary column) pairs compared over time.
_TRACKED_A = (
    ("rouge1_delta_a", "rouge1_mean_a"),
    ("rule_pass_delta_a", "rule_pass_pct_a"),
    ("tok_per_sec_delta_a", "tok_per_sec_mean_a"),
    ("judge_delta_a", "judge_score_mean_a"),
)
_TRACKED_B = (
    ("rouge1_delta_b", "rouge1_mean_b"),
    ("rule_pass_delta_b", "rule_pass_pct_b"),
    ("tok_per_sec_delta_b", "tok_per_sec_mean_b"),
)


def regression_tracking(df: pl.DataFrame, tolerance: float = 0.0) -> pl.DataFrame:
    """Compare each run against the previous run of the SAME suite (Pillar 4).

    Runs are ordered by ``created_at`` and paired within their ``suite_id``
    partition (legacy runs with an unknown suite share the ``None`` bucket).
    Deltas are computed for Model A (ROUGE-1, Rule Pass %, tok/s, judge) and,
    when present, for Model B's performance columns. ``is_regression`` is True
    when any tracked delta is below ``-tolerance``; runs without a baseline are
    dropped. ``tolerance`` (default 0.0) absorbs noise: a delta of exactly 0
    or above ``-tolerance`` is not a regression.
    """
    tracked = (*_TRACKED_A, *_TRACKED_B)
    required = ("run_id", "created_at", "suite_id", "model_a_label", "model_b_label")
    required += tuple(src for _, src in tracked)
    _require_pl_cols(df, required, "regression_tracking")
    if df.height == 0:
        return pl.DataFrame([], schema=_REGRESSION_SCHEMA)
    s = df.sort(["created_at", "run_id"])
    baseline_exprs = [pl.col(src).shift(1).over("suite_id").alias(f"base_{src}") for _, src in tracked]
    baseline_exprs += [
        pl.col("run_id").shift(1).over("suite_id").alias("baseline_run_id"),
        pl.col("created_at").shift(1).over("suite_id").alias("baseline_created_at"),
    ]
    s = s.with_columns(baseline_exprs)
    s = s.with_columns(
        [(pl.col(src) - pl.col(f"base_{src}")).round(4).alias(dst) for dst, src in tracked]
    )
    any_regression = pl.any_horizontal(*[pl.col(dst) < (-tolerance) for dst, _ in tracked])
    s = s.with_columns(any_regression.fill_null(False).alias("is_regression"))
    out = (
        s.filter(pl.col("baseline_run_id").is_not_null())
        .select(
            [
                "run_id",
                "created_at",
                "suite_id",
                "model_a_label",
                "model_b_label",
                "baseline_run_id",
                "baseline_created_at",
                "rouge1_delta_a",
                "rule_pass_delta_a",
                "tok_per_sec_delta_a",
                "judge_delta_a",
                "rouge1_delta_b",
                "rule_pass_delta_b",
                "tok_per_sec_delta_b",
                "is_regression",
            ]
        )
    )
    return out.cast(_REGRESSION_SCHEMA)
