"""Report layer for Eval Lab (Step 5).

Turns a persisted run directory (``runs/eval/<run_id>/``) into a UI-ready
:class:`RunReport` and wires the unified verdict presentation of
``core/analysis.py`` (``build_verdict_summary`` / ``verdict_card_html`` /
``build_report_markdown``) onto the v2 artifacts.

Audit fixes implemented here
----------------------------
* **P0#1 — defensive loads**: :func:`load_run_report` never raises on missing,
  empty or corrupt artifacts. Everything goes through ``core.eval_runs``
  (``run_health`` + ``read_run_artifact``, which log warnings and return
  ``None``); problems are surfaced as human-readable ``degraded`` notes on the
  report instead of exceptions, so the report view always renders.
* **P2#14 — strict ID joins**: :func:`join_run_rows` merges suite / model /
  NLP / judge artifacts **by their ``id`` column** (dict index per artifact).
  The legacy ``zip_longest`` positional join silently misaligned rows whenever
  one artifact was shorter, reordered or had holes; row order here is suite
  order and orphan ids (present in results but not in the suite) are appended
  explicitly instead of being dropped.
* **P1#9 — explicit ERROR badges**: :func:`perf_metric_pairs` shows the
  ``ERROR`` badge for performance cells of result rows whose ``error`` field is
  set, instead of the misleading ``0.0 tok/s`` the legacy page printed.
* **P1#8 — conditional, symmetric filters**: :func:`available_filters` exposes
  winner/tie filters ONLY when the run ``is_judged`` AND ``is_ab`` (an unjudged
  or single-model run has no winner to filter by), and rule-failure filters for
  BOTH ``model_a`` and ``model_b`` (the legacy page only offered Model B).
* **P1#6 — search & pagination**: :func:`search_rows` (case-insensitive keyword
  search over question/answer/verdict text), :func:`paginate_rows` (clamped
  1-based paging) and the :func:`review_rows` pipeline that composes
  filter -> search -> paginate for the question-review UI.
* **P2#11 — DRY metric helpers**: :func:`perf_metric_pairs`,
  :func:`summary_metric_pairs` and :func:`comparison_bar_pairs` are the single
  builders of metric rows/bars (the legacy page rebuilt them inline 2-3 times).
* **P2#12 — top-level imports**: every import lives at module top (no
  function-level imports).

Naming: ``model_a`` / ``model_b`` everywhere (P2#10). Winner values keep the
shared ``core.data_engine`` constants (``WINNER_BASE`` = Model A won,
``WINNER_GGUF`` = Model B won, ``WINNER_TIE``) so ``core/analysis.py`` consumes
the joined rows without translation. Legacy v1 columns are aliased on read by
``core.eval_runs.read_run_artifact`` (``score_base`` -> ``score_model_a``, ...).
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import polars as pl

# core.analysis is the single verdict-presentation template set (TASK_SPEC §0).
# Aliased because this module exposes run-level wrappers with the plain names.
from core.analysis import (
    build_report_markdown as _analysis_build_report_markdown,
    build_verdict_summary as _analysis_build_verdict_summary,
    md_escape_cell,
    summary_banner_markdown,
    verdict_card_html,
)
from core.data_engine import WINNER_BASE, WINNER_GGUF, WINNER_TIE
from core.eval_runs import (
    ARTIFACT_JUDGE,
    ARTIFACT_MODEL_A,
    ARTIFACT_MODEL_B,
    ARTIFACT_NLP,
    ARTIFACT_SUITE,
    MODE_AB,
    RunHealth,
    read_run_artifact,
    run_health,
)
from core.judge import get_judge_ui_labels, get_report_labels

logger = logging.getLogger(__name__)

# Explicit badge for failed generations (P1#9) — never a misleading "0.0 tok/s".
ERROR_BADGE = "ERROR"
# Neutral placeholder for absent values (same glyph the analysis layer uses).
EM_DASH = "—"

# Fields scanned by the keyword search (P1#6).
SEARCH_FIELDS = ("id", "prompt", "reference", "model_a_answer", "model_b_answer", "reason")

# Default page size for question review (P1#6).
DEFAULT_PAGE_SIZE = 25

__all__ = [
    "ERROR_BADGE",
    "EM_DASH",
    "RunReport",
    "load_run_report",
    "join_run_rows",
    "available_filters",
    "filter_rows",
    "search_rows",
    "paginate_rows",
    "review_rows",
    "perf_metric_pairs",
    "summary_metric_pairs",
    "comparison_bar_pairs",
    "build_verdict_summary",
    "build_verdict_card_html",
    "build_report_markdown",
]


# --- Report container ------------------------------------------------------------------
@dataclass
class RunReport:
    """UI-ready view of one run directory (never raises on bad disk state — P0#1).

    ``rows`` are the strict ID-joined per-question records (see
    :func:`join_run_rows`); ``degraded`` lists human-readable notes about
    missing/corrupt artifacts so the UI can show a degraded banner instead of
    crashing. ``mode`` is ``None`` for orphan runs (unusable ``meta.json``).
    """

    run_dir: Path
    run_id: str
    engine: str = "polars"
    mode: str | None = None
    meta: dict | None = None
    health: RunHealth | None = None
    suite: list[dict] = field(default_factory=list)
    rows: list[dict] = field(default_factory=list)
    summary_metrics: dict | None = None
    judge_info: dict = field(default_factory=dict)
    degraded: list[str] = field(default_factory=list)

    # -- convenience properties -------------------------------------------------
    @property
    def is_ab(self) -> bool:
        return self.mode == MODE_AB

    @property
    def is_judged(self) -> bool:
        """True when at least one row carries a real judge score (not ``None``)."""
        return any(
            r.get("score_model_a") is not None or r.get("score_model_b") is not None
            for r in self.rows
        )

    @property
    def label_a(self) -> str:
        entry = (self.meta or {}).get("model_a") or {}
        return str(entry.get("label") or entry.get("short_name") or "Model A")

    @property
    def label_b(self) -> str:
        if not self.is_ab:
            return ""
        entry = (self.meta or {}).get("model_b") or {}
        return str(entry.get("label") or entry.get("short_name") or "Model B")

    @property
    def judge_model(self) -> str:
        model = str((self.judge_info or {}).get("model") or "").strip()
        if model:
            return model
        for row in self.rows:  # fallback: per-row judge provenance
            jm = str(row.get("judge_model") or "").strip()
            if jm:
                return jm
        return ""

    @property
    def judge_lang(self) -> str:
        return str((self.judge_info or {}).get("lang") or "tr")

    @property
    def judge_kind(self) -> str | None:
        return (self.judge_info or {}).get("kind")


# --- Defensive loading (P0#1) --------------------------------------------------------------
def _read_rows(run_dir: Path, name: str, engine: str) -> list[dict] | None:
    """Artifact -> list-of-dicts via the defensive reader; ``None`` when unavailable."""
    df = read_run_artifact(run_dir, name, engine=engine)  # never raises on bad disk state
    if df is None:
        return None
    try:
        return df.to_dicts() if isinstance(df, pl.DataFrame) else df.to_dict("records")
    except Exception:
        logger.warning("Could not convert artifact %s to rows", name, exc_info=True)
        return None


def load_run_report(run_dir: str | Path, engine: str = "polars") -> RunReport:
    """Load one run directory into a :class:`RunReport` — defensively (P0#1).

    Missing, empty or corrupt ``meta.json``/JSONL artifacts never raise: the
    report is built from whatever is readable and every problem is recorded in
    ``RunReport.degraded``. An invalid ``engine`` is a programming error and
    raises ``ValueError`` (same contract as ``core.eval_runs.read_run_artifact``).
    """
    if engine not in ("polars", "pandas"):
        raise ValueError(f"Invalid engine: {engine!r} (expected 'polars' or 'pandas')")
    run_dir = Path(run_dir)
    health = run_health(run_dir)  # defensive: never raises
    degraded: list[str] = []

    if not health.exists:
        degraded.append(f"run directory not found: {run_dir}")
        return RunReport(
            run_dir=run_dir, run_id=run_dir.name, engine=engine,
            health=health, degraded=degraded,
        )

    meta = health.meta
    if meta is None:
        degraded.append("meta.json missing or corrupt — run cannot be identified (orphan, P0#2)")
    mode = (meta or {}).get("mode")

    suite_rows = _read_rows(run_dir, ARTIFACT_SUITE, engine) or []
    res_a = _read_rows(run_dir, ARTIFACT_MODEL_A, engine)
    res_b = _read_rows(run_dir, ARTIFACT_MODEL_B, engine) if mode == MODE_AB else None
    nlp_rows = _read_rows(run_dir, ARTIFACT_NLP, engine)
    judge_rows = _read_rows(run_dir, ARTIFACT_JUDGE, engine)

    # Degradation notes from the health report (authoritative, no double counting).
    for artifact in health.missing_required:
        degraded.append(f"missing required artifact: {artifact}")
    for artifact in health.corrupt_artifacts:
        degraded.append(f"corrupt or unreadable artifact: {artifact}")
    present = set(health.artifacts_present)
    for artifact in (ARTIFACT_NLP, ARTIFACT_JUDGE):
        if artifact not in present:
            degraded.append(f"missing optional artifact: {artifact}")

    rows = join_run_rows(suite_rows, res_a, res_b, nlp_rows, judge_rows)
    return RunReport(
        run_dir=run_dir,
        run_id=str((meta or {}).get("run_id") or run_dir.name),
        engine=engine,
        mode=mode,
        meta=meta,
        health=health,
        suite=suite_rows,
        rows=rows,
        summary_metrics=(meta or {}).get("summary_metrics"),
        judge_info=dict((meta or {}).get("judge") or {}),
        degraded=degraded,
    )


# --- Strict ID-based joins (P2#14) ----------------------------------------------------------
def _index_by_id(rows: list[dict] | None, source: str) -> dict[str, dict]:
    """Index rows by their ``id`` column (last duplicate wins, with a warning)."""
    out: dict[str, dict] = {}
    for row in rows or []:
        if not isinstance(row, dict):
            continue
        tid = str(row.get("id"))
        if tid in out:
            logger.warning("join_run_rows: duplicate id %r in %s (last occurrence wins)", tid, source)
        out[tid] = row
    return out


def join_run_rows(
    suite_rows: list[dict] | None,
    results_a: list[dict] | None,
    results_b: list[dict] | None = None,
    nlp_rows: list[dict] | None = None,
    judge_rows: list[dict] | None = None,
) -> list[dict]:
    """Join run artifacts **strictly by ``id``** (P2#14 — never positionally).

    Each artifact is indexed into a dict keyed by ``id``; output rows follow the
    suite order, and ids that exist only in the result/NLP/judge artifacts
    (orphans — e.g. a suite that lost rows) are appended afterwards in sorted-id
    order instead of being silently dropped. A missing side yields ``None``
    columns plus ``has_model_a`` / ``has_model_b`` / ``has_judge`` flags, so the
    UI can distinguish "no data" from "data is zero". B-side columns exist only
    when ``results_b`` is provided (``ab`` mode; schema invariant).

    The legacy page joined these artifacts with ``zip_longest`` (positional):
    any reordering, gap or length mismatch silently misaligned prompts, answers
    and verdicts. Dict-keyed joins make that class of bug impossible.
    """
    suite_idx = _index_by_id(suite_rows, ARTIFACT_SUITE)
    a_idx = _index_by_id(results_a, ARTIFACT_MODEL_A)
    b_idx = _index_by_id(results_b, ARTIFACT_MODEL_B) if results_b is not None else {}
    nlp_idx = _index_by_id(nlp_rows, ARTIFACT_NLP)
    judge_idx = _index_by_id(judge_rows, ARTIFACT_JUDGE)

    suite_ids = [str(r.get("id")) for r in (suite_rows or []) if isinstance(r, dict)]
    known = set(suite_ids)
    orphan_ids = sorted((set(a_idx) | set(b_idx) | set(nlp_idx) | set(judge_idx)) - known)
    if orphan_ids:
        logger.warning("join_run_rows: %d orphan id(s) not present in %s: %s",
                       len(orphan_ids), ARTIFACT_SUITE, ", ".join(orphan_ids[:10]))

    rows: list[dict] = []
    for tid in suite_ids + orphan_ids:
        s = suite_idx.get(tid) or {}
        ra = a_idx.get(tid)
        rb = b_idx.get(tid)
        n = nlp_idx.get(tid) or {}
        j = judge_idx.get(tid)
        row: dict[str, Any] = {
            "id": tid,
            "test_type": s.get("test_type") or (j or {}).get("test_type") or "unknown",
            "category": s.get("category") or (j or {}).get("category") or "general",
            "prompt": s.get("prompt"),
            "reference": s.get("reference"),
            "rule": s.get("rule"),
            # --- Model A side (result row + NLP + judge) ---
            "has_model_a": ra is not None,
            "model_a_answer": (ra or {}).get("answer"),
            "model_a_error": str((ra or {}).get("error") or ""),
            "model_a_tok_per_sec": (ra or {}).get("tok_per_sec"),
            "model_a_latency_sec": (ra or {}).get("latency_sec"),
            "model_a_tokens": (ra or {}).get("tokens"),
            "model_a_thinking_warning": (ra or {}).get("thinking_warning") or "",
            "model_a_rouge1": n.get("model_a_rouge1"),
            "model_a_rougeL": n.get("model_a_rougeL"),
            "model_a_em": n.get("model_a_em"),
            "has_judge": j is not None,
            "score_model_a": (j or {}).get("score_model_a"),
            "winner": (j or {}).get("winner"),
            "reason": (j or {}).get("reason") or "",
            "rule_pass_model_a": (j or {}).get("rule_pass_model_a"),
            "judge_model": (j or {}).get("judge_model") or "",
            "judge_kind": (j or {}).get("judge_kind") or "",
            "judge_source": (j or {}).get("judge_source") or "",
            "judge_base_url": (j or {}).get("judge_base_url") or "",
            "judge_gguf": (j or {}).get("judge_gguf") or "",
            "route_note": (j or {}).get("route_note") or "",
            "judge_prompt_tokens": (j or {}).get("judge_prompt_tokens") or 0,
            "judge_completion_tokens": (j or {}).get("judge_completion_tokens") or 0,
            "judge_total_tokens": (j or {}).get("judge_total_tokens") or 0,
        }
        if results_b is not None:  # ab mode only (schema invariant)
            row.update({
                "has_model_b": rb is not None,
                "model_b_answer": (rb or {}).get("answer"),
                "model_b_error": str((rb or {}).get("error") or ""),
                "model_b_tok_per_sec": (rb or {}).get("tok_per_sec"),
                "model_b_latency_sec": (rb or {}).get("latency_sec"),
                "model_b_tokens": (rb or {}).get("tokens"),
                "model_b_thinking_warning": (rb or {}).get("thinking_warning") or "",
                "model_b_rouge1": n.get("model_b_rouge1"),
                "model_b_rougeL": n.get("model_b_rougeL"),
                "model_b_em": n.get("model_b_em"),
                "score_model_b": (j or {}).get("score_model_b"),
                "rule_pass_model_b": (j or {}).get("rule_pass_model_b"),
            })
        rows.append(row)
    return rows


# --- Conditional filters (P1#8) -------------------------------------------------------------
def available_filters(report: RunReport) -> dict[str, Any]:
    """Filter options for the question-review UI (P1#8 — conditional + symmetric).

    Returns a dict of filter name -> selectable values:

    * ``test_type`` / ``category`` — sorted unique values (always present when
      the run has rows).
    * ``winner`` — winner values present in the rows, **only when the run
      ``is_judged`` AND ``is_ab``**: on an unjudged or single-model run there is
      no winner to filter by, and the legacy page showed these filters anyway
      (hiding everything behind them). Filtered to the shared winner vocabulary
      (``WINNER_BASE`` = Model A won, ``WINNER_GGUF`` = Model B won,
      ``WINNER_TIE``).
    * ``rule_fail_model_a`` / ``rule_fail_model_b`` — ``True`` when at least one
      row has a FAILED deterministic rule check for that side. SYMMETRIC: the
      legacy page only offered a Model-B failure filter (P1#8).

    Boolean-valued entries mark *available* filters (the UI renders them as
    checkboxes); list-valued entries are enum options (rendered as multi-select).
    """
    filters: dict[str, Any] = {}
    test_types = sorted({str(r.get("test_type")) for r in report.rows if r.get("test_type")})
    if test_types:
        filters["test_type"] = test_types
    categories = sorted({str(r.get("category")) for r in report.rows if r.get("category")})
    if categories:
        filters["category"] = categories
    if report.is_judged and report.is_ab:
        winners = [w for w in (WINNER_BASE, WINNER_GGUF, WINNER_TIE)
                   if any(r.get("winner") == w for r in report.rows)]
        if winners:
            filters["winner"] = winners
    if any(r.get("rule_pass_model_a") is False for r in report.rows):
        filters["rule_fail_model_a"] = True
    if any(r.get("rule_pass_model_b") is False for r in report.rows):
        filters["rule_fail_model_b"] = True
    return filters


def filter_rows(rows: Sequence[dict], selection: dict | None) -> list[dict]:
    """Apply a filter selection (keys from :func:`available_filters`) to rows.

    ``selection`` values: lists filter by membership (empty/missing = no
    filter); ``True`` on a ``rule_fail_model_*`` key keeps only rows whose
    ``rule_pass_*`` is ``False``. Winner selections are ignored on runs where
    the filter is not available (P1#8: unjudged/single runs have no winners).
    """
    selection = dict(selection or {})
    out: list[dict] = []
    for r in rows:
        test_types = selection.get("test_type")
        if test_types and r.get("test_type") not in test_types:
            continue
        categories = selection.get("category")
        if categories and r.get("category") not in categories:
            continue
        winners = selection.get("winner")
        if winners and r.get("winner") not in winners:
            continue
        if selection.get("rule_fail_model_a") and r.get("rule_pass_model_a") is not False:
            continue
        if selection.get("rule_fail_model_b") and r.get("rule_pass_model_b") is not False:
            continue
        out.append(r)
    return out


# --- Keyword search & pagination (P1#6) ------------------------------------------------------
def search_rows(rows: Sequence[dict], query: str) -> list[dict]:
    """Case-insensitive keyword search over question/answer/verdict text (P1#6).

    Scans :data:`SEARCH_FIELDS` (id, prompt, reference, both answers, judge
    reason); an empty/whitespace query returns all rows unchanged.
    """
    q = str(query or "").strip().lower()
    if not q:
        return list(rows)
    out: list[dict] = []
    for r in rows:
        if any(q in str(r.get(f) or "").lower() for f in SEARCH_FIELDS):
            out.append(r)
    return out


def paginate_rows(rows: Sequence[dict], page: int = 1, page_size: int = DEFAULT_PAGE_SIZE) -> tuple[list[dict], dict]:
    """Clamped 1-based pagination (P1#6). Returns ``(page_rows, page_info)``.

    ``page`` is clamped into ``[1, total_pages]`` (an out-of-range page after a
    filter change never shows an empty view); ``page_size`` is clamped to >= 1.
    ``page_info`` carries ``page``/``page_size``/``total``/``total_pages``.
    """
    total = len(rows)
    # ``None`` -> default; ANY explicit value (including 0) is clamped to >= 1.
    page_size = DEFAULT_PAGE_SIZE if page_size is None else max(1, int(page_size))
    total_pages = max(1, math.ceil(total / page_size)) if total else 1
    page = max(1, min(int(page or 1), total_pages))
    start = (page - 1) * page_size
    return list(rows[start:start + page_size]), {
        "page": page,
        "page_size": page_size,
        "total": total,
        "total_pages": total_pages,
    }


def review_rows(
    report: RunReport,
    *,
    selection: dict | None = None,
    query: str = "",
    page: int = 1,
    page_size: int = DEFAULT_PAGE_SIZE,
) -> tuple[list[dict], dict, dict]:
    """Compose filter -> search -> paginate for the question-review UI (P1#6/P1#8).

    Returns ``(page_rows, page_info, available_filters)`` so a single call feeds
    the table, the pager and the filter widget.
    """
    available = available_filters(report)
    rows = filter_rows(report.rows, selection)
    rows = search_rows(rows, query)
    page_rows, page_info = paginate_rows(rows, page, page_size)
    return page_rows, page_info, available


# --- DRY metric helpers (P2#11) + ERROR badges (P1#9) ------------------------------------------
def _fmt(value: Any, spec: str = ".1f") -> str:
    """Number formatting with an em-dash for absent/unparseable values."""
    if value is None:
        return EM_DASH
    try:
        return format(float(value), spec)
    except (TypeError, ValueError):
        return EM_DASH


def _mean(values: Sequence[Any]) -> float | None:
    vals = [float(v) for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]
    return (sum(vals) / len(vals)) if vals else None


def perf_metric_pairs(row: dict, role: str = "model_a") -> list[tuple[str, str]]:
    """``(label, display)`` performance cells for one model side (P2#11 DRY helper).

    P1#9: when the side's result row carries an ``error``, every performance
    cell shows the explicit :data:`ERROR_BADGE` — the legacy page printed a
    misleading ``0.0 tok/s`` for failed generations. Error rows are never
    blended into means by the verdict layer either (see ``_perf_values``).
    """
    if str(row.get(f"{role}_error") or "").strip():
        return [("tok/s", ERROR_BADGE), ("latency (s)", ERROR_BADGE), ("tokens", ERROR_BADGE)]
    return [
        ("tok/s", _fmt(row.get(f"{role}_tok_per_sec"))),
        ("latency (s)", _fmt(row.get(f"{role}_latency_sec"), ".2f")),
        ("tokens", _fmt(row.get(f"{role}_tokens"), ".0f")),
    ]


def summary_metric_pairs(block: dict | None) -> list[tuple[str, str]]:
    """``(label, value)`` pairs for one ``summary_metrics.model_*`` block (P2#11)."""
    if not isinstance(block, dict):
        return []
    error_count = block.get("error_count")
    return [
        ("ROUGE-1", _fmt(block.get("rouge1_mean"), ".3f")),
        ("ROUGE-L", _fmt(block.get("rougeL_mean"), ".3f")),
        ("Exact Match", _fmt(block.get("em_mean"), ".3f")),
        ("Rule Pass %", _fmt(block.get("rule_pass_pct"))),
        ("tok/s", _fmt(block.get("tok_per_sec_mean"))),
        ("latency (s)", _fmt(block.get("latency_sec_mean"), ".2f")),
        ("tokens", _fmt(block.get("tokens_mean"), ".0f")),
        ("judge score", _fmt(block.get("judge_score_mean"), ".2f")),
        ("errors", str(int(error_count) if error_count is not None else 0)),
    ]


def comparison_bar_pairs(stats: dict) -> list[dict]:
    """Bar pairs for ``core.analysis.comparison_bars_html`` / verdict-card bars (P2#11).

    Built from a :func:`build_verdict_summary` ``stats`` dict: judge score
    (capped at 10), speed and latency (lower is better). Entries whose values
    are absent on both sides are omitted.
    """
    pairs: list[dict] = []
    if stats.get("mean_a") is not None or stats.get("mean_b") is not None:
        pairs.append({"name": "Judge Score (/10)", "a": stats.get("mean_a"),
                      "b": stats.get("mean_b"), "fmt": ".1f", "max": 10.0})
    if stats.get("speed_a") is not None or stats.get("speed_b") is not None:
        pairs.append({"name": "Speed (tok/s)", "a": stats.get("speed_a"),
                      "b": stats.get("speed_b"), "fmt": ".1f"})
    if stats.get("latency_a") is not None or stats.get("latency_b") is not None:
        pairs.append({"name": "Latency (s)", "a": stats.get("latency_a"),
                      "b": stats.get("latency_b"), "fmt": ".1f", "lower_better": True})
    return pairs


def _perf_values(rows: Sequence[dict], role: str) -> tuple[list, list]:
    """(latency, speed) values of one side, ERROR rows excluded (P1#9 consistency)."""
    latency, speed = [], []
    for r in rows:
        if str(r.get(f"{role}_error") or "").strip():
            continue
        lat = r.get(f"{role}_latency_sec")
        spd = r.get(f"{role}_tok_per_sec")
        if lat is not None:
            latency.append(lat)
        if spd is not None:
            speed.append(spd)
    return latency, speed


# --- Unified verdict integration (core/analysis.py) --------------------------------------------
def build_verdict_summary(report: RunReport, *, judge_lang: str | None = None) -> dict:
    """Run-level verdict summary via ``core.analysis.build_verdict_summary``.

    ``ab`` + judged: the full pairwise verdict — win/tie counts, mean scores,
    rule/ROUGE segments, speed/latency lines (ERROR rows excluded) and the
    judge-score bootstrap CI taken from ``meta.summary_metrics.ab.
    judge_bootstrap_ci_95`` (written by ``core.eval_judge``).

    ``single`` (pointwise): no A/B comparison exists; a compatible summary dict
    is returned (``state`` ``ok``/``no_judge``, ``stats.mean_a`` = mean judge
    score) so the card and Markdown layers degrade gracefully instead of
    fabricating a comparison.
    """
    lang = judge_lang or report.judge_lang or "tr"
    if not report.is_ab:
        scores = [r.get("score_model_a") for r in report.rows if r.get("score_model_a") is not None]
        mean = _mean(scores)
        return {
            "lang": lang,
            "state": "ok" if scores else "no_judge",
            "headline": None,
            "stats": {"n_judged": len(scores), "mean_a": round(mean, 2) if mean is not None else None},
            "lines": [],
            "line_keys": [],
        }
    rows = report.rows
    diff_ci: tuple[float, float] | None = None
    ab_block = ((report.summary_metrics or {}).get("ab") or {})
    ci_raw = ab_block.get("judge_bootstrap_ci_95")
    if isinstance(ci_raw, (list, tuple)) and len(ci_raw) == 2:
        try:
            diff_ci = (float(ci_raw[0]), float(ci_raw[1]))
        except (TypeError, ValueError):
            diff_ci = None
    lat_a, spd_a = _perf_values(rows, "model_a")
    lat_b, spd_b = _perf_values(rows, "model_b")
    return _analysis_build_verdict_summary(
        label_a=report.label_a,
        label_b=report.label_b,
        scores_a=[r.get("score_model_a") for r in rows],
        scores_b=[r.get("score_model_b") for r in rows],
        winners=[r.get("winner") for r in rows],
        rule_a=[r.get("rule_pass_model_a") for r in rows],
        rule_b=[r.get("rule_pass_model_b") for r in rows],
        rouge_a=[r.get("model_a_rouge1") for r in rows],
        rouge_b=[r.get("model_b_rouge1") for r in rows],
        latency_a=lat_a,
        latency_b=lat_b,
        speed_a=spd_a,
        speed_b=spd_b,
        diff_ci=diff_ci,
        judge_lang=lang,
    )


def _tokens_note(report: RunReport, ui: dict) -> str:
    """Judge token footnote for verdict cards (Arena pattern; empty when unjudged)."""
    judge_info = report.judge_info or {}
    if not judge_info.get("enabled") or not ui.get("tokens"):
        return ""
    prompt_tok = int(judge_info.get("prompt_tokens") or 0)
    comp_tok = int(judge_info.get("completion_tokens") or 0)
    total_tok = int(judge_info.get("total_tokens") or 0) or (prompt_tok + comp_tok)
    return (
        f"\U0001FA99 {ui['tokens']} — {ui.get('prompt_tok', '')}: **{prompt_tok:,}** | "
        f"{ui.get('comp_tok', '')}: **{comp_tok:,}** | {ui.get('total_tok', '')}: **{total_tok:,}**"
    )


def _single_detail_bullets(report: RunReport) -> str:
    """Per-question score bullets for the single-mode verdict card body."""
    lines: list[str] = []
    for r in report.rows:
        score = r.get("score_model_a")
        if score is None:
            continue
        reason = str(r.get("reason") or "").strip()
        head = f"- **{r.get('id')}**: {_fmt(score, '.0f')}/10"
        lines.append(f"{head} — {reason}" if reason else head)
    return "\n".join(lines)


def build_verdict_card_html(report: RunReport, *, judge_lang: str | None = None) -> str:
    """Run-level unified verdict card via ``core.analysis.verdict_card_html``.

    ``ab``: Arena's run-card pattern — banner (winner line), mean score boxes,
    decision bullets (winner/score/CI/speed lines minus the ones already shown
    in the banner/boxes), A-vs-B comparison bars and the judge token note.
    ``single``: pointwise card — mean score box (B box empty), per-question
    score bullets, or the ``no_judge`` note when the run has no scores yet.
    """
    lang = judge_lang or report.judge_lang or "tr"
    summary = build_verdict_summary(report, judge_lang=lang)
    stats = summary.get("stats") or {}
    ui = get_judge_ui_labels(lang)
    card = get_report_labels(lang).get("card") or {}
    title = str(card.get("title", ""))
    heading = str(ui.get("eval_heading") or "")
    tokens_note = _tokens_note(report, ui)

    if report.is_ab:
        # Banner + score boxes already carry the winner line and the means; the
        # body keeps the remaining decision/CI/speed lines (Arena pattern).
        body_lines = [
            ln for ln, lk in zip(summary.get("lines") or [], summary.get("line_keys") or [])
            if lk not in ("winner_b", "winner_a", "winner_tie", "score_line")
        ]
        pairs = comparison_bar_pairs(stats)
        return verdict_card_html(
            title=title,
            judge_model=report.judge_model,
            heading=heading,
            body_markdown="\n".join(body_lines),
            score_a=stats.get("mean_a"),
            score_b=stats.get("mean_b"),
            score_label_a=str(ui.get("score_a", "")),
            score_label_b=str(ui.get("score_b", "")),
            banner_markdown=summary_banner_markdown(summary),
            bars=(pairs, report.label_a, report.label_b) if pairs else None,
            tokens_note=tokens_note,
            lang=lang,
        )

    if summary.get("state") != "ok":
        body = str((summary.get("lines") or [""])[0] or card.get("no_judge", ""))
    else:
        body = _single_detail_bullets(report)
    return verdict_card_html(
        title=title,
        judge_model=report.judge_model,
        heading=heading,
        body_markdown=body,
        score_a=stats.get("mean_a"),
        score_b=None,
        score_label_a=str(ui.get("score_a", "")),
        score_label_b="",
        banner_markdown="",
        bars=None,
        tokens_note=tokens_note,
        lang=lang,
    )


def build_report_markdown(
    report: RunReport,
    *,
    judge_lang: str | None = None,
    generated_by: str = "LLM Eval Lab",
) -> str:
    """Run-level Markdown export via ``core.analysis.build_report_markdown``.

    ``ab``: metric comparison table (judge score, speed, latency from the
    verdict stats; ROUGE-1 / Rule Pass % from ``summary_metrics``). ``single``:
    per-question score table (the B column stays an em-dash — no B side exists)
    headed by the mean score row. Both embed the verdict summary lines when
    available and the report meta line (models / judge / date).
    """
    lang = judge_lang or report.judge_lang or "tr"
    summary = build_verdict_summary(report, judge_lang=lang)
    stats = summary.get("stats") or {}
    label_b = report.label_b if report.is_ab else EM_DASH

    table_rows: list[tuple[str, str, str]] = []
    if report.is_ab:
        if stats.get("mean_a") is not None or stats.get("mean_b") is not None:
            table_rows.append(("Judge Score (/10)", _fmt(stats.get("mean_a")), _fmt(stats.get("mean_b"))))
        if stats.get("speed_a") is not None or stats.get("speed_b") is not None:
            table_rows.append(("Speed (tok/s)", _fmt(stats.get("speed_a")), _fmt(stats.get("speed_b"))))
        if stats.get("latency_a") is not None or stats.get("latency_b") is not None:
            table_rows.append(("Latency (s)", _fmt(stats.get("latency_a"), ".2f"), _fmt(stats.get("latency_b"), ".2f")))
        sm = report.summary_metrics or {}
        block_a = sm.get("model_a") or {}
        block_b = sm.get("model_b") or {}
        if block_a.get("rouge1_mean") is not None or block_b.get("rouge1_mean") is not None:
            table_rows.append(("ROUGE-1", _fmt(block_a.get("rouge1_mean"), ".3f"), _fmt(block_b.get("rouge1_mean"), ".3f")))
        if block_a.get("rule_pass_pct") is not None or block_b.get("rule_pass_pct") is not None:
            table_rows.append(("Rule Pass %", _fmt(block_a.get("rule_pass_pct")), _fmt(block_b.get("rule_pass_pct"))))
    else:
        table_rows.append(("Judge Score (/10)", _fmt(stats.get("mean_a")), EM_DASH))
        for r in report.rows:
            if r.get("score_model_a") is None:
                continue
            table_rows.append((
                f"[{r.get('id')}] ({r.get('test_type')})",
                _fmt(r.get("score_model_a"), ".0f"),
                EM_DASH,
            ))

    # Phase-3 hardening (2026-12-22): row labels derive from run data (question
    # ids / test types) — escape Markdown pipes so a stray "|" can never break
    # the exported table. Idempotent: core.analysis escapes the cells again on
    # render without double-escaping.
    table_rows = [(md_escape_cell(name), av, bv) for (name, av, bv) in table_rows]

    return _analysis_build_report_markdown(
        title=f"Eval Lab — {report.run_id}",
        label_a=report.label_a,
        label_b=label_b,
        judge_model=report.judge_model,
        judge_lang=lang,
        summary=summary,
        table_rows=table_rows,
        generated_by=generated_by,
    )
