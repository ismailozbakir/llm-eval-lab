"""Execution orchestrator for Eval Lab (Step 4).

UI-agnostic orchestration of a single evaluation run under ``runs/eval/<run_id>/``.
Owns the *execution* half of the run lifecycle; ``core/eval_runs.py`` owns the
*data* half (schema v2, defensive reads, orphan management, cross-run summaries).

Responsibilities
----------------
* **Dual execution modes** (TASK_SPEC §1 Pillar 1): ``single`` (Model A only)
  and ``ab`` (Model A -> VRAM cleanup -> Model B), with ``model_a`` / ``model_b``
  naming everywhere (audit P2#10).
* **Synchronized stop semantics** (audit P0#3): one ``make_stop_check(stop_event)``
  predicate is passed as ``should_stop`` into every model batch runner AND polled
  at every orchestrator boundary (before each phase, after each phase, and once
  more right before ``meta.json`` is persisted). A run that is stopped, cancelled
  (``DownloadCancelled``) or aborted by a runtime error never persists a
  ``meta.json``: the partial run directory is removed and VRAM hygiene runs
  (``purge_orphan_server_procs`` + ``free_vram`` + ``unload_local_api_model``
  for API locals — convention #5).
* **Metrics & artifacts**: writes ``suite.jsonl``, ``model_a.jsonl``,
  (``ab`` only) ``model_b.jsonl``, ``nlp.jsonl`` (ROUGE-1/L + Exact Match via
  ``compute_nlp_metrics_v2``) and the **unjudged** ``judge.jsonl`` (deterministic
  ``check_programmatic_rule`` results; the judge itself lands in Step 5).
* **summary_metrics** (mean ROUGE-1/L, EM, Rule Pass %, mean tok/s, mean
  latency_sec, mean tokens, error_count; plus the ``ab`` diff block with a
  paired 95% bootstrap CI) are computed at run creation so the cross-run
  leaderboard never has to open the large JSONL files (Pillar 4).
* ``meta.json`` v2 is built with ``core.eval_runs.build_meta`` and persisted
  **atomically as the very last step** via ``core.eval_runs.save_meta``.

Testability: every runner/VRAM function is imported into this module's namespace
(``run_gguf_batch``, ``run_hf_batch``, ``run_openai_compatible_batch``,
``ensure_hf_gguf_downloaded``, ``purge_orphan_server_procs``, ``free_vram``,
``unload_local_api_model``), so unit tests can ``monkeypatch.setattr`` them and
run fully offline against ``tmp_path`` (no llama-server, no torch weights,
no network). ``tests/test_eval_runner.py`` does exactly that.
"""
from __future__ import annotations

import logging
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

from rouge_score import rouge_scorer

from core.data_engine import bootstrap_diff_ci, write_jsonl
from core.eval_runs import (
    ARTIFACT_JUDGE,
    ARTIFACT_MODEL_A,
    ARTIFACT_MODEL_B,
    ARTIFACT_NLP,
    ARTIFACT_SUITE,
    BASE_DIR,
    MODE_AB,
    MODE_SINGLE,
    RUNS_DIR,
    VALID_MODES,
    build_meta,
    make_run_id,
    save_meta,
)
from core.exceptions import DownloadCancelled
from core.metrics import check_programmatic_rule, normalize_text
from core.runner import (
    ensure_hf_gguf_downloaded,
    free_vram,
    make_stop_check,
    purge_orphan_server_procs,
    run_gguf_batch,
    run_hf_batch,
    run_openai_compatible_batch,
    unload_local_api_model,
)
from core.suites import build_suite_meta

logger = logging.getLogger(__name__)

# --- Constants -----------------------------------------------------------------
DEFAULT_MODELS_DIR: Path = BASE_DIR / "models"
DEFAULT_TOOLS_DIR: Path = BASE_DIR / "tools"

# Model spec ``type`` values produced by ``app.model_selector``.
SPEC_TYPES = ("gguf", "hf_gguf", "hf", "api")
# ``source_type`` written into meta.json ``model_*`` entries (schema v2 §2).
SPEC_SOURCE_TYPES = {"gguf": "local", "hf_gguf": "hf", "hf": "hf", "api": "api"}
# Server-backed specs need an installed llama-server binary (convention: fail fast
# BEFORE creating any run artifacts, like the legacy page's pre-flight check).
SERVER_BACKED_TYPES = ("gguf", "hf_gguf")

# Test types without a concrete ground-truth reference: lexical overlap metrics
# are skipped (mirrors the legacy ``compute_nlp_metrics`` rule).
NLP_SKIP_TEST_TYPES = ("constraint_stress",)

# Reason stamped into unjudged ``judge.jsonl`` rows (Step 5 replaces them).
NOT_JUDGED_REASON = "Not judged yet (local metrics only)."

# Rounding contract for ``summary_metrics`` (documented for cross-run analytics).
MEAN_ROUND_DIGITS = 4
PCT_ROUND_DIGITS = 2

# Fixed seed for the paired bootstrap CI so a re-run of the same results
# reproduces the identical interval (cross-run comparability).
BOOTSTRAP_SEED = 42

__all__ = [
    "DEFAULT_MODELS_DIR",
    "DEFAULT_TOOLS_DIR",
    "SPEC_TYPES",
    "GenerationConfig",
    "RunOutcome",
    "build_model_meta",
    "compute_nlp_metrics_v2",
    "build_unjudged_judge_rows",
    "compute_summary_metrics",
    "run_evaluation",
]


# --- Data types -----------------------------------------------------------------
@dataclass
class GenerationConfig:
    """Generation parameters shared by both models of a run.

    UI-agnostic mirror of the session-state knobs of the legacy page; the v2 UI
    (Step 6) fills this from ``HardwareProfile`` tier fields (convention #4).
    """

    system_prompt: str = ""
    temperature: float = 0.0
    max_tokens: int = 256
    enable_thinking: bool = False
    context_size: int = 2048
    request_timeout: float = 120.0


@dataclass
class RunOutcome:
    """Result of :func:`run_evaluation`.

    ``status`` is one of:

    * ``"completed"`` — all artifacts + ``meta.json`` v2 persisted (``run_dir`` set).
    * ``"stopped"`` — the stop predicate fired (P0#3): the partial run directory
      was deleted and VRAM was released; ``run_dir``/``meta`` are ``None``.
    * ``"cancelled"`` — ``DownloadCancelled`` propagated (same cleanup guarantee).

    Unexpected runtime errors are NOT captured here: the partial run is cleaned
    up identically, then the exception is re-raised so the caller decides how to
    surface it (mirrors the legacy page's ``st.error`` branch).
    """

    status: str
    run_id: str
    run_dir: Path | None = None
    meta: dict | None = None
    summary_metrics: dict | None = None
    results_a: list[dict] | None = None
    results_b: list[dict] | None = None
    notes: list[str] = field(default_factory=list)


class _RunAborted(Exception):
    """Internal control-flow signal: stop the run, clean up, never persist meta."""

    def __init__(self, status: str, reason: str = "") -> None:
        super().__init__(reason or status)
        self.status = status
        self.reason = reason


# --- Model descriptor helpers ----------------------------------------------------
_QUANT_RE = re.compile(
    r"\b((?:iq\d+[a-z0-9_]*|q\d+(?:_k_[a-z0-9]+)?)(?:_[a-z0-9]+)*)\b", re.IGNORECASE
)


def build_model_meta(spec: dict, *, profile: dict | None = None) -> dict:
    """Derive the meta.json ``model_*`` descriptor (schema v2 §2) from a model spec.

    Best-effort defaults only: ``label``/``short_name``/``source_type``/``quant_label``
    are derived from the spec, while ``family_key``/``param_count_b``/``profile``
    stay ``None``/``{}`` unless the caller (Step 6 UI, Step 2 profiler) supplies a
    richer ``model_a_meta``/``model_b_meta`` entry to :func:`run_evaluation`.
    """
    label = str(spec.get("label") or spec.get("value") or "").strip()
    spec_type = str(spec.get("type") or "").strip()
    short_name = label[: -len(".gguf")] if label.lower().endswith(".gguf") else label
    quant = ""
    m = _QUANT_RE.search(short_name or "")
    if m:
        quant = m.group(1).upper()
    return {
        "label": label or None,
        "short_name": short_name or None,
        "family_key": None,
        "quant_label": quant or None,
        "param_count_b": None,
        "source_type": SPEC_SOURCE_TYPES.get(spec_type),
        "profile": dict(profile or {}),
    }


# --- Metrics ---------------------------------------------------------------------
def _mean(values: Iterable[Any], digits: int = MEAN_ROUND_DIGITS) -> float | None:
    vals = [v for v in values if v is not None]
    if not vals:
        return None
    return round(sum(float(v) for v in vals) / len(vals), digits)


def compute_nlp_metrics_v2(
    suite: list[dict],
    results_a: list[dict],
    results_b: list[dict] | None = None,
) -> list[dict]:
    """ROUGE-1 / ROUGE-L / Exact Match rows with ``model_a_*`` / ``model_b_*`` naming.

    Clean adaptation of ``core.metrics.compute_nlp_metrics`` for the Step 4 v2
    schema: the legacy ``base_*``/``gguf_*`` column families (audit P2#10) are
    replaced by ``model_a_*`` and — for ``ab`` mode only — ``model_b_*``; in
    ``single`` mode the B-side columns are omitted entirely. Semantics are
    otherwise identical to the legacy function:

    * items without a reference, or with ``test_type`` in ``NLP_SKIP_TEST_TYPES``
      (``constraint_stress``), produce ``None`` metric values (no fabricated zeros);
    * missing ids in the result maps raise ``ValueError`` naming the offenders
      (fail-fast, same guard as the legacy function);
    * error rows (``error != ""``) carry an empty answer, so they score 0.0 on
      lexical overlap — the row itself is flagged via ``error_count`` in
      :func:`compute_summary_metrics`, never hidden.
    """
    scorer = rouge_scorer.RougeScorer(["rouge1", "rougeL"], use_stemmer=True)
    map_a = {str(r.get("id")): r for r in results_a if isinstance(r, dict)}
    map_b = {str(r.get("id")): r for r in results_b if isinstance(r, dict)} if results_b is not None else None

    missing_a = [item["id"] for item in suite if item["id"] not in map_a]
    missing_b = [] if map_b is None else [item["id"] for item in suite if item["id"] not in map_b]
    if missing_a or missing_b:
        raise ValueError(
            "compute_nlp_metrics_v2: ids missing from result maps "
            f"(model_a: {missing_a}, model_b: {missing_b})"
        )

    rows: list[dict] = []
    for item in suite:
        tid = item["id"]
        ref = str(item.get("reference") or "").strip()
        row: dict[str, Any] = {
            "id": tid,
            "category": item.get("category", "general"),
            "model_a_rouge1": None,
            "model_a_rougeL": None,
            "model_a_em": None,
        }
        if map_b is not None:
            row.update({"model_b_rouge1": None, "model_b_rougeL": None, "model_b_em": None})
        rows.append(row)

        if not ref or item.get("test_type") in NLP_SKIP_TEST_TYPES:
            continue

        a_ans = str((map_a.get(tid) or {}).get("answer") or "")
        a_sc = scorer.score(ref, a_ans)
        row["model_a_rouge1"] = round(a_sc["rouge1"].fmeasure, 4)
        row["model_a_rougeL"] = round(a_sc["rougeL"].fmeasure, 4)
        row["model_a_em"] = float(normalize_text(ref) == normalize_text(a_ans))

        if map_b is not None:
            b_ans = str((map_b.get(tid) or {}).get("answer") or "")
            b_sc = scorer.score(ref, b_ans)
            row["model_b_rouge1"] = round(b_sc["rouge1"].fmeasure, 4)
            row["model_b_rougeL"] = round(b_sc["rougeL"].fmeasure, 4)
            row["model_b_em"] = float(normalize_text(ref) == normalize_text(b_ans))

    return rows


def build_unjudged_judge_rows(
    suite: list[dict],
    results_a: list[dict],
    results_b: list[dict] | None = None,
) -> list[dict]:
    """Pre-fill ``judge.jsonl`` with deterministic rule results, scores left ``None``.

    Step 4 never calls a judge: ``score_*`` stay ``None`` and ``winner`` stays
    ``None`` so the report layer can distinguish "unjudged" from a real 0. The
    deterministic ``check_programmatic_rule`` verdicts (``rule_pass_*``) are
    computed now because they need no model calls. ``model_b`` columns are
    omitted in ``single`` mode (schema invariant: a single run has no B side).
    """
    map_a = {str(r.get("id")): r for r in results_a if isinstance(r, dict)}
    map_b = {str(r.get("id")): r for r in results_b if isinstance(r, dict)} if results_b is not None else None
    rows: list[dict] = []
    for item in suite:
        tid = item["id"]
        rule = item.get("rule")
        a_ans = str((map_a.get(tid) or {}).get("answer") or "")
        row: dict[str, Any] = {
            "id": tid,
            "test_type": item.get("test_type", "unknown"),
            "category": item.get("category", "general"),
            "score_model_a": None,
            "winner": None,
            "reason": NOT_JUDGED_REASON,
            "judge_prompt_tokens": 0,
            "judge_completion_tokens": 0,
            "judge_total_tokens": 0,
            "rule_pass_model_a": check_programmatic_rule(rule, a_ans),
        }
        if map_b is not None:
            b_ans = str((map_b.get(tid) or {}).get("answer") or "")
            row["score_model_b"] = None
            row["rule_pass_model_b"] = check_programmatic_rule(rule, b_ans)
        rows.append(row)
    return rows


def _rule_pass_pct(judge_rows: list[dict], role: str) -> float | None:
    """Rule Pass %: passed / (passed + failed), ``None`` verdicts excluded."""
    col = f"rule_pass_{role}"
    passed = sum(1 for r in judge_rows if r.get(col) is True)
    failed = sum(1 for r in judge_rows if r.get(col) is False)
    total = passed + failed
    if total == 0:
        return None
    return round(100.0 * passed / total, PCT_ROUND_DIGITS)


def _model_summary_block(
    results: list[dict],
    nlp_rows: list[dict],
    judge_rows: list[dict],
    role: str,
) -> dict:
    """One ``summary_metrics.model_<a|b>`` block (schema v2 §6 key set).

    Performance means (``tok_per_sec_mean``, ``latency_sec_mean``,
    ``tokens_mean``) are computed over **successful rows only** (``error == ""``);
    error rows are counted in ``error_count`` instead of dragging the means toward
    a misleading ``0.0`` (audit P1#9). ``judge_score_mean`` stays ``None`` until
    Step 5 (judge integration) rewrites ``judge.jsonl``.
    """
    ok_rows = [r for r in results if not str(r.get("error") or "").strip()]
    error_count = sum(1 for r in results if str(r.get("error") or "").strip())
    return {
        "rouge1_mean": _mean(r.get(f"{role}_rouge1") for r in nlp_rows),
        "rougeL_mean": _mean(r.get(f"{role}_rougeL") for r in nlp_rows),
        "em_mean": _mean(r.get(f"{role}_em") for r in nlp_rows),
        "rule_pass_pct": _rule_pass_pct(judge_rows, role),
        "tok_per_sec_mean": _mean(r.get("tok_per_sec") for r in ok_rows),
        "latency_sec_mean": _mean(r.get("latency_sec") for r in ok_rows),
        "tokens_mean": _mean(r.get("tokens") for r in ok_rows),
        "judge_score_mean": None,  # Step 5 (judge integration)
        "error_count": error_count,
    }


def compute_summary_metrics(
    mode: str,
    results_a: list[dict],
    results_b: list[dict] | None = None,
    nlp_rows: list[dict] | None = None,
    judge_rows: list[dict] | None = None,
) -> dict:
    """Build the pre-computed ``summary_metrics`` block for meta.json v2 (§6).

    For ``mode='ab'`` the ``ab`` sub-block adds model deltas: ``rouge1_diff``
    (mean B - mean A), ``rule_pass_diff_pct``, ``judge_score_diff`` (``None``
    until Step 5) and ``bootstrap_ci_95`` — the 95% **paired** bootstrap CI of
    the per-item ROUGE-1 difference (B - A, ``core.data_engine.bootstrap_diff_ci``,
    fixed seed for reproducibility). ``None`` when fewer than 2 reference-backed
    items have scores on both sides.
    """
    if mode not in VALID_MODES:
        raise ValueError(f"mode must be one of {VALID_MODES}, got {mode!r}")
    nlp_rows = nlp_rows or []
    judge_rows = judge_rows or []
    summary: dict[str, Any] = {
        "model_a": _model_summary_block(results_a, nlp_rows, judge_rows, "model_a"),
        "model_b": None,
        "ab": None,
    }
    if mode == MODE_SINGLE:
        return summary

    summary["model_b"] = _model_summary_block(results_b or [], nlp_rows, judge_rows, "model_b")
    a_block, b_block = summary["model_a"], summary["model_b"]

    rouge1_diff = None
    if a_block["rouge1_mean"] is not None and b_block["rouge1_mean"] is not None:
        rouge1_diff = round(b_block["rouge1_mean"] - a_block["rouge1_mean"], MEAN_ROUND_DIGITS)
    rule_diff = None
    if a_block["rule_pass_pct"] is not None and b_block["rule_pass_pct"] is not None:
        rule_diff = round(b_block["rule_pass_pct"] - a_block["rule_pass_pct"], PCT_ROUND_DIGITS)

    pairs = [
        (r["model_a_rouge1"], r["model_b_rouge1"])
        for r in nlp_rows
        if r.get("model_a_rouge1") is not None and r.get("model_b_rouge1") is not None
    ]
    ci = bootstrap_diff_ci(
        [a for a, _ in pairs], [b for _, b in pairs], confidence=0.95, n_boot=2000, seed=BOOTSTRAP_SEED
    ) if len(pairs) >= 2 else None

    summary["ab"] = {
        "judge_score_diff": None,  # Step 5 (judge integration)
        "rouge1_diff": rouge1_diff,
        "rule_pass_diff_pct": rule_diff,
        "bootstrap_ci_95": [round(ci[0], MEAN_ROUND_DIGITS), round(ci[1], MEAN_ROUND_DIGITS)] if ci else None,
    }
    return summary


# --- Input validation (fail fast, BEFORE any run directory is created) ------------
def _validate_spec(spec: Any, role: str) -> None:
    if not isinstance(spec, dict):
        raise ValueError(f"{role} must be a model spec dict, got {type(spec).__name__}")
    spec_type = str(spec.get("type") or "").strip()
    if spec_type not in SPEC_TYPES:
        raise ValueError(f"{role}: spec 'type' must be one of {SPEC_TYPES}, got {spec_type!r}")
    if not str(spec.get("value") or "").strip():
        raise ValueError(f"{role}: spec 'value' (model id / path / name) is required")
    if spec_type == "hf_gguf" and not str(spec.get("hf_gguf_file") or "").strip():
        raise ValueError(f"{role}: spec 'hf_gguf_file' is required for type='hf_gguf'")
    if spec_type == "api" and not str(spec.get("base_url") or "").strip():
        raise ValueError(f"{role}: spec 'base_url' is required for type='api'")


def _validate_suite(suite: Any) -> None:
    if not isinstance(suite, list) or not suite:
        raise ValueError("suite must be a non-empty list of question dicts")
    seen: set[str] = set()
    for i, item in enumerate(suite):
        if not isinstance(item, dict):
            raise ValueError(f"suite[{i}] is not a dict ({type(item).__name__})")
        tid = str(item.get("id") or "").strip()
        if not tid:
            raise ValueError(f"suite[{i}] is missing a non-empty 'id'")
        if tid in seen:
            raise ValueError(f"suite contains duplicate id {tid!r}")
        seen.add(tid)
        if not str(item.get("prompt") or "").strip():
            raise ValueError(f"suite item {tid!r} is missing a non-empty 'prompt'")


def _validate_inputs(mode: str, model_a: dict, model_b: dict | None, suite: list[dict], server_bin: Path | None) -> None:
    if mode not in VALID_MODES:
        raise ValueError(f"mode must be one of {VALID_MODES}, got {mode!r}")
    _validate_spec(model_a, "model_a")
    if mode == MODE_AB:
        if model_b is None:
            raise ValueError("mode='ab' requires model_b")
        _validate_spec(model_b, "model_b")
    elif model_b is not None:
        raise ValueError("mode='single' does not accept model_b")
    _validate_suite(suite)
    candidate_specs = [model_a] + ([model_b] if mode == MODE_AB else [])
    if any(str(s.get("type")) in SERVER_BACKED_TYPES for s in candidate_specs):
        if server_bin is None or not Path(server_bin).exists():
            raise ValueError(
                "server-backed model specs (type='gguf'/'hf_gguf') require an existing "
                f"llama-server binary; got server_bin={server_bin!r}"
            )


# --- Model phase execution --------------------------------------------------------
def _wrap_runner_progress(
    progress_cb: Callable[[float, str], None] | None,
    lo: float,
    hi: float,
) -> Callable[[float, float, str], None] | None:
    """Adapt the orchestrator's ``(fraction, message)`` callback to the runner's
    ``(index, total, message)`` contract, remapped into the ``[lo, hi]`` band."""
    if progress_cb is None:
        return None

    def _cb(index: float, total: float, msg: str) -> None:
        progress_cb(lo + (hi - lo) * (float(index) / max(float(total), 1.0)), msg)

    return _cb


def _execute_model(
    spec: dict,
    suite: list[dict],
    *,
    role: str,
    gen: GenerationConfig,
    stop_check: Callable[[], bool],
    server_bin: Path | None,
    models_dir: Path,
    hf_token: str | None,
    progress_cb: Callable[[float, str], None] | None,
    download_cb: Callable[[str, float], None] | None,
) -> list[dict]:
    """Run one model over the suite through the shared ``core.runner`` batch API.

    Mirrors the legacy ``_execute_model_suite`` dispatch (gguf / hf_gguf / api / hf)
    but stays UI-agnostic. **The same ``stop_check`` predicate built by
    ``make_stop_check(stop_event)`` at the orchestrator boundary is passed as
    ``should_stop`` into every runner call** — that is the P0#3 synchronization:
    the batch loop and the orchestrator observe one single stop signal.
    """
    spec_type = str(spec.get("type"))
    value = str(spec.get("value")).strip()
    common = dict(
        items=suite,
        system_prompt=gen.system_prompt,
        temperature=gen.temperature,
        max_tokens=gen.max_tokens,
        enable_thinking=gen.enable_thinking,
        should_stop=stop_check,
    )

    if spec_type == "hf_gguf":
        # Progress band for the generation phase of this model (A: 5-50%, B: 50-95%).
        band = (0.05, 0.50) if role == "model_a" else (0.50, 0.95)
        local_gguf = ensure_hf_gguf_downloaded(
            repo_id=value,
            filename=str(spec.get("hf_gguf_file")).strip(),
            models_dir=models_dir,
            hf_token=hf_token,
            progress_cb=download_cb,
            should_stop=stop_check,
        )
        return run_gguf_batch(
            gguf_path=local_gguf,
            server_bin=server_bin,
            progress_cb=_wrap_runner_progress(progress_cb, *band),
            context_size=gen.context_size,
            request_timeout=gen.request_timeout,
            **common,
        )
    if spec_type == "gguf":
        band = (0.05, 0.50) if role == "model_a" else (0.50, 0.95)
        return run_gguf_batch(
            gguf_path=value,
            server_bin=server_bin,
            progress_cb=_wrap_runner_progress(progress_cb, *band),
            context_size=gen.context_size,
            request_timeout=gen.request_timeout,
            **common,
        )
    if spec_type == "api":
        return run_openai_compatible_batch(
            base_url=str(spec.get("base_url") or "").strip().rstrip("/"),
            model_name=value,
            api_key=str(spec.get("api_key") or ""),
            progress_cb=_wrap_runner_progress(
                progress_cb, *(0.05, 0.50) if role == "model_a" else (0.50, 0.95)
            ),
            request_timeout=gen.request_timeout,
            **common,
        )
    # Default: transformers path (type == "hf").
    return run_hf_batch(
        model_id_or_path=value,
        download_cb=download_cb,
        progress_cb=_wrap_runner_progress(
            progress_cb, *(0.05, 0.50) if role == "model_a" else (0.50, 0.95)
        ),
        # Phase-3 hardening (2026-12-22): forward the session HF token so gated /
        # private repos download on this path too (the hf_gguf branch already did).
        hf_token=hf_token,
        **common,
    )


# --- VRAM / abort hygiene (convention #5) ------------------------------------------
def _release_model_memory(spec: dict | None) -> None:
    """Explicitly release VRAM held by a local API model (Ollama / LM Studio).

    No-op for non-API specs; ``free_vram()`` is always called by the callers so
    GC/CUDA cache release happens on every path regardless of spec type.
    """
    if not isinstance(spec, dict):
        return
    if str(spec.get("type")) != "api":
        return
    base_url = str(spec.get("base_url") or "").strip()
    model_name = str(spec.get("value") or "").strip()
    if base_url and model_name:
        unload_local_api_model(base_url, model_name, api_key=str(spec.get("api_key") or "local"))


def _cleanup_after_abort(
    run_dir: Path,
    *,
    specs: list[dict],
    tools_dir: Path,
) -> None:
    """P0#3 cleanup: remove the partial run directory, then full VRAM hygiene.

    Never writes anything; ``meta.json`` is only ever created as the very last
    step of a *completed* run, so deleting the directory guarantees the aborted
    run can never be listed as completed (and leaves no orphan folder behind —
    audit P0#2 stays clean because the directory is removed, not left without
    ``meta.json``).
    """
    shutil.rmtree(run_dir, ignore_errors=True)
    for spec in specs:
        _release_model_memory(spec)
    purge_orphan_server_procs(tools_dir)
    free_vram()


def _raise_if_stopped(
    stop_check: Callable[[], bool],
    results: list[dict] | None = None,
    suite: list[dict] | None = None,
    phase: str = "",
) -> None:
    """Orchestrator-boundary stop gate (P0#3).

    Raises ``_RunAborted`` when the stop predicate fired OR when a batch runner
    returned fewer rows than the suite had (the runners ``break`` out of their
    loop on ``should_stop``, so a short result list *is* a stop signal even if
    the event was cleared again in the meantime). A partial run must never be
    persisted as completed.
    """
    if stop_check():
        raise _RunAborted("stopped", f"stop requested at boundary '{phase}'")
    if results is not None and suite is not None and len(results) < len(suite):
        raise _RunAborted(
            "stopped",
            f"phase '{phase}' returned {len(results)}/{len(suite)} rows (batch aborted early)",
        )


# --- Public entry point --------------------------------------------------------------
def run_evaluation(
    mode: str,
    model_a: dict,
    suite: list[dict],
    *,
    model_b: dict | None = None,
    runs_dir: str | Path = RUNS_DIR,
    run_id: str | None = None,
    stop_event: Any = None,
    gen: GenerationConfig | None = None,
    server_bin: str | Path | None = None,
    models_dir: str | Path = DEFAULT_MODELS_DIR,
    tools_dir: str | Path = DEFAULT_TOOLS_DIR,
    hf_token: str | None = None,
    suite_info: dict | None = None,
    model_a_meta: dict | None = None,
    model_b_meta: dict | None = None,
    judge_info: dict | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
    download_cb: Callable[[str, float], None] | None = None,
) -> RunOutcome:
    """Orchestrate one full evaluation run and persist its artifacts (Step 4).

    Parameters
    ----------
    mode:
        ``"single"`` (Model A only) or ``"ab"`` (Model A -> VRAM cleanup -> Model B).
    model_a / model_b:
        Model spec dicts in the shape produced by ``app.model_selector``:
        ``{"type": "gguf"|"hf_gguf"|"hf"|"api", "value": ..., "label": ...}``
        plus ``hf_gguf_file`` (hf_gguf) and ``base_url``/``api_key`` (api).
    suite:
        Unified suite items (``id``, ``prompt``, optional ``test_type``,
        ``category``, ``reference``, ``rule``) — built by ``core.suites``.
    runs_dir / run_id:
        Run location ``runs_dir/<run_id>``; ``run_id`` defaults to
        ``core.eval_runs.make_run_id()``. An **existing** run directory is
        rejected (ValueError) — run ids are never silently overwritten.
    stop_event:
        Optional ``threading.Event``; combined with the queued-Streamlit-rerun
        check by ``make_stop_check`` into the single stop predicate used at
        every boundary and inside every batch runner (P0#3).
    gen:
        :class:`GenerationConfig` shared by both models.
    server_bin:
        llama-server binary for ``gguf``/``hf_gguf`` specs (required, pre-checked).
    suite_info:
        Explicit meta.json ``suite`` block (e.g. ``SuiteLoadResult.suite_meta()``);
        when ``None`` it is derived from the items via ``build_suite_meta``.
    model_a_meta / model_b_meta:
        Optional rich meta.json model descriptors (Step 2 profiler output);
        derived best-effort via :func:`build_model_meta` when omitted.
    judge_info:
        Optional meta.json ``judge`` block (Step 5); defaults to disabled.
    progress_cb:
        ``(fraction 0..1, message)`` — the UI adapts it to ``render_progress_bar``.
    download_cb:
        ``(message, fraction)`` — passed through to the download/HF-cache layers.

    Returns
    -------
    RunOutcome
        ``status`` is ``"completed"`` (meta.json v2 persisted last), ``"stopped"``
        or ``"cancelled"`` (partial run directory deleted, VRAM released, no
        meta.json — P0#3). Unexpected runtime errors clean up identically and are
        then re-raised.
    """
    gen = gen or GenerationConfig()
    _validate_inputs(mode, model_a, model_b, suite, server_bin)

    # ONE stop predicate for the whole run (P0#3): handed to the batch runners as
    # ``should_stop`` AND polled at every orchestrator boundary below.
    stop_check = make_stop_check(stop_event)
    rid = run_id or make_run_id()
    run_dir = Path(runs_dir) / rid
    if run_dir.exists():
        raise ValueError(f"run directory already exists (refusing to overwrite): {run_dir}")

    specs = [model_a] + ([model_b] if mode == MODE_AB else [])
    label_a = str(model_a.get("label") or model_a.get("value"))

    def _emit(fraction: float, message: str) -> None:
        if progress_cb is not None:
            progress_cb(fraction, message)

    try:
        run_dir.mkdir(parents=True, exist_ok=False)
        write_jsonl(suite, run_dir / ARTIFACT_SUITE)
        _emit(0.02, f"Run {rid}: {len(suite)} questions, mode={mode} — starting Model A ({label_a})...")

        # --- Phase A ---------------------------------------------------------
        _raise_if_stopped(stop_check, phase="before_model_a")
        res_a = _execute_model(
            model_a,
            suite,
            role="model_a",
            gen=gen,
            stop_check=stop_check,
            server_bin=Path(server_bin) if server_bin is not None else None,
            models_dir=Path(models_dir),
            hf_token=hf_token,
            progress_cb=progress_cb,
            download_cb=download_cb,
        )
        _raise_if_stopped(stop_check, res_a, suite, phase="after_model_a")
        write_jsonl(res_a, run_dir / ARTIFACT_MODEL_A)

        # --- Phase B (ab mode: VRAM cleanup between the two models) -----------
        res_b: list[dict] | None = None
        if mode == MODE_AB:
            _release_model_memory(model_a)
            free_vram()
            _emit(0.50, "Model A done — VRAM released. Running Model B ...")
            _raise_if_stopped(stop_check, phase="before_model_b")
            res_b = _execute_model(
                model_b,
                suite,
                role="model_b",
                gen=gen,
                stop_check=stop_check,
                server_bin=Path(server_bin) if server_bin is not None else None,
                models_dir=Path(models_dir),
                hf_token=hf_token,
                progress_cb=progress_cb,
                download_cb=download_cb,
            )
            _raise_if_stopped(stop_check, res_b, suite, phase="after_model_b")
            write_jsonl(res_b, run_dir / ARTIFACT_MODEL_B)

        # --- Metrics & artifacts ------------------------------------------------
        _emit(0.96, "Computing NLP + rule metrics ...")
        nlp_rows = compute_nlp_metrics_v2(suite, res_a, res_b)
        write_jsonl(nlp_rows, run_dir / ARTIFACT_NLP)
        judge_rows = build_unjudged_judge_rows(suite, res_a, res_b)
        write_jsonl(judge_rows, run_dir / ARTIFACT_JUDGE)
        summary = compute_summary_metrics(mode, res_a, res_b, nlp_rows, judge_rows)

        # Final stop gate: even if everything above finished, a stop pressed
        # mid-metrics must still prevent the "completed" meta.json (P0#3).
        _raise_if_stopped(stop_check, phase="before_meta")

        artifacts = [ARTIFACT_SUITE, ARTIFACT_MODEL_A]
        if mode == MODE_AB:
            artifacts.append(ARTIFACT_MODEL_B)
        artifacts += [ARTIFACT_NLP, ARTIFACT_JUDGE]
        meta = build_meta(
            mode,
            model_a_meta if model_a_meta is not None else build_model_meta(model_a),
            (model_b_meta if model_b_meta is not None else build_model_meta(model_b)) if mode == MODE_AB else None,
            suite_info=suite_info if suite_info is not None else build_suite_meta(None, None, suite),
            summary_metrics=summary,
            judge_info=judge_info,
            run_id=rid,
            artifacts=artifacts,
        )
        # VERY LAST STEP: atomic meta.json v2 write (``save_meta`` = temp + os.replace).
        save_meta(run_dir, meta)
        _emit(1.0, f"Run {rid} completed: {run_dir}")
        return RunOutcome(
            status="completed",
            run_id=rid,
            run_dir=run_dir,
            meta=meta,
            summary_metrics=summary,
            results_a=res_a,
            results_b=res_b,
        )

    except _RunAborted as abort:
        logger.info("Run %s aborted (%s): %s", rid, abort.status, abort.reason)
        _cleanup_after_abort(run_dir, specs=specs, tools_dir=Path(tools_dir))
        return RunOutcome(status=abort.status, run_id=rid, run_dir=None, notes=[abort.reason])

    except DownloadCancelled:
        logger.info("Run %s cancelled by user (download).", rid)
        _cleanup_after_abort(run_dir, specs=specs, tools_dir=Path(tools_dir))
        return RunOutcome(status="cancelled", run_id=rid, run_dir=None, notes=["DownloadCancelled"])

    except BaseException:
        # Runtime error mid-run: identical cleanup guarantee (P0#3 + convention #5),
        # then re-raise so the caller surfaces the failure (legacy page: st.error).
        logger.exception("Run %s failed; partial artifacts cleaned up.", rid)
        _cleanup_after_abort(run_dir, specs=specs, tools_dir=Path(tools_dir))
        raise
