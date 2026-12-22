"""Judge integration for Eval Lab (Step 5).

UI-agnostic judging of a persisted evaluation run under ``runs/eval/<run_id>/``.
``core/eval_runner.py`` (Step 4) owns *generation*; this module owns the *judge*
half of the run lifecycle and the report-layer inputs it produces.

Responsibilities
----------------
* **Dual judge kinds** (TASK_SPEC §1 Pillar 1, derived from the run mode):
  ``ab`` runs are judged **pairwise** — blind, position-swapped comparisons via
  ``core.judge.build_pair_messages`` with a **deterministic CRC32 seed** per
  (question id, judge identity) so re-judging with the same judge reproduces the
  exact position assignment; ``single`` runs are judged **pointwise** — one
  1-10 score per answer via ``core.judge.build_pointwise_system_prompt``.
* **Four judge sources** (:data:`JudgeSource`, mirroring the Arena judge picker):
  ``cloud`` (OpenAI-compatible API with deprecation routing), ``local`` (any
  OpenAI-compatible local endpoint — Ollama / LM Studio / vLLM / custom),
  ``local_gguf`` (llama.cpp batch judging, Arena ``_judge_sessions_via_gguf``
  pattern) and ``local_hf`` (transformers batch judging, Arena
  ``_judge_sessions_via_transformers`` pattern).
* **Stop-discard semantics** (P0#3): one ``make_stop_check(stop_event)``
  predicate gates every item boundary AND the final persist gate. A stopped /
  cancelled / errored judge NEVER persists partial results: ``judge.jsonl`` and
  ``meta.json`` keep their previous state, the run directory survives untouched,
  and VRAM hygiene runs (:func:`_vram_hygiene` — ``purge_orphan_server_procs`` +
  ``free_vram`` + ``unload_local_api_model`` for endpoint judges).
* **Artifact writes**: ``judge.jsonl`` is rewritten atomically
  (``core.data_engine.write_jsonl`` = temp + ``os.replace``) preserving the
  Step-4 rule columns (``rule_pass_model_a``/``rule_pass_model_b``), then
  ``meta.json`` is refreshed **last** (same ordering guarantee as Step 4):
  the ``judge`` block (enabled/kind/model/lang/route_note/token totals +
  ``source``), ``summary_metrics`` with ``judge_score_mean`` filled per side and
  the ``ab`` block extended with ``judge_score_diff`` + ``judge_bootstrap_ci_95``
  (95% paired bootstrap CI of the per-item judge-score difference, fixed seed).
* **Per-row judge failures never abort the run**: an item whose judge call or
  JSON parse fails keeps ``score_* = None`` and a stamped ``reason`` (legacy
  ``evaluate_batch_with_judge`` pattern) and can be re-judged later. Rows whose
  model result is entirely missing from ``model_a.jsonl``/``model_b.jsonl`` are
  skipped without a judge call.

Row schema (v2, ``model_a``/``model_b`` naming — P2#10): ``id``, ``test_type``,
``category``, ``score_model_a``, (``ab``) ``score_model_b``, ``winner``,
``reason``, ``rule_pass_model_a``, (``ab``) ``rule_pass_model_b``,
``judge_model``, ``judge_kind``, ``judge_source``, ``judge_base_url``,
``judge_gguf``, ``route_note``, ``judge_prompt_tokens``,
``judge_completion_tokens``, ``judge_total_tokens``. The ``winner`` vocabulary
stays the shared ``core.data_engine`` constants (``WINNER_BASE`` = Model A won,
``WINNER_GGUF`` = Model B won, ``WINNER_TIE``) so ``core/analysis.py`` verdict
cards consume the rows without translation. Legacy v1 judge columns
(``score_base``/``rule_pass_gguf``/...) are aliased on read by
``core.eval_runs.read_run_artifact`` and overwritten on re-judge.

Testability: every backend/VRAM function is imported into this module's
namespace (``evaluate_single_pair``, ``evaluate_single_pair_local``,
``run_gguf_batch``, ``run_hf_batch``, ``OpenAI``, ``purge_orphan_server_procs``,
``free_vram``, ``unload_local_api_model``, ``compute_summary_metrics``, ...), so
unit tests can ``monkeypatch.setattr`` them and run fully offline against
``tmp_path`` — no llama-server, no network, no torch weights.
``tests/test_eval_judge_and_report.py`` does exactly that.
"""
from __future__ import annotations

import json
import logging
import os
import re
import zlib
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal

import polars as pl
from openai import OpenAI

from core.data_engine import (
    WINNER_BASE,
    WINNER_GGUF,
    WINNER_TIE,
    bootstrap_diff_ci,
    write_jsonl,
)
from core.eval_runs import (
    ARTIFACT_JUDGE,
    ARTIFACT_MODEL_A,
    ARTIFACT_MODEL_B,
    ARTIFACT_NLP,
    ARTIFACT_SUITE,
    MODE_AB,
    MODE_SINGLE,
    VALID_MODES,
    build_meta,
    load_meta,
    read_run_artifact,
    save_meta,
)
from core.exceptions import DownloadCancelled
from core.judge import (
    # Private helpers are reused on purpose: deprecation routing + the 1-10
    # score clamp are single-source-of-truth in core.judge (same package).
    _call_judge_with_fallback,
    _coerce_score,
    build_judge_system_prompt,
    build_pair_messages,
    build_pointwise_system_prompt,
    call_judge_model,
    evaluate_single_pair,
    evaluate_single_pair_anthropic,
    evaluate_single_pair_local,
    get_default_judge_model,
    judge_verdict_from_content,
)
from core.metrics import check_programmatic_rule

# Step-4 orchestration reuse (unjudged-row semantics + summary math + defaults).
from core.eval_runner import (
    BOOTSTRAP_SEED,
    DEFAULT_TOOLS_DIR,
    MEAN_ROUND_DIGITS,
    NOT_JUDGED_REASON,
    compute_summary_metrics,
)
from core.runner import (
    ANTHROPIC_BASE_URL,
    free_vram,
    local_api_key_family,
    make_stop_check,
    purge_orphan_server_procs,
    resolve_local_api_key,
    run_gguf_batch,
    run_hf_batch,
    unload_local_api_model,
)

logger = logging.getLogger(__name__)

# --- Judge sources & kinds ------------------------------------------------------
JudgeSource = Literal["cloud", "local", "local_gguf", "local_hf"]
JUDGE_SOURCE_CLOUD: JudgeSource = "cloud"
JUDGE_SOURCE_LOCAL: JudgeSource = "local"
JUDGE_SOURCE_LOCAL_GGUF: JudgeSource = "local_gguf"
JUDGE_SOURCE_LOCAL_HF: JudgeSource = "local_hf"
JUDGE_SOURCES: tuple[JudgeSource, ...] = (
    JUDGE_SOURCE_CLOUD,
    JUDGE_SOURCE_LOCAL,
    JUDGE_SOURCE_LOCAL_GGUF,
    JUDGE_SOURCE_LOCAL_HF,
)

KIND_PAIRWISE = "pairwise"   # ab runs: blind position-swapped A/B comparison
KIND_POINTWISE = "pointwise"  # single runs: 1-10 score of the single answer

# Local batch judging knobs (Arena judge pattern: greedy, 900 tokens, 8K ctx).
LOCAL_JUDGE_MAX_TOKENS = 900
LOCAL_JUDGE_CONTEXT_SIZE = 8192

# Cloud client knobs mirror ``core.judge.evaluate_batch_with_judge``: a hung API
# call must not lock the UI for the default 600 s (x2 retries).
CLOUD_CLIENT_TIMEOUT = 120.0
CLOUD_CLIENT_MAX_RETRIES = 1

# CRC32 seed modulus (Arena pattern: ``zlib.crc32(...) % 100_000``).
SEED_MODULUS = 100_000

__all__ = [
    "WINNER_BASE",
    "WINNER_GGUF",
    "WINNER_TIE",
    "JudgeSource",
    "JUDGE_SOURCES",
    "JUDGE_SOURCE_CLOUD",
    "JUDGE_SOURCE_LOCAL",
    "JUDGE_SOURCE_LOCAL_GGUF",
    "JUDGE_SOURCE_LOCAL_HF",
    "KIND_PAIRWISE",
    "KIND_POINTWISE",
    "JudgeConfig",
    "JudgeOutcome",
    "judge_run",
    "pair_seed",
    "parse_pointwise_content",
    "build_pointwise_messages",
]


# --- Configuration & outcome ------------------------------------------------------
@dataclass
class JudgeConfig:
    """Judge source configuration for :func:`judge_run` (Arena picker parity).

    * ``cloud``     — ``model`` (judge id; defaults to the catalog seed judge),
      ``api_key`` (falls back to ``OPENAI_API_KEY`` — or ``ANTHROPIC_API_KEY`` when
      ``base_url`` targets the Anthropic family, 2026-12-21 Anthropic task).
    * ``local``     — ``base_url`` + ``model`` of an OpenAI-compatible endpoint
      (Ollama / LM Studio / Unsloth / vLLM / custom).
    * ``local_gguf``— ``model`` = GGUF file path + ``server_bin`` (llama-server).
    * ``local_hf``  — ``model`` = HF repo id or local safetensors path.

    ``lang`` localizes the judge *reason* (``tr``/``en``); ``timeout`` applies to
    local endpoint calls.
    """

    source: JudgeSource = JUDGE_SOURCE_CLOUD
    model: str = ""
    api_key: str = ""
    base_url: str = ""
    server_bin: str | Path | None = None
    lang: str = "tr"
    timeout: float = 600.0


@dataclass
class JudgeOutcome:
    """Result of :func:`judge_run`.

    ``status`` is one of:

    * ``"completed"`` — ``judge.jsonl`` rewritten atomically and ``meta.json``
      refreshed (``judge`` block + ``summary_metrics`` incl. the ab judge
      bootstrap CI). ``run_dir``/``judge_rows``/``judge_info``/``summary_metrics``
      are set.
    * ``"stopped"`` / ``"cancelled"`` — the stop predicate fired or a download
      was cancelled (P0#3): **nothing was persisted** (``judge.jsonl`` and
      ``meta.json`` keep their previous state, ``run_dir`` is ``None``) and VRAM
      hygiene ran. ``notes`` explains the abort.

    Unexpected runtime errors are NOT captured here: VRAM hygiene runs first,
    then the exception is re-raised (mirrors ``core.eval_runner.run_evaluation``).
    """

    status: str
    run_id: str
    run_dir: Path | None = None
    mode: str | None = None
    judge_kind: str | None = None
    judge_rows: list[dict] = field(default_factory=list)
    judge_info: dict | None = None
    summary_metrics: dict | None = None
    meta: dict | None = None
    judged_count: int = 0
    error_count: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    notes: list[str] = field(default_factory=list)


class _JudgeStopped(Exception):
    """Internal control-flow signal: stop judging, never persist partial results."""

    def __init__(self, reason: str = "") -> None:
        super().__init__(reason or "stopped")
        self.reason = reason or "stopped"


# --- Deterministic blind-position seeds --------------------------------------------
def pair_seed(item_id: Any, judge_identity: str) -> int:
    """Deterministic CRC32 position-swap seed for one (question, judge) pair.

    Arena pattern (``zlib.crc32(f"{id}_{judge}") % 100_000``): the same question
    judged by the same judge always gets the same A/B presentation order, while
    different questions/judges decorrelate. This makes ``ab`` judging blind AND
    reproducible across re-judges.
    """
    return zlib.crc32(f"{item_id}_{judge_identity}".encode("utf-8")) % SEED_MODULUS


def _judge_identity(cfg: JudgeConfig) -> str:
    """Stable per-configuration identity string used inside :func:`pair_seed`."""
    if cfg.source == JUDGE_SOURCE_LOCAL_GGUF:
        return f"local_gguf:{Path(cfg.model).name}"
    if cfg.source == JUDGE_SOURCE_LOCAL:
        return f"local:{(cfg.base_url or '').rstrip('/')}|{cfg.model}"
    if cfg.source == JUDGE_SOURCE_LOCAL_HF:
        return f"local_hf:{cfg.model}"
    return f"cloud:{(cfg.model or 'default').strip()}"


# --- Pointwise prompt building & parsing ---------------------------------------------
def build_pointwise_messages(
    prompt: str,
    reference: str,
    answer: str,
    reason_lang: str = "tr",
) -> list[dict]:
    """Blind pointwise judge messages: system (1-10 scale) + single answer block.

    Mirrors the structure of ``core.judge.build_pair_messages`` (instruction /
    optional reference / assistant answer) but presents ONE answer, scored
    against the prompt (+ reference) by ``build_pointwise_system_prompt``.
    """
    system = build_pointwise_system_prompt(reason_lang)
    ref_block = f"### Reference Answer:\n{reference}\n\n" if (reference or "").strip() else ""
    user = (
        f"### User Instruction:\n{prompt}\n\n"
        f"{ref_block}"
        f"### Assistant Answer:\n{answer}"
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def parse_pointwise_content(content: str) -> dict:
    """Parse raw pointwise judge output into ``{"score": int 1-10, "reason": str}``.

    Same tolerance as the pairwise parser in ``core.judge`` (``` fences stripped,
    empty content -> ``{}``); the score is clamped to 1-10 via the single-source
    ``core.judge._coerce_score``. Raises ``ValueError`` on malformed output so the
    caller can stamp the row reason (a parse failure never aborts the run).
    """
    text = str(content or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text).strip()
    if not text:
        text = "{}"
    try:
        verdict = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"judge response is not valid JSON ({exc}): {text[:120]!r}") from exc
    if not isinstance(verdict, dict):
        raise ValueError(f"judge response is not a JSON object: {text[:120]!r}")
    if "score" not in verdict:
        raise ValueError(f"pointwise judge response is missing required key 'score': {text[:120]!r}")
    return {"score": _coerce_score(verdict["score"]), "reason": str(verdict.get("reason", "")).strip()}


# --- Backend call helpers (monkeypatch seams live in this module namespace) -----------
def _usage_tokens(resp: Any) -> tuple[int, int, int]:
    """(prompt, completion, total) token counts from an OpenAI-style response."""
    usage = getattr(resp, "usage", None)
    prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
    completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
    total_tokens = int(getattr(usage, "total_tokens", 0) or (prompt_tokens + completion_tokens))
    return prompt_tokens, completion_tokens, total_tokens


def _response_content(resp: Any) -> str:
    """Message content of an OpenAI-style response (empty string when absent)."""
    choices = getattr(resp, "choices", None) or []
    message = getattr(choices[0], "message", None) if choices else None
    return str(getattr(message, "content", "") or "")


def _openai_chat_compat(client: Any, model: str, messages: list[dict]) -> Any:
    """Chat completion with ``response_format=json_object`` + plain-call fallback.

    Many local servers reject ``response_format`` (400/422/'unsupported'); the
    retry pattern mirrors ``core.judge.evaluate_single_pair_local``.
    """
    try:
        return client.chat.completions.create(
            model=model, messages=messages, response_format={"type": "json_object"}
        )
    except Exception as exc:
        low = str(exc).lower()
        if any(t in low for t in ("400", "422", "response_format", "json", "unsupported", "not supported")):
            return client.chat.completions.create(model=model, messages=messages)
        raise


def _cloud_pointwise_verdict(client: Any, judge_model: str, item: dict, reason_lang: str) -> dict:
    """Pointwise 1-10 verdict via the cloud API (deprecation routing included)."""
    messages = build_pointwise_messages(item["prompt"], item["reference"], item["ans_a"], reason_lang)
    resp, active_model, route_note = _call_judge_with_fallback(client, judge_model, messages)
    prompt_tokens, completion_tokens, total_tokens = _usage_tokens(resp)
    parsed = parse_pointwise_content(_response_content(resp).strip())
    return {
        "judge_model": active_model,
        "judge_kind": "cloud",
        "route_note": route_note or "",
        **parsed,
        "judge_prompt_tokens": prompt_tokens,
        "judge_completion_tokens": completion_tokens,
        "judge_total_tokens": total_tokens,
    }


def _anthropic_pointwise_verdict(api_key: str, judge_model: str, item: dict, reason_lang: str) -> dict:
    """Pointwise 1-10 verdict via Anthropic's OpenAI-compatible endpoint (Claude judge).

    Anthropic twin of :func:`_cloud_pointwise_verdict` (2026-12-21 Anthropic task):
    same pointwise contract, but the client targets ``ANTHROPIC_BASE_URL`` with the
    ``ANTHROPIC_API_KEY`` credential ONLY (the OpenAI key is never sent — provider
    isolation) and the call goes through ``core.judge.call_judge_model`` — no OpenAI
    deprecation routing and no OpenAI 404 fallback chain for a Claude judge.
    """
    client = OpenAI(
        base_url=ANTHROPIC_BASE_URL,
        api_key=(api_key or os.getenv("ANTHROPIC_API_KEY", "")).strip(),
        timeout=CLOUD_CLIENT_TIMEOUT,
        max_retries=CLOUD_CLIENT_MAX_RETRIES,
    )
    messages = build_pointwise_messages(item["prompt"], item["reference"], item["ans_a"], reason_lang)
    resp, active_model, route_note = call_judge_model(client, judge_model, messages)
    prompt_tokens, completion_tokens, total_tokens = _usage_tokens(resp)
    parsed = parse_pointwise_content(_response_content(resp).strip())
    return {
        "judge_model": active_model,
        "judge_kind": "cloud",
        "judge_base_url": ANTHROPIC_BASE_URL,
        "route_note": route_note or "",
        **parsed,
        "judge_prompt_tokens": prompt_tokens,
        "judge_completion_tokens": completion_tokens,
        "judge_total_tokens": total_tokens,
    }


def _local_pointwise_verdict(cfg: JudgeConfig, item: dict) -> dict:
    """Pointwise 1-10 verdict via a local OpenAI-compatible endpoint."""
    clean_url = (cfg.base_url or "").strip().rstrip("/")
    if not clean_url:
        raise ValueError("Local judge Base URL is empty.")
    if not clean_url.endswith("/v1"):
        clean_url = f"{clean_url}/v1"
    # .env key resolution (2026-12-21 .env-key task): JudgeConfig.api_key (the UI
    # picker pre-resolves it) -> family env var (UNSLOTH_API_KEY/UNSLOTH_TOKEN,
    # OLLAMA_API_KEY, LM_STUDIO_API_KEY) -> "not-needed".
    client = OpenAI(
        base_url=clean_url,
        api_key=resolve_local_api_key(clean_url, explicit=cfg.api_key),
        timeout=cfg.timeout,
        max_retries=0,
    )
    messages = build_pointwise_messages(item["prompt"], item["reference"], item["ans_a"], cfg.lang)
    resp = _openai_chat_compat(client, cfg.model, messages)
    prompt_tokens, completion_tokens, total_tokens = _usage_tokens(resp)
    parsed = parse_pointwise_content(_response_content(resp).strip())
    return {
        "judge_model": cfg.model,
        "judge_kind": "local",
        "judge_base_url": clean_url,
        "route_note": "",
        **parsed,
        "judge_prompt_tokens": prompt_tokens,
        "judge_completion_tokens": completion_tokens,
        "judge_total_tokens": total_tokens,
    }


# Local batch judging (llama.cpp GGUF / transformers) — Arena pattern ports -----------
def _prepare_local_batch(
    cfg: JudgeConfig,
    kind: str,
    work: list[dict],
) -> tuple[str, list[dict], list[tuple[dict, bool]]]:
    """Build the single-system-prompt batch payload for local judging.

    Returns ``(system_prompt, items, metas)`` where ``items`` are
    ``{"id", "prompt": <user content>}`` for ``run_gguf_batch``/``run_hf_batch``
    and ``metas`` carries ``(work_item, b_is_first)`` for verdict parsing.
    Position swaps use the same deterministic CRC32 seeds as the API paths.
    """
    system_prompt = (
        build_judge_system_prompt(cfg.lang)
        if kind == KIND_PAIRWISE
        else build_pointwise_system_prompt(cfg.lang)
    )
    identity = _judge_identity(cfg)
    items: list[dict] = []
    metas: list[tuple[dict, bool]] = []
    for w in work:
        seed = pair_seed(w["id"], identity)
        if kind == KIND_PAIRWISE:
            messages, b_first = build_pair_messages(
                w["prompt"], w["reference"], w["ans_a"], w["ans_b"], seed, cfg.lang
            )
        else:
            messages = build_pointwise_messages(w["prompt"], w["reference"], w["ans_a"], cfg.lang)
            b_first = False
        items.append({"id": str(w["id"]), "prompt": messages[1]["content"]})
        metas.append((w, b_first))
    return system_prompt, items, metas


def _collect_local_batch(
    raw: list[dict] | None,
    metas: list[tuple[dict, bool]],
    kind: str,
    *,
    judge_model_label: str,
    label_a: str,
    label_b: str,
) -> tuple[list[dict], list[str]]:
    """Map batch rows back to verdicts by **id** (never positionally)."""
    out_by_id = {str(r.get("id")): r for r in (raw or []) if isinstance(r, dict)}
    results: list[dict] = []
    failed: list[str] = []
    for w, b_first in metas:
        tid = str(w["id"])
        r = out_by_id.get(tid)
        if r is None:
            msg = f"{tid}: judge model returned no result"
            results.append({"id": tid, "verdict": None, "error": msg})
            failed.append(msg)
            continue
        if str(r.get("error") or "").strip():
            msg = f"{tid}: {r['error']}"
            results.append({"id": tid, "verdict": None, "error": msg})
            failed.append(msg)
            continue
        try:
            answer = str(r.get("answer") or "")
            if kind == KIND_PAIRWISE:
                verdict = judge_verdict_from_content(
                    answer, b_first, f"Model A ({label_a})", f"Model B ({label_b})"
                )
            else:
                verdict = parse_pointwise_content(answer)
        except Exception as exc:
            msg = f"{tid}: {type(exc).__name__}: {str(exc)[:120]}"
            results.append({"id": tid, "verdict": None, "error": msg})
            failed.append(msg)
            continue
        verdict["judge_kind"] = "local"
        verdict["judge_model"] = judge_model_label
        results.append({"id": tid, "verdict": verdict, "error": ""})
    return results, failed


def _local_gguf_judge(
    cfg: JudgeConfig,
    kind: str,
    work: list[dict],
    *,
    label_a: str,
    label_b: str,
    judge_model_label: str,
    stop_check: Callable[[], bool],
    progress_cb: Callable[[float, str], None] | None,
) -> tuple[list[dict], list[str]]:
    """Judge every item with ONE local GGUF model load (llama.cpp)."""
    system_prompt, items, metas = _prepare_local_batch(cfg, kind, work)
    raw = run_gguf_batch(
        gguf_path=cfg.model,
        server_bin=cfg.server_bin,
        items=items,
        system_prompt=system_prompt,
        temperature=0.0,
        max_tokens=LOCAL_JUDGE_MAX_TOKENS,
        enable_thinking=False,
        context_size=LOCAL_JUDGE_CONTEXT_SIZE,
        progress_cb=_wrap_batch_progress(progress_cb),
        should_stop=stop_check,
    )
    _require_full_batch(raw, items, "local GGUF judge")
    return _collect_local_batch(
        raw, metas, kind,
        judge_model_label=judge_model_label, label_a=label_a, label_b=label_b,
    )


def _local_hf_judge(
    cfg: JudgeConfig,
    kind: str,
    work: list[dict],
    *,
    label_a: str,
    label_b: str,
    judge_model_label: str,
    stop_check: Callable[[], bool],
    progress_cb: Callable[[float, str], None] | None,
) -> tuple[list[dict], list[str]]:
    """Judge every item with ONE local transformers model load (HF safetensors)."""
    system_prompt, items, metas = _prepare_local_batch(cfg, kind, work)
    raw = run_hf_batch(
        model_id_or_path=cfg.model,
        items=items,
        system_prompt=system_prompt,
        temperature=0.0,
        max_tokens=LOCAL_JUDGE_MAX_TOKENS,
        enable_thinking=False,
        progress_cb=_wrap_batch_progress(progress_cb),
        should_stop=stop_check,
    )
    _require_full_batch(raw, items, "local transformers judge")
    return _collect_local_batch(
        raw, metas, kind,
        judge_model_label=judge_model_label, label_a=label_a, label_b=label_b,
    )


def _require_full_batch(raw: list[dict] | None, items: list[dict], what: str) -> None:
    """A batch returning FEWER rows than the work IS a stop signal (P0#3).

    ``core.runner`` batch functions ``break`` out of their loop when
    ``should_stop`` fires, so a short result means the run was interrupted —
    same detection as ``core.eval_runner``. Must be checked on the RAW batch
    output BEFORE ``_collect_local_batch`` pads missing ids with error rows
    (otherwise the abort would silently degrade into per-row errors).
    """
    rows = list(raw or [])
    if len(rows) < len(items):
        raise _JudgeStopped(
            f"{what} batch aborted early ({len(rows)}/{len(items)} rows) — "
            "a short batch is treated as a stop signal (P0#3)"
        )


def _wrap_batch_progress(
    progress_cb: Callable[[float, str], None] | None,
) -> Callable[[float, float, str], None] | None:
    """Adapt the runner's ``(index, total, message)`` to the orchestrator's ``(fraction, message)``."""
    if progress_cb is None:
        return None

    def _cb(index: float, total: float, msg: str) -> None:
        progress_cb(float(index) / max(float(total), 1.0), msg)

    return _cb


# --- VRAM hygiene (convention #5) ----------------------------------------------------
def _vram_hygiene(cfg: JudgeConfig, tools_dir: Path, *, full: bool) -> None:
    """VRAM hygiene on every judge exit path (convention #5).

    ``full=True`` (stopped / cancelled / error paths): purge orphan llama-server
    processes + free VRAM + unload the served model when the judge runs on a
    local API endpoint (``unload_local_api_model``). Completion paths give the
    same treatment to server-backed local sources (the judge model was loaded
    for judging); cloud judging only frees VRAM. Every step is best-effort: a
    hygiene failure is logged, never raised (the judge result must survive).
    """
    try:
        if full or cfg.source != JUDGE_SOURCE_CLOUD:
            purge_orphan_server_procs(tools_dir)
    except Exception:
        logger.warning("VRAM hygiene: purge_orphan_server_procs failed", exc_info=True)
    try:
        free_vram()
    except Exception:
        logger.warning("VRAM hygiene: free_vram failed", exc_info=True)
    if full and cfg.source == JUDGE_SOURCE_LOCAL and (cfg.base_url or "").strip() and (cfg.model or "").strip():
        try:
            unload_local_api_model(
                cfg.base_url, cfg.model,
                api_key=resolve_local_api_key(cfg.base_url, explicit=cfg.api_key),
            )
        except Exception:
            logger.warning("VRAM hygiene: unload_local_api_model failed", exc_info=True)


# --- Validation ------------------------------------------------------------------------
def _validate_judge_config(cfg: JudgeConfig, mode: str) -> None:
    """Fail fast (BEFORE any artifact is read or written) on an unusable judge setup."""
    if not isinstance(cfg, JudgeConfig):
        raise TypeError(f"judge must be a JudgeConfig, got {type(cfg).__name__}")
    if mode not in VALID_MODES:
        raise ValueError(f"mode must be one of {VALID_MODES}, got {mode!r}")
    if cfg.source not in JUDGE_SOURCES:
        raise ValueError(f"judge.source must be one of {JUDGE_SOURCES}, got {cfg.source!r}")
    if cfg.source == JUDGE_SOURCE_CLOUD:
        # Anthropic (2026-12-21): a cloud config targeting the Anthropic family
        # (base_url=ANTHROPIC_BASE_URL) validates against ANTHROPIC_API_KEY — the
        # OPENAI_API_KEY chain is never the credential there (provider isolation).
        anthropic = local_api_key_family(cfg.base_url or "") == "anthropic"
        key_env = "ANTHROPIC_API_KEY" if anthropic else "OPENAI_API_KEY"
        key = (cfg.api_key or os.getenv(key_env, "")).strip()
        if not key:
            raise ValueError(f"cloud judge requires an API key (JudgeConfig.api_key or {key_env})")
        if not (cfg.model or "").strip():
            try:
                default_model = get_default_judge_model()
            except Exception:
                default_model = ""
            if not default_model:
                raise ValueError(
                    "cloud judge: no judge model configured (JudgeConfig.model or the "
                    "default_seed_judge in assets/judge_data.json)"
                )
    elif cfg.source == JUDGE_SOURCE_LOCAL:
        if not (cfg.base_url or "").strip():
            raise ValueError("local endpoint judge requires a base_url")
        if not (cfg.model or "").strip():
            raise ValueError("local endpoint judge requires a model")
    elif cfg.source == JUDGE_SOURCE_LOCAL_GGUF:
        if not (cfg.model or "").strip():
            raise ValueError("local GGUF judge requires a GGUF file path (JudgeConfig.model)")
        if not Path(cfg.model).is_file():
            raise ValueError(f"local GGUF judge: GGUF file not found: {cfg.model}")
        if cfg.server_bin is None or not Path(cfg.server_bin).is_file():
            raise ValueError("local GGUF judge requires an existing llama-server binary (JudgeConfig.server_bin)")
    elif cfg.source == JUDGE_SOURCE_LOCAL_HF:
        if not (cfg.model or "").strip():
            raise ValueError("local transformers judge requires a model id/path (JudgeConfig.model)")


# --- Artifact helpers -------------------------------------------------------------------
def _artifact_rows(run_dir: Path, name: str) -> list[dict] | None:
    """Read one artifact as list-of-dicts via ``core.eval_runs.read_run_artifact``.

    Defensive (P0#1): ``None`` on missing/empty/corrupt files — callers decide
    whether that is fatal (judge preconditions) or degradable (nlp/judge rows).
    Legacy v1 columns are aliased to ``model_a_*``/``model_b_*`` on read.
    """
    df = read_run_artifact(run_dir, name, engine="polars")
    if df is None:
        return None
    try:
        return df.to_dicts() if isinstance(df, pl.DataFrame) else df.to_dict("records")
    except Exception:
        logger.warning("Could not convert artifact %s to rows", name, exc_info=True)
        return None


def _model_label(meta: dict, role: str) -> str:
    entry = meta.get(role) or {}
    fallback = "Model A" if role == "model_a" else "Model B"
    return str(entry.get("label") or entry.get("short_name") or fallback)


def _artifacts_with_judge(artifacts: Any, mode: str) -> list[str]:
    """Persisted artifact list for the meta refresh (judge.jsonl guaranteed present).

    An empty/missing declaration (legacy v1 metas never declare artifacts)
    falls back to Step 4's canonical list for the mode.
    """
    arts = [str(a) for a in (artifacts or []) if isinstance(a, str)] if isinstance(artifacts, (list, tuple)) else []
    if not arts:
        arts = [ARTIFACT_SUITE, ARTIFACT_MODEL_A]
        if mode == MODE_AB:
            arts.append(ARTIFACT_MODEL_B)
        arts += [ARTIFACT_NLP, ARTIFACT_JUDGE]
    if ARTIFACT_JUDGE not in arts:
        arts.append(ARTIFACT_JUDGE)
    return arts


# Canonical judge.jsonl column order (single mode drops the two B-side columns).
_JUDGE_ROW_KEYS = (
    "id",
    "test_type",
    "category",
    "score_model_a",
    "score_model_b",
    "winner",
    "reason",
    "rule_pass_model_a",
    "rule_pass_model_b",
    "judge_model",
    "judge_kind",
    "judge_source",
    "judge_base_url",
    "judge_gguf",
    "route_note",
    "judge_prompt_tokens",
    "judge_completion_tokens",
    "judge_total_tokens",
)
_B_SIDE_KEYS = ("score_model_b", "rule_pass_model_b")


def _canonical_row(row: dict, mode: str) -> dict:
    """Project a judge row onto the canonical v2 column set (stable order).

    Single mode drops the B-side judge columns entirely (schema invariant) —
    including when a legacy v1 row carried them (aliased on read).
    """
    skip = set(_B_SIDE_KEYS) if mode == MODE_SINGLE else set()
    out = {k: row.get(k) for k in _JUDGE_ROW_KEYS if k not in skip}
    for k, v in row.items():  # forward-compatible extras (unknown keys preserved)
        if k not in out and k not in skip:
            out[k] = v
    return out


def _cleared_judge_fields(*, source: str = "", mode: str = MODE_AB) -> dict:
    """Reset every judge verdict field (a failed re-judge must not keep stale verdicts)."""
    fields: dict[str, Any] = {
        "score_model_a": None,
        "winner": None,
        "reason": "",
        "judge_model": "",
        "judge_kind": "",
        "judge_source": source,
        "judge_base_url": "",
        "judge_gguf": "",
        "route_note": "",
        "judge_prompt_tokens": 0,
        "judge_completion_tokens": 0,
        "judge_total_tokens": 0,
    }
    if mode == MODE_AB:
        fields["score_model_b"] = None
    return fields


def _gguf_label(cfg: JudgeConfig) -> str:
    """Per-row GGUF provenance (Arena convention: the GGUF *file name*)."""
    return Path(cfg.model).name if cfg.source == JUDGE_SOURCE_LOCAL_GGUF else ""


def _verdict_row_fields(verdict: dict, kind: str, cfg: JudgeConfig, judge_model_label: str) -> dict:
    """Map a backend verdict dict onto the canonical judge-row fields."""
    if kind == KIND_PAIRWISE:
        fields: dict[str, Any] = {
            "score_model_a": verdict.get("score_base"),
            "score_model_b": verdict.get("score_gguf"),
            "winner": verdict.get("winner"),
        }
    else:
        fields = {"score_model_a": verdict.get("score"), "winner": None}
    fields.update({
        "reason": str(verdict.get("reason") or ""),
        "judge_model": str(verdict.get("judge_model") or judge_model_label),
        "judge_kind": str(verdict.get("judge_kind") or ("cloud" if cfg.source == JUDGE_SOURCE_CLOUD else "local")),
        "judge_source": cfg.source,
        "judge_base_url": str(verdict.get("judge_base_url") or ""),
        "judge_gguf": _gguf_label(cfg),
        "route_note": str(verdict.get("route_note") or ""),
        "judge_prompt_tokens": int(verdict.get("judge_prompt_tokens") or 0),
        "judge_completion_tokens": int(verdict.get("judge_completion_tokens") or 0),
        "judge_total_tokens": int(verdict.get("judge_total_tokens") or 0),
    })
    return fields


def _base_judge_rows(
    suite_items: list[dict],
    res_a_map: dict[str, dict],
    res_b_map: dict[str, dict],
    existing_rows: list[dict] | None,
    mode: str,
) -> dict[str, dict]:
    """Per-id base rows for the judge output (Step-4 pre-filled rows win).

    Starts from the existing ``judge.jsonl`` row for each suite id (preserving
    ``rule_pass_*`` verdicts and any metadata), fills missing identity/rule
    columns from the suite + model results, and — in ``ab`` mode — keeps the
    B-side rule column. Rows for suite ids absent from ``judge.jsonl`` are
    built fresh (``check_programmatic_rule``, same as Step 4).
    """
    existing = {str(r.get("id")): r for r in (existing_rows or []) if isinstance(r, dict)}
    rows: dict[str, dict] = {}
    for item in suite_items:
        tid = str(item.get("id"))
        row = dict(existing.get(tid) or {})
        row["id"] = tid
        row["test_type"] = item.get("test_type", row.get("test_type", "unknown"))
        row["category"] = item.get("category", row.get("category", "general"))
        rule = item.get("rule")
        a_ans = str((res_a_map.get(tid) or {}).get("answer") or "")
        if row.get("rule_pass_model_a") is None:
            row["rule_pass_model_a"] = check_programmatic_rule(rule, a_ans)
        if mode == MODE_AB:
            b_ans = str((res_b_map.get(tid) or {}).get("answer") or "")
            if row.get("rule_pass_model_b") is None:
                row["rule_pass_model_b"] = check_programmatic_rule(rule, b_ans)
        rows[tid] = row
    return rows


def _build_work(
    suite_items: list[dict],
    res_a_map: dict[str, dict],
    res_b_map: dict[str, dict],
    base_rows: dict[str, dict],
    mode: str,
) -> tuple[list[dict], list[str]]:
    """Judge work list + ids skipped for missing model results (no judge call)."""
    work: list[dict] = []
    skipped: list[str] = []
    for item in suite_items:
        tid = str(item.get("id"))
        ra = res_a_map.get(tid)
        rb = res_b_map.get(tid) if mode == MODE_AB else None
        if ra is None or (mode == MODE_AB and rb is None):
            missing = [
                name
                for name, ok in (("model_a.jsonl", ra is not None), ("model_b.jsonl", rb is not None))
                if not ok
            ]
            base_rows[tid].update(_cleared_judge_fields(mode=mode))
            base_rows[tid]["reason"] = f"no model result for this id (missing from {', '.join(missing)})"
            skipped.append(tid)
            continue
        work.append({
            "id": tid,
            "prompt": str(item.get("prompt") or ""),
            "reference": str(item.get("reference") or ""),
            "ans_a": str((ra or {}).get("answer") or ""),
            "ans_b": str((rb or {}).get("answer") or "") if mode == MODE_AB else "",
        })
    return work, skipped


# --- Per-source judge loops --------------------------------------------------------------
def _missing_cloud_api_key_text(key_env: str, *, lang: str = "tr") -> str:
    """Localized TR/EN copy for a missing cloud-judge credential (Phase-3, 2026-12-22).

    Shown BEFORE the OpenAI client is ever constructed — an empty key would
    otherwise surface as an opaque SDK error deep inside the first judge call.
    """
    if str(lang or "tr").strip().lower().startswith("tr"):
        return (
            f"☁️ Cloud judge için API anahtarı eksik — {key_env} tanımlı değil. "
            "Sol Menü → Engine & Credentials bölümünden ekleyin veya .env dosyasına "
            f"{key_env}=... olarak yazın."
        )
    return (
        f"☁️ Missing API key for the cloud judge — {key_env} is not set. "
        "Add it under Sidebar → Engine & Credentials, or put "
        f"{key_env}=... in your .env file."
    )


def _cloud_judge_loop(
    cfg: JudgeConfig,
    kind: str,
    work: list[dict],
    judge_model: str,
    *,
    label_a: str,
    label_b: str,
    stop_check: Callable[[], bool],
    progress_cb: Callable[[float, str], None] | None,
) -> tuple[dict[str, dict], dict[str, str], list[str]]:
    """Cloud judging loop: per-item stop gate, per-item error capture (P0#3).

    Anthropic (2026-12-21 Anthropic task): when ``cfg.base_url`` identifies the
    Anthropic cloud family — the Eval Lab judge panel maps the shared picker's
    ``cloud_provider="anthropic"`` onto ``JudgeConfig(source=cloud, base_url=
    ANTHROPIC_BASE_URL, ...)`` — the SAME loop judges through Anthropic's
    OpenAI-compatible endpoint: pairwise via ``evaluate_single_pair_anthropic``,
    pointwise via :func:`_anthropic_pointwise_verdict`, with the ``ANTHROPIC_API_KEY``
    credential ONLY (the OpenAI key / deprecation routing / 404 fallback chain are
    never involved).
    """
    anthropic = local_api_key_family(cfg.base_url or "") == "anthropic"
    key_env = "ANTHROPIC_API_KEY" if anthropic else "OPENAI_API_KEY"
    key = (cfg.api_key or os.getenv(key_env, "")).strip()
    if not key:
        # Phase-3 hardening (2026-12-22): pre-validate the credential BEFORE
        # constructing OpenAI(...) (or handing the key to the Anthropic helpers)
        # and fail with a localized TR/EN activation hint instead of an opaque
        # SDK error on the first judge call. _validate_judge_config already
        # guards the normal flow; this is the defense-in-depth for direct
        # callers of the loop (tests, future panels).
        raise ValueError(_missing_cloud_api_key_text(key_env, lang=str(getattr(cfg, "lang", "") or "tr")))
    if not anthropic:
        client = OpenAI(api_key=key, timeout=CLOUD_CLIENT_TIMEOUT, max_retries=CLOUD_CLIENT_MAX_RETRIES)
    verdicts: dict[str, dict] = {}
    errors: dict[str, str] = {}
    route_notes: list[str] = []
    total = len(work)
    for idx, w in enumerate(work, start=1):
        if stop_check():
            raise _JudgeStopped(f"stop requested before item {w['id']}")
        seed = pair_seed(w["id"], _judge_identity(cfg))
        try:
            if anthropic:
                if kind == KIND_PAIRWISE:
                    verdict = evaluate_single_pair_anthropic(
                        api_key=key,
                        judge_model=judge_model,
                        prompt=w["prompt"],
                        reference=w["reference"],
                        ans_model_a=w["ans_a"],
                        ans_model_b=w["ans_b"],
                        seed=seed,
                        label_a=label_a,
                        label_b=label_b,
                        reason_lang=cfg.lang,
                    )
                else:
                    verdict = _anthropic_pointwise_verdict(key, judge_model, w, cfg.lang)
            elif kind == KIND_PAIRWISE:
                verdict = evaluate_single_pair(
                    client=client,
                    judge_model=judge_model,
                    prompt=w["prompt"],
                    reference=w["reference"],
                    ans_model_a=w["ans_a"],
                    ans_model_b=w["ans_b"],
                    seed=seed,
                    label_a=label_a,
                    label_b=label_b,
                    reason_lang=cfg.lang,
                )
            else:
                verdict = _cloud_pointwise_verdict(client, judge_model, w, cfg.lang)
            verdicts[str(w["id"])] = verdict
            note = str(verdict.get("route_note") or "").strip()
            if note:
                route_notes.append(note)
        except DownloadCancelled:
            raise  # user-level cancellation aborts the whole judge phase (P0#3)
        except Exception as exc:
            # Per-item judge failures are stamped, never fatal (legacy pattern):
            # the row keeps score=None + reason and can be re-judged later.
            errors[str(w["id"])] = f"judge error: {type(exc).__name__}: {exc}"
            logger.warning("Cloud judge failed for item %s: %s", w["id"], exc)
        if progress_cb is not None:
            progress_cb(idx / max(total, 1), f"[{judge_model}] {idx}/{total} judged")
    if stop_check():
        raise _JudgeStopped("stop requested after the judging loop")
    return verdicts, errors, route_notes


def _local_endpoint_judge_loop(
    cfg: JudgeConfig,
    kind: str,
    work: list[dict],
    *,
    label_a: str,
    label_b: str,
    stop_check: Callable[[], bool],
    progress_cb: Callable[[float, str], None] | None,
) -> tuple[dict[str, dict], dict[str, str]]:
    """Local endpoint (Ollama / LM Studio / vLLM / custom) judging loop."""
    verdicts: dict[str, dict] = {}
    errors: dict[str, str] = {}
    total = len(work)
    for idx, w in enumerate(work, start=1):
        if stop_check():
            raise _JudgeStopped(f"stop requested before item {w['id']}")
        seed = pair_seed(w["id"], _judge_identity(cfg))
        try:
            if kind == KIND_PAIRWISE:
                verdict = evaluate_single_pair_local(
                    base_url=cfg.base_url,
                    local_model=cfg.model,
                    prompt=w["prompt"],
                    reference=w["reference"],
                    ans_model_a=w["ans_a"],
                    ans_model_b=w["ans_b"],
                    seed=seed,
                    label_a=label_a,
                    label_b=label_b,
                    reason_lang=cfg.lang,
                    timeout=cfg.timeout,
                    # .env key forwarding (2026-12-21 .env-key task): the picker-resolved
                    # JudgeConfig.api_key, else the family env var, else "not-needed".
                    api_key=resolve_local_api_key(cfg.base_url, explicit=cfg.api_key),
                )
            else:
                verdict = _local_pointwise_verdict(cfg, w)
            verdicts[str(w["id"])] = verdict
        except DownloadCancelled:
            raise  # user-level cancellation aborts the whole judge phase (P0#3)
        except Exception as exc:
            # Per-item judge failures are stamped, never fatal (legacy pattern).
            errors[str(w["id"])] = f"judge error: {type(exc).__name__}: {exc}"
            logger.warning("Local endpoint judge failed for item %s: %s", w["id"], exc)
        if progress_cb is not None:
            progress_cb(idx / max(total, 1), f"[{cfg.model}] {idx}/{total} judged")
    if stop_check():
        raise _JudgeStopped("stop requested after the judging loop")
    return verdicts, errors


# --- Summary / meta refresh -----------------------------------------------------------------
def _mean_or_none(values: list[Any], digits: int = MEAN_ROUND_DIGITS) -> float | None:
    vals = [float(v) for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]
    return round(sum(vals) / len(vals), digits) if vals else None


def _refresh_summary_with_judge(
    mode: str,
    results_a: list[dict],
    results_b: list[dict] | None,
    nlp_rows: list[dict] | None,
    judge_rows: list[dict],
) -> dict:
    """Recompute ``summary_metrics`` from the JUDGED rows (Step-5 fill-in).

    Delegates the Step-4 math (means, Rule Pass %, error counts, ROUGE diffs) to
    ``core.eval_runner.compute_summary_metrics`` — which leaves ``judge_score_mean``
    / ``judge_score_diff`` ``None`` — then fills the judge-derived values:
    ``judge_score_mean`` per side and, for ``ab``, ``judge_score_diff`` plus
    ``judge_bootstrap_ci_95`` (95% paired bootstrap CI of the per-item judge
    score difference B-A, fixed seed -> deterministic across re-judges).
    """
    summary = compute_summary_metrics(mode, results_a, results_b, nlp_rows, judge_rows)
    scores_a = [r.get("score_model_a") for r in judge_rows]
    summary["model_a"]["judge_score_mean"] = _mean_or_none(scores_a)
    if mode != MODE_AB or summary.get("ab") is None:
        return summary
    scores_b = [r.get("score_model_b") for r in judge_rows]
    summary["model_b"]["judge_score_mean"] = _mean_or_none(scores_b)
    mean_a = summary["model_a"]["judge_score_mean"]
    mean_b = summary["model_b"]["judge_score_mean"]
    if mean_a is not None and mean_b is not None:
        summary["ab"]["judge_score_diff"] = round(mean_b - mean_a, MEAN_ROUND_DIGITS)
    pairs = [
        (float(r["score_model_a"]), float(r["score_model_b"]))
        for r in judge_rows
        if isinstance(r.get("score_model_a"), (int, float))
        and isinstance(r.get("score_model_b"), (int, float))
        and not isinstance(r.get("score_model_a"), bool)
        and not isinstance(r.get("score_model_b"), bool)
    ]
    ci = (
        bootstrap_diff_ci(
            [a for a, _ in pairs], [b for _, b in pairs],
            confidence=0.95, n_boot=2000, seed=BOOTSTRAP_SEED,
        )
        if len(pairs) >= 2
        else None
    )
    summary["ab"]["judge_bootstrap_ci_95"] = (
        [round(ci[0], MEAN_ROUND_DIGITS), round(ci[1], MEAN_ROUND_DIGITS)] if ci else None
    )
    return summary


def _build_judge_info(
    cfg: JudgeConfig,
    kind: str,
    judge_model_label: str,
    route_notes: list[str],
    judge_rows: list[dict],
    judged_count: int,
    error_count: int,
) -> dict:
    """meta.json ``judge`` block for the refresh (schema v2 + ``source`` extra)."""
    return {
        "enabled": True,
        "kind": kind,
        "model": judge_model_label,
        "lang": cfg.lang,
        "route_note": route_notes[0] if route_notes else "",
        "prompt_tokens": sum(int(r.get("judge_prompt_tokens") or 0) for r in judge_rows),
        "completion_tokens": sum(int(r.get("judge_completion_tokens") or 0) for r in judge_rows),
        "total_tokens": sum(int(r.get("judge_total_tokens") or 0) for r in judge_rows),
        # Extra keys are preserved by ``core.eval_runs`` normalization:
        "source": cfg.source,
        "judged_count": judged_count,
        "error_count": error_count,
    }


def _resolve_judge_model_label(cfg: JudgeConfig, verdicts: dict[str, dict]) -> str:
    """Judge model label for meta.json.

    Priority: GGUF file name (local_gguf provenance) -> the CONFIGURED judge
    model (cloud id / endpoint model / HF repo id — what was actually asked to
    judge; for local backends the verdict's self-reported ``judge_model`` is
    template boilerplate, not provenance) -> the most common ``judge_model``
    reported by the verdicts (cloud runs without an explicit model: the
    deprecation-resolved default judge).
    """
    if cfg.source == JUDGE_SOURCE_LOCAL_GGUF:
        return Path(cfg.model).name
    configured = (cfg.model or "").strip()
    if configured:
        return configured
    counts = Counter(str(v.get("judge_model") or "").strip() for v in verdicts.values())
    counts.pop("", None)
    if counts:
        return counts.most_common(1)[0][0]
    return ""


# --- Public entry point --------------------------------------------------------------------
def judge_run(
    run_dir: str | Path,
    judge: JudgeConfig,
    *,
    stop_event: Any = None,
    tools_dir: str | Path = DEFAULT_TOOLS_DIR,
    progress_cb: Callable[[float, str], None] | None = None,
) -> JudgeOutcome:
    """Judge one persisted run and refresh ``judge.jsonl`` + ``meta.json`` (Step 5).

    Parameters
    ----------
    run_dir:
        An existing run directory (``runs/eval/<run_id>/``) produced by
        :func:`core.eval_runner.run_evaluation` (or re-judged previously).
    judge:
        :class:`JudgeConfig` — source (``cloud``/``local``/``local_gguf``/
        ``local_hf``), model, credentials, reason language.
    stop_event:
        Optional ``threading.Event``; combined with the queued-Streamlit-rerun
        check by ``make_stop_check`` into the single stop predicate polled at
        every item boundary and the final persist gate (P0#3).
    tools_dir:
        llama.cpp tools directory for ``purge_orphan_server_procs``.
    progress_cb:
        ``(fraction 0..1, message)`` — the UI adapts it to ``render_progress_bar``.

    Returns
    -------
    JudgeOutcome
        ``"completed"`` (judge.jsonl + refreshed meta.json persisted, meta last),
        ``"stopped"``/``"cancelled"`` (nothing persisted, VRAM hygiene ran) or a
        re-raised runtime error (after hygiene).

    Raises
    ------
    ValueError / TypeError
        On unusable preconditions (missing/corrupt ``meta.json``, unknown mode,
        invalid judge configuration, missing suite/model artifacts) — always
        BEFORE any write.
    """
    run_dir = Path(run_dir)
    meta = load_meta(run_dir)
    if meta is None:
        raise ValueError(
            f"judge_run: cannot read meta.json for run '{run_dir}' (missing or corrupt) — nothing was written"
        )
    mode = str(meta.get("mode") or "")
    if mode not in VALID_MODES:
        raise ValueError(f"judge_run: run '{run_dir}' has an unusable mode ({mode!r}) — nothing was written")
    # build_meta (strict) requires non-empty model labels on the refresh — fail
    # before ANY write so judge.jsonl can never diverge from meta.json.
    if not str((meta.get("model_a") or {}).get("label") or "").strip():
        raise ValueError(f"judge_run: meta.json model_a has no label — cannot refresh meta.json (run '{run_dir}')")
    if mode == MODE_AB and not str((meta.get("model_b") or {}).get("label") or "").strip():
        raise ValueError(f"judge_run: meta.json model_b has no label — cannot refresh meta.json (run '{run_dir}')")

    kind = KIND_PAIRWISE if mode == MODE_AB else KIND_POINTWISE
    _validate_judge_config(judge, mode)

    stop_check = make_stop_check(stop_event)
    tools_dir = Path(tools_dir)
    label_a = _model_label(meta, "model_a")
    label_b = _model_label(meta, "model_b") if mode == MODE_AB else ""
    run_id = str(meta.get("run_id") or run_dir.name)

    try:
        # --- Preconditions: read every required artifact (defensive readers) -----
        suite_items = _artifact_rows(run_dir, ARTIFACT_SUITE)
        if not suite_items:
            raise ValueError(f"judge_run: suite.jsonl missing or unreadable for run '{run_dir}' — nothing was written")
        res_a = _artifact_rows(run_dir, ARTIFACT_MODEL_A)
        if not res_a:
            raise ValueError(f"judge_run: model_a.jsonl missing or unreadable for run '{run_dir}' — nothing was written")
        res_b: list[dict] | None = None
        if mode == MODE_AB:
            res_b = _artifact_rows(run_dir, ARTIFACT_MODEL_B)
            if not res_b:
                raise ValueError(f"judge_run: model_b.jsonl missing or unreadable for run '{run_dir}' — nothing was written")
        nlp_rows = _artifact_rows(run_dir, ARTIFACT_NLP)  # optional (summary input)
        existing_judge = _artifact_rows(run_dir, ARTIFACT_JUDGE)  # optional (rule columns)

        res_a_map = {str(r.get("id")): r for r in res_a if isinstance(r, dict)}
        res_b_map = {str(r.get("id")): r for r in (res_b or []) if isinstance(r, dict)}
        base_rows = _base_judge_rows(suite_items, res_a_map, res_b_map, existing_judge, mode)
        work, _skipped = _build_work(suite_items, res_a_map, res_b_map, base_rows, mode)

        # --- Stop gate before any backend call (P0#3) ----------------------------
        if stop_check():
            raise _JudgeStopped("stop requested before judging started")

        verdicts: dict[str, dict] = {}
        errors: dict[str, str] = {}
        route_notes: list[str] = []
        notes: list[str] = []
        judge_model_label = (judge.model or "").strip()

        if work:
            if judge.source == JUDGE_SOURCE_CLOUD:
                cloud_model = (judge.model or "").strip() or get_default_judge_model()
                verdicts, errors, route_notes = _cloud_judge_loop(
                    judge, kind, work, cloud_model,
                    label_a=label_a, label_b=label_b,
                    stop_check=stop_check, progress_cb=progress_cb,
                )
            elif judge.source == JUDGE_SOURCE_LOCAL:
                verdicts, errors = _local_endpoint_judge_loop(
                    judge, kind, work,
                    label_a=label_a, label_b=label_b,
                    stop_check=stop_check, progress_cb=progress_cb,
                )
            else:
                batch_fn = _local_gguf_judge if judge.source == JUDGE_SOURCE_LOCAL_GGUF else _local_hf_judge
                judge_model_label = _resolve_judge_model_label(judge, {})
                batch_results, failed = batch_fn(
                    judge, kind, work,
                    label_a=label_a, label_b=label_b,
                    judge_model_label=judge_model_label,
                    stop_check=stop_check, progress_cb=progress_cb,
                )
                # A short batch result IS a stop signal (the runners break their
                # loop on should_stop) — same detection as core.eval_runner.
                if len(batch_results) < len(work):
                    raise _JudgeStopped(
                        f"judge batch aborted early ({len(batch_results)}/{len(work)} rows)"
                    )
                for br in batch_results:
                    tid = str(br.get("id"))
                    if br.get("verdict") is not None:
                        verdicts[tid] = br["verdict"]
                    elif str(br.get("error") or "").strip():
                        errors[tid] = str(br["error"])
                notes.extend(failed)

        # Final stop gate: even if everything above finished, a stop pressed
        # mid-metrics must still prevent the persist (P0#3).
        if stop_check():
            raise _JudgeStopped("stop requested after the judging phase")

        judge_model_label = _resolve_judge_model_label(judge, verdicts) or judge_model_label

        # --- Assemble rows (suite order; per-row failures stamped, never fatal) ---
        final_rows: list[dict] = []
        judged_count = 0
        error_count = 0
        for item in suite_items:
            tid = str(item.get("id"))
            row = dict(base_rows[tid])
            verdict = verdicts.get(tid)
            if verdict is not None:
                row.update(_verdict_row_fields(verdict, kind, judge, judge_model_label))
                judged_count += 1
            else:
                # The skip stamp written by ``_build_work`` ("no model result
                # for this id (missing from model_b.jsonl)") must survive the
                # verdict-field clear below — capture it BEFORE updating.
                stamped = str(row.get("reason") or "")
                row.update(_cleared_judge_fields(
                    source=judge.source if tid in errors else "", mode=mode
                ))
                row["reason"] = errors.get(tid) or stamped or NOT_JUDGED_REASON
                error_count += 1
            final_rows.append(_canonical_row(row, mode))

        # --- Persist: judge.jsonl atomically FIRST, meta.json refresh LAST ---------
        write_jsonl(final_rows, run_dir / ARTIFACT_JUDGE)
        summary = _refresh_summary_with_judge(mode, res_a, res_b, nlp_rows, final_rows)
        judge_info = _build_judge_info(
            judge, kind, judge_model_label, route_notes, final_rows, judged_count, error_count
        )
        meta_new = build_meta(
            mode,
            meta.get("model_a"),
            meta.get("model_b") if mode == MODE_AB else None,
            suite_info=meta.get("suite"),
            summary_metrics=summary,
            judge_info=judge_info,
            run_id=run_id,
            created_at=meta.get("created_at"),
            artifacts=_artifacts_with_judge(meta.get("artifacts"), mode),
        )
        save_meta(run_dir, meta_new)

        _vram_hygiene(judge, tools_dir, full=False)
        if progress_cb is not None:
            progress_cb(1.0, f"Run {run_id}: judged {judged_count}/{len(final_rows)} questions")
        logger.info(
            "Run %s judged (%s/%s, %s): %d ok, %d errors",
            run_id, judge.source, kind, judge_model_label, judged_count, error_count,
        )
        return JudgeOutcome(
            status="completed",
            run_id=run_id,
            run_dir=run_dir,
            mode=mode,
            judge_kind=kind,
            judge_rows=final_rows,
            judge_info=judge_info,
            summary_metrics=summary,
            meta=meta_new,
            judged_count=judged_count,
            error_count=error_count,
            prompt_tokens=judge_info["prompt_tokens"],
            completion_tokens=judge_info["completion_tokens"],
            total_tokens=judge_info["total_tokens"],
            notes=notes,
        )

    except _JudgeStopped as abort:
        logger.info("Judging of %s aborted (%s): %s", run_id, "stopped", abort.reason)
        _vram_hygiene(judge, tools_dir, full=True)
        return JudgeOutcome(
            status="stopped",
            run_id=run_id,
            run_dir=None,  # nothing persisted (P0#3)
            mode=mode,
            judge_kind=kind,
            notes=[
                abort.reason,
                "Partial judge results were NOT persisted (P0#3); judge.jsonl/meta.json keep their previous state.",
            ],
        )

    except DownloadCancelled:
        logger.info("Judging of %s cancelled by user (download).", run_id)
        _vram_hygiene(judge, tools_dir, full=True)
        return JudgeOutcome(
            status="cancelled",
            run_id=run_id,
            run_dir=None,
            mode=mode,
            judge_kind=kind,
            notes=["DownloadCancelled — partial judge results were NOT persisted (P0#3)."],
        )

    except BaseException:
        # Runtime error mid-judge: identical hygiene guarantee (P0#3 + convention
        # #5), then re-raise so the caller surfaces the failure. judge.jsonl and
        # meta.json were NOT touched (writes happen only after the loops finish).
        logger.exception("Judging of %s failed; no partial results persisted.", run_id)
        _vram_hygiene(judge, tools_dir, full=True)
        raise
