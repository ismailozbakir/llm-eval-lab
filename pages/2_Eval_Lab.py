"""Eval Lab (Step 6) — the new UI shell: `pages/2_Eval_Lab.py`.

Three clean top views wired onto the Step 1–5 core modules (single source of
truth: `EVAL_LAB_REDESIGN.md`; spec: `TASK_SPEC.md`):

* **🚀 Run New Benchmark** — `single`/`ab` execution-mode toggle, the
  model-aware profiler card (Pillar 2: Tier-1 Polars taxonomy auto-profile via
  ``core.model_profiler.profile_model`` + optional Tier-2 "✨ Analyze Model
  Card with LLM" with 15K smart truncation, UI-language-aware results —
  TDK-strict Turkish for TR — cached per ``(model_id, lang)``, rendered as
  clean domain-icon bullets + capability badges), flexible dataset & sampling
  config (Pillar 3: profile-recommended HF datasets / built-in suite / custom
  upload; seeded ``sample`` vs ``full``), the pre-run suite preview (P1#5) and
  execution through ``core.eval_runner.run_evaluation`` (P0#3) with
  ``render_progress_bar`` (convention #1) + ``make_stop_check`` semantics
  (convention #2) and automatic transition to the Results view on completion.
* **📊 Evaluation Run Results** — informative run selector (``format_run_label``,
  P1#7), orphan-run detection/cleanup (P0#2) with confirmation popovers on
  Delete Selected (P1#4) AND Delete All, the unified ``core/analysis.py``
  verdict card + summary metrics + Markdown export, the Judge / Re-Judge panel
  (Arena's ``_render_judge_source_picker`` reused via import — cloud + local
  endpoint/GGUF/transformers for both ``single`` pointwise and ``ab`` pairwise),
  and question-level inspection with conditional filters (P1#8), keyword search
  + pagination (P1#6) and explicit ERROR badges (P1#9).
* **🏆 Personal Leaderboard & History** — Pillar 4 data flywheel: every
  ``runs/eval/*/meta.json`` flattened with Polars (``core.eval_runs``:
  ``collect_summaries`` / ``personal_leaderboard`` / ``quantization_history`` /
  ``regression_tracking``) without opening the large JSONL artifacts, with a
  clean empty state when no runs exist yet.

Conventions honored: no bare ``st.progress`` (render_progress_bar), stop via
``make_stop_check`` (the core runners own VRAM hygiene + partial-run cleanup,
so the UI stop buttons only set the event), top-level imports (P2#12),
``model_a``/``model_b`` naming everywhere (P2#10), graceful degradation on
missing/corrupt state (convention #8 — ``load_run_report`` never raises).
"""
from __future__ import annotations

# Native crash tracebacks (2026-12-22 audit, task 1): app.py enables
# faulthandler in ITS module body — but this page must not depend on that
# import chain succeeding for crash diagnostics. Direct page navigation /
# standalone runs get the same segfault traceback dump as the main app.
import faulthandler

faulthandler.enable()

import hashlib
import importlib.util
import json
import logging
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

# polars is imported LAZILY inside the three render helpers that build
# dataframes (cold-start task, 2026-12-23): _render_suite_preview,
# _render_summary_table and _render_leaderboard_view.
import streamlit as st

# Cold-start pass 3 (2026-12-23): the heavy runtime libraries (``openai``;
# ``polars``/``pandas`` via the eval modules) and the heavy execution/judge
# modules (``core.eval_runner`` -> rouge_score + eval_runs, ``core.eval_judge``,
# ``core.eval_report``, ``core.eval_runs``, ``core.suites`` -> polars) are NOT
# first-paint dependencies — the cold page import used to pay several seconds
# for them. They sit behind module-level ``None`` placeholders + the lazy
# resolver helpers defined right below the first-paint CSS injection; every
# consuming function resolves first and then reads the materialized global. The
# placeholders keep each name a monkeypatchable module attribute (the
# ``setattr(raising=True)`` contract used across the test suite).
OpenAI = None
ej = None
erep = None
erun = None
cs = None
NOT_JUDGED_REASON = None
GenerationConfig = None
build_model_meta = None
run_evaluation = None

# RerunException (2026-12-22 audit, task 2): a BaseException-derived
# control-flow signal — `except Exception` NEVER catches it. Both synchronous
# blocks a page reload can interrupt (the benchmark execution block and
# ``_execute_judge_job``) catch it explicitly to record the localized stopped
# flash before re-raising. Safe fallback import: the canonical module moved
# between Streamlit releases.
try:
    from streamlit.runtime.scriptrunner_utils.exceptions import RerunException
except ImportError:  # pragma: no cover — legacy Streamlit module layout
    from streamlit.runtime.scriptrunner.exceptions import RerunException  # type: ignore[import-not-found]

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from app import (
    _SIDEBAR_NAV_CSS,
    _attach_script_run_ctx,
    get_hardware_profile,
    model_selector,
    render_progress_bar,
    render_sidebar,
)

# Wide layout + expanded sidebar (2026-12-23 layout fix): app.py's
# ``st.set_page_config(...)`` runs when the ``from app import ...`` above
# imports that module — but that is a plain MODULE import, and Streamlit's
# multipage router executes ``pages/2_Eval_Lab.py`` as its OWN script. Re-using
# the main app's configuration here keeps this page pixel-identical to the
# entry script (full-width content area + sidebar open on load) instead of
# silently falling back to Streamlit's centered default layout — which is what
# squeezed the Tier-1 metric row into "Confi..." / "Evide..." labels.
# The call is GUARDED: current Streamlit accepts repeated ``set_page_config``
# calls (later calls only override the parameters they are given, so app.py's
# page title / icon survive), while older releases raised
# ``StreamlitAPIException`` when it was not the first command in the run — in
# either case app.py's configuration wins and this block stays a no-op.
try:
    st.set_page_config(
        page_title="LLM Eval Lab",
        page_icon="🧪",
        layout="wide",
        initial_sidebar_state="expanded",
    )
except st.errors.StreamlitAPIException:  # pragma: no cover — legacy Streamlit guard
    pass
# eval_judge / eval_report / eval_runs / suites / eval_runner: LAZY (see the
# ``None`` placeholders above + the resolver block after the first-paint
# injection). model_profiler / data_engine / hardware / installer / model_filter
# / runner stay eager: they are import-light (cold-start passes 1-2 keep them
# torch/pandas/polars-free — guarded by tests/test_lazy_startup.py).
from core import model_profiler as mp
from core.data_engine import WINNER_BASE, WINNER_GGUF, WINNER_TIE
from core.hardware import recommended_context_size
from core.installer import detect_platform, server_binary_name
from core.runner import (
    ANTHROPIC_BASE_URL,
    LocalRunnerJudgeClient,
    RunStopped,
    discover_gguf_models,
    is_local_bridge_url,
    load_anthropic_model_catalog,
    make_stop_check,
    resolve_bridge_api_key,
    resolve_local_api_key,
)

# Soft-failure traces for the Tier-2 model-card resolver (2026-12-22 UX fix): a
# missing/unfetchable Hub README is NOT an error (the worker falls back to the
# Tier-1-derived synthetic card) but it still deserves a debuggable trace.
logger = logging.getLogger("llm_eval_lab.eval2")

# First-paint fix (2026-12-21 FOUC): `from app import ...` above executes
# app.py's module body — its st.set_page_config(...) is this page's page-config
# call — so the sidebar-nav enlargement CSS (_SIDEBAR_NAV_CSS) is injected
# IMMEDIATELY afterwards: the enlarged nav links paint on first render instead
# of flashing Streamlit's small default nav while the heavy imports/run work
# below finish. render_sidebar no longer re-injects the block (idempotent —
# exactly one <style> block per run); app.py performs the same injection for
# its own main-script runs.
st.markdown(_SIDEBAR_NAV_CSS, unsafe_allow_html=True)


# --- Lazy resolvers (cold-start pass 3, 2026-12-23) ---------------------------------
# Defined AFTER the first-paint CSS injection on purpose: tests/test_first_paint_css.py
# pins that the injection precedes the page's first ``def``. Each resolver is
# clobber-safe — a monkeypatched (non-None) module global is returned as-is and
# never overwritten by the real import (same contract as ``core.judge._use_openai``
# and ``core.runner._use_*``).
def _use_openai():
    """Materialize (once) and return the ``openai.OpenAI`` class."""
    global OpenAI
    if OpenAI is None:
        from openai import OpenAI as _OpenAI
        OpenAI = _OpenAI
    return OpenAI


def _use_ej():
    """Materialize (once) and return ``core.eval_judge`` (the ``ej`` alias)."""
    global ej
    if ej is None:
        from core import eval_judge as _m
        ej = _m
    return ej


def _use_erep():
    """Materialize (once) and return ``core.eval_report`` (the ``erep`` alias)."""
    global erep
    if erep is None:
        from core import eval_report as _m
        erep = _m
    return erep


def _use_erun():
    """Materialize (once) and return ``core.eval_runs`` (the ``erun`` alias)."""
    global erun
    if erun is None:
        from core import eval_runs as _m
        erun = _m
    return erun


def _use_cs():
    """Materialize (once) and return ``core.suites`` (the ``cs`` alias; pulls polars)."""
    global cs
    if cs is None:
        from core import suites as _m
        cs = _m
    return cs


def _use_eval_runner():
    """Materialize (once) the ``core.eval_runner`` public API into this module's globals.

    ``core.eval_runner`` transitively imports ``rouge_score`` and ``core.eval_runs``
    (pandas + polars); only the benchmark-execution and question-review flows
    need ``run_evaluation`` / ``GenerationConfig`` / ``build_model_meta`` /
    ``NOT_JUDGED_REASON``.
    """
    global NOT_JUDGED_REASON, GenerationConfig, build_model_meta, run_evaluation
    if run_evaluation is None:
        from core import eval_runner as _m
        NOT_JUDGED_REASON = _m.NOT_JUDGED_REASON
        GenerationConfig = _m.GenerationConfig
        build_model_meta = _m.build_model_meta
        run_evaluation = _m.run_evaluation
    return run_evaluation


# Tier-1 profiler metrics-row override (2026-12-21 layout/typography fix):
# the THEME's global judge-card rules (assets/style_state_blue_sky_amber.css)
# center EVERY [data-testid="stMetric"] and leave stMetricValue at Streamlit's
# oversized default, so a long specialty label ("Instruction Following")
# crowded the Confidence column and the row sat off the card's left content
# margin (heading / "Specialty scores" bullets). The overrides below are
# scoped to metrics inside a columns block — the Tier-1 card is this page's
# ONLY st.metric usage (Arena's centered judge scorecards live on another
# page and keep the theme look) — and carry one extra ancestor testid, so
# they outrun the theme's !important rules regardless of <style> order.
# Value font 1.05rem with EXPLICIT wrapping (2026-12-22 overlap fix): the old
# 1.35rem value relied on Streamlit's default ``white-space: nowrap``, so a
# multi-word specialty ("Instruction Following") overflowed its narrow column
# and collided with the adjacent Confidence cell ("Instruction Followin55%"
# in the 2-column A/B layout). ``white-space: normal`` + ``word-break:
# break-word`` let the value wrap cleanly at the column edge instead.
# Metric LABELS get the same treatment (2026-12-23): the theme keeps them on a
# single nowrap line, so the two narrow numeric columns truncated their captions
# to "Confi..." / "Evide..." — labels now wrap, clip nothing and sit one step
# smaller than the values they caption (see ``_render_profile_stats``'s
# ``[2.2, 1.05, 1.05]`` columns).
st.markdown(
    """<style>
[data-testid="stHorizontalBlock"] [data-testid="stMetric"] {
    align-items: flex-start !important;
    text-align: left !important;
}
[data-testid="stHorizontalBlock"] [data-testid="stMetricLabel"],
[data-testid="stHorizontalBlock"] [data-testid="stMetricValue"],
[data-testid="stHorizontalBlock"] [data-testid="stMetricDelta"] {
    justify-content: flex-start !important;
    text-align: left !important;
}
[data-testid="stHorizontalBlock"] [data-testid="stMetricValue"] {
    font-size: 1.05rem !important;
    font-weight: 600 !important;
    line-height: 1.2 !important;
    white-space: normal !important;
    word-break: break-word !important;
}
/* Scoped metric-label wrap (2026-12-23): "Confidence" and "Evidence sources"
   must never truncate into "Confi..." / "Evide..." inside the narrow numeric
   columns — the label wraps onto a second line instead of being clipped. */
[data-testid="stHorizontalBlock"] [data-testid="stMetricLabel"] {
    white-space: normal !important;
    overflow: visible !important;
    text-overflow: clip !important;
    font-size: 0.85rem !important;
}
</style>""",
    unsafe_allow_html=True,
)

# --- View constants (the 3 clean top views) -------------------------------------
VIEW_RUN = "🚀 Run New Benchmark"
VIEW_RESULTS = "📊 Evaluation Run Results"
VIEW_LEADERBOARD = "🏆 Personal Leaderboard & History"
VIEWS = (VIEW_RUN, VIEW_RESULTS, VIEW_LEADERBOARD)

_ARENA_MOD_KEY = "llm_eval_lab_arena_page"


# --- Session state ----------------------------------------------------------------
def _init_state() -> None:
    """Idempotent ``eval2_*`` session-state bootstrap (v1 keeps its own ``eval_*`` keys)."""
    defaults = {
        "eval2_active_view": VIEW_RUN,
        "eval2_running": False,
        "eval2_job": None,
        "eval2_judging": False,
        "eval2_judge_job": None,
        "eval2_judge_target": None,
        "eval2_selected_run": None,
        "eval2_pending_view": None,
        "eval2_flash_msg": None,
        "eval2_error_msg": None,
        "eval2_suite": None,          # prepared-suite cache: {sig, items, suite_info, warnings}
        "eval2_upload_parsed": None,  # {name, raw, items} of the current upload
        # Unified Tier-2 model-card analysis (2026-12-22 task): ONE shared judge
        # picker + ONE trigger button drive a single daemon worker that analyzes
        # the selected models SEQUENTIALLY. ``eval2_tier2_job`` is the queued job
        # (targets + resolved judge), ``eval2_tier2_state`` the plain dict the
        # worker writes into (the worker NEVER touches session_state — the Arena
        # probe contract) and ``eval2_tier2_notes`` carries per-model failure
        # reasons across the finalize ``st.rerun()``.
        "eval2_tier2_job": None,
        "eval2_tier2_state": None,
        "eval2_tier2_notes": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val
    if "eval2_stop_event" not in st.session_state:
        st.session_state["eval2_stop_event"] = threading.Event()
    if "eval2_judge_stop_event" not in st.session_state:
        st.session_state["eval2_judge_stop_event"] = threading.Event()


def _flash(msg: str | None) -> None:
    if msg:
        st.session_state["eval2_flash_msg"] = msg


# Localized "stopped" FALLBACK copies (2026-12-22 audit, task 2) — byte-identical
# to pages/1_Arena.py's _STOPPED_FLASH_TR/_EN, used ONLY when the Arena module
# cannot load (the bridge inside ``_stopped_flash_text`` below is the single
# source of truth). Unit-tested in tests/test_eval_lab_ui.py (consistency
# with the Arena originals is locked there).
_STOPPED_FLASH_FALLBACK_TR = (
    "⏹ Benchmark durduruldu — sayfa yeniden yükleniyor; koşu yarıda kaldı "
    "(kısmi oturumlar diskte, judge aşaması atlandı)."
)
_STOPPED_FLASH_FALLBACK_EN = (
    "⏹ Benchmark stopped — the page reloaded; the run was interrupted "
    "(partial sessions stay on disk, the judge phase was skipped)."
)


def _stopped_flash_text(lang: str) -> str:
    """Localized stopped flash for a RerunException interrupt (2026-12-22 audit, task 2).

    Single source of truth: ``pages/1_Arena.py``'s ``_stopped_flash_text`` —
    reached through the ``_arena_module()`` importlib bridge (the same way the
    judge picker is shared). If the Arena module cannot load (convention #8),
    the identical inline fallback keeps the handler alive: recording WHY an
    interrupted run ended must never itself raise.
    """
    mod = _arena_module()
    fn = getattr(mod, "_stopped_flash_text", None) if mod is not None else None
    if callable(fn):
        try:
            return str(fn(lang))
        except Exception:  # pragma: no cover — defensive (convention #8)
            pass
    return (
        _STOPPED_FLASH_FALLBACK_TR
        if str(lang or "tr").strip().lower().startswith("tr")
        else _STOPPED_FLASH_FALLBACK_EN
    )


def _server_bin() -> Path:
    """llama-server binary for gguf/hf_gguf specs (sidebar platform choice honored)."""
    detected = detect_platform()
    choice = st.session_state.get("platform_choice", "auto")
    plat = detected if choice == "auto" else (choice or detected)
    return BASE_DIR / "tools" / server_binary_name(plat)


# --- Arena judge-picker bridge (reuse, never duplicate) ----------------------------
def _arena_module():
    """Import ``pages/1_Arena.py`` once (module name starts with a digit → importlib).

    The Arena page carries the mature judge-source picker machinery; reusing its
    ``_render_judge_source_picker`` keeps ONE source of truth (TASK_SPEC §0).
    Import is side-effect-light (the page guards ``main()`` behind
    ``__name__ == "__main__"``) and failures degrade gracefully (convention #8).
    """
    mod = sys.modules.get(_ARENA_MOD_KEY)
    if mod is not None:
        return mod
    path = BASE_DIR / "pages" / "1_Arena.py"
    try:
        spec = importlib.util.spec_from_file_location(_ARENA_MOD_KEY, path)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot load module spec from {path}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[_ARENA_MOD_KEY] = mod
        spec.loader.exec_module(mod)
        return mod
    except Exception as exc:  # pragma: no cover — defensive (convention #8)
        sys.modules.pop(_ARENA_MOD_KEY, None)
        st.warning(
            f"Arena judge picker unavailable ({type(exc).__name__}: {exc}) — "
            "using the minimal cloud/endpoint picker instead."
        )
        return None


def _render_judge_source_picker(pfx: str) -> dict:
    """Judge source picker — Arena's implementation when importable, minimal fallback otherwise.

    Returns the Arena dict shape: ``{"kind", "base_url", "local_model", "gguf",
    "hf_model", "ok"}``; nothing starts automatically.
    """
    mod = _arena_module()
    if mod is not None:
        try:
            return mod._render_judge_source_picker(pfx)
        except Exception as exc:  # pragma: no cover — defensive
            st.warning(f"Arena judge picker failed ({exc}) — using the minimal picker.")
    return _fallback_judge_source_picker(pfx)


def _fallback_judge_source_picker(pfx: str) -> dict:
    """Minimal cloud/local picker (only used when the Arena module cannot load).

    The local branch embeds the ONE app-wide ``app.model_selector`` widget
    UNCHANGED — the original, unrestricted three-option selector
    (``Hugging Face ID / Path`` | ``OpenAI-Compatible API`` | ``Local GGUF
    (models/)``; no ``allowed_sources``, no wrapper). The selected spec maps
    onto the judge contract: ``"api"`` → ``kind="cloud"`` carrying the
    selector-resolved ``base_url`` / ``api_key`` / model id (the standard
    OpenAI-compatible client); ``"hf"`` / ``"gguf"`` → ``"local_hf"`` /
    ``"local_gguf"`` for the built-in ``LocalRunnerJudgeClient`` — so
    :func:`_judge_config_from_picker` consumes it unchanged.
    """
    kind = st.radio(
        "Judge source",
        ["cloud", "local"],
        horizontal=True,
        key=f"{pfx}_kind",
        format_func=lambda k: "☁️ Cloud (sidebar judge model)" if k == "cloud" else "🖥️ Local model",
    )
    base_url, local_model, gguf_path, hf_model, ok = "", None, "", "", True
    resolved_api_key = ""
    cloud_provider = "openai"
    if kind == "cloud":
        judge_id = str(st.session_state.get("judge_model", "") or "")
        api_key = str(st.session_state.get("openai_api_key", "") or "").strip()
        st.caption(f"Will use: `{judge_id or '?'}`")
        if not api_key:
            st.warning("No OpenAI API Key set in the sidebar.")
        ok = bool(judge_id and api_key)
    else:
        _spec = model_selector(
            "Local model",
            f"{pfx}_local",
            discover_gguf_models(BASE_DIR / "models"),
        )
        _stype = str((_spec or {}).get("type") or "").strip().lower()
        _svalue = str((_spec or {}).get("value") or "").strip()
        if _stype == "api" and _svalue:
            # "OpenAI-Compatible API" pick — the standard OpenAI-compatible
            # client with the selector-resolved endpoint + credential + model
            # id (kind="cloud"). LOCAL bridge endpoints (Ollama / LM Studio /
            # Unsloth / Custom) are keyless by design: an empty credential
            # resolves to the .env family key or the "not-needed" placeholder
            # (``resolve_bridge_api_key``) so ``OpenAI(...)`` never raises on
            # it; a CLOUD endpoint without a key stays "not configured".
            _abase = str((_spec or {}).get("base_url") or "").strip()
            _a_key = str((_spec or {}).get("api_key") or "").strip()
            if _abase and not _a_key:
                _a_key = resolve_bridge_api_key(_abase)
            if _abase and _a_key:
                kind = "cloud"
                base_url = _abase
                local_model = _svalue
                resolved_api_key = _a_key
                cloud_provider = "anthropic" if _abase == ANTHROPIC_BASE_URL else "openai"
                ok = True
            else:
                # No credential resolved (the selector already warned).
                ok = False
        elif _stype == "hf" and _svalue:
            kind = "local_hf"
            hf_model = _svalue
            ok = True
        elif _stype == "gguf" and _svalue:
            kind = "local_gguf"
            gguf_path = _svalue
            ok = True
        else:
            # Nothing selectable (empty disk / filter hid everything — the
            # selector already rendered the actionable warning for both).
            ok = False
    return {"kind": kind, "base_url": base_url, "local_model": local_model,
            "gguf": gguf_path, "hf_model": hf_model, "ok": ok,
            "api_key": resolved_api_key, "cloud_provider": cloud_provider}


def _judge_config_from_picker(picker: dict) -> ej.JudgeConfig | None:
    """Map the Arena picker dict onto ``core.eval_judge.JudgeConfig``."""
    _use_ej()  # lazy: core.eval_judge (openai + polars) loads on first judge-config build
    kind = str(picker.get("kind") or "")
    lang = str(st.session_state.get("judge_lang", "tr") or "tr")
    if kind == ej.JUDGE_SOURCE_CLOUD:
        provider = str(picker.get("cloud_provider") or "openai")
        if provider == "anthropic":
            # Anthropic (Claude) judge (2026-12-21 Anthropic task): the shared Arena
            # picker resolved the ANTHROPIC_API_KEY credential + the Claude model id;
            # ``base_url`` marks this cloud config as Anthropic-family so
            # core.eval_judge routes it through the OpenAI-compatible Anthropic
            # endpoint (ANTHROPIC_API_KEY only — the OpenAI key chain is never used).
            return ej.JudgeConfig(
                source=ej.JUDGE_SOURCE_CLOUD,
                model=str(picker.get("local_model") or "").strip(),
                api_key=str(picker.get("api_key") or "").strip(),
                base_url=ANTHROPIC_BASE_URL,
                lang=lang,
            )
        # Cloud judge resolved by the pickers' model_selector (the ORIGINAL,
        # unrestricted three-option widget — an "OpenAI-Compatible API" pick
        # arrives as kind="cloud" carrying the selector-resolved base_url /
        # api_key / model id): those win over the sidebar judge when present;
        # otherwise the historical sidebar values apply.
        _picked_model = str(picker.get("local_model") or "").strip()
        _picked_key = str(picker.get("api_key") or "").strip()
        _picked_base = str(picker.get("base_url") or "").strip()
        if _picked_model or _picked_key or _picked_base:
            # LOCAL bridge endpoint judge (Ollama / LM Studio / Unsloth /
            # Custom URL picked through model_selector's "OpenAI-Compatible
            # API" source — the clean successor of the legacy endpoint
            # mechanism): route through core.eval_judge's ENDPOINT loop, whose
            # clients target ``cfg.base_url`` and resolve the family key. The
            # cloud loop's client would IGNORE base_url and send a local judge
            # to api.openai.com with the "not-needed" placeholder.
            if _picked_base and is_local_bridge_url(_picked_base):
                return ej.JudgeConfig(
                    source=ej.JUDGE_SOURCE_LOCAL,
                    model=_picked_model,
                    base_url=_picked_base,
                    api_key=_picked_key,
                    lang=lang,
                )
            return ej.JudgeConfig(
                source=ej.JUDGE_SOURCE_CLOUD,
                model=_picked_model or str(st.session_state.get("judge_model", "") or "").strip(),
                api_key=_picked_key or str(st.session_state.get("openai_api_key", "") or "").strip(),
                base_url=_picked_base,
                lang=lang,
            )
        return ej.JudgeConfig(
            source=ej.JUDGE_SOURCE_CLOUD,
            model=str(st.session_state.get("judge_model", "") or "").strip(),
            api_key=str(st.session_state.get("openai_api_key", "") or "").strip(),
            lang=lang,
        )
    # NOTE (2026-12-24 unification task): the old ``ej.JUDGE_SOURCE_LOCAL``
    # (external OpenAI-compatible endpoint) branch is GONE — the pickers can
    # no longer produce a "local" endpoint kind; local models arrive as
    # "local_gguf" / "local_hf" specs for the BUILT-IN runners below.
    if kind == ej.JUDGE_SOURCE_LOCAL_GGUF:
        return ej.JudgeConfig(
            source=ej.JUDGE_SOURCE_LOCAL_GGUF,
            model=str(picker.get("gguf") or ""),
            server_bin=_server_bin(),
            lang=lang,
        )
    if kind == ej.JUDGE_SOURCE_LOCAL_HF:
        return ej.JudgeConfig(
            source=ej.JUDGE_SOURCE_LOCAL_HF,
            model=str(picker.get("hf_model") or ""),
            lang=lang,
        )
    return None


# --- Model-aware profiler card (Pillar 2) -------------------------------------------
def _canonical_model_key(model_id: str) -> str:
    r"""Canonical ``.cache/model_profiles.json`` key for one model id.

    SINGLE source of truth for "which key does this model live under". A local
    GGUF file — full Windows/POSIX path (``C:\...\models\KTS-Bilge-9B-
    Sohbet-Q8_0.gguf``), relative path (``models/X.gguf``) or bare file name —
    canonicalizes to its FILE NAME: that is the key ``mp.profile_model`` /
    ``mp.cache_profile`` store a GGUF profile under AND the key
    ``_render_profiler_section`` -> ``_profile_spec`` reads back on rerun.
    HF repo ids / endpoint model names never end in ``.gguf``
    (``mp.is_hf_repo_id`` excludes ``.gguf`` ids from the Hub treatment), so
    they pass through UNCHANGED — canonicalizing can never rewrite an
    ``org/model`` id.

    Root-cause fix (2026-12-22): a full-path ``spec_b`` flowing into the
    Tier-2 chain un-normalized cached the Model B analysis under
    ``C:\...\X.gguf`` while the profiler section read ``X.gguf`` — the two
    keys never met and Model B's Tier-2 card never rendered. Every leg that
    turns a spec/target id into a cache key goes through this helper.

    Display-label cleanup (2026-12-24): the local scanner labels multi-part
    GGUF entries for the UI — ``...-00001-of-00002.gguf (2 parts)`` and the full
    ``[HF Cache] unsloth/Qwen4-35B-A3B-GGUF / ... .gguf (2 parts) (40.23 GB)``
    display form. Those labels never belong in a cache key, so
    ``mp.strip_gguf_display_labels`` peels them BEFORE the ``.gguf`` check — the
    canonical key is the clean shard FILE NAME and the multi-part GGUF resolves
    to the same cache entry as its first shard.
    """
    s = str(model_id or "").strip()
    if not s:
        return ""
    cleaned = mp.strip_gguf_display_labels(s)
    if not cleaned.lower().endswith(".gguf"):
        # Repo ids / endpoint names pass through unchanged (clean ids clean to
        # themselves); a display string whose labels were the ONLY content is
        # junk -> fall back to the raw input, never to an empty key.
        return cleaned or s
    # Separator-agnostic tail extraction (works for Windows backslash paths on
    # ANY platform — ``Path(...).name`` alone is platform-bound).
    tail = cleaned.replace("\\", "/").rstrip("/")
    name = tail.rsplit("/", 1)[-1].strip()
    return name or s


def _profile_target(spec: dict | None) -> tuple[str, str | None]:
    """(model_id, gguf_path) for Tier-1 profiling of one ``model_selector`` spec.

    ANY local-GGUF value profiles under the CANONICAL FILE-NAME key
    (``_canonical_model_key``) WITH the GGUF header evidence from the full
    path: the "Local GGUF (models/)" selector (``type == "gguf"``, full-path
    ``value``) AND a full/relative ``.gguf`` path typed into the "Hugging Face
    ID / Path" field (``type == "hf"``). The same file therefore always
    resolves to ONE cache entry no matter which selector mode produced the
    spec — and the Tier-2 chain (same helper) can never drift from it.

    Display-label cleanup (2026-12-24): a multi-part HF Cache pick can reach the
    spec as a human display string (``[HF Cache] unsloth/Qwen4-35B-A3B-GGUF /
    Qwen4-35B-A3B-UD-Q5_K_XL.gguf (2 parts) (40.23 GB)``). ``mp.strip_gguf_display_labels``
    peels the source tag and the ``(N parts)`` / ``(40.23 GB)`` labels, and for a
    display string (leading ``[`` tag or a ``" / "`` repo separator) the tail
    after the last ``/`` — the actual shard file name — is kept, so BOTH the
    canonical key and the GGUF-header evidence path stay clean.
    """
    if not isinstance(spec, dict):
        return "", None
    raw = str(spec.get("value") or "").strip()
    if not raw:
        return "", None
    value = mp.strip_gguf_display_labels(raw)
    if not value:
        return "", None
    if raw.startswith("[") or " / " in raw:
        # Display string, not a real path: only the segment after the last "/"
        # ("[HF Cache] org/repo / file.gguf" -> "file.gguf") is usable on disk.
        value = value.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1].strip()
    if str(spec.get("type") or "") == "gguf" or value.lower().endswith(".gguf"):
        return _canonical_model_key(value), value  # canonical file name + header evidence
    return value, None


# --- Tier-2 card presentation (domain icons + localized labels, 2026-12-21) --------
# Pure UI presentation data: the SCORING taxonomy stays externalized in
# assets/model_taxonomy.json (convention #7); this map only decorates the
# rendered card. Domain keys mirror the taxonomy specialty ids (coding,
# turkish, math_reasoning, general_chat, instruction_following,
# hallucination_safety) plus a general_knowledge bucket for MMLU-style probes.
# Multi-part GGUF shard suffix of a FILE NAME (``X-00001-of-00002.gguf`` -> ``X``);
# mirrors ``core.runner._SPLIT_GGUF_RE`` — used by ``_tier2_gguf_path_for``'s
# first-shard fallback for split quantizations.
_SPLIT_SHARD_SUFFIX_RE = re.compile(r"-\d{1,6}-of-\d{1,6}\.gguf$", re.IGNORECASE)

_TEST_DOMAIN_KEYS: dict[str, str] = {
    "coding": "coding", "code": "coding", "code_generation": "coding",
    "humaneval": "coding", "mbpp": "coding", "humaneval_mbpp": "coding",
    "humaneval_plus": "coding",
    "turkish": "turkish", "turkish_mmlu": "turkish", "turkish_knowledge": "turkish",
    "turkish_qa": "turkish", "tr_qa": "turkish",
    "math_reasoning": "math_reasoning", "math": "math_reasoning",
    "gsm8k": "math_reasoning", "gsm8k_math": "math_reasoning",
    "general_chat": "general_chat", "chat": "general_chat",
    "dolly": "general_chat", "dolly_validation": "general_chat",
    "closed_qa": "general_chat", "open_qa": "general_chat",
    "instruction_following": "instruction_following", "ifeval": "instruction_following",
    "constraint_stress": "instruction_following",
    "hallucination_safety": "hallucination_safety",
    "hallucination_stress": "hallucination_safety", "truthfulqa": "hallucination_safety",
    "general_knowledge": "general_knowledge", "mmlu": "general_knowledge",
}

# Substring fallback for judge-invented keys (order matters: "turkish_mmlu"
# must hit turkish before the mmlu/knowledge buckets).
_TEST_DOMAIN_KEYWORDS: tuple[tuple[str, str], ...] = (
    ("turkish", "turkish"), ("türk", "turkish"), ("turk", "turkish"),
    ("humaneval", "coding"), ("mbpp", "coding"), ("code", "coding"), ("program", "coding"),
    ("gsm8k", "math_reasoning"), ("math", "math_reasoning"), ("reasoning", "math_reasoning"),
    ("ifeval", "instruction_following"), ("instruction", "instruction_following"),
    ("constraint", "instruction_following"),
    ("halluc", "hallucination_safety"), ("truthful", "hallucination_safety"),
    ("safety", "hallucination_safety"),
    ("mmlu", "general_knowledge"), ("knowledge", "general_knowledge"),
    ("dolly", "general_chat"), ("chat", "general_chat"), ("sohbet", "general_chat"),
)

# domain -> (icon, Türkçe label, English label). Labels follow the app's TR/EN
# UI-language convention; unknown keys fall back to 🧪 + the raw test_type.
_DOMAIN_ICONS: dict[str, str] = {
    "coding": "💻", "turkish": "🇹🇷", "math_reasoning": "🧮", "general_chat": "💬",
    "instruction_following": "📋", "hallucination_safety": "🛡️", "general_knowledge": "📚",
}
_DOMAIN_LABELS: dict[str, tuple[str, str]] = {
    "coding": ("Kodlama", "Coding"),
    "turkish": ("Türkçe", "Turkish"),
    "math_reasoning": ("Matematik", "Math"),
    "general_chat": ("Genel Sohbet", "General Chat"),
    "instruction_following": ("Talimat Uyumu", "Instruction Following"),
    "hallucination_safety": ("Halüsinasyon Direnci", "Hallucination Resistance"),
    "general_knowledge": ("Genel Bilgi", "General Knowledge"),
}


# --- Unified Tier-2 panel constants (2026-12-22 task) --------------------------------------
# ONE shared judge picker + ONE trigger button drive a single SEQUENTIAL daemon
# worker (the function block before ``_render_profiler_section``). The card
# headline decorates each cached-model expander; the panel headline is the
# section header rendered ONCE per profiler section (above the ``ab`` columns).
# The stage weights/text drive the convention-#1 progress bar
# (``_tier2_fraction`` / ``_tier2_progress_text``): fetch < analyze keeps the
# bar monotone inside one model's slice. The poll interval + watchdog mirror
# Arena's probe contract — a wedged judge call must never keep the poll loop
# alive forever (``_TIER2_WATCHDOG_SEC`` stamps + ``timed_out`` finalize).
# ``_TIER2_JUDGE_SLOT`` pins the ONE shared picker to the historical slot "a"
# widget keys (``eval2_tier2_src_a`` …) — the old per-slot "b" picker is gone.
_TIER2_CARD_HEADLINE = "🧠 Tier-2 LLM model-card analysis"
_TIER2_PANEL_HEADLINE = "#### 🧠 Tier-2 LLM model-card analysis"
_TIER2_POLL_SEC = 0.2
_TIER2_WATCHDOG_SEC = 900.0
_TIER2_JUDGE_SLOT = "a"
# 🖥️ Local-model judge output budget (2026-12-24 unification task): Tier-2
# model-card analyses are long structured summaries — the LocalRunnerJudgeClient
# gets this generous default when the completion request carries no
# ``max_tokens`` of its own (>= 2500 by the runner's contract).
TIER2_LOCAL_MAX_TOKENS = 3000
_TIER2_STAGE_WEIGHTS: dict[str, float] = {"fetch": 0.25, "analyze": 0.75}
_TIER2_STAGE_TEXT: dict[str, dict[str, str]] = {
    "fetch": {"tr": "README alınıyor", "en": "Fetching README"},
    "analyze": {"tr": "Model kartı analiz ediliyor", "en": "Analyzing model card"},
}


def _active_ui_lang() -> str:
    """Active UI language for Tier-2 analysis/rendering — normalized ``"tr"``/``"en"``.

    Reads the SIDEBAR's language selector state: ``app.py``'s "Judge
    Explanation Language" radio (widget key ``sidebar_judge_lang``) writes its
    choice to ``st.session_state['judge_lang']`` — the same key Arena and the
    judge config read. The old ``ui_lang`` key is never set anywhere in the
    app, so it pinned Tier-2 to one language and made the card fall back to
    stale cached analyses when the user picked Turkish in the sidebar. Falls
    back to Turkish (the app's session default, ``init_session_state``) when
    nothing is set yet; loose spellings (``"TR"``, ``"tr-TR"``, ``"Türkçe"``)
    are canonicalized via ``mp.normalize_lang``.
    """
    raw = st.session_state.get("judge_lang")
    if raw is None or not str(raw).strip():
        raw = st.session_state.get("sidebar_judge_lang")
    if raw is None or not str(raw).strip():
        return "tr"  # app.init_session_state default: judge_lang="tr"
    return mp.normalize_lang(raw)


def _tier2_spinner_text(label: str, lang: str) -> str:
    """Localized spinner copy for the Tier-2 “✨ Analyze Model Card with LLM” action.

    The judge call (cloud OR local endpoint) can take a long time — especially
    reasoning models — so the WHOLE action (README fetch + analysis) runs inside
    ONE ``st.spinner`` instead of only the fetch; this text follows the sidebar
    language (TR/EN) so the user sees immediate, localized feedback.

    ``_tier2_judge_target`` labels ALREADY carry inline backticks (e.g.
    ``cloud judge `gpt-6-luna` ``), so they are STRIPPED here before formatting
    — wrapping a backtick-bearing label in another pair renders stray ``
    characters in the spinner text.
    """
    safe_label = str(label or "").replace("`", "").strip()
    if mp.normalize_lang(lang) == "tr":
        return (
            f"🔍 Model kartı analiz ediliyor — `{safe_label}` üzerinden Tier-2 derin analiz "
            "(birkaç dakika sürebilir, lütfen bekleyin) ..."
        )
    return (
        f"🔍 Analyzing model card with {safe_label} — Tier-2 deep analysis "
        "(this can take a few minutes, please wait) ..."
    )


def _llm_analysis_for_lang(profile: dict, lang: str) -> dict | None:
    """Tier-2 analysis matching ``lang`` from the per-(model_id, lang) cache.

    Prefers the entry written in the active UI language; falls back to whatever
    analysis the profile carries (a different-language card beats no card, and
    the footer states the analysis language).
    """
    by_lang = profile.get("llm_analyses_by_lang")
    if isinstance(by_lang, dict):
        entry = by_lang.get(mp.normalize_lang(lang))
        if isinstance(entry, dict) and entry:
            return entry
    llm = profile.get("llm_analysis")
    return llm if isinstance(llm, dict) and llm else None


def _capability_badge(text: Any, *, limit: int = 64) -> str:
    """One clean badge label: single-line, bracket-free (directive-safe), capped."""
    return " ".join(str(text or "").split()).replace("[", "").replace("]", "")[:limit]


def _match_test_domain(test_type: str) -> str | None:
    """Domain key for a test_type: exact map first, then keyword fallback."""
    key = str(test_type or "").strip().lower()
    if not key:
        return None
    if key in _TEST_DOMAIN_KEYS:
        return _TEST_DOMAIN_KEYS[key]
    for needle, domain in _TEST_DOMAIN_KEYWORDS:
        if needle in key:
            return domain
    return None


def _recommended_test_bullet(item: Any, lang: str) -> str | None:
    """One clean markdown bullet for a ``recommended_tests`` entry.

    Handles BOTH shapes the judge may return — dict items
    ``{"test_type": ..., "why": ...}`` and legacy plain strings — and decorates
    known domains with an icon + localized label (TR/EN via the sidebar ``judge_lang``):
    ``- 💻 **Kodlama (`humaneval_mbpp`):** …``. Unknown keys fall back to 🧪
    with the raw key as the label. Returns None for unusable items (no
    test_type / non-string) so junk never renders.
    """
    if isinstance(item, dict):
        test_type = " ".join(str(item.get("test_type") or "").split()).replace("`", "")[:80]
        why = " ".join(str(item.get("why") or "").split())[:300]
    elif isinstance(item, str):
        test_type = " ".join(item.split()).replace("`", "")[:80]
        why = ""
    else:
        return None
    if not test_type:
        return None
    domain = _match_test_domain(test_type)
    if domain and domain in _DOMAIN_ICONS:
        icon = _DOMAIN_ICONS[domain]
        label = _DOMAIN_LABELS.get(domain, ("", ""))[0 if mp.normalize_lang(lang) == "tr" else 1]
        bold = f"{label} (`{test_type}`)" if label else f"`{test_type}`"
    else:
        icon = "🧪"  # sensible fallback for unknown keys
        bold = f"`{test_type}`"
    return f"- {icon} **{bold}:** {why}" if why else f"- {icon} **{bold}**"


def _tier2_model_label(profile: dict, model_label: str | None = None) -> str:
    """Display label used for Tier-2 card attribution — never empty.

    Prefers the human label the profiler section resolved for the model
    (``_spec_label``); falls back to the profile's ``model_id`` and finally to
    an em dash so a card can never render an anonymous header/footer.
    """
    label = " ".join(str(model_label or "").split())
    if not label or label.lower() == "none":
        label = " ".join(str((profile or {}).get("model_id") or "").split())
    return label or "—"


def _render_llm_analysis(profile: dict, model_label: str | None = None) -> None:
    """Render ONE model's cached Tier-2 ``llm_analysis`` block.

    Clean UX (2026-12-21): recommended tests render as domain-icon bullets
    (``- 💻 **Kodlama (`humaneval_mbpp`):** …``) instead of raw ``str(dict)``
    reprs, and capabilities render as comma-separated badge tags. The analysis
    for the ACTIVE UI language (the sidebar ``judge_lang`` selector) is
    preferred — Tier-2 results are cached per ``(model_id, lang)`` so TR and
    EN cards never collide.

    Attribution (2026-12-22 task): in ``ab`` mode BOTH columns render a card of
    the very same shape, so the model it describes is named TWICE — in the
    expander header (``🧠 Tier-2 LLM model-card analysis — <model> (cached)``)
    and in the footer (``Target model: <model> · Analysis language: … ·
    Analyzed by …``). A card can therefore never be mistaken for the other
    model's, wherever it is rendered.
    """
    lang = _active_ui_lang()
    llm = _llm_analysis_for_lang(profile, lang)
    if not isinstance(llm, dict) or not llm:
        return
    label = _tier2_model_label(profile, model_label)
    with st.expander(f"{_TIER2_CARD_HEADLINE} — {label} (cached)", expanded=False):
        if llm.get("summary"):
            st.markdown(str(llm["summary"]))
        badges = [b for b in (_capability_badge(c) for c in (llm.get("capabilities") or [])[:12]) if b]
        if badges:
            st.markdown("**Capabilities:** " + ", ".join(f":gray-badge[{b}]" for b in badges))
        tests = llm.get("recommended_tests") or []
        bullets = [b for b in (_recommended_test_bullet(t, lang) for t in tests[:8]) if b]
        if bullets:
            st.markdown("**Recommended tests:**\n\n" + "\n".join(bullets))
        footer: list[str] = [f"Target model: {label}"]  # explicit model attribution
        if llm.get("lang"):
            footer.append(
                "Analysis language: "
                + ("Türkçe" if mp.normalize_lang(llm["lang"]) == "tr" else "English")
            )
        if llm.get("judge_model"):
            footer.append(f"Analyzed by `{llm['judge_model']}`")
        if footer:
            st.caption(" · ".join(footer))


def _tier2_judge_target(slot: str) -> dict | None:
    """Resolve the Tier-2 judge for one profiler card: cloud judge OR local model.

    Returns ``{"client", "model", "label"}`` (cloud: a ready OpenAI-SDK client;
    🖥️ local: ``"client": None`` plus a ``"runner_spec"`` the worker turns into
    a :class:`~core.runner.LocalRunnerJudgeClient`), or None when the chosen
    source is not configured (a caption explains what is missing). Cloud offers
    a provider selector (2026-12-21 Anthropic task): **OpenAI** needs the
    sidebar **OpenAI API Key** + judge model; **Anthropic (Claude)** resolves
    the sidebar Anthropic key (→ ``ANTHROPIC_API_KEY``) and a Claude model from
    the externalized catalog (``assets/anthropic_models.json``) and talks to
    ``https://api.anthropic.com/v1``. The **🖥️ Local model** option embeds the
    ONE app-wide ``app.model_selector`` widget UNCHANGED — the original,
    unrestricted three-option selector (``Hugging Face ID / Path`` |
    ``OpenAI-Compatible API`` | ``Local GGUF (models/)``): an ``"api"`` pick
    routes to the standard OpenAI-compatible client (``spec["base_url"]`` /
    ``spec["api_key"]`` / ``spec["value"]``), while ``"hf"`` / ``"gguf"``
    picks run through the BUILT-IN runner (``LocalRunnerJudgeClient``; llama.cpp
    / Transformers) — no external server is configured or started. Every cloud
    option goes through the same ``_create_completion`` path (convention #3).
    """
    _use_openai()  # lazy: the SDK is only needed to build a Tier-2 judge client
    source = st.radio(
        "Tier-2 judge",
        ["cloud", "local"],
        horizontal=True,
        key=f"eval2_tier2_src_{slot}",
        format_func=lambda k: "☁️ Cloud judge (sidebar)" if k == "cloud" else "🖥️ Local model",
        help="Which judge performs the optional Tier-2 model-card analysis. "
             "Tier-1 profiling above always stays fully offline.",
    )
    if source == "cloud":
        # Cloud provider selector (2026-12-21 Anthropic task): OpenAI (the sidebar
        # judge) or Anthropic (Claude). Default "openai" keeps the historical path.
        provider = st.radio(
            "Cloud provider",
            ["openai", "anthropic"],
            horizontal=True,
            key=f"eval2_tier2_provider_{slot}",
            format_func=lambda p: "OpenAI (sidebar judge)" if p == "openai" else "Anthropic (Claude)",
            help="Which cloud provider performs the Tier-2 analysis: the OpenAI "
                 "sidebar judge model, or a Claude model via Anthropic's "
                 "OpenAI-compatible endpoint (ANTHROPIC_API_KEY only).",
        )
        if provider == "anthropic":
            api_key = resolve_local_api_key(
                ANTHROPIC_BASE_URL,
                server_label="Anthropic (Claude)",
                explicit=str(st.session_state.get("anthropic_api_key", "") or ""),
            )
            claude_model = st.selectbox(
                "Claude judge model",
                options=load_anthropic_model_catalog(),
                key=f"eval2_tier2_claude_{slot}",
            )
            if not api_key:
                st.caption(
                    "✨ Tier-2 Claude analysis needs an Anthropic API key — add it in the "
                    "sidebar (**2. Engine & Credentials** → Anthropic API Key) or set "
                    "`ANTHROPIC_API_KEY` in `.env`. Tier-1 above already works fully offline."
                )
                return None
            return {
                "client": OpenAI(
                    base_url=ANTHROPIC_BASE_URL, api_key=api_key, timeout=120.0, max_retries=1
                ),
                "model": claude_model,
                "label": f"claude judge `{claude_model}`",
            }
        api_key = str(st.session_state.get("openai_api_key", "") or "").strip()
        judge_model = str(st.session_state.get("judge_model", "") or "").strip()
        if not (api_key and judge_model):
            st.caption(
                "✨ Tier-2 model-card analysis needs the sidebar **OpenAI API Key** + judge "
                "model (cloud judge) — or switch to a **🖥️ Local model**. "
                "Tier-1 above already works fully offline."
            )
            return None
        return {
            "client": OpenAI(api_key=api_key, timeout=120.0, max_retries=1),
            "model": judge_model,
            "label": f"cloud judge `{judge_model}`",
        }
    # 🖥️ Local model — the ONE app-wide selector embedded UNCHANGED:
    # ``app.model_selector(...)`` with NO source restriction — the original,
    # canonical three-option widget (``Hugging Face ID / Path`` |
    # ``OpenAI-Compatible API`` | ``Local GGUF (models/)``; 💬 chat-only
    # toggle, HF Repo ID / Local Path / Search Keyword input with [HF Cache] /
    # [Local models/] matching + HF Hub search/download, pill badges) — the
    # EXACT same component Model A / Model B use. Routing of the selected
    # spec: ``"api"`` → the standard OpenAI-compatible client
    # (``spec["base_url"]`` / ``spec["api_key"]`` / ``spec["value"]``);
    # ``"hf"`` / ``"gguf"`` → captured as ``runner_spec`` — the worker
    # (:func:`_tier2_worker`) turns it into a ``LocalRunnerJudgeClient`` that
    # runs the model through the BUILT-IN runners (llama.cpp / Transformers);
    # no external server is configured or started.
    _spec = model_selector(
        "Local model",
        f"eval2_tier2_local_{slot}",
        discover_gguf_models(BASE_DIR / "models"),
    )
    _stype = str((_spec or {}).get("type") or "").strip().lower()
    _value = str((_spec or {}).get("value") or "").strip()
    if _stype == "api" and _value:
        # "OpenAI-Compatible API" pick — the standard OpenAI-compatible client
        # with the selector-resolved endpoint + credential + model id. The
        # restored LOCAL bridge presets (Ollama / LM Studio / Unsloth / Custom)
        # are keyless by design: an empty local credential resolves through
        # ``resolve_bridge_api_key`` to the .env family key or the "not-needed"
        # placeholder so ``OpenAI(...)`` never raises on it, while a CLOUD /
        # generic endpoint with no key stays "not configured" (the selector
        # already rendered the actionable warning; ``OpenAI(api_key="")``
        # raises in the SDK).
        _base_url = str((_spec or {}).get("base_url") or "").strip()
        _api_key = str((_spec or {}).get("api_key") or "").strip()
        if not _base_url:
            return None
        if not _api_key:
            _api_key = resolve_bridge_api_key(_base_url)
        if not _api_key:
            return None
        return {
            "client": OpenAI(
                base_url=_base_url, api_key=_api_key, timeout=120.0, max_retries=1
            ),
            "model": _value,
            "label": (
                f"local endpoint `{_value}` @ {_base_url}"
                if is_local_bridge_url(_base_url)
                else f"cloud judge `{_value}`"
            ),
        }
    if not (_stype in ("gguf", "hf") and _value):
        # Nothing selectable (empty disk / filter hid everything — the selector
        # already rendered the actionable warning for both cases).
        return None
    return {
        # The worker builds a LocalRunnerJudgeClient from ``runner_spec``.
        "client": None,
        "runner_spec": {
            "type": _stype,
            "value": _value,
            "label": str((_spec or {}).get("label") or _value),
        },
        "model": _value,
        "label": f"local `{(_spec or {}).get('label') or _value}`",
    }


# --- Tier-1 Model Profile section (single card OR dual A/B columns) --------------------
# Model attribution (2026-12-22): this section used to render the SAME
# "Model Profile — Tier 1 (Polars taxonomy, offline)" heading twice in ``ab``
# mode with no model name anywhere on the card, so nothing told the user WHICH
# profile belonged to Model A and which to Model B. The section now
#
# * always NAMES the model it profiles — a ``Model: <label>`` sub-caption right
#   under the heading in ``single`` mode — and
# * in ``ab`` mode profiles BOTH specs up front and renders them side by side
#   in two columns (``Model A (Baseline): …`` / ``Model B (Candidate): …``),
#   each carrying its detected specialty, confidence, evidence sources,
#   specialty scores and detected benchmarks, followed by ONE merged
#   "Recommended HF datasets" list that highlights what BOTH models recommend
#   vs. what only one of them does.
#
# Tier-2 merged recommendations (2026-12-23): the SAME merged "Recommended HF
# datasets" grammar reappears BELOW the cached Tier-2 result expanders
# (``_render_tier2_recs_section``) — "… Model Profile Tier 2 (merged)" in ab
# mode, the plain "… Model Profile Tier 2" headline in single mode — but
# merged ONLY from the profiles whose Tier-2 LLM model-card analysis actually
# ran (:func:`_tier2_recs_of`), so the section appears exactly when cached
# Tier-2 dataset recommendations exist for either or both slots.
#
# Tier-2 is UNIFIED (2026-12-22 task): the per-card "✨ Analyze Model Card
# with LLM" buttons are replaced by ONE panel (``_render_tier2_panel``) that
# renders ONCE per section — BELOW the two ``ab`` columns (2026-12-22 UX fix:
# the panel's progress poller blocks the script run, so the Tier-1 cards must
# already be on screen) — with ONE shared judge picker (``_TIER2_JUDGE_SLOT``)
# and ONE trigger whose label follows the target count. Each column keeps its
# OWN cached-card expander, so the header + "Target model:" footer attribution
# stays per-model. The metrics CSS override at the module top (left-aligned,
# wrapping 1.05rem values) keeps applying because it is scoped to
# ``stHorizontalBlock``.
_PROFILER_HEADLINE = "#### 🧭 Model Profile — Tier 1 (Polars taxonomy, offline)"
_PROFILER_MERGED_HEADLINE = "#### 📦 Recommended HF datasets — Model Profile Tier 1 (merged)"
# Tier-2 counterpart (2026-12-23): the SAME merged-recommendation grammar below
# the cached Tier-2 result expanders — ab mode carries the "(merged)" suffix,
# single mode the plain headline (one profile, no overlap to merge).
_PROFILER_TIER2_HEADLINE = "#### 📦 Recommended HF datasets — Model Profile Tier 2"
_PROFILER_TIER2_MERGED_HEADLINE = "#### 📦 Recommended HF datasets — Model Profile Tier 2 (merged)"


def _spec_label(spec: dict | None, fallback: str = "—") -> str:
    """Single-line human label for one ``model_selector`` spec (fallback: model id).

    ``model_selector`` returns ``label="None"`` for the empty/placeholder specs;
    rendering that as "Model: None" would be noise, so those fall through to
    ``fallback`` (the resolved model id, or an em dash when there is none).
    """
    if isinstance(spec, dict):
        label = " ".join(str(spec.get("label") or "").split())
        if label and label.lower() != "none":
            return label
    return fallback


def _is_local_gguf_target(model_id: str) -> bool:
    """True when the profiled id is a LOCAL GGUF file (canonical file name).

    ``_profile_target`` canonicalizes every GGUF shape (full path, relative
    path, bare name) to its FILE NAME, so the ``.gguf`` suffix is the single
    discriminator: an ``org/repo`` id never ends in ``.gguf``
    (``mp.is_hf_repo_id`` excludes those from the Hub treatment), so this can
    never turn a repo id into a network-enrichment target.
    """
    return str(model_id or "").strip().lower().endswith(".gguf")


def _is_local_source_spec(spec: dict | None) -> bool:
    """True when a ``model_selector`` spec points at a LOCAL model (ANY source).

    The Tier-1 evidence unification (2026-12-24): the Hub enrichment used to be
    gated on a ``.gguf`` suffix alone, so a model picked from an
    "OpenAI-Compatible API" LOCAL bridge — Ollama (:11434), LM Studio (:1234),
    Unsloth / vLLM (:8888/:8000) or a Custom loopback / ``.local`` URL — was
    profiled with ``allow_network=False``: no repo, no ``README.md``, no tags,
    i.e. "General Chat — Confidence 0% / Evidence sources: 1" on the card even
    though the very same model ships a rich card on huggingface.co. Every local
    source now counts:

    * ``type == "gguf"`` — the "Local GGUF (models/)" picker AND every on-disk
      GGUF the scanner found (HF cache / ``models/`` / LM Studio / Ollama blobs);
    * ``type == "hf"`` whose value is a LOCAL path or anything that is not a
      clean ``org/model`` repo id (a registry-tagged id, a display string).
      A clean Hub id is repo-native — it needs no DISCOVERY and ``profile_model``
      already reads its local HF-cache snapshot — so it keeps the offline-safe
      default and the profile cache serves it;
    * ``type == "api"`` on a LOCAL bridge (``is_local_bridge_url``).

    CLOUD endpoints stay untouched: ``api.openai.com``, ``api.anthropic.com`` and
    any third-party host are NOT local bridges, so their specs keep
    ``allow_network=False`` (no credential-less call to a paid API, and no
    model name leaking from a cloud tenant into a Hub search).
    """
    if not isinstance(spec, dict):
        return False
    stype = str(spec.get("type") or "").strip().lower()
    value = mp.strip_gguf_display_labels(str(spec.get("value") or ""))
    if not value:
        return False
    if stype == "gguf":
        return True
    if stype == "hf":
        # A clean ``org/model`` Hub id is repo-native (no discovery needed); a
        # local path / HF-cache pick / registry-tagged id is a LOCAL model.
        return not mp.is_hf_repo_id(value) or ":" in value
    if stype == "api":
        return is_local_bridge_url(str(spec.get("base_url") or ""))
    return False


def _cached_hub_enriched_profile(model_id: str) -> dict | None:
    """Cached Tier-1 card whose Hub evidence is ALREADY ingested, else ``None``.

    Fast path for the 2026-12-23 Tier-1 Hub enrichment. ``profile_model`` with
    ``allow_network=True`` deliberately BYPASSES its own cache read (an online
    request must never be answered by a stale offline entry), so without this
    every single Streamlit rerun would re-resolve the GGUF's official repo and
    re-download its README. ``hf_repo`` is the provenance marker
    ``profile_model`` writes ONLY after a successful Hub enrichment — never for
    repo-id profiles — so its presence, together with a ``taxonomy_version``
    matching the currently loaded taxonomy, proves the card is complete and can
    be served straight from ``.cache/model_profiles.json``.

    Never raises: a missing/corrupt cache or taxonomy simply means "no fast
    path" and the normal (cache-aware) profiling call runs instead.
    """
    sid = str(model_id or "").strip()
    if not sid:
        return None
    try:
        entry = mp.load_profile_cache(mp.PROFILE_CACHE_FILE).get(sid)
        if not isinstance(entry, dict) or not str(entry.get("hf_repo") or "").strip():
            return None
        return entry if entry.get("taxonomy_version") == mp.load_taxonomy()["version"] else None
    except Exception:  # convention #8 — the fast path may never break the page
        return None


def _profile_spec(spec: dict | None) -> tuple[dict | None, str]:
    """Tier-1 profile for one spec → ``(profile | None, model_id)``; never raises.

    Profiling is split out of the renderer so the ``ab`` view can resolve BOTH
    models BEFORE choosing a layout (dual columns vs. a single attributed card)
    without profiling twice or emitting widgets in a mode-dependent order.

    Tier-1 Hub enrichment (2026-12-23 -> UNIFIED 2026-12-24): EVERY local model
    is profiled with ``allow_network=True`` so ``mp.profile_model`` discovers its
    official Hugging Face repo and ingests that repo's README / tags / languages
    (plus the upstream ``base_model`` card) — the very same evidence a repo-id
    profile gets — instead of scoring it blind on its name alone. "Local" covers
    every source (see :func:`_is_local_source_spec`): local GGUF files, local HF
    paths / cache picks AND the OpenAI-compatible LOCAL bridges (Ollama, LM
    Studio, Unsloth / vLLM, Custom local URL). The session's HF token (sidebar)
    is forwarded. Cloud API specs (``api.openai.com`` / ``api.anthropic.com`` /
    any third-party host) and clean ``org/model`` repo ids keep the offline-safe
    ``allow_network=False`` default: the first must never be enriched through a
    credential-less Hub call, the second is repo-native and already a cache hit.
    A card that ALREADY carries ``hf_repo`` for the current taxonomy version
    short-circuits through :func:`_cached_hub_enriched_profile`, so the Hub is
    touched at most once per session per local model instead of once per rerun
    (``profile_model(allow_network=True)`` deliberately bypasses its own cache
    read, which is exactly why that fast path exists).
    """
    model_id, gguf_path = _profile_target(spec)
    if not model_id:
        return None, ""
    allow_network = _is_local_source_spec(spec)
    try:
        cached = _cached_hub_enriched_profile(model_id)
        if cached is not None:  # already enriched -> zero Hub traffic on reruns
            return cached, model_id
        profile = mp.profile_model(
            model_id,
            gguf_path=gguf_path,
            allow_network=allow_network,
            hf_token=st.session_state.get("hf_token", ""),
        )
    except Exception as exc:  # profiler must never break the page (convention #8)
        st.warning(f"Profiler could not analyze `{model_id}`: {type(exc).__name__}: {exc}")
        return None, model_id
    return (profile if isinstance(profile, dict) else None), model_id


def _render_profile_stats(profile: dict) -> None:
    """Detected specialty / Confidence / Evidence sources + specialty scores + benchmarks.

    Comfortable proportions: the specialty column gets 2.2x the width of the
    numeric ones so long labels ("Instruction Following") never crowd
    "Confidence"/"Evidence sources" (typography + left alignment to the card
    content margin: see the metrics CSS override at the module top). The 1.05
    weight (2026-12-23) gives those two caption columns a hair more room than a
    plain 1.0 split, so with the label-wrap CSS "Confidence" and "Evidence
    sources" render in full instead of truncating to "Confi..." / "Evide...".
    """
    c1, c2, c3 = st.columns([2.2, 1.05, 1.05])
    c1.metric("Detected specialty", str(profile.get("specialty_label") or profile.get("specialty") or "—"))
    conf = profile.get("confidence")
    c2.metric("Confidence", f"{float(conf) * 100:.0f}%" if isinstance(conf, (int, float)) else "—")
    c3.metric("Evidence sources", str(len(profile.get("evidence_sources") or [])))
    scores = profile.get("specialty_scores") or {}
    top = [(k, v) for k, v in sorted(scores.items(), key=lambda kv: -float(kv[1]))[:3] if float(v) > 0]
    if top:
        st.caption("Specialty scores: " + " · ".join(f"`{k}` {float(v):.2f}" for k, v in top))
    benchmarks = profile.get("detected_benchmarks") or []
    if benchmarks:
        st.caption("🏁 Detected benchmarks: " + ", ".join(f"`{b}`" for b in benchmarks))


def _recs_of(profile: dict | None) -> list[dict]:
    """Usable ``recommended_datasets`` entries of one profile (junk items dropped)."""
    out: list[dict] = []
    for rec in ((profile or {}).get("recommended_datasets") or []):
        if isinstance(rec, dict) and str(rec.get("dataset_id") or "").strip():
            out.append(rec)
    return out


def _tier2_recs_of(profile: dict | None) -> list[dict]:
    """``recommended_datasets`` of a profile that carries a CACHED Tier-2 analysis.

    The Tier-2 merged recommendation section (2026-12-23) counts a model's
    datasets ONLY when its Tier-2 LLM model-card analysis actually ran — the
    same per-``(model_id, lang)`` resolution the cached card expander uses
    (:func:`_llm_analysis_for_lang`, active UI language first). A Tier-1-only
    profile contributes NOTHING here even though it still feeds the Tier-1
    merged list above; junk items are dropped exactly like :func:`_recs_of`.
    """
    prof = profile if isinstance(profile, dict) else {}
    if not _llm_analysis_for_lang(prof, _active_ui_lang()):
        return []
    return _recs_of(prof)


def _render_single_recs(profile: dict | None) -> None:
    """``single``-mode recommendation list (unchanged look: caption header + bullets)."""
    recs = _recs_of(profile)
    if not recs:
        return
    st.caption("📦 Recommended HF datasets (used by the suite selector below):")
    for rec in recs[:4]:
        st.caption(f"• `{rec.get('dataset_id')}` — {rec.get('reason') or rec.get('label') or ''}")


def _render_merged_recs(
    columns: list[tuple[str, dict | None]],
    *,
    recs_fn: Callable[[dict | None], list[dict]] = _recs_of,
) -> None:
    """Merged recommendation list for the dual-column ``ab`` view.

    ``columns`` is ``[(short_name, profile), ...]``. Entries are merged by
    ``dataset_id`` and grouped so the overlap is obvious at a glance:

    * 🟩 **Both models** — every profile recommends it (the high-signal picks);
    * 🔹 **<name> only** — a single profile recommends it (the differentiating
      picks the A/B run should put under the microscope).

    The reason text of the first recommending model wins; a dataset repeated
    inside one model's own list collapses into a single entry.

    ``recs_fn`` selects WHICH datasets of a profile count: the Tier-1 list
    passes every recommendation (:func:`_recs_of`, the default), while the
    Tier-2 merged section passes :func:`_tier2_recs_of` so ONLY profiles whose
    Tier-2 LLM analysis ran contribute — identical grammar, narrower source.
    """
    by_id: dict[str, dict] = {}
    order: list[str] = []
    owners: dict[str, set[int]] = {}
    for idx, (_name, profile) in enumerate(columns):
        for rec in recs_fn(profile):
            ds_id = str(rec["dataset_id"]).strip()
            if ds_id not in by_id:
                by_id[ds_id] = rec
                owners[ds_id] = set()
                order.append(ds_id)
            owners[ds_id].add(idx)
    if not order:
        return
    total = len(columns)
    shared = [d for d in order if len(owners[d]) == total]
    only_one = [d for d in order if len(owners[d]) != total]

    def _tail(ds_id: str) -> str:
        rec = by_id[ds_id]
        return f"`{ds_id}` — {rec.get('reason') or rec.get('label') or ''}"

    st.caption(
        f"Merged from both profiles above — 🟩 recommended by **both**: {len(shared)}, "
        f"🔹 recommended by **either** model only: {len(only_one)}."
    )
    for ds_id in shared:
        st.caption(f"🟩 **Both models** — {_tail(ds_id)}")
    for ds_id in only_one:
        names = " + ".join(columns[i][0] for i in sorted(owners[ds_id]))
        st.caption(f"🔹 **{names} only** — {_tail(ds_id)}")


def _render_tier2_recs_section(
    profile_a: dict | None, profile_b: dict | None, *, is_ab: bool
) -> None:
    """Tier-2 merged dataset recommendations below the cached Tier-2 expanders.

    The Tier-2 counterpart of the merged Tier-1 list (2026-12-23): it renders
    ``#### 📦 Recommended HF datasets — Model Profile Tier 2 (merged)`` in
    ``ab`` mode — EXACTLY the Tier-1 visual grammar (summary caption +
    🟩 **Both models** / 🔹 **Model A only** / 🔹 **Model B only** rows) — and
    the plain ``#### 📦 Recommended HF datasets — Model Profile Tier 2``
    headline + deduplicated bullets in ``single`` mode (one profile, no overlap
    to merge). Both sit DIRECTLY BELOW the cached Tier-2 result expanders they
    belong to (``col_res_a``/``col_res_b`` in ``ab``, the single expander in
    ``single``).

    GATE: the section renders ONLY when at least one active profile actually
    carries a cached Tier-2 LLM analysis with dataset recommendations
    (:func:`_tier2_recs_of`); a Tier-1-only profile never resurrects it. The
    merge counts the two slots INDEPENDENTLY, so it stays reliable whether
    Model A and Model B point to the same model or to different ones — and
    whether only one slot or both have been analyzed.
    """
    if is_ab:
        columns: list[tuple[str, dict | None]] = [
            ("Model A", profile_a), ("Model B", profile_b),
        ]
        headline = _PROFILER_TIER2_MERGED_HEADLINE
    else:
        solo = profile_a if isinstance(profile_a, dict) and profile_a else profile_b
        if not isinstance(solo, dict) or not solo:
            return
        columns = [("Model", solo)]
        headline = _PROFILER_TIER2_HEADLINE
    if not any(_tier2_recs_of(prof) for _name, prof in columns):
        return  # no cached Tier-2 dataset recommendations -> section stays away
    st.markdown(headline)
    if is_ab:
        _render_merged_recs(columns, recs_fn=_tier2_recs_of)
        return
    # single mode: one profile — the same dedup + rationale grammar as the
    # merged list, rendered as plain bullets (the Tier-1 single-mode look)
    # under the Tier-2 headline.
    seen: set[str] = set()
    for rec in _tier2_recs_of(columns[0][1]):
        ds_id = str(rec["dataset_id"]).strip()
        if ds_id.lower() in seen:
            continue
        seen.add(ds_id.lower())
        st.caption(f"• `{ds_id}` — {rec.get('reason') or rec.get('label') or ''}")


# --- Unified Tier-2 panel (2026-12-22 task): ONE picker + ONE trigger + ONE worker -----------
# A click queues ``eval2_tier2_job`` and launches ONE sequential daemon worker
# (``_tier2_worker``) that analyzes the targets in order (Model A then Model
# B), persists EVERY completed model immediately (``mp.cache_profile``) and
# writes its progress into a PLAIN dict (``eval2_tier2_state``) — the Arena
# probe contract: the worker NEVER touches ``st.session_state``. The
# script-thread poller (``_render_tier2_progress``) renders the convention-#1
# progress bar + the ⏹️ İptal Et / ⏹️ Cancel button (key ``eval2_tier2_cancel``)
# BEFORE the poll loop, guards a wedged worker with the ``_TIER2_WATCHDOG_SEC``
# wall-clock watchdog and finalizes on the script thread (``_finalize_tier2``
# -> localized flash + ``st.rerun()``).
def _tier2_targets(model_id_a: str, model_id_b: str, *, is_ab: bool) -> list[dict]:
    r"""Ordered Tier-2 targets for the unified panel: Model A, then Model B.

    EVERY resolved model is a target (2026-12-22 UX fix). This function used to
    keep only ``mp.is_hf_repo_id`` ids, which silently dropped a local GGUF
    Model B (``KTS-...-Q8_0.gguf``): the trigger stayed singular
    (``✨ Analyze Model Card with LLM``) and the candidate model never received a
    Tier-2 card. Targeting a local GGUF no longer requires it to BE a Hub repo
    id: the worker resolves a MODEL CARD per target instead — the real Hub
    ``README.md`` of the file's official repo when :func:`_tier2_hub_repo_for`
    discovers one (2026-12-23), else the synthetic Tier-1 card
    (:func:`_tier2_synthetic_card`) — so ``single`` mode yields at most ONE
    target and ``ab`` mode at most TWO — the trigger reads ``✨ Analyze Both
    Models with LLM`` and both models are analyzed sequentially (A first — the
    worker mirrors the benchmark's order).

    Cache-key canonicalization (2026-12-22 fix): every target id passes through
    :func:`_canonical_model_key`, so a full local-GGUF path
    (``C:\...\models\KTS-...-Q8_0.gguf``) becomes the FILE NAME — the exact
    key ``_render_profiler_section`` -> ``_profile_spec`` reads on rerun. The
    worker's ``analyze_and_cache`` / ``cache_profile`` write and the profiler
    section's read can never drift apart again (the old full-path-vs-filename
    mismatch silently orphaned Model B's Tier-2 card).
    """
    ids = [_canonical_model_key(model_id_a)]
    if is_ab:
        ids.append(_canonical_model_key(model_id_b))
    return [{"model_id": mid} for mid in ids if mid]


# --- Tier-2 model-card resolution (2026-12-22 UX fix): local GGUF parity ------------------
# The judge prompt reads "the model card" — it does not care WHERE the card came
# from. HF repo ids get their Hub ``README.md``; a LOCAL GGUF target gets the
# REAL Hub ``README.md`` of its official repo whenever :func:`_tier2_hub_repo_for`
# discovers one (2026-12-23: GGUF header ``general.repo_url`` first, quant-
# stripped Hub search second — the file name alone was never the whole story);
# endpoint models and anything the Hub does not know (plus a Hub README that is
# missing/unfetchable) still get a clean SYNTHETIC card assembled from the
# Tier-1 profile the profiler section already produced (specialty + scores, HF
# languages, detected benchmarks, GGUF filename / quantization / architecture /
# size). Everything below is pure and unit-testable; the worker only wires it
# into ``mp.analyze_and_cache``.
#
# Quantization token of a file name ('KTS-Bilge-9B-Sohbet-Q8_0.gguf' -> 'Q8_0'):
# the union of ``core.eval_runner._QUANT_RE``'s GGUF quant patterns and
# ``core.runner._API_QUANT_RE``'s precision tokens (BF16/FP16/FP8/...).
_TIER2_QUANT_RE = re.compile(
    r"\b(iq\d+[a-z0-9_]*|q\d+(?:_k_[a-z0-9]+)?(?:_[a-z0-9]+)*|"
    r"bf16|fp16|f16|f32|fp32|fp8|int4|int8|awq|gptq|nvfp4|mxfp4)\b",
    re.IGNORECASE,
)
# Size hint carried by a file / repo name ('...-9B-Sohbet-...' -> '9B').
_TIER2_SIZE_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s?[bm]\b", re.IGNORECASE)


def _tier2_file_facts(model_id: str) -> dict[str, str]:
    """File-name facts of one model id: ``{"quant": ..., "size_hint": ...}``.

    Local GGUF names carry their quantization and parameter count in the file
    name ('KTS-Bilge-9B-Sohbet-Q8_0.gguf' -> Q8_0 + 9B) — the only place that
    metadata exists before the header is read. Pure + never raises.
    """
    s = str(model_id or "").strip()
    quant = ""
    m = _TIER2_QUANT_RE.search(s)
    if m:
        quant = m.group(1).upper()
    size_hint = ""
    m = _TIER2_SIZE_RE.search(s)
    if m:
        size_hint = f"{m.group(1)}{m.group(0)[len(m.group(1)):].strip().upper()}"
    return {"quant": quant, "size_hint": size_hint}


def _tier2_gguf_path_for(model_id: str) -> str | None:
    """On-disk GGUF file for one target id (None when there is no such file).

    Target ids are canonical FILE NAMES, so the file is looked up under the
    project ``models/`` dir; an id that is itself an existing path (absolute or
    relative — e.g. a target built before canonicalization) resolves directly.
    Missing/unreadable locations degrade to None (the profiler logs a warning
    and skips header evidence — never raises).

    Display-label cleanup + split-shard fallback (2026-12-24): the ``(N parts)``
    / ``(40.23 GB)`` / ``[HF Cache]`` labels are stripped first, and an id that
    names no file on disk still resolves to the FIRST SHARD of a multi-part GGUF
    under ``models/`` (``<base>.gguf`` -> ``<base>-00001-of-0000N.gguf``) — the
    file the HF-cache scanner groups parts under — so the GGUF header leg and
    ``_tier2_hub_repo_for`` keep working for split quantizations.
    """
    mid = mp.strip_gguf_display_labels(str(model_id or "").strip())
    if not mid:
        return None
    try:
        direct = Path(mid)
        if direct.is_file():
            return str(direct)
        candidate = BASE_DIR / "models" / Path(mid).name
        if candidate.is_file():
            return str(candidate)
        # Split-shard fallback: "<base>.gguf" (with or without a shard suffix)
        # -> the first shard "<base>-00001-of-*.gguf" when one exists on disk.
        stem = _SPLIT_SHARD_SUFFIX_RE.sub("", candidate.name)
        if stem.lower().endswith(".gguf"):
            stem = stem[: -len(".gguf")]
        if stem:
            for shard in sorted((BASE_DIR / "models").glob(f"{stem}-00001-of-*.gguf")):
                return str(shard)
        return None
    except (OSError, ValueError):
        return None


def _tier2_hub_repo_for(model_id: str, hf_token: str | None = None) -> str:
    """Official Hugging Face repo id behind one local-GGUF target — "" when unknown.

    A bare file name (``KTS-Bilge-9B-Sohbet-Q8_0.gguf``) is not an ``org/repo``
    id, yet its official Hub repo ships the ``README.md`` / tags the judge prompt
    lives on. :func:`mp.resolve_hf_repo_for_gguf` recovers it: the ON-DISK file
    when one exists (:func:`_tier2_gguf_path_for` — the GGUF header's
    ``general.repo_url`` is authoritative and costs zero network), else the bare
    file name (quant-stripped Hub search). Best-effort by contract (convention
    #8): offline / unmatched / ANY exception -> ``""``, so the worker simply
    keeps its :func:`_tier2_synthetic_card` fallback — discovery is an
    enrichment, never a failure mode.
    """
    mid = str(model_id or "").strip()
    if not mid:
        return ""
    try:
        resolved = mp.resolve_hf_repo_for_gguf(
            _tier2_gguf_path_for(mid) or mid, hf_token=hf_token
        )
    except Exception:
        return ""
    return str(resolved or "").strip()


def _tier2_profile_for(model_id: str) -> dict:
    """Tier-1 profile for one Tier-2 target — cache FIRST, recompute only on a miss.

    Cache-first is a correctness rule, not an optimization: the profiler section
    profiled a local GGUF file WITH its header evidence (``gguf_path`` ->
    ``gguf_info``), while a bare ``mp.profile_model(<file name>)`` recompute
    would drop that evidence and OVERWRITE the richer cached entry. The miss
    path therefore re-resolves the GGUF file (:func:`_tier2_gguf_path_for`) and
    recomputes WITH the header evidence too — offline (``allow_network=False``
    default) and never losing ``gguf_info``. Never raises (convention #8) — an
    unusable profile degrades to ``{}`` and the synthetic card simply carries
    fewer details.
    """
    mid = str(model_id or "").strip()
    if not mid:
        return {}
    try:
        cached = mp.get_cached_profile(mid)
        if isinstance(cached, dict) and cached:
            return cached
        fresh = mp.profile_model(mid, gguf_path=_tier2_gguf_path_for(mid))
        return fresh if isinstance(fresh, dict) else {}
    except Exception:
        return {}


def _tier2_synthetic_card(model_id: str, profile: dict | None = None) -> str:
    """Clean synthetic model card for a model with NO Hub README (local GGUF et al.).

    Built from the Tier-1 profile's offline evidence — ``specialty_label`` /
    ``confidence``, ``specialty_scores``, ``hf_languages``, ``detected_benchmarks``,
    ``evidence_sources``, the recommended datasets and the GGUF filename /
    quantization / architecture / size metadata — and handed to the VERY SAME
    judge prompt as a real README, so a local GGUF model gets the full Tier-2
    capability + recommended-test-suite analysis. Pure function (unit-tested,
    never raises): every field is optional and a nearly empty profile still
    yields a usable card.
    """
    prof = profile if isinstance(profile, dict) else {}
    mid = str(model_id or prof.get("model_id") or "").strip() or "unknown"
    facts = _tier2_file_facts(mid)
    gguf_info = prof.get("gguf_info") if isinstance(prof.get("gguf_info"), dict) else {}

    def _num(value: Any) -> float | None:
        return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None

    specialty = " ".join(str(prof.get("specialty_label") or prof.get("specialty") or "").split())
    conf = _num(prof.get("confidence"))
    scores = prof.get("specialty_scores") if isinstance(prof.get("specialty_scores"), dict) else {}
    langs = [str(x).strip() for x in (prof.get("hf_languages") or []) if str(x).strip()]
    benchmarks = [str(x).strip() for x in (prof.get("detected_benchmarks") or []) if str(x).strip()]
    evidence = [str(x).strip() for x in (prof.get("evidence_sources") or []) if str(x).strip()]
    datasets = [
        str((rec or {}).get("dataset_id") or "").strip()
        for rec in (prof.get("recommended_datasets") or [])
        if isinstance(rec, dict) and str((rec or {}).get("dataset_id") or "").strip()
    ]

    lines = [
        f"# {mid}",
        "",
        "_No Hugging Face Hub README exists for this model, so this card is "
        "synthesized from the offline Tier-1 profiler evidence._",
        "",
        "## Model file",
        f"- File name: `{Path(mid).name or mid}`",
    ]
    if facts["quant"]:
        lines.append(f"- Quantization: `{facts['quant']}`")
    for key, label in (("architecture", "Architecture"), ("size_label", "Size label")):
        value = " ".join(str(gguf_info.get(key) or "").split())
        if value:
            lines.append(f"- {label}: `{value}`")
    if facts["size_hint"] and not str(gguf_info.get("size_label") or "").strip():
        lines.append(f"- Size hint (from file name): `{facts['size_hint']}`")
    params = _num(gguf_info.get("parameter_count"))
    if params and params > 0:
        lines.append(f"- Parameters: {int(params):,}")
    size_gb = _num(gguf_info.get("size_gb"))
    if size_gb and size_gb > 0:
        lines.append(f"- File size: {size_gb:.1f} GB")

    lines += ["", "## Detected capability (Tier-1, offline taxonomy scoring)"]
    if specialty:
        head = f"- Detected specialty: {specialty}"
        lines.append(f"{head} (confidence {conf * 100:.0f}%)" if conf is not None else head)
    if scores:
        top = sorted(scores.items(), key=lambda kv: -float(kv[1]))[:8]
        lines.append(
            "- Specialty scores: "
            + " · ".join(f"`{k}` {float(v):.2f}" for k, v in top if float(v) > 0)
        )
    if langs:
        lines.append("- HF languages: " + ", ".join(f"`{x}`" for x in langs[:8]))
    if benchmarks:
        lines.append("- Detected benchmarks: " + ", ".join(f"`{x}`" for x in benchmarks[:8]))
    if evidence:
        lines.append("- Evidence sources: " + ", ".join(f"`{x}`" for x in evidence))
    if datasets:
        lines.append(
            "- Tier-1 recommended HF datasets: " + ", ".join(f"`{d}`" for d in datasets[:6])
        )
    lines += [
        "",
        "Score this model from the evidence above: it is a real offline profile, "
        "not a marketing model card, so treat the detected specialty and the "
        "benchmark / language signals as the authoritative capability evidence.",
    ]
    return "\n".join(lines)


def _tier2_button_label(n_targets: int) -> str:
    """Unified trigger copy: singular for <2 targets, "Both Models" for >=2.

    Pure helper (unit-tested): the label NEVER reverts to the singular form as
    the target count grows — 0/1 -> "✨ Analyze Model Card with LLM",
    2+ -> "✨ Analyze Both Models with LLM".
    """
    return (
        "✨ Analyze Both Models with LLM"
        if int(n_targets or 0) >= 2
        else "✨ Analyze Model Card with LLM"
    )


def _tier2_progress_text(done: int, total: int, stage: str, lang: str) -> str:
    """Convention-#1 progress copy for ONE unified Tier-2 worker tick (TR/EN).

    The poller feeds this straight into ``render_progress_bar``: the sequential
    ``Model i/n`` counter + the localized stage copy (``_TIER2_STAGE_TEXT``).
    ``done`` counts the models ALREADY completed, so the CURRENT model reads
    ``min(done, n-1) + 1`` — the ticks run ``Model 1/2`` -> ``Model 2/2`` as
    the worker moves A -> B, and ``Model 1/1`` in ``single`` mode. Unknown
    stages degrade to the analyze copy (never raise — convention #8).
    """
    n = max(int(total or 0), 1)
    current = min(max(int(done or 0), 0), n - 1) + 1
    entry = _TIER2_STAGE_TEXT.get(str(stage or "").strip().lower()) or _TIER2_STAGE_TEXT["analyze"]
    copy = entry["tr"] if mp.normalize_lang(lang) == "tr" else entry["en"]
    return f"🧠 Model {current}/{n} — {copy}"


def _tier2_fraction(done: int, total: int, stage: str | None = None) -> float:
    """Monotonic overall progress [0, 1]: completed models + the stage weight.

    ``_TIER2_STAGE_WEIGHTS`` splits one model's slice (fetch < analyze), so the
    bar never goes backwards: ``(done + weight(stage)) / total`` clamped to
    [0, 1]. Junk inputs degrade safely (``total<=0`` -> n=1; done clamped).
    """
    n = max(int(total or 0), 1)
    d = float(max(0, min(int(done or 0), n)))
    w = float(_TIER2_STAGE_WEIGHTS.get(str(stage or ""), 0.0))
    w = max(0.0, min(1.0, w))
    return max(0.0, min(1.0, (d + w) / n))


def _tier2_worker(state: dict, ctx: dict) -> None:
    """Unified Tier-2 worker — runs inside the DAEMON thread (script thread polls).

    Writes ONLY into the plain ``state`` dict (the poller reads it between
    reruns) and NEVER touches ``st.session_state`` or calls any Streamlit
    element function — the Arena probe contract. Everything UI-facing (the
    resolved judge client + model, the UI language, the HF token, the ordered
    targets) was captured on the script thread in ``ctx`` by
    :func:`_start_tier2_job`.

    The targets run SEQUENTIALLY (Model A then Model B). Cancellation
    (convention #2): ``stop_check = make_stop_check(state["stop_event"])``
    gates EVERY boundary (between models, between fetch and judge call) AND is
    forwarded to ``mp.analyze_and_cache(should_stop=...)`` for token-level
    stops; a ``RunStopped`` escaping the core marks the job cancelled. Each
    COMPLETED model is persisted immediately (``mp.cache_profile``), so a
    mid-run ⏹️ keeps everything already analyzed on disk and skips the rest —
    the partial-result guarantee the old per-card buttons never had.

    Model-card resolution (2026-12-22 UX fix, Hub-README upgrade 2026-12-23):
    every target gets a card, no matter its source. An HF repo id contributes
    its Hub ``README.md``; a LOCAL GGUF target contributes the REAL Hub
    ``README.md`` of its official repo whenever :func:`_tier2_hub_repo_for`
    discovers one (GGUF header ``general.repo_url`` first, quant-stripped Hub
    search second); endpoint models, GGUF files the Hub does not know and Hub
    READMEs that are missing or unfetchable fall back to
    :func:`_tier2_synthetic_card` — a clean card built from the Tier-1 profile
    — so the judge prompt is identical for both and a local Model B is analyzed
    exactly like a Hub one. The cache KEY is ALWAYS the canonical file name
    (:func:`_canonical_model_key`) whichever card text the judge saw, so the
    result renders in Model B's column on rerun.
    """
    targets = list(ctx.get("targets") or [])
    n = len(targets)
    lang = str(ctx.get("lang") or "tr")
    hf_token = ctx.get("hf_token") or None
    client = ctx.get("client")
    # 🖥️ Local-model judge (2026-12-24 unification task): the spec captured by
    # ``_start_tier2_job`` becomes an OpenAI-SDK-shaped client over the
    # BUILT-IN runner inside the try block below; ``local_client`` is closed
    # (guarded) in the finally — the runner's ``close()`` is a safety no-op
    # (every create() cleans up its own server process / weights).
    runner_spec = ctx.get("runner_spec")
    local_client = None
    model_name = str(ctx.get("model_name") or "")
    stop_event = state.get("stop_event")
    stop_check = make_stop_check(stop_event)
    done_n = 0
    notes: list[str] = []
    status = "stopped" if stop_event is not None and stop_event.is_set() else "completed"

    def _tick(stage: str, label: str) -> None:
        state["stage"] = stage
        state["progress"] = _tier2_fraction(done_n, n, stage)
        state["status"] = f"{_tier2_progress_text(done_n, n, stage, lang)} · {label}"
        state["current_label"] = label

    try:
        if runner_spec:
            local_client = LocalRunnerJudgeClient(
                runner_spec,
                server_bin=ctx.get("server_bin"),
                hf_token=ctx.get("hf_token", ""),
                should_stop=stop_check,
                max_tokens=TIER2_LOCAL_MAX_TOKENS,
            )
            client = local_client
        for idx, tgt in enumerate(targets, start=1):
            # Defensive canonicalization: targets normally arrive canonical from
            # ``_tier2_targets``, but a full-path id here would cache the
            # analysis under the PATH while the profiler section reads the FILE
            # NAME — the Model B Tier-2 card would never render (2026-12-22
            # root-cause fix).
            model_id = _canonical_model_key((tgt or {}).get("model_id"))
            label = str((tgt or {}).get("label") or model_id or f"target #{idx}")
            if not model_id:
                # Never fail SILENTLY: an unusable target is surfaced as a note
                # (rendered below the Tier-2 panel via ``eval2_tier2_notes``).
                notes.append(f"{label}: empty model id — skipped")
                continue
            # ⏹️ gate BETWEEN models: a cancel lands BEFORE the next model's
            # fetch/judge call — the completed models stay cached on disk.
            if stop_check():
                status = "stopped"
                break
            _tick("fetch", label)
            readme: str | None = None
            if mp.is_hf_repo_id(model_id):
                try:
                    readme = mp.fetch_readme_text(model_id, hf_token=hf_token)
                except RunStopped:
                    raise  # user's ⏹️ — the outer handler marks the job cancelled
                except Exception as exc:
                    logger.warning(
                        "Tier-2 README fetch failed for %r: %s: %s", model_id, type(exc).__name__, exc
                    )
            elif str(model_id).lower().endswith(".gguf"):
                # Local-GGUF Hub discovery (2026-12-23): a bare file name is not
                # an ``org/repo`` id, but the OFFICIAL repo behind it ships the
                # real model card. ``_tier2_hub_repo_for`` recovers it (GGUF
                # header first, quant-stripped Hub search second; "" offline or
                # unmatched — endpoint model names never reach this branch) and
                # its README.md then goes to the judge exactly like a Hub
                # model's. The cache KEY stays the canonical file name either
                # way — only the card text changes.
                hub_repo = _tier2_hub_repo_for(model_id, hf_token)
                if hub_repo:
                    try:
                        readme = mp.fetch_readme_text(hub_repo, hf_token=hf_token)
                    except RunStopped:
                        raise  # user's ⏹️ — the outer handler marks the job cancelled
                    except Exception as exc:
                        logger.warning(
                            "Tier-2 Hub README fetch failed for %r (repo %r): %s: %s",
                            model_id, hub_repo, type(exc).__name__, exc,
                        )
                    # base_model card fallback (2026-12-24): a quantization repo
                    # (``unsloth/Qwen4-35B-A3B-GGUF``) ships llama.cpp usage notes,
                    # not capabilities — when its metadata declares an upstream
                    # ``base_model`` (``Qwen/Qwen4-35B-A3B``), the UPSTREAM card is
                    # merged in (memoized fetches; the helper never raises) so the
                    # judge summarizes the REAL model capabilities.
                    try:
                        card_meta = mp.fetch_hf_metadata(hub_repo, hf_token=hf_token)
                        _, readme, _base_repo = mp.merge_base_model_evidence(
                            card_meta, readme, hub_repo=hub_repo, hf_token=hf_token
                        )
                    except RunStopped:
                        raise  # user's ⏹️ — the outer handler marks the job cancelled
                    except Exception as exc:
                        logger.warning(
                            "Tier-2 base_model enrichment failed for %r (repo %r): %s: %s",
                            model_id, hub_repo, type(exc).__name__, exc,
                        )
            if not str(readme or "").strip():
                # No Hub card to send (endpoint model, a local GGUF the Hub does
                # not know / whose README is missing or unfetchable): analyze the
                # Tier-1-derived synthetic card instead — never skip the model,
                # never fail the whole job because ONE source was unavailable.
                readme = _tier2_synthetic_card(model_id, _tier2_profile_for(model_id))
            if stop_check():
                status = "stopped"
                break
            _tick("analyze", label)
            error_out: dict = {}
            profile = None
            try:
                profile = mp.analyze_and_cache(
                    model_id, readme,
                    client=client, model_name=model_name,
                    lang=lang, error_out=error_out, should_stop=stop_check,
                )
            except RunStopped:
                raise  # judge call aborted mid-flight — nothing partial is persisted
            except Exception as exc:
                error_out.setdefault("reason", f"{type(exc).__name__}: {str(exc)[:160]}")
            stopped_now = stop_check()
            if isinstance(profile, dict) and profile:
                # Persist IMMEDIATELY per completed model (disk-first cache) —
                # even when the stop landed right at the finish line.
                mp.cache_profile(profile, mp.PROFILE_CACHE_FILE)
                done_n += 1
                state["done_n"] = done_n
            elif not stopped_now:
                reason = str(error_out.get("reason") or "").strip()
                notes.append(f"{label}: {reason or 'no usable analysis result'}")
            if stopped_now:
                status = "stopped"
                break
    except RunStopped:
        state["cancelled"] = True
        status = "stopped"
    except Exception as exc:
        state["error"] = str(exc)
        state["exc_type"] = type(exc).__name__
        status = "error"
    finally:
        if local_client is not None:
            try:
                local_client.close()  # guarded — never mask the worker's own result
            except Exception:  # pragma: no cover — defensive
                logger.warning("Tier-2 LocalRunnerJudgeClient.close() raised", exc_info=True)
        state["notes"] = notes
        state["done_n"] = done_n
        state["status_final"] = status
        state["done"] = True


def _start_tier2_job(targets: list[dict], judge: dict) -> None:
    """Queue the unified Tier-2 job + launch the sequential daemon worker.

    Script-thread ONLY: captures everything the worker needs (the resolved
    judge client + model, the UI language, the HF token) into the plain-dict
    ``ctx``/``state`` pair, stamps the watchdog start (``t0``), starts the
    daemon thread and reruns — from the next script run the poller
    (``_render_tier2_progress``) takes over.
    """
    lang = _active_ui_lang()
    stop_event = threading.Event()
    state: dict = {
        "active": True,
        "stop_event": stop_event,
        "thread": None,
        "status": "",            # latest localized tick (worker writes)
        "progress": 0.0,         # latest monotonic fraction (worker writes)
        "stage": "",             # latest stage key (worker writes)
        "current_label": "",     # model the worker is on (worker writes)
        "done_n": 0,             # completed models (worker writes)
        "notes": [],             # per-model failure reasons (worker writes)
        "cancelled": False,      # RunStopped escaped the core (worker writes)
        "error": "",             # unexpected worker crash (worker writes)
        "exc_type": "",          # crash type name (worker writes)
        "status_final": "",      # completed / stopped / error (worker writes)
        "done": False,           # worker finished (worker writes)
        "t0": time.monotonic(),  # wall-clock watchdog stamp (this function)
        "timed_out": False,      # watchdog expiry flag (the poller writes)
    }
    st.session_state["eval2_tier2_job"] = {
        "targets": [dict(t) for t in targets],
        "judge_model": str(judge.get("model") or ""),
        "judge_label": str(judge.get("label") or ""),
        "lang": lang,
    }
    st.session_state["eval2_tier2_state"] = state
    st.session_state["eval2_tier2_notes"] = None
    # 🖥️ Local-model judge (2026-12-24 unification task): the picker returns
    # ``client=None`` + a ``runner_spec``; the worker builds the
    # LocalRunnerJudgeClient from it (server_bin resolved HERE on the script
    # thread — session_state is never touched from the daemon).
    runner_spec = judge.get("runner_spec")
    ctx = {
        "targets": [dict(t) for t in targets],
        "lang": lang,
        "client": judge.get("client"),
        "runner_spec": runner_spec,
        "server_bin": str(_server_bin()) if runner_spec else None,
        "model_name": str(judge.get("model") or ""),
        "hf_token": str(st.session_state.get("hf_token", "") or "").strip() or None,
    }
    th = threading.Thread(target=_tier2_worker, args=(state, ctx), daemon=True)
    state["thread"] = th
    # "missing ScriptRunContext!" noise fix (2026-12-23): attach the script
    # thread's context BEFORE start() — attach-only; the worker still writes
    # ONLY plain state dicts + disk caches (never st.session_state / st.*).
    _attach_script_run_ctx(th)
    th.start()
    st.rerun()


def _render_tier2_progress(state: dict) -> None:
    """Live progress + ⏹️ cancel for the unified Tier-2 job (script-thread poller).

    The same poll-the-plain-dict contract Arena's probe/bulk-judge use:

    * the **⏹️ İptal Et / ⏹️ Cancel** button (key ``eval2_tier2_cancel``)
      renders BEFORE the poll loop so the click is consumed on this very run —
      setting ``state['stop_event']`` is its ONLY job (the worker's
      ``make_stop_check`` turns it into a clean abort at the next boundary);
    * a convention-#1 ``render_progress_bar`` mirrors the worker's latest tick
      (``Model i/n`` + TR/EN stage copy + model label) and monotonic fraction;
    * a wall-clock watchdog (``_TIER2_WATCHDOG_SEC``) expires a wedged worker:
      stop_event set + ``timed_out`` flag -> the timeout finalize (the daemon
      thread dies with the process; its late state writes go nowhere).
    """
    tr = _active_ui_lang() == "tr"
    p = st.empty()
    cancel_label = "⏹️ İptal Et" if tr else "⏹️ Cancel"
    if not state.get("done") and st.button(
        cancel_label,
        key="eval2_tier2_cancel",
        width="stretch",
        help=(
            "Tier-2 model kartı analizlerini durdur — tamamlanan modeller önbellekte kalır"
            if tr
            else "Stop the Tier-2 model-card analyses — completed models stay cached"
        ),
    ):
        state["stop_event"].set()
    t0 = float(state.get("t0") or time.monotonic())
    while True:
        if state.get("done"):
            break
        # Wall-clock watchdog: never let a wedged judge call keep this loop alive.
        if not state.get("timed_out") and (time.monotonic() - t0) > _TIER2_WATCHDOG_SEC:
            state["stop_event"].set()
            state["timed_out"] = True
            break
        frac = float(state.get("progress") or 0.0)
        text = str(state.get("status") or "").strip() or (
            "🧠 Tier-2 hazırlanıyor ..." if tr else "🧠 Preparing Tier-2 ..."
        )
        render_progress_bar(p, frac, text)
        time.sleep(_TIER2_POLL_SEC)
        st.rerun()
    _finalize_tier2(state)


def _finalize_tier2(state: dict) -> None:
    """Script-thread finalize for the unified Tier-2 job (the worker is done).

    Purges ``eval2_tier2_job`` + ``eval2_tier2_state``, carries the per-model
    failure reasons across the finalize ``st.rerun()`` via
    ``eval2_tier2_notes`` (the contract in ``_init_state``) and flashes the
    localized outcome. Cancel/timeout keep everything already cached on disk.
    """
    job = st.session_state.get("eval2_tier2_job")
    job = job if isinstance(job, dict) else {}
    total = max(len(job.get("targets") or []), 1)
    done_n = int(state.get("done_n") or 0)
    notes = [str(x).strip() for x in (state.get("notes") or []) if str(x).strip()]
    tr = _active_ui_lang() == "tr"
    st.session_state["eval2_tier2_job"] = None
    st.session_state["eval2_tier2_state"] = None
    st.session_state["eval2_tier2_notes"] = notes or None
    if state.get("timed_out"):
        _flash(
            (f"⏱️ Tier-2 analizi zaman aşımına uğradı — worker durduruldu "
             f"({done_n}/{total} model önbellekte).")
            if tr
            else (f"⏱️ Tier-2 analysis timed out — the worker was stopped "
                  f"({done_n}/{total} model(s) cached).")
        )
    elif state.get("cancelled") or str(state.get("status_final") or "") == "stopped":
        _flash(
            (f"⏹ Tier-2 analizi durduruldu — {done_n}/{total} model önbelleğe alındı; "
             "kalanlar atlandı.")
            if tr
            else (f"⏹ Tier-2 analysis stopped — {done_n}/{total} model(s) cached; "
                  "the rest were skipped.")
        )
    elif str(state.get("error") or "").strip():
        st.session_state["eval2_error_msg"] = (
            f"Tier-2 analysis failed: {state.get('exc_type') or 'Error'}: {state['error']}"
        )
    elif done_n and not notes:
        _flash(
            (f"✨ {done_n} model kartı analizi önbelleğe alındı (Tier 2 — {done_n}/{total}).")
            if tr
            else (f"✨ {done_n} model-card analysis(es) cached (Tier 2 — {done_n}/{total}).")
        )
    elif done_n:
        _flash(
            (f"✨ {done_n}/{total} model kartı analizi önbelleğe alındı (Tier 2) — "
             "bazıları başarısız (notlar aşağıda).")
            if tr
            else (f"✨ {done_n}/{total} model-card analysis(es) cached (Tier 2) — "
                  "some failed (notes below).")
        )
    else:
        _flash(
            ("⚠️ Tier-2 analizi sonuç üretmedi — jury yapılandırmasını kontrol edin.")
            if tr
            else ("⚠️ Tier-2 analysis produced no result — check the judge configuration.")
        )
    if notes:
        tail = f" (+{len(notes) - 2} more)" if len(notes) > 2 else ""
        st.session_state["eval2_error_msg"] = "Tier-2 — " + " | ".join(notes[:2]) + tail
    st.rerun()


def _render_tier2_panel(targets: list[dict]) -> None:
    """The ONE unified Tier-2 panel: judge picker + trigger — or the live poller.

    ``ab`` mode calls this ONCE BELOW the two Tier-1 columns AND the merged
    recommendation list (ONE shared judge picker on ``_TIER2_JUDGE_SLOT`` — the
    old per-slot ``eval2_tier2_a``/``_b`` buttons are gone); ``single`` mode
    calls it under the profile stats. While the job is active the panel degrades
    to the poller (cancel + progress bar + watchdog) until
    :func:`_finalize_tier2` takes over.

    Placement matters (2026-12-22 UX fix): the poller BLOCKS this script run
    (``time.sleep`` + ``st.rerun()`` until the worker finishes), so everything
    it should stay visible for must already be rendered ABOVE it — which is why
    the Tier-1 Model A / Model B cards (and the merged recs) come first.
    (2026-12-23: the cached Tier-2 result expanders render BELOW this panel in
    a dedicated result row — while the poller blocks they are intentionally
    off-screen; the finalize rerun brings the fresh results back.)
    """
    st.markdown(_TIER2_PANEL_HEADLINE)
    job = st.session_state.get("eval2_tier2_job")
    state = st.session_state.get("eval2_tier2_state")
    if isinstance(job, dict) and isinstance(state, dict) and state.get("active"):
        _render_tier2_progress(state)  # polls until done, then finalizes (reruns)
        return
    if isinstance(job, dict) or isinstance(state, dict):
        # Stale job/state without an active worker -> clean up (convention #8).
        st.session_state["eval2_tier2_job"] = None
        st.session_state["eval2_tier2_state"] = None
    if not targets:
        st.caption(
            "✨ Tier-2 model-card analysis needs a resolved model — pick Model A (and "
            "Model B in ``ab`` mode) above; every source works (HF repo id, local "
            "GGUF, OpenAI-compatible endpoint)."
        )
        _render_tier2_notes()
        return
    judge = _tier2_judge_target(_TIER2_JUDGE_SLOT)
    if judge is None:
        # _tier2_judge_target already rendered the missing-config caption.
        _render_tier2_notes()  # a previous job's failure notes must still surface
        return
    n = len(targets)
    names = ", ".join(f"`{t.get('model_id')}`" for t in targets)
    if st.button(
        _tier2_button_label(n),
        key="eval2_tier2_run",
        type="primary",
        width="stretch",
        help=(
            f"Sends the model card of {names} to the active judge for a structured "
            "capability analysis — the Hugging Face README.md when the repo has one, "
            "a Tier-1-derived card for local GGUF / endpoint models (no Hub page). "
            "Models run SEQUENTIALLY and each completed model is cached immediately "
            "(a ⏹️ cancel keeps the finished ones). Smart truncation: full text when "
            "≤ 15,000 chars, otherwise first 10,000 + last 5,000. Free text follows "
            "the UI language (TDK-strict Turkish for TR). Results are cached per "
            "model + UI language in .cache/model_profiles.json."
        ),
    ):
        _start_tier2_job(targets, judge)
    _render_tier2_notes()  # below the panel: the finalize contract's render side


def _render_tier2_notes() -> None:
    """Surface the worker's per-model failure/skip notes BELOW the Tier-2 panel.

    ``_finalize_tier2`` parks the notes in ``eval2_tier2_notes`` and flashes
    "notes below" — this is the render side of that contract. The key used to
    be written but NEVER read, so a failed or skipped model (e.g. a local GGUF
    Model B whose judge call errored) vanished silently while the panel claimed
    success. One localized ``st.warning`` per note, consumed on render (the
    app's flash pattern — the top ``eval2_error_msg`` banner still carries the
    truncated copy).
    """
    notes = st.session_state.get("eval2_tier2_notes")
    if not isinstance(notes, list) or not notes:
        return
    st.session_state["eval2_tier2_notes"] = None  # consume once
    tr = _active_ui_lang() == "tr"
    head = "⚠️ Tier-2 analizi" if tr else "⚠️ Tier-2 analysis"
    for note in notes:
        note = " ".join(str(note or "").split())
        if note:
            st.warning(f"{head} — {note}")


def _render_profiler_section(
    spec_a: dict | None, spec_b: dict | None, *, is_ab: bool
) -> tuple[dict | None, dict | None]:
    """Render the Tier-1 Model Profile section → ``(profile_a, profile_b)``.

    ``single`` mode renders ONE attributed card (a ``Model: <label>`` sub-caption
    under the heading): stats, recommendations, the UNIFIED Tier-2 panel, the
    model's cached Tier-2 expander (directly below the panel) and — whenever the
    model carries cached Tier-2 dataset recommendations — the Tier-2 merged
    recommendation section below that expander. ``ab`` mode profiles BOTH specs
    and renders them side by side in two columns plus one merged recommendation
    list, with the ONE Tier-2 panel below them and BOTH models' cached Tier-2
    expanders in a dedicated 2-column RESULT ROW directly below the panel
    (per-model header/footer attribution), followed by the SAME merged
    "Recommended HF datasets — Model Profile Tier 2 (merged)" section below the
    result row (only the profiles whose Tier-2 analysis ran contribute). When
    only one of the two ``ab`` specs resolves to a model id (fresh clone / empty
    selector / profiling failure) the section degrades to a single attributed
    card instead of drawing an empty half-column.

    Render order (2026-12-22 UX fix + 2026-12-23 layout fix), top to bottom in
    ``ab`` mode: Tier-1 Model A / Model B cards + merged HF-dataset
    recommendations FIRST, the unified Tier-2 panel in the MIDDLE, and the
    cached Tier-2 result expanders LAST. The panel's progress poller blocks
    this script run until the worker finishes, so a panel ABOVE the cards used
    to wipe both Tier-1 cards off screen for the whole analysis — and the
    expanders used to sit INSIDE the Tier-1 columns, ABOVE the panel that
    produces them (results appearing before the "Analyze" button — upside
    down). Now the cards stay visible throughout the analysis, and results
    only ever render BELOW the control panel that produced them.

    Returns the profiles so the caller can feed ``mp.to_meta_profile`` into
    ``run_evaluation``'s ``model_*_meta`` — exactly like the old per-card helper.
    """
    profile_a, model_id_a = _profile_spec(spec_a)
    profile_b, model_id_b = _profile_spec(spec_b) if is_ab else (None, "")
    if not model_id_a and not model_id_b:
        return profile_a, profile_b  # nothing to profile -> no section at all

    st.markdown(_PROFILER_HEADLINE)
    label_a = _spec_label(spec_a, model_id_a)
    label_b = _spec_label(spec_b, model_id_b)

    if not (is_ab and profile_a and profile_b):
        # single mode — or an ``ab`` run whose other half has no usable profile.
        pick = next(
            (
                cand for cand in (
                    (profile_a, model_id_a, label_a),
                    (profile_b, model_id_b, label_b),
                ) if cand[0] is not None
            ),
            None,
        )
        if pick is None:
            return profile_a, profile_b
        profile, model_id, label = pick
        st.caption(f"Model: {label}")  # explicit attribution (the whole point)
        _render_profile_stats(profile)
        _render_single_recs(profile)
        _render_tier2_panel(_tier2_targets(model_id, "", is_ab=False))
        _render_llm_analysis(profile, label)
        # Tier-2 merged dataset recommendations (2026-12-23): directly below
        # the cached Tier-2 expander — renders only when this model carries
        # cached Tier-2 dataset recommendations.
        _render_tier2_recs_section(profile, None, is_ab=False)
        return profile_a, profile_b

    # Tier-1 cards FIRST (2026-12-22 UX fix): the unified Tier-2 panel — and the
    # progress poller it turns into while a job runs — renders BELOW them, so
    # both Model A and Model B stay on screen for the whole Tier-2 analysis.
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown(f"##### 🅰️ Model A (Baseline): {label_a}")
        _render_profile_stats(profile_a)
    with col_b:
        st.markdown(f"##### 🅱️ Model B (Candidate): {label_b}")
        _render_profile_stats(profile_b)

    st.markdown(_PROFILER_MERGED_HEADLINE)
    _render_merged_recs([("Model A", profile_a), ("Model B", profile_b)])

    # Unified Tier-2 control panel: headline + judge picker + ONE "✨ Analyze..."
    # trigger — or the blocking progress poller (⏹️ cancel) while a job runs.
    _render_tier2_panel(_tier2_targets(model_id_a, model_id_b, is_ab=True))

    # 2026-12-23 layout fix: the cached Tier-2 result expanders render LAST, in
    # a dedicated 2-column row (col_res_a / col_res_b) directly BELOW the panel —
    # results must never appear above the header + Analyze button that produces
    # them. While a job is ACTIVE the panel's poller interrupts this script run
    # before reaching here, so stale expanders stay off-screen for the whole
    # analysis (the Tier-1 cards + merged recs above remain visible); the
    # finalize rerun brings the fresh results back at the bottom.
    col_res_a, col_res_b = st.columns(2)
    with col_res_a:
        _render_llm_analysis(profile_a, label_a)
    with col_res_b:
        _render_llm_analysis(profile_b, label_b)

    # Tier-2 merged dataset recommendations (2026-12-23): the Tier-2
    # counterpart of the merged Tier-1 list above — SAME visual grammar
    # (summary caption + 🟩 Both models / 🔹 Model A/B only badges) — merged
    # ONLY from the profiles whose Tier-2 LLM analysis ran, rendered directly
    # below the two cached Tier-2 expanders it belongs to. Reliable for either
    # or both slots (and whether A and B point to the same or different
    # models): each slot is evaluated independently through ``_tier2_recs_of``.
    _render_tier2_recs_section(profile_a, profile_b, is_ab=True)
    return profile_a, profile_b


# --- Suite configuration (Pillar 3) ---------------------------------------------------
def _cfg_sig(source: str, cfg: dict) -> str:
    blob = json.dumps({"source": source, "cfg": cfg}, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def _prepare_suite(source: str, cfg: dict) -> tuple[list[dict], dict, list[str]]:
    """Build/load the unified suite for the current config → ``(items, suite_info, warnings)``.

    Built-in needs the ``datasets`` package (Dolly is cached locally after the
    first use); HF datasets may stream/download (never crash — ``load_dataset_suite``
    degrades to ``items=[]`` + warnings); uploads parse offline via
    ``parse_uploaded_suite`` (+ ``balanced_sample`` for seeded subsampling).
    """
    _use_cs()  # lazy: core.suites pulls polars; only suite building needs it
    warnings: list[str] = []
    if source == "builtin":
        items = cs.build_default_suite(
            samples_per_category=int(cfg["per_cat"]),
            include_constraints=bool(cfg["inc_constraints"]),
            include_hallucinations=bool(cfg["inc_hallucinations"]),
            seed=int(cfg["seed"]),
        )
        info = cs.build_suite_meta(
            cs.BUILTIN_SUITE_ID, cs.BUILTIN_SUITE_SOURCE, items,
            sample_mode="sample", seed=int(cfg["seed"]),
        )
        return items, info, warnings
    if source == "hf":
        res = cs.load_dataset_suite(
            str(cfg["dataset_id"]),
            sample_mode=str(cfg["mode"]),
            sample_size=int(cfg["n"]),
            seed=int(cfg["seed"]),
        )
        warnings.extend(res.warnings)
        return res.items, res.suite_meta(), warnings
    # custom upload
    parsed = st.session_state.get("eval2_upload_parsed")
    if not isinstance(parsed, dict) or not parsed.get("items"):
        raise ValueError("No uploaded suite available — upload a .jsonl/.csv file first.")
    suite_id = cs.custom_suite_id(parsed["raw"])
    if str(cfg["mode"]) == "sample":
        items = cs.balanced_sample(parsed["items"], int(cfg["n"]), int(cfg["seed"]))
        info = cs.build_suite_meta(
            suite_id, cs.CUSTOM_SUITE_SOURCE, items, sample_mode="sample", seed=int(cfg["seed"])
        )
    else:
        items = list(parsed["items"])
        info = cs.build_suite_meta(suite_id, cs.CUSTOM_SUITE_SOURCE, items, sample_mode="full", seed=None)
    return items, info, warnings


def _get_or_prepare_suite(source: str, cfg: dict) -> tuple[list[dict], dict, list[str]]:
    """Reuse the cached prepared suite when its config signature still matches."""
    sig = _cfg_sig(source, cfg)
    cached = st.session_state.get("eval2_suite")
    if isinstance(cached, dict) and cached.get("sig") == sig and cached.get("items"):
        return list(cached["items"]), dict(cached.get("suite_info") or {}), list(cached.get("warnings") or [])
    items, info, warnings = _prepare_suite(source, cfg)
    st.session_state["eval2_suite"] = {
        "sig": sig, "items": items, "suite_info": info, "warnings": warnings,
    }
    return items, info, warnings


def _render_suite_config(profile_a: dict | None) -> tuple[str, dict, str]:
    """Dataset & sampling widgets → ``(source, cfg, sig)``. Never builds/loads anything."""
    _use_cs()  # lazy: core.suites pulls polars
    source = st.radio(
        "Suite Source",
        ["builtin", "hf", "upload"],
        horizontal=True,
        key="eval2_src",
        format_func=lambda s: {
            "builtin": "🧩 Built-in Multi-Dimensional Suite",
            "hf": "🤗 HF Dataset (catalog + profile picks)",
            "upload": "📁 Upload Custom .jsonl / .csv",
        }[s],
        help="Built-in: Dolly + constraint/hallucination stress. HF: catalog datasets, "
             "profile-recommended ones marked ★. Upload: your own questions.",
    )
    cfg: dict
    if source == "builtin":
        c1, c2, c3 = st.columns(3)
        per_cat = c1.slider("Dolly samples / category (8 cats)", 0, 10, 2, key="eval2_bi_per_cat",
                            help="Reference-backed Dolly prompts sampled from each of the 8 task categories.")
        inc_c = c2.checkbox("Constraint Stress (5)", value=True, key="eval2_bi_constraints",
                            help="Deterministic rule-validated prompts (JSON-only, bullet counts, word limits, banned words).")
        inc_h = c3.checkbox("Hallucination Stress (3)", value=True, key="eval2_bi_halluc",
                            help="Unanswerable / false-premise prompts (refusal + fact-correction checks).")
        seed = int(st.number_input("Sampling seed", 0, 2**31 - 1, 42, key="eval2_bi_seed"))
        cfg = {"per_cat": int(per_cat), "inc_constraints": bool(inc_c),
               "inc_hallucinations": bool(inc_h), "seed": seed}
        st.caption("The built-in suite is always a seeded **balanced sample** (meta `sample_mode='sample'`).")
    elif source == "hf":
        entries = cs.list_dataset_entries()
        by_id = {str(e.get("dataset_id")): e for e in entries}
        rec_entries = cs.datasets_for_profile(profile_a, limit=3) if isinstance(profile_a, dict) else []
        rec_ids = [str(e.get("dataset_id")) for e in rec_entries if str(e.get("dataset_id")) in by_id]
        ordered = [by_id[i] for i in rec_ids] + [e for e in entries if str(e.get("dataset_id")) not in rec_ids]
        options = [str(e.get("dataset_id")) for e in ordered]
        choice = st.selectbox(
            "HF dataset",
            options=options,
            index=0,
            format_func=lambda d: ("★ " if d in rec_ids else "")
            + f"{by_id[d].get('label') or d} — `{d}`",
            key="eval2_hf_ds",
            help="★ = recommended by the Tier-1 profile of Model A (Pillar 2 → Pillar 3 glue).",
        )
        mode = st.radio(
            "Sampling",
            ["sample", "full"],
            horizontal=True,
            key="eval2_hf_mode",
            help="`sample`: seeded balanced sampling (fast smoke/stress runs). `full`: the entire dataset (deep stress; memory-hungry).",
        )
        n = int(st.slider("Sample size", 4, 200, cs.DEFAULT_SAMPLE_SIZE, key="eval2_hf_n",
                          disabled=(mode != "sample"), help="Total questions after balanced sampling."))
        seed = int(st.number_input("Seed", 0, 2**31 - 1, cs.DEFAULT_SEED, key="eval2_hf_seed",
                                   disabled=(mode != "sample")))
        cfg = {"dataset_id": choice, "mode": mode, "n": n, "seed": seed}
        st.caption(
            "ℹ️ Some catalog datasets are **gated** on Hugging Face (e.g. Turkish-MMLU, HumanEval) — "
            "set **HF_TOKEN** in the sidebar; the loader degrades gracefully (e.g. MMLU-TR fallback) "
            "and never crashes on access/network failures."
        )
    else:  # upload
        f = st.file_uploader(
            "Upload `.jsonl` or `.csv`",
            type=["jsonl", "csv"],
            key="eval2_up_file",
            help="UTF-8 file with a `prompt` column/key per row; optional `id`, `category`, `reference`, `rule`.",
        )
        parsed = None
        if f is not None:
            try:
                raw = f.getvalue()
                items = cs.parse_uploaded_suite(f.name, raw)
                parsed = {"name": f.name, "raw": raw, "items": items}
                st.caption(f"Parsed `{f.name}`: **{len(items)}** question(s).")
            except Exception as exc:
                st.error(f"Could not parse `{f.name}`: {exc}")
        st.session_state["eval2_upload_parsed"] = parsed
        mode = st.radio(
            "Sampling",
            ["full", "sample"],
            horizontal=True,
            key="eval2_up_mode",
            help="`full`: every uploaded row. `sample`: seeded balanced subsample across categories.",
        )
        n = int(st.slider("Sample size", 4, 500, 50, key="eval2_up_n", disabled=(mode != "sample")))
        seed = int(st.number_input("Seed", 0, 2**31 - 1, cs.DEFAULT_SEED, key="eval2_up_seed",
                                   disabled=(mode != "sample")))
        cfg = {"file_name": str(getattr(f, "name", "") or ""), "size": int(getattr(f, "size", 0) or 0),
               "mode": mode, "n": n, "seed": seed}
    return source, cfg, _cfg_sig(source, cfg)


def _render_suite_preview(source: str, cfg: dict, sig: str) -> None:
    """Pre-run suite preview (P1#5) + the prepare button + loader warnings."""
    _use_cs()  # lazy: core.suites pulls polars
    import polars as pl  # lazy (cold-start task, 2026-12-23)

    cached = st.session_state.get("eval2_suite")
    fresh = isinstance(cached, dict) and cached.get("sig") == sig and cached.get("items")
    if fresh:
        for w in cached.get("warnings") or []:
            st.warning(f"⚠️ {w}")
    b1, b2 = st.columns([1, 2])
    with b1:
        if st.button("🔍 Prepare Suite & Preview", key="eval2_prepare_btn",
                     disabled=bool(st.session_state["eval2_running"]),
                     help="Builds/loads the suite now and fills the preview below (P1#5). "
                          "Starting the run prepares automatically when this was never done."):
            try:
                items, info, warnings = _prepare_suite(source, cfg)
            except Exception as exc:
                st.error(f"Suite preparation failed: {type(exc).__name__}: {exc}")
                items = None
            if items is not None:
                st.session_state["eval2_suite"] = {
                    "sig": _cfg_sig(source, cfg), "items": items,
                    "suite_info": info, "warnings": warnings,
                }
                if not items:
                    st.error("The prepared suite is EMPTY — adjust the config (gated dataset without access? zero samples?).")
                else:
                    _flash(f"Suite prepared: {len(items)} question(s).")
                    st.rerun()
    with st.expander("🔍 Pre-Run Suite Preview (P1#5)", expanded=bool(not fresh)):
        if not fresh:
            st.caption(
                "Nothing prepared yet for the current config — press **🔍 Prepare Suite & Preview** "
                "to inspect questions, categories and rule types before spending GPU time."
            )
        else:
            if cached.get("sig") != sig:
                st.caption("⚠️ Config changed since this preview was built — prepare again to refresh.")
            pv = cs.preview_suite(cached.get("items"))
            st.caption(
                f"Total: **{pv['total']}** · rule-checked: **{pv['num_with_rule']}** · "
                f"rule types: {', '.join(f'`{r}`' for r in pv['rule_types']) or '—'}"
            )
            p1, p2 = st.columns(2)
            with p1:
                st.markdown("**By test type**\n\n" + "\n".join(
                    f"- `{k}`: {v}" for k, v in (pv["by_test_type"] or {}).items()) or "- —")
            with p2:
                st.markdown("**By category**\n\n" + "\n".join(
                    f"- `{k}`: {v}" for k, v in (pv["by_category"] or {}).items()) or "- —")
            if pv.get("preview"):
                st.dataframe(pl.DataFrame(pv["preview"]), width="stretch", hide_index=True)


# --- View 1: Run New Benchmark ----------------------------------------------------------
def _validate_run_inputs(mode: str, spec_a: dict | None, spec_b: dict | None, server_bin: Path) -> str | None:
    """UI-side fail-fast mirror of ``core.eval_runner._validate_inputs`` (user-friendly text)."""
    _use_erun()  # lazy: core.eval_runs pulls pandas + polars
    if not str((spec_a or {}).get("value") or "").strip():
        return "Please select Model A."
    if mode == erun.MODE_AB and not str((spec_b or {}).get("value") or "").strip():
        return "Please select Model B (A/B Benchmark mode)."
    for name, spec in (("Model A", spec_a), ("Model B", spec_b if mode == erun.MODE_AB else None)):
        if not spec:
            continue
        stype = str(spec.get("type") or "")
        if stype in ("gguf", "hf_gguf") and not server_bin.exists():
            return (
                f"`{server_bin.name}` not found in `tools/` — {name} needs llama-server. "
                "Use **Install / Check** in the sidebar first."
            )
        if stype == "api" and not str(spec.get("base_url") or "").strip():
            return f"{name}: OpenAI-compatible API specs need a base URL."
    return None


def _render_run_view() -> None:
    _use_erun()  # lazy: core.eval_runs (pandas + polars)
    _use_eval_runner()  # lazy: core.eval_runner (rouge_score + eval_runs)
    gguf_files = discover_gguf_models(BASE_DIR / "models")
    server_bin = _server_bin()
    hw = get_hardware_profile()

    mode = st.radio(
        "Execution Mode",
        [erun.MODE_SINGLE, erun.MODE_AB],
        horizontal=True,
        key="eval2_mode",
        format_func=lambda m: (
            "🎯 single — Single Model Audit" if m == erun.MODE_SINGLE else "⚔️ ab — A/B Benchmark"
        ),
        help="**single:** Model A only (ROUGE/EM, rule checks, pointwise judge). "
             "**ab:** Model A (baseline) → VRAM release → Model B (candidate) with diffs, "
             "95% paired bootstrap CI and blind pairwise judge.",
    )
    is_ab = mode == erun.MODE_AB

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Model A (Baseline)", help="Evaluated first across the whole suite; VRAM is fully released before Model B.")
        spec_a = model_selector("Model A", "eval2_a", gguf_files, default_idx=0)
    spec_b = None
    if is_ab:
        with col_b:
            st.subheader("Model B (Candidate)", help="Evaluated second under identical prompts and generation parameters.")
            spec_b = model_selector("Model B", "eval2_b", gguf_files, default_idx=1)

    st.divider()
    # ONE section renderer for both modes: ``single`` -> one attributed card,
    # ``ab`` -> both models side by side + a merged dataset recommendation list.
    profile_a, profile_b = _render_profiler_section(spec_a, spec_b, is_ab=is_ab)

    st.divider()
    st.subheader("🧪 Dataset & Sampling Config")
    source, cfg, sig = _render_suite_config(profile_a)
    _render_suite_preview(source, cfg, sig)

    st.divider()
    is_running = bool(st.session_state["eval2_running"])
    start = False
    if is_running:
        if st.button("⏹ Stop Benchmark", key="eval2_stop_btn", type="primary", width="stretch"):
            # ONLY the event: core.eval_runner owns the stop semantics (P0#3) —
            # partial dirs are deleted, VRAM hygiene runs, meta.json is never written.
            st.session_state["eval2_stop_event"].set()
            st.caption("Stop requested — the run aborts at the next boundary; partial artifacts are discarded (P0#3).")
    else:
        start = st.button("🚀 Start Evaluation Run", key="eval2_start_btn", type="primary", width="stretch")
        if start:
            err = _validate_run_inputs(mode, spec_a, spec_b, server_bin)
            if err:
                st.error(err)
            else:
                try:
                    items, suite_info, _warns = _get_or_prepare_suite(source, cfg)
                except Exception as exc:
                    st.error(f"Suite preparation failed: {type(exc).__name__}: {exc}")
                    items = None
                if items is not None and not items:
                    st.error("Test suite is EMPTY — adjust the suite configuration before running.")
                elif items:
                    max_tok = int(st.session_state.get("max_tokens", hw.default_max_tokens))
                    gen = GenerationConfig(
                        system_prompt=str(st.session_state.get("system_prompt", "") or ""),
                        temperature=float(st.session_state.get("temperature", 0.0)),
                        max_tokens=max_tok,
                        enable_thinking=bool(st.session_state.get("enable_thinking", False)),
                        context_size=recommended_context_size(max_tok, hw),  # convention #4 (tier fields)
                        request_timeout=120.0,
                    )
                    st.session_state["eval2_stop_event"].clear()
                    st.session_state["eval2_running"] = True
                    st.session_state["eval2_job"] = {
                        "mode": mode,
                        "spec_a": spec_a,
                        "spec_b": spec_b if is_ab else None,
                        "suite": items,
                        "suite_info": suite_info,
                        "gen": gen,
                        "server_bin": server_bin,
                        "model_a_meta": (
                            build_model_meta(spec_a, profile=mp.to_meta_profile(profile_a))
                            if isinstance(profile_a, dict) else None
                        ),
                        "model_b_meta": (
                            build_model_meta(spec_b, profile=mp.to_meta_profile(profile_b))
                            if (is_ab and isinstance(profile_b, dict)) else None
                        ),
                    }
                    st.rerun()

    # --- Execution block (synchronous; Stop works via make_stop_check's
    #     queued-rerun polling — the SAME pattern the v1 page and Arena use).
    if st.session_state["eval2_running"] and st.session_state["eval2_job"] is not None:
        job = st.session_state["eval2_job"]
        p = st.empty()
        render_progress_bar(p, 0.0, "Preparing run ...")
        st.info(f"Running **{len(job['suite'])}** questions (mode `{job['mode']}`). "
                "Click **⏹ Stop Benchmark** above to abort — partial runs are never persisted.")
        outcome = None
        try:
            outcome = run_evaluation(
                job["mode"],
                job["spec_a"],
                job["suite"],
                model_b=job["spec_b"],
                runs_dir=erun.RUNS_DIR,  # call-time resolution (test-friendly)
                stop_event=st.session_state["eval2_stop_event"],
                gen=job["gen"],
                server_bin=job["server_bin"],
                models_dir=BASE_DIR / "models",
                tools_dir=BASE_DIR / "tools",
                hf_token=str(st.session_state.get("hf_token", "") or ""),
                suite_info=job["suite_info"],
                model_a_meta=job["model_a_meta"],
                model_b_meta=job["model_b_meta"],
                progress_cb=lambda f, m: render_progress_bar(p, f, m),          # convention #1
                download_cb=lambda m, f: render_progress_bar(p, max(0.0, min(1.0, f)), m),
            )
        except RerunException:
            # Streamlit interrupts the synchronous run when the page reloads /
            # a widget triggers a rerun (2026-12-22 audit, task 2): the signal
            # derives from BaseException — the ``except Exception`` below NEVER
            # catches it. Record the localized stopped flash BEFORE re-raising
            # so the next render shows WHY the run ended; ``finally`` still
            # releases the running flags (the partial-run artifacts stay on
            # disk for the orphan detector, P0#2).
            _flash(_stopped_flash_text(_active_ui_lang()))
            raise
        except Exception as exc:
            # core already cleaned the partial run + ran VRAM hygiene, then re-raised.
            st.session_state["eval2_error_msg"] = f"Benchmark failed: {type(exc).__name__}: {exc}"
        finally:
            st.session_state["eval2_running"] = False
            st.session_state["eval2_job"] = None
        if outcome is not None:
            if outcome.status == "completed":
                st.session_state["eval2_selected_run"] = outcome.run_id
                st.session_state["eval2_pending_view"] = VIEW_RESULTS  # auto-transition
                _flash(f"✅ Run `{outcome.run_id}` completed — saved to `runs/eval/{outcome.run_id}`. Opening results ...")
            elif outcome.status == "stopped":
                _flash("⏹ Benchmark stopped — the partial run was discarded (no meta.json, P0#3) and VRAM was released.")
            else:  # "cancelled" (DownloadCancelled)
                _flash("Benchmark cancelled (download stopped) — partial run discarded, VRAM released.")
        st.rerun()


# --- View 2: Evaluation Run Results -------------------------------------------------------
def _winner_label(report: erep.RunReport, winner: Any) -> str:
    if winner == WINNER_BASE:
        return f"🅰️ {report.label_a} won"
    if winner == WINNER_GGUF:
        return f"🅱️ {report.label_b} won"
    if winner == WINNER_TIE:
        return "🤝 Tie"
    return "—"


def _perf_caption(row: dict, role: str) -> str:
    """One-line perf cells with the explicit ERROR badge (P1#9 — never 0.0 tok/s)."""
    _use_erep()  # lazy: core.eval_report pulls polars
    parts = []
    for lbl, val in erep.perf_metric_pairs(row, role):
        parts.append(f"**{lbl}:** ❌ `{val}`" if val == erep.ERROR_BADGE else f"**{lbl}:** {val}")
    return " · ".join(parts)


def _render_summary_table(report: erep.RunReport) -> None:
    _use_erep()  # lazy: core.eval_report pulls polars
    import polars as pl  # lazy (cold-start task, 2026-12-23)

    st.markdown("#### 📋 Summary Metrics")
    sm = report.summary_metrics if isinstance(report.summary_metrics, dict) else {}
    block_a = sm.get("model_a") if isinstance(sm.get("model_a"), dict) else {}
    pairs_a = erep.summary_metric_pairs(block_a)
    if not pairs_a:
        st.caption("No summary metrics recorded for this run.")
        return
    rows: list[dict] = [{"Metric": lbl, report.label_a: val} for lbl, val in pairs_a]
    if report.is_ab:
        block_b = sm.get("model_b") if isinstance(sm.get("model_b"), dict) else {}
        map_b = dict(erep.summary_metric_pairs(block_b))
        label_b = report.label_b or "Model B"
        for r in rows:
            r[label_b] = map_b.get(r["Metric"], erep.EM_DASH)
        ab = sm.get("ab") if isinstance(sm.get("ab"), dict) else {}
        bits = []
        if ab.get("judge_score_diff") is not None:
            bits.append(f"Judge score diff (B−A): **{ab['judge_score_diff']:+}**")
        if ab.get("rouge1_diff") is not None:
            bits.append(f"ROUGE-1 diff: **{ab['rouge1_diff']:+}**")
        if ab.get("rule_pass_diff_pct") is not None:
            bits.append(f"Rule Pass diff: **{ab['rule_pass_diff_pct']:+}** pp")
        ci = ab.get("bootstrap_ci_95")
        if isinstance(ci, (list, tuple)) and len(ci) == 2:
            bits.append(f"95% paired bootstrap CI: **[{ci[0]}, {ci[1]}]**")
        if bits:
            st.caption(" · ".join(bits))
    st.dataframe(pl.DataFrame(rows), width="stretch", hide_index=True)


def _render_question_row(report: erep.RunReport, row: dict) -> None:
    _use_eval_runner()  # lazy: NOT_JUDGED_REASON lives in core.eval_runner
    tid = str(row.get("id") or "?")
    score_a, score_b = row.get("score_model_a"), row.get("score_model_b")
    if score_a is None and score_b is None:
        badge = "local metrics only"
    elif report.is_ab and score_a is not None and score_b is not None:
        badge = f"A {score_a}/10 · B {score_b}/10 · {_winner_label(report, row.get('winner'))}"
    else:
        badge = f"score {(score_a if score_a is not None else score_b)}/10"
    rule_bits = []
    rp_a = row.get("rule_pass_model_a")
    if rp_a is not None:
        rule_bits.append(f"rule A {'✅' if rp_a else '❌'}")
    if report.is_ab:
        rp_b = row.get("rule_pass_model_b")
        if rp_b is not None:
            rule_bits.append(f"rule B {'✅' if rp_b else '❌'}")
    header = f"[{tid}] ({row.get('test_type') or '?'}/{row.get('category') or '?'}) — {badge}"
    if rule_bits:
        header += " · " + " · ".join(rule_bits)
    with st.expander(header, expanded=False):
        st.markdown(f"**Prompt:**\n\n> {row.get('prompt') or '—'}")
        if row.get("reference"):
            st.caption(f"Reference: {row['reference']}")
        cols = st.columns(2) if report.is_ab else st.columns(1)
        with cols[0]:
            st.markdown(f"**🅰️ {report.label_a}** — {_perf_caption(row, 'model_a')}")
            err_a = str(row.get("model_a_error") or "").strip()
            if err_a:
                st.error(f"Model A error: {err_a}")
            else:
                st.info(str(row.get("model_a_answer") or "(Empty)"))
        if report.is_ab:
            with cols[1]:
                st.markdown(f"**🅱️ {report.label_b}** — {_perf_caption(row, 'model_b')}")
                err_b = str(row.get("model_b_error") or "").strip()
                if err_b:
                    st.error(f"Model B error: {err_b}")
                else:
                    st.info(str(row.get("model_b_answer") or "(Empty)"))
        reason = str(row.get("reason") or "").strip()
        if reason and not reason.startswith(str(NOT_JUDGED_REASON).split(" (")[0]):
            st.caption(f"⚖️ Judge: {reason}")


def _pagination_label(page_info: dict) -> str:
    """Plain-text pager label for the question-review bar (Fix 2026-12-21).

    The bar is rendered inside a raw ``<div>`` via ``unsafe_allow_html``, so
    Markdown bold markers are NOT parsed there — the old
    ``Page **1** / 1`` template leaked literal asterisks into the UI. This
    helper therefore returns plain text (``Page 1 / 1 · 16 question(s)``);
    unit-tested in ``tests/test_eval_lab_ui.py``.
    """
    return (
        f"Page {page_info['page']} / {page_info['total_pages']}"
        f" · {page_info['total']} question(s)"
    )


def _render_question_review(report: erep.RunReport) -> None:
    """Question-level inspection: conditional filters (P1#8) + search/pagination (P1#6)."""
    _use_erep()  # lazy: core.eval_report pulls polars
    st.markdown("#### 🔎 Question-Level Inspection")
    if not report.rows:
        st.info("No question rows available for this run.")
        return
    available = erep.available_filters(report)
    sel: dict = {}
    f1, f2, f3 = st.columns(3)
    if "test_type" in available:
        with f1:
            sel["test_type"] = st.multiselect("Test type", available["test_type"],
                                              key=f"eval2_f_tt_{report.run_id}")
    if "category" in available:
        with f2:
            sel["category"] = st.multiselect("Category", available["category"],
                                             key=f"eval2_f_cat_{report.run_id}")
    if "winner" in available:  # P1#8: only when judged AND ab
        with f3:
            sel["winner"] = st.multiselect(
                "Winner", available["winner"],
                format_func=lambda w: _winner_label(report, w),
                key=f"eval2_f_win_{report.run_id}",
            )
    f4, f5 = st.columns(2)
    if available.get("rule_fail_model_a"):  # P1#8: symmetric rule-failure filters
        with f4:
            sel["rule_fail_model_a"] = st.checkbox("Model A rule failures", key=f"eval2_f_ra_{report.run_id}")
    if available.get("rule_fail_model_b"):
        with f5:
            sel["rule_fail_model_b"] = st.checkbox("Model B rule failures", key=f"eval2_f_rb_{report.run_id}")

    query = st.text_input("🔎 Search questions / answers / verdicts", key=f"eval2_q_{report.run_id}",
                          placeholder="keyword (case-insensitive)")

    page_key = f"eval2_page_{report.run_id}"
    if page_key not in st.session_state:
        st.session_state[page_key] = 1
    p1, p2, p3, p4 = st.columns([1, 1, 1, 3])
    page_size = int(p1.selectbox("Per page", [10, 25, 50, 100], index=1, key=f"eval2_ps_{report.run_id}"))
    if p2.button("◀ Prev", key=f"eval2_prev_{report.run_id}", width="stretch"):
        st.session_state[page_key] = max(1, int(st.session_state[page_key]) - 1)
    if p3.button("Next ▶", key=f"eval2_next_{report.run_id}", width="stretch"):
        st.session_state[page_key] = int(st.session_state[page_key]) + 1

    page_rows, page_info, _ = erep.review_rows(
        report, selection=sel, query=query,
        page=int(st.session_state[page_key]), page_size=page_size,
    )
    st.session_state[page_key] = page_info["page"]  # sync the clamped page back
    with p4:
        # Plain-text label (no Markdown `**` — it would render literally inside
        # the raw HTML div); `white-space: nowrap` keeps the old &nbsp; no-wrap intent.
        st.markdown(
            f"<div style='padding-top: 28px; white-space: nowrap;'>{_pagination_label(page_info)}</div>",
            unsafe_allow_html=True,
        )
    for row in page_rows:
        _render_question_row(report, row)


def _render_judge_panel(report: erep.RunReport) -> None:
    """Judge / Re-Judge panel — Arena's source picker reused (cloud + local GGUF/HF/endpoint)."""
    _use_ej()  # lazy: core.eval_judge (openai + polars)
    st.markdown("#### ⚖️ Judge / Re-Judge")
    ji = report.judge_info if isinstance(report.judge_info, dict) else {}
    if report.is_judged:
        st.caption(
            f"Current judge: `{report.judge_model or '?'}` · kind **{report.judge_kind or '?'}** · "
            f"reason lang **{report.judge_lang.upper()}** · tokens **{int(ji.get('total_tokens') or 0):,}** "
            f"(re-judging overwrites the previous verdicts)"
        )
    else:
        st.caption("Not judged yet — deterministic rule metrics only. Pick a judge source below.")
    picker = _render_judge_source_picker("eval2_judge")
    cfg = _judge_config_from_picker(picker)
    ready = bool(picker.get("ok")) and cfg is not None
    if st.button(
        "🔁 Re-Judge Run" if report.is_judged else "⚖️ Judge Run",
        key="eval2_judge_btn", type="primary", width="stretch",
        disabled=(not ready) or bool(st.session_state["eval2_judging"]),
        help="single → pointwise 1–10 scores; ab → blind position-swapped pairwise verdicts.",
    ):
        if picker.get("kind") == ej.JUDGE_SOURCE_LOCAL_GGUF:
            gguf_p = Path(str(picker.get("gguf") or ""))
            if not gguf_p.is_file():
                st.error(f"Judge GGUF not found: `{gguf_p}`")
                return
            if cfg.server_bin is None or not Path(cfg.server_bin).exists():
                st.error("llama-server binary not found in `tools/` — install/check the runtime in the sidebar first.")
                return
        st.session_state["eval2_judge_stop_event"].clear()
        st.session_state["eval2_judge_job"] = {"run_dir": report.run_dir, "run_id": report.run_id, "cfg": cfg}
        st.session_state["eval2_judging"] = True
        st.session_state["eval2_judge_target"] = report.run_id
        st.rerun()


# Per-question judge progress counter embedded by core.eval_judge (cloud +
# local-endpoint loops: "[model] i/total judged") and the local GGUF/HF batch
# runners ("[model] i/total OK|ERROR"). Token-generation ticks ("Generating
# (n/max_tokens tokens)...") deliberately do NOT match this pattern.
_JUDGE_ITEM_PROGRESS_RE = re.compile(r"\]\s*(\d+)\s*/\s*(\d+)\s+(judged|OK|ERROR)\b")


def _judge_progress_text(msg: str) -> str:
    """Convention #1 progress text for one Judge / Re-Judge tick (Fix 3).

    ``core.eval_judge`` already embeds a per-question ``i/total`` counter in
    its item messages; this keeps that counter AND appends how many questions
    are LEFT (``… 3/10 judged · 7 remaining``), so the bar shows live progress
    and remaining items. Messages without an item counter (preparing / loading /
    token-generation / final summary) pass through unchanged.
    """
    base = str(msg or "").strip()
    text = f"⚖️ {base}" if base else "⚖️ Judging..."
    match = None
    for match in _JUDGE_ITEM_PROGRESS_RE.finditer(text):  # last match wins
        pass
    if match is None:
        return text
    remaining = max(int(match.group(2)) - int(match.group(1)), 0)
    return f"{text} · {remaining} remaining" if remaining > 0 else f"{text} · complete"


def _judge_progress_cb(slot):
    """Build the Judge / Re-Judge progress callback — convention #1.

    ``core.eval_judge`` ticks ``(fraction, message)`` once per question; this
    renders the project-standard ``render_progress_bar(slot, fraction, text)``
    with the per-question ``i / total`` counter + remaining count, so the user
    watches live progress instead of a silent button.
    """
    def _cb(fraction: float, msg: str) -> None:
        render_progress_bar(slot, fraction, _judge_progress_text(msg))
    return _cb


def _execute_judge_job() -> None:
    """Run the queued judge job synchronously (stop button visible; P0#3 + convention #5)."""
    _use_ej()  # lazy: core.eval_judge (openai + polars)
    job = st.session_state.get("eval2_judge_job") or {}
    cfg = job.get("cfg")
    st.markdown(f"#### ⚖️ Judging `{job.get('run_id', '?')}` — `{getattr(cfg, 'source', '?')}` / `{getattr(cfg, 'model', '') or 'default'}`")
    if st.button("⏹ Stop Judging", key="eval2_judge_stop_btn", type="primary"):
        st.session_state["eval2_judge_stop_event"].set()
        st.caption("Stop requested — judging aborts at the next item; nothing partial is persisted (P0#3).")
    p = st.empty()
    render_progress_bar(p, 0.0, "Preparing judge ...")
    outcome = None
    try:
        outcome = ej.judge_run(
            job["run_dir"],
            cfg,
            stop_event=st.session_state["eval2_judge_stop_event"],
            tools_dir=BASE_DIR / "tools",
            progress_cb=_judge_progress_cb(p),  # convention #1: i/total + remaining per question
        )
    except RerunException:
        # Page-reload / rerun interrupt (2026-12-22 audit, task 2):
        # BaseException-derived — ``except Exception`` never sees it. Record
        # the localized stopped flash before re-raising; ``finally`` still
        # clears the judging flags + job (judge.jsonl/meta.json untouched, P0#3).
        _flash(_stopped_flash_text(_active_ui_lang()))
        raise
    except Exception as exc:
        # core ran VRAM hygiene first, then re-raised; judge.jsonl/meta.json untouched.
        st.session_state["eval2_error_msg"] = f"Judge failed: {type(exc).__name__}: {exc}"
    finally:
        st.session_state["eval2_judging"] = False
        st.session_state["eval2_judge_job"] = None
        st.session_state["eval2_judge_target"] = None
    if outcome is not None:
        jinfo = outcome.judge_info if isinstance(outcome.judge_info, dict) else {}
        total = outcome.judged_count + outcome.error_count
        if outcome.status == "completed":
            _flash(
                f"✅ Judged {outcome.judged_count}/{total} question(s) with `{jinfo.get('model') or '?'}` "
                f"({jinfo.get('kind') or '?'}, {int(outcome.total_tokens or 0):,} judge tokens)."
            )
        elif outcome.status == "stopped":
            _flash("⏹ Judging stopped — nothing was persisted (P0#3); VRAM was released.")
        else:  # "cancelled"
            _flash("Judging cancelled (download stopped) — nothing persisted; VRAM was released.")
    st.rerun()


def _render_run_report(report: erep.RunReport) -> None:
    """Degraded-safe report rendering (P0#1): every problem becomes a visible note."""
    _use_erep()  # lazy: core.eval_report pulls polars
    for note in report.degraded:
        st.warning(f"⚠️ {note}")
    st.subheader(f"📈 Evaluation Report: `{report.run_id}`")
    meta = report.meta if isinstance(report.meta, dict) else {}
    suite = meta.get("suite") if isinstance(meta.get("suite"), dict) else {}
    st.caption(
        f"Mode: **{(report.mode or '?').upper()}** · Model A: **{report.label_a}**"
        + (f" · Model B: **{report.label_b}**" if report.is_ab else "")
        + f" · Suite: `{suite.get('suite_id') or '?'}` ({suite.get('num_questions', '?')} Qs"
        + (f", {suite.get('sample_mode')}" if suite.get('sample_mode') else "")
        + f") · Judge: **{report.judge_model or 'Not judged yet'}**"
    )
    # Unified verdict card (core/analysis.py via the Step-5 report layer).
    try:
        st.markdown(erep.build_verdict_card_html(report), unsafe_allow_html=True)
    except Exception as exc:  # defensive — the report must always render
        st.warning(f"Verdict card unavailable: {type(exc).__name__}: {exc}")
    _render_summary_table(report)
    # Markdown report export (P3#16).
    try:
        md = erep.build_report_markdown(report)
        st.download_button(
            "⬇️ Export Report (.md)", md,
            file_name=f"eval_report_{report.run_id}.md", mime="text/markdown",
            key=f"eval2_export_{report.run_id}",
        )
    except Exception as exc:
        st.warning(f"Markdown export unavailable: {type(exc).__name__}: {exc}")
    st.divider()
    _render_judge_panel(report)
    st.divider()
    _render_question_review(report)


_DELETE_ERROR_TR = (
    "🗑️ Silme başarısız — `{target}` silinemedi: {error}. Dosya başka bir program "
    "tarafından kilitlenmiş olabilir (açık bir editör, Windows önizleme paneli veya "
    "antivirüs taraması); lütfen kilidi kaldırmak için ilgili programı kapatıp "
    "yeniden deneyin."
)
_DELETE_ERROR_EN = (
    "🗑️ Delete failed — could not delete `{target}`: {error}. The file may be "
    "locked by another program (an open editor, the Windows preview pane or an "
    "antivirus scan); please close it and try again."
)


def _delete_error_text(target: str, error: BaseException, *, lang: str = "tr") -> str:
    """Localized, actionable feedback when a run deletion hits an OS error.

    ``PermissionError`` (a locked file — an open editor, the Windows preview
    pane, antivirus) is the common case on Windows; every ``OSError`` variant
    (missing path, disk failure) gets the same actionable copy. ``lang``
    follows the sidebar language (``_active_ui_lang``). Pure string helper —
    unit-tested in ``tests/test_eval_lab_ui.py``.
    """
    template = (
        _DELETE_ERROR_TR
        if str(lang or "tr").strip().lower().startswith("tr")
        else _DELETE_ERROR_EN
    )
    return template.format(
        target=str(target or "").strip() or "?",
        error=f"{type(error).__name__}: {error}",
    )


def _render_results_view() -> None:
    _use_erun()  # lazy: core.eval_runs (pandas + polars)
    _use_erep()  # lazy: core.eval_report pulls polars
    # An active judge job executes FIRST so its Stop button is on screen during the call.
    if st.session_state["eval2_judging"] and st.session_state.get("eval2_judge_job"):
        _execute_judge_job()
        return

    runs_dir = erun.RUNS_DIR
    infos = erun.list_runs(runs_dir)  # orphans included (P0#2)
    orphans = [i for i in infos if i.is_orphan]

    if orphans:
        names = ", ".join(f"`{o.name}`" for o in orphans[:5])
        more = f" (+{len(orphans) - 5} more)" if len(orphans) > 5 else ""
        st.warning(
            f"⚠️ **{len(orphans)} orphan run folder(s)** detected — no usable `meta.json`, so they "
            f"cannot be identified or reported (P0#2): {names}{more}. "
            "Clean them up with **🧹 Delete All** below."
        )

    if not infos:
        st.info("No evaluation runs found in `runs/eval/` yet. Start your first benchmark in **🚀 Run New Benchmark**.")
        return

    busy = bool(st.session_state["eval2_running"] or st.session_state["eval2_judging"])
    run_names = [i.name for i in infos]
    labels = {i.name: erun.format_run_label(i) for i in infos}
    selected_name = st.session_state.get("eval2_selected_run")
    default_idx = run_names.index(selected_name) if selected_name in run_names else 0

    sel_col, del_col, del_all_col = st.columns([3, 1, 1])
    with sel_col:
        selected = st.selectbox(
            "Select Evaluation Run", options=run_names, index=default_idx,
            format_func=lambda n: labels.get(n, n), key="eval2_run_selector",
        )
        st.session_state["eval2_selected_run"] = selected
    with del_col:
        st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
        with st.popover("🗑️ Delete Selected", width="stretch", disabled=busy):
            st.warning(f"Permanently delete run `{selected}` and ALL its artifacts?")
            if st.button("Confirm Delete", key="eval2_del_one_btn", type="primary", width="stretch"):
                try:
                    erun.delete_run(runs_dir / selected)
                except OSError as exc:
                    # PermissionError (locked file — open editor / Windows
                    # preview pane / antivirus) is the common Windows case
                    # (2026-12-22 audit, task 6): surface localized, actionable
                    # feedback INSTEAD of an unhandled exception; the run stays
                    # listed and no flash/rerun happens.
                    st.error(_delete_error_text(selected, exc, lang=_active_ui_lang()))
                else:
                    if st.session_state.get("eval2_selected_run") == selected:
                        st.session_state["eval2_selected_run"] = None
                    _flash(f"Deleted run `{selected}`.")
                    st.rerun()
    with del_all_col:
        st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
        with st.popover("🧹 Delete All", width="stretch", disabled=busy):
            n_orphans = f" (including {len(orphans)} orphan folder(s))" if orphans else ""
            st.warning(f"Permanently delete ALL {len(infos)} run folders{n_orphans} under `runs/eval/`?")
            if st.button("Confirm Delete All", key="eval2_del_all_btn", type="primary", width="stretch"):
                try:
                    removed = erun.delete_all(runs_dir)  # orphans too (P0#2)
                except OSError as exc:
                    # Same localized guard as Delete Selected (2026-12-22 audit,
                    # task 6) — one locked run folder must not break the whole
                    # cleanup with an unhandled exception.
                    st.error(_delete_error_text("runs/eval", exc, lang=_active_ui_lang()))
                else:
                    st.session_state["eval2_selected_run"] = None
                    _flash(f"Deleted {removed} run folder(s) from `runs/eval/`.")
                    st.rerun()

    run_dir = runs_dir / selected
    if not run_dir.exists():
        st.info(f"Run folder `{selected}` no longer exists — pick another run.")
        return
    report = erep.load_run_report(run_dir)  # defensive (P0#1): never raises
    _render_run_report(report)


# --- View 3: Personal Leaderboard & History (Pillar 4) -------------------------------------
def _render_leaderboard_view() -> None:
    _use_erun()  # lazy: core.eval_runs (pandas + polars)
    import polars as pl  # lazy (cold-start task, 2026-12-23)

    st.markdown("### 🏆 Cross-Run Personal Leaderboard & History")
    st.caption(
        "Data flywheel (Pillar 4): every `runs/eval/*/meta.json` is flattened with **Polars** "
        "(no large JSONL artifacts are opened) into rankings, quantization history and regression tracking."
    )
    df = erun.collect_summaries(erun.RUNS_DIR)
    orphans = df.filter(pl.col("is_orphan")) if df.height else df
    usable = df.filter(~pl.col("is_orphan")) if df.height else df
    if orphans.height:
        st.warning(
            f"{orphans.height} orphan run folder(s) on disk are excluded from the rankings — "
            "clean them up in **📊 Evaluation Run Results** (P0#2)."
        )
    if usable.height == 0:
        st.info(
            "No completed runs yet — finish a benchmark in **🚀 Run New Benchmark** and your "
            "personal leaderboard, quantization history and regression tracking will appear here."
        )
        return

    tabs = st.tabs(["🏆 Leaderboard", "📉 Quantization History", "🔁 Regression Tracking", "🗂 All Runs"])
    with tabs[0]:
        lb = erun.personal_leaderboard(df)
        if lb.height == 0:
            st.info("No rankable model data yet — judge a run or check back after your next benchmark.")
        else:
            st.dataframe(lb, width="stretch", hide_index=True)
            st.caption(
                "Ranking priority: best judge score → ROUGE-1 → Rule Pass % → speed (descending, nulls last). "
                "One row per model across EVERY run it appeared in (as Model A or Model B)."
            )
    with tabs[1]:
        qh = erun.quantization_history(df)
        if qh.height == 0:
            st.info("No quantization/size history yet.")
        else:
            st.dataframe(qh, width="stretch", hide_index=True)
            st.caption("BF16 vs Q4_K_M/Q8_0 quantization-loss and 4B vs 9B vs 27B scaling history across runs.")
    with tabs[2]:
        tol = float(st.slider("Regression tolerance (absolute delta)", 0.0, 0.5, 0.0, 0.05,
                              key="eval2_reg_tol",
                              help="A delta below −tolerance vs the previous run of the SAME suite counts as a regression."))
        reg = erun.regression_tracking(df, tolerance=tol)
        if reg.height == 0:
            st.info("No comparable run pairs yet — regression tracking pairs runs sharing the same `suite_id` (chronological).")
        else:
            st.dataframe(reg, width="stretch", hide_index=True)
            st.caption("`is_regression` = any tracked delta (ROUGE-1 / Rule Pass % / tok/s / judge) below −tolerance.")
    with tabs[3]:
        cols = [c for c in (
            "run_id", "created_at", "mode", "is_judged",
            "model_a_label", "model_b_label", "suite_id", "num_questions",
            "judge_score_mean_a", "judge_score_mean_b", "rouge1_mean_a", "rule_pass_pct_a",
            "tok_per_sec_mean_a", "error_count_a",
        ) if c in df.columns]
        st.dataframe(df.select(cols).sort("created_at", descending=True, nulls_last=True),
                     width="stretch", hide_index=True)


# --- Main -----------------------------------------------------------------------------------
def main() -> None:
    _init_state()

    if st.session_state.get("eval2_pending_view"):
        st.session_state["eval2_active_view"] = st.session_state.pop("eval2_pending_view")

    busy = bool(st.session_state["eval2_running"] or st.session_state["eval2_judging"])

    def _render_header() -> None:
        st.header("🧪 Eval Lab — Automated Evaluation & Stress Lab")
        st.caption(
            "Benchmark a single model or an A/B pair, judge with cloud/local LLM-as-a-Judge, "
            "and track a cross-run personal leaderboard (Polars). Runs are immutable under `runs/eval/`."
        )
        st.segmented_control(
            "Section",
            options=list(VIEWS),
            key="eval2_active_view",
            label_visibility="collapsed",
            disabled=busy,
        )

    render_sidebar(header_fn=_render_header)

    if st.session_state["eval2_flash_msg"]:
        st.success(st.session_state["eval2_flash_msg"])
        st.session_state["eval2_flash_msg"] = None
    if st.session_state["eval2_error_msg"]:
        st.error(st.session_state["eval2_error_msg"])
        st.session_state["eval2_error_msg"] = None

    view = st.session_state.get("eval2_active_view") or VIEW_RUN
    st.divider()
    if view == VIEW_RESULTS:
        _render_results_view()
    elif view == VIEW_LEADERBOARD:
        _render_leaderboard_view()
    else:
        _render_run_view()


if __name__ == "__main__":
    main()
