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
import re
import sys
import threading
from pathlib import Path
from typing import Any

import polars as pl
import streamlit as st
from openai import OpenAI

# RerunException (2026-12-22 audit, task 2): a BaseException-derived
# control-flow signal — `except Exception` NEVER catches it. Both synchronous
# blocks a page reload can interrupt (the benchmark execution block and
# ``_execute_judge_job``) catch it explicitly to record the localized stopped
# flash before re-raising. Safe fallback import: the canonical module moved
# between Streamlit releases.
try:
    from streamlit.runtime.scriptrunner_utils.exceptions import RerunException
except ImportError:  # pragma: no cover — legacy Streamlit module layout
    from streamlit.runtime.scriptrunner.exceptions import RerunException

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from app import (
    _SIDEBAR_NAV_CSS,
    get_hardware_profile,
    model_selector,
    render_chat_filter_toggle,
    render_progress_bar,
    render_sidebar,
)
from core import eval_judge as ej
from core import eval_report as erep
from core import eval_runs as erun
from core import model_profiler as mp
from core import suites as cs
from core.data_engine import WINNER_BASE, WINNER_GGUF, WINNER_TIE
from core.eval_runner import (
    NOT_JUDGED_REASON,
    GenerationConfig,
    build_model_meta,
    run_evaluation,
)
from core.hardware import recommended_context_size
from core.installer import detect_platform, server_binary_name
# Unified chat-capable filter (ROADMAP Priority-2 modality guard, 2026-12-21):
# the minimal fallback judge picker guards typed model names with the SAME
# classifier the main pickers use (assets/chat_model_filter.json).
from core.model_filter import classify_api_model, format_non_chat_typed_note
from core.runner import (
    ANTHROPIC_BASE_URL,
    discover_gguf_models,
    load_anthropic_model_catalog,
    resolve_local_api_key,
)

# First-paint fix (2026-12-21 FOUC): `from app import ...` above executes
# app.py's module body — its st.set_page_config(...) is this page's page-config
# call — so the sidebar-nav enlargement CSS (_SIDEBAR_NAV_CSS) is injected
# IMMEDIATELY afterwards: the enlarged nav links paint on first render instead
# of flashing Streamlit's small default nav while the heavy imports/run work
# below finish. render_sidebar no longer re-injects the block (idempotent —
# exactly one <style> block per run); app.py performs the same injection for
# its own main-script runs.
st.markdown(_SIDEBAR_NAV_CSS, unsafe_allow_html=True)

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
# Value font 1.35rem (~24px at baseFontSize=18) vs the theme's 1.05rem label:
# balanced and comfortably smaller than Streamlit's default metric value.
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
    font-size: 1.35rem !important;
    font-weight: 600 !important;
    line-height: 1.3 !important;
    overflow-wrap: anywhere !important;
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
# source of truth). Unit-tested in tests/test_eval_lab_v2_ui.py (consistency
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
    """Minimal cloud/endpoint picker (only used when the Arena module cannot load)."""
    kind = st.radio(
        "Judge source",
        ["cloud", "local"],
        horizontal=True,
        key=f"{pfx}_kind",
        format_func=lambda k: "☁️ Cloud (sidebar judge model)" if k == "cloud" else "💻 Local endpoint",
    )
    base_url, local_model, ok = "", None, True
    if kind == "cloud":
        judge_id = str(st.session_state.get("judge_model", "") or "")
        api_key = str(st.session_state.get("openai_api_key", "") or "").strip()
        st.caption(f"Will use: `{judge_id or '?'}`")
        if not api_key:
            st.warning("No OpenAI API Key set in the sidebar.")
        ok = bool(judge_id and api_key)
    else:
        # 💬 modality guard (non-cloud source, 2026-12-21): default-ON toggle +
        # classify_api_model check on the TYPED model name — a clearly non-chat
        # target is blocked with the localized warning (turning the filter off
        # is the documented escape hatch), mirroring model_selector's HF branch.
        _chat_only = render_chat_filter_toggle(pfx)
        _lang = str(st.session_state.get("judge_lang", "tr") or "tr")
        base_url = st.text_input("Base URL", key=f"{pfx}_url", placeholder="http://localhost:11434/v1")
        local_model = st.text_input("Model name", key=f"{pfx}_model")
        blocked = False
        if _chat_only and local_model:
            verdict = classify_api_model(local_model)
            if not verdict.is_chat:
                st.warning(format_non_chat_typed_note(local_model, verdict.category, lang=_lang))
                blocked = True
        ok = bool(base_url and local_model) and not blocked
    return {"kind": kind, "base_url": base_url, "local_model": local_model,
            "gguf": "", "hf_model": "", "ok": ok}


def _judge_config_from_picker(picker: dict) -> ej.JudgeConfig | None:
    """Map the Arena picker dict onto ``core.eval_judge.JudgeConfig``."""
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
        return ej.JudgeConfig(
            source=ej.JUDGE_SOURCE_CLOUD,
            model=str(st.session_state.get("judge_model", "") or "").strip(),
            api_key=str(st.session_state.get("openai_api_key", "") or "").strip(),
            lang=lang,
        )
    if kind == ej.JUDGE_SOURCE_LOCAL:
        return ej.JudgeConfig(
            source=ej.JUDGE_SOURCE_LOCAL,
            model=str(picker.get("local_model") or ""),
            base_url=str(picker.get("base_url") or ""),
            # .env key forwarding (2026-12-21 .env-key task): the picker already
            # resolved the endpoint credential (sidebar Custom API Key ->
            # UNSLOTH_API_KEY/UNSLOTH_TOKEN, OLLAMA_API_KEY, LM_STUDIO_API_KEY ->
            # "not-needed"); the session custom key stays as the last resort.
            api_key=str(picker.get("api_key") or st.session_state.get("api_custom_key", "") or ""),
            lang=lang,
        )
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
def _profile_target(spec: dict | None) -> tuple[str, str | None]:
    """(model_id, gguf_path) for Tier-1 profiling of one ``model_selector`` spec."""
    if not isinstance(spec, dict):
        return "", None
    value = str(spec.get("value") or "").strip()
    if not value:
        return "", None
    if str(spec.get("type") or "") == "gguf":
        return Path(value).name, value  # profile by file name + GGUF header evidence
    return value, None


# --- Tier-2 card presentation (domain icons + localized labels, 2026-12-21) --------
# Pure UI presentation data: the SCORING taxonomy stays externalized in
# assets/model_taxonomy.json (convention #7); this map only decorates the
# rendered card. Domain keys mirror the taxonomy specialty ids (coding,
# turkish, math_reasoning, general_chat, instruction_following,
# hallucination_safety) plus a general_knowledge bucket for MMLU-style probes.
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


def _render_llm_analysis(profile: dict) -> None:
    """Render a cached Tier-2 ``llm_analysis`` block (if the profiler carries one).

    Clean UX (2026-12-21): recommended tests render as domain-icon bullets
    (``- 💻 **Kodlama (`humaneval_mbpp`):** …``) instead of raw ``str(dict)``
    reprs, and capabilities render as comma-separated badge tags. The analysis
    for the ACTIVE UI language (the sidebar ``judge_lang`` selector) is
    preferred — Tier-2 results are cached per ``(model_id, lang)`` so TR and
    EN cards never collide.
    """
    lang = _active_ui_lang()
    llm = _llm_analysis_for_lang(profile, lang)
    if not isinstance(llm, dict) or not llm:
        return
    with st.expander("🤖 Tier-2 LLM model-card analysis (cached)", expanded=False):
        if llm.get("summary"):
            st.markdown(str(llm["summary"]))
        badges = [b for b in (_capability_badge(c) for c in (llm.get("capabilities") or [])[:12]) if b]
        if badges:
            st.markdown("**Capabilities:** " + ", ".join(f":gray-badge[{b}]" for b in badges))
        tests = llm.get("recommended_tests") or []
        bullets = [b for b in (_recommended_test_bullet(t, lang) for t in tests[:8]) if b]
        if bullets:
            st.markdown("**Recommended tests:**\n\n" + "\n".join(bullets))
        footer: list[str] = []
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
    """Resolve the Tier-2 judge for one profiler card: cloud judge OR local endpoint.

    Returns ``{"client", "model", "label"}``, or None when the chosen source is
    not configured (a caption explains what is missing). Cloud offers a provider
    selector (2026-12-21 Anthropic task): **OpenAI** needs the sidebar
    **OpenAI API Key** + judge model; **Anthropic (Claude)** resolves the sidebar
    Anthropic key (→ ``ANTHROPIC_API_KEY``) and a Claude model from the externalized
    catalog (``assets/anthropic_models.json``) and talks to
    ``https://api.anthropic.com/v1``. The **Local endpoint** option
    (Ollama / LM Studio / Unsloth / vLLM / custom — Fix 2, 2026-12-21) reuses
    the sidebar-configured server URLs plus a model name typed in the card.
    Every option goes through the same ``_create_completion`` path (convention #3).
    """
    source = st.radio(
        "Tier-2 judge",
        ["cloud", "local"],
        horizontal=True,
        key=f"eval2_tier2_src_{slot}",
        format_func=lambda k: "☁️ Cloud judge (sidebar)" if k == "cloud" else "💻 Local endpoint",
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
                "model (cloud judge) — or switch to a **💻 Local endpoint**. "
                "Tier-1 above already works fully offline."
            )
            return None
        return {
            "client": OpenAI(api_key=api_key, timeout=120.0, max_retries=1),
            "model": judge_model,
            "label": f"cloud judge `{judge_model}`",
        }
    # 💻 Local OpenAI-compatible endpoint (URLs come from the sidebar API-server config).
    # Unsloth default = http://127.0.0.1:8888/v1 (IPv4 loopback — Studio's official
    # Windows bind; 2026-12-21 task) when the sidebar key is missing.
    presets = {
        "Ollama": str(st.session_state.get("api_ollama_url", "") or "").strip(),
        "LM Studio": str(st.session_state.get("api_lmstudio_url", "") or "").strip(),
        "Unsloth / vLLM": str(
            st.session_state.get("api_unsloth_url", "http://127.0.0.1:8888/v1") or ""
        ).strip(),
        "Custom URL": str(st.session_state.get("api_custom_url", "") or "").strip(),
    }
    preset = st.selectbox("Local server", list(presets.keys()), key=f"eval2_tier2_srv_{slot}")
    base_url = presets[preset]
    if not base_url:
        base_url = st.text_input(
            "Base URL", key=f"eval2_tier2_url_{slot}", placeholder="http://localhost:8080/v1"
        ).strip()
    local_model = st.text_input(
        "Model name", key=f"eval2_tier2_model_{slot}", placeholder="e.g. qwen2.5-coder:7b",
        help="Model id exactly as served by the local OpenAI-compatible endpoint.",
    ).strip()
    if not (base_url and local_model):
        st.caption(
            "✨ Enter the local endpoint's model name (and a base URL when using a "
            "custom server) to enable Tier-2 analysis."
        )
        return None
    if not base_url.endswith("/v1"):
        base_url = f"{base_url}/v1"
    return {
        "client": OpenAI(
            base_url=base_url,
            # .env key resolution (2026-12-22 audit, task 6): the sidebar Custom
            # API Key wins; otherwise the family env var from .env
            # (UNSLOTH_API_KEY → UNSLOTH_TOKEN for the Unsloth family,
            # OLLAMA_API_KEY, LM_STUDIO_API_KEY) → "not-needed" — the SAME
            # resolution the "List models" probe and the Arena judge picker
            # use, so a keyless local server (Studio keyless access, plain
            # Ollama) just works for Tier-2 analysis too.
            api_key=resolve_local_api_key(
                base_url,
                server_label=str(preset),
                explicit=str(st.session_state.get("api_custom_key", "") or ""),
            ),
            timeout=120.0,
            max_retries=1,
        ),
        "model": local_model,
        "label": f"local endpoint `{local_model}` @ {base_url}",
    }


def _render_profiler_card(spec: dict | None, slot: str) -> dict | None:
    """Tier-1 profiler card (auto, offline, cache-aware) + optional Tier-2 LLM button.

    Returns the profile dict (or None) so the caller can feed
    ``mp.to_meta_profile`` into ``run_evaluation``'s ``model_*_meta``.
    """
    model_id, gguf_path = _profile_target(spec)
    if not model_id:
        return None
    st.markdown("#### 🧭 Model Profile — Tier 1 (Polars taxonomy, offline)")
    try:
        profile = mp.profile_model(model_id, gguf_path=gguf_path)
    except Exception as exc:  # profiler must never break the page (convention #8)
        st.warning(f"Profiler could not analyze `{model_id}`: {type(exc).__name__}: {exc}")
        return None
    if not isinstance(profile, dict):
        return None

    # Comfortable proportions: the specialty column gets 2.2x the width of the
    # numeric ones so long labels ("Instruction Following") never crowd
    # "Confidence"/"Evidence sources" (typography + left alignment to the card
    # content margin: see the metrics CSS override at the module top).
    c1, c2, c3 = st.columns([2.2, 1, 1])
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
    recs = profile.get("recommended_datasets") or []
    if recs:
        st.caption("📦 Recommended HF datasets (used by the suite selector below):")
        for r in recs[:4]:
            if isinstance(r, dict):
                st.caption(f"• `{r.get('dataset_id')}` — {r.get('reason') or r.get('label') or ''}")
    _render_llm_analysis(profile)

    # Tier 2 — optional LLM deep analysis of the model card (smart truncation 15K).
    # Judge source: cloud (sidebar key + judge model) OR a local OpenAI-compatible
    # endpoint (Fix 2, 2026-12-21). Failures surface their CONCISE reason (Fix 2).
    if mp.is_hf_repo_id(model_id):
        target = _tier2_judge_target(slot)
        if target is not None and st.button(
            "✨ Analyze Model Card with LLM",
            key=f"eval2_tier2_{slot}",
            help=(
                "Sends the README.md to the active judge for a structured capability analysis. "
                "Smart truncation: full text when ≤ 15,000 chars, otherwise first 10,000 + last 5,000. "
                "Free text follows the UI language (TDK-strict Turkish for TR). Result is cached "
                "per model + UI language in .cache/model_profiles.json."
            ),
        ):
            # ONE localized spinner for the WHOLE action (README fetch + judge
            # call): Tier-2 analyses — especially reasoning models — can take
            # minutes, and the user must see immediate feedback (Fix 3).
            ui_lang = _active_ui_lang()
            with st.spinner(_tier2_spinner_text(target["label"], ui_lang)):
                readme = mp.fetch_readme_text(
                    model_id, hf_token=str(st.session_state.get("hf_token", "") or "").strip() or None
                )
                error_out: dict = {}
                updated: dict | None = None
                if (readme or "").strip():
                    updated = mp.analyze_and_cache(
                        model_id, readme, client=target["client"], model_name=target["model"],
                        lang=ui_lang, error_out=error_out,
                    )
            if not (readme or "").strip():
                st.warning("No README.md found (local HF cache or Hub) — nothing to analyze.")
            elif updated is None:
                reason = str(error_out.get("reason") or "").strip()
                if reason:
                    st.warning(f"Tier-2 analysis failed — {reason}")
                else:
                    st.warning(
                        "Tier-2 analysis returned no usable result (judge error or unparseable output)."
                    )
            else:
                _flash("✨ Model-card analysis cached (Tier 2).")
                st.rerun()
    return profile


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
    profile_a = _render_profiler_card(spec_a, "a")
    profile_b = _render_profiler_card(spec_b, "b") if is_ab else None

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
    parts = []
    for lbl, val in erep.perf_metric_pairs(row, role):
        parts.append(f"**{lbl}:** ❌ `{val}`" if val == erep.ERROR_BADGE else f"**{lbl}:** {val}")
    return " · ".join(parts)


def _render_summary_table(report: erep.RunReport) -> None:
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
    unit-tested in ``tests/test_eval_lab_v2_ui.py``.
    """
    return (
        f"Page {page_info['page']} / {page_info['total_pages']}"
        f" · {page_info['total']} question(s)"
    )


def _render_question_review(report: erep.RunReport) -> None:
    """Question-level inspection: conditional filters (P1#8) + search/pagination (P1#6)."""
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
    unit-tested in ``tests/test_eval_lab_v2_ui.py``.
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
