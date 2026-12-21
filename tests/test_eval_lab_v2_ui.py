"""AppTest smoke tests for ``pages/2_Eval_Lab.py`` (Eval Lab — Step 6).

Verifies that all three top views render cleanly — in the empty state, with
hand-built ``single`` & ``ab`` runs (one judged), with an orphan run folder
present (P0#2) and on the Pillar-4 leaderboard — **without exceptions**.
Also covers the Tier-2 model-card UX (2026-12-21): clean domain-icon bullets +
badge tags (never raw dict reprs), per-(model_id, lang) analysis selection and
sidebar ``judge_lang`` resolution + forwarding to ``analyze_and_cache`` (the
dead ``ui_lang`` key is gone), the localized Tier-2 spinner and the per-question
judge progress callback (Fix 1 & 3, 2026-12-21).

Fully offline and hermetic:

* ``core.eval_runs.RUNS_DIR`` and ``core.model_profiler.PROFILE_CACHE_FILE``
  are monkeypatched to ``tmp_path`` (the page resolves ``runs_dir`` at call
  time, so every listing/summary/deletion helper follows the patch);
* runs are hand-built with the Step-4/5 artifact writers (``write_jsonl`` +
  ``compute_nlp_metrics_v2``/``build_unjudged_judge_rows``/
  ``compute_summary_metrics`` + ``build_meta``/``save_meta``) — no model
  execution, no judge calls, no network, no HF access;
* the real ``runs/eval`` on disk is never touched (Sütun 5 test hygiene).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("POLARS_SKIP_CPU_CHECK", "1")

import pytest
from streamlit.testing.v1 import AppTest

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import core.eval_runs as erun
import core.model_profiler as mp
import core.suites as cs
from core.data_engine import WINNER_GGUF, write_jsonl
from core.eval_runner import (
    build_unjudged_judge_rows,
    compute_nlp_metrics_v2,
    compute_summary_metrics,
)

PAGE = BASE_DIR / "pages" / "2_Eval_Lab.py"
VIEW_RUN = "🚀 Run New Benchmark"
VIEW_RESULTS = "📊 Evaluation Run Results"
VIEW_LEADERBOARD = "🏆 Personal Leaderboard & History"
# The first AppTest run imports torch/app and probes hardware (subprocesses);
# later runs reuse process-level caches and stay fast.
TIMEOUT = 240.0


# --- Run builders (same artifact pipeline the Step-4/5 tests use) -----------------

def _suite() -> list[dict]:
    """3-item unified suite: reference-backed QA + rule-validated stress item."""
    return [
        {"id": "q1", "test_type": "closed_qa", "category": "closed",
         "prompt": "What is the capital of France?", "reference": "Paris", "rule": None},
        {"id": "q2", "test_type": "open_qa", "category": "open",
         "prompt": "Explain boiling point.", "reference": "Water boils at 100 degrees Celsius",
         "rule": "max_25_words"},
        {"id": "q3", "test_type": "constraint_stress", "category": "constraint",
         "prompt": "Return a JSON object.", "reference": "", "rule": "valid_json"},
    ]


def _result_row(tid: str, answer: str, *, tps: float = 10.0, error: str = "") -> dict:
    return {"id": tid, "answer": answer, "tokens": 10, "latency_sec": 1.0,
            "tok_per_sec": tps, "error": error, "thinking_warning": ""}


# q3 of Model A is VALID JSON (passes the ``valid_json`` rule); q3 of Model B is not.
_ANSWERS_A = {"q1": "ANSWER_A_ONE Paris is the capital.", "q2": "ANSWER_A_TWO water at 100C",
              "q3": "{\"person\": \"x\", \"city\": \"y\", \"year\": 2000}"}
_ANSWERS_B = {"q1": "ANSWER_B_ONE the capital is Paris", "q2": "ANSWER_B_TWO boils at 100",
              "q3": "{\"ok\": true}"}

_MODEL_A_META = {"label": "smoke/model-a", "short_name": "smoke-model-a", "family_key": None,
                 "quant_label": None, "param_count_b": None, "source_type": "hf", "profile": {}}
_MODEL_B_META = {"label": "smoke/model-b", "short_name": "smoke-model-b", "family_key": None,
                 "quant_label": None, "param_count_b": None, "source_type": "hf", "profile": {}}


def _build_run(runs_dir: Path, name: str, mode: str, *, judged: bool = False) -> Path:
    """Hand-build a completed run directory (artifacts + meta.json v2)."""
    run_dir = runs_dir / name
    suite = _suite()
    res_a = [_result_row(i["id"], _ANSWERS_A[i["id"]], tps=20.0) for i in suite]
    res_b = ([_result_row(i["id"], _ANSWERS_B[i["id"]], tps=10.0) for i in suite]
             if mode == erun.MODE_AB else None)
    nlp_rows = compute_nlp_metrics_v2(suite, res_a, res_b)
    judge_rows = build_unjudged_judge_rows(suite, res_a, res_b)
    summary = compute_summary_metrics(mode, res_a, res_b, nlp_rows, judge_rows or None)
    judge_info = None
    if judged:  # simulate a completed judge pass (Step-5 output shape)
        kind = "pairwise" if mode == erun.MODE_AB else "pointwise"
        for r in judge_rows:
            r.update({
                "score_model_a": 8, "judge_model": "smoke-judge", "judge_kind": kind,
                "judge_source": "cloud", "reason": "The clearer answer won.",
                "judge_prompt_tokens": 100, "judge_completion_tokens": 20,
                "judge_total_tokens": 120,
            })
            if mode == erun.MODE_AB:
                r["score_model_b"] = 6
                r["winner"] = WINNER_GGUF
        summary["model_a"]["judge_score_mean"] = 8.0
        if mode == erun.MODE_AB:
            summary["model_b"]["judge_score_mean"] = 6.0
            summary["ab"]["judge_score_diff"] = -2.0
            summary["ab"]["judge_bootstrap_ci_95"] = [-3.0, -1.0]
        judge_info = {"enabled": True, "kind": kind, "model": "smoke-judge", "lang": "tr",
                      "route_note": "", "prompt_tokens": 300, "completion_tokens": 60,
                      "total_tokens": 360}
    write_jsonl(suite, run_dir / erun.ARTIFACT_SUITE)
    write_jsonl(res_a, run_dir / erun.ARTIFACT_MODEL_A)
    if res_b is not None:
        write_jsonl(res_b, run_dir / erun.ARTIFACT_MODEL_B)
    write_jsonl(nlp_rows, run_dir / erun.ARTIFACT_NLP)
    write_jsonl(judge_rows, run_dir / erun.ARTIFACT_JUDGE)
    artifacts = [erun.ARTIFACT_SUITE, erun.ARTIFACT_MODEL_A]
    if res_b is not None:
        artifacts.append(erun.ARTIFACT_MODEL_B)
    artifacts += [erun.ARTIFACT_NLP, erun.ARTIFACT_JUDGE]
    suite_info = cs.build_suite_meta("builtin_v2", "builtin", suite, sample_mode="sample", seed=42)
    meta = erun.build_meta(
        mode, _MODEL_A_META, _MODEL_B_META if mode == erun.MODE_AB else None,
        suite_info=suite_info, summary_metrics=summary, judge_info=judge_info,
        run_id=name if name.startswith("run_") else f"run_{name}",
        created_at="2026-12-21T12:00:00", artifacts=artifacts,
    )
    erun.save_meta(run_dir, meta)
    return run_dir


# --- Fixtures ---------------------------------------------------------------------------

@pytest.fixture
def runs_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Hermetic empty runs dir + profiler cache (the real disk state is untouched)."""
    rd = tmp_path / "runs_eval"
    rd.mkdir()
    monkeypatch.setattr(erun, "RUNS_DIR", rd)
    monkeypatch.setattr(mp, "PROFILE_CACHE_FILE", tmp_path / "model_profiles.json")
    return rd


@pytest.fixture
def populated_runs(runs_dir: Path) -> Path:
    """One unjudged ``single`` run + one judged ``ab`` run + one orphan folder (P0#2)."""
    _build_run(runs_dir, "run_smoke_single", erun.MODE_SINGLE)
    _build_run(runs_dir, "run_smoke_ab", erun.MODE_AB, judged=True)
    orphan = runs_dir / "run_smoke_orphan"
    orphan.mkdir()
    write_jsonl(_suite(), orphan / erun.ARTIFACT_SUITE)  # no meta.json -> orphan
    return runs_dir


def _app() -> AppTest:
    return AppTest.from_file(str(PAGE), default_timeout=TIMEOUT)


def _set_view(at: AppTest, view: str, **state) -> AppTest:
    at.session_state["eval2_active_view"] = view
    for key, val in state.items():
        at.session_state[key] = val
    at.run()
    return at


# --- View 1: 🚀 Run New Benchmark ---------------------------------------------------------

def test_run_view_renders_cleanly(runs_dir: Path):
    """Default view renders offline: mode toggle, selectors, Tier-1 profiler card, suite config."""
    at = _app()
    at.run()
    assert not at.exception
    assert any("Eval Lab" in h.value for h in at.header)
    # The 3 clean top views exist as one segmented control.
    assert at.segmented_control
    # Model-Aware profiler card auto-ran Tier-1 profiling (offline, cache-aware).
    assert any("Model Profile" in m.value for m in at.markdown)
    # Execution + preview controls are on the page (nothing is auto-started).
    labels = [b.label for b in at.button]
    assert "🚀 Start Evaluation Run" in labels
    assert "🔍 Prepare Suite & Preview" in labels
    # P1#5: the pre-run suite preview expander is present (empty until prepared).
    assert any("Pre-Run Suite Preview" in (getattr(e, "label", "") or "") for e in at.expander)


def test_run_view_ab_mode_shows_model_b(runs_dir: Path):
    """``ab`` toggle reveals the Model B selector + its own profiler card.

    Hermetic Model B spec (fresh-clone/CI fix): the selector's ``bilge``
    default is a developer-local shorthand that only resolves to a NON-EMPTY
    spec on machines that happen to have a matching local model — on a fresh
    clone it hits the "no local match / no ``/`` in id" path and returns an
    empty spec, so the Model-B profiler card would never render. Pinning a
    valid ``org/model`` id via session_state (same pattern as ``_set_view``)
    makes every resolution branch machine-independent: no local match ->
    ``/``-target -> offline chat classification -> non-empty spec.
    """
    at = _app()
    at.session_state["eval2_mode"] = erun.MODE_AB
    at.session_state["eval2_b_hf"] = "Qwen/Qwen2.5-Coder-7B-Instruct"
    at.run()
    assert not at.exception
    assert any("Model B (Candidate)" in s.value for s in at.subheader)
    assert sum("Model Profile" in m.value for m in at.markdown) >= 2


# --- View 2: 📊 Evaluation Run Results -------------------------------------------------------

def test_results_view_empty_state(runs_dir: Path):
    at = _set_view(_app(), VIEW_RESULTS)
    assert not at.exception
    assert any("No evaluation runs" in i.value for i in at.info)


def test_results_view_single_run_renders(populated_runs: Path):
    """Unjudged single run: verdict card, summary, Judge button; NO winner filter (P1#8)."""
    at = _set_view(_app(), VIEW_RESULTS, eval2_selected_run="run_smoke_single")
    assert not at.exception
    assert any("run_smoke_single" in s.value for s in at.subheader)
    # Unified core/analysis.py verdict card rendered.
    assert any("vcb-" in m.value for m in at.markdown)
    # Unjudged -> the Judge action is offered (Re-Judge only after a judge pass).
    assert "⚖️ Judge Run" in [b.label for b in at.button]
    # P1#8: no winner filter on an unjudged/single run; test-type filter still present.
    ms_labels = [m.label for m in at.multiselect]
    assert "Winner" not in ms_labels
    assert "Test type" in ms_labels


def test_results_view_ab_judged_run_renders(populated_runs: Path):
    """Judged ab run: Re-Judge button, winner filter + symmetric rule-fail filters (P1#8)."""
    at = _set_view(_app(), VIEW_RESULTS, eval2_selected_run="run_smoke_ab")
    assert not at.exception
    assert any("run_smoke_ab" in s.value for s in at.subheader)
    assert "🔁 Re-Judge Run" in [b.label for b in at.button]
    ms_labels = [m.label for m in at.multiselect]
    assert "Winner" in ms_labels  # judged + ab -> winner filter available
    cb_labels = [c.label for c in at.checkbox]
    # q3 valid_json fails on Model B only -> the B rule-failure filter appears, A does not.
    assert "Model B rule failures" in cb_labels
    assert "Model A rule failures" not in cb_labels
    # Summary metrics table rendered (Polars -> st.dataframe).
    assert len(at.dataframe) >= 1


def test_orphan_runs_are_surfaced_and_selectable(populated_runs: Path):
    """P0#2: the orphan folder is announced and listed in the selector ([Orphan] tag, P1#7)."""
    at = _set_view(_app(), VIEW_RESULTS)
    assert not at.exception
    assert any("orphan" in w.value.lower() for w in at.warning)
    # The selector lists it — proto options may carry raw names OR format_run_label
    # output ("… · Unknown run · [Orphan]"), so accept either representation.
    all_opts = [str(o) for s in at.selectbox for o in (s.options or [])]
    assert any("run_smoke_orphan" in o or "[Orphan]" in o for o in all_opts)


def test_orphan_run_report_degrades_gracefully(populated_runs: Path):
    """P0#1: selecting the orphan renders degraded notes + a best-effort report, never raises.

    The fixture orphan keeps a readable ``suite.jsonl``, so the strict ID join
    still produces (answer-less) question rows — the degradation is announced
    via ``RunReport.degraded`` warnings instead of an empty view.
    """
    at = _set_view(_app(), VIEW_RESULTS, eval2_selected_run="run_smoke_orphan")
    assert not at.exception
    warnings_lower = " | ".join(w.value.lower() for w in at.warning)
    assert "orphan" in warnings_lower       # P0#2 banner + degraded meta.json note
    assert any("run_smoke_orphan" in s.value for s in at.subheader)  # report header rendered


# --- View 3: 🏆 Personal Leaderboard & History (Pillar 4) -------------------------------------

def test_leaderboard_empty_state(runs_dir: Path):
    at = _set_view(_app(), VIEW_LEADERBOARD)
    assert not at.exception
    assert any("No completed runs yet" in i.value for i in at.info)


def test_leaderboard_populated(populated_runs: Path):
    """Polars cross-run summaries render: rankings + quant history + regression + all runs."""
    at = _set_view(_app(), VIEW_LEADERBOARD)
    assert not at.exception
    # Leaderboard / quantization-history / all-runs tables all render.
    assert len(at.dataframe) >= 2
    assert any("smoke/model-a" in d.value.to_string() for d in at.dataframe)
    assert any("Ranking priority" in c.value for c in at.caption)
    # The orphan folder is excluded from rankings but announced (P0#2).
    assert any("orphan" in w.value.lower() for w in at.warning)


# --- Tier-2 model-card UX (2026-12-21): clean bullets + badges + ui_lang alignment ---

_TIER2_MODEL = "ui-test/model-card-lang"

# Seed card: dict items (with/without why), a legacy plain-string item, junk
# items, an unknown key (🧪 fallback) and the five example domain keys.
_TIER2_LLM_TR = {
    "source": "llm", "model_id": _TIER2_MODEL, "judge_model": "smoke-judge", "lang": "tr",
    "specialty_scores": {"coding": 3, "turkish": 3}, "suggested_specialty": "coding",
    "capabilities": ["Türkçe sohbet", "Python code generation", "Uzun bağlam"],
    "recommended_tests": [
        {"test_type": "humaneval_mbpp", "why": "Model kartı kod üretimini açıkça beyan ediyor."},
        {"test_type": "gsm8k_math", "why": "GSM8K sonuçları kartta yüksek gösteriliyor."},
        {"test_type": "turkish_mmlu", "why": ""},
        {"test_type": "ifeval", "why": "Talimat uyumu kartta iddia ediliyor."},
        {"test_type": "truthfulqa", "why": "Halüsinasyon ölçümü kartta geçiyor."},
        {"test_type": "mystery_bench", "why": "Bilinmeyen anahtar — 🧪 yedeği devrede."},
        "constraint_stress",                     # legacy plain-string item
        {"why": "test_type yok — atlanmalı"},     # junk: dict without test_type
        None, 42,                                 # junk: non-string items
    ],
    "summary": "Türkçe odaklı, kod üretiminde de güçlü bir model.",
    "analyzed_at": "2026-12-21T00:00:00",
}
_TIER2_LLM_EN = {
    **_TIER2_LLM_TR,
    "lang": "en",
    "capabilities": ["Turkish chat", "Python code generation", "Long context"],
    "recommended_tests": [
        {"test_type": "humaneval_mbpp", "why": "The card explicitly states code generation."},
    ],
    "summary": "A Turkish-focused model that is also strong at code generation.",
}


@pytest.fixture
def tier2_cache_file(runs_dir: Path) -> Path:
    """The hermetic profiler cache path patched by the ``runs_dir`` fixture."""
    return mp.PROFILE_CACHE_FILE


def _seed_tier2_profile(cache_file: Path, llm_by_lang: dict[str, dict]) -> None:
    """Write a Tier-2 profile into the hermetic cache so the card renders on load."""
    latest = next(iter(llm_by_lang))
    profile = {
        "model_id": _TIER2_MODEL, "generated_at": "2026-12-21T00:00:00", "tier": 2,
        "taxonomy_version": mp.load_taxonomy()["version"],
        "specialty": "coding", "specialty_label": "Coding", "confidence": 0.9,
        "specialty_scores": {"coding": 6.0}, "language_scores": {}, "hf_languages": [],
        "detected_benchmarks": [], "recommended_datasets": [], "evidence_sources": [],
        "llm_analysis": llm_by_lang[latest],
        "llm_analysis_lang": latest,
        "llm_analyses_by_lang": llm_by_lang,
    }
    mp.save_profile_cache({_TIER2_MODEL: profile}, cache_file)


def test_tier2_card_renders_clean_bullets_and_badges(tier2_cache_file: Path):
    """Tier-2 card: domain-icon bullets (TR by default) + badge tags — no dict reprs."""
    _seed_tier2_profile(tier2_cache_file, {"tr": _TIER2_LLM_TR})
    at = _app()
    at.session_state["eval2_a_hf"] = _TIER2_MODEL
    at.run()
    assert not at.exception
    md = [m.value for m in at.markdown]
    joined = "\n".join(md)
    # dict items -> "- {icon} **{domain label} (`test_type`):** why" (sidebar default = TR)
    assert any("💻 **Kodlama (`humaneval_mbpp`):** Model kartı kod üretimini açıkça beyan ediyor." in v for v in md)
    assert any("🧮 **Matematik (`gsm8k_math`):**" in v for v in md)
    assert any("🇹🇷 **Türkçe (`turkish_mmlu`)**" in v for v in md)  # empty why -> no colon tail
    assert any("📋 **Talimat Uyumu (`ifeval`):**" in v for v in md)
    assert any("🛡️ **Halüsinasyon Direnci (`truthfulqa`):**" in v for v in md)
    assert any("🧪 **`mystery_bench`:**" in v for v in md)          # unknown key -> 🧪 fallback (no label parens)
    # legacy plain-string item renders through the same domain mapping
    assert any("📋 **Talimat Uyumu (`constraint_stress`)**" in v for v in md)
    # never raw Python reprs; junk items dropped
    assert "'test_type'" not in joined and "{'" not in joined
    assert "atlanmalı" not in joined
    # capabilities -> comma-separated badge tags
    assert any(v.startswith("**Capabilities:**") and ":gray-badge[Türkçe sohbet]" in v for v in md)
    assert ":gray-badge[Python code generation]" in joined
    # summary + footer (analysis language + judge model)
    assert any("Türkçe odaklı" in v for v in md)
    assert any("smoke-judge" in c.value for c in at.caption)


def test_tier2_card_prefers_analysis_for_sidebar_lang(tier2_cache_file: Path):
    """(model_id, lang) cache: the card renders the analysis matching the SIDEBAR language.

    Fix 1 (2026-12-21): the language comes from the sidebar's "Judge Explanation
    Language" selector (``judge_lang`` / widget key ``sidebar_judge_lang``) — the
    dead ``ui_lang`` key used to pin the card to one language and fall back to
    stale cached analyses when Turkish was selected.
    """
    _seed_tier2_profile(tier2_cache_file, {"tr": _TIER2_LLM_TR, "en": _TIER2_LLM_EN})
    at = _app()
    at.session_state["eval2_a_hf"] = _TIER2_MODEL
    at.session_state["judge_lang"] = "tr"
    at.session_state["sidebar_judge_lang"] = "tr"
    at.run()
    assert not at.exception
    md_tr = "\n".join(m.value for m in at.markdown)
    assert "Türkçe odaklı" in md_tr and "Turkish-focused model" not in md_tr
    assert "💻 **Kodlama (`humaneval_mbpp`):**" in md_tr
    # the user flips the SIDEBAR selector to English -> the EN analysis renders instead
    at.radio(key="sidebar_judge_lang").set_value("en")
    at.run()
    assert not at.exception
    md_en = "\n".join(m.value for m in at.markdown)
    assert "Turkish-focused model" in md_en and "Türkçe odaklı" not in md_en
    assert "💻 **Coding (`humaneval_mbpp`):**" in md_en  # EN domain labels
    assert ":gray-badge[Turkish chat]" in md_en
    assert any("Analysis language: English" in c.value for c in at.caption)


def test_tier2_button_forwards_sidebar_lang_to_analyze_and_cache(
    tier2_cache_file: Path, monkeypatch: pytest.MonkeyPatch
):
    """✨ Analyze button passes the SIDEBAR language (normalized tr/en) downstream."""
    calls: list[dict] = []

    def fake_analyze(model_id, readme_text, **kw):
        calls.append({"model_id": model_id, "readme": readme_text, **kw})
        return {"model_id": model_id, "tier": 2, "llm_analysis": {"summary": "x"}}

    monkeypatch.setattr(mp, "analyze_and_cache", fake_analyze)
    monkeypatch.setattr(mp, "fetch_readme_text", lambda *a, **k: "# README body")
    _seed_tier2_profile(tier2_cache_file, {"tr": _TIER2_LLM_TR})
    at = _app()
    at.session_state["eval2_a_hf"] = _TIER2_MODEL
    at.session_state["judge_lang"] = "en"
    at.session_state["sidebar_judge_lang"] = "en"
    at.session_state["openai_api_key"] = "sk-test"  # cloud-judge gate: key + judge model
    at.session_state["judge_model"] = "smoke-judge"
    at.run()
    btn = next(b for b in at.button if "Analyze Model Card" in (b.label or ""))
    btn.click()
    at.run()
    assert not at.exception
    assert len(calls) == 1
    assert calls[0]["lang"] == "en"                 # sidebar language (normalized) forwarded
    assert calls[0]["model_id"] == _TIER2_MODEL
    assert calls[0]["readme"] == "# README body"
    assert calls[0]["model_name"]                   # judge model resolved from the sidebar
    assert any("cached" in s.value.lower() for s in at.success)  # flash after st.rerun()


# --- Fix 1 & 3 (2026-12-21): sidebar language key, localized spinner, judge progress -----------
# Pure-helper unit tests import the page module directly (main() is guarded behind
# __name__ == "__main__", so importing only defines functions/constants — the same
# top-level code AppTest executes), then drive them with a fake `st`.

def _load_page_module():
    """Import ``pages/2_Eval_Lab.py`` as a plain module for pure-helper unit tests."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("eval_lab_page_under_test", PAGE)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _FakeSession:
    """Minimal ``st.session_state`` stand-in (dict ``get``/``in`` semantics only)."""

    def __init__(self, state: dict):
        self._state = dict(state)

    def get(self, key, default=None):
        return self._state.get(key, default)

    def __contains__(self, key):
        return key in self._state


class _FakeSt:
    """Fake ``streamlit`` module object exposing only ``session_state``."""

    def __init__(self, state: dict):
        self.session_state = _FakeSession(state)


def test_active_ui_lang_reads_sidebar_judge_lang_key(monkeypatch):
    """Fix 1: ``_active_ui_lang`` resolves the SIDEBAR language state.

    app.py's "Judge Explanation Language" radio writes ``judge_lang`` (widget
    key ``sidebar_judge_lang``). The old ``ui_lang`` key is never set anywhere
    in the app — reading it pinned Tier-2 to one language and made the card
    fall back to stale cached analyses when Turkish was selected. Unset/blank
    falls back to Turkish (the app's session default); loose spellings and the
    widget-key fallback are normalized via ``mp.normalize_lang``.
    """
    page = _load_page_module()
    cases = [
        ({}, "tr"),                                                    # app default
        ({"judge_lang": "tr"}, "tr"),
        ({"judge_lang": "en"}, "en"),
        ({"judge_lang": "TR"}, "tr"),                                  # loose spellings
        ({"judge_lang": "EN"}, "en"),
        ({"judge_lang": "  tr-TR  "}, "tr"),
        ({"judge_lang": "Türkçe"}, "tr"),
        ({"sidebar_judge_lang": "en"}, "en"),                          # widget-key fallback
        ({"judge_lang": "en", "sidebar_judge_lang": "tr"}, "en"),      # judge_lang wins
        ({"judge_lang": "", "sidebar_judge_lang": "en"}, "en"),        # blank -> widget key
        ({"judge_lang": None}, "tr"),                                  # unset -> Turkish default
        ({"judge_lang": "   "}, "tr"),
        ({"ui_lang": "EN"}, "tr"),                                     # the dead key is ignored
    ]
    for state, expected in cases:
        monkeypatch.setattr(page, "st", _FakeSt(state))
        assert page._active_ui_lang() == expected, state


def test_tier2_spinner_text_is_localized_tr_en():
    """Fix 3: the Tier-2 spinner copy follows the sidebar language (TR/EN).

    ``_tier2_judge_target`` labels ALREADY carry inline backticks (``cloud judge
    `gpt-6-luna` ``), so the helper must strip them before wrapping — otherwise
    the spinner shows stray `` characters (``gpt-6-luna`` üzerinden``).
    """
    page = _load_page_module()
    # realistic labels exactly as _tier2_judge_target builds them (backticks included)
    cloud_label = "cloud judge `gpt-6-luna`"
    local_label = "local endpoint `qwen2.5-coder:7b` @ http://localhost:11434/v1"
    tr = page._tier2_spinner_text(cloud_label, "tr")
    en = page._tier2_spinner_text(local_label, "en")
    assert "Model kartı analiz ediliyor" in tr and "gpt-6-luna" in tr
    assert "Analyzing model card with" in en and "qwen2.5-coder:7b" in en
    # inline backticks stripped -> ONE clean inline-code span, no stray "``"
    assert "``" not in tr and "``" not in en
    assert "`cloud judge gpt-6-luna` üzerinden" in tr
    assert "Analyzing model card with local endpoint qwen2.5-coder:7b @ http://localhost:11434/v1" in en
    # loose spellings still resolve (normalize_lang)
    assert "Model kartı" in page._tier2_spinner_text("m", "TR")
    assert "Analyzing" in page._tier2_spinner_text("m", "EN")


def test_judge_progress_cb_renders_per_question_progress(monkeypatch):
    """Fix 3: Judge/Re-Judge ticks render via render_progress_bar (convention #1)
    with the per-question ``i / total`` counter + remaining count appended.

    Mirrors the messages core.eval_judge actually emits: cloud + local-endpoint
    loops tick ``"[model] i/total judged"``, local GGUF/HF batches tick
    ``"[model] i/total OK|ERROR"``; preparing/loading/token-generation ticks and
    the final summary pass through unchanged.
    """
    page = _load_page_module()
    calls: list[tuple] = []
    monkeypatch.setattr(
        page, "render_progress_bar", lambda slot, frac, text: calls.append((slot, frac, text))
    )
    slot = object()
    cb = page._judge_progress_cb(slot)
    cb(0.0, "Preparing judge ...")                        # no counter -> as-is
    cb(0.3, "[smoke-judge] 3/10 judged")                  # cloud loop tick
    cb(0.7, "[model.gguf] 7/10 OK")                       # local batch tick
    cb(1.0, "[model.gguf] 10/10 ERROR")                   # last item done
    cb(0.35, "[model] Generating (57/256 tokens)...")     # token tick -> as-is
    cb(1.0, "Run r1: judged 10/10 questions")             # final summary -> as-is
    assert calls[0] == (slot, 0.0, "⚖️ Preparing judge ...")
    assert calls[1] == (slot, 0.3, "⚖️ [smoke-judge] 3/10 judged · 7 remaining")
    assert calls[2] == (slot, 0.7, "⚖️ [model.gguf] 7/10 OK · 3 remaining")
    assert calls[3] == (slot, 1.0, "⚖️ [model.gguf] 10/10 ERROR · complete")
    assert calls[4] == (slot, 0.35, "⚖️ [model] Generating (57/256 tokens)...")
    assert calls[5] == (slot, 1.0, "⚖️ Run r1: judged 10/10 questions")


def test_tier2_analyze_action_runs_inside_localized_spinner(
    tier2_cache_file: Path, monkeypatch: pytest.MonkeyPatch
):
    """Fix 3: the WHOLE ✨ Analyze action (fetch + judge call) runs inside ONE
    ``st.spinner`` whose copy follows the sidebar language (TR/EN).

    AppTest has no spinner accessor, so ``streamlit.spinner`` is spied on (the
    real spinner still runs — only the text is recorded).
    """
    import streamlit as st_real

    seen: list[str] = []
    real_spinner = st_real.spinner

    def spy(*args, **kwargs):
        if args:
            seen.append(str(args[0]))
        return real_spinner(*args, **kwargs)

    monkeypatch.setattr(mp, "analyze_and_cache",
                        lambda model_id, readme_text, **kw: {"model_id": model_id, "tier": 2})
    monkeypatch.setattr(mp, "fetch_readme_text", lambda *a, **k: "# README body")
    monkeypatch.setattr(st_real, "spinner", spy)
    _seed_tier2_profile(tier2_cache_file, {"tr": _TIER2_LLM_TR})

    at = _app()
    at.session_state["eval2_a_hf"] = _TIER2_MODEL
    at.session_state["openai_api_key"] = "sk-test"   # cloud-judge gate: key + judge model
    at.session_state["judge_model"] = "smoke-judge"
    at.session_state["judge_lang"] = "tr"
    at.session_state["sidebar_judge_lang"] = "tr"
    at.run()
    next(b for b in at.button if "Analyze Model Card" in (b.label or "")).click()
    at.run()
    assert not at.exception
    assert any("Model kartı analiz ediliyor" in s for s in seen)   # TR spinner copy

    # flip the sidebar selector -> the next click spins with the EN copy
    seen.clear()
    at.radio(key="sidebar_judge_lang").set_value("en")
    at.run()
    next(b for b in at.button if "Analyze Model Card" in (b.label or "")).click()
    at.run()
    assert not at.exception
    assert any("Analyzing model card with" in s for s in seen)     # EN spinner copy


# --- "🔎 List models" loading feedback (2026-12-21): shared Arena picker in the v2 judge panel ---
# The v2 judge panel renders ARENA's `_render_judge_source_picker` via `_arena_module()`, so these
# AppTest runs verify the localized spinner + status feedback works consistently in Eval Lab
# (the picker implementation is shared with pages/1_Arena.py — one source of truth, TASK_SPEC §0).

_ARENA_MOD_KEY = "llm_eval_lab_arena_page"  # must match pages/2_Eval_Lab.py


def _arm_list_models_spy(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Spy on ``streamlit.spinner`` (the real spinner still runs) and record its texts."""
    import streamlit as st_real

    seen: list[str] = []
    real_spinner = st_real.spinner

    def spy(*args, **kwargs):
        if args:
            seen.append(str(args[0]))
        return real_spinner(*args, **kwargs)

    monkeypatch.setattr(st_real, "spinner", spy)
    return seen


def _open_local_judge_picker(at: AppTest) -> None:
    """Flip the shared judge picker to 'local' and assert the List models button rendered."""
    at.radio(key="eval2_judge_kind").set_value("local")
    at.run()
    assert not at.exception
    assert any("List models" in (b.label or "") for b in at.button)


def test_list_models_shows_localized_spinner_and_status(
    populated_runs: Path, monkeypatch: pytest.MonkeyPatch
):
    """'🔎 List models' probes inside a localized spinner + render_progress_bar status line.

    TR (sidebar default) -> TR spinner copy; flipping the sidebar language to EN
    switches the copy. Success stores the model list in session state and
    populates the 'Local model' selectbox — the picker contract is unchanged.
    """
    seen = _arm_list_models_spy(monkeypatch)
    at = _set_view(_app(), VIEW_RESULTS, eval2_selected_run="run_smoke_single")
    arena_mod = sys.modules.get(_ARENA_MOD_KEY)
    assert arena_mod is not None  # loaded while the judge panel rendered

    def fake_fetch(base_url, api_key="local", timeout=8.0, auto_start=True,
                   unsloth_start_cmd="", lang="tr", progress_cb=None, stop_check=None):
        assert base_url  # endpoint URL forwarded from the picker
        assert lang in ("tr", "en")  # sidebar judge_lang forwarded (2026-12-21 UX task)
        assert stop_check is not None  # cancel-task: the worker forwards make_stop_check (convention #2)
        if progress_cb is not None:
            progress_cb("Querying /v1/models...")  # stage hook -> status line
        return ["qwen2.5-coder:7b", "llama3.1:8b"]

    monkeypatch.setattr(arena_mod, "fetch_openai_models", fake_fetch)
    _open_local_judge_picker(at)
    at.button(key="eval2_judge_fetch").click()
    at.run()
    assert not at.exception
    # localized TR spinner (sidebar judge_lang default = tr) + stage status line
    assert any("Yerel sunucudan modeller sorgulanıyor (Ollama)" in s for s in seen)
    assert any("run-prog-fill" in m.value for m in at.markdown)  # render_progress_bar (convention #1)
    # picker contract: session state + populated 'Local model' selectbox
    assert at.session_state["eval2_judge_models"] == ["qwen2.5-coder:7b", "llama3.1:8b"]
    assert list(at.selectbox(key="eval2_judge_model").options) == ["qwen2.5-coder:7b", "llama3.1:8b"]

    # EN sidebar language -> EN spinner copy on the next probe
    seen.clear()
    at.radio(key="sidebar_judge_lang").set_value("en")
    at.run()
    at.button(key="eval2_judge_fetch").click()
    at.run()
    assert not at.exception
    assert any("Querying models from Ollama" in s for s in seen)


def test_list_models_error_path_keeps_picker_contract(
    populated_runs: Path, monkeypatch: pytest.MonkeyPatch
):
    """A failed probe: spinner shown, models reset to [], localized (TR→EN) error surfaced."""
    seen = _arm_list_models_spy(monkeypatch)
    at = _set_view(_app(), VIEW_RESULTS, eval2_selected_run="run_smoke_single")
    arena_mod = sys.modules.get(_ARENA_MOD_KEY)
    assert arena_mod is not None

    def boom(base_url, **kw):
        raise RuntimeError("connection refused")

    monkeypatch.setattr(arena_mod, "fetch_openai_models", boom)
    _open_local_judge_picker(at)
    at.button(key="eval2_judge_fetch").click()
    at.run()
    assert not at.exception  # the failure is surfaced, never raised
    assert at.session_state["eval2_judge_models"] == []
    # Localized TR failure copy (sidebar judge_lang default = tr): the exact
    # 2026-12-21 template with the preset label + configured URL interpolated;
    # the raw exception stays in a caption for debugging. Streamlit renders
    # st.error with its own icon and drops a redundant LEADING emoji from the
    # body, so accept the exact spec string or its emoji-stripped rendered form
    # (the pure-string unit test below locks the exact template).
    expected_tr = (
        "❌ Yerel sunucuya bağlanılamadı (Ollama @ http://localhost:11434/v1). Otomatik başlatma "
        "başarısız oldu veya sunucu kapalı; lütfen Ollama uygulamasının açık olduğundan ve port "
        "bilgisinin doğru olduğundan emin olun (veya Sol Menü → API Server Settings kısmından "
        "başlatma komutu tanımlayın)."
    )
    tr_variants = {expected_tr, expected_tr.removeprefix("❌").lstrip()}
    assert any(e.value in tr_variants for e in at.error)
    assert any("connection refused" in c.value for c in at.caption)  # technical detail kept
    assert any("Load the model list first" in c.value for c in at.caption)
    assert any("Yerel sunucudan modeller sorgulanıyor" in s for s in seen)  # feedback was shown

    # EN sidebar language -> the EN failure template on the next probe
    seen.clear()
    at.radio(key="sidebar_judge_lang").set_value("en")
    at.run()
    at.button(key="eval2_judge_fetch").click()
    at.run()
    assert not at.exception
    expected_en = (
        "❌ Could not connect to Ollama at http://localhost:11434/v1. Auto-start was "
        "unavailable or failed; please ensure Ollama is running with the right port "
        "(or configure an auto-start command in Sidebar → API Server Settings)."
    )
    en_variants = {expected_en, expected_en.removeprefix("❌").lstrip()}
    assert any(e.value in en_variants for e in at.error)
    assert any("Querying models from Ollama" in s for s in seen)


# --- Localized probe-failure copy + clean pagination label (2026-12-21) -----------------------
# Pure-helper unit tests: the Arena page module is reused from the picker bridge's
# cache (or imported here — main() is guarded behind __name__ == "__main__").

def _arena_helper_module():
    """The Arena page module — reuse the bridge-cached one, or import it here."""
    mod = sys.modules.get(_ARENA_MOD_KEY)
    if mod is not None:
        return mod
    import importlib.util

    path = BASE_DIR / "pages" / "1_Arena.py"
    spec = importlib.util.spec_from_file_location(_ARENA_MOD_KEY, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[_ARENA_MOD_KEY] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception:
        sys.modules.pop(_ARENA_MOD_KEY, None)
        raise
    return mod


def test_local_probe_error_text_exact_templates():
    """The localized “List models” failure copy matches the 2026-12-21 spec exactly.

    Non-Unsloth servers keep the generic auto-start template; the Unsloth family
    (Studio/Desktop :8888 default, legacy `unsloth run` :8000, vLLM) instead gets
    the step-by-step **Keyless API access** activation guide (2026-12-21 UX task)
    — Studio blocks unauthenticated local API calls until it is enabled in-app.
    """
    arena = _arena_helper_module()
    # Generic template (non-Unsloth) — TR + EN, unchanged.
    tr = arena._local_probe_error_text("Ollama", "http://localhost:11434/v1", lang="tr")
    assert tr == (
        "❌ Yerel sunucuya bağlanılamadı (Ollama @ http://localhost:11434/v1). Otomatik başlatma "
        "başarısız oldu veya sunucu kapalı; lütfen Ollama uygulamasının açık olduğundan ve port "
        "bilgisinin doğru olduğundan emin olun (veya Sol Menü → API Server Settings kısmından "
        "başlatma komutu tanımlayın)."
    )
    en_generic = arena._local_probe_error_text("Ollama", "http://localhost:11434/v1", lang="en")
    assert en_generic == (
        "❌ Could not connect to Ollama at http://localhost:11434/v1. Auto-start was "
        "unavailable or failed; please ensure Ollama is running with the right port "
        "(or configure an auto-start command in Sidebar → API Server Settings)."
    )
    # Unsloth family -> keyless-API activation guide (new IPv4 :8888 default —
    # 2026-12-21 task: Studio's official Windows bind is 127.0.0.1), TR + EN exact.
    unsloth_tr = arena._local_probe_error_text(
        "Unsloth / vLLM", "http://127.0.0.1:8888/v1", lang="tr"
    )
    assert unsloth_tr == (
        "❌ Unsloth Studio sunucusuna bağlanılamadı (http://127.0.0.1:8888/v1). Yerel API erişimini açmak için Unsloth Studio içinde şu adımları izleyin:\n"
        "1. Sol menüden **Ayarlar → Uzak ve LAN (Remote & LAN)** bölümüne girin.\n"
        "2. **Keyless API access** altında **Chat and inference** seçeneğini **Açık (ON)** yapın (isteğe bağlı olarak üstteki **Start automatically** ayarını da açabilirsiniz).\n"
        "3. Ardından burada tekrar **List models** butonuna basın."
    )
    unsloth_en = arena._local_probe_error_text(
        "Unsloth / vLLM", "http://127.0.0.1:8888/v1", lang="en"
    )
    assert unsloth_en == (
        "❌ Could not connect to Unsloth Studio (http://127.0.0.1:8888/v1). To enable local API access inside Unsloth Studio:\n"
        "1. Open **Settings → Remote & LAN** in Unsloth Studio's left sidebar.\n"
        "2. Under **Keyless API access**, turn **Chat and inference** **ON** (optionally enable **Start automatically** at the top).\n"
        "3. Return here and click **List models** again."
    )
    # Language resolution: TR prefix match, EN fallback, "?" for empty values.
    assert arena._local_probe_error_text("Ollama", "http://localhost:11434/v1", lang="TR") == tr
    assert arena._local_probe_error_text("Unsloth / vLLM", "http://127.0.0.1:8888/v1", lang="en-US") == unsloth_en
    assert arena._local_probe_error_text("", "", lang="tr").startswith("❌ Yerel sunucuya bağlanılamadı (? @ ?)")
    # Legacy :8000 (`unsloth run`, incl. the old localhost form) and empty URLs
    # stay in the Unsloth guide family.
    legacy = arena._local_probe_error_text("Unsloth / vLLM", "http://localhost:8000/v1", lang="en")
    assert legacy.startswith("❌ Could not connect to Unsloth Studio (http://localhost:8000/v1).")
    assert "Keyless API access" in legacy
    empty_url = arena._local_probe_error_text("Unsloth / vLLM", "", lang="tr")
    assert empty_url.startswith("❌ Unsloth Studio sunucusuna bağlanılamadı (?).")


def test_list_models_unsloth_guide_not_duplicated_in_caption(
    populated_runs: Path, monkeypatch: pytest.MonkeyPatch
):
    """Unsloth keyless-gate failure: the runner raises the SAME localized guide
    verbatim -> st.error shows it once and the debug caption is OMITTED (the
    3-step block must not render twice — 2026-12-21 dedup task). Also locks the
    new IPv4 default: the Unsloth preset resolves to http://127.0.0.1:8888/v1."""
    at = _set_view(_app(), VIEW_RESULTS, eval2_selected_run="run_smoke_single")
    arena_mod = sys.modules.get(_ARENA_MOD_KEY)
    assert arena_mod is not None  # loaded while the judge panel rendered
    seen: dict = {}

    def raise_guide(base_url, **kw):
        seen["url"] = base_url
        seen["lang"] = kw.get("lang", "tr")
        # Mirrors the runner's Unsloth access-failure path: the RuntimeError
        # message IS the formatted unsloth_studio_setup_text guide.
        raise RuntimeError(arena_mod.unsloth_studio_setup_text(base_url, lang=seen["lang"]))

    monkeypatch.setattr(arena_mod, "fetch_openai_models", raise_guide)
    _open_local_judge_picker(at)
    at.selectbox(key="eval2_judge_srv").set_value("Unsloth / vLLM")
    at.run()
    at.button(key="eval2_judge_fetch").click()
    at.run()
    assert not at.exception
    assert at.session_state["eval2_judge_models"] == []
    # The picker forwarded the NEW IPv4 default URL + the sidebar language.
    assert seen["url"] == "http://127.0.0.1:8888/v1"
    assert seen["lang"] == "tr"
    guide = arena_mod.unsloth_studio_setup_text("http://127.0.0.1:8888/v1", lang="tr")
    # Streamlit renders st.error with its own icon and drops the redundant
    # leading emoji from the body, so match the guide's emoji-free FIRST LINE
    # (URL + interpolation locked) instead of the full prefixed string...
    line1 = "Unsloth Studio sunucusuna bağlanılamadı (http://127.0.0.1:8888/v1)."
    assert line1 in guide  # sanity: the template really carries this line
    assert any(line1 in e.value for e in at.error), "Unsloth keyless guide missing from st.error"
    # ...and the 3-step block is NOT repeated inside the debug caption
    # (dedup: localized == str(exc) -> caption omitted entirely).
    assert not any(line1 in c.value or "Keyless API access" in c.value for c in at.caption)


# --- .env API-key forwarding for local endpoints (2026-12-21 .env-key task) ---------------------
# The shared Arena judge picker resolves the endpoint credential via
# core.runner.resolve_local_api_key (sidebar Custom API Key -> .env family var:
# UNSLOTH_API_KEY / UNSLOTH_TOKEN for "Unsloth / vLLM", OLLAMA_API_KEY,
# LM_STUDIO_API_KEY -> "not-needed") and forwards it to fetch_openai_models.
# These AppTest runs lock the probe-side forwarding (UI layer) — the pure helper
# precedence chain is unit-tested in tests/test_runner.py.


def test_list_models_forwards_env_api_key(populated_runs: Path, monkeypatch: pytest.MonkeyPatch):
    """'🔎 List models' probes with the .env-resolved key: UNSLOTH_API_KEY -> UNSLOTH_TOKEN -> 'not-needed'."""
    at = _set_view(_app(), VIEW_RESULTS, eval2_selected_run="run_smoke_single")
    arena_mod = sys.modules.get(_ARENA_MOD_KEY)
    assert arena_mod is not None  # loaded while the judge panel rendered

    captured: dict = {}

    def fake_fetch(base_url, api_key="local", timeout=8.0, auto_start=True,
                   unsloth_start_cmd="", lang="tr", progress_cb=None, stop_check=None):
        captured["url"] = base_url
        captured["api_key"] = api_key
        return ["gemma-4-26b-a4b"]

    monkeypatch.setattr(arena_mod, "fetch_openai_models", fake_fetch)
    # Hermetic env: clear the family vars (app.py's load_dotenv may have loaded
    # the real .env into os.environ during the first AppTest import).
    for var in ("UNSLOTH_API_KEY", "UNSLOTH_TOKEN", "OLLAMA_API_KEY", "LM_STUDIO_API_KEY"):
        monkeypatch.delenv(var, raising=False)

    _open_local_judge_picker(at)
    at.selectbox(key="eval2_judge_srv").set_value("Unsloth / vLLM")
    at.run()
    at.button(key="eval2_judge_fetch").click()
    at.run()
    assert not at.exception
    assert captured["url"] == "http://127.0.0.1:8888/v1"
    # Nothing configured in .env -> the "not-needed" sentinel (NOT the OpenAI cloud key).
    assert captured["api_key"] == "not-needed"

    # .env UNSLOTH_API_KEY set -> forwarded verbatim to fetch_openai_models.
    monkeypatch.setenv("UNSLOTH_API_KEY", "sk-unsloth-env-123")
    at.button(key="eval2_judge_fetch").click()
    at.run()
    assert not at.exception
    assert captured["api_key"] == "sk-unsloth-env-123"

    # Primary var unset -> UNSLOTH_TOKEN fallback.
    monkeypatch.delenv("UNSLOTH_API_KEY")
    monkeypatch.setenv("UNSLOTH_TOKEN", "unsloth-tok-456")
    at.button(key="eval2_judge_fetch").click()
    at.run()
    assert not at.exception
    assert captured["api_key"] == "unsloth-tok-456"

    # Ollama preset: OLLAMA_API_KEY when set in .env, otherwise "not-needed".
    monkeypatch.delenv("UNSLOTH_TOKEN")
    at.selectbox(key="eval2_judge_srv").set_value("Ollama")
    at.run()
    at.button(key="eval2_judge_fetch").click()
    at.run()
    assert not at.exception
    assert captured["url"] == "http://localhost:11434/v1"
    assert captured["api_key"] == "not-needed"
    monkeypatch.setenv("OLLAMA_API_KEY", "ollama-env-tok")
    at.button(key="eval2_judge_fetch").click()
    at.run()
    assert not at.exception
    assert captured["api_key"] == "ollama-env-tok"


def test_list_models_unsloth_401_shows_auth_rejected_guidance(
    populated_runs: Path, monkeypatch: pytest.MonkeyPatch
):
    """401/403 (server IS reachable, auth rejected) -> the DISTINCT auth-rejected guidance.

    Mirrors the runner's UnslothAuthRejectedError path: st.error carries the
    'çalışıyor ancak kimlik doğrulamayı reddetti' copy with BOTH fixes (.env
    UNSLOTH_API_KEY or Keyless API access), never the dead-port 'bağlanılamadı'
    line, and the dedup contract holds (no raw-exception caption).
    """
    from core import runner as runner_mod

    at = _set_view(_app(), VIEW_RESULTS, eval2_selected_run="run_smoke_single")
    arena_mod = sys.modules.get(_ARENA_MOD_KEY)
    assert arena_mod is not None

    def raise_401(base_url, **kw):
        lang = kw.get("lang", "tr")
        msg = runner_mod.unsloth_studio_setup_text(base_url, lang=lang, auth_rejected=True)
        raise runner_mod.UnslothAuthRejectedError(msg, status_code=401, base_url=base_url)

    monkeypatch.setattr(arena_mod, "fetch_openai_models", raise_401)
    _open_local_judge_picker(at)
    at.selectbox(key="eval2_judge_srv").set_value("Unsloth / vLLM")
    at.run()
    at.button(key="eval2_judge_fetch").click()
    at.run()
    assert not at.exception
    assert at.session_state["eval2_judge_models"] == []
    # Streamlit drops the redundant leading emoji from st.error bodies -> match
    # the emoji-free FIRST LINE (URL + interpolation locked).
    line1 = (
        "Unsloth Studio (http://127.0.0.1:8888/v1) çalışıyor ancak "
        "kimlik doğrulamayı reddetti (HTTP 401/403)"
    )
    assert any(line1 in e.value for e in at.error), "401 auth-rejected guidance missing from st.error"
    err_joined = "\n".join(e.value for e in at.error)
    assert ".env" in err_joined and "UNSLOTH_API_KEY" in err_joined  # .env fix path
    assert "Keyless API access" in err_joined and "Chat and inference" in err_joined  # in-app fix
    assert "bağlanılamadı" not in err_joined  # NOT the connection-refused copy
    # Dedup: the runner's message IS the guidance -> no raw-exception caption.
    assert not any("UnslothAuthRejectedError" in c.value for c in at.caption)


# --- ⏹️ Cancel button for the "🔎 List models" probe (2026-12-21 cancel task) -------------------
# The shared Arena picker now runs fetch_openai_models in a daemon thread and
# polls it with a short sleep(0.15)+st.rerun() loop, rendering a ⏹️ İptal Et /
# ⏹️ Cancel button whose ONLY job is setting the probe's stop_event; the
# runner-side stop_check (convention #2) turns it into a RunStopped and the
# finalize step renders the localized cancellation banner + clean state reset.
# AppTest drives widget values per script run and the poll loop keeps at.run()
# busy until the worker finishes — so the Cancel button's return value is
# simulated at the widget-FUNCTION level (the same spy technique this suite
# already uses for st.spinner). Everything the button drives — stop_event.set(),
# the runner-side stop contract and the finalize/banner/reset — is the REAL
# production code path.


def test_list_models_cancel_button_stops_probe(
    populated_runs: Path, monkeypatch: pytest.MonkeyPatch
):
    """⏹️ Cancel: stop_event -> RunStopped -> localized banner + clean reset (TR & EN)."""
    import time as _time

    import streamlit as st_real

    at = _set_view(_app(), VIEW_RESULTS, eval2_selected_run="run_smoke_single")
    arena_mod = sys.modules.get(_ARENA_MOD_KEY)
    assert arena_mod is not None  # loaded while the judge panel rendered

    def slow_fetch(base_url, api_key="local", timeout=8.0, auto_start=True,
                   unsloth_start_cmd="", lang="tr", progress_cb=None, stop_check=None):
        """Stand-in for a slow probe honoring the runner's stop contract."""
        if progress_cb is not None:
            progress_cb("Querying /v1/models...")
        for _ in range(400):  # up to ~10 s — the cancel must beat this
            if stop_check is not None and stop_check():
                raise arena_mod.RunStopped("Model listing cancelled by user.")
            _time.sleep(0.025)
        return ["should-not-be-shown"]

    monkeypatch.setattr(arena_mod, "fetch_openai_models", slow_fetch)

    # Simulate the user clicking ⏹️: return True for the probe's cancel key
    # (every other button still registers through the real st.button).
    clicked_labels: list[str] = []
    real_button = st_real.button

    def fake_button(label, *args, **kwargs):
        if str(kwargs.get("key", "")).endswith("_probe_cancel"):
            clicked_labels.append(str(label))
            return True
        return real_button(label, *args, **kwargs)

    monkeypatch.setattr(st_real, "button", fake_button)

    _open_local_judge_picker(at)
    at.button(key="eval2_judge_fetch").click()
    at.run()
    assert not at.exception

    # TR (sidebar judge_lang default): the ⏹️ İptal Et button rendered + "clicked".
    assert clicked_labels and "İptal Et" in clicked_labels[0]
    # Localized cancellation banner (exact 2026-12-21 template; Streamlit
    # renders st.info with its own icon and drops the leading emoji ->
    # accept both forms, same convention as the st.error tests above).
    banner_tr = "ℹ️ Model listeleme kullanıcı tarafından iptal edildi."
    tr_variants = {banner_tr, banner_tr.removeprefix("ℹ️").lstrip()}
    assert any(i.value in tr_variants for i in at.info)
    # Clean reset: no models, probe state purged, picker hint restored.
    assert at.session_state["eval2_judge_models"] == []
    assert at.session_state.get("eval2_judge_probe") is None
    assert any("Load the model list first" in c.value for c in at.caption)

    # EN sidebar language -> ⏹️ Cancel label + EN banner on the next probe.
    clicked_labels.clear()
    at.radio(key="sidebar_judge_lang").set_value("en")
    at.run()
    at.button(key="eval2_judge_fetch").click()
    at.run()
    assert not at.exception
    assert clicked_labels and "Cancel" in clicked_labels[0]
    banner_en = "ℹ️ Model listing cancelled by user."
    en_variants = {banner_en, banner_en.removeprefix("ℹ️").lstrip()}
    assert any(i.value in en_variants for i in at.info)
    assert at.session_state["eval2_judge_models"] == []
    assert at.session_state.get("eval2_judge_probe") is None


def test_pagination_label_helper_is_plain_text():
    """Pager label is plain text — the old `Page **1** / 1` leaked literal asterisks."""
    page = _load_page_module()
    assert page._pagination_label({"page": 1, "total_pages": 1, "total": 16}) == "Page 1 / 1 · 16 question(s)"
    multi = page._pagination_label({"page": 2, "total_pages": 3, "total": 41})
    assert multi == "Page 2 / 3 · 41 question(s)"
    assert "**" not in multi


def test_pagination_bar_renders_without_literal_markdown(populated_runs: Path):
    """The rendered results view shows a clean pager (no raw `**`) for the 3-question run."""
    at = _set_view(_app(), VIEW_RESULTS, eval2_selected_run="run_smoke_single")
    assert not at.exception
    pager = [m.value for m in at.markdown if "question(s)" in m.value]
    assert pager, "pagination bar markdown was not rendered"
    assert all("Page **" not in v for v in pager)
    assert any("Page 1 / 1 · 3 question(s)" in v for v in pager)
