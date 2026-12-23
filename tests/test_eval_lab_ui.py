"""AppTest smoke tests for ``pages/2_Eval_Lab.py`` (Eval Lab — Step 6).

Verifies that all three top views render cleanly — in the empty state, with
hand-built ``single`` & ``ab`` runs (one judged), with an orphan run folder
present (P0#2) and on the Pillar-4 leaderboard — **without exceptions**.
Also covers the Tier-2 model-card UX (2026-12-21): clean domain-icon bullets +
badge tags (never raw dict reprs), per-(model_id, lang) analysis selection and
sidebar ``judge_lang`` resolution + forwarding to ``analyze_and_cache`` (the
dead ``ui_lang`` key is gone), the per-question judge progress callback
(Fix 1 & 3, 2026-12-21) and the UNIFIED Tier-2 panel (2026-12-22: sequential
daemon worker + ``render_progress_bar`` stage contract + mid-run cancel keeps
each completed model cached while skipping the rest), plus the Tier-1
visibility + local-GGUF Tier-2 parity fix (2026-12-22: the Tier-1 Model A/B
cards render BEFORE the blocking Tier-2 panel while ``eval2_tier2_state`` is
active; an HF Model A + local ``.gguf`` Model B yield TWO targets — the Hub
README for A, the synthetic Tier-1 card for B; a failed README fetch degrades
to the synthetic card, never to a "fetch failed" note) and the full-path
local-GGUF Model B cache-key regression (2026-12-22: a full-path ``spec_b``
canonicalizes to the FILE-NAME key through ``_tier2_targets`` →
``_tier2_worker`` → ``mp.analyze_and_cache`` → ``mp.cache_profile`` so the
Tier-2 expander renders in the dedicated Tier-2 RESULT ROW below the panel on rerun, and worker failure/skip
notes render below the Tier-2 panel instead of vanishing into the never-read
``eval2_tier2_notes`` key), plus the 2026-12-23 profiler layout fix (the
cached Tier-2 expanders moved OUT of the Tier-1 columns into their own
2-column row rendered BELOW ``_render_tier2_panel``: Tier-1 cards → control
panel → result expanders), plus the 2026-12-23 local-GGUF Hub-README upgrade
(a ``.gguf`` target whose official repo is discovered contributes that repo's
REAL ``README.md`` to the judge while the analysis stays cached under the GGUF
FILE NAME).

Fully offline and hermetic:

* ``core.eval_runs.RUNS_DIR`` and ``core.model_profiler.PROFILE_CACHE_FILE``
  are monkeypatched to ``tmp_path`` (the page resolves ``runs_dir`` at call
  time, so every listing/summary/deletion helper follows the patch);
* runs are hand-built with the Step-4/5 artifact writers (``write_jsonl`` +
  ``compute_nlp_metrics_v2``/``build_unjudged_judge_rows``/
  ``compute_summary_metrics`` + ``build_meta``/``save_meta``) — no model
  execution, no judge calls, no network, no HF access;
* the real ``runs/eval`` on disk is never touched (Sütun 5 test hygiene);
* ``mp.resolve_hf_repo_for_gguf`` is stubbed to ``None`` by a module-scoped
  autouse fixture (``_offline_hf_repo_discovery``), so no test can reach for the
  Hub or read the real multi-GB quant under ``models/`` — the ONE discovery test
  re-patches it explicitly.
"""
from __future__ import annotations

import json
import logging
import os
import re
import sys
import threading
import time
import uuid
from contextlib import contextmanager, nullcontext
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

@pytest.fixture(scope="module", autouse=True)
def _offline_hf_repo_discovery():
    """Keep EVERY test in this module hermetic w.r.t. local-GGUF Hub discovery (2026-12-23).

    ``_tier2_worker`` now asks ``mp.resolve_hf_repo_for_gguf`` for the official repo
    behind a ``.gguf`` target (and so does ``mp.profile_model`` under
    ``allow_network=True``). Left unstubbed that would reach for the network (a Hub
    search) and/or read the REAL multi-GB quant under ``models/`` — while this whole
    suite is offline by contract. Stubbing the resolver to ``None`` reproduces the
    pre-2026-12-23 behaviour for every existing test (local GGUF -> synthetic Tier-1
    card); the ONE test that exercises the discovery path re-patches it itself (see
    ``test_tier2_worker_local_gguf_hub_readme_used_but_cached_under_file_name``).
    """
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(mp, "resolve_hf_repo_for_gguf", lambda *args, **kwargs: None)
        yield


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


# --- Tier-1 Model Profile attribution (2026-12-22) ---------------------------------------
# The section used to render the SAME "Model Profile — Tier 1" heading twice in
# ``ab`` mode with no model name on either card. It now attributes every profile
# (``Model: <label>`` in ``single``) and renders BOTH models side by side with a
# merged recommendation list in ``ab``. These tests pin that contract with SEEDED
# Tier-1 profiles (hermetic cache) so the rendered copy is deterministic and the
# suite stays fully offline — no HF Hub, no model execution.

_ATTRIB_MODEL_A = "attrib/model-a"
_ATTRIB_MODEL_B = "attrib/model-b"

# Two profiles with a deliberate overlap: ``shared/dolly`` is recommended by BOTH
# models, ``shared/coder`` only by A and ``shared/chat`` only by B.
_ATTRIB_SPECS: dict[str, dict] = {
    _ATTRIB_MODEL_A: {
        "specialty": "coding", "specialty_label": "Coding", "confidence": 0.82,
        "specialty_scores": {"coding": 6.0, "math_reasoning": 2.0},
        "detected_benchmarks": ["humaneval"],
        "evidence_sources": ["model_id", "hf_config"],
        "recommended_datasets": [
            {"dataset_id": "shared/dolly", "label": "Dolly", "reason": "A wants dolly."},
            {"dataset_id": "shared/coder", "label": "Coder", "reason": "A wants coder."},
        ],
    },
    _ATTRIB_MODEL_B: {
        "specialty": "turkish", "specialty_label": "Turkish", "confidence": 0.61,
        "specialty_scores": {"turkish": 5.0, "general_chat": 1.0},
        "detected_benchmarks": ["mmlu"],
        "evidence_sources": ["model_id"],
        "recommended_datasets": [
            {"dataset_id": "shared/dolly", "label": "Dolly", "reason": "B wants dolly."},
            {"dataset_id": "shared/chat", "label": "Chat", "reason": "B wants chat."},
        ],
    },
}


@pytest.fixture
def profile_cache_file(runs_dir: Path) -> Path:
    """The hermetic profiler cache path patched by the ``runs_dir`` fixture."""
    return mp.PROFILE_CACHE_FILE


def _seed_tier1_profiles(cache_file: Path, specs: dict[str, dict]) -> None:
    """Write deterministic Tier-1 profiles so the section renders without any I/O.

    ``profile_model`` returns a cached entry verbatim when its
    ``taxonomy_version`` matches, so seeding the hermetic cache pins the exact
    specialty/confidence/dataset copy the UI must display.
    """
    tax_version = mp.load_taxonomy()["version"]
    entries: dict[str, dict] = {}
    for model_id, cfg in specs.items():
        entries[model_id] = {
            "model_id": model_id, "generated_at": "2026-12-22T00:00:00", "tier": 1,
            "taxonomy_version": tax_version,
            "specialty": cfg["specialty"], "specialty_label": cfg["specialty_label"],
            "confidence": cfg["confidence"], "specialty_scores": cfg["specialty_scores"],
            "language_scores": {}, "hf_languages": [],
            "detected_benchmarks": cfg["detected_benchmarks"],
            "recommended_datasets": cfg["recommended_datasets"],
            "evidence_sources": cfg["evidence_sources"], "llm_analysis": None,
        }
    mp.save_profile_cache(entries, cache_file)


def _open_run_view(model_a: str, *, mode: str = erun.MODE_SINGLE, model_b: str = "") -> AppTest:
    """Run the benchmark view with both HF specs pinned (machine-independent)."""
    at = _app()
    at.session_state["eval2_mode"] = mode
    at.session_state["eval2_a_hf"] = model_a
    if mode == erun.MODE_AB:
        at.session_state["eval2_b_hf"] = model_b
    at.run()
    return at


def test_single_mode_shows_model_attribution_caption(profile_cache_file: Path):
    """``single`` mode names the profiled model right under the Tier-1 heading."""
    _seed_tier1_profiles(profile_cache_file, {_ATTRIB_MODEL_A: _ATTRIB_SPECS[_ATTRIB_MODEL_A]})
    at = _open_run_view(_ATTRIB_MODEL_A)
    assert not at.exception
    md = [m.value for m in at.markdown]
    assert any("Model Profile — Tier 1" in v for v in md)
    # THE attribution: a caption directly naming the active model.
    caps = [c.value for c in at.caption]
    assert f"Model: {_ATTRIB_MODEL_A}" in caps
    # The caption must not pretend a second model is on the card.
    assert not any("Model B (Candidate)" in v for v in md)
    # Single-mode recommendation list keeps its historical look.
    assert any(
        "Recommended HF datasets (used by the suite selector below)" in c for c in caps
    )
    assert any("`shared/dolly`" in c and "A wants dolly." in c for c in caps)


def test_ab_mode_profiles_and_shows_both_models_side_by_side(
    profile_cache_file: Path, monkeypatch: pytest.MonkeyPatch
):
    """``ab`` mode profiles BOTH specs and labels each column with its own model."""
    _seed_tier1_profiles(
        profile_cache_file, {_ATTRIB_MODEL_A: _ATTRIB_SPECS[_ATTRIB_MODEL_A],
                             _ATTRIB_MODEL_B: _ATTRIB_SPECS[_ATTRIB_MODEL_B]}
    )
    calls: list[str] = []
    real_profile_model = mp.profile_model

    def _spy(model_id: str, *args, **kwargs) -> dict:
        calls.append(str(model_id))
        return real_profile_model(model_id, *args, **kwargs)

    monkeypatch.setattr(mp, "profile_model", _spy)
    at = _open_run_view(_ATTRIB_MODEL_A, mode=erun.MODE_AB, model_b=_ATTRIB_MODEL_B)
    assert not at.exception
    # Both models really go through profile_model (A first, then B).
    assert calls == [_ATTRIB_MODEL_A, _ATTRIB_MODEL_B]
    md = [m.value for m in at.markdown]
    # Side-by-side column headers, each naming its own model.
    assert any(f"Model A (Baseline): {_ATTRIB_MODEL_A}" in v for v in md)
    assert any(f"Model B (Candidate): {_ATTRIB_MODEL_B}" in v for v in md)
    # Both columns carry the full stat block (specialty / confidence / evidence).
    metric_labels = [m.label for m in at.metric]
    for label in ("Detected specialty", "Confidence", "Evidence sources"):
        assert metric_labels.count(label) == 2, f"{label} missing from one of the columns"
    # Per-column copy: A is Coding @82%, B is Turkish @61% — proving the two
    # columns really hold two DIFFERENT profiles, not the same one twice.
    specialties = [m.value for m in at.metric if m.label == "Detected specialty"]
    assert "Coding" in specialties and "Turkish" in specialties
    confidences = [m.value for m in at.metric if m.label == "Confidence"]
    assert "82%" in confidences and "61%" in confidences
    evidence = [m.value for m in at.metric if m.label == "Evidence sources"]
    assert evidence == ["2", "1"]  # A has 2 evidence sources, B has 1
    # Confidence + evidence + benchmarks are rendered for BOTH models.
    caps = [c.value for c in at.caption]
    assert sum(1 for c in caps if c.startswith("Specialty scores:")) == 2
    assert sum(1 for c in caps if c.startswith("🏁 Detected benchmarks:")) == 2
    assert any("`humaneval`" in c for c in caps) and any("`mmlu`" in c for c in caps)
    # Dual view replaces the per-card dataset list with ONE merged block.
    assert any("Model Profile Tier 1 (merged)" in v for v in md)
    assert not any("used by the suite selector below" in c for c in caps)


def test_ab_mode_merged_datasets_highlight_both_vs_either(profile_cache_file: Path):
    """The merged list separates datasets recommended by BOTH vs. by ONE model only."""
    _seed_tier1_profiles(
        profile_cache_file, {_ATTRIB_MODEL_A: _ATTRIB_SPECS[_ATTRIB_MODEL_A],
                             _ATTRIB_MODEL_B: _ATTRIB_SPECS[_ATTRIB_MODEL_B]}
    )
    at = _open_run_view(_ATTRIB_MODEL_A, mode=erun.MODE_AB, model_b=_ATTRIB_MODEL_B)
    assert not at.exception
    caps = [c.value for c in at.caption]
    # Overlap counter (1 shared of 3 distinct datasets, 2 single-owner).
    assert any("recommended by **both**: 1" in c and "**either** model only: 2" in c for c in caps)
    # shared/dolly -> "Both models"; the A-only and B-only datasets stay attributed.
    assert any("Both models" in c and "`shared/dolly`" in c for c in caps)
    assert any("Model A only" in c and "`shared/coder`" in c for c in caps)
    assert any("Model B only" in c and "`shared/chat`" in c for c in caps)
    # The single-owner rows never claim both.
    assert not any("Both models" in c and "`shared/coder`" in c for c in caps)


def test_ab_mode_with_unresolvable_model_b_falls_back_to_single_card(profile_cache_file: Path):
    """Degraded ``ab`` (no Model B) still attributes the one profile it can show."""
    _seed_tier1_profiles(profile_cache_file, {_ATTRIB_MODEL_A: _ATTRIB_SPECS[_ATTRIB_MODEL_A]})
    at = _open_run_view(_ATTRIB_MODEL_A, mode=erun.MODE_AB, model_b="")
    assert not at.exception
    md = [m.value for m in at.markdown]
    caps = [c.value for c in at.caption]
    assert f"Model: {_ATTRIB_MODEL_A}" in caps
    assert not any("Model B (Candidate):" in v for v in md)
    assert not any("Model Profile Tier 1 (merged)" in v for v in md)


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
    """Minimal ``st.session_state`` stand-in (dict ``get``/``in``/``[]=`` semantics)."""

    def __init__(self, state: dict):
        self._state = dict(state)

    def get(self, key, default=None):
        return self._state.get(key, default)

    def __contains__(self, key):
        return key in self._state

    def __setitem__(self, key, value):
        self._state[key] = value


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


def test_tier2_progress_bar_stage_contract_tr_en():
    """Replaces the old per-card spinner test (2026-12-22 unified Tier-2 task).

    The ✨ action no longer blocks inside ``st.spinner``: ONE sequential daemon
    worker writes stage ticks into the plain state dict and the script-thread
    poller mirrors them through ``render_progress_bar`` (convention #1) via
    ``_tier2_progress_text`` — localized TR/EN stage copy (``_TIER2_STAGE_TEXT``)
    + the ``Model i/n`` sequential counter. Pure-helper pin of that contract.
    """
    page = _load_page_module()
    # TR (the app's session default): both stages + the A -> B counter contract.
    tr_fetch = page._tier2_progress_text(0, 2, "fetch", "tr")
    tr_analyze = page._tier2_progress_text(1, 2, "analyze", "tr")
    assert "Model 1/2" in tr_fetch and "README alınıyor" in tr_fetch
    assert "Model 2/2" in tr_analyze and "Model kartı analiz ediliyor" in tr_analyze
    # EN sidebar language -> EN stage copy, same counter contract (loose spellings OK).
    assert "Model 1/2" in page._tier2_progress_text(0, 2, "fetch", "en")
    assert "Fetching README" in page._tier2_progress_text(0, 2, "fetch", "en")
    assert "Model 1/2" in page._tier2_progress_text(0, 2, "analyze", "EN")
    assert "Analyzing model card" in page._tier2_progress_text(0, 2, "analyze", "EN")
    # single mode counts 1/1; the final tick still reads the LAST model; unknown
    # stages degrade to the analyze copy (never raise — convention #8).
    assert "Model 1/1" in page._tier2_progress_text(0, 1, "fetch", "tr")
    assert "Model 2/2" in page._tier2_progress_text(2, 2, "analyze", "tr")
    assert "Model kartı analiz ediliyor" in page._tier2_progress_text(0, 1, "bogus", "tr")
    # The stage tables the helpers read are TR/EN-complete + fetch < analyze.
    for stage, texts in page._TIER2_STAGE_TEXT.items():
        assert texts["tr"] and texts["en"], stage
    assert page._TIER2_STAGE_WEIGHTS["fetch"] < page._TIER2_STAGE_WEIGHTS["analyze"]


# --- Unified Tier-2 panel (2026-12-22 task): sequential worker + poller contract -------------
# The per-card "✨ Analyze Model Card with LLM" buttons are replaced by ONE panel
# (ONE shared judge picker on ``_TIER2_JUDGE_SLOT`` + ONE trigger whose label
# follows the target count). A click queues ``eval2_tier2_job`` and launches ONE
# sequential daemon worker that writes into the PLAIN ``eval2_tier2_state`` dict
# (Arena probe contract — never ``st.session_state``); the script-thread poller
# renders the convention-#1 progress bar + the ⏹️ İptal Et / ⏹️ Cancel button
# (key ``eval2_tier2_cancel``) BEFORE its poll loop and guards a wedged worker
# with the ``_TIER2_WATCHDOG_SEC`` wall-clock watchdog. Every completed model is
# persisted IMMEDIATELY (``mp.cache_profile``), so a mid-run cancel keeps the
# finished models on disk and skips the rest. All tests below are fully offline:
# the judge + README fetch are fakes, the profiler cache is hermetic.

_UNI_MODEL_A = "uni/model-a"
_UNI_MODEL_B = "uni/model-b"


def _seed_tier2_card(
    cache_file: Path, model_id: str, llm_by_lang: dict[str, dict],
    *, specialty: str = "coding", specialty_label: str = "Coding", confidence: float = 0.9,
    recommended_datasets: list[dict] | None = None,
) -> None:
    """Merge ONE model's Tier-2 profile (Tier-1 stats + cached card) into the cache.

    Mirrors ``_seed_tier2_profile``'s shape but MERGES into whatever is already
    cached (so both ``ab`` models keep their own attribution + card) and lets
    the caller override the Tier-1 stat fields (two DIFFERENT profiles).
    ``recommended_datasets`` lets the caller give the model dataset
    recommendations — the feed of the Tier-2 merged dataset-recommendations
    section (2026-12-23); the default keeps the historical empty list.
    """
    latest = next(iter(llm_by_lang))
    profile = {
        "model_id": model_id, "generated_at": "2026-12-22T00:00:00", "tier": 2,
        "taxonomy_version": mp.load_taxonomy()["version"],
        "specialty": specialty, "specialty_label": specialty_label, "confidence": confidence,
        "specialty_scores": {specialty: 6.0}, "language_scores": {}, "hf_languages": [],
        "detected_benchmarks": [], "recommended_datasets": recommended_datasets or [],
        "evidence_sources": [],
        "llm_analysis": llm_by_lang[latest],
        "llm_analysis_lang": latest,
        "llm_analyses_by_lang": llm_by_lang,
    }
    cache = mp.load_profile_cache(cache_file)
    cache[model_id] = profile
    mp.save_profile_cache(cache, cache_file)


def test_tier2_button_label_and_fraction_helpers_are_monotonic():
    """Pure-helper contract: the unified button label never reverts to the
    singular form as targets grow, and the progress fraction is clamped to
    [0, 1] + strictly monotone along the worker's real tick sequence
    (completed models, then the fetch < analyze stage order).
    """
    page = _load_page_module()
    one = "✨ Analyze Model Card with LLM"
    both = "✨ Analyze Both Models with LLM"
    assert page._tier2_button_label(0) == one
    assert page._tier2_button_label(1) == one
    assert page._tier2_button_label(2) == both
    # Monotone: once "Both Models", NEVER back to the singular label.
    assert all(page._tier2_button_label(n) == both for n in range(2, 64))
    # Fraction: strictly increasing along the worker's real tick sequence.
    seq = [
        page._tier2_fraction(0, 2, "fetch"),
        page._tier2_fraction(0, 2, "analyze"),
        page._tier2_fraction(1, 2, "fetch"),
        page._tier2_fraction(1, 2, "analyze"),
        page._tier2_fraction(2, 2, "analyze"),
    ]
    assert all(0.0 <= v <= 1.0 for v in seq)
    assert seq == sorted(seq) and len(set(seq)) == len(seq)
    # Junk/degenerate inputs stay in bounds (convention #8 — never raise).
    assert page._tier2_fraction(0, 2) == 0.0
    assert page._tier2_fraction(99, 2, "analyze") == 1.0
    assert page._tier2_fraction(3, 2, None) == 1.0
    assert 0.0 <= page._tier2_fraction(-5, 0, "fetch") <= 1.0


def test_tier2_worker_sequential_ticks_and_caches_both(
    profile_cache_file: Path, monkeypatch: pytest.MonkeyPatch
):
    """Unified trigger -> ONE worker -> targets run SEQUENTIALLY (A then B) with
    ``Model 1/2`` -> ``Model 2/2`` ticks; each completed model is persisted
    immediately, so BOTH end up in the hermetic profiler cache.

    Drives ``_tier2_worker`` directly (the worker is pure script-thread-free:
    it only writes the plain ``state`` dict), so the tick snapshots are exact —
    no thread-timing races.
    """
    page = _load_page_module()
    calls: list[str] = []
    ticks: list[str] = []
    stop_cbs: list = []
    stop_event = threading.Event()
    state: dict = {"active": True, "stop_event": stop_event,
                   "status": "", "progress": 0.0, "done_n": 0}

    def fake_analyze(model_id, readme_text, **kw):
        calls.append(str(model_id))
        ticks.append(str(state.get("status") or ""))  # the tick the poller would render
        stop_cbs.append(kw.get("should_stop"))
        return {"model_id": model_id, "tier": 2, "llm_analysis": {"summary": "x"}}

    monkeypatch.setattr(mp, "analyze_and_cache", fake_analyze)
    monkeypatch.setattr(mp, "fetch_readme_text", lambda *a, **k: "# README body")
    ctx = {
        "targets": [{"model_id": _UNI_MODEL_A}, {"model_id": _UNI_MODEL_B}],
        "lang": "tr", "client": object(), "model_name": "smoke-judge", "hf_token": None,
    }
    page._tier2_worker(state, ctx)

    # Sequential execution: A first, then B — exactly one call each.
    assert calls == [_UNI_MODEL_A, _UNI_MODEL_B]
    # The tick visible to the poller when each judge call starts:
    assert "Model 1/2" in ticks[0] and "Model 2/2" in ticks[1]
    # Convention #2 wiring: every analyze_and_cache got the worker's stop_check.
    assert all(callable(cb) for cb in stop_cbs)
    assert stop_cbs[0]() is False        # event unset -> no stop
    stop_event.set()
    assert stop_cbs[0]() is True         # ⏹️ -> the predicate flips
    # Clean completion + BOTH models persisted per-model (disk-first cache).
    assert state["done"] and state["done_n"] == 2 and state["status_final"] == "completed"
    assert not state.get("cancelled") and not state.get("error")
    cache = mp.load_profile_cache(profile_cache_file)
    assert _UNI_MODEL_A in cache and _UNI_MODEL_B in cache


def test_tier2_unified_button_runs_both_models_sequentially(
    profile_cache_file: Path, monkeypatch: pytest.MonkeyPatch
):
    """End-to-end (AppTest): the unified "✨ Analyze Both Models with LLM" button
    queues ONE job; the sequential worker analyzes ``uni/model-a`` ->
    ``uni/model-b`` (``Model 1/2`` -> ``Model 2/2`` ticks through the
    convention-#1 progress bar) and BOTH models land in the hermetic profiler
    cache; the finalize flashes the "cached" outcome and purges the job.
    """
    # Ensure sys.modules["app"] exists so the page (re-)imported by AppTest binds
    # the SPIED render_progress_bar (``from app import ...`` at page top).
    app_mod = _app_module()
    bar_calls: list[tuple] = []
    monkeypatch.setattr(
        app_mod, "render_progress_bar",
        lambda slot, frac, text: bar_calls.append((float(frac), str(text))),
    )
    calls: list[str] = []

    def fake_analyze(model_id, readme_text, **kw):
        calls.append(str(model_id))
        # Hold each judge call long enough that >=1 poll iteration (page rerun +
        # _TIER2_POLL_SEC sleep) lands inside EACH model's tick window — the
        # worker overwrites state["status"], so a too-fast fake would let the
        # first render miss "Model 1/2" entirely.
        time.sleep(1.5)
        return {"model_id": model_id, "tier": 2, "llm_analysis": {"summary": "x"}}

    monkeypatch.setattr(mp, "analyze_and_cache", fake_analyze)
    monkeypatch.setattr(mp, "fetch_readme_text", lambda *a, **k: "# README body")
    at = _open_run_view(_UNI_MODEL_A, mode=erun.MODE_AB, model_b=_UNI_MODEL_B)
    assert not at.exception
    at.session_state["openai_api_key"] = "sk-test"   # cloud-judge gate: key + judge model
    at.session_state["judge_model"] = "smoke-judge"
    at.run()
    btn = next(b for b in at.button if "Analyze Both Models" in (b.label or ""))
    btn.click()
    at.run()  # AppTest auto-reruns on st.rerun: poll loop -> finalize -> flash
    assert not at.exception
    # Sequential execution: A first, then B — exactly once each.
    assert calls == [_UNI_MODEL_A, _UNI_MODEL_B]
    # Convention-#1 bar mirrored the worker's ticks (TR sidebar default): the
    # sequential counter AND the localized analyze-stage copy. (The fetch tick
    # is microsecond-fast with the fake fetch — its TR/EN contract is pinned
    # deterministically by test_tier2_progress_bar_stage_contract_tr_en.)
    texts = [t for _, t in bar_calls]
    assert any("Model 1/2" in t for t in texts)
    assert any("Model 2/2" in t for t in texts)
    assert any("Model kartı analiz ediliyor" in t for t in texts)
    # Both models cached (per-model persistence) + the success flash + clean reset.
    cache = mp.load_profile_cache(profile_cache_file)
    assert _UNI_MODEL_A in cache and _UNI_MODEL_B in cache
    assert any(("cached" in s.value.lower()) or ("önbelleğe alındı" in s.value)
               for s in at.success)
    assert at.session_state.get("eval2_tier2_job") is None
    assert at.session_state.get("eval2_tier2_state") is None


def test_tier2_panel_header_and_footer_attribute_each_model(profile_cache_file: Path):
    """Unified panel (``ab`` mode): each cached card names its model TWICE — the
    expander HEADLINE (``🧠 Tier-2 LLM model-card analysis — <model> (cached)``)
    and the FOOTER (``Target model: <model> · …``) — so neither card can ever be
    mistaken for the other's.
    """
    _seed_tier2_card(profile_cache_file, _UNI_MODEL_A, {"tr": _TIER2_LLM_TR},
                     specialty="coding", specialty_label="Coding", confidence=0.82)
    _seed_tier2_card(profile_cache_file, _UNI_MODEL_B,
                     {"tr": {**_TIER2_LLM_TR, "summary": "İkinci model kartının özeti."}},
                     specialty="turkish", specialty_label="Turkish", confidence=0.61)
    at = _open_run_view(_UNI_MODEL_A, mode=erun.MODE_AB, model_b=_UNI_MODEL_B)
    assert not at.exception
    # The panel headline renders ONCE (unified — not once per column).
    md = [m.value for m in at.markdown]
    assert sum("🧠 Tier-2 LLM model-card analysis" in v for v in md) == 1
    # HEADLINE attribution: one expander per model, each naming its own model.
    labels = [e.label for e in at.expander]
    assert any(f"🧠 Tier-2 LLM model-card analysis — {_UNI_MODEL_A} (cached)" in l for l in labels)
    assert any(f"🧠 Tier-2 LLM model-card analysis — {_UNI_MODEL_B} (cached)" in l for l in labels)
    # FOOTER attribution: "Target model:" + the analysis language/judge per card.
    caps = [c.value for c in at.caption]
    assert any(f"Target model: {_UNI_MODEL_A}" in c and "Analysis language: Türkçe" in c
               for c in caps)
    assert any(f"Target model: {_UNI_MODEL_B}" in c for c in caps)
    # The two cards carry DIFFERENT summaries (not the same card twice).
    assert any("İkinci model kartının özeti." in v for v in md)


def test_tier2_result_row_below_panel_carries_per_model_expanders(profile_cache_file: Path):
    """The ``ab`` layout (2026-12-23 fix): top-to-bottom it is ALWAYS the
    Tier-1 Model A/B cards + merged recs FIRST, the unified Tier-2 panel in the
    MIDDLE (2026-12-22 UX fix — its progress poller blocks the script run, so
    the cards must already be on screen when it renders), and the cached
    Tier-2 expanders LAST in a dedicated 2-column RESULT ROW directly below the
    panel — each result column (walked via ``at.columns``) carries EXACTLY ONE
    Tier-2 expander for its own model: A's card left, B's card right, no
    cross-column duplicates. The Tier-1 columns are stats-only now.
    """
    _seed_tier2_card(profile_cache_file, _UNI_MODEL_A, {"tr": _TIER2_LLM_TR},
                     specialty="coding", specialty_label="Coding", confidence=0.82)
    _seed_tier2_card(profile_cache_file, _UNI_MODEL_B,
                     {"tr": {**_TIER2_LLM_TR, "summary": "İkinci model kartının özeti."}},
                     specialty="turkish", specialty_label="Turkish", confidence=0.61)
    at = _open_run_view(_UNI_MODEL_A, mode=erun.MODE_AB, model_b=_UNI_MODEL_B)
    assert not at.exception

    def _tier2_labels_under(block) -> list[str]:
        out: list[str] = []
        for child in (getattr(block, "children", None) or {}).values():
            if getattr(child, "type", "") == "expander":
                label = str(getattr(child, "label", "") or "")
                if "🧠 Tier-2" in label:
                    out.append(label)
            out.extend(_tier2_labels_under(child))
        return out

    tier2_cols = [labs for labs in (_tier2_labels_under(col) for col in at.columns) if labs]
    assert len(tier2_cols) == 2, "the result row must carry one Tier-2 card per model"
    assert all(len(labs) == 1 for labs in tier2_cols)  # exactly one per column
    assert _UNI_MODEL_A in tier2_cols[0][0] and _UNI_MODEL_B in tier2_cols[1][0]
    # And the panel itself stays OUTSIDE the columns (rendered once, BELOW
    # them — 2026-12-22 UX fix: both Tier-1 column cards precede the single
    # panel headline in the document, so the blocking progress poller can
    # never wipe the model context off screen).
    md = [m.value for m in at.markdown]
    assert sum("🧠 Tier-2 LLM model-card analysis" in v for v in md) == 1
    i_a = next((i for i, v in enumerate(md) if "🅰️ Model A (Baseline)" in v), -1)
    i_b = next((i for i, v in enumerate(md) if "🅱️ Model B (Candidate)" in v), -1)
    i_panel = next((i for i, v in enumerate(md) if v.startswith("#### 🧠 Tier-2")), -1)
    assert min(i_a, i_b, i_panel) >= 0, "card + panel headlines must all render"
    assert i_a < i_panel and i_b < i_panel, "Tier-1 cards must render BEFORE the panel"


# --- Tier-2 merged dataset recommendations (2026-12-23) ---------------------------------------
# Tier-1 has carried the clean combined "📦 Recommended HF datasets — Model Profile
# Tier 1 (merged)" section since the attribution task. The 2026-12-23 addition
# gives Tier-2 the SAME grammar below the cached Tier-2 RESULT expanders:
# "… Model Profile Tier 2 (merged)" in ``ab`` mode, the plain
# "… Model Profile Tier 2" headline in ``single`` — but merged ONLY from the
# profiles whose Tier-2 LLM analysis actually ran (:func:`_tier2_recs_of` on the
# page), so it appears exactly when cached Tier-2 dataset recommendations exist
# for either or both slots. Hermetic like the rest of this suite: SEEDED
# Tier-2 profiles, no HF, no judge, no network.

_T2DS_MODEL_A = "t2ds/model-a"
_T2DS_MODEL_B = "t2ds/model-b"

# Two Tier-2 profiles with a deliberate overlap: ``t2ds/shared/dolly`` is
# recommended by BOTH models, ``t2ds/coder`` only by A and ``t2ds/chat`` only
# by B — the same 1-shared / 2-single-owner shape the Tier-1 tests use.
_T2DS_RECS_A = [
    {"dataset_id": "t2ds/shared/dolly", "label": "Dolly", "reason": "A wants dolly."},
    {"dataset_id": "t2ds/coder", "label": "Coder", "reason": "A wants coder."},
]
_T2DS_RECS_B = [
    {"dataset_id": "t2ds/shared/dolly", "label": "Dolly", "reason": "B wants dolly."},
    {"dataset_id": "t2ds/chat", "label": "Chat", "reason": "B wants chat."},
]


def test_tier2_merged_datasets_section_renders_in_ab_mode(profile_cache_file: Path):
    """``ab`` + cached Tier-2 results for BOTH models -> the merged Tier-2 section
    renders with the exact Tier-1 visual grammar: the
    "Recommended HF datasets — Model Profile Tier 2 (merged)" headline, the
    "Merged from both profiles above" summary caption and the 🟩 Both models /
    🔹 Model A only / 🔹 Model B only rows — alongside both per-model Tier-2
    expanders in the result row.
    """
    _seed_tier2_card(profile_cache_file, _T2DS_MODEL_A, {"tr": _TIER2_LLM_TR},
                     specialty="coding", specialty_label="Coding", confidence=0.82,
                     recommended_datasets=_T2DS_RECS_A)
    _seed_tier2_card(profile_cache_file, _T2DS_MODEL_B,
                     {"tr": {**_TIER2_LLM_TR, "summary": "İkinci model kartının özeti."}},
                     specialty="turkish", specialty_label="Turkish", confidence=0.61,
                     recommended_datasets=_T2DS_RECS_B)
    at = _open_run_view(_T2DS_MODEL_A, mode=erun.MODE_AB, model_b=_T2DS_MODEL_B)
    assert not at.exception
    md = [m.value for m in at.markdown]
    # THE headline: the Tier-2 merged section (the Tier-1 one stays above it).
    assert any("Recommended HF datasets — Model Profile Tier 2 (merged)" in v for v in md)
    assert any("Recommended HF datasets — Model Profile Tier 1 (merged)" in v for v in md)
    caps = [c.value for c in at.caption]
    # Summary caption — exact Tier-1 grammar (1 shared of 3 distinct, 2 single-owner).
    assert any("Merged from both profiles above" in c
               and "recommended by **both**: 1" in c
               and "**either** model only: 2" in c for c in caps)
    # Badge rows: the shared pick -> 🟩 Both models; the A-only / B-only picks
    # stay attributed WITH their rationale.
    assert any("Both models" in c and "`t2ds/shared/dolly`" in c for c in caps)
    assert any("Model A only" in c and "`t2ds/coder`" in c and "A wants coder." in c
               for c in caps)
    assert any("Model B only" in c and "`t2ds/chat`" in c and "B wants chat." in c
               for c in caps)
    # The single-owner rows never claim both.
    assert not any("Both models" in c and "`t2ds/coder`" in c for c in caps)
    # Both per-model Tier-2 expanders still render alongside the new section.
    labels = [e.label for e in at.expander]
    assert any(f"🧠 Tier-2 LLM model-card analysis — {_T2DS_MODEL_A} (cached)" in l
               for l in labels)
    assert any(f"🧠 Tier-2 LLM model-card analysis — {_T2DS_MODEL_B} (cached)" in l
               for l in labels)


def test_tier2_datasets_section_renders_in_single_mode(profile_cache_file: Path):
    """``single`` + a cached Tier-2 result -> the plain "Recommended HF datasets —
    Model Profile Tier 2" headline renders cleanly: NO "(merged)" suffix, no
    bogus "Both models" claim (one profile, no overlap), the dataset IDs with
    their rationale listed as bullets — while the Tier-1 single-mode list keeps
    its own historical look.
    """
    _seed_tier2_card(profile_cache_file, _T2DS_MODEL_A, {"tr": _TIER2_LLM_TR},
                     specialty="coding", specialty_label="Coding", confidence=0.82,
                     recommended_datasets=_T2DS_RECS_A)
    at = _open_run_view(_T2DS_MODEL_A)  # default: single mode
    assert not at.exception
    md = [m.value for m in at.markdown]
    assert any("Recommended HF datasets — Model Profile Tier 2" in v for v in md)
    # Single mode never claims a merged / both-models view.
    assert not any("Model Profile Tier 2 (merged)" in v for v in md)
    assert not any("Model Profile Tier 1 (merged)" in v for v in md)
    caps = [c.value for c in at.caption]
    # The dataset bullets carry id + rationale ...
    assert any("`t2ds/shared/dolly`" in c and "A wants dolly." in c for c in caps)
    assert any("`t2ds/coder`" in c and "A wants coder." in c for c in caps)
    # ... and the Tier-1 single-mode list is untouched above them.
    assert any("Recommended HF datasets (used by the suite selector below)" in c
               for c in caps)
    # The cached Tier-2 card expander renders next to the new section.
    labels = [e.label for e in at.expander]
    assert any(f"🧠 Tier-2 LLM model-card analysis — {_T2DS_MODEL_A} (cached)" in l
               for l in labels)


def test_tier2_merged_datasets_section_position_and_slot_reliability(
    profile_cache_file: Path, monkeypatch: pytest.MonkeyPatch
):
    """Position + reliability contract at the unit level (column-aware recorder).

    (1) ``ab`` mode, BOTH slots cached: the Tier-2 merged heading + its merged
    content render DIRECTLY BELOW the col_res_a/col_res_b result expanders
    (which themselves sit below the panel) — Tier-1 cards -> Tier-1 merged ->
    panel -> result expanders -> Tier-2 merged.
    (2) ONLY Model B cached (Model A stays Tier-1-only): the section STILL
    renders — tagged "🔹 Model B only" — while A's Tier-1-only datasets never
    leak into it (a profile without a cached Tier-2 analysis contributes
    nothing).
    (3) Model A and Model B point to the SAME model: every dataset is owned by
    both slots -> 🟩 Both models rows, zero single-owner rows.
    """
    page = _load_page_module()
    spec_a = {"type": "hf", "value": _T2DS_MODEL_A, "label": _T2DS_MODEL_A}
    spec_b = {"type": "hf", "value": _T2DS_MODEL_B, "label": _T2DS_MODEL_B}

    def _render(rec: _ColumnAwareSt, sa: dict, sb: dict, *, is_ab: bool):
        monkeypatch.setattr(page, "st", rec)
        page._render_profiler_section(sa, sb, is_ab=is_ab)
        return rec

    def _first_idx(events: list, kind: str, needle: str) -> int:
        return next((i for i, (_c, k, t) in enumerate(events)
                     if k == kind and needle in t), -1)

    # --- (1) BOTH slots cached -------------------------------------------------
    _seed_tier2_card(profile_cache_file, _T2DS_MODEL_A, {"tr": _TIER2_LLM_TR},
                     recommended_datasets=_T2DS_RECS_A)
    _seed_tier2_card(profile_cache_file, _T2DS_MODEL_B,
                     {"tr": {**_TIER2_LLM_TR, "summary": "İkinci model kartının özeti."}},
                     recommended_datasets=_T2DS_RECS_B)
    rec = _render(_ColumnAwareSt(), spec_a, spec_b, is_ab=True)
    i_t1 = _first_idx(rec.events, "markdown", "Recommended HF datasets — Model Profile Tier 1 (merged)")
    i_panel = _first_idx(rec.events, "markdown", "#### 🧠 Tier-2 LLM model-card analysis")
    i_exp_a = _first_idx(rec.events, "expander", f"🧠 Tier-2 LLM model-card analysis — {_T2DS_MODEL_A} (cached)")
    i_exp_b = _first_idx(rec.events, "expander", f"🧠 Tier-2 LLM model-card analysis — {_T2DS_MODEL_B} (cached)")
    i_t2 = _first_idx(rec.events, "markdown", "Recommended HF datasets — Model Profile Tier 2 (merged)")
    assert -1 not in (i_t1, i_panel, i_exp_a, i_exp_b, i_t2), \
        f"missing render marker in {rec.events}"
    assert i_t1 < i_panel < i_exp_a and i_panel < i_exp_b, \
        "Tier-1 merged -> panel -> result expanders order broke"
    # THE position contract: the Tier-2 merged section sits BELOW BOTH expanders.
    assert i_exp_a < i_t2 and i_exp_b < i_t2, \
        f"the Tier-2 merged section must render directly below the result expanders: {rec.events}"
    # Its merged content (summary + badges) follows the heading — the Tier-1
    # block above may not be what is being measured here.
    after = [t for (_c, k, t) in rec.events[i_t2:] if k == "caption"]
    assert any("Merged from both profiles above" in t for t in after)
    assert any("Both models" in t and "`t2ds/shared/dolly`" in t for t in after)
    assert any("Model A only" in t and "`t2ds/coder`" in t for t in after)
    assert any("Model B only" in t and "`t2ds/chat`" in t for t in after)

    # --- (2) ONLY Model B cached; Model A stays Tier-1-only ---------------------
    mp.save_profile_cache({}, profile_cache_file)
    _seed_tier1_profiles(profile_cache_file, {
        _T2DS_MODEL_A: {
            "specialty": "coding", "specialty_label": "Coding", "confidence": 0.82,
            "specialty_scores": {"coding": 6.0}, "detected_benchmarks": [],
            "evidence_sources": ["model_id"], "recommended_datasets": _T2DS_RECS_A,
        },
    })
    _seed_tier2_card(profile_cache_file, _T2DS_MODEL_B,
                     {"tr": {**_TIER2_LLM_TR, "summary": "İkinci model kartının özeti."}},
                     recommended_datasets=_T2DS_RECS_B)
    rec2 = _render(_ColumnAwareSt(), spec_a, spec_b, is_ab=True)
    i_exp_a2 = _first_idx(rec2.events, "expander", f"🧠 Tier-2 LLM model-card analysis — {_T2DS_MODEL_A} (cached)")
    i_t22 = _first_idx(rec2.events, "markdown", "Recommended HF datasets — Model Profile Tier 2 (merged)")
    assert i_exp_a2 == -1, "Model A has no Tier-2 analysis -> no card for it"
    assert i_t22 > -1, "the section must render even when ONLY ONE slot was analyzed"
    after2 = [t for (_c, k, t) in rec2.events[i_t22:] if k == "caption"]
    assert any("recommended by **both**: 0" in t for t in after2)  # no overlap without A
    assert any("Model B only" in t and "`t2ds/shared/dolly`" in t for t in after2)
    assert any("Model B only" in t and "`t2ds/chat`" in t for t in after2)
    # A's Tier-1-only datasets NEVER leak into the Tier-2 section ...
    assert not any("Model A only" in t for t in after2)
    assert not any("`t2ds/coder`" in t for t in after2)
    # ... but the Tier-1 merged section above still shows them (unchanged).
    before_t2 = [t for (_c, k, t) in rec2.events[:i_t22] if k == "caption"]
    assert any("Model A only" in t and "`t2ds/coder`" in t for t in before_t2)

    # --- (3) A and B point to the SAME model ------------------------------------
    mp.save_profile_cache({}, profile_cache_file)
    _seed_tier2_card(profile_cache_file, _T2DS_MODEL_A, {"tr": _TIER2_LLM_TR},
                     recommended_datasets=_T2DS_RECS_A)
    rec3 = _render(_ColumnAwareSt(), spec_a, {**spec_b, "value": _T2DS_MODEL_A}, is_ab=True)
    i_t23 = _first_idx(rec3.events, "markdown", "Recommended HF datasets — Model Profile Tier 2 (merged)")
    assert i_t23 > -1, "same-model A/B must still render the merged section"
    after3 = [t for (_c, k, t) in rec3.events[i_t23:] if k == "caption"]
    assert any("recommended by **both**: 2" in t and "**either** model only: 0" in t
               for t in after3)
    assert any("Both models" in t and "`t2ds/shared/dolly`" in t for t in after3)
    assert any("Both models" in t and "`t2ds/coder`" in t for t in after3)
    # Same model in both slots -> EVERY dataset is shared; no single-owner rows.
    assert not any("Model A only" in t or "Model B only" in t for t in after3), \
        f"same-model merge must have zero single-owner rows: {after3}"


def test_tier2_datasets_section_single_mode_dedups_and_gates(profile_cache_file: Path,
                                                             monkeypatch: pytest.MonkeyPatch):
    """Unit-level gate + dedup contract for the section helper itself.

    * a profile WITHOUT a cached Tier-2 analysis never resurrects the section
      (its Tier-1 recs alone keep it away, in BOTH modes);
    * single mode DEDUPLICATES repeated ``dataset_id``s (first rationale wins)
      and renders plain bullets — never a "Both models" badge for one profile.
    """
    page = _load_page_module()
    tier1_only = {"model_id": _T2DS_MODEL_A, "tier": 1, "llm_analysis": None,
                  "recommended_datasets": _T2DS_RECS_A}
    rec_t1 = _ColumnAwareSt()
    monkeypatch.setattr(page, "st", rec_t1)
    page._render_tier2_recs_section(tier1_only, None, is_ab=False)
    page._render_tier2_recs_section(tier1_only, tier1_only, is_ab=True)
    assert not any(k == "markdown" and "Recommended HF datasets — Model Profile Tier 2" in t
                   for _c, k, t in rec_t1.events), \
        "a Tier-1-only profile must never trigger the Tier-2 section"

    dup = {"model_id": _T2DS_MODEL_A, "tier": 2,
           "llm_analysis": {"summary": "x"},
           "recommended_datasets": _T2DS_RECS_A + [dict(_T2DS_RECS_A[0])]}  # dolly twice
    rec_dup = _ColumnAwareSt()
    monkeypatch.setattr(page, "st", rec_dup)
    page._render_tier2_recs_section(dup, None, is_ab=False)
    md = [t for _c, k, t in rec_dup.events if k == "markdown"]
    assert any("Recommended HF datasets — Model Profile Tier 2" in t for t in md)
    caps = [t for _c, k, t in rec_dup.events if k == "caption"]
    assert sum(1 for t in caps if "`t2ds/shared/dolly`" in t) == 1  # deduped
    assert sum(1 for t in caps if "`t2ds/coder`" in t) == 1
    assert any("`t2ds/coder`" in t and "A wants coder." in t for t in caps)
    assert not any("Both models" in t for t in caps), \
        "single mode must never claim a both-models overlap"


def test_tier2_unified_cancel_mid_run_keeps_model_a_skips_model_b(
    profile_cache_file: Path, monkeypatch: pytest.MonkeyPatch
):
    """⏹️ mid-run: Model A (already analyzed) STAYS cached, Model B is SKIPPED.

    The fake judge call for A blocks until the cancel lands (bounded — never
    wedges); the ⏹️ İptal Et button (key ``eval2_tier2_cancel``) is simulated at
    the widget-FUNCTION level (the same spy technique the "List models" cancel
    test uses). Everything the cancel drives — the button label + key, the
    ``stop_event``, the worker's between-model gate and the per-model
    persistence — is the REAL production code path.
    """
    import streamlit as st_real

    calls: list[str] = []
    cancel_labels: list[str] = []
    waited: list[bool] = []

    def fake_analyze(model_id, readme_text, **kw):
        calls.append(str(model_id))
        should_stop = kw.get("should_stop")
        if str(model_id) == _UNI_MODEL_A:
            # Hold A's judge call until the ⏹️ cancel lands (bounded: ~10 s).
            saw_stop = False
            for _ in range(400):
                if should_stop is not None and should_stop():
                    saw_stop = True
                    break
                time.sleep(0.025)
            waited.append(saw_stop)
        return {"model_id": model_id, "tier": 2, "llm_analysis": {"summary": "x"}}

    monkeypatch.setattr(mp, "analyze_and_cache", fake_analyze)
    monkeypatch.setattr(mp, "fetch_readme_text", lambda *a, **k: "# README body")

    # Simulate the user clicking ⏹️: return True for the Tier-2 cancel key
    # (every other button still registers through the real st.button).
    real_button = st_real.button

    def fake_button(label, *args, **kwargs):
        if str(kwargs.get("key", "")) == "eval2_tier2_cancel":
            cancel_labels.append(str(label))
            return True
        return real_button(label, *args, **kwargs)

    monkeypatch.setattr(st_real, "button", fake_button)

    at = _open_run_view(_UNI_MODEL_A, mode=erun.MODE_AB, model_b=_UNI_MODEL_B)
    at.session_state["openai_api_key"] = "sk-test"
    at.session_state["judge_model"] = "smoke-judge"
    at.run()
    btn = next(b for b in at.button if "Analyze Both Models" in (b.label or ""))
    btn.click()
    at.run()  # auto-rerun: poll loop hits the (simulated) ⏹️ -> abort after A
    assert not at.exception
    # The ⏹️ İptal Et button rendered + was "clicked" (TR sidebar default).
    assert cancel_labels and "İptal Et" in cancel_labels[0]
    # Model A's judge call observed the stop predicate flip (convention #2).
    assert waited == [True]
    # Model B was SKIPPED entirely; Model A was persisted (per-model cache).
    assert calls == [_UNI_MODEL_A]
    cache = mp.load_profile_cache(profile_cache_file)
    entry_a = cache.get(_UNI_MODEL_A) or {}
    entry_b = cache.get(_UNI_MODEL_B) or {}
    # Model A carries the Tier-2 card the worker persisted; Model B never
    # reached the judge (the page's own profiler section may have written B's
    # Tier-1 profile — that's fine; the contract is the ABSENCE of any Tier-2
    # signal on B: no tier bump, no llm_analysis).
    assert entry_a.get("tier") == 2 and entry_a.get("llm_analysis"), \
        "Model A's Tier-2 card must be cached"
    assert entry_b.get("tier") != 2 and not entry_b.get("llm_analysis"), \
        "Model B must never be analyzed after the cancel"
    # Clean reset + the localized stopped flash (TR: "1/2 ... önbelleğe alındı").
    assert at.session_state.get("eval2_tier2_job") is None
    assert at.session_state.get("eval2_tier2_state") is None
    assert any("1/2" in s.value for s in at.success)


# --- Tier-1 visibility + local-GGUF Tier-2 parity (2026-12-22 UX fix) --------------------------
# Three contracts pinned here:
#   (a) ``_render_profiler_section`` renders the Tier-1 Model A/B cards BEFORE
#       the unified Tier-2 panel / progress poller even while
#       ``eval2_tier2_state`` is active (the poller blocks the script run —
#       a panel above the columns used to wipe the model context off screen);
#   (b) ``_tier2_targets`` keeps BOTH sources (HF repo id + local ``.gguf`` —
#       the old ``mp.is_hf_repo_id`` filter silently dropped the GGUF candidate)
#       and the trigger label goes plural at 2 targets;
#   (c) ``_tier2_worker`` resolves a model card PER TARGET: the Hub README for
#       an HF repo, the synthetic Tier-1 card for a local GGUF — and a FAILED
#       README fetch degrades to the synthetic card, NEVER to a "fetch failed"
#       note (the old contract; no test may expect that note anymore).


class _StopPolling(Exception):
    """Sentinel — the recording ``render_progress_bar`` raises it to break the
    Tier-2 poll loop after the first recorded tick (no real sleep/rerun)."""


class _NullSlot:
    """Stand-in for the ``st.empty()`` slot handed to ``render_progress_bar``."""

    def markdown(self, *args, **kwargs) -> None:
        pass


class _RecordingColumn:
    """One ``st.columns`` column: a context manager (``with col_a:``) whose
    ``metric`` calls land in the SHARED ordered event list — the page calls
    module-level ``st.*`` inside column blocks (exactly like real Streamlit),
    so a single flat recorder captures the true render order."""

    def __init__(self, events: list):
        self._events = events

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> bool:
        return False

    def metric(self, label, value, **kwargs) -> None:
        self._events.append(("metric", f"{label}={value}"))


class _RecordingSt:
    """Order-recording ``streamlit`` stand-in for the Tier-1-visibility test.

    Every element call appends ``(kind, text)`` to ONE flat list (document
    order); ``session_state`` reuses the minimal ``_FakeSession``. Unknown
    element calls degrade to silent no-ops (convention #8 — the test only pins
    the contract for the calls the section actually makes).
    """

    def __init__(self, events: list, state: dict | None = None):
        self._events = events
        self.session_state = _FakeSession(state or {})

    def markdown(self, body, **kwargs) -> None:
        self._events.append(("markdown", str(body)))

    def caption(self, body, **kwargs) -> None:
        self._events.append(("caption", str(body)))

    def columns(self, spec, **kwargs) -> list:
        n = int(spec) if isinstance(spec, int) else len(spec)
        return [_RecordingColumn(self._events) for _ in range(n)]

    def empty(self, **kwargs) -> _NullSlot:
        return _NullSlot()

    def button(self, label, **kwargs) -> bool:
        self._events.append(("button", str(label)))
        return False  # the ⏹️ cancel is NOT clicked

    def expander(self, label, **kwargs):
        self._events.append(("expander", str(label)))
        return nullcontext()

    def warning(self, msg, **kwargs) -> None:
        self._events.append(("warning", str(msg)))

    def __getattr__(self, name):
        # Defensive fallback: an element call the section has not anticipated
        # degrades to a silent no-op instead of exploding the ordering test.
        def _noop(*args, **kwargs):
            return None
        return _noop


def _hermetic_cached_profile(
    monkeypatch: pytest.MonkeyPatch, cache_file: Path, entries: dict[str, dict]
) -> None:
    """Seed the hermetic profiler cache AND route ``mp.get_cached_profile`` to it.

    Hermeticity shim for the Tier-2 worker tests: ``get_cached_profile``'s
    ``path`` default is bound at DEF time (``PROFILE_CACHE_FILE`` — the REAL
    ``.cache/model_profiles.json``, which really does carry GGUF entries), so
    monkeypatching ``mp.PROFILE_CACHE_FILE`` alone would NOT redirect the
    worker's ``_tier2_profile_for`` cache-first read — it would leak to the
    real cache on disk. Routing the read through the hermetic file keeps the
    test offline + deterministic; ``cache_profile`` inside the worker already
    receives ``mp.PROFILE_CACHE_FILE`` explicitly (call-time attribute read).
    """
    cache = mp.load_profile_cache(cache_file)
    cache.update(entries)
    mp.save_profile_cache(cache, cache_file)
    monkeypatch.setattr(
        mp,
        "get_cached_profile",
        lambda model_id, path=None: mp.load_profile_cache(cache_file).get(str(model_id)),
    )


def test_render_profiler_section_orders_tier1_cards_before_active_tier2_panel(
    profile_cache_file: Path, monkeypatch: pytest.MonkeyPatch
):
    """(a) Tier-1 visibility contract (2026-12-22 UX fix + 2026-12-23 layout
    fix), pinned at the unit level.

    ``_render_profiler_section`` in ``ab`` mode renders the Tier-1 Model A /
    Model B cards + the merged recommendation headline FIRST and the unified
    Tier-2 panel after them — even while ``eval2_tier2_state`` is ACTIVE (the
    panel degrades to the BLOCKING progress poller). A panel ABOVE the cards
    used to wipe both Tier-1 cards off screen for the whole analysis; the
    fixed order is card A -> card B -> merged recs -> panel headline ->
    ⏹️ cancel -> progress bar. Since the 2026-12-23 layout fix the cached
    Tier-2 expanders live BELOW the panel (dedicated result row), so while the
    poller blocks/interrupts the script run they are deliberately NOT rendered
    at all — stale results must not sit above the button that re-produces them.

    The recording fake ``st`` flattens every element call into ONE ordered
    list; the monkeypatched ``render_progress_bar`` records the live tick and
    raises ``_StopPolling`` to break the poll loop after its first bar — no
    real sleeping, rerun or worker thread needed.
    """
    page = _load_page_module()
    # Tier-2 cards for BOTH models are cached -> they WOULD render in the
    # result row below the panel, but the ACTIVE poller interrupts the script
    # run before the result row is reached (no expander events at all).
    _seed_tier2_card(profile_cache_file, _UNI_MODEL_A, {"tr": _TIER2_LLM_TR},
                     specialty="coding", specialty_label="Coding", confidence=0.82)
    _seed_tier2_card(profile_cache_file, _UNI_MODEL_B,
                     {"tr": {**_TIER2_LLM_TR, "summary": "İkinci model kartının özeti."}},
                     specialty="turkish", specialty_label="Turkish", confidence=0.61)

    events: list[tuple[str, str]] = []
    fake_st = _RecordingSt(events, state={
        # The job is LIVE: the panel must degrade to the poller, not the trigger.
        "eval2_tier2_job": {
            "targets": [{"model_id": _UNI_MODEL_A}, {"model_id": _UNI_MODEL_B}],
            "judge_model": "smoke-judge", "judge_label": "cloud judge `smoke-judge`",
            "lang": "tr",
        },
        "eval2_tier2_state": {
            "active": True, "stop_event": threading.Event(), "thread": None,
            "status": f"🧠 Model 1/2 — README alınıyor · {_UNI_MODEL_A}",
            "progress": 0.125, "stage": "fetch", "current_label": _UNI_MODEL_A,
            "done_n": 0, "notes": [], "cancelled": False, "error": "", "exc_type": "",
            "status_final": "", "done": False, "t0": time.monotonic(), "timed_out": False,
        },
    })
    monkeypatch.setattr(page, "st", fake_st)

    bar_ticks: list[tuple[float, str]] = []

    def spy_bar(slot, frac, text):
        bar_ticks.append((float(frac), str(text)))
        raise _StopPolling  # break the poll loop after the FIRST recorded tick

    monkeypatch.setattr(page, "render_progress_bar", spy_bar)

    spec_a = {"type": "hf", "value": _UNI_MODEL_A, "label": _UNI_MODEL_A}
    spec_b = {"type": "hf", "value": _UNI_MODEL_B, "label": _UNI_MODEL_B}
    with pytest.raises(_StopPolling):
        page._render_profiler_section(spec_a, spec_b, is_ab=True)

    def _first_event(kind: str, needle: str) -> int:
        for i, (k, text) in enumerate(events):
            if k == kind and needle in text:
                return i
        return -1

    i_head = _first_event("markdown", "Model Profile — Tier 1")
    i_a = _first_event("markdown", f"🅰️ Model A (Baseline): {_UNI_MODEL_A}")
    i_b = _first_event("markdown", f"🅱️ Model B (Candidate): {_UNI_MODEL_B}")
    i_merged = _first_event("markdown", "Recommended HF datasets")
    i_exp_a = _first_event("expander", f"🧠 Tier-2 LLM model-card analysis — {_UNI_MODEL_A} (cached)")
    i_exp_b = _first_event("expander", f"🧠 Tier-2 LLM model-card analysis — {_UNI_MODEL_B} (cached)")
    i_panel = _first_event("markdown", "#### 🧠 Tier-2 LLM model-card analysis")
    i_cancel = _first_event("button", "İptal Et")
    assert -1 not in (i_head, i_a, i_b, i_merged, i_panel, i_cancel), \
        f"missing render marker in {events}"
    # THE contract: both Tier-1 cards — headings + stat metrics — and the
    # merged recommendation headline render BEFORE the panel/poller elements.
    assert i_head < i_a < i_b < i_merged < i_panel < i_cancel
    # 2026-12-23 layout fix: the cached Tier-2 expanders live BELOW the panel
    # (dedicated result row) — the ACTIVE poller interrupts the script run
    # before they are reached, so NONE of them may render during polling.
    assert i_exp_a == -1 and i_exp_b == -1, \
        f"Tier-2 expanders must NOT render above/inside the active poller: {events}"
    metric_idx = [i for i, (k, _t) in enumerate(events) if k == "metric"]
    assert len(metric_idx) == 6  # 3 stats x 2 columns, all Tier-1 card content
    assert all(i < i_panel for i in metric_idx)
    # The poller rendered the LIVE tick (Model 1/2 + the worker's status copy)
    # and the ⏹️ cancel button was the last element before the bar raised.
    assert bar_ticks and "Model 1/2" in bar_ticks[0][1]
    assert 0.0 <= bar_ticks[0][0] <= 1.0
    assert events[-1][0] == "button"


def test_tier2_targets_hf_a_plus_local_gguf_b_yield_both_targets_and_plural_label():
    """(b) Local-GGUF parity (2026-12-22 UX fix): ``ab`` targets no longer need
    an HF repo id. An HF Model A + local ``.gguf`` Model B yields TWO ordered
    targets (the old ``mp.is_hf_repo_id`` filter silently dropped the GGUF
    candidate, keeping the trigger singular) and the trigger label follows the
    count -> "✨ Analyze Both Models with LLM".
    """
    page = _load_page_module()
    hf_a = "Qwen/Qwen2.5-Coder-7B-Instruct"
    gguf_b = "KTS-Bilge-9B-Sohbet-Q8_0.gguf"  # the exact file the old filter dropped
    # Sanity: the GGUF file name is NOT an HF repo id (the old filter's blind spot).
    assert mp.is_hf_repo_id(hf_a) and not mp.is_hf_repo_id(gguf_b)

    targets = page._tier2_targets(hf_a, gguf_b, is_ab=True)
    assert targets == [{"model_id": hf_a}, {"model_id": gguf_b}]  # A first (benchmark order)
    assert page._tier2_button_label(len(targets)) == "✨ Analyze Both Models with LLM"
    assert page._tier2_button_label(2) == "✨ Analyze Both Models with LLM"

    # Degradations: ``single`` ignores B; a missing half yields at most one
    # target (and the SINGULAR label); nothing resolves -> no targets.
    assert page._tier2_targets(hf_a, gguf_b, is_ab=False) == [{"model_id": hf_a}]
    assert page._tier2_targets("", gguf_b, is_ab=True) == [{"model_id": gguf_b}]
    assert page._tier2_targets("", "", is_ab=True) == []
    assert page._tier2_button_label(1) == "✨ Analyze Model Card with LLM"
    assert page._tier2_button_label(0) == "✨ Analyze Model Card with LLM"


def test_tier2_worker_hf_readme_plus_local_gguf_synthetic_card_caches_both(
    profile_cache_file: Path, monkeypatch: pytest.MonkeyPatch
):
    """(c) Mixed-source worker run: HF Model A contributes its Hub README
    (``fetch_readme_text`` resolves EXACTLY once, for A only) while local GGUF
    Model B — no Hub page — gets the SYNTHETIC Tier-1 card (file-name facts
    ``Quantization: Q8_0`` / ``9B`` + the seeded Tier-1 specialty evidence).
    Both models are analyzed and persisted; zero failure notes.
    """
    page = _load_page_module()
    gguf_b = "KTS-Bilge-9B-Sohbet-Q8_0.gguf"
    # The Tier-1 profile the profiler section already cached for the GGUF file
    # (production ``gguf_info`` shape: header-derived parameter_count/size_gb).
    _hermetic_cached_profile(monkeypatch, profile_cache_file, {gguf_b: {
        "model_id": gguf_b, "generated_at": "2026-12-22T00:00:00", "tier": 1,
        "taxonomy_version": mp.load_taxonomy()["version"],
        "specialty": "turkish", "specialty_label": "Türkçe Sohbet", "confidence": 0.72,
        "specialty_scores": {"turkish": 5.5, "general_chat": 1.2},
        "language_scores": {}, "hf_languages": ["tr", "en"],
        "detected_benchmarks": ["mmlu_tr"], "evidence_sources": ["name", "gguf_header"],
        "recommended_datasets": [{"dataset_id": "odulu/mmlu-tr", "label": "MMLU-TR"}],
        "gguf_info": {"parameter_count": 9_031_693_312, "size_gb": 9.6},
        "llm_analysis": None,
    }})

    fetch_calls: list[str] = []

    def fake_fetch(model_id, hf_token=None, **kw):
        fetch_calls.append(str(model_id))
        return "# README body"

    analyze_calls: list[tuple[str, str]] = []

    def fake_analyze(model_id, readme_text, **kw):
        analyze_calls.append((str(model_id), str(readme_text)))
        return {"model_id": model_id, "tier": 2, "llm_analysis": {"summary": "x"}}

    monkeypatch.setattr(mp, "fetch_readme_text", fake_fetch)
    monkeypatch.setattr(mp, "analyze_and_cache", fake_analyze)

    state: dict = {"active": True, "stop_event": threading.Event(),
                   "status": "", "progress": 0.0, "done_n": 0}
    ctx = {
        "targets": [{"model_id": _UNI_MODEL_A}, {"model_id": gguf_b}],
        "lang": "tr", "client": object(), "model_name": "smoke-judge", "hf_token": None,
    }
    page._tier2_worker(state, ctx)

    # HF Model A: the Hub README resolved exactly once — and ONLY for A.
    assert fetch_calls == [_UNI_MODEL_A]
    assert analyze_calls[0] == (_UNI_MODEL_A, "# README body")
    # Local GGUF Model B: the synthetic Tier-1 card went to the judge instead.
    assert analyze_calls[1][0] == gguf_b
    card = analyze_calls[1][1]
    assert card.startswith(f"# {gguf_b}")
    assert "_No Hugging Face Hub README exists" in card
    assert f"- File name: `{gguf_b}`" in card
    assert "- Quantization: `Q8_0`" in card                 # file-name fact
    assert "- Size hint (from file name): `9B`" in card     # file-name fact
    assert "- Parameters: 9,031,693,312" in card            # gguf_info (Tier-1 cache)
    assert "- File size: 9.6 GB" in card
    assert "- Detected specialty: Türkçe Sohbet (confidence 72%)" in card
    assert "- Specialty scores: `turkish` 5.50" in card
    assert "- HF languages: `tr`, `en`" in card
    assert "- Detected benchmarks: `mmlu_tr`" in card
    assert "- Evidence sources: `name`, `gguf_header`" in card  # backticked, like langs/benchmarks
    assert "- Tier-1 recommended HF datasets: `odulu/mmlu-tr`" in card
    # Clean completion: BOTH analyzed, BOTH persisted, zero failure notes.
    assert state["done"] and state["done_n"] == 2 and state["status_final"] == "completed"
    assert not state["notes"] and not state.get("error") and not state.get("cancelled")
    final_cache = mp.load_profile_cache(profile_cache_file)
    assert _UNI_MODEL_A in final_cache and gguf_b in final_cache
    assert final_cache[_UNI_MODEL_A].get("tier") == 2 and final_cache[gguf_b].get("tier") == 2


def test_tier2_worker_readme_fetch_failure_falls_back_to_synthetic_card(
    profile_cache_file: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    """The OLD "fetch failed" note contract is GONE (2026-12-22 UX fix).

    A Hub model whose README fetch RAISES is no longer degraded to a
    ``"<model>: fetch failed — ..."`` note: the worker logs a soft warning and
    falls back to the synthetic Tier-1 card, analyzing the model anyway (one
    unfetchable source never fails the whole job). No test may expect a
    "fetch failed" note in ``state["notes"]`` anymore.
    """
    page = _load_page_module()
    hf_model = "uni/model-unfetchable"
    _hermetic_cached_profile(monkeypatch, profile_cache_file, {hf_model: {
        "model_id": hf_model, "generated_at": "2026-12-22T00:00:00", "tier": 1,
        "taxonomy_version": mp.load_taxonomy()["version"],
        "specialty": "coding", "specialty_label": "Coding", "confidence": 0.9,
        "specialty_scores": {"coding": 6.0}, "language_scores": {},
        "hf_languages": ["en"], "detected_benchmarks": [], "evidence_sources": ["hf_config"],
        "recommended_datasets": [], "llm_analysis": None,
    }})

    def boom(model_id, hf_token=None, **kw):
        raise ConnectionError("hub unreachable")

    analyze_calls: list[tuple[str, str]] = []

    def fake_analyze(model_id, readme_text, **kw):
        analyze_calls.append((str(model_id), str(readme_text)))
        return {"model_id": model_id, "tier": 2, "llm_analysis": {"summary": "x"}}

    monkeypatch.setattr(mp, "fetch_readme_text", boom)
    monkeypatch.setattr(mp, "analyze_and_cache", fake_analyze)

    state: dict = {"active": True, "stop_event": threading.Event(),
                   "status": "", "progress": 0.0, "done_n": 0}
    ctx = {
        "targets": [{"model_id": hf_model}],
        "lang": "tr", "client": object(), "model_name": "smoke-judge", "hf_token": None,
    }
    with caplog.at_level(logging.WARNING, logger="llm_eval_lab.eval2"):
        page._tier2_worker(state, ctx)

    # The fetch WAS attempted, failed soft, and the SYNTHETIC card went to the judge:
    assert len(analyze_calls) == 1
    assert analyze_calls[0][0] == hf_model
    assert analyze_calls[0][1].startswith(f"# {hf_model}")
    assert "_No Hugging Face Hub README exists" in analyze_calls[0][1]
    assert "- Detected specialty: Coding (confidence 90%)" in analyze_calls[0][1]
    # NO failure note — the old "fetch failed — ConnectionError: ..." contract is gone.
    assert state["notes"] == []
    assert state["done"] and state["done_n"] == 1 and state["status_final"] == "completed"
    assert not state.get("error") and not state.get("cancelled")
    assert hf_model in mp.load_profile_cache(profile_cache_file)
    # The soft-failure still leaves a debuggable trace (logging, not UI notes).
    assert any("README fetch failed" in r.getMessage() for r in caplog.records)


# --- Local-GGUF Hub README (2026-12-23): the GGUF target gets its OWN repo's model card -----------
# Contract (c) above is UPGRADED, not replaced: a local ``.gguf`` target is no longer
# doomed to the synthetic Tier-1 card. ``_tier2_hub_repo_for`` -> ``mp.resolve_hf_repo_for_gguf``
# recovers the file's OFFICIAL repo (GGUF header ``general.repo_url`` first, quant-stripped
# Hub search second), the worker fetches THAT repo's ``README.md`` and sends it to the judge —
# while the analysis is STILL persisted under the canonical FILE-NAME key, because the
# resolved repo id is provenance of the card text, never a cache key of its own.

_HUB_REPO_OF_GGUF = "AlperKTS/KTS-Bilge-9B-Sohbet-GGUF"  # the official repo behind the GGUF file
_HUB_README_MD = (
    "# KTS-Bilge-9B-Sohbet-GGUF\n\n"
    "Türkçe sohbet asistanı — MMLU-TR / Turkish MMLU / GSM8K.\n"
)


def test_tier2_worker_local_gguf_hub_readme_used_but_cached_under_file_name(
    profile_cache_file: Path, monkeypatch: pytest.MonkeyPatch
):
    """Local GGUF + Hub discovery: the REAL repo README reaches the judge, the cache
    key stays the FILE NAME (2026-12-23).

    When ``mp.resolve_hf_repo_for_gguf`` answers ``AlperKTS/KTS-Bilge-9B-Sohbet-GGUF``
    for the target ``KTS-Bilge-9B-Sohbet-Q8_0.gguf``, ``_tier2_worker`` fetches THAT
    repo's ``README.md`` and hands it to ``mp.analyze_and_cache`` verbatim (no
    ``_No Hugging Face Hub README exists`` synthetic card, no file-name facts), yet
    persists the result under ``KTS-Bilge-9B-Sohbet-Q8_0.gguf`` — so the Tier-2
    expander keeps rendering in Model B's column. The resolved repo id must never
    become a cache key (that would orphan the card from the model that produced it).
    """
    page = _load_page_module()
    gguf_b = "KTS-Bilge-9B-Sohbet-Q8_0.gguf"
    _hermetic_cached_profile(monkeypatch, profile_cache_file, {gguf_b: {
        "model_id": gguf_b, "generated_at": "2026-12-23T00:00:00", "tier": 1,
        "taxonomy_version": mp.load_taxonomy()["version"],
        "specialty": "turkish", "specialty_label": "Türkçe Sohbet", "confidence": 0.72,
        "specialty_scores": {"turkish": 5.5}, "language_scores": {}, "hf_languages": ["tr", "en"],
        "detected_benchmarks": [], "evidence_sources": ["name", "gguf_header"],
        "recommended_datasets": [], "llm_analysis": None,
    }})

    resolve_calls: list[str] = []

    def fake_resolve(target, hf_token=None):
        resolve_calls.append(str(target))
        return _HUB_REPO_OF_GGUF

    fetch_calls: list[tuple[str, object]] = []

    def fake_fetch(model_id, hf_token=None, **kw):
        fetch_calls.append((str(model_id), hf_token))
        return _HUB_README_MD

    analyze_calls: list[tuple[str, str]] = []

    def fake_analyze(model_id, readme_text, **kw):
        analyze_calls.append((str(model_id), str(readme_text)))
        return {"model_id": model_id, "tier": 2, "llm_analysis": {"summary": "x"}}

    monkeypatch.setattr(mp, "resolve_hf_repo_for_gguf", fake_resolve)
    monkeypatch.setattr(mp, "fetch_readme_text", fake_fetch)
    # 2026-12-24: the worker now ALSO reads the card repo's metadata to follow a
    # ``base_model`` pointer — stub it hermetically (no base_model declared ->
    # ``merge_base_model_evidence`` is a no-op and the README passes verbatim).
    monkeypatch.setattr(mp, "fetch_hf_metadata", lambda repo_id, hf_token=None: None)
    monkeypatch.setattr(mp, "analyze_and_cache", fake_analyze)

    state: dict = {"active": True, "stop_event": threading.Event(),
                   "status": "", "progress": 0.0, "done_n": 0}
    ctx = {"targets": [{"model_id": gguf_b}], "lang": "tr", "client": object(),
           "model_name": "smoke-judge", "hf_token": "tok-123"}
    page._tier2_worker(state, ctx)

    # (1) Discovery ran EXACTLY once, for the FILE (its on-disk path when one exists,
    #     the bare file name otherwise — either way the same target file).
    assert len(resolve_calls) == 1
    assert Path(resolve_calls[0]).name == gguf_b
    # (2) The judge saw the REAL Hub README of the RESOLVED repo — not the synthetic card.
    assert fetch_calls == [(_HUB_REPO_OF_GGUF, "tok-123")]
    assert analyze_calls == [(gguf_b, _HUB_README_MD)]
    assert "_No Hugging Face Hub README exists" not in analyze_calls[0][1]
    assert "- Quantization: `Q8_0`" not in analyze_calls[0][1]  # synthetic-card marker is gone
    # (3) Clean completion, cached under the FILE NAME — the repo id is never a key.
    assert state["done"] and state["done_n"] == 1 and state["status_final"] == "completed"
    assert not state["notes"] and not state.get("error") and not state.get("cancelled")
    final_cache = mp.load_profile_cache(profile_cache_file)
    assert gguf_b in final_cache and final_cache[gguf_b].get("tier") == 2
    assert _HUB_REPO_OF_GGUF not in final_cache


# --- Local-GGUF Model B full-path cache-key regression (2026-12-22 task) -------------------
# The bug: ``model_selector`` hands a Local GGUF pick to the profiler section as a
# FULL-PATH spec value (``C:\...\models\KTS-Bilge-9B-Sohbet-Q8_0.gguf``), while the
# profile cache is keyed by FILE NAME — the key ``_render_profiler_section`` ->
# ``_profile_spec`` reads back on rerun. If any leg of ``_tier2_targets`` ->
# ``_tier2_worker`` -> ``mp.analyze_and_cache`` -> ``mp.cache_profile`` used the
# raw path (or ``spec_b.label``) as the cache key, Model B's Tier-2 analysis
# landed under a key nothing ever reads — the ``🧠 Tier-2 LLM model-card analysis
# — KTS-Bilge-9B-Sohbet-Q8_0.gguf`` expander never rendered (since the
# 2026-12-23 layout fix it belongs to the dedicated result row BELOW the panel) and
# any worker failure/skip vanished silently (``eval2_tier2_notes`` was written
# but NEVER rendered). The fix canonicalizes every id through
# ``_canonical_model_key`` (file name for local GGUF, untouched for HF ids) and
# renders the notes below the Tier-2 panel. These tests pin the whole chain
# end to end, offline.

_GGUF_B = "KTS-Bilge-9B-Sohbet-Q8_0.gguf"  # the exact file from the issue


class _ColumnAwareSt:
    """Render-recording ``st`` stand-in that attributes each element call to the
    INNERMOST open column (``with col_b:`` blocks).

    The flat ``_RecordingSt`` above cannot tell WHICH column a Tier-2 expander
    landed in — the contract is precisely WHERE the Model B card renders (since
    the 2026-12-23 layout fix: inside the dedicated Tier-2 RESULT ROW directly
    below the panel, never inside the Tier-1 A/B columns), so this recorder
    tags every event with the column id (``None`` = outside any column) and
    keeps the column objects so a test can address the columns directly. Unknown element calls degrade to
    no-ops (convention #8); ``radio`` drives the Tier-2 judge picker to "cloud"
    WITHOUT an API key (the panel exits at the missing-config caption — no
    worker is ever launched by these renders).
    """

    def __init__(self, state: dict | None = None):
        self.events: list[tuple[str | None, str, str]] = []  # (column id, kind, text)
        self.session_state = _FakeSession(state or {})
        self.column_calls: list[list] = []
        self._stack: list[str] = []
        self._counter = 0

    def _new_column(self):
        self._counter += 1
        cid = f"col{self._counter}"
        outer = self

        class _Col:
            def __enter__(self):
                outer._stack.append(cid)
                return self

            def __exit__(self, *exc) -> bool:
                outer._stack.pop()
                return False

            def metric(self, label, value, **kwargs) -> None:
                outer.events.append((cid, "metric", f"{label}={value}"))

        col = _Col()
        col.cid = cid
        return col

    def _rec(self, kind: str, text: str) -> None:
        self.events.append((self._stack[-1] if self._stack else None, kind, str(text)))

    def markdown(self, body, **kwargs) -> None:
        self._rec("markdown", body)

    def caption(self, body, **kwargs) -> None:
        self._rec("caption", body)

    def warning(self, msg, **kwargs) -> None:
        self._rec("warning", msg)

    def columns(self, spec, **kwargs) -> list:
        n = int(spec) if isinstance(spec, int) else len(spec)
        cols = [self._new_column() for _ in range(n)]
        self.column_calls.append(cols)
        return cols

    def button(self, label, **kwargs) -> bool:
        self._rec("button", label)
        return False  # the trigger is NEVER clicked in these renders

    def expander(self, label, **kwargs):
        self._rec("expander", label)
        return nullcontext()

    def radio(self, label, options=None, **kwargs):
        if options and "cloud" in options:
            return "cloud"   # Tier-2 judge source picker
        return "openai"      # cloud provider picker

    def selectbox(self, *args, **kwargs):
        return (kwargs.get("options") or ["x"])[0]

    def text_input(self, *args, **kwargs):
        return ""

    def __getattr__(self, name):
        def _noop(*args, **kwargs):
            return None
        return _noop


def test_canonical_model_key_maps_local_gguf_paths_to_file_names():
    """Pure canonicalization contract (2026-12-22 root-cause fix).

    Local GGUF ids — full Windows path, POSIX path, relative path, bare name —
    canonicalize to the FILE NAME (the cache key ``_render_profiler_section``
    reads); HF repo ids / endpoint names pass through UNCHANGED; junk degrades
    to "" (never raises). ``_profile_target`` resolves the Local-GGUF selector
    spec AND a full ``.gguf`` path pasted into the "Hugging Face ID / Path"
    field to the SAME canonical key, so one file = one cache entry.
    """
    page = _load_page_module()
    win = r"C:\Users\dev\projects\models\KTS-Bilge-9B-Sohbet-Q8_0.gguf"
    posix = "/home/dev/projects/models/KTS-Bilge-9B-Sohbet-Q8_0.gguf"
    assert page._canonical_model_key(win) == _GGUF_B
    assert page._canonical_model_key(posix) == _GGUF_B
    assert page._canonical_model_key(f"models/{_GGUF_B}") == _GGUF_B
    assert page._canonical_model_key(_GGUF_B) == _GGUF_B
    # HF repo ids / endpoint names are NEVER rewritten (no ".gguf" suffix).
    assert page._canonical_model_key("Qwen/Qwen3.5-9B") == "Qwen/Qwen3.5-9B"
    assert page._canonical_model_key("  Qwen/Qwen3.5-9B  ") == "Qwen/Qwen3.5-9B"
    assert page._canonical_model_key("AlperKTS/KTS-Bilge-9B-Sohbet-GGUF") == "AlperKTS/KTS-Bilge-9B-Sohbet-GGUF"
    # Junk degrades safely (convention #8).
    assert page._canonical_model_key("") == ""
    assert page._canonical_model_key(None) == ""
    assert page._canonical_model_key("   ") == ""

    # ``_profile_target``: both selector shapes for the SAME file -> one key.
    assert page._profile_target({"type": "gguf", "value": win, "label": _GGUF_B}) == (_GGUF_B, win)
    assert page._profile_target({"type": "hf", "value": posix, "label": posix}) == (_GGUF_B, posix)
    assert page._profile_target(
        {"type": "hf", "value": "Qwen/Qwen3.5-9B", "label": "Qwen/Qwen3.5-9B"}
    ) == ("Qwen/Qwen3.5-9B", None)
    assert page._profile_target(None) == ("", None)
    assert page._profile_target({"type": "gguf", "value": "", "label": "None"}) == ("", None)


def test_tier2_targets_and_worker_canonicalize_full_path_gguf_b(
    profile_cache_file: Path, monkeypatch: pytest.MonkeyPatch
):
    """Full-path Model B ids canonicalize in BOTH the targets AND the worker.

    ``_tier2_targets`` canonicalizes the resolved id, and the worker
    canonicalizes DEFENSIVELY — a target dict that still carries the full path
    (e.g. a job record built before the fix) must STILL persist the analysis
    under the file-name key the profiler section reads (never under
    ``C:\\...\\X.gguf``). An empty-id target is never skipped silently: it
    produces a visible note.
    """
    page = _load_page_module()
    full_path = r"C:\Users\dev\projects\models\KTS-Bilge-9B-Sohbet-Q8_0.gguf"
    # Targets canonicalize a full-path Model B (A first — benchmark order).
    targets = page._tier2_targets("Qwen/Qwen3.5-9B", full_path, is_ab=True)
    assert targets == [{"model_id": "Qwen/Qwen3.5-9B"}, {"model_id": _GGUF_B}]

    # The worker's own ``cache_profile`` write lands under the FILE NAME even
    # when the target dict carries the raw full path (fake analyze -> the
    # worker persists the returned profile itself).
    _hermetic_cached_profile(monkeypatch, profile_cache_file, {_GGUF_B: {
        "model_id": _GGUF_B, "generated_at": "2026-12-22T00:00:00", "tier": 1,
        "taxonomy_version": mp.load_taxonomy()["version"],
        "specialty": "turkish", "specialty_label": "Türkçe Sohbet", "confidence": 0.72,
        "specialty_scores": {"turkish": 5.5}, "language_scores": {}, "hf_languages": ["tr"],
        "detected_benchmarks": [], "evidence_sources": ["name"],
        "recommended_datasets": [], "llm_analysis": None,
    }})
    monkeypatch.setattr(
        mp, "analyze_and_cache",
        lambda model_id, readme_text, **kw: {"model_id": model_id, "tier": 2, "llm_analysis": {"summary": "x"}},
    )
    state: dict = {"active": True, "stop_event": threading.Event(),
                   "status": "", "progress": 0.0, "done_n": 0}
    ctx = {"targets": [{"model_id": full_path}], "lang": "tr", "client": object(),
           "model_name": "smoke-judge", "hf_token": None}
    page._tier2_worker(state, ctx)
    assert state["done"] and state["done_n"] == 1 and state["status_final"] == "completed"
    final_cache = mp.load_profile_cache(profile_cache_file)
    assert _GGUF_B in final_cache, "full-path target must persist under the canonical file-name key"
    assert full_path not in final_cache, "the raw full path must NEVER become a cache key"

    # An unusable target is NEVER skipped silently — it surfaces as a note.
    state2: dict = {"active": True, "stop_event": threading.Event(),
                    "status": "", "progress": 0.0, "done_n": 0}
    ctx2 = {"targets": [{"model_id": ""}, {"model_id": "   "}], "lang": "tr",
            "client": object(), "model_name": "smoke-judge", "hf_token": None}
    page._tier2_worker(state2, ctx2)
    assert state2["done"] and state2["done_n"] == 0
    assert len(state2["notes"]) == 2 and all("empty model id" in n for n in state2["notes"])


def test_full_path_local_gguf_spec_b_renders_tier2_card_in_result_row_on_rerun(
    profile_cache_file: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """Full-chain regression for the issue: full-path local-GGUF ``spec_b``.

    Simulates the EXACT production shape — ``spec_b`` = ``{"type": "gguf",
    "value": "<full path>/models/KTS-Bilge-9B-Sohbet-Q8_0.gguf",
    "label": "KTS-Bilge-9B-Sohbet-Q8_0.gguf"}`` (the file need not exist on
    disk) — through ``_profile_spec`` -> ``_tier2_targets`` -> ``_tier2_worker``
    -> the REAL ``mp.analyze_and_cache`` (only the judge completion is faked) ->
    ``mp.cache_profile``, then RERUNS ``_render_profiler_section`` and asserts
    the full document order Tier-1 cards -> merged recs -> Tier-2 panel ->
    result row, with Model B's ``🧠 Tier-2 LLM model-card analysis —
    KTS-Bilge-9B-Sohbet-Q8_0.gguf (cached)`` expander inside the RESULT ROW's
    right cell (column-attributed recorder — never inside the Tier-1 columns)
    and no event carrying the full path.
    """
    from core import runner as cr

    page = _load_page_module()
    full_path = str(tmp_path / "models" / _GGUF_B)  # native full path; file may be absent
    spec_a = {"type": "hf", "value": "Qwen/Qwen3.5-9B", "label": "Qwen/Qwen3.5-9B"}
    spec_b = {"type": "gguf", "value": full_path, "label": _GGUF_B}

    # Hermetic Tier-1 seeds: A under the repo id, B under the FILE NAME (the
    # shape the profiler section produced before the Tier-2 run).
    _hermetic_cached_profile(monkeypatch, profile_cache_file, {
        "Qwen/Qwen3.5-9B": {
            "model_id": "Qwen/Qwen3.5-9B", "generated_at": "2026-12-22T00:00:00", "tier": 1,
            "taxonomy_version": mp.load_taxonomy()["version"],
            "specialty": "coding", "specialty_label": "Coding", "confidence": 0.9,
            "specialty_scores": {"coding": 6.0}, "language_scores": {}, "hf_languages": ["en"],
            "detected_benchmarks": ["mmlu"], "evidence_sources": ["name"],
            "recommended_datasets": [], "llm_analysis": None,
        },
        _GGUF_B: {
            "model_id": _GGUF_B, "generated_at": "2026-12-22T00:00:00", "tier": 1,
            "taxonomy_version": mp.load_taxonomy()["version"],
            "specialty": "turkish", "specialty_label": "Türkçe Sohbet", "confidence": 0.72,
            "specialty_scores": {"turkish": 5.5, "general_chat": 1.2}, "language_scores": {},
            "hf_languages": ["tr", "en"], "detected_benchmarks": ["mmlu_tr"],
            "evidence_sources": ["name", "gguf_header"],
            "recommended_datasets": [{"dataset_id": "odulu/mmlu-tr", "label": "MMLU-TR"}],
            "gguf_info": {"parameter_count": 9_031_693_312, "size_gb": 9.6},
            "llm_analysis": None,
        },
    })

    # Fake judge: the REAL ``analyze_and_cache`` runs end to end (normalize +
    # profile_model + cache_profile); only the completion is canned.
    judge_payload = json.dumps({
        "specialty_scores": {"instruction_following": 3, "general_chat": 2},
        "capabilities": ["Talimat uyumu", "Kod üretimi"],
        "recommended_tests": [{"test_type": "ifeval", "why": "Kart talimat uyumunu beyan ediyor."}],
        "summary": "Yerli GGUF Model B kartının özeti.",
    })

    class _Msg:
        content = judge_payload

    class _Choice:
        message = _Msg()

    class _Resp:
        choices = [_Choice()]

    monkeypatch.setattr(
        cr, "_create_completion",
        lambda client, model_name, messages, max_tokens, temperature, stream, should_stop=None: _Resp(),
    )
    monkeypatch.setattr(mp, "fetch_readme_text", lambda model_id, hf_token=None, **kw: "# README body")

    # 1) Resolve BOTH specs exactly the way the profiler section does.
    profile_a, model_id_a = page._profile_spec(spec_a)
    profile_b, model_id_b = page._profile_spec(spec_b)
    assert model_id_a == "Qwen/Qwen3.5-9B"
    assert model_id_b == _GGUF_B, "full-path spec_b must canonicalize to the file-name key"
    assert profile_b is not None

    # 2) Unified trigger -> ONE worker -> both models analyzed + persisted.
    targets = page._tier2_targets(model_id_a, model_id_b, is_ab=True)
    assert [t["model_id"] for t in targets] == ["Qwen/Qwen3.5-9B", _GGUF_B]
    state: dict = {"active": True, "stop_event": threading.Event(),
                   "status": "", "progress": 0.0, "done_n": 0}
    ctx = {"targets": targets, "lang": "tr", "client": object(),
           "model_name": "smoke-judge", "hf_token": None}
    page._tier2_worker(state, ctx)
    assert state["done"] and state["done_n"] == 2 and state["status_final"] == "completed"
    assert not state["notes"]

    # 3) Model B's write landed under the EXACT canonical key the section reads.
    final_cache = mp.load_profile_cache(profile_cache_file)
    assert _GGUF_B in final_cache and full_path not in final_cache
    entry_b = final_cache[_GGUF_B]
    assert entry_b["tier"] == 2
    by_lang = entry_b.get("llm_analyses_by_lang")
    assert isinstance(by_lang, dict) and by_lang.get("tr", {}).get("summary") == "Yerli GGUF Model B kartının özeti."

    # 4) RERUN the section: the cached expanders render in the dedicated Tier-2
    # RESULT ROW directly below the panel — never inside the Tier-1 A/B columns.
    rec = _ColumnAwareSt()
    monkeypatch.setattr(page, "st", rec)
    page._render_profiler_section(spec_a, spec_b, is_ab=True)

    col_a, col_b = rec.column_calls[0]  # the FIRST st.columns(2) is the Tier-1 A/B pair

    def _expanders(cid: str) -> list[str]:
        return [t for c, k, t in rec.events if c == cid and k == "expander"]

    # The Tier-1 columns are stats-only now (2026-12-23 layout fix).
    assert not _expanders(col_a.cid) and not _expanders(col_b.cid), \
        f"Tier-1 columns must NOT carry Tier-2 expanders anymore: {rec.events}"

    # Locate the result row: the columns row whose cells carry the Tier-2 cards
    # (robust against the nested st.columns rows _render_profile_stats creates).
    res_row = next(
        (row for row in rec.column_calls
         if any("🧠 Tier-2" in t for col in row for t in _expanders(col.cid))),
        None,
    )
    assert res_row is not None and res_row is not rec.column_calls[0], \
        f"Tier-2 expanders must render in their own row below the panel: {rec.events}"
    res_a, res_b = res_row
    card_a = "🧠 Tier-2 LLM model-card analysis — Qwen/Qwen3.5-9B (cached)"
    card_b = f"🧠 Tier-2 LLM model-card analysis — {_GGUF_B} (cached)"
    assert any(card_a in t for t in _expanders(res_a.cid)), \
        f"Model A's Tier-2 expander missing from the result row's left cell: {rec.events}"
    assert any(card_b in t for t in _expanders(res_b.cid)), \
        f"Model B's Tier-2 expander missing from the result row's right cell: {rec.events}"

    # THE ordering contract: Tier-1 cards -> merged recs -> panel -> result row.
    def _first_idx(kind: str, needle: str) -> int:
        return next((i for i, (_c, k, t) in enumerate(rec.events)
                     if k == kind and needle in t), -1)

    i_a = _first_idx("markdown", "🅰️ Model A (Baseline)")
    i_b = _first_idx("markdown", "🅱️ Model B (Candidate)")
    i_merged = _first_idx("markdown", "Recommended HF datasets")
    i_panel = _first_idx("markdown", "#### 🧠 Tier-2 LLM model-card analysis")
    i_exp_a = _first_idx("expander", "Qwen/Qwen3.5-9B (cached)")
    i_exp_b = _first_idx("expander", _GGUF_B)
    assert -1 not in (i_a, i_b, i_merged, i_panel, i_exp_a, i_exp_b), \
        f"missing render marker in {rec.events}"
    assert i_a < i_b < i_merged < i_panel < i_exp_a and i_panel < i_exp_b, \
        "document order must be Tier-1 cards -> merged recs -> panel -> results"

    # The card CONTENT (summary/badges/footer) rendered in the result row's B cell.
    res_b_texts = [t for c, _k, t in rec.events if c == res_b.cid]
    assert any("Yerli GGUF Model B kartının özeti." in t for t in res_b_texts)
    assert any(t.startswith("Target model: " + _GGUF_B) for t in res_b_texts)
    # Nothing anywhere carries the full path (the orphaned-key shape) — the
    # expander header, footers and captions all use the canonical file name.
    assert not any(full_path in t for _c, _k, t in rec.events)


def test_tier2_panel_renders_worker_notes_below_and_consumes_them(monkeypatch: pytest.MonkeyPatch):
    """The finalize contract's render side (2026-12-22): worker notes surface.

    ``_finalize_tier2`` parks per-model failure/skip reasons in
    ``eval2_tier2_notes`` and flashes "notes below" — the panel must render one
    localized warning per note BELOW the panel headline and consume the key
    (no duplicates on the next rerun). Blank notes are dropped; the top
    ``eval2_error_msg`` banner keeps its truncated copy.
    """
    page = _load_page_module()
    rec = _ColumnAwareSt(state={"eval2_tier2_notes": [
        f"{_GGUF_B}: JSONDecodeError: bad judge output", "   ", "uni/model-a: no usable analysis result",
    ]})
    monkeypatch.setattr(page, "st", rec)
    page._render_tier2_panel([{"model_id": "Qwen/Qwen3.5-9B"}, {"model_id": _GGUF_B}])

    warnings = [t for _c, k, t in rec.events if k == "warning"]
    assert any("JSONDecodeError" in w for w in warnings)
    assert any("no usable analysis result" in w for w in warnings)
    assert all(w.strip() for w in warnings)  # the blank note was dropped
    assert any("⚠️ Tier-2 analizi" in w for w in warnings)  # TR is the sidebar default
    # BELOW the panel headline ...
    i_head = next(i for i, (_c, k, t) in enumerate(rec.events)
                  if k == "markdown" and "Tier-2 LLM model-card analysis" in t)
    i_warn = next(i for i, (_c, k, _t) in enumerate(rec.events) if k == "warning")
    assert i_head < i_warn
    # ... and consumed once (a second render does not repeat them).
    assert rec.session_state.get("eval2_tier2_notes") is None
    rec.events.clear()
    page._render_tier2_panel([{"model_id": _GGUF_B}])
    assert not any(k == "warning" for _c, k, _t in rec.events)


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


# =====================================================================================
# Phase 2 — probe watchdog & wedged-probe resilience (2026-12-22 audit, tasks 4 & 5)
# =====================================================================================
# ``app.PROBE_WATCHDOG_SEC`` + ``app.probe_timeout_text`` (task 4) and the Arena
# poll loop's watchdog (task 5) guarantee a wedged model-list worker can never
# keep the UI hostage: every probe stamps its start time (``t0``); the pollers
# compare against the budget, set the probe's ``stop_event`` on expiry and
# surface the localized timeout copy through the SAME error channel connection
# failures use. The helpers below drive
# ``pages/1_Arena._probe_local_models_with_feedback`` directly from a minimal
# AppTest driver app (the page's ``main()`` is ``__name__``-guarded, so importing
# it only runs defs) against seeded probe state — fully offline, no model
# execution, no judge calls, no network (``_hermetic_env``).

_VS16 = "\ufe0f"  # Unicode variation selector-16 (emoji presentation form)

# A leading emoji/symbol run (⏱ ⏹ ❌ ℹ 🔍 ⚠ 🔄 ... incl. VS16). Streamlit renders
# st.error/st.info with its own icon and drops a redundant LEADING emoji from
# the body — the 2026-12-21 error-path tests above pinned this convention.
_LEADING_EMOJI_RE = re.compile(
    "^[\U0001f300-\U0001faff\u2100-\u214f\u2300-\u23ff\u25a0-\u25ff"
    # Raw string: `re` interprets the \uXXXX escapes itself (identical pattern),
    # while \s stays a valid regex escape instead of tripping Python's
    # "invalid escape sequence" SyntaxWarning on Python 3.12+.
    r"\u2600-\u27bf\u2b00-\u2bff\ufe0f]+\s*"
)

# Same emoji/symbol character class as the leading-run regex above (minus VS16
# and whitespace): the VS16-toggled form is only meaningful for labels that
# actually contain such a character — plain text maps to exactly itself.
_EMOJI_CHAR_RE = re.compile(
    "[\U0001f300-\U0001faff\u2100-\u214f\u2300-\u23ff\u25a0-\u25ff"
    "\u2600-\u27bf\u2b00-\u2bff]"
)


def _emoji_variants(label: str) -> set[str]:
    """Platform-tolerant match set for a rendered label / element text.

    Returns the label as-is, its VS16-toggled forms ("⏹️" <-> "⏹" — the
    variation selector survives some OS/browser stacks and not others; only
    generated for labels containing emoji/symbol characters, so plain text
    stays plain) and the leading-emoji-stripped form of each (Streamlit strips
    a redundant leading emoji from st.error/st.info bodies). Match with
    ``value in _emoji_variants(expected)`` or
    ``any(v in _emoji_variants(expected) for v in rendered_forms)``.
    """
    s = str(label)
    no_vs16 = s.replace(_VS16, "")
    forms = {s, no_vs16}
    if _EMOJI_CHAR_RE.search(no_vs16):
        forms.add(no_vs16 + _VS16)  # a bare symbol gains its emoji-presentation form
    stripped = {_LEADING_EMOJI_RE.sub("", f) for f in forms}
    return (forms | stripped) - {""}


def _bulk_entry(pfx: str = "wd", **overrides) -> dict:
    """One probe-state entry, shaped EXACTLY like what the Arena picker's
    ``_start_local_models_probe`` writes to ``session_state[f"{pfx}_probe"]``
    (active / stop_event / thread / status / models / error / exc_type /
    status_code / cancelled / done / t0 / timed_out). ``overrides`` patch any
    field; ``stop_event`` is a FRESH ``threading.Event`` per call — session
    state stores objects by reference in-process, so a test can hold the ref
    and observe the watchdog / cancel flipping it.
    """
    state: dict = {
        "active": True,
        "stop_event": threading.Event(),
        "thread": None,
        "status": "",
        "models": None,
        "error": "",
        "exc_type": "",
        "status_code": None,
        "cancelled": False,
        "done": False,
        "t0": time.monotonic(),
        "timed_out": False,
    }
    state.update(overrides)
    return state


def _bulk_state(pfx: str = "wd", *, judge_lang: str | None = None, **probe_overrides) -> dict:
    """Full pre-run session-state seed for a driver-app test: the optional
    ``judge_lang`` + ``{pfx}_probe`` — the exact keys
    ``_probe_local_models_with_feedback`` reads and writes."""
    seed: dict = {}
    if judge_lang is not None:
        seed["judge_lang"] = judge_lang
    seed[f"{pfx}_probe"] = _bulk_entry(pfx, **probe_overrides)
    return seed


def _seed_probe_state(
    at: AppTest, pfx: str = "wd", *, judge_lang: str | None = None, **probe_overrides
) -> dict:
    """Seed a live AppTest's session_state (BEFORE its first run) with a bulk
    probe state; returns the entry dict so the test keeps the Event reference."""
    seed = _bulk_state(pfx, judge_lang=judge_lang, **probe_overrides)
    for key, val in seed.items():
        at.session_state[key] = val
    return seed[f"{pfx}_probe"]


def _wedged_probe(*, age_sec: float | None = None, **extra) -> dict:
    """``_bulk_entry`` / ``_bulk_state`` overrides for a worker wedged PAST the
    watchdog budget: ``done=False`` forever + ``t0`` stamped
    ``PROBE_WATCHDOG_SEC + margin`` seconds in the past — the poller's watchdog
    must expire it on the FIRST poll (no sleep/st.rerun), exactly like an
    unresponsive auto-started server that ignores ``stop_check``."""
    budget = float(_app_module().PROBE_WATCHDOG_SEC)
    age = float(age_sec) if age_sec is not None else budget + 30.0
    kw: dict = {"done": False, "timed_out": False, "t0": time.monotonic() - age}
    kw.update(extra)
    return kw


def _app_module():
    """app.py as a module — ``probe_timeout_text`` + ``PROBE_WATCHDOG_SEC`` live
    there (audit task 4). Lazy: reuses ``sys.modules["app"]`` once any page or
    driver import has loaded it, mirroring ``_arena_helper_module``'s bridge
    cache (the pages all ``from app import ...`` under the same key)."""
    mod = sys.modules.get("app")
    if mod is not None:
        return mod
    import importlib.util

    spec = importlib.util.spec_from_file_location("app", BASE_DIR / "app.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["app"] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception:
        sys.modules.pop("app", None)
        raise
    return mod


@contextmanager
def _hermetic_env(monkeypatch: pytest.MonkeyPatch):
    """Offline guard for the probe-driver tests: HF/transformers OFF + outbound
    socket creation blocked — no test can touch the network even if a code path
    under test regresses into a real call."""
    import socket

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    monkeypatch.setenv("HF_HUB_DISABLE_TELEMETRY", "1")

    def _blocked(*args, **kwargs):
        raise AssertionError("hermetic probe test: outbound network access is blocked")

    monkeypatch.setattr(socket, "create_connection", _blocked)
    yield


_DRIVER_PRELUDE = '''\
# --- Phase-2 probe driver prelude (generated by tests/test_eval_lab_ui.py) ---
import importlib.util
import sys
import threading
import time
from pathlib import Path

import streamlit as st

BASE_DIR = Path({base_dir!r})
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

_ARENA_MOD_KEY = "llm_eval_lab_arena_page"  # must match pages/2_Eval_Lab.py bridge
if _ARENA_MOD_KEY in sys.modules:
    arena_page = sys.modules[_ARENA_MOD_KEY]
else:
    _spec = importlib.util.spec_from_file_location(
        _ARENA_MOD_KEY, BASE_DIR / "pages" / "1_Arena.py"
    )
    assert _spec is not None and _spec.loader is not None
    arena_page = importlib.util.module_from_spec(_spec)
    sys.modules[_ARENA_MOD_KEY] = arena_page
    _spec.loader.exec_module(arena_page)

import app as app_module
'''


def _probe_driver_app(tmp_path: Path, body: str, *, name: str | None = None) -> Path:
    """Write a minimal Streamlit driver app (prelude + body) into ``tmp_path``
    and return its path for ``AppTest.from_file``. The prelude imports the Arena
    page module (``main()`` is ``__name__``-guarded -> only defs run) plus app;
    the body then drives ``_probe_local_models_with_feedback`` directly against
    the seeded session state — no full-page render, no model execution."""
    stem = name or f"probe_driver_{uuid.uuid4().hex[:10]}"
    script = tmp_path / f"{stem}.py"
    script.write_text(
        _DRIVER_PRELUDE.format(base_dir=str(BASE_DIR)) + "\n" + body.rstrip() + "\n",
        encoding="utf-8",
    )
    return script


def _driver_app(tmp_path: Path, body: str, *, name: str | None = None) -> AppTest:
    """``AppTest`` over a fresh driver script (callers seed via ``_seed_probe_state``)."""
    return AppTest.from_file(str(_probe_driver_app(tmp_path, body, name=name)), default_timeout=TIMEOUT)


# --- Unit: the task-4 copy contract + the builder/seed helpers --------------------------

def test_probe_timeout_text_templates_and_runtime_budget():
    """TR/EN templates interpolate the label + the CURRENT watchdog budget
    (``.0f`` seconds); empty labels degrade to "?"; the lang resolution is a
    TR-prefix match with EN fallback (default TR)."""
    app = _app_module()
    b_str = f"{float(app.PROBE_WATCHDOG_SEC):.0f}"

    tr = app.probe_timeout_text("Ollama", lang="tr")
    assert tr.startswith("⏱️ Zaman aşımı — Ollama sunucusundan model listesi")
    assert f"{b_str} saniye içinde" in tr
    assert "yeniden deneyin" in tr

    en = app.probe_timeout_text("Ollama", lang="en")
    assert en.startswith("⏱️ Timeout — could not fetch the model list from Ollama")
    assert f"within {b_str}s" in en
    assert "retry with 🔄" in en

    # An explicit budget wins over the module constant (the poll loop passes the
    # threshold it used, so copy + threshold can never disagree).
    assert "42 saniye içinde" in app.probe_timeout_text("Srv", lang="tr", budget=42.0)
    assert "within 7s" in app.probe_timeout_text("Srv", lang="en", budget=7.4)

    # Degraded inputs: empty label -> "?"; TR-prefix lang match; default TR.
    assert "from ? within" in app.probe_timeout_text("", lang="en")
    assert app.probe_timeout_text("Srv", lang="TR") == app.probe_timeout_text("Srv", lang="tr")
    assert app.probe_timeout_text("Srv", lang="tr-TR").startswith("⏱️ Zaman aşımı")
    assert app.probe_timeout_text("Srv", lang="en-US").startswith("⏱️ Timeout")
    assert app.probe_timeout_text("Srv") == app.probe_timeout_text("Srv", lang="tr")


def test_probe_timeout_text_default_budget_tracks_module_constant(monkeypatch: pytest.MonkeyPatch):
    """The default budget is read at CALL time — a monkeypatched budget and the
    threshold a poll loop used can never disagree."""
    app = _app_module()
    monkeypatch.setattr(app, "PROBE_WATCHDOG_SEC", 17.0)
    assert "within 17s" in app.probe_timeout_text("Srv", lang="en")
    assert "17 saniye içinde" in app.probe_timeout_text("Srv", lang="tr")
    # An explicit budget still wins over the (patched) constant.
    assert "within 99s" in app.probe_timeout_text("Srv", lang="en", budget=99.0)


def test_emoji_variants_helper_covers_variation_selector():
    """The matcher helper is platform-tolerant: VS16 on/off in both directions
    + Streamlit's leading-emoji strip convention (st.error/st.info bodies)."""
    v = _emoji_variants("⏹️ İptal Et")
    assert {"⏹️ İptal Et", "⏹ İptal Et", "İptal Et"} <= v
    assert "⏹️" in _emoji_variants("⏹")  # a bare symbol gains its VS16 form
    assert "Timeout — X" in _emoji_variants("⏱️ Timeout — X")  # stripped form
    assert _emoji_variants("plain") == {"plain"}


def test_bulk_entry_matches_probe_state_contract():
    """The builder reproduces the EXACT session-state shape the Arena picker's
    probe contract uses (task-5 watchdog keys included)."""
    ev = _bulk_entry("eval2_judge")
    assert set(ev) >= {
        "active", "stop_event", "thread", "status", "models", "error",
        "exc_type", "status_code", "cancelled", "done", "t0", "timed_out",
    }
    assert ev["active"] is True and ev["done"] is False
    assert ev["timed_out"] is False and ev["cancelled"] is False
    assert ev["error"] == "" and ev["models"] is None
    assert isinstance(ev["stop_event"], threading.Event) and not ev["stop_event"].is_set()
    assert ev["t0"] <= time.monotonic()
    # Fresh Event per call (two probe entries never share one stop event)...
    assert _bulk_entry()["stop_event"] is not ev["stop_event"]
    # ...and overrides patch any field.
    wedged = _bulk_entry("wd", done=True, error="boom", status_code=401, timed_out=True)
    assert wedged["done"] is True and wedged["error"] == "boom"
    assert wedged["status_code"] == 401 and wedged["timed_out"] is True


def test_bulk_state_nests_entry_under_probe_key():
    """The seed patch nests the entry under ``{pfx}_probe`` (+ optional judge_lang)."""
    seed = _bulk_state("wd", judge_lang="en", models=["m1"])
    assert set(seed) == {"judge_lang", "wd_probe"}
    assert seed["judge_lang"] == "en"
    assert seed["wd_probe"]["models"] == ["m1"]
    assert seed["wd_probe"]["active"] is True
    # judge_lang omitted -> no stray key.
    assert set(_bulk_state("x")) == {"x_probe"}


def test_wedged_probe_is_beyond_watchdog_budget():
    """The wedged fixture stamps ``t0`` PAST the live watchdog budget with a
    never-done worker — the poller must expire it on the first poll."""
    budget = float(_app_module().PROBE_WATCHDOG_SEC)
    w = _wedged_probe()
    assert (time.monotonic() - w["t0"]) > budget
    assert w["done"] is False and w["timed_out"] is False
    # Splatted into _bulk_entry the fixture carries a fresh stop event too.
    full = _bulk_entry("wd", **w)
    assert isinstance(full["stop_event"], threading.Event) and not full["stop_event"].is_set()
    # Custom age + extra field pass-through.
    w2 = _wedged_probe(age_sec=budget + 1.0, status="wedged in a native call")
    assert budget + 0.5 <= (time.monotonic() - w2["t0"]) <= budget + 5.0
    assert w2["status"] == "wedged in a native call"


def test_seed_probe_state_patches_live_session_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """End-to-end seed path: ``_seed_probe_state`` writes the wedged entry into
    the RUNNING app's session_state (objects survive by reference) and the
    driver body observes it verbatim."""
    body = """
_s = st.session_state.get("wd_probe")
assert isinstance(_s, dict), "probe entry missing from session_state"
st.session_state["obs"] = {
    "active": bool(_s.get("active")),
    "done": bool(_s.get("done")),
    "has_event": isinstance(_s.get("stop_event"), threading.Event),
    "past_budget": (time.monotonic() - float(_s.get("t0", 0.0))) > arena_page.PROBE_WATCHDOG_SEC,
    "judge_lang": st.session_state.get("judge_lang"),
}
st.success("seeded")
"""
    at = _driver_app(tmp_path, body, name="seed_check")
    _seed_probe_state(at, "wd", judge_lang="tr", **_wedged_probe())
    with _hermetic_env(monkeypatch):
        at.run()
    assert not at.exception
    assert at.session_state["obs"] == {
        "active": True, "done": False, "has_event": True,
        "past_budget": True, "judge_lang": "tr",
    }
    assert any("seeded" in s.value for s in at.success)


def test_hermetic_env_blocks_outbound_connections(monkeypatch: pytest.MonkeyPatch):
    """The offline guard actually bites: HF/transformers OFF + socket blocked."""
    import socket

    with _hermetic_env(monkeypatch):
        assert os.environ["HF_HUB_OFFLINE"] == "1"
        assert os.environ["TRANSFORMERS_OFFLINE"] == "1"
        with pytest.raises(AssertionError, match="hermetic"):
            socket.create_connection(("example.invalid", 80), timeout=1)


def test_probe_driver_app_harness_renders_body(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Harness smoke: the prelude loads the Arena page module + app inside the
    AppTest runtime and the body runs — before any probe logic is exercised.
    Also pins the no-op contract: with NO active probe, the poller returns
    immediately (``start=False``)."""
    body = """
assert callable(arena_page._probe_local_models_with_feedback)
assert callable(arena_page._start_local_models_probe)
assert app_module.PROBE_WATCHDOG_SEC > 0
assert callable(app_module.probe_timeout_text)
assert float(arena_page.PROBE_WATCHDOG_SEC) == float(app_module.PROBE_WATCHDOG_SEC)
st.session_state["judge_lang"] = "tr"
arena_page._probe_local_models_with_feedback("none", "http://127.0.0.1:9/v1", "Srv", start=False)
assert st.session_state.get("none_probe") is None
st.success("harness-ok")
"""
    at = _driver_app(tmp_path, body, name="harness_check")
    with _hermetic_env(monkeypatch):
        at.run()
    assert not at.exception
    assert any("harness-ok" in s.value for s in at.success)


# --- AppTest: the task-5 Arena poll-loop watchdog ---------------------------------------

_WEDGED_OBS_BODY = """
_state = st.session_state.get("wd_probe")
assert isinstance(_state, dict), "probe entry missing"
_stop = _state["stop_event"]
arena_page._probe_local_models_with_feedback("wd", "http://127.0.0.1:9/v1", "Wedged Server", start=False)
st.session_state["obs"] = {
    "stop_set": bool(_stop.is_set()),
    "timed_out": bool(_state.get("timed_out")),
    "purged": st.session_state.get("wd_probe") is None,
    "models": st.session_state.get("wd_models"),
}
st.success("driver-done")
"""


def test_arena_probe_watchdog_expiry_stops_worker_and_flags_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Task-5 core: a wedged worker (``done=False`` forever) past the budget ->
    the poller sets the probe's ``stop_event``, stamps ``timed_out``, purges the
    probe state and resets the model cache — in ONE run (no sleep/st.rerun)."""
    at = _driver_app(tmp_path, _WEDGED_OBS_BODY, name="wd_flags")
    _seed_probe_state(at, "wd", judge_lang="tr", **_wedged_probe())
    with _hermetic_env(monkeypatch):
        at.run()
    assert not at.exception
    obs = at.session_state["obs"]
    assert obs["stop_set"] is True   # the wedged worker's stop signal fired
    assert obs["timed_out"] is True  # watchdog expiry flag stamped
    assert obs["purged"] is True     # probe state removed from session_state
    assert obs["models"] == []       # model cache reset (no partial list)
    assert any("driver-done" in s.value for s in at.success)


def test_arena_probe_watchdog_expiry_is_bounded_not_infinite(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """The watchdog's whole point: the call RETURNS in bounded wall-clock time
    even though the fake worker never finishes — without it the poll loop would
    st.rerun() until the 180 s budget and the AppTest would time out."""
    body = """
arena_page._probe_local_models_with_feedback("wd", "http://127.0.0.1:9/v1", "Wedged Server", start=False)
st.success("returned")
"""
    t_start = time.monotonic()
    at = _driver_app(tmp_path, body, name="wd_bounded")
    _seed_probe_state(at, "wd", **_wedged_probe())
    with _hermetic_env(monkeypatch):
        at.run()
    elapsed = time.monotonic() - t_start
    assert not at.exception
    assert any("returned" in s.value for s in at.success)
    assert elapsed < 60.0, f"watchdog did not bound the poll loop ({elapsed:.1f}s)"


def test_arena_probe_error_path_surfaces_localized_text(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A finished-but-failed probe (the worker wrote ``error`` + ``exc_type``):
    the SAME localized failure channel as the 2026-12-21 tests — st.error
    (template) + technical caption, models reset, probe purged."""
    body = """
arena_page._probe_local_models_with_feedback("wd", "http://127.0.0.1:9/v1", "Ollama", start=False)
st.session_state["obs"] = {
    "purged": st.session_state.get("wd_probe") is None,
    "models": st.session_state.get("wd_models"),
}
"""
    at = _driver_app(tmp_path, body, name="wd_error")
    _seed_probe_state(
        at, "wd", judge_lang="tr",
        done=True, error="connection refused", exc_type="RuntimeError",
        t0=time.monotonic() - 2.0,
    )
    with _hermetic_env(monkeypatch):
        at.run()
    assert not at.exception
    obs = at.session_state["obs"]
    assert obs["purged"] is True and obs["models"] == []
    arena = _arena_helper_module()
    expected = arena._local_probe_error_text("Ollama", "http://127.0.0.1:9/v1", lang="tr")
    variants = _emoji_variants(expected)
    assert any(e.value in variants for e in at.error)
    assert any("connection refused" in c.value for c in at.caption)  # technical detail kept


def test_arena_probe_cancel_button_stops_worker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """⏹️ Cancel on a LIVE (non-wedged) probe: the stop event reaches the worker,
    which flips ``cancelled`` + ``done`` -> localized cancellation banner +
    clean reset. A FRESH ``t0`` must NOT trip the watchdog (timed_out stays
    False) — the complement of the expiry tests above."""
    import streamlit as st_real

    body = """
_state = st.session_state.get("wd_probe")
assert isinstance(_state, dict), "probe entry missing"

def _fake_worker():
    # Stands in for fetch_openai_models honoring stop_check (convention #2):
    # the cancel click -> RunStopped -> cancelled + done.
    _state["stop_event"].wait(timeout=15)
    _state["cancelled"] = True
    _state["done"] = True

threading.Thread(target=_fake_worker, daemon=True).start()
arena_page._probe_local_models_with_feedback("wd", "http://127.0.0.1:9/v1", "Ollama", start=False)
st.session_state["obs"] = {
    "stop_set": bool(_state["stop_event"].is_set()),
    "timed_out": bool(_state.get("timed_out")),
    "models": st.session_state.get("wd_models"),
}
"""
    # Pre-armed click: the probe's cancel key returns True on every run (the
    # fake_button pattern test_list_models_cancel_button_stops_probe uses).
    clicked: list[str] = []
    real_button = st_real.button

    def fake_button(label, *args, **kwargs):
        if str(kwargs.get("key", "")).endswith("_probe_cancel"):
            clicked.append(str(label))
            return True
        return real_button(label, *args, **kwargs)

    monkeypatch.setattr(st_real, "button", fake_button)
    at = _driver_app(tmp_path, body, name="wd_cancel")
    _seed_probe_state(at, "wd", judge_lang="tr", t0=time.monotonic())  # FRESH t0
    with _hermetic_env(monkeypatch):
        at.run()
    assert not at.exception
    assert clicked and "İptal Et" in clicked[0]  # TR cancel label rendered + clicked
    obs = at.session_state["obs"]
    assert obs["stop_set"] is True
    assert obs["timed_out"] is False  # the watchdog did NOT fire (fresh t0)
    banner = "ℹ️ Model listeleme kullanıcı tarafından iptal edildi."
    assert any(i.value in _emoji_variants(banner) for i in at.info)
    assert obs["models"] == []  # clean reset


def test_arena_probe_happy_path_caches_models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A finished SUCCESSFUL probe: the model list is cached under
    ``{pfx}_models``, no error/info surfaces, the probe state is purged and the
    ✅ progress line renders (the contract the picker reads back)."""
    body = """
arena_page._probe_local_models_with_feedback("wd", "http://127.0.0.1:9/v1", "Ollama", start=False)
st.session_state["obs"] = {
    "purged": st.session_state.get("wd_probe") is None,
    "models": st.session_state.get("wd_models"),
}
"""
    at = _driver_app(tmp_path, body, name="wd_happy")
    _seed_probe_state(
        at, "wd", judge_lang="en", done=True,
        models=["llama3.1:8b", "qwen2.5:7b"], t0=time.monotonic() - 1.0,
    )
    with _hermetic_env(monkeypatch):
        at.run()
    assert not at.exception
    obs = at.session_state["obs"]
    assert obs["models"] == ["llama3.1:8b", "qwen2.5:7b"]
    assert obs["purged"] is True
    assert not at.error and not at.info
    assert any("models found" in m.value for m in at.markdown)  # ✅ EN progress line


def test_arena_rerun_exception_contract():
    """Audit task-2 contract: RerunException derives from BaseException —
    ``except Exception`` NEVER catches it, which is why the synchronous batch
    block catches it explicitly (recording the localized stopped flash) and
    re-raises instead of swallowing control flow as an error."""
    try:
        from streamlit.runtime.scriptrunner_utils.exceptions import RerunException
    except ImportError:  # pragma: no cover — legacy Streamlit module layout
        from streamlit.runtime.scriptrunner.exceptions import RerunException

    assert issubclass(RerunException, BaseException)
    assert not issubclass(RerunException, Exception)

    swallowed = False
    try:
        try:
            raise RerunException("stop")
        except Exception:  # must NOT catch a BaseException-derived signal
            swallowed = True
    except RerunException:
        pass
    assert not swallowed, "except Exception caught a BaseException-derived RerunException"

    # The Arena page imports it defensively (the module moved between releases)
    # and catches it explicitly around the synchronous batch block.
    src = (BASE_DIR / "pages" / "1_Arena.py").read_text(encoding="utf-8")
    assert "except RerunException:" in src
    assert "from streamlit.runtime.scriptrunner_utils.exceptions import RerunException" in src


def test_arena_probe_watchdog_timeout_rendering_tr_en(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Flagship rendering check (task 5): watchdog expiry surfaces
    ``app.probe_timeout_text`` through st.error — TR by default, EN when the
    sidebar ``judge_lang`` is EN — the same single-source copy the unit tests
    pin, rendered through the live Arena poll loop."""
    body = """
arena_page._probe_local_models_with_feedback("wd", "http://127.0.0.1:9/v1", "Wedged Server", start=False)
st.session_state["obs"] = {"purged": st.session_state.get("wd_probe") is None}
"""
    app = _app_module()
    with _hermetic_env(monkeypatch):
        at_tr = _driver_app(tmp_path, body, name="wd_tr")
        _seed_probe_state(at_tr, "wd", judge_lang="tr", **_wedged_probe())
        at_tr.run()
        assert not at_tr.exception
        expected_tr = app.probe_timeout_text("Wedged Server", lang="tr")
        assert any(e.value in _emoji_variants(expected_tr) for e in at_tr.error)
        assert at_tr.session_state["obs"]["purged"] is True

        at_en = _driver_app(tmp_path, body, name="wd_en")
        _seed_probe_state(at_en, "wd", judge_lang="en", **_wedged_probe())
        at_en.run()
        assert not at_en.exception
        expected_en = app.probe_timeout_text("Wedged Server", lang="en")
        assert any(e.value in _emoji_variants(expected_en) for e in at_en.error)
        # No cross-talk: the TR run never renders the EN copy (and vice-versa).
        assert not any(e.value in _emoji_variants(expected_en) for e in at_tr.error)


# --- ScriptRunContext attach (2026-12-23: "missing ScriptRunContext!" console noise) -------------
# The daemon workers (app's API probe, Arena's bulk judge + local-models probe,
# Eval Lab's Tier-2 job) run OFF the script thread, so Streamlit's framework
# internals log "Thread '<name>': missing ScriptRunContext!" from them. The
# shared helper ``_attach_script_run_ctx`` (defined ONCE in app.py, imported by
# both pages) copies the live ScriptRunContext onto the worker right before
# ``start()``. The STRICT rule is unchanged: workers still write ONLY plain
# state dicts + on-disk caches — never ``st.session_state``, never a ``st.*``
# render/widget call (the helper only silences framework noise).


def test_attach_script_run_ctx_attaches_live_ctx_when_present(monkeypatch: pytest.MonkeyPatch):
    """An ACTIVE ScriptRunContext is handed to ``add_script_run_ctx`` as-is.

    The helper imports ``add_script_run_ctx``/``get_script_run_ctx`` from
    ``streamlit.runtime.scriptrunner`` at CALL time, so patching the module
    attributes here drives the ctx-present branch fully offline (no real
    script run, no session, no network).
    """
    import streamlit.runtime.scriptrunner as srs

    page = _load_page_module()
    added: list[tuple] = []
    sentinel = object()  # stand-in for the live ScriptRunContext
    monkeypatch.setattr(srs, "get_script_run_ctx", lambda suppress_warning=False: sentinel)
    monkeypatch.setattr(srs, "add_script_run_ctx", lambda th, ctx: added.append((th, ctx)))

    th = threading.Thread(target=lambda: None)
    page._attach_script_run_ctx(th)

    assert added == [(th, sentinel)]       # the exact thread + ctx were attached
    assert th.ident is None and not th.is_alive()  # the helper NEVER starts it


def test_attach_script_run_ctx_bare_mode_is_a_safe_noop(monkeypatch: pytest.MonkeyPatch):
    """``ctx is None`` (bare mode / plain pytest): silent no-op — never raises.

    This is what keeps bare-mode unit tests green: no ScriptRunContext -> no
    attach, no warning, no exception, and the thread is left unstarted for the
    caller to start itself.
    """
    page = _load_page_module()

    # 1) TRULY bare: no patches at all — the real streamlit helpers run and
    #    ``get_script_run_ctx(suppress_warning=True)`` returns None -> no-op.
    bare_th = threading.Thread(target=lambda: None)
    page._attach_script_run_ctx(bare_th)  # must not raise under bare pytest
    assert bare_th.ident is None

    # 2) Explicit ctx=None contract, instrumented: nothing attached, nothing started.
    import streamlit.runtime.scriptrunner as srs

    added: list[tuple] = []
    monkeypatch.setattr(srs, "get_script_run_ctx", lambda suppress_warning=False: None)
    monkeypatch.setattr(srs, "add_script_run_ctx", lambda th, ctx: added.append((th, ctx)))

    th = threading.Thread(target=lambda: None)
    page._attach_script_run_ctx(th)

    assert added == []           # nothing attached ...
    assert th.ident is None      # ... and the thread was not started


def test_start_tier2_job_attaches_script_run_ctx_before_start(monkeypatch: pytest.MonkeyPatch):
    """``_start_tier2_job`` invokes ``_attach_script_run_ctx(t)`` BEFORE ``t.start()``.

    The spy records the thread WHILE it is still unstarted (``ident is None``);
    after the call the same thread object carries an ident — proof the attach
    ran first and the daemon worker started right after. The worker target is
    stubbed to a no-op so the test stays fully offline (no judge/analysis).
    """
    page = _load_page_module()

    seen: list[tuple] = []

    def _spy(th):
        seen.append((th, th.ident, th.daemon))  # ident must still be None here

    monkeypatch.setattr(page, "_attach_script_run_ctx", _spy)
    monkeypatch.setattr(page, "_tier2_worker", lambda state, ctx: None)

    fake_st = _FakeSt({})
    fake_st.rerun = lambda: None  # st.rerun() closes _start_tier2_job
    monkeypatch.setattr(page, "st", fake_st)

    page._start_tier2_job(
        [{"model_id": "uni/model-a"}],
        {"model": "judge-x", "label": "Judge X", "client": object()},
    )

    assert len(seen) == 1, "one daemon thread -> exactly one attach call"
    th, ident_at_call, daemon_flag = seen[0]
    assert isinstance(th, threading.Thread)
    assert daemon_flag is True    # daemon-worker contract unchanged
    assert ident_at_call is None  # attached BEFORE start() ...
    assert th.ident is not None   # ... and the thread did start


def test_attach_script_run_ctx_is_shared_by_both_pages():
    """Single source of truth: the helper lives ONCE in app.py and BOTH pages
    import the very same function object (no per-page copies to drift)."""
    helper = _app_module()._attach_script_run_ctx
    assert _load_page_module()._attach_script_run_ctx is helper
    assert _arena_helper_module()._attach_script_run_ctx is helper


@pytest.mark.parametrize(
    ("rel_path", "expected_sites"),
    [("app.py", 2), ("pages/1_Arena.py", 2), ("pages/2_Eval_Lab.py", 1)],
)
def test_every_daemon_thread_start_attaches_script_run_ctx(rel_path: str, expected_sites: int):
    """Static guard: EVERY ``th.start()`` in the three UI entrypoints is
    immediately preceded by ``_attach_script_run_ctx(th)`` — app's API probe +
    the background runtime-update check (cold-start task, 2026-12-23: 2 sites),
    Arena's bulk judge + local-models probe (2 sites) and Eval Lab's Tier-2 job
    (1 site). A new bare ``th.start()`` fails this guard."""
    src = (BASE_DIR / rel_path).read_text(encoding="utf-8")
    starts = re.findall(r"\bth\.start\(\)", src)
    attached = re.findall(r"_attach_script_run_ctx\(\s*th\s*\)\s*\n\s*th\.start\(\)", src)
    assert len(starts) == expected_sites, rel_path
    assert len(attached) == expected_sites, rel_path


# --- 2026-12-23 wide-layout + Tier-1 Hub-enrichment regression suite --------------------------------
# Three production changes are pinned here — statically for the CSS/layout
# contract (no browser to measure truncation in a headless suite) and with a
# fake ``st`` for the profiler fast path. Everything stays OFFLINE.
#
#   1. BOTH pages re-assert the main app's page config BEHIND A GUARD, because
#      ``from app import ...`` only imports app.py as a MODULE while Streamlit's
#      multipage router runs each ``pages/*.py`` as its own script — without the
#      re-assertion a direct navigation falls back to Streamlit's CENTERED
#      default layout (the squeeze behind the "Confi..." labels). app.py itself
#      stays the single unguarded owner of the page config.
#   2. The Tier-1 metric row uses ``[2.2, 1.05, 1.05]`` columns plus a scoped
#      ``stMetricLabel`` no-truncation rule.
#   3. ``_profile_spec`` enriches LOCAL GGUF targets through the Hub
#      (``allow_network=True`` + the session token) while repo IDs stay offline,
#      and a card that already carries ``hf_repo`` for the CURRENT taxonomy
#      version is served from the profile cache (one Hub resolution per session,
#      not one per Streamlit rerun).

_LAYOUT_PAGES = ("pages/1_Arena.py", "pages/2_Eval_Lab.py")
_NAV_INJECTION = "st.markdown(_SIDEBAR_NAV_CSS, unsafe_allow_html=True)"


@pytest.mark.parametrize("rel", _LAYOUT_PAGES)
def test_pages_reassert_wide_layout_behind_a_guarded_set_page_config(rel: str):
    """Every page re-asserts ``layout="wide"`` + the expanded sidebar, guarded."""
    src = (BASE_DIR / rel).read_text(encoding="utf-8")
    call = re.search(r"try:\n\s+st\.set_page_config\(", src)
    assert call is not None, f"{rel}: the guarded st.set_page_config(...) block is missing"
    block = src[call.start():call.start() + 700]
    assert 'layout="wide"' in block, f"{rel}: the page must re-assert the wide layout"
    assert 'initial_sidebar_state="expanded"' in block, f"{rel}: the sidebar must open on load"
    # [^\n]* allows the trailing "# pragma: no cover" comment on the except line.
    assert re.search(r"except st\.errors\.StreamlitAPIException:[^\n]*\n\s+pass\n", src), (
        f"{rel}: the page-config call must be guarded by st.errors.StreamlitAPIException "
        "(older Streamlit rejects a second set_page_config in one run)"
    )
    # Ordering: right after the app import that runs app.py's own page config and
    # BEFORE the first-paint nav injection (tests/test_first_paint_css.py guards
    # that injection stays the page's first element).
    assert src.index("from app import (") < call.start() < src.index(_NAV_INJECTION)


def test_app_py_keeps_the_single_canonical_page_config():
    """``app.py`` stays the ONE unguarded owner of the page config (untouched)."""
    src = (BASE_DIR / "app.py").read_text(encoding="utf-8")
    # COUNT THE CALL, not the string: app.py's own comments mention
    # "st.set_page_config(...)" while explaining the first-paint CSS ordering.
    assert len(re.findall(r"^st\.set_page_config\(", src, re.M)) == 1
    assert "except st.errors.StreamlitAPIException" not in src, (
        "app.py IS the entry script: its own set_page_config must stay unguarded"
    )
    assert 'layout="wide"' in src and 'initial_sidebar_state="expanded"' in src


def test_hardware_banner_iframe_grows_for_the_wrapping_cards():
    """The banner iframe carries the extra height the wrapping CSS needs.

    ``.hw-value`` / ``.hw-caption`` wrap instead of ellipsizing (2026-12-23), so
    a long hardware name takes a second line and grows the card — a 142px frame
    would clip it. The theme file and the frame height must stay in sync.
    """
    app_src = (BASE_DIR / "app.py").read_text(encoding="utf-8")
    # 165 (was 160): the 2026-12-23 net-card sparkline row (uncommitted WIP —
    # see the budget comment above the st.iframe call in app.py) grew the frame
    # by 5px; this guard was already failing against that change BEFORE the
    # lazy-import refactor (2026-12-23 cold-start task) and is aligned here so
    # the suite reports true regressions only.
    assert "st.iframe(banner_html, height=165)" in app_src
    assert "st.iframe(banner_html, height=160)" not in app_src
    assert "st.iframe(banner_html, height=142)" not in app_src
    css = (BASE_DIR / "assets" / "style_state_blue_sky_amber.css").read_text(encoding="utf-8")
    for selector in (".hw-value", ".hw-caption"):
        rule = re.search(re.escape(selector) + r"\s*\{(.*?)\}", css, re.S)
        assert rule is not None, f"{selector} rule missing from the theme"
        body = rule.group(1)
        assert "white-space: normal;" in body, f"{selector} must wrap, not stay on one line"
        assert "overflow-wrap: anywhere;" in body, f"{selector} must break long names cleanly"
        assert "text-overflow: ellipsis" not in body, f"{selector} must not truncate names"


def test_profile_metric_label_css_never_truncates_the_numeric_columns():
    """Scoped no-truncation rule for the Tier-1 metric LABELS (2026-12-23).

    The theme keeps metric labels on a single nowrap line, which clipped
    "Confidence" / "Evidence sources" to "Confi..." / "Evide..." inside the two
    narrow numeric columns of the Tier-1 card.
    """
    src = PAGE.read_text(encoding="utf-8")
    rule = re.search(
        r'\[data-testid="stHorizontalBlock"\] \[data-testid="stMetricLabel"\] \{(.*?)\}',
        src, re.S,
    )
    assert rule is not None, "the scoped stMetricLabel override is missing from the page"
    body = rule.group(1)
    for prop in (
        "white-space: normal !important",
        "overflow: visible !important",
        "text-overflow: clip !important",
        "font-size: 0.85rem !important",
    ):
        assert prop in body, f"the stMetricLabel rule must declare {prop!r}"
    # Every selector that touches stMetricLabel stays SCOPED to a columns block —
    # Arena's centered judge scorecards live on another page and keep the theme.
    for line in src.splitlines():
        if "stMetricLabel" in line and not line.strip().startswith("#"):
            assert "stHorizontalBlock" in line, f"unscoped metric-label selector: {line!r}"


class _MetricColumnSt:
    """Fake ``st`` recording the column WEIGHTS and the metric cells drawn.

    The truncation fix is a layout contract (column weights + label CSS) that a
    headless suite cannot measure in pixels, so the weights themselves are the
    observable: ``_render_profile_stats`` must ask for exactly ``[2.2, 1.05, 1.05]``
    and render the three cells in order.
    """

    def __init__(self, state: dict | None = None):
        self.column_specs: list[list] = []
        self.metrics: list[tuple[str, str]] = []
        self.captions: list[str] = []
        self.session_state = _FakeSession(state or {})

    def columns(self, spec, **kwargs) -> list:
        weights = list(spec) if isinstance(spec, (list, tuple)) else [1.0] * int(spec)
        self.column_specs.append(weights)
        outer = self

        class _Col:
            def metric(self, label, value, **kwargs) -> None:
                outer.metrics.append((str(label), str(value)))

        return [_Col() for _ in weights]

    def caption(self, body, **kwargs) -> None:
        self.captions.append(str(body))

    def __getattr__(self, name):  # unanticipated element calls degrade to no-ops
        return lambda *args, **kwargs: None


def test_render_profile_stats_uses_the_wide_numeric_column_weights(monkeypatch):
    """``[2.2, 1.05, 1.05]`` + the three metric cells, in document order."""
    page = _load_page_module()
    rec = _MetricColumnSt()
    monkeypatch.setattr(page, "st", rec)
    page._render_profile_stats({
        "specialty_label": "Instruction Following",
        "confidence": 0.82,
        "specialty_scores": {"instruction_following": 6.0, "coding": 2.0},
        "detected_benchmarks": ["ifeval"],
        "evidence_sources": ["name", "gguf_header", "hf"],
    })
    assert rec.column_specs == [[2.2, 1.05, 1.05]], (
        "the specialty column keeps 2.2x width; the two caption columns get 1.05"
    )
    assert rec.metrics == [
        ("Detected specialty", "Instruction Following"),
        ("Confidence", "82%"),
        ("Evidence sources", "3"),
    ]
    assert any(c.startswith("Specialty scores:") for c in rec.captions)
    assert any(c.startswith("🏁 Detected benchmarks:") for c in rec.captions)


def test_render_profile_stats_degrades_on_a_missing_confidence(monkeypatch):
    """A profile without a numeric confidence still renders all three cells."""
    page = _load_page_module()
    rec = _MetricColumnSt()
    monkeypatch.setattr(page, "st", rec)
    page._render_profile_stats({"specialty": "coding", "evidence_sources": []})
    assert rec.column_specs == [[2.2, 1.05, 1.05]]
    assert rec.metrics == [("Detected specialty", "coding"), ("Confidence", "—"),
                           ("Evidence sources", "0")]


# --- Tier-1 Hub enrichment of LOCAL GGUF targets (2026-12-23) ---------------------------------------

def _spy_profile_model(monkeypatch, result: dict | None = None) -> list[tuple[str, tuple, dict]]:
    """Replace ``mp.profile_model`` with a recorder; returns the ``(id, args, kwargs)`` log."""
    calls: list[tuple[str, tuple, dict]] = []

    def _spy(model_id, *args, **kwargs):
        calls.append((str(model_id), args, kwargs))
        return result if result is not None else {"model_id": str(model_id), "specialty": "turkish"}

    monkeypatch.setattr(mp, "profile_model", _spy)
    return calls


def _seed_enriched_profile(cache_file: Path, model_id: str, *, tax_version: int | None = None) -> dict:
    """Write a Tier-1 card that ALREADY carries its Hub enrichment (``hf_repo``)."""
    entry = {
        "model_id": model_id, "generated_at": "2026-12-23T00:00:00", "tier": 1,
        "taxonomy_version": mp.load_taxonomy()["version"] if tax_version is None else tax_version,
        "specialty": "turkish", "specialty_label": "Türkçe Sohbet", "confidence": 0.72,
        "specialty_scores": {"turkish": 5.5}, "language_scores": {}, "hf_languages": ["tr", "en"],
        "detected_benchmarks": [], "evidence_sources": ["name", "gguf_header", "hf", "readme"],
        "recommended_datasets": [{"dataset_id": "odulu/mmlu-tr", "label": "MMLU-TR"}],
        "gguf_info": {"parameter_count": 9_031_693_312, "size_gb": 9.6},
        "hf_repo": _HUB_REPO_OF_GGUF, "llm_analysis": None,
    }
    mp.save_profile_cache({model_id: entry}, cache_file)
    return entry


def test_is_local_gguf_target_classifies_only_gguf_ids():
    """The GGUF/repo discriminator (separator-agnostic, junk-safe)."""
    page = _load_page_module()
    assert page._is_local_gguf_target("KTS-Bilge-9B-Sohbet-Q8_0.gguf") is True
    assert page._is_local_gguf_target("  models/X.Q4_K_M.GGUF ") is True
    assert page._is_local_gguf_target("Qwen/Qwen2.5-Coder-7B-Instruct") is False
    assert page._is_local_gguf_target("openai/gpt-oss-20b") is False
    assert page._is_local_gguf_target("") is False


def test_cached_hub_enriched_profile_never_raises_on_junk_cache(profile_cache_file: Path):
    """Missing entry / empty id / corrupt cache -> ``None`` (never an exception).

    Convention #8: the fast path may not become a new failure mode — a corrupt
    ``.cache/model_profiles.json`` simply means "no fast path".
    """
    page = _load_page_module()
    assert page._cached_hub_enriched_profile("") is None
    assert page._cached_hub_enriched_profile("no-such/model") is None
    profile_cache_file.write_text("{ this is not json", encoding="utf-8")
    assert page._cached_hub_enriched_profile(_GGUF_B) is None


def test_profile_spec_forwards_hub_enrichment_for_local_gguf(
    monkeypatch: pytest.MonkeyPatch, profile_cache_file: Path
):
    """A LOCAL GGUF target is profiled with ``allow_network=True`` + the token.

    The full-path selector shape canonicalizes to the FILE-NAME cache key, and
    the sidebar HF token is forwarded so gated/private repos enrich too.
    """
    page = _load_page_module()
    calls = _spy_profile_model(monkeypatch)
    monkeypatch.setattr(page, "st", _FakeSt({"hf_token": "tok-123"}))
    full_path = str(Path("C:/models") / _GGUF_B)  # the "Local GGUF (models/)" shape
    profile, model_id = page._profile_spec({"type": "gguf", "value": full_path, "label": _GGUF_B})
    assert model_id == _GGUF_B, "a full path canonicalizes to the FILE-NAME key"
    assert calls == [(_GGUF_B, (), {"gguf_path": full_path, "allow_network": True,
                                    "hf_token": "tok-123"})]
    assert profile == {"model_id": _GGUF_B, "specialty": "turkish"}


def test_profile_spec_keeps_hf_repo_ids_offline(
    monkeypatch: pytest.MonkeyPatch, profile_cache_file: Path
):
    """Repo IDs keep the offline-safe default (``allow_network=False``)."""
    page = _load_page_module()
    calls = _spy_profile_model(monkeypatch)
    monkeypatch.setattr(page, "st", _FakeSt({"hf_token": "tok-123"}))
    page._profile_spec({"type": "hf", "value": "Qwen/Qwen2.5-Coder-7B-Instruct", "label": "Qwen"})
    assert calls == [("Qwen/Qwen2.5-Coder-7B-Instruct", (),
                      {"gguf_path": None, "allow_network": False, "hf_token": "tok-123"})]


def test_profile_spec_empty_spec_profiles_nothing(monkeypatch: pytest.MonkeyPatch,
                                                 profile_cache_file: Path):
    """Junk specs short-circuit before any profiler call (no warning, no I/O)."""
    page = _load_page_module()
    calls = _spy_profile_model(monkeypatch)
    monkeypatch.setattr(page, "st", _FakeSt({}))
    assert page._profile_spec(None) == (None, "")
    assert page._profile_spec({"type": "gguf", "value": "", "label": "None"}) == (None, "")
    assert calls == []


def test_profile_spec_fast_path_serves_a_cached_hub_enriched_profile(
    monkeypatch: pytest.MonkeyPatch, profile_cache_file: Path
):
    """``hf_repo`` + CURRENT taxonomy version -> served from cache, ZERO Hub traffic.

    ``profile_model(allow_network=True)`` deliberately bypasses its own cache
    read, so WITHOUT this fast path every Streamlit rerun would re-resolve the
    GGUF's repo and re-download its README.
    """
    page = _load_page_module()
    entry = _seed_enriched_profile(profile_cache_file, _GGUF_B)

    def _boom(*args, **kwargs):
        raise AssertionError("an already-enriched card must never re-hit the Hub")

    monkeypatch.setattr(mp, "profile_model", _boom)
    monkeypatch.setattr(page, "st", _FakeSt({"hf_token": ""}))
    profile, model_id = page._profile_spec({"type": "gguf", "value": _GGUF_B, "label": _GGUF_B})
    assert model_id == _GGUF_B
    assert profile == entry, "the cached, enriched card is served verbatim"


def test_profile_spec_fast_path_is_invalidated_by_a_taxonomy_bump(
    monkeypatch: pytest.MonkeyPatch, profile_cache_file: Path
):
    """Editing ``assets/model_taxonomy.json`` (version bump) re-profiles the GGUF."""
    page = _load_page_module()
    _seed_enriched_profile(profile_cache_file, _GGUF_B, tax_version=mp.load_taxonomy()["version"] - 1)
    calls = _spy_profile_model(monkeypatch, result={"model_id": _GGUF_B, "specialty": "coding"})
    monkeypatch.setattr(page, "st", _FakeSt({}))
    profile, model_id = page._profile_spec({"type": "gguf", "value": _GGUF_B, "label": _GGUF_B})
    assert len(calls) == 1 and calls[0][0] == _GGUF_B
    assert calls[0][2]["allow_network"] is True, "the re-profile keeps the Hub enrichment"
    assert model_id == _GGUF_B
    assert profile == {"model_id": _GGUF_B, "specialty": "coding"}


def test_profile_spec_fast_path_ignores_cards_without_hub_provenance(
    monkeypatch: pytest.MonkeyPatch, profile_cache_file: Path
):
    """A plain offline card (no ``hf_repo``) is NOT a fast-path hit."""
    page = _load_page_module()
    _seed_tier1_profiles(profile_cache_file, {_GGUF_B: {
        "specialty": "turkish", "specialty_label": "Türkçe Sohbet", "confidence": 0.72,
        "specialty_scores": {"turkish": 5.5}, "detected_benchmarks": [],
        "evidence_sources": ["name"], "recommended_datasets": [],
    }})
    calls = _spy_profile_model(monkeypatch)
    monkeypatch.setattr(page, "st", _FakeSt({"hf_token": ""}))
    page._profile_spec({"type": "gguf", "value": _GGUF_B, "label": _GGUF_B})
    assert len(calls) == 1, "a name-only card must still be enriched through the Hub"
    assert calls[0][2]["allow_network"] is True


def test_run_view_still_renders_after_the_page_config_guard(profile_cache_file: Path):
    """Smoke: the added guarded ``set_page_config`` does not break a live render,
    and the Tier-1 metric row still carries all three labelled cells."""
    _seed_tier1_profiles(profile_cache_file, {_ATTRIB_MODEL_A: _ATTRIB_SPECS[_ATTRIB_MODEL_A]})
    at = _open_run_view(_ATTRIB_MODEL_A)
    assert not at.exception
    assert any("Model Profile" in m.value for m in at.markdown)
    labels = [m.label for m in at.metric]
    assert labels.count("Detected specialty") == 1
    assert labels.count("Confidence") == 1
    assert labels.count("Evidence sources") == 1
    values = [m.value for m in at.metric if m.label == "Confidence"]
    assert values == ["82%"]


# --- Split-GGUF display labels + base_model card fallback (2026-12-24 task) --------------------------
# The multi-part HF Cache pick "[HF Cache] unsloth/Qwen4-35B-A3B-GGUF /
# Qwen4-35B-A3B-UD-Q5_K_XL.gguf (2 parts) (40.23 GB)" must (a) canonicalize to
# the CLEAN shard file name (no "(2 parts)" / size / "[HF Cache]" noise in any
# cache key or path lookup) and (b) reach the Tier-2 judge with the UPSTREAM
# ``base_model`` card merged in, so the analysis summarizes the real model
# instead of the quant repo's llama.cpp usage notes. Fully offline/hermetic.

_QUANT_REPO_2 = "unsloth/Qwen4-35B-A3B-GGUF"
_UPSTREAM_REPO_2 = "Qwen/Qwen4-35B-A3B"
_SPLIT_SHARD_2 = "Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf"
_QUANT_USAGE_MD_2 = (
    "# Qwen4-35B-A3B-GGUF\n\nRun it with llama.cpp:\n\n"
    "    ./llama-cli -m Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf\n"
)
_UPSTREAM_CAP_MD_2 = (
    "# Qwen4-35B-A3B\n\nStrong at coding and math reasoning.\n"
    "Benchmarks: HumanEval 88, MBPP 74, GSM8K 95, MATH 80.\n"
)


def test_canonical_model_key_strips_split_parts_and_hf_cache_labels():
    """``(2 parts)`` / ``(40.23 GB)`` / ``[HF Cache]`` noise never reaches a cache key."""
    page = _load_page_module()
    display = (f"[HF Cache] {_QUANT_REPO_2} / "
               "Qwen4-35B-A3B-UD-Q5_K_XL.gguf (2 parts) (40.23 GB)")
    assert page._canonical_model_key(display) == "Qwen4-35B-A3B-UD-Q5_K_XL.gguf"
    assert page._canonical_model_key(f"{_SPLIT_SHARD_2} (2 parts)") == _SPLIT_SHARD_2
    assert page._canonical_model_key("Qwen4-35B-A3B-UD-Q5_K_XL.gguf (1 part)") == \
        "Qwen4-35B-A3B-UD-Q5_K_XL.gguf"
    # clean ids keep passing through unchanged (regression guard)
    assert page._canonical_model_key("Qwen/Qwen4-35B-A3B") == "Qwen/Qwen4-35B-A3B"
    assert page._canonical_model_key(_GGUF_B) == _GGUF_B


def test_profile_target_cleans_hf_cache_display_string():
    """A display-string spec value resolves to the clean shard name for BOTH key and path."""
    page = _load_page_module()
    display = (f"[HF Cache] {_QUANT_REPO_2} / "
               "Qwen4-35B-A3B-UD-Q5_K_XL.gguf (2 parts) (40.23 GB)")
    model_id, gguf_path = page._profile_target({"type": "gguf", "value": display})
    assert model_id == "Qwen4-35B-A3B-UD-Q5_K_XL.gguf"
    assert gguf_path == "Qwen4-35B-A3B-UD-Q5_K_XL.gguf"  # tail after the last "/", labels gone
    # a REAL full path is untouched (header evidence keeps its directory)
    win = r"C:\Users\dev\models\KTS-Bilge-9B-Sohbet-Q8_0.gguf"
    assert page._profile_target({"type": "gguf", "value": win}) == (_GGUF_B, win)
    # plain HF repo ids pass through
    assert page._profile_target({"type": "hf", "value": "Qwen/Qwen4-35B-A3B"}) == \
        ("Qwen/Qwen4-35B-A3B", None)


def test_tier2_gguf_path_for_resolves_split_shard_first(tmp_path: Path,
                                                        monkeypatch: pytest.MonkeyPatch):
    """Labelled ids strip cleanly; a base-name id falls back to its ``-00001-of-*`` shard."""
    page = _load_page_module()
    monkeypatch.setattr(page, "BASE_DIR", tmp_path)
    models = tmp_path / "models"
    models.mkdir()
    shard = models / _SPLIT_SHARD_2
    shard.write_bytes(b"gguf")

    base_name = "Qwen4-35B-A3B-UD-Q5_K_XL.gguf"
    assert page._tier2_gguf_path_for(f"{base_name} (2 parts)") == str(shard)  # label stripped
    assert page._tier2_gguf_path_for(base_name) == str(shard)                 # shard fallback
    assert page._tier2_gguf_path_for(_SPLIT_SHARD_2) == str(shard)            # models/ hit
    assert page._tier2_gguf_path_for(f"{shard} (2 parts)") == str(shard)      # direct path + label
    assert page._tier2_gguf_path_for("missing.gguf") is None
    assert page._tier2_gguf_path_for("") is None


def test_tier2_worker_quant_gguf_base_model_readme_merged_for_judge(
    profile_cache_file: Path, monkeypatch: pytest.MonkeyPatch
):
    """Tier-2 of a quant-repo GGUF: the UPSTREAM ``base_model`` card is merged into the prompt.

    ``unsloth/Qwen4-35B-A3B-GGUF`` ships llama.cpp usage notes and declares
    ``base_model:quantized:Qwen/Qwen4-35B-A3B`` — the worker must fetch the
    upstream README (memoized helpers) and hand the judge BOTH cards, while the
    analysis stays cached under the clean shard FILE NAME.
    """
    page = _load_page_module()
    monkeypatch.setattr(mp, "resolve_hf_repo_for_gguf", lambda *a, **k: _QUANT_REPO_2)
    monkeypatch.setattr(
        mp, "fetch_readme_text",
        lambda repo_id, hf_token=None: {
            _QUANT_REPO_2: _QUANT_USAGE_MD_2, _UPSTREAM_REPO_2: _UPSTREAM_CAP_MD_2,
        }.get(repo_id),
    )
    meta_calls: list[str] = []

    def fake_meta(repo_id, hf_token=None):
        meta_calls.append(repo_id)
        if repo_id == _QUANT_REPO_2:
            return {"tags": ["gguf", "base_model:quantized:Qwen/Qwen4-35B-A3B"]}
        return None

    monkeypatch.setattr(mp, "fetch_hf_metadata", fake_meta)

    seen: dict[str, str] = {}

    def fake_analyze(model_id, readme_text, **kw):
        seen["model_id"] = str(model_id)
        seen["readme"] = str(readme_text)
        return {"model_id": model_id, "tier": 2, "llm_analysis": {"summary": "x"}}

    monkeypatch.setattr(mp, "analyze_and_cache", fake_analyze)

    state: dict = {"active": True, "stop_event": threading.Event(),
                   "status": "", "progress": 0.0, "done_n": 0}
    ctx = {"targets": [{"model_id": _SPLIT_SHARD_2}], "lang": "tr", "client": object(),
           "model_name": "smoke-judge", "hf_token": "tok-123"}
    page._tier2_worker(state, ctx)

    # (1) The quant repo's metadata was read and it declared the upstream pointer.
    assert _QUANT_REPO_2 in meta_calls
    # (2) The judge saw BOTH cards: usage notes AND the real upstream capabilities.
    assert seen["model_id"] == _SPLIT_SHARD_2
    assert "llama-cli" in seen["readme"]
    assert "GSM8K" in seen["readme"]
    assert _UPSTREAM_REPO_2 in seen["readme"]  # provenance heading names the upstream repo
    # (3) Clean completion, cached under the clean shard file name (never the repos).
    assert state["done"] and state["done_n"] == 1 and state["status_final"] == "completed"
    assert not state["notes"] and not state.get("error")
    final_cache = mp.load_profile_cache(profile_cache_file)
    assert _SPLIT_SHARD_2 in final_cache and final_cache[_SPLIT_SHARD_2].get("tier") == 2
    assert _QUANT_REPO_2 not in final_cache and _UPSTREAM_REPO_2 not in final_cache
