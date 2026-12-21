"""Unit tests for core/eval_runner.py (Eval Lab — Step 4 execution orchestrator).

Coverage map:

* ``single`` mode: full happy path — artifacts (``suite.jsonl``, ``model_a.jsonl``,
  ``nlp.jsonl``, unjudged ``judge.jsonl``), meta.json v2 invariants, no
  ``model_b.jsonl`` anywhere, ``should_stop`` handed to the batch runner.
* ``ab`` mode: Model A -> VRAM cleanup -> Model B ordering, ``model_b.jsonl``,
  ``summary_metrics.ab`` block, B-side NLP columns.
* Synchronized stop semantics (P0#3): mid-run stop, stop right after Model A in
  ``ab`` mode, ``DownloadCancelled`` and runtime errors all delete the partial
  run directory, run VRAM hygiene (``purge_orphan_server_procs`` + ``free_vram``
  + ``unload_local_api_model`` for API locals) and NEVER persist ``meta.json``.
* Error rows: ``error_count``, exclusion from speed means, zero-score NLP rows.
* ``summary_metrics`` accuracy: means, Rule Pass %, ROUGE diff, paired
  bootstrap CI (deterministic seed), ``judge_score_mean``/``judge_score_diff``
  stay ``None`` until Step 5.
* Atomic write ordering: ``meta.json`` is the very last artifact persisted.
* Input validation (fail fast before any run directory is created) and
  ``build_model_meta`` derivation.

Everything is mocked at the ``core.eval_runner`` namespace (runner/VRAM
functions) and sandboxed in ``tmp_path`` — no llama-server, no torch weights,
no network, and the real ``runs/eval`` is never touched.
"""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path

os.environ.setdefault("POLARS_SKIP_CPU_CHECK", "1")

import pytest

import core.eval_runner as ev
from core import eval_runs as er
from core.exceptions import DownloadCancelled


# --- Shared fixtures / helpers -------------------------------------------------

def _suite() -> list[dict]:
    """3-item unified suite: reference-backed QA + rule-validated stress item."""
    return [
        {
            "id": "q1",
            "test_type": "closed_qa",
            "category": "closed",
            "prompt": "What is the capital of France?",
            "reference": "Paris",
            "rule": None,
        },
        {
            "id": "q2",
            "test_type": "open_qa",
            "category": "open",
            "prompt": "Explain boiling point.",
            "reference": "Water boils at 100 degrees Celsius",
            "rule": "max_25_words",
        },
        {
            "id": "q3",
            "test_type": "constraint_stress",
            "category": "constraint",
            "prompt": "Return a JSON object.",
            "reference": "",
            "rule": "valid_json",
        },
    ]


SPEC_A = {"type": "hf", "value": "org/model-a", "label": "org/model-a"}
SPEC_B = {"type": "hf", "value": "org/model-b", "label": "org/model-b"}
SPEC_API = {
    "type": "api",
    "value": "llama3",
    "label": "llama3 (Ollama)",
    "base_url": "http://localhost:11434/v1",
    "api_key": "local",
}


def _row(tid: str, answer: str, *, tokens: int = 10, latency: float = 1.0, tps: float = 10.0, error: str = "") -> dict:
    """One result row in the exact shape produced by ``core.runner`` batch functions."""
    return {
        "id": tid,
        "answer": answer,
        "tokens": tokens,
        "latency_sec": latency,
        "tok_per_sec": tps,
        "error": error,
        "thinking_warning": "",
    }


def _rows_for(suite: list[dict], answer_fn) -> list[dict]:
    return [_row(item["id"], answer_fn(item["id"])) for item in suite]


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


@pytest.fixture
def vr_spy(monkeypatch: pytest.MonkeyPatch) -> dict:
    """Monkeypatch every VRAM/runner side effect; record calls in ``ev_log``."""
    log: dict = {"purge": [], "free_vram": 0, "unload": []}
    monkeypatch.setattr(ev, "purge_orphan_server_procs", lambda tools_dir: log["purge"].append(tools_dir) or 0)
    monkeypatch.setattr(ev, "free_vram", lambda: log.__setitem__("free_vram", log["free_vram"] + 1))
    monkeypatch.setattr(
        ev, "unload_local_api_model", lambda base_url, model, api_key="local": log["unload"].append((base_url, model, api_key))
    )
    return log


# --- single mode (happy path) ----------------------------------------------------

def test_single_mode_completes_with_all_artifacts(tmp_path, monkeypatch):
    suite = _suite()
    calls: list[dict] = []

    def fake_run_hf_batch(**kwargs):
        calls.append(kwargs)
        return _rows_for(suite, lambda tid: {
            "q1": "Paris",
            "q2": "Water boils at 100 degrees Celsius",
            "q3": '{"person": "ada", "city": "lon", "year": 1815}',
        }[tid])

    monkeypatch.setattr(ev, "run_hf_batch", fake_run_hf_batch)
    out = ev.run_evaluation(
        "single", SPEC_A, suite, runs_dir=tmp_path, run_id="run_single", stop_event=threading.Event()
    )

    assert out.status == "completed"
    run_dir = tmp_path / "run_single"
    for name in ("suite.jsonl", "model_a.jsonl", "nlp.jsonl", "judge.jsonl"):
        assert (run_dir / name).exists(), f"missing artifact {name}"
    assert not (run_dir / "model_b.jsonl").exists()

    # Synchronized stop (P0#3): the SAME predicate reached the batch runner.
    assert len(calls) == 1
    should_stop = calls[0]["should_stop"]
    assert callable(should_stop) and should_stop() is False
    assert calls[0]["items"] == suite

    # meta.json v2 invariants for single mode.
    meta = er.load_meta(run_dir)
    assert meta is not None
    assert meta["schema_version"] == 2
    assert meta["mode"] == "single"
    assert meta["model_b"] is None
    assert meta["summary_metrics"]["model_b"] is None
    assert meta["summary_metrics"]["ab"] is None
    assert set(meta["artifacts"]) == {"suite.jsonl", "model_a.jsonl", "nlp.jsonl", "judge.jsonl"}
    assert meta["model_a"]["label"] == "org/model-a"
    assert meta["model_a"]["source_type"] == "hf"
    assert meta["suite"]["num_questions"] == 3
    assert meta["suite"]["test_types"] == ["closed_qa", "constraint_stress", "open_qa"]
    assert meta["judge"]["enabled"] is False

    # End-to-end summary values for this controlled suite (all answers exact).
    s = meta["summary_metrics"]["model_a"]
    assert s["rouge1_mean"] == 1.0
    assert s["em_mean"] == 1.0
    assert s["rule_pass_pct"] == 100.0  # q2 max_25_words + q3 valid_json pass; q1 rule=None excluded
    assert s["error_count"] == 0
    assert s["judge_score_mean"] is None  # Step 5 fills this

    # nlp.jsonl: model_a columns only; constraint_stress/no-reference row is None.
    nlp = {r["id"]: r for r in _read_jsonl(run_dir / "nlp.jsonl")}
    assert nlp["q1"]["model_a_em"] == 1.0
    assert nlp["q3"]["model_a_rouge1"] is None
    assert "model_b_rouge1" not in nlp["q1"]

    # judge.jsonl: pre-filled but UNJUDGED (scores/winner None, rules computed).
    judge = {r["id"]: r for r in _read_jsonl(run_dir / "judge.jsonl")}
    assert judge["q1"]["score_model_a"] is None
    assert judge["q1"]["winner"] is None
    assert judge["q1"]["reason"] == ev.NOT_JUDGED_REASON
    assert judge["q3"]["rule_pass_model_a"] is True  # valid JSON with required keys
    assert "rule_pass_model_b" not in judge["q1"]


def test_progress_cb_fractions_are_monotonic_and_end_at_one(tmp_path, monkeypatch):
    suite = _suite()
    monkeypatch.setattr(ev, "run_hf_batch", lambda **kw: _rows_for(suite, lambda tid: "ans"))
    fractions: list[float] = []
    ev.run_evaluation(
        "single", SPEC_A, suite, runs_dir=tmp_path, run_id="run_prog",
        stop_event=threading.Event(), progress_cb=lambda f, msg: fractions.append(f),
    )
    assert fractions, "progress_cb must be invoked"
    assert fractions == sorted(fractions)
    assert fractions[-1] == 1.0


# --- ab mode (happy path + VRAM cleanup between models) ----------------------------

def test_ab_mode_runs_model_b_after_vram_release(tmp_path, monkeypatch, vr_spy):
    suite = _suite()
    events: list[str] = []

    def fake_run_hf_batch(**kwargs):
        events.append(f"run:{kwargs['model_id_or_path']}")
        mid = str(kwargs["model_id_or_path"]).rsplit("/", 1)[-1]
        return _rows_for(suite, lambda tid: f"{mid} says {tid}")

    monkeypatch.setattr(ev, "run_hf_batch", fake_run_hf_batch)
    monkeypatch.setattr(
        ev, "free_vram", lambda: (events.append("free_vram"), vr_spy.__setitem__("free_vram", vr_spy["free_vram"] + 1))
    )

    out = ev.run_evaluation(
        "ab", SPEC_A, suite, model_b=SPEC_B, runs_dir=tmp_path, run_id="run_ab", stop_event=threading.Event()
    )
    assert out.status == "completed"

    # Model A -> VRAM cleanup -> Model B (Pillar 1 / TASK_SPEC §1).
    assert events == ["run:org/model-a", "free_vram", "run:org/model-b"]

    run_dir = tmp_path / "run_ab"
    assert (run_dir / "model_b.jsonl").exists()
    meta = er.load_meta(run_dir)
    assert meta["mode"] == "ab"
    assert meta["model_b"]["label"] == "org/model-b"
    assert meta["summary_metrics"]["model_b"] is not None
    assert meta["summary_metrics"]["ab"] is not None
    assert meta["summary_metrics"]["ab"]["judge_score_diff"] is None  # Step 5
    assert "model_b.jsonl" in meta["artifacts"]

    nlp = {r["id"]: r for r in _read_jsonl(run_dir / "nlp.jsonl")}
    assert "model_b_rouge1" in nlp["q1"]
    judge = {r["id"]: r for r in _read_jsonl(run_dir / "judge.jsonl")}
    assert "rule_pass_model_b" in judge["q1"]


# --- meta.json is the VERY LAST persisted artifact ----------------------------------

def test_meta_saved_last_after_all_other_artifacts(tmp_path, monkeypatch):
    suite = _suite()
    monkeypatch.setattr(ev, "run_hf_batch", lambda **kw: _rows_for(suite, lambda tid: "ans"))
    seen: dict = {}
    real_save = ev.save_meta

    def spy_save(run_dir, meta):
        run_dir = Path(run_dir)
        seen["exists_at_save"] = {name: (run_dir / name).exists() for name in er.KNOWN_ARTIFACTS}
        seen["meta_before_save"] = (run_dir / "meta.json").exists()
        return real_save(run_dir, meta)

    monkeypatch.setattr(ev, "save_meta", spy_save)
    out = ev.run_evaluation(
        "single", SPEC_A, suite, runs_dir=tmp_path, run_id="run_last", stop_event=threading.Event()
    )
    assert out.status == "completed"
    assert seen["meta_before_save"] is False  # nothing named meta.json existed before the final write
    assert seen["exists_at_save"] == {
        "suite.jsonl": True,
        "model_a.jsonl": True,
        "model_b.jsonl": False,  # single mode
        "nlp.jsonl": True,
        "judge.jsonl": True,
    }


# --- P0#3: synchronized stop semantics ----------------------------------------------

def test_stop_mid_run_single_deletes_partial_run_and_never_writes_meta(tmp_path, monkeypatch, vr_spy):
    suite = _suite()
    stop = threading.Event()

    def fake_run_hf_batch(**kwargs):
        # Simulate a runner honoring should_stop mid-loop: partial rows + stop set.
        stop.set()
        return _rows_for(suite, lambda tid: "ans")[:2]

    monkeypatch.setattr(ev, "run_hf_batch", fake_run_hf_batch)
    out = ev.run_evaluation(
        "single", SPEC_A, suite, runs_dir=tmp_path, run_id="run_stop",
        stop_event=stop, tools_dir=tmp_path / "tools",
    )

    assert out.status == "stopped"
    assert out.meta is None and out.summary_metrics is None
    # Partial run directory is GONE (no partial meta.json, no orphan folder — P0#2 stays clean).
    assert not (tmp_path / "run_stop").exists()
    # VRAM hygiene ran (convention #5).
    assert vr_spy["purge"] == [tmp_path / "tools"]
    assert vr_spy["free_vram"] >= 1


def test_stop_right_after_model_a_skips_model_b_and_cleans_up(tmp_path, monkeypatch, vr_spy):
    suite = _suite()
    stop = threading.Event()
    ran: list[str] = []

    def fake_run_hf_batch(**kwargs):
        ran.append(str(kwargs["model_id_or_path"]))
        stop.set()  # user presses Stop while/just after the last A item
        return _rows_for(suite, lambda tid: "ans")  # full rows, but stop fired

    monkeypatch.setattr(ev, "run_hf_batch", fake_run_hf_batch)
    out = ev.run_evaluation(
        "ab", SPEC_A, suite, model_b=SPEC_B, runs_dir=tmp_path, run_id="run_ab_stop",
        stop_event=stop, tools_dir=tmp_path / "tools",
    )

    assert out.status == "stopped"
    assert ran == ["org/model-a"]  # Model B never started
    assert not (tmp_path / "run_ab_stop").exists()
    assert vr_spy["purge"] == [tmp_path / "tools"]


def test_download_cancelled_cleans_up_and_returns_cancelled(tmp_path, monkeypatch, vr_spy):
    suite = _suite()
    server_bin = tmp_path / "tools" / "llama-server.exe"
    server_bin.parent.mkdir(parents=True)
    server_bin.write_text("", encoding="utf-8")
    download_kwargs: list[dict] = []

    def fake_download(**kwargs):
        download_kwargs.append(kwargs)
        raise DownloadCancelled("GGUF download cancelled by user.")

    monkeypatch.setattr(ev, "ensure_hf_gguf_downloaded", fake_download)
    spec = {
        "type": "hf_gguf",
        "value": "org/repo",
        "hf_gguf_file": "model-Q4_K_M.gguf",
        "label": "model-Q4_K_M.gguf",
    }
    out = ev.run_evaluation(
        "single", spec, suite, runs_dir=tmp_path, run_id="run_dl",
        stop_event=threading.Event(), server_bin=server_bin,
        models_dir=tmp_path / "models", tools_dir=tmp_path / "tools",
    )

    assert out.status == "cancelled"
    assert not (tmp_path / "run_dl").exists()
    # The download layer received the SAME synchronized stop predicate.
    assert len(download_kwargs) == 1
    assert callable(download_kwargs[0]["should_stop"]) and download_kwargs[0]["should_stop"]() is False
    assert vr_spy["purge"] == [tmp_path / "tools"]
    assert vr_spy["free_vram"] >= 1


def test_runtime_error_cleans_up_and_reraises(tmp_path, monkeypatch, vr_spy):
    suite = _suite()

    def fake_run_hf_batch(**kwargs):
        raise RuntimeError("server died")

    monkeypatch.setattr(ev, "run_hf_batch", fake_run_hf_batch)
    with pytest.raises(RuntimeError, match="server died"):
        ev.run_evaluation(
            "single", SPEC_A, suite, runs_dir=tmp_path, run_id="run_err",
            stop_event=threading.Event(), tools_dir=tmp_path / "tools",
        )
    assert not (tmp_path / "run_err").exists()
    assert vr_spy["purge"] == [tmp_path / "tools"]
    assert vr_spy["free_vram"] >= 1


def test_api_spec_is_unloaded_during_cleanup(tmp_path, monkeypatch, vr_spy):
    suite = _suite()
    api_calls: list[dict] = []

    def fake_api_batch(**kwargs):
        api_calls.append(kwargs)
        raise RuntimeError("endpoint unreachable")

    monkeypatch.setattr(ev, "run_openai_compatible_batch", fake_api_batch)
    with pytest.raises(RuntimeError):
        ev.run_evaluation(
            "single", SPEC_API, suite, runs_dir=tmp_path, run_id="run_api",
            stop_event=threading.Event(), tools_dir=tmp_path / "tools",
        )
    # unload_local_api_model ran for the local API spec (convention #5).
    assert vr_spy["unload"] == [("http://localhost:11434/v1", "llama3", "local")]
    assert not (tmp_path / "run_api").exists()
    # Synchronized stop predicate also reached the API runner.
    assert callable(api_calls[0]["should_stop"]) and api_calls[0]["should_stop"]() is False


# --- error rows (P1#9 groundwork) ----------------------------------------------------

def test_error_rows_counted_and_excluded_from_speed_means(tmp_path, monkeypatch, vr_spy):
    suite = _suite()

    def fake_run_hf_batch(**kwargs):
        return [
            _row("q1", "Paris", tokens=100, latency=2.0, tps=50.0),
            _row("q2", "", tokens=0, latency=0.0, tps=0.0, error="HTTP 500 from upstream"),
            _row("q3", "ok", tokens=300, latency=6.0, tps=50.0),
        ]

    monkeypatch.setattr(ev, "run_hf_batch", fake_run_hf_batch)
    out = ev.run_evaluation(
        "single", SPEC_A, suite, runs_dir=tmp_path, run_id="run_errrows", stop_event=threading.Event()
    )
    assert out.status == "completed"  # per-item errors do NOT abort the run

    s = out.summary_metrics["model_a"]
    assert s["error_count"] == 1
    # Means exclude the error row (including it would yield a misleading 33.3 tok/s).
    assert s["tok_per_sec_mean"] == 50.0
    assert s["latency_sec_mean"] == 4.0
    assert s["tokens_mean"] == 200.0
    # Rule Pass %: q2 max_25_words on "" -> True, q3 valid_json on "ok" -> False, q1 rule=None excluded.
    assert s["rule_pass_pct"] == 50.0

    meta = er.load_meta(tmp_path / "run_errrows")
    assert meta["summary_metrics"]["model_a"]["error_count"] == 1

    # The error row's empty answer scores 0.0 on lexical overlap (never hidden).
    nlp = {r["id"]: r for r in _read_jsonl(tmp_path / "run_errrows" / "nlp.jsonl")}
    assert nlp["q2"]["model_a_rouge1"] == 0.0
    assert nlp["q2"]["model_a_em"] == 0.0
    assert s["rouge1_mean"] == 0.5  # (1.0 + 0.0) / 2 over reference-backed rows


# --- summary_metrics accuracy (unit level) ---------------------------------------------

def test_summary_metrics_means_and_rule_pass_pct():
    results_a = [
        _row("q1", "Paris", tokens=10, latency=1.0, tps=10.0),
        _row("q2", "x", tokens=20, latency=3.0, tps=20.0),
        _row("q3", "", tokens=0, latency=0.0, tps=0.0, error="e"),
    ]
    nlp_rows = [
        {"id": "q1", "category": "c", "model_a_rouge1": 1.0, "model_a_rougeL": 0.5, "model_a_em": 1.0},
        {"id": "q2", "category": "c", "model_a_rouge1": 0.5, "model_a_rougeL": 0.25, "model_a_em": 0.0},
        {"id": "q3", "category": "c", "model_a_rouge1": None, "model_a_rougeL": None, "model_a_em": None},
    ]
    judge_rows = [
        {"id": "q1", "rule_pass_model_a": True},
        {"id": "q2", "rule_pass_model_a": False},
        {"id": "q3", "rule_pass_model_a": None},
    ]
    s = ev.compute_summary_metrics("single", results_a, None, nlp_rows, judge_rows)
    m = s["model_a"]
    assert m["rouge1_mean"] == 0.75
    assert m["rougeL_mean"] == 0.375
    assert m["em_mean"] == 0.5
    assert m["rule_pass_pct"] == 50.0  # 1 pass / (1 pass + 1 fail); None excluded
    assert m["tok_per_sec_mean"] == 15.0
    assert m["latency_sec_mean"] == 2.0
    assert m["tokens_mean"] == 15.0
    assert m["judge_score_mean"] is None
    assert m["error_count"] == 1
    assert s["model_b"] is None and s["ab"] is None

    with pytest.raises(ValueError):
        ev.compute_summary_metrics("triple", results_a)


def test_ab_summary_diffs_and_paired_bootstrap_ci():
    results_a = [_row(f"q{i}", "a", tokens=10, latency=1.0, tps=10.0) for i in (1, 2, 3)]
    results_b = [_row(f"q{i}", "b", tokens=12, latency=1.2, tps=11.0) for i in (1, 2, 3)]
    nlp_rows = [
        {"id": "q1", "category": "c", "model_a_rouge1": 0.2, "model_b_rouge1": 0.3},
        {"id": "q2", "category": "c", "model_a_rouge1": 0.4, "model_b_rouge1": 0.5},
        {"id": "q3", "category": "c", "model_a_rouge1": 0.6, "model_b_rouge1": 0.9},
    ]
    judge_rows = [
        {"id": "q1", "rule_pass_model_a": True, "rule_pass_model_b": True},
        {"id": "q2", "rule_pass_model_a": False, "rule_pass_model_b": True},
        {"id": "q3", "rule_pass_model_a": None, "rule_pass_model_b": None},
    ]
    s = ev.compute_summary_metrics("ab", results_a, results_b, nlp_rows, judge_rows)
    ab = s["ab"]
    # a mean = 0.4, b mean = round(1.7/3, 4) = 0.5667 -> diff 0.1667
    assert ab["rouge1_diff"] == pytest.approx(0.1667, abs=1e-4)
    assert ab["rule_pass_diff_pct"] == 50.0  # 100.0 - 50.0
    assert ab["judge_score_diff"] is None  # Step 5
    ci = ab["bootstrap_ci_95"]
    assert isinstance(ci, list) and len(ci) == 2
    assert ci[0] <= ci[1]
    # Deterministic: the fixed seed reproduces the identical interval.
    s2 = ev.compute_summary_metrics("ab", results_a, results_b, nlp_rows, judge_rows)
    assert s2["ab"]["bootstrap_ci_95"] == ci


def test_ab_bootstrap_ci_none_with_fewer_than_two_pairs():
    results = [_row("q1", "a"), _row("q2", "b")]
    nlp_rows = [
        {"id": "q1", "category": "c", "model_a_rouge1": 0.2, "model_b_rouge1": 0.3},
        {"id": "q2", "category": "c", "model_a_rouge1": None, "model_b_rouge1": None},
    ]
    s = ev.compute_summary_metrics("ab", results, list(results), nlp_rows, [])
    assert s["ab"]["bootstrap_ci_95"] is None


# --- metrics helpers (unit level) --------------------------------------------------------

def test_compute_nlp_metrics_v2_single_vs_ab():
    suite = _suite()
    res_a = [
        _row("q1", "Paris"),
        _row("q2", "Water boils at 100 degrees Celsius"),
        _row("q3", ""),
    ]
    single_rows = ev.compute_nlp_metrics_v2(suite, res_a)
    assert "model_b_rouge1" not in single_rows[0]
    assert single_rows[0]["model_a_em"] == 1.0
    assert single_rows[1]["model_a_rouge1"] == 1.0
    assert single_rows[2]["model_a_rouge1"] is None  # constraint_stress skip

    res_b = [_row("q1", "Lyon"), _row("q2", "x"), _row("q3", "")]
    ab_rows = ev.compute_nlp_metrics_v2(suite, res_a, res_b)
    assert ab_rows[0]["model_b_em"] == 0.0
    assert ab_rows[0]["model_b_rouge1"] >= 0.0


def test_compute_nlp_metrics_v2_missing_ids_fail_fast():
    with pytest.raises(ValueError, match="missing from result maps"):
        ev.compute_nlp_metrics_v2(_suite(), [_row("q1", "x")])


def test_build_unjudged_judge_rows_single_omits_b_columns():
    res_a = [
        _row("q1", "Paris"),
        _row("q2", "short answer"),
        _row("q3", '{"person": "a", "city": "b", "year": 1}'),
    ]
    rows = ev.build_unjudged_judge_rows(_suite(), res_a)
    assert rows[0]["score_model_a"] is None
    assert rows[0]["winner"] is None
    assert rows[0]["reason"] == ev.NOT_JUDGED_REASON
    assert rows[0]["judge_total_tokens"] == 0
    assert "rule_pass_model_b" not in rows[0]
    assert rows[1]["rule_pass_model_a"] is True   # max_25_words
    assert rows[2]["rule_pass_model_a"] is True   # valid_json


def test_build_model_meta_derives_fields():
    m = ev.build_model_meta({"type": "gguf", "value": "models/x.gguf", "label": "KTS-Bilge-9B-Sohbet-Q8_0.gguf"})
    assert m["label"] == "KTS-Bilge-9B-Sohbet-Q8_0.gguf"
    assert m["short_name"] == "KTS-Bilge-9B-Sohbet-Q8_0"
    assert m["quant_label"] == "Q8_0"
    assert m["source_type"] == "local"
    assert m["family_key"] is None and m["param_count_b"] is None and m["profile"] == {}

    api = ev.build_model_meta({"type": "api", "value": "gpt-x", "label": "gpt-x (Cloud)", "base_url": "http://x"})
    assert api["source_type"] == "api"


def test_caller_supplied_model_meta_wins_over_derivation(tmp_path, monkeypatch):
    suite = _suite()
    monkeypatch.setattr(ev, "run_hf_batch", lambda **kw: _rows_for(suite, lambda tid: "ans"))
    rich = {
        "label": "Rich/Label",
        "short_name": "Rich",
        "family_key": "rich",
        "quant_label": "BF16",
        "param_count_b": 7.0,
        "source_type": "hf",
        "profile": {"specialty": "coding"},
    }
    out = ev.run_evaluation(
        "single", SPEC_A, suite, runs_dir=tmp_path, run_id="run_meta",
        stop_event=threading.Event(), model_a_meta=rich,
    )
    assert out.status == "completed"
    meta = er.load_meta(tmp_path / "run_meta")
    assert meta["model_a"] == rich  # Step 2 profiler output is preserved verbatim


# --- validation (fail fast, before ANY run directory is created) ---------------------------

def test_validation_ab_requires_model_b(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "run_hf_batch", lambda **kw: pytest.fail("runner must not run"))
    with pytest.raises(ValueError, match="requires model_b"):
        ev.run_evaluation("ab", SPEC_A, _suite(), runs_dir=tmp_path, stop_event=threading.Event())
    assert list(tmp_path.iterdir()) == []


def test_validation_single_rejects_model_b(tmp_path):
    with pytest.raises(ValueError, match="does not accept model_b"):
        ev.run_evaluation("single", SPEC_A, _suite(), model_b=SPEC_B, runs_dir=tmp_path, stop_event=threading.Event())
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "suite,match",
    [
        ([], "non-empty"),
        ([{"id": "q1", "prompt": ""}], "prompt"),
        ([{"id": "q1", "prompt": "p"}, {"id": "q1", "prompt": "p2"}], "duplicate"),
        ([{"prompt": "p"}], "id"),
    ],
)
def test_validation_suite_problems(tmp_path, suite, match):
    with pytest.raises(ValueError, match=match):
        ev.run_evaluation("single", SPEC_A, suite, runs_dir=tmp_path, stop_event=threading.Event())
    assert list(tmp_path.iterdir()) == []


def test_validation_invalid_mode_and_spec(tmp_path):
    with pytest.raises(ValueError, match="mode must be"):
        ev.run_evaluation("triple", SPEC_A, _suite(), runs_dir=tmp_path, stop_event=threading.Event())
    with pytest.raises(ValueError, match="type"):
        ev.run_evaluation("single", {"type": "magic", "value": "x"}, _suite(), runs_dir=tmp_path, stop_event=threading.Event())
    with pytest.raises(ValueError, match="hf_gguf_file"):
        ev.run_evaluation(
            "single", {"type": "hf_gguf", "value": "org/repo", "label": "r"}, _suite(),
            runs_dir=tmp_path, stop_event=threading.Event(),
        )
    with pytest.raises(ValueError, match="base_url"):
        ev.run_evaluation(
            "single", {"type": "api", "value": "m", "label": "m"}, _suite(),
            runs_dir=tmp_path, stop_event=threading.Event(),
        )
    assert list(tmp_path.iterdir()) == []


def test_validation_server_backed_spec_needs_binary(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "run_gguf_batch", lambda **kw: pytest.fail("runner must not run"))
    spec = {"type": "gguf", "value": str(tmp_path / "models" / "m-Q4_K_M.gguf"), "label": "m-Q4_K_M.gguf"}
    with pytest.raises(ValueError, match="llama-server"):
        ev.run_evaluation("single", spec, _suite(), runs_dir=tmp_path, stop_event=threading.Event())
    assert list(tmp_path.iterdir()) == []


def test_existing_run_dir_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "run_hf_batch", lambda **kw: pytest.fail("runner must not run"))
    (tmp_path / "run_dup").mkdir()
    with pytest.raises(ValueError, match="already exists"):
        ev.run_evaluation("single", SPEC_A, _suite(), runs_dir=tmp_path, run_id="run_dup", stop_event=threading.Event())
