"""Unit tests for core/eval_judge.py + core/eval_report.py (Eval Lab — Step 5).

Coverage map
------------
**Judge integration (``core.eval_judge``)** — fully offline, every backend/VRAM
function monkeypatched in the ``core.eval_judge`` namespace (the testability
pattern established by ``tests/test_eval_runner.py``); ``tmp_path`` sandboxes,
the real ``runs/eval`` is never touched and there is zero network:

* ``single`` mode — pointwise 1-10 judging via ``build_pointwise_system_prompt``:
  cloud backend (fenced-JSON tolerance + score clamping), local endpoint backend
  (``/v1`` URL normalization + parsing), malformed judge output stamped as a
  per-row error without aborting the run.
* ``ab`` mode — blind pairwise judging with deterministic CRC32 position-swap
  seeds: cloud backend (seed capture + ``score_base``->``score_model_a`` mapping
  + winner vocabulary), local GGUF batch (position-independent assertions via
  answer-order detection in the assembled prompt), local transformers batch.
* Re-judge semantics: ``meta.json`` refresh (judge block, token totals NOT
  accumulated, ``created_at``/``run_id``/suite/model descriptors preserved),
  stale verdicts cleared when a re-judged row errors, judge bootstrap CI
  determinism (and ``None`` below 2 pairs).
* Stop-discard semantics (P0#3): stop before judging, stop mid-loop, short
  local batch results, ``DownloadCancelled`` and runtime errors all persist
  NOTHING (byte-identical ``judge.jsonl``/``meta.json``) and run full VRAM
  hygiene (``purge_orphan_server_procs`` + ``free_vram`` + ``unload_local_api_model``
  for endpoint judges).
* Row-level failures: judge errors stamped per row, missing model results
  skipped without a judge call, rule columns preserved from the Step-4
  pre-fill, fail-fast validation (meta/suite/model artifacts, judge config).
* Legacy v1 compatibility: a v1 run directory (v1 meta + ``score_base``/
  ``rule_pass_gguf`` columns) judges successfully and is rewritten in v2 shape.

**Report layer (``core.eval_report``)**:

* ``load_run_report`` defensive behavior (P0#1): missing directory, corrupt
  ``meta.json`` (orphan), corrupt/missing artifacts — never raises, problems
  surface in ``degraded``; pandas engine parity.
* ``join_run_rows`` strict ID joins (P2#14): shuffled artifact orders align by
  id (the ``zip_longest`` regression), orphan ids appended, duplicates resolved,
  single mode omits B-side columns.
* ``"ERROR"`` performance badges (P1#9) + DRY metric helpers (P2#11).
* Conditional, symmetric filters (P1#8): winner/tie filters only when judged AND
  ab; rule-failure filters for both model_a and model_b.
* Keyword search + pagination (P1#6) incl. clamping and the ``review_rows``
  pipeline.
* ``core/analysis.py`` integration: ``build_verdict_summary`` (ab pairwise +
  single pointwise synthesis), ``verdict_card_html`` (banner/badge/bars/token
  note) and ``build_report_markdown`` (meta line + tables + verdict lines).

Everything runs with ``POLARS_SKIP_CPU_CHECK`` set and no GPU/network/torch
weight access — ``uv run pytest`` stays green in CI-like environments.
"""
from __future__ import annotations

import json
import os
import threading
import zlib
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("POLARS_SKIP_CPU_CHECK", "1")

import pytest

import core.eval_judge as ej
import core.eval_report as er
import core.eval_runs as erun
from core.data_engine import WINNER_BASE, WINNER_GGUF, WINNER_TIE, write_jsonl
from core.eval_runner import (
    build_unjudged_judge_rows,
    compute_nlp_metrics_v2,
    compute_summary_metrics,
)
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


def _result_row(tid: str, answer: str, *, tokens: int = 10, latency: float = 1.0,
                tps: float = 10.0, error: str = "") -> dict:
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


def _answers_a() -> dict[str, str]:
    return {"q1": "ANSWER_A_ONE Paris is the capital.", "q2": "ANSWER_A_TWO water at 100C", "q3": "{\"person\": \"x\", \"city\": \"y\", \"year\": 2000}"}


def _answers_b() -> dict[str, str]:
    return {"q1": "ANSWER_B_ONE the capital is Paris", "q2": "ANSWER_B_TWO boils at 100", "q3": "ANSWER_B_THREE {\"ok\": true}"}


MODEL_A_META = {"label": "org/model-a", "short_name": "model-a", "family_key": None,
                "quant_label": None, "param_count_b": None, "source_type": "hf", "profile": {}}
MODEL_B_META = {"label": "org/model-b", "short_name": "model-b", "family_key": None,
                "quant_label": None, "param_count_b": None, "source_type": "hf", "profile": {}}
SUITE_INFO = {"suite_id": "builtin_v2", "suite_source": "builtin", "sample_mode": "sample",
              "seed": 42, "num_questions": 3, "test_types": ["closed_qa", "open_qa", "constraint_stress"],
              "categories": ["closed", "open", "constraint"]}


def _make_run(run_dir: Path, mode: str, *, answers_a: dict | None = None,
              answers_b: dict | None = None, judge_prefill: bool = True) -> Path:
    """Hand-build a completed Step-4 run directory (artifacts + unjudged meta.json)."""
    answers_a = answers_a or _answers_a()
    answers_b = answers_b or _answers_b()
    suite = _suite()
    res_a = [_result_row(item["id"], answers_a[item["id"]], tps=20.0) for item in suite]
    res_b = [_result_row(item["id"], answers_b[item["id"]], tps=10.0) for item in suite] if mode == erun.MODE_AB else None
    nlp_rows = compute_nlp_metrics_v2(suite, res_a, res_b)
    judge_rows = build_unjudged_judge_rows(suite, res_a, res_b) if judge_prefill else []
    summary = compute_summary_metrics(mode, res_a, res_b, nlp_rows, judge_rows or None)
    write_jsonl(suite, run_dir / erun.ARTIFACT_SUITE)
    write_jsonl(res_a, run_dir / erun.ARTIFACT_MODEL_A)
    if res_b is not None:
        write_jsonl(res_b, run_dir / erun.ARTIFACT_MODEL_B)
    write_jsonl(nlp_rows, run_dir / erun.ARTIFACT_NLP)
    if judge_prefill:
        write_jsonl(judge_rows, run_dir / erun.ARTIFACT_JUDGE)
    artifacts = [erun.ARTIFACT_SUITE, erun.ARTIFACT_MODEL_A]
    if res_b is not None:
        artifacts.append(erun.ARTIFACT_MODEL_B)
    artifacts += [erun.ARTIFACT_NLP]
    if judge_prefill:
        artifacts.append(erun.ARTIFACT_JUDGE)
    # Run ids are never double-prefixed ("run_run_x" would be a helper artifact;
    # real runs always carry exactly one "run_" prefix — core.eval_runs.make_run_id).
    rid = run_dir.name if run_dir.name.startswith("run_") else f"run_{run_dir.name}"
    meta = erun.build_meta(
        mode, MODEL_A_META, MODEL_B_META if mode == erun.MODE_AB else None,
        suite_info=SUITE_INFO, summary_metrics=summary,
        run_id=rid, created_at="2026-12-21T12:00:00",
        artifacts=artifacts,
    )
    erun.save_meta(run_dir, meta)
    return run_dir


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def _bytes_of(path: Path) -> bytes:
    return Path(path).read_bytes()


def _fake_response(content: str, *, prompt_tokens: int = 0, completion_tokens: int = 0) -> SimpleNamespace:
    """OpenAI-style chat completion response stub."""
    total = prompt_tokens + completion_tokens
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
        usage=SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens, total_tokens=total),
    )


def _pairwise_verdict(score_a: int, score_b: int, winner: str = "B", reason: str = "The clearer answer won.") -> dict:
    """A verdict dict in the shape ``core.judge.evaluate_single_pair`` returns."""
    return {
        "judge_model": "gpt-judge-x",
        "judge_kind": "cloud",
        "route_note": "",
        "score_base": score_a,
        "score_gguf": score_b,
        "winner": {"A": WINNER_BASE, "B": WINNER_GGUF, "TIE": WINNER_TIE}[winner],
        "reason": reason,
        "judge_prompt_tokens": 100,
        "judge_completion_tokens": 20,
        "judge_total_tokens": 120,
    }


@pytest.fixture
def vr_spy(monkeypatch: pytest.MonkeyPatch) -> dict:
    """Monkeypatch every VRAM side effect in the ``core.eval_judge`` namespace."""
    log: dict = {"purge": [], "free_vram": 0, "unload": []}
    monkeypatch.setattr(ej, "purge_orphan_server_procs", lambda tools_dir: log["purge"].append(tools_dir) or 0)
    monkeypatch.setattr(ej, "free_vram", lambda: log.__setitem__("free_vram", log["free_vram"] + 1))
    monkeypatch.setattr(
        ej, "unload_local_api_model",
        lambda base_url, model, api_key="local": log["unload"].append((base_url, model, api_key)),
    )
    return log


@pytest.fixture
def cloud_judge_cfg() -> ej.JudgeConfig:
    return ej.JudgeConfig(source="cloud", model="gpt-judge-x", api_key="sk-test")


@pytest.fixture
def endpoint_cfg() -> ej.JudgeConfig:
    return ej.JudgeConfig(source="local", model="llama3-local", base_url="http://localhost:11434")


# --- Validation / fail-fast ----------------------------------------------------

def test_judge_run_requires_readable_meta(tmp_path):
    """P0#1 alignment: judging an unusable run fails fast BEFORE any write."""
    run_dir = tmp_path / "run_nometa"
    run_dir.mkdir()
    write_jsonl(_suite(), run_dir / erun.ARTIFACT_SUITE)
    with pytest.raises(ValueError, match="meta.json"):
        ej.judge_run(run_dir, ej.JudgeConfig(source="cloud", model="m", api_key="k"))
    assert not (run_dir / erun.ARTIFACT_JUDGE).exists()
    assert not (run_dir / "meta.json").exists()


def test_judge_run_rejects_invalid_source(tmp_path):
    run_dir = _make_run(tmp_path / "run_badsrc", erun.MODE_AB)
    with pytest.raises(ValueError, match="judge.source"):
        ej.judge_run(run_dir, ej.JudgeConfig(source="quantum", model="m"))


def test_cloud_judge_requires_api_key(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    run_dir = _make_run(tmp_path / "run_nokey", erun.MODE_AB)
    with pytest.raises(ValueError, match="API key"):
        ej.judge_run(run_dir, ej.JudgeConfig(source="cloud", model="gpt-judge-x", api_key=""))


def test_local_gguf_judge_requires_existing_files(tmp_path):
    run_dir = _make_run(tmp_path / "run_ggufcfg", erun.MODE_AB)
    missing_gguf = ej.JudgeConfig(source="local_gguf", model=str(tmp_path / "nope.gguf"), server_bin=tmp_path / "llama-server.exe")
    with pytest.raises(ValueError, match="GGUF file not found"):
        ej.judge_run(run_dir, missing_gguf)
    gguf = tmp_path / "judge.gguf"
    gguf.write_bytes(b"GGUF")
    missing_bin = ej.JudgeConfig(source="local_gguf", model=str(gguf), server_bin=tmp_path / "no-server")
    with pytest.raises(ValueError, match="llama-server"):
        ej.judge_run(run_dir, missing_bin)


def test_judge_run_requires_suite_and_model_artifacts(tmp_path):
    run_dir = _make_run(tmp_path / "run_parts", erun.MODE_AB)
    (run_dir / erun.ARTIFACT_SUITE).unlink()
    with pytest.raises(ValueError, match="suite.jsonl"):
        ej.judge_run(run_dir, ej.JudgeConfig(source="cloud", model="m", api_key="k"))
    _make_run(tmp_path / "run_parts", erun.MODE_AB)  # rebuild (same content)
    (run_dir / erun.ARTIFACT_MODEL_B).unlink()
    with pytest.raises(ValueError, match="model_b.jsonl"):
        ej.judge_run(run_dir, ej.JudgeConfig(source="cloud", model="m", api_key="k"))


# --- single mode: pointwise cloud -------------------------------------------------

def test_single_pointwise_cloud_scores_and_meta(tmp_path, monkeypatch, cloud_judge_cfg):
    """single -> pointwise: 1-10 scores in judge.jsonl, meta judge block + summary refreshed."""
    run_dir = _make_run(tmp_path / "run_single_pw", erun.MODE_SINGLE)
    monkeypatch.setattr(ej, "OpenAI", lambda **kw: object())
    seen: list[dict] = []

    def fake_pointwise(client, judge_model, item, reason_lang):
        seen.append(item)
        return {"judge_model": "gpt-judge-x", "judge_kind": "cloud", "route_note": "",
                "score": 8, "reason": "solid answer",
                "judge_prompt_tokens": 50, "judge_completion_tokens": 10, "judge_total_tokens": 60}

    monkeypatch.setattr(ej, "_cloud_pointwise_verdict", fake_pointwise)
    out = ej.judge_run(run_dir, cloud_judge_cfg)

    assert out.status == "completed"
    assert out.judge_kind == "pointwise"
    assert out.judged_count == 3 and out.error_count == 0
    assert out.total_tokens == 180

    rows = _read_jsonl(run_dir / erun.ARTIFACT_JUDGE)
    assert [r["id"] for r in rows] == ["q1", "q2", "q3"]  # suite order preserved
    for row in rows:
        assert row["score_model_a"] == 8
        assert row["winner"] is None                      # pointwise has no winner
        assert row["reason"] == "solid answer"
        assert row["judge_source"] == "cloud"
        assert "score_model_b" not in row                 # single-mode invariant
        assert "rule_pass_model_b" not in row
    # The pointwise prompt is built from the suite item (instruction + reference + answer).
    assert len(seen) == 3
    assert "capital of France" in seen[0]["prompt"]

    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["judge"]["enabled"] is True
    assert meta["judge"]["kind"] == "pointwise"
    assert meta["judge"]["model"] == "gpt-judge-x"
    assert meta["judge"]["source"] == "cloud"
    assert meta["judge"]["total_tokens"] == 180
    summary = meta["summary_metrics"]
    assert summary["model_a"]["judge_score_mean"] == 8.0
    assert summary["model_b"] is None and summary["ab"] is None


def test_single_pointwise_fenced_json_and_clamp(tmp_path, monkeypatch, cloud_judge_cfg):
    """Raw judge output with ``` fences and an out-of-range score is tolerated (clamped 1-10)."""
    run_dir = _make_run(tmp_path / "run_single_fence", erun.MODE_SINGLE)
    monkeypatch.setattr(ej, "OpenAI", lambda **kw: object())
    monkeypatch.setattr(
        ej, "_call_judge_with_fallback",
        lambda client, model, messages: (_fake_response('```json\n{"score": 12, "reason": "great"}\n```',
                                                        prompt_tokens=7, completion_tokens=3), "gpt-judge-x", ""),
    )
    out = ej.judge_run(run_dir, cloud_judge_cfg)
    assert out.status == "completed"
    rows = _read_jsonl(run_dir / erun.ARTIFACT_JUDGE)
    assert all(r["score_model_a"] == 10 for r in rows)  # clamped by core.judge._coerce_score
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["judge"]["prompt_tokens"] == 21 and meta["judge"]["total_tokens"] == 30


def test_single_pointwise_malformed_output_stamps_row_error(tmp_path, monkeypatch, cloud_judge_cfg):
    """A judge response that is not parseable becomes a per-row error; the run still completes."""
    run_dir = _make_run(tmp_path / "run_single_bad", erun.MODE_SINGLE)
    monkeypatch.setattr(ej, "OpenAI", lambda **kw: object())
    monkeypatch.setattr(
        ej, "_call_judge_with_fallback",
        lambda client, model, messages: (_fake_response("I cannot comply."), "gpt-judge-x", ""),
    )
    out = ej.judge_run(run_dir, cloud_judge_cfg)
    assert out.status == "completed"
    assert out.judged_count == 0 and out.error_count == 3
    rows = _read_jsonl(run_dir / erun.ARTIFACT_JUDGE)
    assert all(r["score_model_a"] is None and "judge error" in r["reason"] for r in rows)


# --- ab mode: pairwise cloud --------------------------------------------------------
def test_ab_pairwise_cloud_crc32_seeds_and_mapping(tmp_path, monkeypatch, cloud_judge_cfg):
    """ab -> pairwise: deterministic CRC32 seeds + score_base/score_gguf -> model_a/model_b mapping."""
    run_dir = _make_run(tmp_path / "run_ab_pair", erun.MODE_AB)
    monkeypatch.setattr(ej, "OpenAI", lambda **kw: object())
    calls: list[dict] = []

    def fake_pair(client, judge_model, prompt, reference, ans_model_a, ans_model_b,
                  seed=42, label_a="Model A", label_b="Model B", reason_lang="tr"):
        calls.append({"seed": seed, "ans_a": ans_model_a, "ans_b": ans_model_b})
        return _pairwise_verdict(7, 8, winner="B")

    monkeypatch.setattr(ej, "evaluate_single_pair", fake_pair)
    out = ej.judge_run(run_dir, cloud_judge_cfg)

    assert out.status == "completed" and out.judge_kind == "pairwise"
    identity = "cloud:gpt-judge-x"
    expected_seeds = [zlib.crc32(f"{tid}_{identity}".encode("utf-8")) % 100_000 for tid in ("q1", "q2", "q3")]
    assert [c["seed"] for c in calls] == expected_seeds  # deterministic blind position seeds
    rows = _read_jsonl(run_dir / erun.ARTIFACT_JUDGE)
    for row in rows:
        assert row["score_model_a"] == 7 and row["score_model_b"] == 8
        assert row["winner"] == WINNER_GGUF
        assert row["judge_model"] == "gpt-judge-x" and row["judge_kind"] == "cloud"
        assert row["judge_source"] == "cloud"
        assert row["judge_total_tokens"] == 120
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["judge"]["kind"] == "pairwise"
    assert meta["summary_metrics"]["model_a"]["judge_score_mean"] == 7.0
    assert meta["summary_metrics"]["model_b"]["judge_score_mean"] == 8.0
    assert meta["summary_metrics"]["ab"]["judge_score_diff"] == 1.0


def test_ab_rule_columns_preserved_from_prefill(tmp_path, monkeypatch, cloud_judge_cfg):
    """Re-judging keeps the Step-4 deterministic rule verdicts and question metadata."""
    run_dir = _make_run(tmp_path / "run_ab_rules", erun.MODE_AB)
    prefill = {r["id"]: r for r in _read_jsonl(run_dir / erun.ARTIFACT_JUDGE)}
    assert prefill["q3"]["rule_pass_model_a"] is True   # valid_json passes for model A
    assert prefill["q3"]["rule_pass_model_b"] is False  # {"ok": true} fails for model B
    monkeypatch.setattr(ej, "OpenAI", lambda **kw: object())
    monkeypatch.setattr(ej, "evaluate_single_pair",
                        lambda **kw: _pairwise_verdict(5, 5, winner="TIE"))
    ej.judge_run(run_dir, cloud_judge_cfg)
    rows = {r["id"]: r for r in _read_jsonl(run_dir / erun.ARTIFACT_JUDGE)}
    assert rows["q3"]["rule_pass_model_a"] is True
    assert rows["q3"]["rule_pass_model_b"] is False
    assert rows["q1"]["test_type"] == "closed_qa" and rows["q1"]["category"] == "closed"
    assert rows["q1"]["winner"] == WINNER_TIE


def test_ab_judge_bootstrap_ci_deterministic(tmp_path, monkeypatch, cloud_judge_cfg):
    """judge_score_diff + judge_bootstrap_ci_95 are filled and reproducible across re-judges."""
    run_dir = _make_run(tmp_path / "run_ab_ci", erun.MODE_AB)
    monkeypatch.setattr(ej, "OpenAI", lambda **kw: object())
    diffs = {"q1": 2, "q2": 1, "q3": 2}

    def fake_pair(client, judge_model, prompt, reference, ans_model_a, ans_model_b,
                  seed=42, label_a="Model A", label_b="Model B", reason_lang="tr"):
        tid = None
        for qid, ans in _answers_a().items():
            if ans == ans_model_a:
                tid = qid
        base = 5
        return _pairwise_verdict(base, base + diffs[tid], winner="B")

    monkeypatch.setattr(ej, "evaluate_single_pair", fake_pair)
    out1 = ej.judge_run(run_dir, cloud_judge_cfg)
    ci1 = out1.summary_metrics["ab"]["judge_bootstrap_ci_95"]
    out2 = ej.judge_run(run_dir, cloud_judge_cfg)  # re-judge: identical seed -> identical CI
    ci2 = out2.summary_metrics["ab"]["judge_bootstrap_ci_95"]
    assert ci1 is not None and len(ci1) == 2 and ci1[0] <= ci1[1]
    assert ci1 == ci2
    assert out1.summary_metrics["ab"]["judge_score_diff"] == pytest.approx(5.0 / 3.0, abs=1e-3)


def test_ab_judge_bootstrap_ci_none_below_two_pairs(tmp_path, monkeypatch, cloud_judge_cfg):
    """Fewer than 2 judged pairs -> judge_bootstrap_ci_95 stays None (no fabricated interval)."""
    run_dir = _make_run(tmp_path / "run_ab_ci_small", erun.MODE_AB)
    monkeypatch.setattr(ej, "OpenAI", lambda **kw: object())
    state = {"n": 0}

    def flaky_pair(client, judge_model, prompt, reference, ans_model_a, ans_model_b,
                   seed=42, label_a="Model A", label_b="Model B", reason_lang="tr"):
        state["n"] += 1
        if state["n"] >= 2:  # only q1 gets judged; q2/q3 error out
            raise ValueError("boom")
        return _pairwise_verdict(6, 7, winner="B")

    monkeypatch.setattr(ej, "evaluate_single_pair", flaky_pair)
    out = ej.judge_run(run_dir, cloud_judge_cfg)
    assert out.judged_count == 1 and out.error_count == 2
    assert out.summary_metrics["ab"]["judge_bootstrap_ci_95"] is None


# --- local backends -----------------------------------------------------------------
def test_local_endpoint_pairwise_judge(tmp_path, monkeypatch, endpoint_cfg):
    """local endpoint (Ollama-style): judge_kind=local + base_url provenance on every row.

    2026-12-21 .env-key task: the judge loop also forwards the resolved endpoint
    credential (``resolve_local_api_key``) into ``evaluate_single_pair_local`` —
    "not-needed" when no .env key is configured, the .env var when it is.
    """
    run_dir = _make_run(tmp_path / "run_ab_ep", erun.MODE_AB)
    seen: list[dict] = []
    monkeypatch.delenv("OLLAMA_API_KEY", raising=False)  # hermetic: no ambient .env key

    def fake_local(base_url, local_model, prompt, reference, ans_model_a, ans_model_b,
                   seed=42, label_a="Model A", label_b="Model B", reason_lang="tr", timeout=600.0,
                   api_key=""):
        seen.append({"base_url": base_url, "model": local_model, "seed": seed, "api_key": api_key})
        verdict = _pairwise_verdict(6, 6, winner="TIE")
        verdict["judge_kind"] = "local"
        verdict["judge_base_url"] = base_url.rstrip("/") + "/v1"
        return verdict

    monkeypatch.setattr(ej, "evaluate_single_pair_local", fake_local)
    out = ej.judge_run(run_dir, endpoint_cfg)
    assert out.status == "completed"
    assert len(seen) == 3
    assert all(s["api_key"] == "not-needed" for s in seen)  # no .env key -> sentinel
    rows = _read_jsonl(run_dir / erun.ARTIFACT_JUDGE)
    assert all(r["judge_kind"] == "local" and r["judge_source"] == "local" for r in rows)
    assert all(r["judge_base_url"] == "http://localhost:11434/v1" for r in rows)
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["judge"]["source"] == "local" and meta["judge"]["model"] == "llama3-local"

    # .env OLLAMA_API_KEY set -> the judge loop forwards it to the endpoint client.
    seen.clear()
    monkeypatch.setenv("OLLAMA_API_KEY", "ollama-env-tok")
    run_dir2 = _make_run(tmp_path / "run_ab_ep2", erun.MODE_AB)
    out2 = ej.judge_run(run_dir2, endpoint_cfg)
    assert out2.status == "completed"
    assert len(seen) == 3
    assert all(s["api_key"] == "ollama-env-tok" for s in seen)


def test_local_endpoint_pointwise_url_normalization(tmp_path, monkeypatch):
    """Local endpoint pointwise: bare base_url gets /v1 appended; response parsed + tokens kept."""
    run_dir = _make_run(tmp_path / "run_single_ep", erun.MODE_SINGLE)
    cfg = ej.JudgeConfig(source="local", model="llama3-local", base_url="http://localhost:11434")
    monkeypatch.setattr(ej, "OpenAI", lambda **kw: object())
    monkeypatch.setattr(
        ej, "_openai_chat_compat",
        lambda client, model, messages: _fake_response('{"score": 9, "reason": "clear"}',
                                                       prompt_tokens=11, completion_tokens=4),
    )
    out = ej.judge_run(run_dir, cfg)
    assert out.status == "completed"
    rows = _read_jsonl(run_dir / erun.ARTIFACT_JUDGE)
    assert all(r["score_model_a"] == 9 and r["judge_base_url"] == "http://localhost:11434/v1" for r in rows)
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["judge"]["kind"] == "pointwise" and meta["judge"]["total_tokens"] == 45


def _fake_gguf_batch(ans_a_map: dict, ans_b_map: dict, score_a: int, score_b: int):
    """run_gguf_batch/run_hf_batch stub: parses position from the assembled prompt,
    then emits judge JSON consistent with it (model A/B scores fixed regardless of swap)."""
    captured: dict = {}

    def fake_batch(*, items=None, system_prompt="", **kw):
        captured.update({"items": items, "system_prompt": system_prompt, "kw": kw})
        rows = []
        for item in items or []:
            tid = str(item.get("id"))
            content = item.get("prompt", "")
            b_first = content.index(ans_b_map[tid]) < content.index(ans_a_map[tid])
            if b_first:  # model B presented as Assistant A
                payload = {"score_a": score_b, "score_b": score_a, "winner": "A", "reason": "The clearer answer won."}
            else:
                payload = {"score_a": score_a, "score_b": score_b, "winner": "B", "reason": "The clearer answer won."}
            rows.append({"id": tid, "answer": json.dumps(payload), "error": "",
                         "tokens": 42, "latency_sec": 0.5, "tok_per_sec": 84.0,
                         "thinking_warning": ""})
        return rows

    return fake_batch, captured


def test_local_gguf_batch_judge(tmp_path, monkeypatch, vr_spy):
    """local_gguf: ONE batch call, blind positions parsed back correctly, GGUF provenance, hygiene."""
    run_dir = _make_run(tmp_path / "run_ab_gguf", erun.MODE_AB)
    gguf = tmp_path / "judge-model-Q4_K_M.gguf"
    gguf.write_bytes(b"GGUF")
    server_bin = tmp_path / "llama-server.exe"
    server_bin.write_bytes(b"bin")
    cfg = ej.JudgeConfig(source="local_gguf", model=str(gguf), server_bin=server_bin, lang="en")
    fake_batch, captured = _fake_gguf_batch(_answers_a(), _answers_b(), score_a=7, score_b=8)
    monkeypatch.setattr(ej, "run_gguf_batch", fake_batch)
    out = ej.judge_run(run_dir, cfg)

    assert out.status == "completed"
    assert captured["items"] and len(captured["items"]) == 3
    assert captured["kw"].get("temperature") == 0.0 and captured["kw"].get("max_tokens") == ej.LOCAL_JUDGE_MAX_TOKENS
    assert captured["kw"].get("should_stop") is not None  # stop predicate handed to the batch runner
    assert ej.build_judge_system_prompt("en") in captured["system_prompt"]
    rows = _read_jsonl(run_dir / erun.ARTIFACT_JUDGE)
    for row in rows:  # position-swap transparent: scores/winner identical on every row
        assert row["score_model_a"] == 7 and row["score_model_b"] == 8
        assert row["winner"] == WINNER_GGUF
        assert row["judge_gguf"] == "judge-model-Q4_K_M.gguf"
        assert row["judge_model"] == "judge-model-Q4_K_M.gguf"
        assert row["judge_source"] == "local_gguf"
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["judge"]["model"] == "judge-model-Q4_K_M.gguf"
    # Completion hygiene for server-backed local sources: purge + free, no endpoint unload.
    assert len(vr_spy["purge"]) == 1 and vr_spy["free_vram"] == 1 and vr_spy["unload"] == []


def test_local_hf_batch_judge(tmp_path, monkeypatch, vr_spy):
    """local_hf: transformers batch path with repo-id provenance."""
    run_dir = _make_run(tmp_path / "run_ab_hf", erun.MODE_AB)
    cfg = ej.JudgeConfig(source="local_hf", model="org/judge-model")
    fake_batch, captured = _fake_gguf_batch(_answers_a(), _answers_b(), score_a=4, score_b=9)
    monkeypatch.setattr(ej, "run_hf_batch", fake_batch)
    out = ej.judge_run(run_dir, cfg)
    assert out.status == "completed"
    assert captured["items"]
    rows = _read_jsonl(run_dir / erun.ARTIFACT_JUDGE)
    assert all(r["score_model_a"] == 4 and r["score_model_b"] == 9 for r in rows)
    assert all(r["judge_model"] == "org/judge-model" and r["judge_source"] == "local_hf" for r in rows)
    assert all(r["judge_gguf"] == "" for r in rows)
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["judge"]["model"] == "org/judge-model" and meta["judge"]["source"] == "local_hf"


def test_local_gguf_short_batch_treated_as_stop(tmp_path, monkeypatch, vr_spy):
    """A batch returning fewer rows than work IS a stop signal (runners break on should_stop)."""
    run_dir = _make_run(tmp_path / "run_ab_gguf_short", erun.MODE_AB)
    gguf = tmp_path / "judge.gguf"
    gguf.write_bytes(b"GGUF")
    server_bin = tmp_path / "llama-server.exe"
    server_bin.write_bytes(b"bin")
    cfg = ej.JudgeConfig(source="local_gguf", model=str(gguf), server_bin=server_bin)
    before_judge = _bytes_of(run_dir / erun.ARTIFACT_JUDGE)
    before_meta = _bytes_of(run_dir / "meta.json")

    def short_batch(**kw):
        return [{"id": "q1", "answer": "{}", "error": ""}, {"id": "q2", "answer": "{}", "error": ""}]  # q3 missing

    monkeypatch.setattr(ej, "run_gguf_batch", short_batch)
    out = ej.judge_run(run_dir, cfg)
    assert out.status == "stopped"
    assert out.run_dir is None
    assert _bytes_of(run_dir / erun.ARTIFACT_JUDGE) == before_judge  # nothing persisted (P0#3)
    assert _bytes_of(run_dir / "meta.json") == before_meta
    assert len(vr_spy["purge"]) == 1 and vr_spy["free_vram"] == 1


# --- Stop-discard semantics (P0#3) ---------------------------------------------------
def test_stop_before_judging_persists_nothing(tmp_path, monkeypatch, vr_spy, cloud_judge_cfg):
    run_dir = _make_run(tmp_path / "run_stop_pre", erun.MODE_AB)
    before_judge = _bytes_of(run_dir / erun.ARTIFACT_JUDGE)
    before_meta = _bytes_of(run_dir / "meta.json")
    called = {"n": 0}

    def spy_pair(**kw):
        called["n"] += 1
        return _pairwise_verdict(1, 1)

    monkeypatch.setattr(ej, "evaluate_single_pair", spy_pair)
    monkeypatch.setattr(ej, "OpenAI", lambda **kw: object())
    stop = threading.Event()
    stop.set()
    out = ej.judge_run(run_dir, cloud_judge_cfg, stop_event=stop)

    assert out.status == "stopped" and out.run_dir is None
    assert called["n"] == 0  # no backend call after the stop gate
    assert _bytes_of(run_dir / erun.ARTIFACT_JUDGE) == before_judge
    assert _bytes_of(run_dir / "meta.json") == before_meta
    assert (run_dir / erun.ARTIFACT_MODEL_A).exists()  # the run itself survives untouched
    assert len(vr_spy["purge"]) == 1 and vr_spy["free_vram"] == 1  # full hygiene on abort


def test_stop_mid_cloud_loop_discards_partial_results(tmp_path, monkeypatch, vr_spy, cloud_judge_cfg):
    run_dir = _make_run(tmp_path / "run_stop_mid", erun.MODE_AB)
    before_judge = _bytes_of(run_dir / erun.ARTIFACT_JUDGE)
    before_meta = _bytes_of(run_dir / "meta.json")
    stop = threading.Event()
    state = {"n": 0}

    def pair_that_stops(client, judge_model, prompt, reference, ans_model_a, ans_model_b,
                        seed=42, label_a="Model A", label_b="Model B", reason_lang="tr"):
        state["n"] += 1
        if state["n"] == 2:
            stop.set()  # user pressed Stop while item 2 was being judged
        return _pairwise_verdict(5, 6)

    monkeypatch.setattr(ej, "OpenAI", lambda **kw: object())
    monkeypatch.setattr(ej, "evaluate_single_pair", pair_that_stops)
    out = ej.judge_run(run_dir, cloud_judge_cfg, stop_event=stop)

    assert out.status == "stopped"
    assert state["n"] == 2  # item 3 never started
    assert _bytes_of(run_dir / erun.ARTIFACT_JUDGE) == before_judge  # partial verdicts DISCARDED
    assert _bytes_of(run_dir / "meta.json") == before_meta
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["judge"]["enabled"] is False  # still the unjudged Step-4 state
    assert len(vr_spy["purge"]) == 1 and vr_spy["free_vram"] == 1


def test_stop_with_endpoint_judge_unloads_model(tmp_path, monkeypatch, vr_spy, endpoint_cfg):
    """P0#3 + convention #5: aborting an endpoint judge also unloads the served model.

    2026-12-21 .env-key task: the unload call carries the .env-resolved endpoint
    credential — "not-needed" for a keyless local endpoint with no .env key set.
    """
    monkeypatch.delenv("OLLAMA_API_KEY", raising=False)  # hermetic: no ambient .env key
    run_dir = _make_run(tmp_path / "run_stop_ep", erun.MODE_AB)
    stop = threading.Event()
    stop.set()
    out = ej.judge_run(run_dir, endpoint_cfg, stop_event=stop)
    assert out.status == "stopped"
    assert vr_spy["unload"] == [("http://localhost:11434", "llama3-local", "not-needed")]
    assert len(vr_spy["purge"]) == 1 and vr_spy["free_vram"] == 1


def test_download_cancelled_status_and_hygiene(tmp_path, monkeypatch, vr_spy, cloud_judge_cfg):
    run_dir = _make_run(tmp_path / "run_cancel", erun.MODE_AB)
    before_judge = _bytes_of(run_dir / erun.ARTIFACT_JUDGE)

    def cancel_pair(**kw):
        raise DownloadCancelled("user cancelled the download")

    monkeypatch.setattr(ej, "OpenAI", lambda **kw: object())
    monkeypatch.setattr(ej, "evaluate_single_pair", cancel_pair)
    out = ej.judge_run(run_dir, cloud_judge_cfg)
    assert out.status == "cancelled" and out.run_dir is None
    assert _bytes_of(run_dir / erun.ARTIFACT_JUDGE) == before_judge
    assert len(vr_spy["purge"]) == 1 and vr_spy["free_vram"] == 1


def test_runtime_error_cleans_hygiene_and_reraises(tmp_path, monkeypatch, vr_spy, cloud_judge_cfg):
    """Infrastructure failures (client setup) clean up + re-raise; per-item judge
    failures are stamped instead (see test_judge_error_row_stamped_run_completes)."""
    run_dir = _make_run(tmp_path / "run_err", erun.MODE_AB)
    before_judge = _bytes_of(run_dir / erun.ARTIFACT_JUDGE)

    def explode_client(**kw):
        raise RuntimeError("catastrophic")

    monkeypatch.setattr(ej, "OpenAI", explode_client)
    with pytest.raises(RuntimeError, match="catastrophic"):
        ej.judge_run(run_dir, cloud_judge_cfg)
    assert _bytes_of(run_dir / erun.ARTIFACT_JUDGE) == before_judge  # nothing persisted
    assert len(vr_spy["purge"]) == 1 and vr_spy["free_vram"] == 1


# --- Row-level failures & missing results ----------------------------------------------
def test_judge_error_row_stamped_run_completes(tmp_path, monkeypatch, cloud_judge_cfg):
    run_dir = _make_run(tmp_path / "run_rowerr", erun.MODE_AB)
    state = {"n": 0}

    def flaky_pair(client, judge_model, prompt, reference, ans_model_a, ans_model_b,
                   seed=42, label_a="Model A", label_b="Model B", reason_lang="tr"):
        state["n"] += 1
        if state["n"] == 2:
            raise ValueError("upstream 500")
        return _pairwise_verdict(7, 7, winner="TIE")

    monkeypatch.setattr(ej, "OpenAI", lambda **kw: object())
    monkeypatch.setattr(ej, "evaluate_single_pair", flaky_pair)
    out = ej.judge_run(run_dir, cloud_judge_cfg)
    assert out.status == "completed"
    assert out.judged_count == 2 and out.error_count == 1
    rows = {r["id"]: r for r in _read_jsonl(run_dir / erun.ARTIFACT_JUDGE)}
    assert rows["q2"]["score_model_a"] is None and rows["q2"]["score_model_b"] is None
    assert "judge error" in rows["q2"]["reason"] and "upstream 500" in rows["q2"]["reason"]
    assert rows["q1"]["winner"] == WINNER_TIE
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["judge"]["error_count"] == 1 and meta["judge"]["judged_count"] == 2


def test_missing_result_ids_skipped_without_judge_call(tmp_path, monkeypatch, cloud_judge_cfg):
    """A suite id absent from model_b.jsonl is skipped (no judge call) and stamped."""
    run_dir = _make_run(tmp_path / "run_missing", erun.MODE_AB)
    rows_b = _read_jsonl(run_dir / erun.ARTIFACT_MODEL_B)
    write_jsonl([r for r in rows_b if r["id"] != "q2"], run_dir / erun.ARTIFACT_MODEL_B)
    called: list[str] = []

    def spy_pair(client, judge_model, prompt, reference, ans_model_a, ans_model_b,
                 seed=42, label_a="Model A", label_b="Model B", reason_lang="tr"):
        called.append(ans_model_a)
        return _pairwise_verdict(7, 7)

    monkeypatch.setattr(ej, "OpenAI", lambda **kw: object())
    monkeypatch.setattr(ej, "evaluate_single_pair", spy_pair)
    out = ej.judge_run(run_dir, cloud_judge_cfg)
    assert out.status == "completed"
    assert len(called) == 2  # q2 never judged
    rows = {r["id"]: r for r in _read_jsonl(run_dir / erun.ARTIFACT_JUDGE)}
    assert rows["q2"]["score_model_a"] is None and rows["q2"]["score_model_b"] is None
    assert "no model result for this id" in rows["q2"]["reason"]
    assert "model_b.jsonl" in rows["q2"]["reason"]
    assert out.error_count == 1


# --- Re-judge: meta refresh ------------------------------------------------------------
def test_rejudge_updates_meta_block_and_tokens(tmp_path, monkeypatch):
    """Re-judging rewrites the judge block; token totals are per-run (never accumulated)."""
    run_dir = _make_run(tmp_path / "run_rejudge", erun.MODE_AB)
    monkeypatch.setattr(ej, "OpenAI", lambda **kw: object())

    def make_pair(model: str, tokens: int):
        def fake_pair(client, judge_model, prompt, reference, ans_model_a, ans_model_b,
                      seed=42, label_a="Model A", label_b="Model B", reason_lang="tr"):
            verdict = _pairwise_verdict(6, 7, winner="B")
            verdict["judge_model"] = model
            verdict["judge_prompt_tokens"] = tokens
            verdict["judge_completion_tokens"] = tokens // 10
            verdict["judge_total_tokens"] = tokens
            return verdict
        return fake_pair

    monkeypatch.setattr(ej, "evaluate_single_pair", make_pair("judge-old", 100))
    first = ej.judge_run(run_dir, ej.JudgeConfig(source="cloud", model="judge-old", api_key="sk-test"))
    assert first.total_tokens == 300
    meta_mid = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta_mid["judge"]["model"] == "judge-old" and meta_mid["judge"]["total_tokens"] == 300

    monkeypatch.setattr(ej, "evaluate_single_pair", make_pair("judge-new", 200))
    second = ej.judge_run(run_dir, ej.JudgeConfig(source="cloud", model="judge-new", api_key="sk-test"))
    assert second.total_tokens == 600  # NOT 900 — totals reflect the latest judging only
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["judge"]["model"] == "judge-new"
    assert meta["judge"]["total_tokens"] == 600
    assert meta["judge"]["judged_count"] == 3
    # Run identity + descriptors preserved across the refresh.
    assert meta["run_id"] == "run_rejudge" and meta["created_at"] == "2026-12-21T12:00:00"
    assert meta["model_a"]["label"] == "org/model-a" and meta["model_b"]["label"] == "org/model-b"
    assert meta["suite"]["suite_id"] == "builtin_v2"
    assert meta["schema_version"] == 2
    rows = _read_jsonl(run_dir / erun.ARTIFACT_JUDGE)
    assert all(r["judge_model"] == "judge-new" for r in rows)


def test_rejudge_clears_stale_verdict_when_row_errors(tmp_path, monkeypatch, cloud_judge_cfg):
    """A row that errors on re-judge must NOT keep its previous verdict."""
    run_dir = _make_run(tmp_path / "run_rejudge_err", erun.MODE_AB)
    monkeypatch.setattr(ej, "OpenAI", lambda **kw: object())
    monkeypatch.setattr(ej, "evaluate_single_pair",
                        lambda **kw: _pairwise_verdict(8, 3, winner="A", reason="old verdict"))
    ej.judge_run(run_dir, cloud_judge_cfg)
    before = {r["id"]: r for r in _read_jsonl(run_dir / erun.ARTIFACT_JUDGE)}
    assert before["q1"]["score_model_a"] == 8

    state = {"n": 0}

    def fail_q1(client, judge_model, prompt, reference, ans_model_a, ans_model_b,
                seed=42, label_a="Model A", label_b="Model B", reason_lang="tr"):
        state["n"] += 1
        if "ANSWER_A_ONE" in ans_model_a:
            raise ValueError("timeout")
        return _pairwise_verdict(2, 9, winner="B", reason="new verdict")

    monkeypatch.setattr(ej, "evaluate_single_pair", fail_q1)
    out = ej.judge_run(run_dir, cloud_judge_cfg)
    rows = {r["id"]: r for r in _read_jsonl(run_dir / erun.ARTIFACT_JUDGE)}
    assert rows["q1"]["score_model_a"] is None and rows["q1"]["winner"] is None  # stale verdict cleared
    assert "judge error" in rows["q1"]["reason"] and "timeout" in rows["q1"]["reason"]
    assert rows["q2"]["score_model_a"] == 2 and rows["q2"]["score_model_b"] == 9  # fresh verdicts
    assert out.error_count == 1 and out.judged_count == 2


# --- Legacy v1 compatibility ------------------------------------------------------------
def test_judge_run_on_legacy_v1_run_rewrites_v2(tmp_path, monkeypatch, cloud_judge_cfg):
    """A v1 run (v1 meta + score_base/rule_pass_gguf columns) judges and migrates on write."""
    run_dir = tmp_path / "run_v1"
    run_dir.mkdir()
    suite = _suite()
    ans_a, ans_b = _answers_a(), _answers_b()
    res_a = [_result_row(item["id"], ans_a[item["id"]]) for item in suite]
    res_b = [_result_row(item["id"], ans_b[item["id"]]) for item in suite]
    write_jsonl(suite, run_dir / erun.ARTIFACT_SUITE)
    write_jsonl(res_a, run_dir / erun.ARTIFACT_MODEL_A)
    write_jsonl(res_b, run_dir / erun.ARTIFACT_MODEL_B)
    write_jsonl(
        [{"id": i["id"], "base_rouge1": 0.5, "base_rougeL": 0.4, "base_em": 0.0,
          "gguf_rouge1": 0.6, "gguf_rougeL": 0.5, "gguf_em": 0.0} for i in suite],
        run_dir / erun.ARTIFACT_NLP,
    )
    write_jsonl(
        [{"id": i["id"], "test_type": i["test_type"], "category": i["category"],
          "score_base": None, "score_gguf": None, "winner": None, "reason": "Not judged yet.",
          "rule_pass_base": None, "rule_pass_gguf": None,
          "judge_prompt_tokens": 0, "judge_completion_tokens": 0, "judge_total_tokens": 0}
         for i in suite],
        run_dir / erun.ARTIFACT_JUDGE,
    )
    v1_meta = {  # legacy v1 shape (no schema_version, base/gguf naming)
        "run_id": "run_v1",
        "created_at": "2026-12-20T10:00:00",
        "model_a_label": "Legacy-A",
        "model_b_label": "Legacy-B",
        "suite_summary": "3 questions",
        "num_questions": 3,
        "judge_enabled": False,
    }
    (run_dir / "meta.json").write_text(json.dumps(v1_meta), encoding="utf-8")

    monkeypatch.setattr(ej, "OpenAI", lambda **kw: object())
    monkeypatch.setattr(ej, "evaluate_single_pair",
                        lambda **kw: _pairwise_verdict(6, 8, winner="B"))
    out = ej.judge_run(run_dir, cloud_judge_cfg)
    assert out.status == "completed"
    assert out.mode == "ab"  # v1 with model_b_label normalizes to ab

    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["schema_version"] == 2
    assert meta["model_a"]["label"] == "Legacy-A"
    assert meta["judge"]["enabled"] is True and meta["judge"]["kind"] == "pairwise"
    rows = _read_jsonl(run_dir / erun.ARTIFACT_JUDGE)
    assert all("score_model_a" in r and "score_base" not in r for r in rows)  # v2 columns on write
    assert all(r["score_model_a"] == 6 and r["score_model_b"] == 8 for r in rows)
    # v1 NLP columns aliased on read -> summary computed from them.
    assert meta["summary_metrics"]["model_a"]["rouge1_mean"] == 0.5


# =====================================================================================
# Report layer — core/eval_report.py
# =====================================================================================

# --- load_run_report: defensive behavior (P0#1) -----------------------------------------
def test_load_run_report_ab_judged(tmp_path):
    run_dir = _make_run(tmp_path / "rep_ab", erun.MODE_AB)
    monkey_cfg = ej.JudgeConfig(source="cloud", model="gpt-judge-x", api_key="sk-test")
    # judge it first so the report has verdict data
    import core.eval_judge as ejm
    orig_pair, orig_openai = ejm.evaluate_single_pair, ejm.OpenAI
    ejm.OpenAI = lambda **kw: object()
    ejm.evaluate_single_pair = lambda **kw: _pairwise_verdict(7, 8, winner="B")
    try:
        ejm.judge_run(run_dir, monkey_cfg)
    finally:
        ejm.evaluate_single_pair, ejm.OpenAI = orig_pair, orig_openai

    report = er.load_run_report(run_dir)
    assert report.run_id == "run_rep_ab"
    assert report.mode == erun.MODE_AB and report.is_ab
    assert report.is_judged
    assert report.degraded == []
    assert report.label_a == "org/model-a" and report.label_b == "org/model-b"
    assert report.judge_model == "gpt-judge-x"
    assert report.judge_kind == "pairwise"
    assert [r["id"] for r in report.rows] == ["q1", "q2", "q3"]
    assert report.rows[0]["model_a_answer"].startswith("ANSWER_A_ONE")
    assert report.rows[0]["score_model_a"] == 7 and report.rows[0]["winner"] == WINNER_GGUF
    assert report.rows[0]["model_a_rouge1"] is not None


def test_load_run_report_missing_dir_never_raises(tmp_path):
    report = er.load_run_report(tmp_path / "does_not_exist")
    assert report.rows == [] and report.mode is None and report.meta is None
    assert any("not found" in note for note in report.degraded)
    assert not report.is_judged and not report.is_ab


def test_load_run_report_corrupt_meta_is_orphan(tmp_path):
    run_dir = _make_run(tmp_path / "rep_corrupt_meta", erun.MODE_AB)
    (run_dir / "meta.json").write_text("{not valid json", encoding="utf-8")
    report = er.load_run_report(run_dir)
    assert report.mode is None  # orphan: meta unusable
    assert any("orphan" in note for note in report.degraded)
    # Rows still built from the readable artifacts (A side only — mode unknown).
    assert [r["id"] for r in report.rows] == ["q1", "q2", "q3"]
    assert report.rows[0]["model_a_answer"].startswith("ANSWER_A_ONE")
    assert "model_b_answer" not in report.rows[0]


def test_load_run_report_corrupt_judge_jsonl_degrades(tmp_path):
    run_dir = _make_run(tmp_path / "rep_corrupt_judge", erun.MODE_AB)
    (run_dir / erun.ARTIFACT_JUDGE).write_text("{{{not jsonl", encoding="utf-8")
    report = er.load_run_report(run_dir)
    assert not report.is_judged
    assert any("judge.jsonl" in note for note in report.degraded)
    assert all(r["has_judge"] is False and r["score_model_a"] is None for r in report.rows)
    assert report.rows[0]["model_a_answer"].startswith("ANSWER_A_ONE")  # rest intact


def test_load_run_report_missing_suite_falls_back_to_result_ids(tmp_path):
    run_dir = _make_run(tmp_path / "rep_no_suite", erun.MODE_AB)
    (run_dir / erun.ARTIFACT_SUITE).unlink()
    report = er.load_run_report(run_dir)
    assert any("suite.jsonl" in note for note in report.degraded)
    assert [r["id"] for r in report.rows] == ["q1", "q2", "q3"]  # ids recovered from results
    assert report.rows[0]["prompt"] is None


def test_load_run_report_pandas_engine_parity(tmp_path):
    run_dir = _make_run(tmp_path / "rep_pandas", erun.MODE_AB)
    pl_report = er.load_run_report(run_dir, engine="polars")
    pd_report = er.load_run_report(run_dir, engine="pandas")
    assert [r["id"] for r in pl_report.rows] == [r["id"] for r in pd_report.rows]
    assert pl_report.rows[0]["model_a_answer"] == pd_report.rows[0]["model_a_answer"]
    with pytest.raises(ValueError, match="engine"):
        er.load_run_report(run_dir, engine="spark")


def test_load_run_report_single_mode_has_no_b_columns(tmp_path):
    run_dir = _make_run(tmp_path / "rep_single", erun.MODE_SINGLE)
    report = er.load_run_report(run_dir)
    assert report.mode == erun.MODE_SINGLE and not report.is_ab
    assert "model_b_answer" not in report.rows[0]
    assert "score_model_b" not in report.rows[0]


# --- join_run_rows: strict ID alignment (P2#14) --------------------------------------------
def test_join_run_rows_id_alignment_not_positional():
    """Shuffled artifact orders must align by id — the zip_longest positional bug class."""
    suite = [
        {"id": "q1", "test_type": "closed_qa", "category": "closed", "prompt": "P1", "reference": "R1", "rule": None},
        {"id": "q2", "test_type": "open_qa", "category": "open", "prompt": "P2", "reference": "R2", "rule": "max_25_words"},
        {"id": "q3", "test_type": "constraint_stress", "category": "constraint", "prompt": "P3", "reference": "", "rule": "valid_json"},
    ]
    results_a = [  # deliberately shuffled + q3 missing (gap in the middle)
        {"id": "q2", "answer": "A2", "error": "", "tok_per_sec": 12.0, "latency_sec": 2.0, "tokens": 22},
        {"id": "q1", "answer": "A1", "error": "", "tok_per_sec": 11.0, "latency_sec": 1.0, "tokens": 11},
    ]
    results_b = [
        {"id": "q3", "answer": "B3", "error": "", "tok_per_sec": 13.0, "latency_sec": 3.0, "tokens": 33},
        {"id": "q2", "answer": "B2", "error": "", "tok_per_sec": 14.0, "latency_sec": 4.0, "tokens": 44},
        {"id": "q1", "answer": "B1", "error": "", "tok_per_sec": 15.0, "latency_sec": 5.0, "tokens": 55},
    ]
    nlp_rows = [
        {"id": "q3", "model_a_rouge1": 0.3, "model_b_rouge1": 0.4},
        {"id": "q1", "model_a_rouge1": 0.1, "model_b_rouge1": 0.2},
    ]
    judge_rows = [
        {"id": "q2", "score_model_a": 5, "score_model_b": 6, "winner": WINNER_GGUF, "reason": "r2",
         "rule_pass_model_a": True, "rule_pass_model_b": False},
        {"id": "q1", "score_model_a": 7, "score_model_b": 7, "winner": WINNER_TIE, "reason": "r1",
         "rule_pass_model_a": True, "rule_pass_model_b": True},
    ]
    rows = {r["id"]: r for r in er.join_run_rows(suite, results_a, results_b, nlp_rows, judge_rows)}
    assert set(rows) == {"q1", "q2", "q3"}
    # Every field lands on the RIGHT id regardless of source order/gaps:
    assert rows["q1"]["prompt"] == "P1" and rows["q1"]["model_a_answer"] == "A1" and rows["q1"]["model_b_answer"] == "B1"
    assert rows["q1"]["score_model_a"] == 7 and rows["q1"]["winner"] == WINNER_TIE
    assert rows["q2"]["model_a_answer"] == "A2" and rows["q2"]["model_b_answer"] == "B2"
    assert rows["q2"]["rule_pass_model_b"] is False and rows["q2"]["reason"] == "r2"
    assert rows["q3"]["model_a_answer"] is None and rows["q3"]["has_model_a"] is False  # gap -> None, not shifted
    assert rows["q3"]["model_b_answer"] == "B3" and rows["q3"]["model_a_rouge1"] == 0.3
    assert rows["q3"]["score_model_a"] is None and rows["q3"]["has_judge"] is False
    # Order follows the suite.
    assert [r["id"] for r in er.join_run_rows(suite, results_a, results_b, nlp_rows, judge_rows)] == ["q1", "q2", "q3"]


def test_join_run_rows_orphans_appended_and_duplicates_resolved(caplog):
    suite = [{"id": "q1", "prompt": "P1"}]
    results_a = [{"id": "q1", "answer": "A1"}, {"id": "q9", "answer": "A9"}]  # q9 orphan + duplicate
    results_a_dup = results_a + [{"id": "q1", "answer": "A1-last"}]
    rows = er.join_run_rows(suite, results_a_dup, None, None, None)
    assert [r["id"] for r in rows] == ["q1", "q9"]  # orphan appended (sorted), never dropped
    assert rows[0]["model_a_answer"] == "A1-last"  # duplicate: last occurrence wins
    assert rows[1]["prompt"] is None and rows[1]["has_model_a"] is True


def test_join_run_rows_single_mode_omits_b_columns():
    suite = [{"id": "q1", "prompt": "P1"}]
    rows = er.join_run_rows(suite, [{"id": "q1", "answer": "A1"}], None, None, None)
    assert "model_b_answer" not in rows[0] and "score_model_b" not in rows[0]


# --- ERROR badges (P1#9) + DRY metric helpers (P2#11) ---------------------------------------
def test_perf_metric_pairs_error_badge():
    ok_row = {"model_a_error": "", "model_a_tok_per_sec": 45.2, "model_a_latency_sec": 3.1, "model_a_tokens": 140}
    pairs = er.perf_metric_pairs(ok_row, "model_a")
    assert dict(pairs) == {"tok/s": "45.2", "latency (s)": "3.10", "tokens": "140"}
    err_row = dict(ok_row, model_a_error="CUDA OOM", model_a_tok_per_sec=0.0, model_a_latency_sec=0.0)
    bad_pairs = er.perf_metric_pairs(err_row, "model_a")
    assert all(value == er.ERROR_BADGE for _, value in bad_pairs)  # explicit ERROR, never 0.0
    assert er.ERROR_BADGE == "ERROR"


def test_summary_and_comparison_metric_helpers():
    block = {"rouge1_mean": 0.42, "rougeL_mean": 0.31, "em_mean": 0.05, "rule_pass_pct": 80.0,
             "tok_per_sec_mean": 45.2, "latency_sec_mean": 3.1, "tokens_mean": 140,
             "judge_score_mean": None, "error_count": 2}
    pairs = dict(er.summary_metric_pairs(block))
    assert pairs["ROUGE-1"] == "0.420" and pairs["Rule Pass %"] == "80.0"
    assert pairs["judge score"] == er.EM_DASH and pairs["errors"] == "2"
    assert er.summary_metric_pairs(None) == []
    bars = er.comparison_bar_pairs({"mean_a": 7.0, "mean_b": 8.0, "speed_a": 10.0, "speed_b": None,
                                    "latency_a": None, "latency_b": None})
    names = [p["name"] for p in bars]
    assert names == ["Judge Score (/10)", "Speed (tok/s)"]  # absent-both entries omitted
    assert bars[0]["max"] == 10.0


# --- Conditional filters (P1#8) ----------------------------------------------------------------
def _judged_ab_report(tmp_path) -> er.RunReport:
    """ab run judged with model A winning q1, model B winning q2/q3 + rule failures on both sides."""
    run_dir = _make_run(tmp_path / "rep_filters", erun.MODE_AB)
    import core.eval_judge as ejm
    orig_pair, orig_openai = ejm.evaluate_single_pair, ejm.OpenAI
    ejm.OpenAI = lambda **kw: object()
    state = {"n": 0}

    def varying_pair(client, judge_model, prompt, reference, ans_model_a, ans_model_b,
                     seed=42, label_a="Model A", label_b="Model B", reason_lang="tr"):
        state["n"] += 1
        if state["n"] == 1:
            return _pairwise_verdict(8, 4, winner="A")
        return _pairwise_verdict(4, 8, winner="B")

    ejm.evaluate_single_pair = varying_pair
    try:
        ejm.judge_run(run_dir, ej.JudgeConfig(source="cloud", model="gpt-judge-x", api_key="sk-test"))
    finally:
        ejm.evaluate_single_pair, ejm.OpenAI = orig_pair, orig_openai
    return er.load_run_report(run_dir)


def test_available_filters_winner_conditional_and_rule_symmetric(tmp_path):
    report = _judged_ab_report(tmp_path)
    filters = er.available_filters(report)
    # Judged + ab -> winner filter present with the values actually seen.
    assert set(filters["winner"]) == {WINNER_BASE, WINNER_GGUF}
    assert WINNER_TIE not in filters["winner"]  # no ties in this run
    # Rule-failure filters are SYMMETRIC (P1#8): q3 fails valid_json on model B...
    assert filters.get("rule_fail_model_b") is True
    # ...and model A fails nothing here -> its filter is absent.
    assert "rule_fail_model_a" not in filters
    assert filters["test_type"] == ["closed_qa", "constraint_stress", "open_qa"]


def test_available_filters_hidden_when_unjudged(tmp_path):
    run_dir = _make_run(tmp_path / "rep_unjudged", erun.MODE_AB)
    report = er.load_run_report(run_dir)
    assert not report.is_judged
    filters = er.available_filters(report)
    assert "winner" not in filters  # P1#8: no winner/tie filters without judge data


def test_available_filters_hidden_for_single_mode(tmp_path):
    run_dir = _make_run(tmp_path / "rep_single_filters", erun.MODE_SINGLE)
    import core.eval_judge as ejm
    orig, orig_openai = ejm._cloud_pointwise_verdict, ejm.OpenAI
    ejm.OpenAI = lambda **kw: object()
    ejm._cloud_pointwise_verdict = lambda client, model, item, lang: {
        "judge_model": "gpt-judge-x", "judge_kind": "cloud", "route_note": "",
        "score": 6, "reason": "ok",
        "judge_prompt_tokens": 1, "judge_completion_tokens": 1, "judge_total_tokens": 2,
    }
    try:
        ejm.judge_run(run_dir, ej.JudgeConfig(source="cloud", model="gpt-judge-x", api_key="sk-test"))
    finally:
        ejm._cloud_pointwise_verdict, ejm.OpenAI = orig, orig_openai
    report = er.load_run_report(run_dir)
    assert report.is_judged and not report.is_ab
    filters = er.available_filters(report)
    assert "winner" not in filters  # P1#8: judged but NOT ab -> still hidden
    # Single mode has no B side at all -> the B rule-failure filter can never appear.
    assert "rule_fail_model_b" not in filters
    # Model A passes every rule in this fixture -> the A rule-failure filter is absent too.
    assert "rule_fail_model_a" not in filters


def test_filter_rows_selection_semantics(tmp_path):
    report = _judged_ab_report(tmp_path)
    a_wins = er.filter_rows(report.rows, {"winner": [WINNER_BASE]})
    assert [r["id"] for r in a_wins] == ["q1"]
    b_wins = er.filter_rows(report.rows, {"winner": [WINNER_GGUF]})
    assert [r["id"] for r in b_wins] == ["q2", "q3"]
    rule_fail_b = er.filter_rows(report.rows, {"rule_fail_model_b": True})
    assert [r["id"] for r in rule_fail_b] == ["q3"]
    typed = er.filter_rows(report.rows, {"test_type": ["constraint_stress"]})
    assert [r["id"] for r in typed] == ["q3"]
    assert er.filter_rows(report.rows, None) == report.rows  # empty selection = no filtering
    # Winner selections are inert when the run has no judge data (P1#8).
    unjudged = er.load_run_report(_make_run(tmp_path / "rep_unjudged2", erun.MODE_AB))
    assert er.filter_rows(unjudged.rows, {"winner": [WINNER_BASE]}) == []  # nothing matches None winners


# --- Search & pagination (P1#6) ------------------------------------------------------------------
def test_search_rows_case_insensitive_over_fields(tmp_path):
    report = _judged_ab_report(tmp_path)
    assert [r["id"] for r in er.search_rows(report.rows, "CAPITAL")] == ["q1"]     # prompt
    assert [r["id"] for r in er.search_rows(report.rows, "answer_b_one")] == ["q1"]  # model B answer
    assert [r["id"] for r in er.search_rows(report.rows, "clearer")] == ["q1", "q2", "q3"]  # judge reason
    assert len(er.search_rows(report.rows, "")) == 3
    assert er.search_rows(report.rows, "zzz-no-match") == []


def test_paginate_rows_clamping_and_info():
    rows = [{"id": f"q{i}"} for i in range(10)]
    page_rows, info = er.paginate_rows(rows, page=2, page_size=4)
    assert [r["id"] for r in page_rows] == ["q4", "q5", "q6", "q7"]
    assert info == {"page": 2, "page_size": 4, "total": 10, "total_pages": 3}
    _, info_over = er.paginate_rows(rows, page=99, page_size=4)
    assert info_over["page"] == 3  # clamped into range
    _, info_zero = er.paginate_rows(rows, page=-5, page_size=0)
    assert info_zero["page"] == 1 and info_zero["page_size"] == 1  # both clamped
    empty_rows, empty_info = er.paginate_rows([], page=1, page_size=25)
    assert empty_rows == [] and empty_info["total_pages"] == 1


def test_review_rows_pipeline(tmp_path):
    report = _judged_ab_report(tmp_path)
    page_rows, page_info, available = er.review_rows(
        report, selection={"winner": [WINNER_GGUF]}, query="boiling", page=1, page_size=10
    )
    assert [r["id"] for r in page_rows] == ["q2"]  # B-win AND search hit
    assert page_info["total"] == 1
    assert "winner" in available


# --- core/analysis.py integration -----------------------------------------------------------------
def test_verdict_summary_ab_uses_analysis_and_meta_ci(tmp_path):
    report = _judged_ab_report(tmp_path)
    summary = er.build_verdict_summary(report)
    assert summary["state"] == "ok"
    stats = summary["stats"]
    assert stats["wins_a"] == 1 and stats["wins_b"] == 2
    assert stats["mean_a"] == pytest.approx((8 + 4 + 4) / 3, abs=0.01)
    assert stats["mean_b"] == pytest.approx((4 + 8 + 8) / 3, abs=0.01)
    # The CI handed to analysis comes from meta ab.judge_bootstrap_ci_95.
    meta_ci = report.summary_metrics["ab"]["judge_bootstrap_ci_95"]
    assert meta_ci is not None
    assert stats["ci"] == [float(meta_ci[0]), float(meta_ci[1])]
    assert summary["headline"] in ("a_better", "b_better", "tie")


def test_verdict_summary_single_pointwise_synthesis(tmp_path):
    run_dir = _make_run(tmp_path / "rep_single_verdict", erun.MODE_SINGLE)
    unjudged = er.load_run_report(run_dir)
    s0 = er.build_verdict_summary(unjudged)
    assert s0["state"] == "no_judge" and s0["stats"]["n_judged"] == 0

    import core.eval_judge as ejm
    orig, orig_openai = ejm._cloud_pointwise_verdict, ejm.OpenAI
    ejm.OpenAI = lambda **kw: object()
    scores = iter([9, 7, 8])
    ejm._cloud_pointwise_verdict = lambda client, model, item, lang: {
        "judge_model": "gpt-judge-x", "judge_kind": "cloud", "route_note": "",
        "score": next(scores), "reason": "ok",
        "judge_prompt_tokens": 1, "judge_completion_tokens": 1, "judge_total_tokens": 2,
    }
    try:
        ejm.judge_run(run_dir, ej.JudgeConfig(source="cloud", model="gpt-judge-x", api_key="sk-test"))
    finally:
        ejm._cloud_pointwise_verdict, ejm.OpenAI = orig, orig_openai
    report = er.load_run_report(run_dir)
    s1 = er.build_verdict_summary(report)
    assert s1["state"] == "ok" and s1["headline"] is None  # no A/B comparison fabricated
    assert s1["stats"]["n_judged"] == 3 and s1["stats"]["mean_a"] == 8.0


def test_verdict_card_html_ab_and_single(tmp_path):
    report = _judged_ab_report(tmp_path)
    card = er.build_verdict_card_html(report)
    assert "vcb-title" in card and "vcb-badge" in card          # title + judge badge
    assert "vcb-banner" in card                                   # winner banner line
    assert "gpt-judge-x" in card
    assert "vcb-mbox" in card and "vc-bar" in card                # score boxes + comparison bars
    assert "Judge API Token" in card or "Judge API" in card       # token note (ui labels)

    run_dir = _make_run(tmp_path / "rep_single_card", erun.MODE_SINGLE)
    single_card = er.build_verdict_card_html(er.load_run_report(run_dir))
    assert "vcb-title" in single_card
    # Unjudged single run degrades to the no_judge note (asset label), no crash.
    note = er.get_report_labels("tr")["card"]["no_judge"]
    assert note in single_card


def test_report_markdown_ab_and_single(tmp_path):
    report = _judged_ab_report(tmp_path)
    md = er.build_report_markdown(report)
    assert md.startswith("# Eval Lab — run_rep_filters")
    assert "org/model-a" in md and "org/model-b" in md  # report meta line
    assert "Judge Score (/10)" in md and "gpt-judge-x" in md
    assert md.count("|") >= 6  # A/B comparison table rendered

    run_dir = _make_run(tmp_path / "single_md", erun.MODE_SINGLE)
    md_single = er.build_report_markdown(er.load_run_report(run_dir))
    assert md_single.startswith("# Eval Lab — run_single_md")
    assert "Model B" in md_single  # meta line degrades to em-dash for single runs


def test_report_markdown_unjudged_note(tmp_path):
    run_dir = _make_run(tmp_path / "unjudged_md", erun.MODE_AB)
    md = er.build_report_markdown(er.load_run_report(run_dir))
    assert md.startswith("# Eval Lab — run_unjudged_md")
    # Unjudged: the analysis no_judge note is embedded (graceful, no fabricated verdict).
    assert "judge" in md.lower()
