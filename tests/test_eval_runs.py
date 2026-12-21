"""Unit tests for core/eval_runs.py (Eval Lab — Step 1 run data layer).

Coverage map (TASK_SPEC §5.2):

* ``build_meta`` / ``save_meta``: single & ab schemas and their invariants.
* v1 legacy normalization (``normalize_meta``) incl. input non-mutation.
* Defensive reads on missing/corrupt files (P0#1): ``load_meta``,
  ``read_run_artifact``, ``run_health``.
* Orphan detection & cleanup (P0#2): ``detect_orphans``, ``delete_all``,
  ``delete_run``, ``migrate_legacy_runs``.
* ``format_run_label`` (P1#7) and ``list_runs`` ordering/fields.
* Cross-run Polars summaries/leaderboards (Pillar 4): ``collect_summaries``,
  ``personal_leaderboard``, ``quantization_history``, ``regression_tracking``.

All filesystem work uses ``tmp_path`` — the real ``runs/eval`` is never touched.
"""
from __future__ import annotations

import copy
import json
import logging
import os
from datetime import datetime, timedelta
from pathlib import Path

os.environ.setdefault("POLARS_SKIP_CPU_CHECK", "1")

import pandas as pd
import polars as pl
import pytest

from core import data_engine as de
from core import eval_runs as er
from core.data_engine import write_jsonl


# --- Shared fixtures / helpers -------------------------------------------------

MODEL_A = {
    "label": "Qwen/Qwen3.5-9B",
    "short_name": "Qwen3.5-9B",
    "family_key": "qwen",
    "quant_label": "BF16",
    "param_count_b": 9.0,
    "source_type": "hf",
    "profile": {"specialty": "general"},
}
MODEL_B = {
    "label": "KTS-Bilge-9B-Sohbet-Q8_0.gguf",
    "short_name": "KTS-Bilge-9B-Sohbet-Q8_0",
    "family_key": "kts",
    "quant_label": "Q8_0",
    "param_count_b": 9.0,
    "source_type": "local",
    "profile": {},
}

# Real-world v1 meta.json shape (mirrors runs/eval/run_20261220_232551/meta.json).
V1_LEGACY_META = {
    "run_id": "run_20261220_232551",
    "created_at": "2026-12-20T23:28:52",
    "model_a_label": "Qwen/Qwen3.5-9B",
    "model_b_label": "KTS-Bilge-9B-Sohbet-Q8_0.gguf",
    "suite_summary": "Built-in (1/cat + Constraints + Hallucination, 16 Qs)",
    "judge_enabled": True,
    "judge_model": "gpt-6-luna",
    "judge_route_note": "",
    "num_questions": 16,
    "judge_prompt_tokens": 8738,
    "judge_completion_tokens": 3906,
    "judge_total_tokens": 12644,
    "judge_lang": "tr",
}


def _make_v2_run(
    runs_dir: Path,
    name: str,
    *,
    mode: str = "ab",
    model_a: dict | None = None,
    model_b: dict | None = None,
    created_at: str = "2026-12-21T12:00:00",
    judge_enabled: bool = False,
    summary_metrics: dict | None = None,
    suite_info: dict | None = None,
    artifacts: tuple[str, ...] | None = None,
    meta: dict | None = None,
) -> Path:
    """Create a run directory with meta.json (v2) plus artifact files."""
    run_dir = runs_dir / name
    run_dir.mkdir(parents=True, exist_ok=True)
    if artifacts is None:
        artifacts = er.REQUIRED_ARTIFACTS[mode]
    if model_b is None and mode == er.MODE_AB:
        model_b = MODEL_B  # ab runs always need a model B in tests
    if meta is None:
        if judge_enabled:
            judge_info = {
                "enabled": True,
                "kind": "pairwise" if mode == er.MODE_AB else "pointwise",
                "model": "test-judge",
            }
        else:
            judge_info = None
        meta = er.build_meta(
            mode,
            model_a if model_a is not None else MODEL_A,
            model_b if mode == er.MODE_AB else None,
            suite_info=suite_info,
            summary_metrics=summary_metrics,
            judge_info=judge_info,
            run_id=name,
            created_at=created_at,
            artifacts=list(artifacts),
        )
        er.save_meta(run_dir, meta)
    for artifact in artifacts:
        write_jsonl(
            [{"id": f"q{i}", "answer": f"a{i}", "tokens": 10 + i, "tok_per_sec": 40.0 + i} for i in range(2)],
            run_dir / artifact,
        )
    return run_dir


def _make_v1_run(
    runs_dir: Path,
    name: str,
    *,
    created_at: str = "2026-12-20T23:28:52",
    judge_enabled: bool = True,
    with_artifacts: bool = True,
) -> Path:
    """Create a legacy v1 run directory (meta written exactly like the old page)."""
    run_dir = runs_dir / name
    run_dir.mkdir(parents=True, exist_ok=True)
    meta = dict(V1_LEGACY_META)
    meta["run_id"] = name
    meta["created_at"] = created_at
    meta["judge_enabled"] = judge_enabled
    if not judge_enabled:
        meta["judge_model"] = "None"  # legacy placeholder written by the old page
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if with_artifacts:
        write_jsonl([{"id": "q0", "answer": "a0"}], run_dir / "suite.jsonl")
        write_jsonl([{"id": "q0", "answer": "a0"}], run_dir / "model_a.jsonl")
        write_jsonl([{"id": "q0", "answer": "a1"}], run_dir / "model_b.jsonl")
    return run_dir


def _make_orphan(runs_dir: Path, name: str, *, with_judge: bool = False) -> Path:
    """Create an orphan run folder (no meta.json), like runs/eval/run_20261220_224632."""
    run_dir = runs_dir / name
    run_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl([{"id": "q0", "prompt": "p0"}], run_dir / "suite.jsonl")
    if with_judge:
        write_jsonl([{"id": "q0", "score_base": 3, "score_gguf": 8, "winner": "GGUF_Finetuned"}], run_dir / "judge.jsonl")
    return run_dir


# --- build_meta: single & ab schemas ------------------------------------------------

def test_build_meta_single_schema():
    meta = er.build_meta(
        "single", MODEL_A, run_id="run_20261221_120000", created_at="2026-12-21T12:00:00",
        suite_info={"suite_id": "builtin_v2", "num_questions": 24, "seed": 42,
                    "test_types": ["dolly_validation"], "categories": ["closed_qa"]},
        summary_metrics={"model_a": {"rouge1_mean": 0.42, "rule_pass_pct": 80.0, "error_count": 0}},
    )
    assert meta["schema_version"] == er.SCHEMA_VERSION == 2
    assert meta["mode"] == "single"
    assert meta["run_id"] == "run_20261221_120000"
    assert meta["created_at"] == "2026-12-21T12:00:00"
    # Single-mode invariants (TASK_SPEC §2)
    assert meta["model_b"] is None
    assert meta["summary_metrics"]["model_b"] is None
    assert meta["summary_metrics"]["ab"] is None
    assert meta["artifacts"] == ["suite.jsonl", "model_a.jsonl"]
    # Model entry completed with schema defaults
    assert meta["model_a"]["label"] == "Qwen/Qwen3.5-9B"
    assert meta["model_a"]["profile"] == {"specialty": "general"}
    # Suite + summary blocks filled to full shape
    assert meta["suite"]["suite_id"] == "builtin_v2"
    assert meta["suite"]["num_questions"] == 24
    assert meta["summary_metrics"]["model_a"]["rouge1_mean"] == 0.42
    assert meta["summary_metrics"]["model_a"]["rougeL_mean"] is None
    assert meta["judge"]["enabled"] is False


def test_build_meta_ab_schema():
    meta = er.build_meta(
        "ab", MODEL_A, MODEL_B,
        suite_info={"suite_id": "builtin_v2", "num_questions": 16},
        summary_metrics={
            "model_a": {"rouge1_mean": 0.30},
            "model_b": {"rouge1_mean": 0.50},
            "ab": {"judge_score_diff": 1.2, "rouge1_diff": 0.2, "bootstrap_ci_95": [-0.3, 2.7]},
        },
        judge_info={"enabled": True, "kind": "pairwise", "model": "gpt-6-luna", "lang": "tr"},
        run_id="run_ab",
    )
    assert meta["mode"] == "ab"
    assert meta["model_b"]["label"] == "KTS-Bilge-9B-Sohbet-Q8_0.gguf"
    assert meta["artifacts"] == ["suite.jsonl", "model_a.jsonl", "model_b.jsonl"]
    assert meta["summary_metrics"]["model_b"]["rouge1_mean"] == 0.50
    assert meta["summary_metrics"]["ab"]["bootstrap_ci_95"] == [-0.3, 2.7]
    assert meta["judge"]["enabled"] is True
    assert meta["judge"]["kind"] == "pairwise"
    assert meta["judge"]["model"] == "gpt-6-luna"
    assert meta["judge"]["prompt_tokens"] == 0  # default
    # Auto-generated ids when not provided
    auto = er.build_meta("single", {"label": "m"})
    assert auto["run_id"].startswith("run_") and len(auto["run_id"]) == len("run_20261221_120000")
    assert "T" in auto["created_at"]


def test_build_meta_single_strips_model_b_artifact():
    meta = er.build_meta(
        "single", MODEL_A,
        artifacts=["suite.jsonl", "model_a.jsonl", "model_b.jsonl", "nlp.jsonl", "nlp.jsonl"],
    )
    assert meta["artifacts"] == ["suite.jsonl", "model_a.jsonl", "nlp.jsonl"]  # dedupe + strip


def test_build_meta_validations():
    with pytest.raises(ValueError):  # unknown mode
        er.build_meta("triple", MODEL_A, MODEL_B)
    with pytest.raises(ValueError):  # single must not carry model_b
        er.build_meta("single", MODEL_A, MODEL_B)
    with pytest.raises(ValueError):  # ab requires model_b
        er.build_meta("ab", MODEL_A)
    with pytest.raises(ValueError):  # model_a label required
        er.build_meta("single", {"short_name": "no-label"})
    with pytest.raises(ValueError):  # model_b label required in ab mode
        er.build_meta("ab", MODEL_A, {"short_name": "no-label"})
    with pytest.raises(TypeError):  # model_a must be a dict
        er.build_meta("single", "Qwen/Qwen3.5-9B")
    with pytest.raises(ValueError):  # path traversal in artifacts
        er.build_meta("single", MODEL_A, artifacts=["../evil.jsonl"])
    with pytest.raises(ValueError):  # pairwise judge is an ab-mode construct
        er.build_meta("single", MODEL_A, judge_info={"enabled": True, "kind": "pairwise"})
    with pytest.raises(ValueError):  # unknown judge kind
        er.build_meta("ab", MODEL_A, MODEL_B, judge_info={"enabled": True, "kind": "fuzzy"})


# --- save_meta / load_meta roundtrip -------------------------------------------------

def test_save_meta_roundtrip(tmp_path):
    meta = er.build_meta("ab", MODEL_A, MODEL_B, run_id="run_rt", created_at="2026-12-21T12:00:00")
    run_dir = tmp_path / "run_rt"
    er.save_meta(run_dir, meta)  # also creates the parent directory
    assert (run_dir / "meta.json").is_file()
    assert er.load_meta(run_dir) == meta
    # Overwrite works and leaves no temp files behind (atomic replace)
    meta["mode"] = "ab"
    meta["judge"]["enabled"] = True
    er.save_meta(run_dir, meta)
    assert er.load_meta(run_dir) == meta
    assert [p.name for p in run_dir.iterdir()] == ["meta.json"]


def test_save_meta_rejects_non_dict(tmp_path):
    with pytest.raises(TypeError):
        er.save_meta(tmp_path / "run_x", ["not", "a", "dict"])


def test_save_meta_is_json_safe(tmp_path):
    meta = er.build_meta("single", MODEL_A, run_id="run_nan",
                         summary_metrics={"model_a": {"rouge1_mean": 0.1}})
    meta["summary_metrics"]["model_a"]["rouge1_mean"] = float("nan")
    run_dir = tmp_path / "run_nan"
    er.save_meta(run_dir, meta)  # must not raise; NaN -> null
    raw = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    assert raw["summary_metrics"]["model_a"]["rouge1_mean"] is None


# --- normalize_meta: v1 legacy adapter ------------------------------------------------

def test_normalize_v1_legacy_maps_to_v2():
    normalized = er.normalize_meta(V1_LEGACY_META)
    assert normalized["schema_version"] == 2
    assert normalized["mode"] == "ab"
    assert normalized["run_id"] == "run_20261220_232551"
    assert normalized["created_at"] == "2026-12-20T23:28:52"
    assert normalized["model_a"]["label"] == "Qwen/Qwen3.5-9B"
    assert normalized["model_a"]["quant_label"] is None  # v1 did not record quant
    assert normalized["model_a"]["profile"] == {}
    assert normalized["model_b"]["label"] == "KTS-Bilge-9B-Sohbet-Q8_0.gguf"
    assert normalized["suite"]["num_questions"] == 16
    assert normalized["suite"]["suite_id"] is None
    assert normalized["suite"]["suite_summary"] == V1_LEGACY_META["suite_summary"]  # preserved
    assert normalized["summary_metrics"] == {"model_a": None, "model_b": None, "ab": None}
    assert normalized["judge"] == {
        "enabled": True,
        "kind": "pairwise",  # v1 judged pairwise A/B
        "model": "gpt-6-luna",
        "lang": "tr",
        "route_note": "",
        "prompt_tokens": 8738,
        "completion_tokens": 3906,
        "total_tokens": 12644,
    }
    assert normalized["artifacts"] == []  # v1 declares none; disk is authoritative


def test_normalize_v1_without_model_b_is_single():
    v1 = {k: v for k, v in V1_LEGACY_META.items() if k != "model_b_label"}
    normalized = er.normalize_meta(v1)
    assert normalized["mode"] == "single"
    assert normalized["model_b"] is None


def test_normalize_v1_judge_disabled_clears_model_placeholder():
    v1 = dict(V1_LEGACY_META, judge_enabled=False, judge_model="None")
    normalized = er.normalize_meta(v1)
    assert normalized["judge"]["enabled"] is False
    assert normalized["judge"]["model"] is None
    assert normalized["judge"]["kind"] is None


def test_normalize_does_not_mutate_input():
    snapshot = copy.deepcopy(V1_LEGACY_META)
    er.normalize_meta(V1_LEGACY_META)
    assert V1_LEGACY_META == snapshot


def test_normalize_v2_fills_missing_keys():
    minimal = {"schema_version": 2, "run_id": "run_min", "mode": "single", "model_a": {"label": "m"}}
    normalized = er.normalize_meta(minimal)
    assert normalized["schema_version"] == 2
    assert normalized["suite"] == {"suite_id": None, "suite_source": None, "sample_mode": None,
                                   "seed": None, "num_questions": None, "test_types": [], "categories": []}
    assert normalized["summary_metrics"] == {"model_a": None, "model_b": None, "ab": None}
    assert normalized["judge"]["enabled"] is False
    assert normalized["artifacts"] == []
    assert normalized["model_a"]["short_name"] is None


def test_normalize_v2_single_enforces_invariants():
    broken = {
        "schema_version": 2,
        "mode": "single",
        "model_a": {"label": "m"},
        "model_b": {"label": "n"},  # must not survive single-mode normalization
        "artifacts": ["suite.jsonl", "model_a.jsonl", "model_b.jsonl"],
        "summary_metrics": {"model_b": {"rouge1_mean": 0.5}, "ab": {"rouge1_diff": 0.1}},
    }
    normalized = er.normalize_meta(broken)
    assert normalized["model_b"] is None
    assert "model_b.jsonl" not in normalized["artifacts"]
    assert normalized["summary_metrics"]["model_b"] is None
    assert normalized["summary_metrics"]["ab"] is None


def test_normalize_tolerates_bad_values():
    raw = {
        "schema_version": 2,
        "run_id": "r",
        "mode": "ab",
        "model_a": {"label": "M"},
        "model_b": {"label": "N"},
        "suite": {"num_questions": "abc", "test_types": "single_string"},
        "judge": {"enabled": 1, "prompt_tokens": "xx", "kind": "bogus"},
        "summary_metrics": {"model_a": "nope"},
        "artifacts": "suite.jsonl",  # not a list
    }
    normalized = er.normalize_meta(raw)  # must not raise
    assert normalized["suite"]["num_questions"] is None
    assert normalized["suite"]["test_types"] == ["single_string"]
    assert normalized["judge"]["enabled"] is True
    assert normalized["judge"]["prompt_tokens"] == 0
    assert normalized["judge"]["kind"] is None
    assert normalized["summary_metrics"]["model_a"] is None
    assert normalized["artifacts"] == []


def test_normalize_infers_missing_mode():
    no_mode = {"schema_version": 2, "model_a": {"label": "M"}}
    assert er.normalize_meta(no_mode)["mode"] == "single"
    with_b = {"schema_version": 2, "model_a": {"label": "M"}, "model_b": {"label": "N"}}
    assert er.normalize_meta(with_b)["mode"] == "ab"


def test_normalize_rejects_non_dict():
    with pytest.raises(TypeError):
        er.normalize_meta(["not", "a", "dict"])


# --- load_meta: defensive reads (P0#1) --------------------------------------------------

def test_load_meta_missing_dir_returns_none(tmp_path):
    assert er.load_meta(tmp_path / "does_not_exist") is None


def test_load_meta_missing_file_returns_none(tmp_path):
    run_dir = tmp_path / "run_20261221_120000"
    run_dir.mkdir()
    assert er.load_meta(run_dir) is None


def test_load_meta_corrupt_json_returns_none(tmp_path):
    run_dir = tmp_path / "run_corrupt"
    run_dir.mkdir()
    (run_dir / "meta.json").write_text("{ this is not valid JSON", encoding="utf-8")
    assert er.load_meta(run_dir) is None


def test_load_meta_non_object_json_returns_none(tmp_path):
    run_dir = tmp_path / "run_list"
    run_dir.mkdir()
    (run_dir / "meta.json").write_text("[1, 2, 3]", encoding="utf-8")
    assert er.load_meta(run_dir) is None


def test_load_meta_v1_file_returns_normalized_v2(tmp_path):
    run_dir = _make_v1_run(tmp_path, "run_20261220_232551")
    meta = er.load_meta(run_dir)
    assert meta is not None
    assert meta["schema_version"] == 2
    assert meta["mode"] == "ab"
    assert meta["judge"]["model"] == "gpt-6-luna"
    # The on-disk file itself is NOT rewritten (read-only adapter)
    raw = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    assert "schema_version" not in raw
    assert raw["model_a_label"] == "Qwen/Qwen3.5-9B"


# --- read_run_artifact: defensive reads + legacy aliasing (P0#1) ------------------------

LEGACY_ROW = {
    "id": "q0",
    "base_rouge1": 0.1,
    "gguf_rouge1": 0.5,
    "base_em": 0.0,
    "gguf_em": 1.0,
    "score_base": 3,
    "score_gguf": 8,
    "rule_pass_base": True,
    "rule_pass_gguf": False,
    "winner": "GGUF_Finetuned",
}


@pytest.mark.parametrize("engine", ["polars", "pandas"])
def test_read_run_artifact_engines(tmp_path, engine):
    run_dir = _make_v2_run(tmp_path, "run_20261221_120000")
    df = er.read_run_artifact(run_dir, "model_a.jsonl", engine)
    assert df is not None
    assert isinstance(df, pl.DataFrame if engine == "polars" else pd.DataFrame)
    length = df.height if engine == "polars" else len(df)
    assert length == 2
    assert "id" in list(df.columns)


def test_read_run_artifact_missing_returns_none(tmp_path):
    run_dir = _make_v2_run(tmp_path, "run_20261221_120000")
    assert er.read_run_artifact(run_dir, "judge.jsonl") is None


@pytest.mark.parametrize("engine", ["polars", "pandas"])
@pytest.mark.parametrize("content", ["not json at all\n", '{"broken": \n'])
def test_read_run_artifact_corrupt_returns_none(tmp_path, engine, content):
    run_dir = tmp_path / "run_corrupt"
    run_dir.mkdir()
    (run_dir / "suite.jsonl").write_text(content, encoding="utf-8")
    assert er.read_run_artifact(run_dir, "suite.jsonl", engine) is None


@pytest.mark.parametrize("engine", ["polars", "pandas"])
def test_read_run_artifact_empty_returns_none(tmp_path, engine):
    run_dir = tmp_path / "run_empty"
    run_dir.mkdir()
    (run_dir / "suite.jsonl").write_text("", encoding="utf-8")
    assert er.read_run_artifact(run_dir, "suite.jsonl", engine) is None


# --- read_jsonl: Python-parsed NDJSON (post-CUDA segfault fix, 2026-12-21) -----------------
# faulthandler caught the exact crash: read_run_artifact -> read_jsonl -> pl.read_ndjson
# -> Windows access violation right after a torch/CUDA run. The eager path now parses
# line-by-line with stdlib json.loads; these tests pin that contract (blank/malformed
# lines skipped, valid rows kept, native reader never called).

def test_read_jsonl_never_calls_polars_native_ndjson(tmp_path, monkeypatch):
    """Regression guard: the native Rust NDJSON reader must not be on the eager path."""
    p = tmp_path / "rows.jsonl"
    p.write_text('{"a": 1}\n{"a": 2}\n', encoding="utf-8")

    def _boom(*args, **kwargs):
        raise AssertionError("pl.read_ndjson must not be used (post-CUDA access violation)")

    monkeypatch.setattr(pl, "read_ndjson", _boom)
    monkeypatch.setattr(pd, "read_json", _boom)  # pandas path also builds from parsed rows
    assert de.read_jsonl(p, "polars").height == 2
    assert len(de.read_jsonl(p, "pandas")) == 2


def test_read_jsonl_skips_blank_and_malformed_lines(tmp_path):
    p = tmp_path / "mixed.jsonl"
    p.write_text(
        "\n"                        # blank line
        '{"id": "q1", "score": 3}\n'
        "   \n"                     # whitespace-only line
        "{not valid json\n"         # malformed JSON
        '{"id": "q2", "score": 8}\n'
        "[1, 2, 3]\n"               # valid JSON but not an object
        "42\n"                      # valid JSON scalar
        "\n",
        encoding="utf-8",
    )
    rp = de.read_jsonl(p, "polars")
    assert isinstance(rp, pl.DataFrame)
    assert rp.height == 2
    assert rp.columns == ["id", "score"]
    assert rp["id"].to_list() == ["q1", "q2"]
    assert rp["score"].to_list() == [3, 8]

    rd = de.read_jsonl(p, "pandas")
    assert len(rd) == 2
    assert list(rd["id"]) == ["q1", "q2"]


def test_read_jsonl_empty_and_all_malformed_files(tmp_path):
    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")
    assert de.read_jsonl(empty, "polars").height == 0
    assert len(de.read_jsonl(empty, "pandas")) == 0

    blanks = tmp_path / "blanks.jsonl"
    blanks.write_text("\n\n  \n\t\n", encoding="utf-8")
    assert de.read_jsonl(blanks, "polars").height == 0
    assert len(de.read_jsonl(blanks, "pandas")) == 0

    garbage = tmp_path / "garbage.jsonl"
    garbage.write_text("not json\n{broken\n[[[\n", encoding="utf-8")
    assert de.read_jsonl(garbage, "polars").height == 0
    assert len(de.read_jsonl(garbage, "pandas")) == 0


def test_read_jsonl_defensive_skip_logs_warning(tmp_path, caplog):
    p = tmp_path / "noisy.jsonl"
    p.write_text('{"id": "q1"}\n{oops\n', encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="core.data_engine"):
        df = de.read_jsonl(p, "polars")
    assert df.height == 1
    assert "malformed" in caplog.text


def test_read_run_artifact_partial_corruption_keeps_valid_rows(tmp_path):
    """Partially corrupt artifacts yield their valid rows (P0#1 defensive read via
    the new Python parser) instead of None; all-corrupt stays None (above)."""
    run_dir = _make_v2_run(tmp_path, "run_partial_corrupt", mode=er.MODE_SINGLE)
    path = run_dir / er.ARTIFACT_MODEL_A
    good_lines = path.read_text(encoding="utf-8").splitlines()
    assert len(good_lines) == 2  # the fixture wrote 2 real rows
    path.write_text(good_lines[0] + "\n{corrupt\n\n" + good_lines[1] + "\n", encoding="utf-8")
    df = er.read_run_artifact(run_dir, er.ARTIFACT_MODEL_A)
    assert df is not None and df.height == 2


@pytest.mark.parametrize("engine", ["polars", "pandas"])
def test_read_run_artifact_aliases_legacy_columns(tmp_path, engine):
    run_dir = tmp_path / "run_v1"
    run_dir.mkdir()
    write_jsonl([LEGACY_ROW], run_dir / "nlp.jsonl")
    df = er.read_run_artifact(run_dir, "nlp.jsonl", engine)
    assert df is not None
    columns = list(df.columns)
    # base_* -> model_a_*, gguf_* -> model_b_*, *_base -> *_model_a, *_gguf -> *_model_b
    assert "model_a_rouge1" in columns and "model_b_rouge1" in columns
    assert "model_a_em" in columns and "model_b_em" in columns
    assert "score_model_a" in columns and "score_model_b" in columns
    assert "rule_pass_model_a" in columns and "rule_pass_model_b" in columns
    assert "base_rouge1" not in columns and "score_base" not in columns
    assert "id" in columns and "winner" in columns  # untouched
    values = (df.to_dicts() if engine == "polars" else df.to_dict("records"))[0]
    assert values["model_a_rouge1"] == 0.1
    assert values["model_b_rouge1"] == 0.5
    assert values["score_model_a"] == 3
    assert values["winner"] == "GGUF_Finetuned"


@pytest.mark.parametrize("bad_name", ["../evil.jsonl", "sub/suite.jsonl", "..\\suite.jsonl", "", "."])
def test_read_run_artifact_invalid_name_raises(tmp_path, bad_name):
    with pytest.raises(ValueError):
        er.read_run_artifact(tmp_path, bad_name)


def test_read_run_artifact_invalid_engine_raises(tmp_path):
    with pytest.raises(ValueError):
        er.read_run_artifact(tmp_path, "suite.jsonl", engine="bogus")


# --- run_health (P0#1) -------------------------------------------------------------------

def test_run_health_healthy_ab_run(tmp_path):
    run_dir = _make_v2_run(tmp_path, "run_20261221_120000", judge_enabled=True)
    write_jsonl([{"id": "q0", "score_base": 3, "score_gguf": 8}], run_dir / "judge.jsonl")
    health = er.run_health(run_dir)
    assert health.exists and health.has_meta and health.is_healthy
    assert not health.is_orphan and not health.meta_corrupt
    assert health.mode == "ab"
    assert health.missing_required == []
    assert health.corrupt_artifacts == []
    assert set(health.artifacts_present) == {"suite.jsonl", "model_a.jsonl", "model_b.jsonl", "judge.jsonl"}


def test_run_health_orphan_missing_meta(tmp_path):
    run_dir = _make_orphan(tmp_path, "run_20261220_224632")
    health = er.run_health(run_dir)
    assert health.exists
    assert health.is_orphan and not health.has_meta and not health.meta_corrupt
    assert health.meta is None and health.mode is None
    assert health.artifacts_present == ["suite.jsonl"]
    assert not health.is_healthy


def test_run_health_corrupt_meta_is_orphan(tmp_path):
    run_dir = tmp_path / "run_corrupt_meta"
    run_dir.mkdir()
    (run_dir / "meta.json").write_text("{oops", encoding="utf-8")
    health = er.run_health(run_dir)
    assert health.is_orphan and health.meta_corrupt
    assert not health.has_meta


def test_run_health_missing_required_artifact(tmp_path):
    run_dir = _make_v2_run(tmp_path, "run_partial", mode="ab", artifacts=("suite.jsonl", "model_a.jsonl"))
    health = er.run_health(run_dir)
    assert health.exists and health.has_meta
    assert not health.is_orphan
    assert health.missing_required == ["model_b.jsonl"]
    assert not health.is_healthy


def test_run_health_single_mode_missing_model_a(tmp_path):
    run_dir = _make_v2_run(tmp_path, "run_single_partial", mode="single", artifacts=("suite.jsonl",))
    health = er.run_health(run_dir)
    assert health.mode == "single"
    assert health.missing_required == ["model_a.jsonl"]


def test_run_health_corrupt_artifact_detected(tmp_path):
    run_dir = _make_v2_run(tmp_path, "run_corrupt_artifact")
    (run_dir / "model_a.jsonl").write_text("{broken json\n", encoding="utf-8")
    health = er.run_health(run_dir)
    assert health.has_meta and not health.is_orphan
    assert health.corrupt_artifacts == ["model_a.jsonl"]
    assert not health.is_healthy


def test_run_health_nonexistent_dir(tmp_path):
    health = er.run_health(tmp_path / "nope")
    assert not health.exists and not health.is_orphan and health.meta is None


# --- detect_orphans (P0#2) -----------------------------------------------------------------

def test_detect_orphans_finds_missing_and_corrupt(tmp_path):
    _make_v2_run(tmp_path, "run_20261221_120000")            # healthy
    _make_v1_run(tmp_path, "run_20261220_232551")             # legacy but usable
    orphan = _make_orphan(tmp_path, "run_20261220_224632")    # no meta.json
    corrupt = tmp_path / "run_20261219_000000"
    corrupt.mkdir()
    (corrupt / "meta.json").write_text("not json", encoding="utf-8")  # corrupt meta
    (tmp_path / "misc").mkdir()                                # not a run -> ignored
    (tmp_path / "notes.txt").write_text("x", encoding="utf-8")  # not a dir -> ignored
    orphans = er.detect_orphans(tmp_path)
    assert orphans == [corrupt, orphan]  # sorted by path


def test_detect_orphans_missing_or_empty_dir(tmp_path):
    assert er.detect_orphans(tmp_path / "nope") == []
    empty = tmp_path / "empty"
    empty.mkdir()
    assert er.detect_orphans(empty) == []


# --- list_runs & format_run_label (P1#7) ---------------------------------------------------

def test_list_runs_sorted_newest_first_with_fields(tmp_path):
    # Orphans carry an mtime-based created_at ("now"), so dated runs are placed
    # relative to the test clock to keep the expected order deterministic.
    now = datetime.now()
    t_ab = (now - timedelta(hours=1)).isoformat(timespec="seconds")
    t_single = (now - timedelta(hours=2)).isoformat(timespec="seconds")
    t_legacy = (now - timedelta(hours=3)).isoformat(timespec="seconds")
    _make_v2_run(
        tmp_path, "run_ab_new", mode="ab", judge_enabled=True,
        created_at=t_ab, suite_info={"num_questions": 24},
    )
    _make_v2_run(tmp_path, "run_single_mid", mode="single", created_at=t_single)
    _make_v1_run(tmp_path, "run_legacy_old", created_at=t_legacy)
    _make_orphan(tmp_path, "run_orphan_now")  # mtime = now -> sorts first
    infos = er.list_runs(tmp_path)
    assert [i.name for i in infos] == [
        "run_orphan_now", "run_ab_new", "run_single_mid", "run_legacy_old",
    ]
    orphan, ab, single, legacy = infos
    assert (ab.mode, ab.is_orphan, ab.is_judged) == ("ab", False, True)
    assert ab.label_a == "Qwen/Qwen3.5-9B" and ab.quant_a == "BF16"
    assert ab.label_b == "KTS-Bilge-9B-Sohbet-Q8_0.gguf" and ab.quant_b == "Q8_0"
    assert ab.num_questions == 24 and ab.schema_version == 2
    assert single.mode == "single" and single.is_judged is False and single.label_b is None
    assert legacy.mode == "ab" and legacy.is_judged is True and legacy.schema_version == 2
    assert orphan.is_orphan and orphan.meta is None and orphan.mode is None
    assert orphan.created_at  # mtime fallback keeps the label informative


def test_list_runs_can_hide_orphans(tmp_path):
    _make_v2_run(tmp_path, "run_20261221_120000")
    _make_orphan(tmp_path, "run_20261220_224632")
    assert [i.name for i in er.list_runs(tmp_path, include_orphans=False)] == ["run_20261221_120000"]
    assert len(er.list_runs(tmp_path)) == 2


def test_list_runs_missing_dir(tmp_path):
    assert er.list_runs(tmp_path / "nope") == []


def test_format_run_label_ab_judged():
    info = er.RunInfo(
        path=Path("runs/eval/run_x"), name="run_x", mode="ab", is_judged=True,
        created_at="2026-12-21T12:00:00",
        label_a="Qwen/Qwen3.5-9B", quant_a="BF16",
        label_b="KTS-Bilge-9B-Sohbet-Q8_0.gguf", quant_b="Q8_0",
    )
    label = er.format_run_label(info)
    assert label.startswith("2026-12-21 12:00")
    assert "Qwen/Qwen3.5-9B (BF16)" in label
    assert "KTS-Bilge-9B-Sohbet-Q8_0.gguf (Q8_0)" in label
    assert "[A/B]" in label and "[Judged]" in label
    assert " vs " in label


def test_format_run_label_single_not_judged():
    info = er.RunInfo(
        path=Path("runs/eval/run_s"), name="run_s", mode="single",
        created_at="2026-12-21T10:00:00", label_a="Qwen/Qwen3.5-9B",
    )
    label = er.format_run_label(info)
    assert "[Single]" in label and "[Judged]" not in label and "vs" not in label
    assert "Qwen/Qwen3.5-9B" in label  # no quant recorded -> plain name


def test_format_run_label_orphan():
    info = er.RunInfo(path=Path("runs/eval/run_o"), name="run_o", is_orphan=True, created_at=None)
    label = er.format_run_label(info)
    assert "Unknown run" in label and "[Orphan]" in label
    assert "2026-12-20 22:46" not in label  # no name/date info available here


def test_format_run_label_date_falls_back_to_run_name():
    info = er.RunInfo(path=Path("runs/eval/run_20261220_224632"), name="run_20261220_224632",
                      is_orphan=True, created_at=None)
    label = er.format_run_label(info)
    assert label.startswith("2026-12-20 22:46")  # parsed from the folder name
    assert "[Orphan]" in label


# --- Deletion & migration (P0#2) ----------------------------------------------------------

def test_delete_run_removes_dir(tmp_path):
    run_dir = _make_v2_run(tmp_path, "run_x")
    er.delete_run(run_dir)
    assert not run_dir.exists()


def test_delete_run_missing_dir_is_noop(tmp_path):
    er.delete_run(tmp_path / "ghost")  # must not raise


def test_delete_all_with_orphans(tmp_path):
    runs = tmp_path / "runs"
    runs.mkdir()
    _make_v2_run(runs, "run_20261221_120000")
    _make_v1_run(runs, "run_20261220_232551")
    _make_orphan(runs, "run_20261220_224632")
    (runs / "misc").mkdir()                                        # not a run -> kept
    (runs / "judge_runs.jsonl").write_text("{}", encoding="utf-8")  # not a dir -> kept
    deleted = er.delete_all(runs)
    assert deleted == 3
    assert sorted(p.name for p in runs.iterdir()) == ["judge_runs.jsonl", "misc"]


def test_delete_all_can_keep_orphans(tmp_path):
    runs = tmp_path / "runs"
    runs.mkdir()
    _make_v2_run(runs, "run_20261221_120000")
    _make_v1_run(runs, "run_20261220_232551")
    _make_orphan(runs, "run_20261220_224632")
    deleted = er.delete_all(runs, include_orphans=False)
    assert deleted == 2
    remaining = {p.name for p in runs.iterdir()}
    assert remaining == {"run_20261220_224632"}


def test_delete_all_missing_dir_returns_zero(tmp_path):
    assert er.delete_all(tmp_path / "nope") == 0


def test_migrate_legacy_runs_moves_run_folders(tmp_path):
    legacy = tmp_path / "runs"
    runs = legacy / "eval"
    legacy.mkdir()
    with_meta = legacy / "run_20261201_101010"
    with_meta.mkdir()
    (with_meta / "meta.json").write_text(json.dumps(V1_LEGACY_META), encoding="utf-8")
    orphan = legacy / "run_20261202_111111"
    orphan.mkdir()
    (orphan / "suite.jsonl").write_text('{"id": "q0"}\n', encoding="utf-8")
    (legacy / "arena").mkdir()                                            # ignored
    (legacy / "judge_runs.jsonl").write_text("{}", encoding="utf-8")       # ignored (file)
    dest = runs / "run_20261201_101010"
    dest.mkdir(parents=True)                                              # collision -> skip
    (dest / "meta.json").write_text("{}", encoding="utf-8")
    er.migrate_legacy_runs(runs_dir=runs, legacy_dir=legacy)
    assert (runs / "run_20261202_111111").is_dir()  # orphan moved too (becomes visible/cleanable)
    assert not orphan.exists()
    assert with_meta.exists()                                             # collision keeps source
    assert (dest / "meta.json").read_text(encoding="utf-8") == "{}"       # destination untouched
    assert (legacy / "arena").is_dir()
    assert (legacy / "judge_runs.jsonl").is_file()


def test_migrate_legacy_runs_missing_dirs_is_noop(tmp_path):
    er.migrate_legacy_runs(runs_dir=tmp_path / "a", legacy_dir=tmp_path / "b")  # must not raise
    assert not (tmp_path / "a").exists()


# --- collect_summaries (Pillar 4) ----------------------------------------------------------

def test_collect_summaries_mixed_runs(tmp_path):
    _make_v2_run(
        tmp_path, "run_20261221_120000", mode="ab", judge_enabled=True,
        created_at="2026-12-21T12:00:00",
        suite_info={"suite_id": "builtin_v2", "num_questions": 24,
                    "test_types": ["dolly_validation"], "categories": ["closed_qa"]},
        summary_metrics={
            "model_a": {"rouge1_mean": 0.30, "rule_pass_pct": 70.0, "tok_per_sec_mean": 40.0,
                        "judge_score_mean": 6.0, "error_count": 1},
            "model_b": {"rouge1_mean": 0.50, "rule_pass_pct": 90.0, "tok_per_sec_mean": 60.0,
                        "judge_score_mean": 8.5, "error_count": 0},
            "ab": {"judge_score_diff": 2.5, "rouge1_diff": 0.2, "rule_pass_diff_pct": 20.0,
                   "bootstrap_ci_95": [-0.3, 2.7]},
        },
    )
    _make_v2_run(tmp_path, "run_20261221_100000", mode="single", created_at="2026-12-21T10:00:00",
                 suite_info={"suite_id": "single_v2", "num_questions": 8})
    _make_v1_run(tmp_path, "run_20261220_232551")
    _make_orphan(tmp_path, "run_20261220_224632")
    df = er.collect_summaries(tmp_path)
    assert df.columns == list(er._SUMMARY_SCHEMA.keys())
    assert df.height == 4
    by_run = {row["run_id"]: row for row in df.to_dicts()}
    ab = by_run["run_20261221_120000"]
    assert ab["mode"] == "ab" and ab["is_judged"] is True and ab["is_orphan"] is False
    assert ab["model_a_quant"] == "BF16"
    assert ab["model_b_label"] == "KTS-Bilge-9B-Sohbet-Q8_0.gguf"
    assert ab["bootstrap_ci_lo"] == pytest.approx(-0.3)
    assert ab["bootstrap_ci_hi"] == pytest.approx(2.7)
    assert ab["judge_score_diff"] == pytest.approx(2.5)
    assert ab["num_questions"] == 24 and ab["test_types"] == ["dolly_validation"]
    single = by_run["run_20261221_100000"]
    assert single["mode"] == "single" and single["model_b_label"] is None
    assert single["judge_enabled"] is False and single["rouge1_mean_a"] is None
    legacy = by_run["run_20261220_232551"]
    assert legacy["model_a_label"] == "Qwen/Qwen3.5-9B"
    assert legacy["judge_enabled"] is True and legacy["judge_model"] == "gpt-6-luna"
    assert legacy["num_questions"] == 16 and legacy["schema_version"] == 2
    orphan = by_run["run_20261220_224632"]
    assert orphan["is_orphan"] is True and orphan["mode"] is None
    assert orphan["model_a_label"] is None and orphan["rouge1_mean_a"] is None


def test_collect_summaries_empty_and_missing_dir(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    df = er.collect_summaries(empty)
    assert df.height == 0
    assert df.columns == list(er._SUMMARY_SCHEMA.keys())
    assert er.collect_summaries(tmp_path / "nope").height == 0


# --- personal_leaderboard (Pillar 4) --------------------------------------------------------

def test_personal_leaderboard_ranks_models(tmp_path):
    _make_v2_run(
        tmp_path, "run_ab", mode="ab", created_at="2026-12-20T10:00:00",
        summary_metrics={
            "model_a": {"judge_score_mean": 6.0, "rouge1_mean": 0.40, "rule_pass_pct": 70.0,
                        "tok_per_sec_mean": 40.0},
            "model_b": {"judge_score_mean": 8.5, "rouge1_mean": 0.60, "rule_pass_pct": 90.0,
                        "tok_per_sec_mean": 60.0},
        },
    )
    _make_v2_run(
        tmp_path, "run_single_kts", mode="single", created_at="2026-12-21T10:00:00",
        model_a=MODEL_B,
        summary_metrics={"model_a": {"judge_score_mean": 7.0, "rouge1_mean": 0.55,
                                     "rule_pass_pct": 85.0, "tok_per_sec_mean": 55.0}},
    )
    _make_v2_run(
        tmp_path, "run_single_nojudge", mode="single", created_at="2026-12-21T11:00:00",
        model_a={"label": "NoJudge-4B", "quant_label": "Q4_K_M"},
    )
    lb = er.personal_leaderboard(er.collect_summaries(tmp_path))
    assert lb.columns == list(er._LEADERBOARD_SCHEMA.keys())
    assert lb.height == 3
    rows = lb.to_dicts()
    # KTS appears as model B in the ab run AND as model A in the single run -> ranked on both
    assert rows[0]["model"] == "KTS-Bilge-9B-Sohbet-Q8_0.gguf"
    assert rows[0]["n_runs"] == 2
    assert rows[0]["best_judge_score"] == pytest.approx(8.5)
    assert rows[0]["mean_rouge1"] == pytest.approx(0.575)
    assert rows[0]["first_seen"] == "2026-12-20T10:00:00"
    assert rows[0]["last_seen"] == "2026-12-21T10:00:00"
    assert rows[1]["model"] == "Qwen/Qwen3.5-9B"
    assert rows[1]["best_judge_score"] == pytest.approx(6.0)
    # Model without judge scores sorts last (nulls_last)
    assert rows[2]["model"] == "NoJudge-4B"
    assert rows[2]["best_judge_score"] is None
    assert [r["rank"] for r in rows] == [1, 2, 3]


def test_personal_leaderboard_empty(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    lb = er.personal_leaderboard(er.collect_summaries(empty))
    assert lb.height == 0
    assert lb.columns == list(er._LEADERBOARD_SCHEMA.keys())


def test_personal_leaderboard_rejects_bad_input():
    with pytest.raises(TypeError):
        er.personal_leaderboard(pd.DataFrame([{"a": 1}]))
    with pytest.raises(ValueError):
        er.personal_leaderboard(pl.DataFrame({"run_id": ["x"]}))


# --- quantization_history (Pillar 4) ---------------------------------------------------------

def test_quantization_history_groups_quant_variants(tmp_path):
    _make_v2_run(
        tmp_path, "run_bf16", mode="single", created_at="2026-12-20T10:00:00",
        model_a={"label": "Qwen/Qwen3.5-9B", "family_key": "qwen", "quant_label": "BF16",
                 "param_count_b": 9.0},
        summary_metrics={"model_a": {"judge_score_mean": 8.0, "rouge1_mean": 0.5,
                                     "rule_pass_pct": 80.0, "tok_per_sec_mean": 45.0}},
    )
    _make_v2_run(
        tmp_path, "run_q8", mode="single", created_at="2026-12-21T10:00:00",
        model_a={"label": "Qwen/Qwen3.5-9B", "family_key": "qwen", "quant_label": "Q8_0",
                 "param_count_b": 9.0},
        summary_metrics={"model_a": {"judge_score_mean": 7.5, "rouge1_mean": 0.45,
                                     "rule_pass_pct": 75.0, "tok_per_sec_mean": 80.0}},
    )
    qh = er.quantization_history(er.collect_summaries(tmp_path))
    assert qh.columns == list(er._QUANT_HISTORY_SCHEMA.keys())
    assert qh.height == 2
    rows = qh.to_dicts()
    quants = {r["quant_label"]: r for r in rows}
    assert set(quants) == {"BF16", "Q8_0"}
    assert quants["BF16"]["best_judge_score"] == pytest.approx(8.0)
    assert quants["Q8_0"]["mean_tok_per_sec"] == pytest.approx(80.0)
    assert all(r["family"] == "qwen" for r in rows)
    assert all(r["param_count_b"] == pytest.approx(9.0) for r in rows)
    assert all(r["n_runs"] == 1 for r in rows)
    assert [r["quant_label"] for r in rows] == ["BF16", "Q8_0"]  # quant asc within model


def test_quantization_history_empty(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    qh = er.quantization_history(er.collect_summaries(empty))
    assert qh.height == 0
    assert qh.columns == list(er._QUANT_HISTORY_SCHEMA.keys())


# --- regression_tracking (Pillar 4) -------------------------------------------------------------

def test_regression_tracking_flags_and_clears(tmp_path):
    def run(name: str, created: str, rouge: float, suite: str = "builtin_v2") -> None:
        _make_v2_run(
            tmp_path, name, mode="single", created_at=created,
            model_a={"label": "Qwen/Qwen3.5-9B"},
            suite_info={"suite_id": suite},
            summary_metrics={"model_a": {"rouge1_mean": rouge, "rule_pass_pct": 80.0,
                                         "tok_per_sec_mean": 40.0, "judge_score_mean": 8.0}},
        )

    run("run_r1", "2026-12-21T10:00:00", rouge=0.50)
    run("run_r2", "2026-12-21T11:00:00", rouge=0.40)  # regression vs run_r1
    run("run_r3", "2026-12-21T12:00:00", rouge=0.45)  # recovery vs run_r2
    run("run_other", "2026-12-21T13:00:00", rouge=0.10, suite="other_suite")  # other partition
    rt = er.regression_tracking(er.collect_summaries(tmp_path))
    assert rt.columns == list(er._REGRESSION_SCHEMA.keys())
    rows = {r["run_id"]: r for r in rt.to_dicts()}
    # run_r1 has no baseline and run_other is alone in its suite -> both excluded
    assert set(rows) == {"run_r2", "run_r3"}
    assert rows["run_r2"]["baseline_run_id"] == "run_r1"
    assert rows["run_r2"]["rouge1_delta_a"] == pytest.approx(-0.10)
    assert rows["run_r2"]["is_regression"] is True
    assert rows["run_r3"]["baseline_run_id"] == "run_r2"
    assert rows["run_r3"]["rouge1_delta_a"] == pytest.approx(0.05)
    assert rows["run_r3"]["is_regression"] is False


def test_regression_tracking_tolerance_absorbs_noise(tmp_path):
    def run(name: str, created: str, rouge: float) -> None:
        _make_v2_run(
            tmp_path, name, mode="single", created_at=created, model_a={"label": "M"},
            suite_info={"suite_id": "s"},
            summary_metrics={"model_a": {"rouge1_mean": rouge, "rule_pass_pct": 80.0,
                                         "tok_per_sec_mean": 40.0, "judge_score_mean": 8.0}},
        )

    run("run_t1", "2026-12-21T10:00:00", rouge=0.50)
    run("run_t2", "2026-12-21T11:00:00", rouge=0.49)  # -0.01 dip
    df = er.collect_summaries(tmp_path)
    assert er.regression_tracking(df, tolerance=0.0).to_dicts()[0]["is_regression"] is True
    assert er.regression_tracking(df, tolerance=0.05).to_dicts()[0]["is_regression"] is False


def test_regression_tracking_legacy_runs_share_unknown_suite_bucket(tmp_path):
    _make_v1_run(tmp_path, "run_v1_a", created_at="2026-12-20T22:00:00")
    _make_v1_run(tmp_path, "run_v1_b", created_at="2026-12-20T23:00:00")
    rt = er.regression_tracking(er.collect_summaries(tmp_path))
    rows = rt.to_dicts()
    assert len(rows) == 1  # suite_id None pairs the two legacy runs together
    assert rows[0]["run_id"] == "run_v1_b"
    assert rows[0]["baseline_run_id"] == "run_v1_a"
    assert rows[0]["suite_id"] is None
    # v1 runs carry no summary metrics -> null deltas, nothing flagged
    assert rows[0]["rouge1_delta_a"] is None
    assert rows[0]["is_regression"] is False


def test_regression_tracking_includes_model_b_deltas(tmp_path):
    def run(name: str, created: str, rouge_b: float) -> None:
        _make_v2_run(
            tmp_path, name, mode="ab", created_at=created, suite_info={"suite_id": "s"},
            summary_metrics={
                "model_a": {"rouge1_mean": 0.5, "rule_pass_pct": 80.0, "tok_per_sec_mean": 40.0,
                            "judge_score_mean": 8.0},
                "model_b": {"rouge1_mean": rouge_b, "rule_pass_pct": 80.0, "tok_per_sec_mean": 40.0},
            },
        )

    run("run_b1", "2026-12-21T10:00:00", rouge_b=0.60)
    run("run_b2", "2026-12-21T11:00:00", rouge_b=0.30)
    rt = er.regression_tracking(er.collect_summaries(tmp_path))
    row = rt.to_dicts()[0]
    assert row["rouge1_delta_b"] == pytest.approx(-0.30)
    assert row["is_regression"] is True


def test_regression_tracking_empty(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    rt = er.regression_tracking(er.collect_summaries(empty))
    assert rt.height == 0
    assert rt.columns == list(er._REGRESSION_SCHEMA.keys())


def test_regression_tracking_rejects_bad_input():
    with pytest.raises(TypeError):
        er.regression_tracking("not a dataframe")
    with pytest.raises(ValueError):
        er.regression_tracking(pl.DataFrame({"run_id": ["x"]}))
