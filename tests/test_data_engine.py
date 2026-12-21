"""Comprehensive test suite for core/data_engine.py."""
from __future__ import annotations

import json
import math
import os
import random
from pathlib import Path

os.environ["POLARS_SKIP_CPU_CHECK"] = "1"

import numpy as np
import pandas as pd
import polars as pl
import pytest

from core import data_engine as de


@pytest.fixture(scope="module")
def sample_data() -> dict:
    rng = random.Random(42)
    n = 40
    scores_a = [round(rng.uniform(1, 10), 2) for _ in range(n)]
    scores_b = [round(rng.uniform(1, 10), 2) for _ in range(n)]
    scores_a[5] = None
    scores_b[7] = None

    winners = []
    for i in range(n):
        if i == 10:
            winners.append("Tie")
        elif i == 11:
            winners.append("Unclear")
        elif scores_a[i] is None or scores_b[i] is None:
            winners.append("Tie")
        else:
            winners.append("Base_Model" if scores_a[i] > scores_b[i] else "GGUF_Finetuned")

    rule_a = [rng.random() > 0.3 for _ in range(n)]
    rule_a[3] = None
    rule_b = [rng.random() > 0.5 for _ in range(n)]

    tokens_a = [rng.randint(50, 300) for _ in range(n)]
    tokens_a[0] = None
    tokens_b = [rng.randint(50, 300) for _ in range(n)]

    speed_a = [round(rng.uniform(10, 80), 2) for _ in range(n)]
    speed_a[1] = 0.0
    speed_b = [round(rng.uniform(10, 90), 2) for _ in range(n)]

    r1_a = [round(rng.random(), 3) for _ in range(n)]
    r1_a[2] = float("nan")
    rL_a = [round(rng.random(), 3) for _ in range(n)]
    em_a = [float(rng.random() > 0.5) for _ in range(n)]

    r1_b = [round(rng.random(), 3) for _ in range(n)]
    rL_b = [round(rng.random(), 3) for _ in range(n)]
    em_b = [float(rng.random() > 0.5) for _ in range(n)]

    raw = {
        "base_df": {"tokens": tokens_a, "tok_per_sec": speed_a},
        "gguf_df": {"tokens": tokens_b, "tok_per_sec": speed_b},
        "judge_df": {
            "score_base": scores_a,
            "score_gguf": scores_b,
            "winner": winners,
            "rule_pass_base": rule_a,
            "rule_pass_gguf": rule_b,
        },
        "nlp_df": {
            "base_rouge1": r1_a,
            "base_rougeL": rL_a,
            "base_em": em_a,
            "gguf_rouge1": r1_b,
            "gguf_rougeL": rL_b,
            "gguf_em": em_b,
        },
    }

    polars_frames = {k: pl.DataFrame(v) for k, v in raw.items()}
    pandas_frames = {}
    for k, v in raw.items():
        df = pd.DataFrame(v)
        for c in df.columns:
            if df[c].dtype == object:
                df[c] = df[c].astype(object).where(df[c].notna(), None)
        pandas_frames[k] = df

    return {
        "n": n,
        "scores_a": scores_a,
        "scores_b": scores_b,
        "polars": polars_frames,
        "pandas": pandas_frames,
    }


def _rows_equal(a, b) -> bool:
    ra = a.to_dicts() if isinstance(a, pl.DataFrame) else a.to_dict("records")
    rb = b.to_dicts() if isinstance(b, pl.DataFrame) else b.to_dict("records")
    if len(ra) != len(rb):
        return False
    for x, y in zip(ra, rb):
        if set(x) != set(y):
            return False
        for k in x:
            vx, vy = x[k], y[k]
            fx = vx is None or (isinstance(vx, float) and math.isnan(vx))
            fy = vy is None or (isinstance(vy, float) and math.isnan(vy))
            if fx and fy:
                continue
            if fx != fy or vx != vy:
                return False
    return True


def test_overall_summary_across_both_engines(sample_data: dict) -> None:
    fp, fd, n = sample_data["polars"], sample_data["pandas"], sample_data["n"]
    sp = de.compute_overall_summary(fp["base_df"], fp["gguf_df"], fp["judge_df"], fp["nlp_df"], "test-ft", engine="polars")
    sd = de.compute_overall_summary(fd["base_df"], fd["gguf_df"], fd["judge_df"], fd["nlp_df"], "test-ft", engine="pandas")

    assert list(sp.columns) == [
        "Model",
        "N (Judge)",
        "Judge Score (/10)",
        "Win",
        "Tie",
        "ROUGE-1",
        "ROUGE-L",
        "Exact Match (%)",
        "Rule Pass (%)",
        "Avg Tokens",
        "Speed (tok/s)",
    ]
    assert sp["N (Judge)"][0] == 39 and sd["N (Judge)"][0] == 39
    assert sp["Win"][0] + sp["Win"][1] + sp["Tie"][0] == n - 1
    assert _rows_equal(sp, sd)


def test_detailed_metrics_across_both_engines(sample_data: dict) -> None:
    fp, fd = sample_data["polars"], sample_data["pandas"]
    dp = de.compute_detailed_metrics(fp["base_df"], fp["gguf_df"], fp["judge_df"], fp["nlp_df"], "test-ft", engine="polars")
    dd = de.compute_detailed_metrics(fd["base_df"], fd["gguf_df"], fd["judge_df"], fd["nlp_df"], "test-ft", engine="pandas")

    assert list(dp.columns) == ["Model", "Metric", "Value"]
    assert _rows_equal(dp, dd)

    m = {(r["Model"], r["Metric"]): r["Value"] for r in dp.to_dicts()}
    assert m[("Model A (Base)", "Latency P95 (s)")] >= m[("Model A (Base)", "Latency P50 (s)")]
    assert 10 < m[("Model A (Base)", "Throughput (tok/s, total tokens/total time)")] < 100


def test_write_and_read_jsonl(tmp_path: Path) -> None:
    test_out = tmp_path / "test_out.jsonl"
    rows = (
        {
            "name": "Unicode ğüşiöç",
            "score": float("nan"),
            "inf": float("inf"),
            "np_i": np.int64(7),
            "np_f": np.float32(1.5),
            "ok": 1,
        }
        for _ in range(3)
    )
    de.write_jsonl(rows, test_out)
    raw = test_out.read_text(encoding="utf-8")

    assert "NaN" not in raw and "Infinity" not in raw

    def reject(x):
        raise ValueError("Invalid JSON constant: " + x)

    parsed = [json.loads(line, parse_constant=reject) for line in raw.splitlines()]
    assert len(parsed) == 3
    assert parsed[0]["score"] is None and parsed[0]["inf"] is None
    assert parsed[0]["np_i"] == 7 and abs(parsed[0]["np_f"] - 1.5) < 1e-6
    assert parsed[0]["name"] == "Unicode ğüşiöç"
    assert not [f for f in os.listdir(tmp_path) if f.endswith(".tmp")]

    rp = de.read_jsonl(test_out, "polars")
    rd = de.read_jsonl(str(test_out), "pandas")
    assert rp.height == 3
    assert len(rd) == 3

    lz = de.read_jsonl(test_out, "polars", lazy=True)
    assert isinstance(lz, pl.LazyFrame) and lz.collect().height == 3

    with pytest.raises(ValueError):
        de.read_jsonl(test_out, "pandas", lazy=True)

    with pytest.raises(ValueError):
        de.read_jsonl(test_out, "Polars")  # type: ignore[arg-type]

    with pytest.raises(FileNotFoundError):
        de.read_jsonl(tmp_path / "missing.jsonl")

    assert de.read_jsonl(test_out, "polars").shape == (3, 6)


def test_error_handling_scenarios(sample_data: dict) -> None:
    fp, fd = sample_data["polars"], sample_data["pandas"]

    bad = fp["judge_df"].drop("score_base")
    with pytest.raises(ValueError, match="score_base"):
        de.compute_overall_summary(fp["base_df"], fp["gguf_df"], bad, fp["nlp_df"], "x", "polars")

    short = fp["nlp_df"].head(30)
    with pytest.raises(ValueError, match=r"(?i)match|alignment"):
        de.compute_overall_summary(fp["base_df"], fp["gguf_df"], fp["judge_df"], short, "x", "polars")

    with pytest.raises(TypeError):
        de.compute_overall_summary(fd["base_df"], fd["gguf_df"], fd["judge_df"], fd["nlp_df"], "x", "polars")


def test_empty_and_all_null_data_handling() -> None:
    empty_j = pl.DataFrame(
        {
            "score_base": [None, None],
            "score_gguf": [None, None],
            "winner": [None, None],
            "rule_pass_base": [None, None],
            "rule_pass_gguf": [None, None],
        }
    )
    e_base = pl.DataFrame({"tokens": [10, None], "tok_per_sec": [5.0, None]})
    e_gguf = pl.DataFrame({"tokens": [12, None], "tok_per_sec": [6.0, None]})
    e_nlp = pl.DataFrame(
        {
            "base_rouge1": [None, None],
            "base_rougeL": [None, None],
            "base_em": [None, None],
            "gguf_rouge1": [None, None],
            "gguf_rougeL": [None, None],
            "gguf_em": [None, None],
        }
    )
    s = de.compute_overall_summary(e_base, e_gguf, empty_j, e_nlp, "x", "polars")
    assert s["Judge Score (/10)"][0] is None

    empty_jd = pd.DataFrame({"score_base": [None, None], "score_gguf": [None, None], "winner": [None, None]})
    e_base_d = pd.DataFrame({"tokens": [10, None], "tok_per_sec": [5.0, None]})
    e_gguf_d = pd.DataFrame({"tokens": [12, None], "tok_per_sec": [6.0, None]})
    e_nlp_d = pd.DataFrame({c: [None, None] for c in ["base_rouge1", "base_rougeL", "base_em", "gguf_rouge1", "gguf_rougeL", "gguf_em"]})
    s2 = de.compute_overall_summary(e_base_d, e_gguf_d, empty_jd, e_nlp_d, "x", "pandas")
    v = s2["Judge Score (/10)"][0]
    assert v is None or (isinstance(v, float) and math.isnan(v))


def test_group_scores_by_column_preserves_null_groups() -> None:
    g = pl.DataFrame({"group": ["a", None, "a", "b", None], "score": [1.0, 2.0, 3.0, 4.0, 5.0], "score2": [2.0, 2.0, 4.0, 8.0, 10.0]})
    gd = g.to_pandas()
    gp = de.group_scores_by_column(g, "group", ["score", "score2"], diff_pair=("score2", "score"), engine="polars")
    gdd = de.group_scores_by_column(gd, "group", ["score", "score2"], diff_pair=("score2", "score"), engine="pandas")

    assert gp.height == 3 and gp["group"].to_list()[-1] is None
    assert gdd.shape[0] == 3
    assert gp["Diff (B - A)"][0] == round(3.0 - 2.0, 4)

    with pytest.raises(ValueError):
        de.group_scores_by_column(g, "group", ["score"], diff_pair=("missing", "score"))

    with pytest.raises((ValueError, TypeError)):
        de.group_scores_by_column(g, "group", ["score"], diff_pair=("score",))  # type: ignore[arg-type]


def test_case_insensitive_column_resolution(sample_data: dict) -> None:
    fp = sample_data["polars"]
    ci = fp["nlp_df"].rename({"base_rougeL": "base_rougel"})
    s = de.compute_overall_summary(fp["base_df"], fp["gguf_df"], fp["judge_df"], ci, "x", "polars")
    assert s["ROUGE-L"][0] is not None


def test_bootstrap_confidence_intervals(sample_data: dict) -> None:
    scores_a, scores_b = sample_data["scores_a"], sample_data["scores_b"]
    vals = [v for v in scores_a[:30] if v is not None]
    ci1 = de.bootstrap_mean_ci(vals, seed=1)
    mu = sum(vals) / len(vals)
    ci_none = de.bootstrap_mean_ci(scores_a[:30], seed=1)

    assert ci_none == ci1
    assert ci1 is not None and ci1[0] <= mu <= ci1[1]
    assert de.bootstrap_mean_ci(vals, seed=1) == ci1

    cid = de.bootstrap_diff_ci(scores_a, scores_b, seed=2)
    assert cid is not None and cid[0] <= cid[1]
    assert de.bootstrap_mean_ci([1.0]) is None


def test_backward_compatibility_optional_columns(sample_data: dict) -> None:
    fp = sample_data["polars"]
    jn = fp["judge_df"].drop(["rule_pass_base", "rule_pass_gguf"])
    sn = de.compute_overall_summary(fp["base_df"], fp["gguf_df"], jn, fp["nlp_df"], "x", "polars")
    assert sn["Rule Pass (%)"][0] is None
