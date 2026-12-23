from __future__ import annotations

import json
import logging
import math
import os
import random
import statistics
import tempfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Literal

# pandas/polars are imported LAZILY inside the helpers that actually touch them
# at runtime (cold-start pass 2, 2026-12-23): they are this module's only heavy
# consumers (~1.2 s combined) and data_engine sits on app.py's startup path
# (app -> core.judge -> core.data_engine). Signature annotations keep
# referencing ``pd``/``pl`` as lazily-evaluated strings (PEP 563 via the
# __future__ import above) — those need no import.
logger = logging.getLogger(__name__)

EngineType = Literal["polars", "pandas"]

# Winner constants — single source of truth across engines.
WINNER_BASE = "Base_Model"
WINNER_GGUF = "GGUF_Finetuned"
WINNER_TIE = "Tie"


def _is_missing(val: Any) -> bool:
    """Detect missing/invalid values such as None, float('nan'), +/-inf, or pd.NA."""
    import pandas as pd  # lazy (cold-start pass 2, 2026-12-23)

    if val is None:
        return True
    if isinstance(val, float):
        return not math.isfinite(val)
    try:
        res = pd.isna(val)
        return bool(res) if isinstance(res, (bool, int)) else False
    except (TypeError, ValueError):
        return False


def _as_float(val: Any) -> float | None:
    """Convert non-missing numeric values to finite float; otherwise return None."""
    if _is_missing(val):
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _valid(values: Iterable[Any]) -> list[float]:
    return [f for v in values if (f := _as_float(v)) is not None]


def _mean(values: list[float]) -> float | None:
    return (sum(values) / len(values)) if values else None


def _std(values: list[float]) -> float | None:
    """Sample standard deviation (ddof=1). Returns None if N < 2."""
    return statistics.stdev(values) if len(values) >= 2 else None


def _quantile(values: list[float], q: float) -> float | None:
    """Linearly interpolated quantile (0 <= q <= 1). Returns None on empty input."""
    if not values:
        return None
    s = sorted(values)
    n = len(s)
    if n == 1:
        return s[0]
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return s[lo]
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def _round(val: float | None, ndigits: int) -> float | None:
    return round(val, ndigits) if val is not None else None


def _json_safe(obj: Any) -> Any:
    """Convert NaN/inf and NumPy scalars into RFC 8259 compliant JSON types."""
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, int):
        return int(obj)
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if hasattr(obj, "item") and callable(obj.item):
        return _json_safe(obj.item())
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _check_engine(engine: str) -> None:
    if engine not in ("polars", "pandas"):
        raise ValueError(f"Invalid engine: {engine!r} (expected 'polars' or 'pandas')")


def _check_df_type(df: Any, engine: EngineType, name: str = "df") -> None:
    import pandas as pd  # lazy (cold-start pass 2, 2026-12-23)
    import polars as pl  # lazy (cold-start pass 2, 2026-12-23)

    expected = pl.DataFrame if engine == "polars" else pd.DataFrame
    if not isinstance(df, expected):
        raise TypeError(
            f"Expected {expected.__name__} for {name} when engine={engine!r}, "
            f"got {type(df).__name__}"
        )


def _df_len(df: pl.DataFrame | pd.DataFrame) -> int:
    import polars as pl  # lazy (cold-start pass 2, 2026-12-23)

    return df.height if isinstance(df, pl.DataFrame) else len(df)


def _df_cols(df: pl.DataFrame | pd.DataFrame) -> list[str]:
    return list(df.columns)


def _resolve_col(df: pl.DataFrame | pd.DataFrame, col: str) -> str:
    """Resolve column name with case-insensitive fallback (e.g., base_rougeL / base_rougel)."""
    cols = _df_cols(df)
    if col in cols:
        return col
    low = {c.lower(): c for c in cols}
    if col.lower() in low:
        return low[col.lower()]
    raise ValueError(f"Expected column not found: {col!r} (available: {cols})")


def _require_cols(df: pl.DataFrame | pd.DataFrame, cols: Iterable[str], df_name: str) -> dict[str, str]:
    mapping: dict[str, str] = {}
    missing: list[str] = []
    for c in cols:
        try:
            mapping[c] = _resolve_col(df, c)
        except ValueError:
            missing.append(c)
    if missing:
        raise ValueError(f"Missing required column(s) in {df_name}: {missing} (available: {_df_cols(df)})")
    return mapping


def _col_values(df: pl.DataFrame | pd.DataFrame, col: str) -> list[Any]:
    import polars as pl  # lazy (cold-start pass 2, 2026-12-23)

    if isinstance(df, pl.DataFrame):
        return df[col].to_list()
    return df[col].tolist()


def _parse_jsonl_rows(p: Path) -> list[dict[str, Any]]:
    """Parse a JSONL file with the Python standard library (defensive, line-by-line).

    Replaces Polars's native Rust NDJSON reader (``pl.read_ndjson``), which was
    caught by ``faulthandler`` crashing the whole process with a **Windows
    access violation** when invoked right after a torch/CUDA run (2026-12-21:
    ``read_run_artifact`` -> ``read_jsonl`` -> ``pl.read_ndjson`` -> fatal
    exception). Standard-library parsing removes that native code path entirely.

    Defensive contract (graceful degradation — bad disk state never crashes):
    blank lines are skipped, malformed JSON lines and non-object JSON values
    (arrays/numbers/...) are skipped with a warning log; all valid object rows
    are returned as plain dicts for DataFrame construction.
    """
    rows: list[dict[str, Any]] = []
    skipped = 0
    with p.open("r", encoding="utf-8") as fh:
        for lineno, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue  # tolerate blank lines
            try:
                obj = json.loads(line)
            except ValueError as exc:
                skipped += 1
                logger.warning("Skipping malformed JSON line %d in %s: %s", lineno, p.name, exc)
                continue
            if isinstance(obj, dict):
                rows.append(obj)
            else:
                skipped += 1
                logger.warning(
                    "Skipping non-object JSON line %d in %s (got %s)",
                    lineno, p.name, type(obj).__name__,
                )
    if skipped:
        logger.warning("read_jsonl: skipped %d malformed line(s) in %s", skipped, p)
    return rows


def read_jsonl(
    path: str | Path,
    engine: EngineType = "polars",
    *,
    lazy: bool = False,
) -> pl.DataFrame | pl.LazyFrame | pd.DataFrame:
    """Read a JSONL file using the selected DataFrame engine (Polars or Pandas).

    Eager reads parse with the Python standard library (line-by-line
    ``json.loads``) and build the DataFrame in memory — Polars's native
    ``read_ndjson`` is deliberately NOT used: its Rust reader could crash the
    process with a Windows access violation right after torch/CUDA operations
    (faulthandler-captured 2026-12-21, now fixed). Blank/malformed lines are
    skipped defensively (warning log, never crash); every valid row survives,
    so downstream Polars performance is unchanged. ``lazy=True`` keeps the
    streaming ``scan_ndjson`` reader (opt-in; the crash site was the eager
    file reader).
    """
    import pandas as pd  # lazy (cold-start pass 2, 2026-12-23)
    import polars as pl  # lazy (cold-start pass 2, 2026-12-23)

    _check_engine(engine)
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"File not found: {p}")

    if lazy:
        if engine != "polars":
            raise ValueError("lazy=True is only supported when engine='polars'.")
        return pl.scan_ndjson(p, infer_schema_length=None)

    rows = _parse_jsonl_rows(p)
    if engine == "polars":
        return pl.DataFrame(rows, infer_schema_length=None)
    return pd.DataFrame(rows)


def write_jsonl(rows: Iterable[dict[str, Any]], path: str | Path) -> None:
    """Atomically write an iterable of dicts to disk as UTF-8 JSONL."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{p.name}.", suffix=".tmp", dir=str(p.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            for idx, row in enumerate(rows):
                if not isinstance(row, dict):
                    raise TypeError(f"Row {idx} is not a dict: {type(row).__name__}")
                f.write(json.dumps(_json_safe(row), ensure_ascii=False, allow_nan=False) + "\n")
        os.replace(tmp_path, p)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _extract_benchmark_metrics(
    base_df: pl.DataFrame | pd.DataFrame,
    gguf_df: pl.DataFrame | pd.DataFrame,
    judge_df: pl.DataFrame | pd.DataFrame,
    nlp_df: pl.DataFrame | pd.DataFrame,
    engine: EngineType,
) -> dict[str, Any]:
    """Validate inputs and extract engine-agnostic raw benchmark metrics."""
    _check_engine(engine)
    for name, df in (("base_df", base_df), ("gguf_df", gguf_df), ("judge_df", judge_df), ("nlp_df", nlp_df)):
        _check_df_type(df, engine, name)

    lengths = {
        "base_df": _df_len(base_df),
        "gguf_df": _df_len(gguf_df),
        "judge_df": _df_len(judge_df),
        "nlp_df": _df_len(nlp_df),
    }
    if len(set(lengths.values())) != 1:
        raise ValueError(f"Row counts do not match across tables (alignment error): {lengths}")

    b_cols = _require_cols(base_df, ("tokens", "tok_per_sec"), "base_df")
    g_cols = _require_cols(gguf_df, ("tokens", "tok_per_sec"), "gguf_df")
    j_cols = _require_cols(judge_df, ("score_base", "score_gguf", "winner"), "judge_df")
    n_cols = _require_cols(
        nlp_df,
        ("base_rouge1", "base_rougeL", "base_em", "gguf_rouge1", "gguf_rougeL", "gguf_em"),
        "nlp_df",
    )

    scores_a = _valid(_col_values(judge_df, j_cols["score_base"]))
    scores_b = _valid(_col_values(judge_df, j_cols["score_gguf"]))

    winners = _col_values(judge_df, j_cols["winner"])
    win_a = sum(1 for w in winners if w == WINNER_BASE)
    win_b = sum(1 for w in winners if w == WINNER_GGUF)
    ties = sum(1 for w in winners if w == WINNER_TIE)
    unknown = sum(1 for w in winners if not _is_missing(w) and w not in (WINNER_BASE, WINNER_GGUF, WINNER_TIE))
    if unknown:
        logger.warning(
            "%d row(s) in 'winner' column do not match expected labels (Base=%r, GGUF=%r, Tie=%r).",
            unknown, WINNER_BASE, WINNER_GGUF, WINNER_TIE,
        )

    def _rule_rate(col_hint: str) -> float | None:
        try:
            real_col = _resolve_col(judge_df, col_hint)
        except ValueError:
            return None
        vals = [float(bool(v)) for v in _col_values(judge_df, real_col) if not _is_missing(v)]
        return _mean(vals)

    def _throughput(df: pl.DataFrame | pd.DataFrame, tok_col: str, spd_col: str) -> float | None:
        """Weighted throughput: sum(tokens) / sum(tokens / speed)."""
        tot_tok = 0.0
        tot_sec = 0.0
        for raw_t, raw_s in zip(_col_values(df, tok_col), _col_values(df, spd_col)):
            t = _as_float(raw_t)
            s = _as_float(raw_s)
            if t is not None and s is not None and s > 0:
                tot_tok += t
                tot_sec += t / s
        return (tot_tok / tot_sec) if tot_sec > 0 else None

    def _latencies(df: pl.DataFrame | pd.DataFrame, tok_col: str, spd_col: str) -> list[float]:
        lats: list[float] = []
        for raw_t, raw_s in zip(_col_values(df, tok_col), _col_values(df, spd_col)):
            t = _as_float(raw_t)
            s = _as_float(raw_s)
            if t is not None and s is not None and s > 0:
                lats.append(t / s)
        return lats

    rule_a = _rule_rate("rule_pass_base")
    rule_b = _rule_rate("rule_pass_gguf")

    return {
        "n_rows": next(iter(lengths.values())),
        "a": {
            "n_judge": len(scores_a),
            "scores": scores_a,
            "wins": win_a,
            "ties": ties,
            "rouge1": _valid(_col_values(nlp_df, n_cols["base_rouge1"])),
            "rougeL": _valid(_col_values(nlp_df, n_cols["base_rougeL"])),
            "em": _valid(_col_values(nlp_df, n_cols["base_em"])),
            "rule_pass": rule_a,
            "tokens": _valid(_col_values(base_df, b_cols["tokens"])),
            "speeds": _valid(_col_values(base_df, b_cols["tok_per_sec"])),
            "throughput": _throughput(base_df, b_cols["tokens"], b_cols["tok_per_sec"]),
            "latencies": _latencies(base_df, b_cols["tokens"], b_cols["tok_per_sec"]),
        },
        "b": {
            "n_judge": len(scores_b),
            "scores": scores_b,
            "wins": win_b,
            "ties": ties,
            "rouge1": _valid(_col_values(nlp_df, n_cols["gguf_rouge1"])),
            "rougeL": _valid(_col_values(nlp_df, n_cols["gguf_rougeL"])),
            "em": _valid(_col_values(nlp_df, n_cols["gguf_em"])),
            "rule_pass": rule_b,
            "tokens": _valid(_col_values(gguf_df, g_cols["tokens"])),
            "speeds": _valid(_col_values(gguf_df, g_cols["tok_per_sec"])),
            "throughput": _throughput(gguf_df, g_cols["tokens"], g_cols["tok_per_sec"]),
            "latencies": _latencies(gguf_df, g_cols["tokens"], g_cols["tok_per_sec"]),
        },
    }


def _to_frame(rows: list[dict[str, Any]], engine: EngineType) -> pl.DataFrame | pd.DataFrame:
    import pandas as pd  # lazy (cold-start pass 2, 2026-12-23)
    import polars as pl  # lazy (cold-start pass 2, 2026-12-23)

    return pl.DataFrame(rows) if engine == "polars" else pd.DataFrame(rows)


def compute_overall_summary(
    base_df: pl.DataFrame | pd.DataFrame,
    gguf_df: pl.DataFrame | pd.DataFrame,
    judge_df: pl.DataFrame | pd.DataFrame,
    nlp_df: pl.DataFrame | pd.DataFrame,
    model_b_label: str,
    engine: EngineType = "polars",
    model_a_label: str = "Base",
) -> pl.DataFrame | pd.DataFrame:
    """Build the side-by-side overall summary table for Model A and Model B."""
    m = _extract_benchmark_metrics(base_df, gguf_df, judge_df, nlp_df, engine)

    def _row(label: str, s: dict[str, Any]) -> dict[str, Any]:
        em_mean = _mean(s["em"])
        return {
            "Model": label,
            "N (Judge)": s["n_judge"],
            "Judge Score (/10)": _round(_mean(s["scores"]), 3),
            "Win": s["wins"],
            "Tie": s["ties"],
            "ROUGE-1": _round(_mean(s["rouge1"]), 3),
            "ROUGE-L": _round(_mean(s["rougeL"]), 3),
            "Exact Match (%)": _round(em_mean * 100, 1) if em_mean is not None else None,
            "Rule Pass (%)": _round(s["rule_pass"] * 100, 1) if s["rule_pass"] is not None else None,
            "Avg Tokens": _round(_mean(s["tokens"]), 1),
            "Speed (tok/s)": _round(_mean(s["speeds"]), 2),
        }

    return _to_frame(
        [_row(f"Model A ({model_a_label})", m["a"]), _row(f"Model B ({model_b_label})", m["b"])],
        engine,
    )


def compute_detailed_metrics(
    base_df: pl.DataFrame | pd.DataFrame,
    gguf_df: pl.DataFrame | pd.DataFrame,
    judge_df: pl.DataFrame | pd.DataFrame,
    nlp_df: pl.DataFrame | pd.DataFrame,
    model_b_label: str,
    engine: EngineType = "polars",
    model_a_label: str = "Base",
) -> pl.DataFrame | pd.DataFrame:
    """Build long-format distribution metrics (P50/P95 latency, weighted throughput, std)."""
    m = _extract_benchmark_metrics(base_df, gguf_df, judge_df, nlp_df, engine)
    rows: list[dict[str, Any]] = []
    for label, s in ((f"Model A ({model_a_label})", m["a"]), (f"Model B ({model_b_label})", m["b"])):
        em_mean = _mean(s["em"])
        items: list[tuple[str, float | None]] = [
            ("N (Valid Judge Evaluations)", float(s["n_judge"])),
            ("Win", float(s["wins"])),
            ("Tie", float(s["ties"])),
            ("Judge Score Mean", _round(_mean(s["scores"]), 3)),
            ("Judge Score Std", _round(_std(s["scores"]), 3)),
            ("Judge Score Median (P50)", _round(_quantile(s["scores"], 0.50), 3)),
            ("ROUGE-1 Mean", _round(_mean(s["rouge1"]), 4)),
            ("ROUGE-L Mean", _round(_mean(s["rougeL"]), 4)),
            ("Exact Match (%)", _round(em_mean * 100, 2) if em_mean is not None else None),
            ("Rule Pass (%)", _round(s["rule_pass"] * 100, 2) if s["rule_pass"] is not None else None),
            ("Avg Tokens", _round(_mean(s["tokens"]), 1)),
            ("Speed Mean (tok/s, per-sample avg)", _round(_mean(s["speeds"]), 2)),
            ("Throughput (tok/s, total tokens/total time)", _round(s["throughput"], 2)),
            ("Latency P50 (s)", _round(_quantile(s["latencies"], 0.50), 3)),
            ("Latency P95 (s)", _round(_quantile(s["latencies"], 0.95), 3)),
        ]
        for metric, val in items:
            rows.append({"Model": label, "Metric": metric, "Value": val})
    return _to_frame(rows, engine)


def group_scores_by_column(
    df: pl.DataFrame | pd.DataFrame,
    group_col: str,
    value_cols: list[str],
    diff_pair: tuple[str, str] | None = None,
    engine: EngineType = "polars",
) -> pl.DataFrame | pd.DataFrame:
    """Group by a column, compute mean values, and optionally append 'Diff (B - A)'."""
    import pandas as pd  # lazy (cold-start pass 2, 2026-12-23)
    import polars as pl  # lazy (cold-start pass 2, 2026-12-23)

    _check_engine(engine)
    _check_df_type(df, engine, "df")
    if not value_cols:
        raise ValueError("value_cols cannot be empty.")

    needed = [group_col, *value_cols, *(diff_pair if diff_pair else ())]
    if diff_pair is not None and len(diff_pair) != 2:
        raise ValueError("diff_pair must contain exactly 2 elements: (col_b, col_a)")
    col_map = _require_cols(df, needed, "df")

    g_real = col_map[group_col]
    v_reals = [col_map[c] for c in value_cols]

    if engine == "polars":
        assert isinstance(df, pl.DataFrame)
        for c, real in zip(value_cols, v_reals):
            if not df[real].dtype.is_numeric():
                raise TypeError(f"Column is not numeric: {c!r} ({df[real].dtype})")
        agg_exprs = [pl.col(real).mean().round(4).alias(orig) for orig, real in zip(value_cols, v_reals)]
        grouped = df.group_by(g_real).agg(agg_exprs).sort(g_real, nulls_last=True)
        if g_real != group_col:
            grouped = grouped.rename({g_real: group_col})
        if diff_pair:
            col_b, col_a = diff_pair
            grouped = grouped.with_columns((pl.col(col_b) - pl.col(col_a)).round(4).alias("Diff (B - A)"))
        return grouped

    assert isinstance(df, pd.DataFrame)
    for c, real in zip(value_cols, v_reals):
        if not pd.api.types.is_numeric_dtype(df[real]):
            raise TypeError(f"Column is not numeric: {c!r} ({df[real].dtype})")
    grouped = (
        df.groupby(g_real, as_index=False, dropna=False)[v_reals]
        .mean()
        .round(4)
        .sort_values(g_real, na_position="last")
    )
    rename_map = {real: orig for orig, real in zip([group_col, *value_cols], [g_real, *v_reals]) if real != orig}
    if rename_map:
        grouped = grouped.rename(columns=rename_map)
    if diff_pair:
        col_b, col_a = diff_pair
        grouped["Diff (B - A)"] = (grouped[col_b] - grouped[col_a]).round(4)
    return grouped


def bootstrap_mean_ci(
    values: Iterable[float | None],
    confidence: float = 0.95,
    n_boot: int = 2000,
    seed: int | None = None,
) -> tuple[float, float] | None:
    """Percentile bootstrap confidence interval for sample mean. Returns None if N < 2."""
    if not (0.0 < confidence < 1.0):
        raise ValueError("confidence must be in (0, 1).")
    if n_boot < 1:
        raise ValueError("n_boot must be >= 1.")
    vals = _valid(values)
    n = len(vals)
    if n < 2:
        return None
    rng = random.Random(seed)
    means = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    alpha = (1 - confidence) / 2
    lo = _quantile(means, alpha)
    hi = _quantile(means, 1 - alpha)
    assert lo is not None and hi is not None
    return (lo, hi)


def bootstrap_diff_ci(
    a_values: Iterable[float | None],
    b_values: Iterable[float | None],
    confidence: float = 0.95,
    n_boot: int = 2000,
    seed: int | None = None,
) -> tuple[float, float] | None:
    """Paired bootstrap confidence interval for mean difference (B - A)."""
    pairs = [
        (fa, fb)
        for raw_a, raw_b in zip(a_values, b_values)
        if (fa := _as_float(raw_a)) is not None and (fb := _as_float(raw_b)) is not None
    ]
    n = len(pairs)
    if n < 2:
        return None
    rng = random.Random(seed)
    diffs = sorted(
        sum((pairs[i][1] - pairs[i][0]) for i in (rng.randrange(n) for _ in range(n))) / n
        for _ in range(n_boot)
    )
    alpha = (1 - confidence) / 2
    lo = _quantile(diffs, alpha)
    hi = _quantile(diffs, 1 - alpha)
    assert lo is not None and hi is not None
    return (lo, hi)


# --- Public helpers (N2): NaN-safe kontrol için sayfa modüllerinin kullanabileceği
# kamusal adlar. _is_missing/_as_float aynı kalır; bunlar ince sarmalayıcılardır.
def is_missing(val: Any) -> bool:
    """Public alias of ``_is_missing``: True for None/NaN/±inf/pd.NA."""
    return _is_missing(val)


def as_float(val: Any) -> float | None:
    """Public alias of ``_as_float``: float value, or None when missing/invalid."""
    return _as_float(val)
