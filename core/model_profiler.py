"""Model Profiler & Taxonomy for Eval Lab (Step 2 — Pillar 2).

Scores a model's specialty (coding / Turkish / math & reasoning / general chat /
instruction following / hallucination & safety) and recommends sector-standard
Hugging Face datasets via a 2-tier hybrid design (TASK_SPEC §1 Pillar 2):

* **Tier 1 — Polars taxonomy dictionary + metadata (default, zero-cost, offline-safe):**
  the external ``assets/model_taxonomy.json`` (weighted keyword priors, language
  markers, benchmark names, dataset recommendations) is matched against collected
  evidence — model repo id / filename, GGUF header (``gguf_file_info`` +
  architecture), ``config.json``, optional HF API metadata (``tags``, ``language``,
  ``pipeline_tag``) and ``README.md`` — with Polars vectorized string matching
  (``str.count_matches`` in literal mode). Results cache disk-first into
  ``.cache/model_profiles.json``.
* **Tier 2 — optional LLM deep analysis (smart truncation, UI-language aware):**
  ``analyze_model_card_with_llm`` sends the README to the active judge (cloud or
  local, through ``core.runner._create_completion`` per project convention #3) and
  requests a structured JSON capability analysis. Smart truncation: full text when
  **≤ 15,000 chars**; otherwise **first 10,000 + last 5,000 chars**. Free-text
  fields (``capabilities`` / ``why`` / ``summary``) are written in the active UI
  language — natural Turkish under strict TDK rules for ``lang="tr"``, English
  otherwise. Results merge into the cached profile and are keyed per
  ``(model_id, lang)`` (``llm_analyses_by_lang``) so TR and EN analyses never
  collide.

Robustness rules (project conventions #7/#8): the taxonomy is externalized data —
never hardcode these tables in .py files; a missing/corrupt taxonomy or profile
cache degrades gracefully (warning log + minimal emergency fallback), and network
calls are strictly opt-in (``allow_network=True``) and never raise. Heavy
dependencies (``core.runner`` → torch/transformers, ``huggingface_hub``,
``openai``, ``requests``) are lazy-imported inside functions so this module stays
fast to import and offline-safe by default.
"""
from __future__ import annotations

import copy
import json
import logging
import os
import re
import tempfile
import threading
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import polars as pl

logger = logging.getLogger(__name__)

# --- Constants -----------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parents[1]
TAXONOMY_FILE = BASE_DIR / "assets" / "model_taxonomy.json"
PROFILE_CACHE_FILE = BASE_DIR / ".cache" / "model_profiles.json"

# Phase-3 hardening (2026-12-22): serializes the load -> mutate -> save cycle of
# ``cache_profile`` so concurrent profiler threads (Tier-1 auto + Tier-2 button,
# Arena + Eval Lab) cannot interleave their reads and silently drop each other's
# entries on the last writer's save.
_CACHE_LOCK = threading.Lock()

# Smart-truncation contract (TASK_SPEC Pillar 2 Tier 2): full text when
# <= 15,000 chars; otherwise first 10,000 + last 5,000 chars.
TRUNCATION_FULL_LIMIT = 15_000
TRUNCATION_HEAD = 10_000
TRUNCATION_TAIL = 5_000

# Tier-1 evidence caps (keyword counting gains nothing from a full README dump).
CONFIG_EVIDENCE_LIMIT = 4_000
# Tier-2 judge call defaults (UI/Step 6 may pass HardwareProfile-derived limits).
# 3000 (was 700): reasoning models (e.g. gpt-6-luna) can consume the ENTIRE
# budget on internal thinking tokens and return an empty final message; 3000
# leaves room for both the reasoning trace and the final JSON response.
LLM_ANALYSIS_MAX_TOKENS = 3000
# Automatic-retry ceiling for 'EMPTY content' failures: when even the default
# budget is eaten by reasoning tokens, ONE retry runs at this larger ceiling
# (never below 2x the caller's max_tokens) before the analysis is given up on.
LLM_ANALYSIS_EMPTY_RETRY_MAX_TOKENS = 12_000
LLM_ANALYSIS_TEMPERATURE = 0.0
DEFAULT_RECOMMENDATION_LIMIT = 6
# Specialty points added per detected benchmark (benchmark -> specialty mapping
# lives in the taxonomy; e.g. a card mentioning GSM8K signals math_reasoning).
BENCHMARK_SPECIALTY_BOOST = 2.0

__all__ = [
    "TAXONOMY_FILE",
    "PROFILE_CACHE_FILE",
    "TRUNCATION_FULL_LIMIT",
    "TRUNCATION_HEAD",
    "TRUNCATION_TAIL",
    "load_taxonomy",
    "load_profile_cache",
    "save_profile_cache",
    "cache_profile",
    "get_cached_profile",
    "is_hf_repo_id",
    "load_config_json",
    "fetch_hf_metadata",
    "fetch_readme_text",
    "collect_evidence",
    "score_specialties",
    "detect_languages",
    "detect_benchmarks",
    "recommend_datasets",
    "profile_model",
    "to_meta_profile",
    "normalize_lang",
    "smart_truncate",
    "build_readme_analysis_messages",
    "extract_json_object",
    "analyze_model_card_with_llm",
    "analyze_and_cache",
]

# Emergency fallback taxonomy: ONLY used when assets/model_taxonomy.json is
# missing or corrupt (convention #8: degrade, never crash). Deliberately minimal —
# the full taxonomy lives in externalized data, never in code (convention #7).
_FALLBACK_TAXONOMY: dict[str, Any] = {
    "version": 0,
    "specialties": [
        {
            "id": "general_chat",
            "label": "General Chat",
            "label_tr": "Genel Sohbet",
            "description": "Emergency fallback specialty (taxonomy asset missing/corrupt).",
            "keywords": [{"pattern": "chat", "weight": 1.0}, {"pattern": "instruct", "weight": 1.0}],
            "recommended_datasets": [
                {"dataset_id": "databricks/databricks-dolly-15k", "label": "Dolly-15k",
                 "test_type": "dolly_validation", "weight": 1.0,
                 "reason": "Default general-purpose suite (taxonomy unavailable)."}
            ],
        }
    ],
    "language_markers": {},
    "benchmarks": [],
    "defaults": {
        "fallback_specialty": "general_chat",
        "fallback_datasets": ["databricks/databricks-dolly-15k"],
    },
}


# --- Taxonomy loading (externalized data, graceful degradation) --------------------
def _sanitize_taxonomy(raw: dict) -> dict | None:
    """Drop malformed entries; return None when no usable specialty survives."""
    out: dict[str, Any] = {
        "version": raw.get("version", 0),
        "specialties": [],
        "language_markers": {},
        "benchmarks": [],
        "defaults": {},
    }
    for s in raw.get("specialties") or []:
        if not isinstance(s, dict) or not str(s.get("id") or "").strip():
            logger.warning("taxonomy: skipping malformed specialty entry: %r", s)
            continue
        keywords = [
            kw for kw in (s.get("keywords") or [])
            if isinstance(kw, dict) and str(kw.get("pattern") or "").strip()
        ]
        datasets = [
            d for d in (s.get("recommended_datasets") or [])
            if isinstance(d, dict) and str(d.get("dataset_id") or "").strip()
        ]
        out["specialties"].append({**s, "keywords": keywords, "recommended_datasets": datasets})
    if not out["specialties"]:
        return None
    for lang, markers in (raw.get("language_markers") or {}).items():
        if isinstance(markers, list):
            out["language_markers"][str(lang)] = [str(m) for m in markers if str(m).strip()]
    for b in raw.get("benchmarks") or []:
        if isinstance(b, dict) and str(b.get("id") or "").strip() and b.get("patterns"):
            out["benchmarks"].append(b)
    defaults = raw.get("defaults") if isinstance(raw.get("defaults"), dict) else {}
    out["defaults"] = {
        "fallback_specialty": str(defaults.get("fallback_specialty") or out["specialties"][0]["id"]),
        "fallback_datasets": [str(d) for d in (defaults.get("fallback_datasets") or []) if str(d).strip()],
    }
    return out


def load_taxonomy(path: str | Path = TAXONOMY_FILE) -> dict:
    """Load + validate the external taxonomy; fall back to a minimal emergency set.

    Never raises on missing/corrupt files (P0#1-style defensiveness): a warning
    is logged and ``_FALLBACK_TAXONOMY`` (deep copy) is returned instead. The
    returned dict is safe to mutate — callers never share state with the file.
    """
    p = Path(path)
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except FileNotFoundError:
        logger.warning("Taxonomy file not found (%s); using minimal fallback taxonomy.", p)
        return copy.deepcopy(_FALLBACK_TAXONOMY)
    except (OSError, ValueError) as exc:
        logger.warning("Corrupt taxonomy file (%s): %s; using minimal fallback taxonomy.", p, exc)
        return copy.deepcopy(_FALLBACK_TAXONOMY)
    if not isinstance(raw, dict):
        logger.warning("Taxonomy file %s is not a JSON object; using minimal fallback.", p)
        return copy.deepcopy(_FALLBACK_TAXONOMY)
    clean = _sanitize_taxonomy(raw)
    if clean is None:
        logger.warning("Taxonomy file %s has no usable specialties; using minimal fallback.", p)
        return copy.deepcopy(_FALLBACK_TAXONOMY)
    return clean


# --- Persistent profile cache (.cache/model_profiles.json, disk-first) ---------------
def load_profile_cache(path: str | Path = PROFILE_CACHE_FILE) -> dict:
    """Read the profile cache gracefully: missing -> {}, corrupt -> {} (+ warning)."""
    p = Path(path)
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        logger.warning("Corrupt profile cache %s: %s; starting from an empty cache.", p, exc)
        return {}
    return data if isinstance(data, dict) else {}


def save_profile_cache(cache: dict, path: str | Path = PROFILE_CACHE_FILE) -> None:
    """Atomically write the profile cache; write failures degrade to a warning."""
    if not isinstance(cache, dict):
        raise TypeError(f"cache must be a dict, got {type(cache).__name__}")
    p = Path(path)
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=f".{p.name}.", suffix=".tmp", dir=str(p.parent))
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(cache, ensure_ascii=False, indent=2))
            os.replace(tmp_path, p)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise
    except OSError as exc:
        logger.warning("Could not write profile cache %s: %s", p, exc)


def cache_profile(profile: dict, path: str | Path = PROFILE_CACHE_FILE) -> None:
    """Merge one profile into the cache file (keyed by ``model_id``).

    The read-modify-write (load -> mutate -> save) runs under ``_CACHE_LOCK``
    (Phase-3 hardening, 2026-12-22): without the lock, concurrent profiler
    threads could load the SAME cache state and the last writer would drop the
    other threads' entries. The lock makes the whole cycle atomic per profile.
    """
    if not isinstance(profile, dict) or not str(profile.get("model_id") or "").strip():
        return
    with _CACHE_LOCK:
        cache = load_profile_cache(path)
        cache[str(profile["model_id"])] = profile
        save_profile_cache(cache, path)


def get_cached_profile(model_id: str, path: str | Path = PROFILE_CACHE_FILE) -> dict | None:
    """Return the cached profile dict for ``model_id``, or None."""
    entry = load_profile_cache(path).get(str(model_id))
    return entry if isinstance(entry, dict) else None


# --- HF repo helpers (lazy imports: keep this module light) --------------------------
def is_hf_repo_id(model_id: str) -> bool:
    """True for 'org/model'-style HF repo ids (not local paths, not .gguf filenames)."""
    s = str(model_id or "").strip()
    if not s or "/" not in s:
        return False
    if s.lower().endswith(".gguf"):
        return False
    try:
        if Path(s).exists():
            return False
    except (OSError, ValueError):
        pass
    return True


def _hf_snapshot_dir(repo_id: str) -> Path | None:
    """Newest local HF cache snapshot folder for a repo id (disk-first/offline), else None.

    Mirrors the snapshot resolution inside ``core.runner.get_hf_model_dtype_label``
    without importing that torch-heavy module here.
    """
    s = str(repo_id or "").strip()
    if not s:
        return None
    try:
        from huggingface_hub.constants import HF_HUB_CACHE

        repo_cache = Path(HF_HUB_CACHE) / f"models--{s.replace('/', '--')}" / "snapshots"
        snaps = [d for d in repo_cache.iterdir() if d.is_dir()] if repo_cache.exists() else []
        if snaps:
            return max(snaps, key=lambda d: d.stat().st_mtime)
    except Exception:
        pass
    return None


def load_config_json(path: str | Path) -> dict | None:
    """Read a config.json defensively (missing/corrupt -> None)."""
    p = Path(path)
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def fetch_hf_metadata(repo_id: str, *, hf_token: str | None = None) -> dict | None:
    """Fetch HF Hub model metadata (tags/language/pipeline_tag/...); None on any failure."""
    s = str(repo_id or "").strip()
    if not s or "/" not in s:
        return None
    try:
        from huggingface_hub import HfApi

        tok = (hf_token or os.getenv("HF_TOKEN") or "").strip() or None
        info = HfApi(token=tok).model_info(repo_id=s)
        st = getattr(info, "safetensors", None)
        params = getattr(st, "parameters", None) if st is not None else None
        out: dict[str, Any] = {
            "tags": [str(t) for t in (getattr(info, "tags", None) or [])],
            "language": [str(x) for x in (getattr(info, "language", None) or [])],
            "pipeline_tag": getattr(info, "pipeline_tag", None),
            "library_name": getattr(info, "library_name", None),
            "downloads": getattr(info, "downloads", None),
            "likes": getattr(info, "likes", None),
        }
        if isinstance(params, dict) and params:
            out["safetensors_parameters"] = {
                str(k): int(v) for k, v in params.items() if isinstance(v, (int, float))
            }
        return out
    except Exception as exc:
        logger.warning("HF metadata fetch failed for %s: %s", s, exc)
        return None


def fetch_readme_text(repo_id: str, *, hf_token: str | None = None) -> str | None:
    """Resolve README.md text: local HF cache snapshot first (offline), then network."""
    s = str(repo_id or "").strip()
    snap = _hf_snapshot_dir(s)
    if snap is not None:
        readme = snap / "README.md"
        if readme.is_file():
            try:
                return readme.read_text(encoding="utf-8", errors="replace")
            except OSError:
                pass
    if not s or "/" not in s:
        return None
    try:
        import requests
        from huggingface_hub import hf_hub_url

        headers: dict[str, str] = {}
        tok = (hf_token or os.getenv("HF_TOKEN") or "").strip()
        if tok:
            headers["Authorization"] = f"Bearer {tok}"
        resp = requests.get(hf_hub_url(s, "README.md", repo_type="model"), headers=headers, timeout=15)
        if resp.status_code == 200 and resp.text.strip():
            return resp.text
        logger.warning("README fetch for %s returned HTTP %s", s, resp.status_code)
        return None
    except Exception as exc:
        logger.warning("README fetch failed for %s: %s", s, exc)
        return None


# --- Tier 1: evidence collection --------------------------------------------------------
def _gguf_signals(gguf_path: str | Path | None) -> tuple[str, dict[str, Any]]:
    """GGUF header evidence text + structured extras (parameter_count, size_gb).

    Reuses the mature GGUF readers from ``core.runner`` (lazy import: that module
    pulls torch/transformers). Missing/unreadable files degrade to ("", {}).
    """
    if not gguf_path:
        return "", {}
    p = Path(gguf_path)
    if not p.is_file():
        logger.warning("GGUF file not found, skipping header evidence: %s", p)
        return "", {}
    try:
        from core.runner import _read_gguf_metadata, gguf_file_info
    except Exception as exc:  # runner import problems must not break profiling
        logger.warning("core.runner unavailable for GGUF evidence (%s); continuing without header.", exc)
        return "", {}
    try:
        meta = _read_gguf_metadata(p) or {}
    except Exception:
        meta = {}
    parts: list[str] = []
    arch = meta.get("general.architecture")
    size_label = meta.get("general.size_label")
    if arch:
        parts.append(str(arch))
    if size_label:
        parts.append(str(size_label))
    extras: dict[str, Any] = {}
    try:
        info = gguf_file_info(p) or {}
        if info.get("parameter_count"):
            extras["parameter_count"] = int(info["parameter_count"])
        if info.get("size_gb"):
            extras["size_gb"] = float(info["size_gb"])
    except Exception:
        pass
    return " ".join(parts), extras


def collect_evidence(
    model_id: str,
    *,
    gguf_path: str | Path | None = None,
    config: dict | None = None,
    hf_metadata: dict | None = None,
    readme_text: str | None = None,
) -> dict[str, str]:
    """Collect text evidence blobs from all available sources (Tier 1 input).

    Fields: ``name`` (repo id / filename), ``gguf`` (architecture + size label),
    ``config`` (config.json dump, capped at 4,000 chars), ``hf`` (tags/language/
    pipeline_tag/library_name), ``readme`` (smart-truncated model card). Every
    field is always present ('' when the source is unavailable) — callers may
    rely on the five keys.
    """
    evidence: dict[str, str] = {"name": str(model_id or "").strip()}
    gguf_text, _ = _gguf_signals(gguf_path)
    evidence["gguf"] = gguf_text
    if config is not None and not isinstance(config, dict):
        logger.warning("collect_evidence: config is not a dict (%s); ignoring", type(config).__name__)
        config = None
    evidence["config"] = (
        json.dumps(config, ensure_ascii=False)[:CONFIG_EVIDENCE_LIMIT] if isinstance(config, dict) else ""
    )
    if isinstance(hf_metadata, dict):
        parts = [str(t) for t in (hf_metadata.get("tags") or [])]
        parts += [str(x) for x in (hf_metadata.get("language") or [])]
        for key in ("pipeline_tag", "library_name"):
            val = hf_metadata.get(key)
            if val:
                parts.append(str(val))
        evidence["hf"] = " ".join(part for part in parts if part.strip())
    else:
        evidence["hf"] = ""
    evidence["readme"] = smart_truncate(readme_text or "")
    return evidence


# --- Tier 1: Polars vectorized scoring ---------------------------------------------------
def _match_scores(
    evidence: dict[str, str],
    pattern_rows: list[dict],
    groups: list[str],
) -> dict[str, float]:
    """Weighted literal keyword matching via Polars — the vectorized matching core.

    Builds a long-format keyword frame (group, lowercase pattern, weight, field)
    joined against the evidence frame (each source field + an 'all' concatenation),
    then scores with ``str.count_matches(pattern, literal=True)`` so one Rust pass
    evaluates every (keyword × evidence) pair. Returns ``{group: weighted hits}``
    for every group (0.0 when nothing matched).
    """
    scores = {g: 0.0 for g in groups}
    rows = [
        {
            "group": str(r["group"]),
            "pattern": str(r["pattern"]).lower(),
            "weight": float(r.get("weight", 1.0)),
            "field": str(r.get("field") or "all"),
        }
        for r in pattern_rows
        if str(r.get("pattern") or "").strip()
    ]
    if not rows:
        return scores
    kw_df = pl.DataFrame(
        rows,
        schema={"group": pl.String, "pattern": pl.String, "weight": pl.Float64, "field": pl.String},
    )
    ev_rows = [{"field": f, "text": (t or "").lower()} for f, t in evidence.items() if (t or "").strip()]
    ev_rows.append(
        {"field": "all", "text": " ".join((t or "").lower() for t in evidence.values()).strip()}
    )
    ev_df = pl.DataFrame(ev_rows, schema={"field": pl.String, "text": pl.String})
    joined = kw_df.join(ev_df, on="field", how="left")
    scored = joined.with_columns(
        pl.col("text").fill_null("").str.count_matches(pl.col("pattern"), literal=True).alias("hits")
    )
    totals = scored.group_by("group").agg((pl.col("hits") * pl.col("weight")).sum().alias("score"))
    for row in totals.iter_rows(named=True):
        if row["group"] in scores:
            scores[row["group"]] = float(row["score"] or 0.0)
    return scores


def score_specialties(evidence: dict[str, str], taxonomy: dict) -> dict[str, float]:
    """Tier-1 specialty scores: weighted keyword hits per specialty (Polars)."""
    rows: list[dict] = []
    groups: list[str] = []
    for s in taxonomy.get("specialties", []):
        sid = str(s.get("id") or "")
        if not sid:
            continue
        groups.append(sid)
        for kw in s.get("keywords", []):
            if not isinstance(kw, dict):
                continue
            for field in (kw.get("fields") or ["all"]):
                rows.append(
                    {"group": sid, "pattern": kw.get("pattern", ""), "weight": kw.get("weight", 1.0),
                     "field": field}
                )
    return _match_scores(evidence, rows, groups)


def detect_languages(evidence: dict[str, str], taxonomy: dict) -> dict[str, int]:
    """Language-marker hit counts from evidence text.

    HF models usually carry an authoritative ``language`` list in their Hub
    metadata (surfaced separately as ``hf_languages``); markers are the offline
    name/README heuristic for local models.
    """
    markers_map = taxonomy.get("language_markers") or {}
    rows = [
        {"group": str(lang), "pattern": m, "weight": 1.0, "field": "all"}
        for lang, markers in markers_map.items()
        for m in (markers or [])
    ]
    groups = [str(k) for k in markers_map]
    scores = _match_scores(evidence, rows, groups)
    return {k: int(v) for k, v in scores.items()}


def detect_benchmarks(evidence: dict[str, str], taxonomy: dict) -> list[str]:
    """Benchmark names detected in the evidence (e.g. a model card mentioning GSM8K)."""
    rows: list[dict] = []
    order: list[str] = []
    for b in taxonomy.get("benchmarks", []):
        if not isinstance(b, dict) or not b.get("id"):
            continue
        order.append(str(b["id"]))
        for p in b.get("patterns") or []:
            rows.append({"group": str(b["id"]), "pattern": p, "weight": 1.0, "field": "all"})
    scores = _match_scores(evidence, rows, order)
    return [gid for gid in order if scores.get(gid, 0.0) > 0]


def _apply_benchmark_boost(
    scores: dict[str, float],
    detected_benchmarks: list[str],
    taxonomy: dict,
) -> dict[str, float]:
    """Add ``BENCHMARK_SPECIALTY_BOOST`` per detected benchmark's mapped specialty.

    A model card mentioning GSM8K/Dolly/IFEval is a specialty signal even when the
    model NAME carries no keyword (e.g. ``dolly-Qwen3-8B``). Returns a new dict;
    unknown specialty ids are ignored.
    """
    out = dict(scores)
    if not detected_benchmarks:
        return out
    bench_by_id = {str(b.get("id")): b for b in taxonomy.get("benchmarks", []) if isinstance(b, dict)}
    boosts: dict[str, float] = {}
    for bid in detected_benchmarks:
        b = bench_by_id.get(bid)
        if b and b.get("specialty"):
            sid = str(b["specialty"])
            boosts[sid] = boosts.get(sid, 0.0) + BENCHMARK_SPECIALTY_BOOST
    for sid, add in boosts.items():
        if sid in out:
            out[sid] = round(out[sid] + add, 4)
    return out


def recommend_datasets(
    specialty_scores: dict[str, float],
    detected_benchmarks: list[str],
    taxonomy: dict,
    *,
    max_items: int = DEFAULT_RECOMMENDATION_LIMIT,
) -> list[dict]:
    """Rank HF dataset recommendations: benchmark-linked first, then specialty-driven.

    A benchmark detected in the model card/name boosts its canonical dataset to
    the top; remaining slots follow specialty score order (ties keep taxonomy
    order). With no signal at all, the taxonomy's fallback datasets are returned.
    """
    recs: list[dict] = []
    seen: set[str] = set()
    source_priority = {"benchmark": 0, "specialty": 1, "default": 2}

    def _add(entry: dict, source: str, boost: float) -> None:
        ds_id = str(entry.get("dataset_id") or "").strip()
        if not ds_id or ds_id in seen:
            return
        seen.add(ds_id)
        recs.append(
            {
                "dataset_id": ds_id,
                "label": str(entry.get("label") or ds_id.rsplit("/", 1)[-1]),
                "test_type": str(entry.get("test_type") or "general"),
                "reason": str(entry.get("reason") or ""),
                "source": source,
                "boost": round(float(boost), 3),
            }
        )

    bench_by_id = {str(b.get("id")): b for b in taxonomy.get("benchmarks", []) if isinstance(b, dict)}
    for bid in detected_benchmarks:
        b = bench_by_id.get(bid)
        if not b or not b.get("dataset_id"):
            continue
        _add(
            {"dataset_id": b["dataset_id"], "label": b.get("label", bid), "test_type": "benchmark_probe",
             "reason": f"Model card/name references {b.get('label', bid)}."},
            "benchmark",
            3.0,
        )

    ranked = sorted(taxonomy.get("specialties", []), key=lambda s: -float(specialty_scores.get(str(s.get("id")), 0.0)))
    for s in ranked:
        sid = str(s.get("id") or "")
        score = float(specialty_scores.get(sid, 0.0))
        if score <= 0:
            continue
        for ds in s.get("recommended_datasets", []):
            if isinstance(ds, dict):
                _add(ds, "specialty", score)

    if not recs:
        for ds_id in (taxonomy.get("defaults") or {}).get("fallback_datasets", []):
            _add(
                {"dataset_id": ds_id, "reason": "Default general-purpose suite (no strong specialty signal)."},
                "default",
                1.0,
            )

    recs.sort(key=lambda r: (source_priority.get(r["source"], 9), -r["boost"]))
    return recs[: max(0, int(max_items))]


def to_meta_profile(profile: dict) -> dict:
    """Compact profile summary for ``meta.json`` v2 ``model_*.profile`` (TASK_SPEC §2)."""
    datasets = profile.get("recommended_datasets") or []
    top = datasets[0].get("dataset_id") if datasets and isinstance(datasets[0], dict) else None
    return {"specialty": profile.get("specialty"), "top_dataset": top}


# --- Main Tier-1 entry point ---------------------------------------------------------------
def profile_model(
    model_id: str,
    *,
    gguf_path: str | Path | None = None,
    config: dict | None = None,
    config_path: str | Path | None = None,
    hf_metadata: dict | None = None,
    readme_text: str | None = None,
    allow_network: bool = False,
    hf_token: str | None = None,
    use_local_hf_cache: bool = True,
    taxonomy: dict | None = None,
    cache_path: str | Path | None = None,
    use_cache: bool = True,
    refresh: bool = False,
) -> dict:
    """Profile one model (Tier 1) and persist the result to the profile cache.

    Cache contract:

    * A cached entry is reused when it exists, ``refresh`` is False, ``allow_network``
      is False, NO fresh evidence arguments were passed, and its
      ``taxonomy_version`` matches the loaded taxonomy (editing
      ``assets/model_taxonomy.json`` invalidates it).
    * Tier-1 recomputation always PRESERVES a stored ``llm_analysis`` (Tier 2 is
      expensive); ``refresh=True`` clears it.
    * ``use_cache=False`` skips cache reads (writes still happen).
    * ``allow_network=True`` bypasses cache reads: an explicit online-enrichment
      request must not be answered by a stale offline entry.

    Network is strictly opt-in (``allow_network=True``). With
    ``use_local_hf_cache=True`` (default) an already-downloaded HF snapshot
    contributes ``config.json``/``README.md`` offline — disk-first, zero cost.
    """
    sid = str(model_id or "").strip()
    if not sid:
        raise ValueError("model_id is required")
    tax = taxonomy if isinstance(taxonomy, dict) else load_taxonomy()
    cpath = Path(cache_path) if cache_path is not None else PROFILE_CACHE_FILE
    tax_version = tax.get("version", 0)

    fresh_evidence = any(arg is not None for arg in (gguf_path, config, config_path, hf_metadata, readme_text))
    cached_entry: dict | None = None
    if use_cache and not refresh:
        cached_entry = get_cached_profile(sid, cpath)
        if (
            isinstance(cached_entry, dict)
            and not fresh_evidence
            and not allow_network
            and cached_entry.get("taxonomy_version") == tax_version
        ):
            return cached_entry

    # Optional enrichment: network (opt-in) and local HF snapshot (disk-first).
    is_repo = is_hf_repo_id(sid)
    if hf_metadata is None and allow_network and is_repo:
        hf_metadata = fetch_hf_metadata(sid, hf_token=hf_token)
    if readme_text is None and is_repo:
        if allow_network:
            readme_text = fetch_readme_text(sid, hf_token=hf_token)
        elif use_local_hf_cache:
            snap = _hf_snapshot_dir(sid)
            readme_file = snap / "README.md" if snap is not None else None
            if readme_file is not None and readme_file.is_file():
                try:
                    readme_text = readme_file.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    readme_text = None
    if config is None and config_path is None and use_local_hf_cache and is_repo:
        snap = _hf_snapshot_dir(sid)
        if snap is not None:
            config = load_config_json(snap / "config.json")
    if config is None and config_path is not None:
        config = load_config_json(config_path)

    evidence = collect_evidence(
        sid, gguf_path=gguf_path, config=config, hf_metadata=hf_metadata, readme_text=readme_text
    )
    scores = score_specialties(evidence, tax)
    languages = detect_languages(evidence, tax)
    benchmarks = detect_benchmarks(evidence, tax)
    scores = _apply_benchmark_boost(scores, benchmarks, tax)

    ranked = sorted(scores.items(), key=lambda kv: -kv[1])  # stable: ties keep taxonomy order
    total = sum(scores.values())
    top_id, top_score = ranked[0] if ranked else (None, 0.0)
    if top_id is None or top_score <= 0:
        top_id = str((tax.get("defaults") or {}).get("fallback_specialty") or "general_chat")
        top_score = 0.0
    labels = {str(s.get("id")): s for s in tax.get("specialties", []) if isinstance(s, dict)}
    top_label = labels.get(top_id, {})

    profile: dict[str, Any] = {
        "model_id": sid,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "tier": 1,
        "taxonomy_version": tax_version,
        "specialty": top_id,
        "specialty_label": top_label.get("label", top_id),
        "specialty_label_tr": top_label.get("label_tr", top_label.get("label", top_id)),
        "confidence": round(top_score / total, 4) if total > 0 else 0.0,
        "specialty_scores": {k: round(float(v), 4) for k, v in ranked},
        "language_scores": languages,
        "hf_languages": (
            [str(x) for x in (hf_metadata.get("language") or [])] if isinstance(hf_metadata, dict) else []
        ),
        "detected_benchmarks": benchmarks,
        "recommended_datasets": recommend_datasets(scores, benchmarks, tax),
        "evidence_sources": sorted(k for k, v in evidence.items() if (v or "").strip()),
        "llm_analysis": None,
    }
    _, gguf_extras = _gguf_signals(gguf_path)
    if gguf_extras:
        profile["gguf_info"] = gguf_extras

    # Preserve existing Tier-2 analyses (stored per UI language) unless this is an
    # explicit refresh: Tier-1 recomputation is free, Tier-2 judge calls are not.
    if not refresh and isinstance(cached_entry, dict):
        prev_by_lang = cached_entry.get("llm_analyses_by_lang")
        if isinstance(prev_by_lang, dict):
            preserved = {
                str(k): copy.deepcopy(v)
                for k, v in prev_by_lang.items()
                if str(k).strip() and isinstance(v, dict) and v
            }
            if preserved:
                profile["llm_analyses_by_lang"] = preserved
        prev_llm = cached_entry.get("llm_analysis")
        if isinstance(prev_llm, dict) and prev_llm:
            profile["llm_analysis"] = prev_llm
            prev_lang = str(cached_entry.get("llm_analysis_lang") or "").strip()
            if prev_lang:
                profile["llm_analysis_lang"] = normalize_lang(prev_lang)
        if profile.get("llm_analysis") or profile.get("llm_analyses_by_lang"):
            profile["tier"] = 2
    cache_profile(profile, cpath)
    return profile


# --- Tier 2: optional LLM deep analysis (smart truncation) --------------------------------
def smart_truncate(
    text: str | None,
    *,
    full_limit: int = TRUNCATION_FULL_LIMIT,
    head: int = TRUNCATION_HEAD,
    tail: int = TRUNCATION_TAIL,
    marker: str | None = None,
) -> str:
    """Smart truncation (TASK_SPEC Pillar 2 Tier 2).

    Full text when it fits in ``full_limit`` (default 15,000 chars); otherwise
    ``head`` (10,000) chars + marker + ``tail`` (5,000) chars — keeping both the
    model-card intro and the trailing license/evaluation sections.
    """
    s = text if isinstance(text, str) else ("" if text is None else str(text))
    if len(s) <= full_limit:
        return s
    head_part = s[:head]
    tail_part = s[-tail:] if tail > 0 else ""
    omitted = len(s) - len(head_part) - len(tail_part)
    if marker is None:
        marker = f"\n\n[... {omitted:,} middle characters omitted by smart_truncate ...]\n\n"
    return f"{head_part}{marker}{tail_part}"


_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def extract_json_object(text: str | None) -> dict | None:
    """Robustly extract the first JSON object from LLM output (fences/prose tolerated)."""
    if not text:
        return None
    t = str(text).strip()
    m = _JSON_FENCE_RE.search(t)
    if m:
        t = m.group(1).strip()
    start, end = t.find("{"), t.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        obj = json.loads(t[start : end + 1])
    except ValueError:
        return None
    return obj if isinstance(obj, dict) else None


def normalize_lang(lang: Any) -> str:
    """Canonical UI/analysis language code: ``"tr"`` or ``"en"``.

    Accepts the UI's loose spellings (``"TR"``, ``"tr"``, ``"tr-TR"``, ``"Türkçe"``,
    ``"English"`` …): anything Turkish-ish maps to ``"tr"``; everything else
    (including empty/None) falls back to ``"en"``. Used to key the Tier-2 cache
    per ``(model_id, lang)`` and to pick the prompt's output-language rules.
    """
    s = str(lang or "").strip().lower()
    if s.startswith(("tr", "tu")) or "türk" in s or "turk" in s:
        return "tr"
    return "en"


# Turkish free-text contract for the Tier-2 judge (UI language alignment):
# natural, end-user-friendly Turkish under strict TDK rules — NOT translationese.
_TURKISH_FREE_TEXT_RULES = (
    "Write every free-text field (capabilities, why, summary) in natural, fluent, "
    "end-user-friendly Turkish that strictly follows TDK (Türk Dil Kurumu) spelling "
    "and punctuation rules:\n"
    "- Avoid literal translationese (çeviri kokan edilgen/devrik ifadeler); use clear, "
    "direct, active sentences a non-expert end user can follow.\n"
    "- Capitalization: capitalize only the first word of a sentence or heading — never "
    "English-style Title Case.\n"
    "- Punctuation: never put a space before commas, full stops, colons, semicolons, "
    "question marks or dashes; put exactly one space after them.\n"
    "- Suffix attachment: the conjunctions de/da and ki are written as separate words; "
    "suffixes on proper nouns and acronyms are separated by an apostrophe (JSON'a, "
    "GSM8K'da), while language names are common nouns and take no apostrophe (write "
    "Türkçenin, never Türkçe'nin).\n"
    "- Keep technical benchmark/format identifiers accurate (JSON, ROUGE, IFEval, "
    "HumanEval, GSM8K) and explain what each one measures in plain Turkish."
)


def build_readme_analysis_messages(
    model_id: str,
    readme_excerpt: str,
    taxonomy: dict,
    *,
    lang: str = "en",
) -> list[dict]:
    """System+user messages asking the active judge for a structured model-card analysis.

    The specialty ids and benchmark labels are injected from the taxonomy so the
    prompt always matches the externalized data (convention #7). Free-text fields
    follow the active UI language (``normalize_lang``): Turkish under strict TDK
    rules for ``lang="tr"`` (natural, fluent, end-user-friendly — no translationese),
    English otherwise.
    """
    spec_ids = [str(s.get("id")) for s in taxonomy.get("specialties", []) if s.get("id")]
    score_slots = ", ".join(f'"{sid}": <0-3 integer>' for sid in spec_ids)
    bench_labels = ", ".join(
        str(b.get("label") or b.get("id")) for b in taxonomy.get("benchmarks", []) if isinstance(b, dict)
    )
    free_text_rules = (
        _TURKISH_FREE_TEXT_RULES
        if normalize_lang(lang) == "tr"
        else "Write free-text fields (capabilities, why, summary) in English."
    )
    system = (
        "You are a model-card analyst for a local LLM evaluation laboratory. "
        "Read the (possibly truncated) model card / README below and reply with ONE single JSON "
        "object only — no markdown fences, no commentary, no trailing text. Use exactly this schema:\n"
        "{"
        f'"specialty_scores": {{{score_slots}}}, '
        '"capabilities": ["short capability strings"], '
        '"recommended_tests": [{"test_type": "<snake_case>", "why": "<one short sentence>"}], '
        '"summary": "<at most two sentences>"'
        "}\n"
        "Score every specialty 0-3 by how strongly the model card indicates it "
        "(0 = no evidence, 3 = explicitly stated). Benchmarks worth watching for: "
        f"{bench_labels}. " + free_text_rules
    )
    user = f"Model: {model_id or 'unknown'}\n---\n{readme_excerpt or ''}"
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def _extract_message_content(resp: Any) -> str:
    """Pull message content out of an OpenAI-style (or dict) completion response."""
    if resp is None:
        return ""
    if isinstance(resp, dict):
        choices = resp.get("choices") or []
        if choices and isinstance(choices[0], dict):
            msg = choices[0].get("message") or {}
            return str(msg.get("content") or "") if isinstance(msg, dict) else ""
        return ""
    choices = getattr(resp, "choices", None) or []
    if not choices:
        return ""
    msg = getattr(choices[0], "message", None)
    return str(getattr(msg, "content", "") or "")


def _normalize_llm_analysis(
    parsed: dict,
    *,
    model_id: str,
    judge_model: str,
    taxonomy: dict,
    lang: str = "en",
) -> dict | None:
    """Coerce LLM JSON into the stored ``llm_analysis`` shape; None when it has no signal."""
    valid_ids = [str(s.get("id")) for s in taxonomy.get("specialties", []) if s.get("id")]
    valid_set = set(valid_ids)
    raw_scores = parsed.get("specialty_scores")
    scores: dict[str, int] = {}
    if isinstance(raw_scores, dict):
        for k, v in raw_scores.items():
            if str(k) not in valid_set:
                continue
            try:
                iv = int(round(float(v)))
            except (TypeError, ValueError):
                continue
            scores[str(k)] = max(0, min(3, iv))  # clamp to the 0-3 contract
    caps_raw = parsed.get("capabilities")
    capabilities = (
        [c.strip()[:120] for c in caps_raw if isinstance(c, str) and c.strip()][:12]
        if isinstance(caps_raw, list)
        else []
    )
    tests_raw = parsed.get("recommended_tests")
    recommended_tests: list[dict] = []
    if isinstance(tests_raw, list):
        for t in tests_raw[:10]:
            if isinstance(t, dict):
                tt = str(t.get("test_type") or "").strip()[:60]
                if tt:
                    recommended_tests.append({"test_type": tt, "why": str(t.get("why") or "").strip()[:200]})
            elif t is not None and str(t).strip():
                recommended_tests.append({"test_type": str(t).strip()[:60], "why": ""})
    suggested = None
    if scores:
        best = max(scores.values())
        suggested = next((sid for sid in valid_ids if scores.get(sid) == best), None)
    summary = str(parsed.get("summary") or "").strip()[:600]
    if not scores and not capabilities and not recommended_tests and not summary:
        return None  # no usable signal
    return {
        "source": "llm",
        "model_id": model_id,
        "judge_model": judge_model,
        "lang": normalize_lang(lang),  # UI language this analysis was written in
        "analyzed_at": datetime.now().isoformat(timespec="seconds"),
        "specialty_scores": scores,
        "suggested_specialty": suggested,
        "capabilities": capabilities,
        "recommended_tests": recommended_tests,
        "summary": summary,
    }


def _is_empty_content_error(exc: BaseException) -> bool:
    """True when ``core.runner._create_completion`` reports an EMPTY judge reply.

    Reasoning models burn the whole ``max_tokens`` budget on internal thinking
    tokens and return no final content; ``_create_completion`` then raises
    ``RuntimeError("'<model>' returned EMPTY content ...")``. Detected by
    message (case-insensitive) so the Tier-2 caller can retry with headroom.
    """
    return "empty content" in str(exc or "").lower()


def _fail(error_out: dict | None, stage: str, reason: str) -> None:
    """Record a concise Tier-2 failure reason for UI surfacing (Fix 2, 2026-12-21).

    ``error_out`` is an optional caller-owned dict; when provided it receives
    ``{"stage": <where it failed>, "reason": <concise single-line reason>}`` so
    the UI can show the ACTUAL cause (e.g. the judge's 400 message) in its
    warning banner instead of a generic one. Never raises.
    """
    if error_out is None:
        return
    error_out["stage"] = stage
    error_out["reason"] = reason.strip()[:400]


def analyze_model_card_with_llm(
    readme_text: str | None,
    *,
    client: Any,
    model_name: str,
    model_id: str = "",
    lang: str = "en",
    max_tokens: int = LLM_ANALYSIS_MAX_TOKENS,
    temperature: float = LLM_ANALYSIS_TEMPERATURE,
    should_stop: Callable[[], bool] | None = None,
    taxonomy: dict | None = None,
    error_out: dict | None = None,
) -> dict | None:
    """Tier 2: LLM deep analysis of a model card via the ACTIVE JUDGE (cloud or local).

    The README is smart-truncated (15K full / 10K head + 5K tail) before sending.
    Completions go through ``core.runner._create_completion`` (project convention
    #3), so the same path serves cloud judges and local OpenAI-compatible
    endpoints — including its ``max_tokens`` -> ``max_completion_tokens``
    translation for newer OpenAI reasoning/chat models (Fix 2, 2026-12-21);
    ``should_stop`` keeps token-level stop semantics (convention #2).
    Returns the normalized ``llm_analysis`` dict, or None on empty input, judge
    errors or unparseable output (graceful degradation — never raises). When
    ``error_out`` (a dict) is given, the concise failure reason is also stored
    there as ``{"stage", "reason"}`` for UI warning banners.

    Reasoning-model headroom (2026-12-21): the default budget is 3000 tokens
    (was 700 — gpt-6-luna-style reasoning models ate all of it on internal
    thinking tokens); if the judge STILL raises an ``EMPTY content`` error,
    one automatic retry runs at ``LLM_ANALYSIS_EMPTY_RETRY_MAX_TOKENS`` (or
    2x the caller's budget, whichever is larger) so both the reasoning trace
    and the final JSON have room. Other errors are never retried.
    """
    if not (readme_text or "").strip():
        logger.warning("Tier-2 analysis skipped: empty README for %r", model_id)
        _fail(error_out, "input", "empty README — nothing to analyze")
        return None
    tax = taxonomy if isinstance(taxonomy, dict) else load_taxonomy()
    messages = build_readme_analysis_messages(model_id, smart_truncate(readme_text), tax, lang=lang)
    try:
        from core.runner import _create_completion  # lazy: torch-heavy module

        resp = _create_completion(
            client, model_name, messages, max_tokens, temperature, False, should_stop=should_stop
        )
        content = _extract_message_content(resp)
    except Exception as exc:
        if not _is_empty_content_error(exc):
            reason = f"{type(exc).__name__}: {exc}"
            logger.warning("Tier-2 LLM analysis failed for %r: %s", model_id, exc)
            _fail(error_out, "judge_call", reason)
            return None
        # Reasoning model exhausted the budget on internal thinking tokens ->
        # EMPTY content. ONE automatic retry with a larger ceiling (>= 2x the
        # caller's budget, floored at LLM_ANALYSIS_EMPTY_RETRY_MAX_TOKENS).
        retry_max = max(int(max_tokens) * 2, LLM_ANALYSIS_EMPTY_RETRY_MAX_TOKENS)
        logger.warning(
            "Tier-2 LLM analysis for %r returned EMPTY content at max_tokens=%s; "
            "retrying once with max_tokens=%s (reasoning-model headroom).",
            model_id, max_tokens, retry_max,
        )
        try:
            resp = _create_completion(
                client, model_name, messages, retry_max, temperature, False, should_stop=should_stop
            )
            content = _extract_message_content(resp)
        except Exception as exc:
            reason = f"{type(exc).__name__}: {exc}"
            logger.warning("Tier-2 LLM analysis failed for %r on retry: %s", model_id, exc)
            _fail(error_out, "judge_call", reason)
            return None
    parsed = extract_json_object(content)
    if parsed is None:
        logger.warning("Tier-2 LLM analysis returned unparseable JSON for %r", model_id)
        _fail(error_out, "parse", "judge output was not valid JSON (no JSON object found)")
        return None
    normalized = _normalize_llm_analysis(
        parsed, model_id=model_id, judge_model=str(model_name or ""), taxonomy=tax, lang=lang
    )
    if normalized is None:
        logger.warning("Tier-2 LLM analysis carried no usable signal for %r", model_id)
        _fail(error_out, "normalize", "judge output carried no usable capability signal")
    return normalized


def analyze_and_cache(
    model_id: str,
    readme_text: str | None,
    *,
    client: Any,
    model_name: str,
    lang: str = "en",
    max_tokens: int = LLM_ANALYSIS_MAX_TOKENS,
    temperature: float = LLM_ANALYSIS_TEMPERATURE,
    should_stop: Callable[[], bool] | None = None,
    taxonomy: dict | None = None,
    cache_path: str | Path | None = None,
    error_out: dict | None = None,
) -> dict | None:
    """Run Tier-2 analysis, attach it to the model's cached profile and persist.

    Ensures a Tier-1 profile exists first (offline, cache-aware). Results are
    cached per ``(model_id, lang)``: the profile stores ``llm_analyses_by_lang``
    (``{"tr": ..., "en": ...}``) so a Turkish and an English analysis never
    clobber each other, while ``llm_analysis`` / ``llm_analysis_lang`` always
    point at the most recent one for display. Returns the updated profile dict,
    or None when the LLM analysis failed (profile/cache left untouched). When
    ``error_out`` (a dict) is given, the concise failure reason is stored there
    as ``{"stage", "reason"}`` for UI warning banners.
    """
    sid = str(model_id or "").strip()
    if not sid:
        raise ValueError("model_id is required")
    lang_key = normalize_lang(lang)
    llm = analyze_model_card_with_llm(
        readme_text,
        client=client,
        model_name=model_name,
        model_id=sid,
        lang=lang_key,
        max_tokens=max_tokens,
        temperature=temperature,
        should_stop=should_stop,
        taxonomy=taxonomy,
        error_out=error_out,
    )
    if llm is None:
        return None
    profile = profile_model(sid, taxonomy=taxonomy, cache_path=cache_path)
    profile = dict(profile)
    prev_by_lang = profile.get("llm_analyses_by_lang")
    by_lang: dict[str, dict] = (
        {str(k): v for k, v in prev_by_lang.items() if str(k).strip() and isinstance(v, dict) and v}
        if isinstance(prev_by_lang, dict)
        else {}
    )
    by_lang[lang_key] = llm  # (model_id, lang) slot — TR and EN never collide
    profile["llm_analyses_by_lang"] = by_lang
    profile["llm_analysis"] = llm
    profile["llm_analysis_lang"] = lang_key
    profile["tier"] = 2
    profile["generated_at"] = datetime.now().isoformat(timespec="seconds")
    cache_profile(profile, cache_path if cache_path is not None else PROFILE_CACHE_FILE)
    return profile
