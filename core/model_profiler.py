"""Model Profiler & Taxonomy for Eval Lab (Step 2 — Pillar 2).

Scores a model's specialty (coding / Turkish / math & reasoning / general chat /
instruction following / hallucination & safety) and recommends sector-standard
Hugging Face datasets via a 2-tier hybrid design (TASK_SPEC §1 Pillar 2):

* **Tier 1 — Taxonomy dictionary + metadata (default, zero-cost, offline-safe):**
  the external ``assets/model_taxonomy.json`` (weighted keyword priors, language
  markers, benchmark names, dataset recommendations) is matched against collected
  evidence — model repo id / filename, GGUF header (``gguf_file_info`` +
  architecture), ``config.json``, optional HF API metadata (``tags``, ``language``,
  ``pipeline_tag``) and ``README.md`` — with pure-Python literal substring matching
  (``str.count`` — the non-overlapping count, bit-identical to the old Polars
  ``str.count_matches(literal=True)`` core since the 2026-12-24 Windows
  access-violation fix). Results cache disk-first into
  ``.cache/model_profiles.json``. NO LOCAL MODEL is blind to the Hub (2026-12-24
  unification): ``normalize_local_model_query`` turns every local identifier shape
  — a GGUF file/path, a local HF path or ``models--org--repo`` cache directory, an
  Ollama / LM Studio / Unsloth / vLLM / Custom-URL bridge id (registry tags such as
  ``qwen3:8b`` or ``SparkLLM/Spark-X2.6-4B:latest`` included) — into canonical Hub
  candidates, and ``resolve_hf_repo_for_gguf`` resolves them (GGUF header
  ``general.repo_url`` first, then a DIRECT ``org/repo`` lookup, then a
  quant-stripped Hub search sorted by downloads). So an ``allow_network=True``
  profile of ``models/KTS-Bilge-9B-Sohbet-Q8_0.gguf`` OR of an Ollama-served
  ``qwen3:8b`` ingests the very same README / tags / languages that a profile of
  its Hub repo (``AlperKTS/KTS-Bilge-9B-Sohbet-GGUF``) would. CLOUD API endpoints
  (``api.openai.com`` / ``api.anthropic.com``) are never enriched this way.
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
calls are strictly opt-in (``allow_network=True``), retry occasional transient TCP
resets (WinError 10054 / "Connection aborted.") a bounded number of times, and
never raise. Heavy
dependencies (``core.runner`` → torch/transformers, ``huggingface_hub``,
``openai``, ``requests``) are lazy-imported inside functions so this module stays
fast to import and offline-safe by default.
"""
from __future__ import annotations

import copy
import errno
import json
import logging
import os
import re
import tempfile
import threading
import time
import urllib.error
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

# Polars is NOT used by this module at all (2026-12-24 Windows AV fix): the
# _match_scores() scoring core used to run Polars' Rust ``with_columns`` kernels
# inside Streamlit's worker thread (``_run_script_thread``, Python 3.12 /
# Windows) and died with ``Windows fatal exception: access violation``. It is
# pure Python now (fuzz-verified bit-identical to the old Polars computation),
# so ``profile_model(...)`` never touches native Polars C/Rust code on the
# Eval-Lab page's startup path — or on ANY thread.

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

# --- Hugging Face repo discovery for LOCAL GGUF files (2026-12-23) ---------------------------
# A locally downloaded GGUF (``models/KTS-Bilge-9B-Sohbet-Q8_0.gguf``) carries no
# ``org/`` prefix, so ``is_hf_repo_id`` treats it as purely offline and the whole
# Hub half of the evidence (``README.md`` / tags / languages) stayed unreachable
# even though its official repo (``AlperKTS/KTS-Bilge-9B-Sohbet-GGUF``) ships a
# rich model card. ``resolve_hf_repo_for_gguf`` closes that gap (see its docstring).
HF_API_MODELS_URL = "https://huggingface.co/api/models"
# Deliberately short: repo discovery is a best-effort enrichment INSIDE Tier-1 /
# Tier-2, so a slow or dead Hub must never stall the caller (convention #8).
HF_API_TIMEOUT_SEC = 8.0
# Transient network resets (2026-12-23): Windows occasionally drops an established
# huggingface.co connection mid-flight — WinError 10054 (WSAECONNRESET, "Varolan bir
# bağlantı ... zorla kapatıldı" / "Connection aborted.") — and these are OCCASIONAL,
# not fatal. All three Hub fetch primitives (_hf_api_json / fetch_readme_text /
# fetch_hf_metadata) therefore retry a bounded number of times with a short linear
# backoff before degrading to None (convention #8). Deterministic failures (HTTP
# status, bad JSON) are NOT retried — a 404 stays a 404 no matter how many times
# you ask.
HF_HTTP_MAX_ATTEMPTS = 3          # 1 initial try + 2 retries
HF_HTTP_RETRY_BACKOFF_SEC = 0.35  # sleep = backoff * attempt (0.35s, then 0.70s)
# Errnos treated as an occasional socket reset: 10054 = WSAECONNRESET (Windows);
# ECONNRESET is the same fault on POSIX (104 on Linux/macOS).
_TRANSIENT_ERRNOS = frozenset({10054, errno.ECONNRESET})
HF_SEARCH_LIMIT = 5
# Below this stem length a Hub search only produces noise (every repo "matches").
HF_SEARCH_MIN_STEM_LEN = 4
# How many hits may be detail-fetched for their file list per search (bounded HTTP).
HF_REPO_DETAIL_FETCH_LIMIT = 2
# Match ladder of one Hub hit (see ``_score_hub_repo``): the repo that actually
# SHIPS the file outranks every name-only match, and downloads/likes are a
# tie-break capped strictly below the acceptance floor.
HF_SCORE_EXACT_FILE = 1000
HF_SCORE_STEM_GGUF_FILE = 400
HF_SCORE_TAIL_IS_STEM_GGUF = 350
HF_SCORE_TAIL_STARTS_WITH_STEM = 150
HF_SCORE_TAIL_CONTAINS_STEM = 60
HF_SCORE_SHIPS_GGUF = 20
HF_SCORE_POPULARITY_MAX = 30
# Acceptance floor: a repo whose id merely CONTAINS the stem (60 + 20 + 30 = 110)
# is rejected — a loose substring hit must never masquerade as the model's repo.
HF_REPO_MATCH_MIN_SCORE = 120

# --- In-memory SESSION cache for the three Hub lookup primitives (2026-12-23) ---------------------
# Tier-1 profiling (Model A + Model B) and the Tier-2 worker steps resolve the SAME local GGUF
# (``resolve_hf_repo_for_gguf``), read the SAME repo metadata (``fetch_hf_metadata``) and fetch
# the SAME repo card (``fetch_readme_text``) over and over — once per Streamlit rerun — so the app
# re-queried huggingface.co/api/models, re-fetched ``model_info`` and re-downloaded the same
# README on every rerun. A local-GGUF enrichment issues all THREE calls for one repo, so all three
# are pure within a session and their outcomes are memoized HERE (in-memory only — nothing
# touches disk):
#
#   _GGUF_REPO_CACHE    canonical GGUF file name (lower-cased) + token presence -> repo id OR None.
#                       Negative results ARE cached: an unmatched/offline GGUF must not re-query
#                       the Hub on every rerun either.
#   _README_TEXT_CACHE  (repo_id.strip(), bool(hf_token)) -> README text OR None (same rule).
#   _HF_METADATA_CACHE  (repo_id.strip(), bool(hf_token)) -> metadata dict OR None (same rule).
#                       Returned as a deep copy so a caller mutating the dict can never poison the
#                       memoized entry for the rest of the session. EXCEPTION (2026-12-24): the
#                       None is memoized ONLY for the Hub's DEFINITIVE HTTP-404 negative — a
#                       transient failure whose retries were exhausted comes back as the
#                       _HF_METADATA_RETRY_LATER sentinel and skips the memo entirely, so a
#                       network hiccup can never poison the session (the next rerun re-queries).
#
# One re-entrant lock guards ALL THREE dicts (Tier-2 may run worker steps on threads), and NO
# network I/O happens while it is held — the check -> fetch -> store pattern serializes dict
# access only, never the HTTP calls. A benign race (two threads resolving the same file at once,
# last store wins) is acceptable for an idempotent lookup. ``clear_hub_lookup_caches()`` is the
# test-isolation hook and the escape hatch for a long-lived process that must re-resolve.
_GGUF_REPO_CACHE: dict[str, str | None] = {}
_README_TEXT_CACHE: dict[str, str | None] = {}
_HF_METADATA_CACHE: dict[str, dict | None] = {}
# Sentinel (2026-12-24): _fetch_hf_metadata_uncached returns THIS — not a plain None —
# when every attempt failed WITHOUT a definitive answer (transient resets exhausted,
# 5xx, offline, ...). fetch_hf_metadata still hands None to its caller, but leaves
# _HF_METADATA_CACHE untouched: only a genuine HTTP-404 (the helper's plain None) is
# a cacheable negative, so a later rerun recovers once the network settles.
_HF_METADATA_RETRY_LATER = object()
_HUB_CACHE_LOCK = threading.RLock()


def clear_hub_lookup_caches() -> None:
    """Empty ALL in-memory Hub lookup caches (tests / deliberate re-resolution)."""
    with _HUB_CACHE_LOCK:
        _GGUF_REPO_CACHE.clear()
        _README_TEXT_CACHE.clear()
        _HF_METADATA_CACHE.clear()


def _gguf_repo_cache_key(gguf_path_or_name: Any, hf_token: str | None) -> str:
    """Session-cache key: canonical file name (lower-cased; stripped string as fallback) + token presence.

    The token VALUE never enters the key — only whether one was supplied (the dicts live for the
    whole process, so no credential may be stored in them). Path shapes collapse onto the same
    file name, so a bare name, ``models/X.gguf`` and an absolute path share ONE entry per session.
    """
    raw = str(gguf_path_or_name or "").strip()
    name = Path(raw).name.lower() or raw
    return f"{name}|{1 if hf_token else 0}"


def _readme_cache_key(repo_id: str, hf_token: str | None) -> str:
    """Session-cache key: stripped repo id + token presence (see ``_gguf_repo_cache_key``)."""
    return f"{str(repo_id or '').strip()}|{1 if hf_token else 0}"


def _copy_hub_payload(payload: Any) -> Any:
    """Deep copy of a memoized Hub payload (dicts only; ``None``/scalars pass through).

    The three session caches store mutable payloads (the metadata dict), so every
    value handed to a caller — and every value stored — is a private copy. Strings
    (the README leg) and ``None`` are immutable and returned as-is.
    """
    return copy.deepcopy(payload) if isinstance(payload, dict) else payload


def _hf_metadata_cache_key(repo_id: str, hf_token: str | None) -> str:
    """Session-cache key for ``fetch_hf_metadata`` — same shape as the README key.

    Repo-scoped lookups (metadata + README) share the ``(repo id, token presence)``
    key grammar, so a token swap invalidates both legs symmetrically and no
    credential ever enters a cache key.
    """
    return _readme_cache_key(repo_id, hf_token)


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
    "resolve_hf_repo_for_gguf",
    "clear_hub_lookup_caches",
    "gguf_search_stems",
    "normalize_local_model_query",
    "strip_gguf_display_labels",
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
    """Fetch HF Hub model metadata (tags/language/pipeline_tag/...); None on any failure.

    Session memoization (2026-12-23): symmetric with ``fetch_readme_text`` — the
    outcome (metadata dict OR ``None``) is cached in ``_HF_METADATA_CACHE`` under
    ``(repo_id.strip(), bool(hf_token))``, so the repeated Tier-1 / Tier-2 calls
    for the same repo hit the Hub at most ONCE per session instead of once per
    Streamlit rerun. A DEFINITIVE miss — the Hub's genuine HTTP-404 — is memoized
    too (an absent repo must not re-query on every rerun), while a TRANSIENT
    failure (every attempt reset/offline/5xx) comes back through the
    ``_HF_METADATA_RETRY_LATER`` sentinel and is deliberately NOT memoized, so the
    next Streamlit rerun still re-queries and recovers once the network settles;
    a cached dict is handed back as a DEEP COPY so no caller can mutate the
    memoized entry. ``clear_hub_lookup_caches()`` empties the cache — tests rely
    on that.
    """
    s = str(repo_id or "").strip()
    if not s or "/" not in s:
        return None
    cache_key = _hf_metadata_cache_key(s, hf_token)
    with _HUB_CACHE_LOCK:
        if cache_key in _HF_METADATA_CACHE:
            return _copy_hub_payload(_HF_METADATA_CACHE[cache_key])
    meta = _fetch_hf_metadata_uncached(s, hf_token=hf_token)
    if meta is _HF_METADATA_RETRY_LATER:
        # Transient / non-definitive failure (e.g. WinError 10054 with ALL retries
        # exhausted): return None to the caller but leave the memo untouched —
        # only the genuine HTTP-404 negative may occupy a slot (2026-12-24).
        return None
    with _HUB_CACHE_LOCK:
        # Store a COPY and hand back ANOTHER copy: a caller mutating the dict it
        # just received (even on the very first, uncached call) can never poison
        # the memoized entry for the rest of the session.
        _HF_METADATA_CACHE[cache_key] = _copy_hub_payload(meta)
        return _copy_hub_payload(_HF_METADATA_CACHE[cache_key])


def _fetch_hf_metadata_uncached(repo_id: str, *, hf_token: str | None = None) -> Any:
    """One UNMEMOIZED ``fetch_hf_metadata`` run: ``HfApi.model_info`` + transient retries.

    Return contract (consumed by ``fetch_hf_metadata``'s memo policy):

    * metadata dict on success — always memoized;
    * plain ``None`` ONLY for the Hub's DEFINITIVE "repo does not exist" answer —
      HTTP 404 (``RepositoryNotFoundError`` / ``EntryNotFoundError`` / an
      ``HfHubHTTPError`` carrying a 404 response): a negative worth memoizing;
    * ``_HF_METADATA_RETRY_LATER`` when every attempt failed WITHOUT a definitive
      answer (transient resets exhausted — WinError 10054 and friends — or any
      other non-404 error such as 5xx / offline): the caller hands ``None`` to
      its own caller but skips the memo, so a later rerun can still recover.

    Transient-reset retries (2026-12-24) mirror ``_hf_api_json`` /
    ``fetch_readme_text``: up to ``HF_HTTP_MAX_ATTEMPTS`` total attempts with the
    same short linear backoff (``HF_HTTP_RETRY_BACKOFF_SEC * attempt``), classified
    by ``_is_transient_network_error``. Deterministic failures are never retried —
    a 404 stays a 404 no matter how many times you ask.
    """
    s = str(repo_id or "").strip()
    if not s or "/" not in s:
        return None
    try:
        from huggingface_hub import HfApi

        tok = (hf_token or os.getenv("HF_TOKEN") or "").strip() or None
        api = HfApi(token=tok)
    except Exception as exc:  # import/construction has nothing to retry
        logger.warning("HF metadata fetch failed for %s: %s", s, exc)
        return _HF_METADATA_RETRY_LATER

    for attempt in range(1, HF_HTTP_MAX_ATTEMPTS + 1):
        try:
            info = api.model_info(repo_id=s)
        except Exception as exc:
            if attempt < HF_HTTP_MAX_ATTEMPTS and _is_transient_network_error(exc):
                logger.info(
                    "HF metadata fetch for %s: transient %s, retry %d/%d in %.2fs",
                    s, type(exc).__name__, attempt, HF_HTTP_MAX_ATTEMPTS - 1,
                    HF_HTTP_RETRY_BACKOFF_SEC * attempt,
                )
                time.sleep(HF_HTTP_RETRY_BACKOFF_SEC * attempt)
                continue
            if _is_hf_repo_not_found(exc):
                # DEFINITIVE negative: memoize it (an absent repo must not re-query).
                logger.info("HF metadata: %s does not exist (HTTP 404); memoizing the negative.", s)
                return None
            logger.warning("HF metadata fetch failed for %s: %s", s, exc)
            return _HF_METADATA_RETRY_LATER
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
        # base_model provenance (2026-12-24): the upstream repo a quantization /
        # conversion repo points at — ``None`` when the card declares none.
        out["base_model"] = _base_model_from_info(info, out["tags"])
        return out
    return _HF_METADATA_RETRY_LATER  # pragma: no cover — the loop returns on every path inside the except


# --- base_model card fallback / enrichment (2026-12-24) ------------------------------------
# Quantization / conversion repos (``unsloth/Qwen4-35B-A3B-GGUF``) ship llama.cpp
# USAGE INSTRUCTIONS in their own README — the real benchmarks, specialty keywords,
# languages and model card live on the UPSTREAM repo their HF metadata points at via
# ``base_model`` (``Qwen/Qwen4-35B-A3B``). Without following that pointer a local
# GGUF of such a repo scores blind ("General Chat — Confidence 0%"), so the
# metadata leg extracts the pointer and ``merge_base_model_evidence`` merges the
# upstream card into the evidence.
# Hub tag forms: ``base_model:org/name`` and ``base_model:quantized:org/name``
# (plus the adapter/finetune/merge/inherits variants the Hub ecosystem uses).
_BASE_MODEL_TAG_RE = re.compile(
    r"^base_model:(?:(?:quantized|adapter|finetune|merge|inherits):)?\s*"
    r"([A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*)\s*$",
    re.IGNORECASE,
)


def _clean_repo_ref(value: Any) -> str:
    """Normalize a candidate HF repo id; ``""`` unless it is exactly ``org/repo``."""
    s = " ".join(str(value or "").split())
    if not s or s.lower().endswith(".gguf"):
        return ""
    parts = s.strip("/").split("/")
    if len(parts) != 2 or not all(parts):
        return ""
    return s


def _base_model_from_info(info: Any, tags: list[str]) -> str | None:
    """Upstream ``org/model`` a ``model_info`` declares — ``card_data`` first, tags second.

    ``info.card_data.base_model`` may be a string, a list or absent; the tag scan
    (``base_model:quantized:org/name`` and friends) is the fallback that also keeps
    hand-built metadata dicts working. Junk in -> ``None`` (never raises).
    """
    candidates: list[Any] = []
    card_data = getattr(info, "card_data", None)
    raw = getattr(card_data, "base_model", None) if card_data is not None else None
    if raw is not None:
        candidates.extend(raw if isinstance(raw, (list, tuple, set)) else [raw])
    for tag in tags or []:
        m = _BASE_MODEL_TAG_RE.match(str(tag).strip())
        if m:
            candidates.append(m.group(1))
    for cand in candidates:
        ref = _clean_repo_ref(cand)
        if ref:
            return ref
    return None


def resolve_base_model_repo(hf_metadata: dict | None) -> str:
    """Clean upstream ``org/model`` id declared by a metadata dict; ``"`` when none.

    Reads the ``base_model`` key :func:`_fetch_hf_metadata_uncached` extracts, and
    falls back to a ``base_model:[quantized:]org/name`` TAG scan so hand-built or
    older metadata dicts (tags only) enrich just the same.
    """
    if not isinstance(hf_metadata, dict):
        return ""
    ref = _clean_repo_ref(hf_metadata.get("base_model"))
    if ref:
        return ref
    for tag in hf_metadata.get("tags") or []:
        m = _BASE_MODEL_TAG_RE.match(str(tag).strip())
        if m:
            ref = _clean_repo_ref(m.group(1))
            if ref:
                return ref
    return ""


def _merge_hf_metadata(primary: dict | None, secondary: dict | None) -> dict | None:
    """Union-merge two ``fetch_hf_metadata`` dicts — ``primary`` wins on conflicts."""
    if not isinstance(secondary, dict):
        return primary if isinstance(primary, dict) else None
    if not isinstance(primary, dict):
        return secondary
    merged = dict(primary)
    tags = [str(t) for t in (primary.get("tags") or []) if str(t).strip()]
    for t in secondary.get("tags") or []:
        t = str(t)
        if t.strip() and t not in tags:
            tags.append(t)
    merged["tags"] = tags
    langs = [str(x) for x in (primary.get("language") or []) if str(x).strip()]
    for x in secondary.get("language") or []:
        x = str(x)
        if x.strip() and x not in langs:
            langs.append(x)
    merged["language"] = langs
    for key in ("pipeline_tag", "library_name"):
        if not merged.get(key) and secondary.get(key):
            merged[key] = secondary[key]
    if not merged.get("safetensors_parameters") and secondary.get("safetensors_parameters"):
        merged["safetensors_parameters"] = secondary["safetensors_parameters"]
    return merged


def merge_base_model_evidence(
    hf_metadata: dict | None,
    readme_text: str | None,
    *,
    hub_repo: str = "",
    hf_token: str | None = None,
) -> tuple[dict | None, str | None, str]:
    """Follow a quant repo's ``base_model`` pointer to the upstream model card.

    When the metadata declares an upstream ``base_model`` (a DIFFERENT ``org/repo``
    id), its metadata + ``README.md`` are fetched through the memoized
    :func:`fetch_hf_metadata` / :func:`fetch_readme_text` and merged into the
    evidence: tags/languages are UNIONed (the quant repo's own values keep
    priority) and the upstream README is APPENDED under a provenance heading, so
    Tier-1 scores the REAL capabilities (non-zero specialty confidence) and the
    Tier-2 judge summarizes the upstream model instead of llama.cpp usage notes.

    Returns ``(merged_metadata, merged_readme, base_repo_id)``; ``base_repo_id``
    is ``""`` when the repo declares no usable ``base_model`` or the upstream leg
    is unreachable — then the inputs come back unchanged. Never raises
    (convention #8): discovery is an enrichment, never a failure mode.
    """
    base_repo = resolve_base_model_repo(hf_metadata)
    if not base_repo or base_repo == str(hub_repo or "").strip():
        return hf_metadata, readme_text, ""
    try:
        base_meta = fetch_hf_metadata(base_repo, hf_token=hf_token)
        base_readme = fetch_readme_text(base_repo, hf_token=hf_token)
    except Exception as exc:
        logger.warning(
            "base_model enrichment failed for %r (upstream %r): %s: %s",
            hub_repo, base_repo, type(exc).__name__, exc,
        )
        return hf_metadata, readme_text, ""
    if base_meta is None and not str(base_readme or "").strip():
        return hf_metadata, readme_text, ""
    merged_meta = _merge_hf_metadata(hf_metadata, base_meta)
    merged_readme = readme_text
    extra = str(base_readme or "").strip()
    if extra:
        primary = str(readme_text or "").strip()
        section = f"## Upstream base model — {base_repo}\n\n{extra}"
        merged_readme = f"{primary}\n\n{section}" if primary else section
    return merged_meta, merged_readme, base_repo


def fetch_readme_text(repo_id: str, *, hf_token: str | None = None) -> str | None:
    """Resolve README.md text: local HF cache snapshot first (offline), then network.

    Transient-reset retries (2026-12-23): the network leg retries occasional TCP
    resets (WinError 10054 / "Connection aborted.") up to ``HF_HTTP_MAX_ATTEMPTS``
    total attempts with the same short linear backoff as ``_hf_api_json`` — see
    ``_is_transient_network_error`` for what counts as transient. Like before, it
    never raises: ``None`` when every attempt fails (or the repo has no README).

    Session memoization (2026-12-23): the outcome — card text OR ``None`` — is cached in
    ``_README_TEXT_CACHE`` under ``(repo_id.strip(), bool(hf_token))``, so the repeated
    Tier-1 + Tier-2 calls for the same repo never hit the network twice in one session
    (a miss/None is memoized too: it must not re-fetch on every Streamlit rerun either).
    ``clear_hub_lookup_caches()`` empties it — tests rely on that.
    """
    cache_key = _readme_cache_key(repo_id, hf_token)
    with _HUB_CACHE_LOCK:
        if cache_key in _README_TEXT_CACHE:
            return _README_TEXT_CACHE[cache_key]
    text = _fetch_readme_text_uncached(repo_id, hf_token=hf_token)
    with _HUB_CACHE_LOCK:
        _README_TEXT_CACHE[cache_key] = text
    return text


def _fetch_readme_text_uncached(repo_id: str, *, hf_token: str | None = None) -> str | None:
    """One UNMEMOIZED ``fetch_readme_text`` run: snapshot leg first, then the network."""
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

        url = hf_hub_url(s, "README.md", repo_type="model")
        headers: dict[str, str] = {}
        tok = (hf_token or os.getenv("HF_TOKEN") or "").strip()
        if tok:
            headers["Authorization"] = f"Bearer {tok}"
    except Exception as exc:  # import/URL setup has nothing to retry
        logger.warning("README fetch failed for %s: %s", s, exc)
        return None

    for attempt in range(1, HF_HTTP_MAX_ATTEMPTS + 1):
        try:
            resp = requests.get(url, headers=headers, timeout=15)
            if resp.status_code == 200 and resp.text.strip():
                return resp.text
            logger.warning("README fetch for %s returned HTTP %s", s, resp.status_code)
            return None
        except Exception as exc:
            if attempt < HF_HTTP_MAX_ATTEMPTS and _is_transient_network_error(exc):
                logger.warning(
                    "README fetch for %s: transient %s, retry %d/%d in %.2fs",
                    s, type(exc).__name__, attempt, HF_HTTP_MAX_ATTEMPTS - 1,
                    HF_HTTP_RETRY_BACKOFF_SEC * attempt,
                )
                time.sleep(HF_HTTP_RETRY_BACKOFF_SEC * attempt)
                continue
            logger.warning("README fetch failed for %s: %s", s, exc)
            return None
    return None  # pragma: no cover — the loop returns on every path inside the try


# --- Hugging Face repo discovery for local GGUF files -----------------------------------------
# ``KTS-Bilge-9B-Sohbet-Q8_0.gguf`` (downloaded by hand, or by the installer) is
# NOT an ``org/repo`` id, yet its official Hub repo ships the model card, the
# tags and the language list the profiler scores on. ``resolve_hf_repo_for_gguf``
# recovers that repo id in two steps and stays strictly best-effort:
#
#   1. GGUF HEADER (authoritative, zero network) — converters bake the source
#      repo into ``general.repo_url`` / ``general.url``;
#   2. HUB SEARCH — the quantization suffix is peeled off the file name
#      (``-Q8_0`` / ``-Q5_K_M`` / ``-Q4_K_M`` / ``-UD-Q5_K_XL`` / ``-BF16`` ->
#      stem ``KTS-Bilge-9B-Sohbet``) and the Hub search API is queried with
#      ``<stem>-GGUF`` first, then ``<stem>``; the best-scoring hit whose file
#      list contains the GGUF (or a sibling carrying the stem) wins.
#
# Every failure path — offline, DNS/timeout, HTTP error, rate limit, no match —
# returns ``None`` and never raises (convention #8), so an offline machine and a
# Hub that happens to be down behave exactly like they did before this existed.

# File-name suffix -> bare name (separator-agnostic, Windows backslash safe).
_GGUF_EXT_RE = re.compile(r"\.gguf$", re.IGNORECASE)
# A TRAILING quantization / precision suffix of a GGUF file name (separator +
# optional Unsloth "UD-" marker + the quant token). Deliberately narrow: it
# matches quant methods and packaging tags ONLY, never a model identity token
# ("Sohbet", "9B", "Instruct", "Qwen3", "DPO" all survive the peel).
_GGUF_QUANT_SUFFIX_RE = re.compile(
    r"[-_.\s]+(?:(?:ud|unsloth|dynamic)[-_.\s]+)?"              # UD-Q5_K_XL / unsloth-Q4_K_M
    r"(?:i?q\d+(?:_[a-z0-9]+)*"                                # Q8_0, Q5_K_M, Q4_K_XL, IQ4_XS
    r"|bf16|f16|fp16|f32|fp32|fp8(?:[_-][a-z0-9]+)*"            # BF16 / FP8_E4M3 precision labels
    r"|int4|int8|awq|gptq|nvfp4|mxfp4|imat(?:rix)?|mlx|gguf"    # quant methods + packaging tags
    r")$",
    re.IGNORECASE,
)
# Multi-part (split) GGUF shard suffix: ``-00001-of-00002`` (the HF-cache
# scanner groups these under the BASE name, e.g.
# ``Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf``). Packaging, never identity.
_GGUF_SPLIT_SUFFIX_RE = re.compile(r"-\d{1,6}-of-\d{1,6}$", re.IGNORECASE)
# Human display-label noise the local scanner appends to multi-part GGUF entries
# (``core.runner._group_gguf_entries`` renders "<base>.gguf (2 parts)" and the
# source list renders "[HF Cache] org/repo / <base>.gguf (2 parts) (40.23 GB)").
# Deliberately narrow: only TRAILING ``(N parts)`` part-count labels and size
# labels ``(40.23 GB)`` are stripped — never a model identity token.
_GGUF_PARTS_LABEL_RE = re.compile(r"\(\s*\d+\s+parts?\s*\)\s*$", re.IGNORECASE)
_GGUF_SIZE_LABEL_RE = re.compile(
    r"\(\s*\d[\d.,]*\s*(?:B|KB|MB|GB|TB|PB|KiB|MiB|GiB|TiB)\s*\)\s*$", re.IGNORECASE,
)
# Leading source tag of a display string: "[HF Cache] ..." / "[Ollama] ...".
_SOURCE_TAG_RE = re.compile(r"^\[[^\]\n]{1,40}\]\s*")
# GGUF header keys a converter may stamp with the source repo URL.
_GGUF_REPO_URL_KEYS = ("general.repo_url", "general.url", "general.source_url")
# ``https://huggingface.co/<org>/<repo>`` (``hf.co`` short links too). The match
# stops at the next path segment, so ".../org/repo/tree/main" still yields org+repo.
_HF_REPO_URL_RE = re.compile(
    r"(?:huggingface\.co|hf\.co)/([A-Za-z0-9][A-Za-z0-9._-]*)/([A-Za-z0-9][A-Za-z0-9._-]*)"
)

# --- Unified LOCAL-MODEL query normalization (2026-12-24) ---------------------------------------
# Tier-1 evidence discovery used to be GGUF-ONLY: ``profile_model`` reached
# ``resolve_hf_repo_for_gguf`` through a ``.gguf`` test, so a model picked from a
# LOCAL BRIDGE ("OpenAI-Compatible API" -> Ollama / LM Studio / Unsloth / vLLM /
# Custom URL) or from a local HF-cache DIRECTORY never left the machine — no Hub
# repo, no ``README.md``, no tags — and its Tier-1 card read "General Chat —
# Confidence 0%" / "Evidence sources: 1" even though the very same model ships a
# rich card on huggingface.co. ``normalize_local_model_query`` is now the ONE
# place that turns ANY local identifier shape into canonical Hub candidates:
#
#   "SparkLLM/Spark-X2.6-4B:latest (Ollama)" -> ["SparkLLM/Spark-X2.6-4B", "Spark-X2.6-4B"]
#   "qwen3:8b (Ollama)"                      -> ["qwen3-8b", "qwen3"]
#   "[HF Cache] unsloth/X-GGUF / X-UD-Q5_K_XL.gguf (2 parts) (40.23 GB)"
#                                             -> ["unsloth/X-GGUF", "unsloth/X", "X"]
#   "C:\\models\\KTS-Bilge-9B-Sohbet-Q8_0.gguf" -> ["KTS-Bilge-9B-Sohbet"]
#
# Rules (pure, never raise, junk in -> ``[]`` out):
#   * display noise peels FIRST — the ``[HF Cache]`` / ``[Ollama]`` source tag and
#     the trailing ``(2 parts)`` / ``(40.23 GB)`` labels (``strip_gguf_display_labels``)
#     plus the source tag ``app.model_selector`` appends to a local label
#     (``(Ollama)`` / ``(LM Studio)`` / ``(Unsloth)`` / ``(Unsloth / vLLM)`` / ...);
#   * the Ollama / registry COLON TAG splits: a contentless tag (``:latest``) is
#     dropped, a meaningful one (``:8b``) yields BOTH ``name-tag`` and ``name``;
#   * quantization / packaging suffixes peel off (``-Q8_0``, ``-GGUF``,
#     ``-UD-Q5_K_XL``, ``-BF16``, ``-00001-of-00002``, ``.safetensors``);
#   * a local FILE PATH yields its file-name stem and an HF-cache DIRECTORY
#     (``.../models--org--repo/snapshots/<rev>``) yields ``org/repo``.
# Candidates come back ORDERED: an ``org/repo`` id (a direct Hub lookup) leads,
# bare search stems follow. CLOUD identifiers are deliberately out of scope — the
# source-tag vocabulary below never matches a cloud preset, and ``_profile_spec``
# keeps cloud API specs offline.
# Trailing source tag of a LOCAL model label (``app.model_selector`` renders
# ``f"{model_id} ({server_tag})"``): Ollama / LM Studio / Unsloth / vLLM /
# Custom URL / Local models / HF Cache / API model / GGUF.
_LOCAL_SOURCE_TAG_RE = re.compile(
    r"\s*\(\s*(?:ollama|lm[\s._/-]*studio|unsloth(?:[\s._/-]*vllm)?|vllm"
    r"|custom(?:[\s._/-]*url)?|local(?:[\s._/-]*models?)?|api(?:[\s._/-]*model)?"
    r"|hf[\s._/-]*cache|gguf)\s*\)\s*$",
    re.IGNORECASE,
)
# ``name:tag`` — an Ollama / registry identifier (``qwen3:8b``,
# ``SparkLLM/Spark-X2.6-4B:latest``). The NAME may hold a ``/`` (a namespaced
# Ollama id keeps its ``org/``), but the TAG may never hold a separator, and the
# leading ``(?![A-Za-z]:)`` guard rejects a Windows drive letter (``C:\models``)
# so a local path is never mistaken for a tagged id.
_LOCAL_TAGGED_ID_RE = re.compile(r"^(?![A-Za-z]:)(?P<name>[^:\\]{2,}):(?P<tag>[^:/\\]+)$")
# Contentless registry tags: dropping them loses nothing, keeping them poisons a
# Hub search (``qwen3:latest`` matches nothing on huggingface.co).
_MEANINGLESS_LOCAL_TAGS = frozenset({"latest", "main", "default", "stable", "current", "model"})
# A file extension that carries no model identity either.
_LOCAL_FILE_EXT_RE = re.compile(r"\.(?:gguf|safetensors|bin|pt|pth|onnx|ckpt|model)$", re.IGNORECASE)
# ``org/repo``-shaped candidate — the Hub's own repo-id grammar.
_LOCAL_REPO_SHAPE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
# HF-cache directory shape (``core.runner._scan_local_model_sources`` reads it):
# ``~/.cache/huggingface/hub/models--<org>--<repo>/snapshots/<rev>``.
_HF_CACHE_DIR_PREFIX = "models--"
# A git revision hash (``snapshots/<40-hex>``) is never a model name.
_REV_HASH_RE = re.compile(r"^[0-9a-f]{12,}$", re.IGNORECASE)
# The ONLY characters a Hub repo id / search stem may hold (the ``/`` is the
# namespace separator): display residue such as "()" never becomes a candidate.
_LOCAL_STEM_CHARSET_RE = re.compile(r"^[A-Za-z0-9._/-]+$")
# Packaging vocabulary that carries NO model identity: a name made of nothing but
# these (``".gguf"`` -> ``gguf``, ``"gguf"``) is junk, so it yields no candidate at
# all and spends zero Hub round-trips.
_PACKAGING_ONLY_TOKENS = frozenset({
    "gguf", "ggml", "safetensors", "bin", "ckpt", "model", "weights",
    "ud", "dynamic", "imatrix", "imat", "mlx", "bf16", "f16", "fp16", "f32",
    "fp32", "fp8", "int4", "int8", "awq", "gptq", "nvfp4", "mxfp4",
})


def _gguf_file_name(gguf_path_or_name: Any) -> str:
    """Bare file name of a GGUF path — separator-agnostic (Windows backslashes too)."""
    s = str(gguf_path_or_name or "").strip()
    tail = s.replace("\\", "/").rstrip("/")
    return tail.rsplit("/", 1)[-1].strip()


def strip_gguf_display_labels(value: Any) -> str:
    """Strip human display-label noise from a model id / display string (pure).

    The local scanner labels multi-part GGUF entries for the UI —
    ``Qwen4-35B-A3B-UD-Q5_K_XL.gguf (2 parts)`` and the full display form
    ``[HF Cache] unsloth/Qwen4-35B-A3B-GGUF / Qwen4-35B-A3B-UD-Q5_K_XL.gguf
    (2 parts) (40.23 GB)`` — and none of that packaging belongs in a cache key,
    a shard-path lookup or a Hub search. This peels the leading source tag
    (``[HF Cache]`` / ``[Ollama]`` / ...) and EVERY trailing ``(N parts)`` /
    ``(40.23 GB)``-style label (any order, repeated) — model identity tokens
    are never touched. Clean ids pass through UNCHANGED; junk in -> ``""`` out.
    """
    s = str(value or "").strip()
    prev = None
    while prev != s:
        prev = s
        s = _SOURCE_TAG_RE.sub("", s, count=1).strip()
        while True:
            t = _GGUF_PARTS_LABEL_RE.sub("", s).strip()
            t = _GGUF_SIZE_LABEL_RE.sub("", t).strip()
            if t == s:
                break
            s = t
    return s


def gguf_search_stems(gguf_path_or_name: Any) -> list[str]:
    """Ordered Hub-search stems derived from a GGUF file name (pure, never raises).

    ``KTS-Bilge-9B-Sohbet-Q8_0.gguf`` -> ``["KTS-Bilge-9B-Sohbet"]``. The
    extension and every trailing quantization / precision token are peeled off
    (``-Q8_0``, ``-Q5_K_M``, ``-Q4_K_M``, ``-UD-Q5_K_XL``, ``-BF16``,
    ``-imatrix``, ...) while the model identity is kept intact. When the peeling
    eats too much, the extension-stripped original stays as a second candidate so
    a search always tries the widest stem first. Junk in -> ``[]`` out.

    Display-label noise is cleaned first (:func:`strip_gguf_display_labels`):
    a multi-part shard name — ``Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf``,
    its ``... (2 parts)`` display label or the full ``[HF Cache] org/repo / ...``
    display string — all yield the SAME identity stems
    (``["Qwen4-35B-A3B", "Qwen4-35B-A3B-UD-Q5_K_XL"]``): the ``-0000N-of-0000N``
    shard suffix is packaging, so it peels off too and the search lands on the
    exact quant repo (``unsloth/Qwen4-35B-A3B-GGUF``).
    """
    name = _gguf_file_name(strip_gguf_display_labels(gguf_path_or_name))
    bare = _GGUF_EXT_RE.sub("", name).strip(" -_.")
    if not bare:
        return []
    # Split-GGUF shard suffix (``-00001-of-00002``) is packaging, not identity.
    bare = _GGUF_SPLIT_SUFFIX_RE.sub("", bare).strip(" -_.")
    if not bare:
        return []
    stem = bare
    while True:
        m = _GGUF_QUANT_SUFFIX_RE.search(stem)
        if not m or m.start() == 0:
            break
        stem = stem[: m.start()].strip(" -_.")
    out: list[str] = []
    for cand in (stem, bare):
        cand = cand.strip(" -_.")
        if len(cand) >= HF_SEARCH_MIN_STEM_LEN and cand not in out:
            out.append(cand)
    return out


def _split_local_tag(value: Any) -> tuple[str, str]:
    """``(name, tag)`` of an Ollama / registry identifier; ``("", "")`` when untagged.

    ``qwen3:8b`` -> ``("qwen3", "8b")`` and ``SparkLLM/Spark-X2.6-4B:latest`` ->
    ``("SparkLLM/Spark-X2.6-4B", "latest")``. A Windows / POSIX path (``C:\\m\\x``,
    ``/home/x``) never matches: the tag may not contain a separator and the name is
    at least two characters, so a drive letter is never read as a tag.
    """
    m = _LOCAL_TAGGED_ID_RE.match(str(value or "").strip())
    if not m:
        return "", ""
    return m.group("name").strip(), m.group("tag").strip()


def _peel_local_packaging(value: Any) -> str:
    """Model identity of a packaged name: extension + shard + quantization suffixes off.

    ``X-UD-Q5_K_XL-00001-of-00002.gguf`` -> ``X``. Reuses the GGUF quant ladder
    (:data:`_GGUF_QUANT_SUFFIX_RE` / :data:`_GGUF_SPLIT_SUFFIX_RE`) so a bridge
    model id and a GGUF file name peel through the SAME vocabulary, plus the file
    extensions that carry no identity either (``.safetensors`` / ``.bin`` / ...).
    """
    stem = _LOCAL_FILE_EXT_RE.sub("", str(value or "").strip()).strip(" -_./")
    if not stem:
        return ""
    stem = _GGUF_SPLIT_SUFFIX_RE.sub("", stem).strip(" -_./")
    while True:
        m = _GGUF_QUANT_SUFFIX_RE.search(stem)
        if not m or m.start() == 0:
            break
        stem = stem[: m.start()].strip(" -_./")
    if not stem or stem.lower() in _PACKAGING_ONLY_TOKENS:
        return ""  # packaging vocabulary only (".gguf" -> "gguf") = no identity
    return stem


def _local_query_roots(model_name: Any) -> list[str]:
    """Cleaned identifier roots of ONE local model string (ordered, deduped, pure).

    Peels the display noise first (:func:`strip_gguf_display_labels` — the
    ``[HF Cache]`` / ``[Ollama]`` source tag and the trailing ``(N parts)`` /
    ``(40.23 GB)`` labels — plus the trailing ``(Ollama)`` / ``(LM Studio)`` /
    ``(Unsloth / vLLM)`` source tag ``app.model_selector`` appends to a local
    label), then splits the shapes a local model can arrive as:

    * the HF-cache display form ``org/repo / file.gguf`` -> both halves;
    * a local FILE PATH -> its file name (separator-agnostic);
    * an HF-cache DIRECTORY (``.../models--org--repo/snapshots/<rev>``) -> ``org/repo``.
    """
    s = strip_gguf_display_labels(model_name)
    prev = None
    while prev != s:
        prev = s
        s = _LOCAL_SOURCE_TAG_RE.sub("", s).strip()
    if not s:
        return []
    roots: list[str] = []
    seen: set[str] = set()

    def _add(candidate: Any) -> None:
        cand = " ".join(str(candidate or "").split()).strip()
        if not cand:
            return
        key = cand.lower()
        if key in seen:
            return
        seen.add(key)
        roots.append(cand)

    if " / " in s:  # HF-cache display form: "[HF Cache] org/repo / file.gguf"
        head, _, tail = s.partition(" / ")
        _add(head)
        _add(tail)
    _add(s)
    flat = s.replace("\\", "/").rstrip("/")
    if "/" in flat or "\\" in s:  # a local path: the file name is the identity
        _add(flat.rsplit("/", 1)[-1])
        for seg in reversed(flat.split("/")):
            if seg.startswith(_HF_CACHE_DIR_PREFIX):
                _add(seg[len(_HF_CACHE_DIR_PREFIX):].replace("--", "/", 1))
                break
    return roots


def _clean_local_identifier(value: Any) -> str:
    """One usable identifier out of a candidate string; ``""`` when it is junk.

    A path / display leftover collapses onto its last path segment (the only part
    that can be a model name) and stray edge separators go away, so
    ``C:\\models\\X.gguf`` yields ``X.gguf`` while a clean id is untouched.
    """
    v = " ".join(str(value or "").split()).strip().strip("\"'")
    if not v:
        return ""
    if "\\" in v or ":" in v or " / " in v:
        v = v.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1].strip()
    return v.strip(" -_./\\:")


def normalize_local_model_query(model_name: str) -> list[str]:
    """Canonical Hugging Face query candidates of ONE local model identifier (pure).

    The single normalization point of the 2026-12-24 Tier-1 evidence unification:
    EVERY local source — a local GGUF file, a local HF path / cache directory, an
    ``Ollama`` / ``LM Studio`` / ``Unsloth`` / ``vLLM`` bridge model or a
    ``Custom`` local-URL model — is turned into the same ordered candidate list
    before the Hub is asked anything:

    >>> normalize_local_model_query("SparkLLM/Spark-X2.6-4B:latest (Ollama)")
    ['SparkLLM/Spark-X2.6-4B', 'Spark-X2.6-4B']
    >>> normalize_local_model_query("qwen3:8b (Ollama)")
    ['qwen3-8b', 'qwen3']
    >>> normalize_local_model_query("models/KTS-Bilge-9B-Sohbet-Q8_0.gguf")
    ['KTS-Bilge-9B-Sohbet']

    Order matters: an ``org/repo`` id (authoritative — a direct Hub lookup, no
    fuzzy search) comes first, the bare search stems follow; a meaningful Ollama
    tag yields BOTH shapes (``qwen3:8b`` -> ``qwen3-8b`` AND ``qwen3``) because
    the Hub indexes the size as part of the repo name on some models and not on
    others. Junk in (``""``, ``None``, a bare revision hash) -> ``[]`` out; the
    function never raises and never touches the network.
    """
    out: list[str] = []
    seen: set[str] = set()

    def _push(candidate: Any) -> None:
        cand = _clean_local_identifier(candidate)
        # A Hub repo id / search stem only ever holds these characters (plus the
        # ``/`` namespace separator) and must carry a LETTER: display residue
        # ("()"), a bare revision fragment or a pure-digit string is junk.
        if len(cand) < 2 or not _LOCAL_STEM_CHARSET_RE.match(cand):
            return
        if not any(ch.isalpha() for ch in cand):
            return
        if _REV_HASH_RE.match(cand):  # a snapshots/<rev> hash, never a model name
            return
        key = cand.lower()
        if key in seen:
            return
        seen.add(key)
        out.append(cand)

    def _emit(value: Any) -> None:
        cand = _clean_local_identifier(value)
        if not cand:
            return
        # ``models/X-Q8_0.gguf`` is NOT a repo id (a file extension disqualifies it,
        # exactly like ``is_hf_repo_id``): it reduces to its file-name stem instead,
        # so no 404 lookup is spent on a path segment.
        if _LOCAL_REPO_SHAPE_RE.match(cand) and not _LOCAL_FILE_EXT_RE.search(cand):
            _push(cand)
            org, _, tail = cand.partition("/")
            peeled = _peel_local_packaging(tail)
            if peeled:
                _push(f"{org}/{peeled}")
                _push(peeled)
            return
        _push(_peel_local_packaging(cand.rsplit("/", 1)[-1]))

    for root in _local_query_roots(model_name):
        head, tag = _split_local_tag(root)
        if not head:
            _emit(root)
            continue
        # A BARE tagged id (``qwen3:8b``) also carries its size as identity, so the
        # composite leads; a NAMESPACED one (``org/model:Q4_K_M``) already names
        # its repo exactly, so the untagged id leads and saves a 404 lookup.
        tagged = f"{head}-{tag}" if (tag and tag.lower() not in _MEANINGLESS_LOCAL_TAGS
                                     and "/" not in head) else ""
        for cand in ([tagged, head] if tagged else [head]):
            _emit(cand)
    return out


def _gguf_header_string_meta(gguf_path: Any, keys) -> dict[str, str]:
    """Selected STRING metadata of a GGUF v2/v3 header — header-only, sub-millisecond.

    Mirrors ``core.runner._read_gguf_metadata``'s KV walk but keeps ONLY the
    requested string keys and never imports torch-heavy ``core.runner``: the
    (multi-GB) tensor data is seek-skipped, so probing a 9.6 GB quant stays a
    header read. Missing file / non-GGUF magic / unsupported version / truncated
    KV block degrade to whatever was parsed so far (``{}`` when nothing was).
    """
    p = Path(str(gguf_path or "").strip())
    wanted = {str(k) for k in (keys or ()) if str(k)}
    out: dict[str, str] = {}
    if not wanted or not p.is_file():
        return out
    import struct

    scalar_sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    len_chunk = 65_536  # uint64 length prefixes per bulk read (512 KiB)
    try:
        with p.open("rb") as fh:
            if fh.read(4) != b"GGUF":
                return out
            head = fh.read(20)
            if len(head) < 20:
                return out
            version, _tensor_count, kv_count = struct.unpack("<IQQ", head)
            if version < 2 or version > 3 or kv_count > 100_000:
                return out

            def _read_raw_str() -> bytes:
                raw = fh.read(8)
                if len(raw) < 8:
                    raise EOFError
                slen = struct.unpack("<Q", raw)[0]
                if slen > 1_000_000:
                    raise ValueError("GGUF string length out of range")
                data = fh.read(slen)
                if len(data) < slen:
                    raise EOFError
                return data

            def _skip_string_array(count: int) -> None:
                """Bulk-skip ``count`` GGUF strings (uint64 length + bytes each).

                A GGUF string array is FLAT: every entry's length prefix is
                immediately followed by that entry's bytes, so the prefixes are
                NOT contiguous — a "read all prefixes, then seek past the total"
                walk desynchronises on the first payload byte (the 2026-12-23
                smoke check caught exactly that on the 144k-token Qwen3 vocab).
                This walker buffers ~512 KiB chunks and parses entries across
                chunk boundaries — a vocab + merge table costs a handful of reads
                (~70 ms end-to-end on a real 9.6 GB quant, vs seconds one read at
                a time) — and finally SEEKS BACK over any buffered-but-unconsumed
                bytes so the caller's file position stays exact.
                """
                remaining = int(count)
                buf = b""
                off = 0
                while remaining > 0:
                    # (1) buffer at least one full length prefix
                    while len(buf) - off < 8:
                        chunk = fh.read(len_chunk)
                        if not chunk:
                            raise EOFError("truncated GGUF string array")
                        buf, off = buf[off:] + chunk, 0
                    (slen,) = struct.unpack_from("<Q", buf, off)
                    if slen > 1_000_000:  # same sanity cap as _read_raw_str
                        raise ValueError("GGUF string length out of range")
                    # (2) buffer the entry payload too (entries may span chunks)
                    missing = 8 + slen - (len(buf) - off)
                    if missing > 0:
                        chunk = fh.read(missing)
                        if len(chunk) < missing:
                            raise EOFError("truncated GGUF string array")
                        buf, off = buf[off:] + chunk, 0
                        continue
                    # (3) consume the entry
                    off += 8 + slen
                    remaining -= 1
                # The last chunk may hold bytes BEYOND the array (the next KV
                # header): hand the file position back so the walk stays aligned.
                leftover = len(buf) - off
                if leftover:
                    fh.seek(-leftover, 1)

            def _skip(vtype: int, depth: int = 0) -> None:
                if depth > 4:
                    raise ValueError("nested GGUF array")
                if vtype in scalar_sizes:
                    fh.seek(scalar_sizes[vtype], 1)
                elif vtype == 8:  # STRING
                    _read_raw_str()  # the reader ALREADY consumed it — discard
                elif vtype == 9:  # ARRAY
                    elem_type, count = struct.unpack("<IQ", fh.read(12))
                    if count > 2_000_000:
                        raise ValueError("GGUF array too long")
                    if elem_type in scalar_sizes:
                        fh.seek(scalar_sizes[elem_type] * count, 1)
                    elif elem_type == 8:
                        _skip_string_array(count)
                    else:
                        raise ValueError(f"unsupported GGUF array element type {elem_type}")
                else:
                    raise ValueError(f"unknown GGUF value type {vtype}")

            for _ in range(int(kv_count)):
                key = _read_raw_str().decode("utf-8", errors="replace")
                vbuf = fh.read(4)
                if len(vbuf) < 4:
                    break
                vtype = struct.unpack("<I", vbuf)[0]
                if vtype == 8 and key in wanted:
                    out[key] = _read_raw_str().decode("utf-8", errors="replace")
                else:
                    _skip(vtype)
    except Exception as exc:  # truncated / corrupt header: keep what was parsed
        logger.debug("GGUF header probe stopped for %s: %s: %s", p, type(exc).__name__, exc)
    return out


def _repo_id_from_gguf_header(gguf_path: Any) -> str:
    """Official HF repo id baked into a GGUF header (``general.repo_url`` et al.), else "".

    Header-only and offline: the URL is authoritative, so no Hub round-trip is
    spent on verifying it (a stale URL degrades later — ``fetch_hf_metadata`` /
    ``fetch_readme_text`` return ``None`` for an unknown repo, never raises).
    """
    try:
        meta = _gguf_header_string_meta(gguf_path, _GGUF_REPO_URL_KEYS)
    except Exception as exc:  # never let a header quirk break repo discovery
        logger.warning("GGUF header repo probe failed for %s: %s", gguf_path, exc)
        return ""
    for key in _GGUF_REPO_URL_KEYS:
        m = _HF_REPO_URL_RE.search(str(meta.get(key) or ""))
        if m:
            return f"{m.group(1)}/{m.group(2)}"
    return ""


def _is_transient_network_error(exc: BaseException, _depth: int = 0) -> bool:
    """True when ``exc`` is an OCCASIONAL network fault worth one more try.

    Transient per the Hub-fetch contract: the built-in ``ConnectionError`` family
    (``ConnectionResetError`` / ``ConnectionAbortedError`` / ...), ``TimeoutError``
    (``socket.timeout`` is an alias of it since py3.10), ``urllib.error.URLError``,
    or an ``OSError`` carrying errno 10054 (WSAECONNRESET) / ``ECONNRESET``.

    The unwrapping matters on Windows + requests: the live fault
    ``ConnectionError: ('Connection aborted.', ConnectionResetError(10054, ...))``
    is ``requests.exceptions.ConnectionError`` — an ``OSError`` but NOT a built-in
    ``ConnectionError`` subclass — which merely CARRIES the raw socket fault in its
    ``args`` / ``__cause__`` / ``__context__`` (or, urllib3-style, in its ``.error``
    attribute). Walking that chain depth-capped classifies the wrapper by what it
    wraps; anything unrecognized is NOT transient (no pointless retries).
    """
    if _depth > 4:
        return False
    if isinstance(exc, (ConnectionError, TimeoutError)):
        return True
    if isinstance(exc, urllib.error.URLError):
        return True
    if isinstance(exc, OSError) and getattr(exc, "errno", None) in _TRANSIENT_ERRNOS:
        return True
    for nested in (exc.__cause__, exc.__context__, getattr(exc, "error", None), *exc.args):
        if isinstance(nested, BaseException) and _is_transient_network_error(nested, _depth + 1):
            return True
    return False


def _is_hf_repo_not_found(exc: BaseException, _depth: int = 0) -> bool:
    """True when ``exc`` is the Hub's DEFINITIVE "this repo does not exist" answer.

    Only HTTP 404 counts (``RepositoryNotFoundError`` / ``EntryNotFoundError``, or
    an ``HfHubHTTPError`` carrying a 404 response) — the ONE negative
    ``fetch_hf_metadata`` may memoize in ``_HF_METADATA_CACHE`` (2026-12-24).
    Everything else (5xx, gated, offline, DNS, TCP resets) is NON-definitive: the
    metadata leg returns the ``_HF_METADATA_RETRY_LATER`` sentinel for those, so a
    transient WinError-10054 exhaustion never poisons the session memo.

    The fault may sit wrapped (``__cause__`` / ``__context__`` / ``args``), so the
    walk mirrors ``_is_transient_network_error``'s depth-capped chain scan; if
    ``huggingface_hub`` cannot even be imported the answer is False (no memo).
    """
    if _depth > 4:
        return False
    try:
        from huggingface_hub import errors as _hf_err
    except Exception:
        return False
    not_found_classes = tuple(
        cls for cls in (
            getattr(_hf_err, "RepositoryNotFoundError", None),
            getattr(_hf_err, "EntryNotFoundError", None),
        ) if isinstance(cls, type)
    )
    if not_found_classes and isinstance(exc, not_found_classes):
        return True
    hub_http_error = getattr(_hf_err, "HfHubHTTPError", None)
    if isinstance(hub_http_error, type) and isinstance(exc, hub_http_error):
        status = getattr(getattr(exc, "response", None), "status_code", None)
        if status == 404:
            return True
    for nested in (exc.__cause__, exc.__context__, *exc.args):
        if isinstance(nested, BaseException) and _is_hf_repo_not_found(nested, _depth + 1):
            return True
    return False


def _hf_api_json(
    url: str,
    *,
    params: dict | None = None,
    hf_token: str | None = None,
    timeout: float = HF_API_TIMEOUT_SEC,
) -> Any:
    """One Hugging Face Hub API GET -> parsed JSON; ``None`` on ANY failure.

    The single network primitive of repo discovery (every call is monkeypatchable
    in tests): carries the project's dynamic ``llm-eval-lab/<version>`` User-Agent
    and an optional bearer token, and turns offline / timeout / HTTP / JSON errors
    into a logged ``None`` — callers degrade instead of raising (convention #8).

    Transient-reset retries (2026-12-23): an occasional TCP reset (WinError 10054 /
    "Connection aborted.") is retried up to ``HF_HTTP_MAX_ATTEMPTS - 1`` extra times
    with a short linear backoff (``HF_HTTP_RETRY_BACKOFF_SEC * attempt``) — see
    ``_is_transient_network_error`` for what counts as transient. Deterministic
    failures (HTTP status, bad JSON) are never retried.
    """
    try:
        import requests

        from core.version import user_agent

        headers = {"User-Agent": user_agent()}
        tok = str(hf_token or os.getenv("HF_TOKEN") or "").strip()
        if tok:
            headers["Authorization"] = f"Bearer {tok}"
    except Exception as exc:  # import/header setup has nothing to retry
        logger.warning("HF API call failed (%s): %s: %s", url, type(exc).__name__, exc)
        return None

    for attempt in range(1, HF_HTTP_MAX_ATTEMPTS + 1):
        try:
            resp = requests.get(url, params=params, headers=headers, timeout=timeout)
            if getattr(resp, "status_code", None) != 200:
                logger.warning("HF API %s returned HTTP %s", url, getattr(resp, "status_code", "?"))
                return None
            return resp.json()
        except Exception as exc:
            if attempt < HF_HTTP_MAX_ATTEMPTS and _is_transient_network_error(exc):
                logger.warning(
                    "HF API %s: transient %s, retry %d/%d in %.2fs",
                    url, type(exc).__name__, attempt, HF_HTTP_MAX_ATTEMPTS - 1,
                    HF_HTTP_RETRY_BACKOFF_SEC * attempt,
                )
                time.sleep(HF_HTTP_RETRY_BACKOFF_SEC * attempt)
                continue
            logger.warning("HF API call failed (%s): %s: %s", url, type(exc).__name__, exc)
            return None
    return None  # pragma: no cover — the loop returns on every path inside the try


def _hf_int(value: Any) -> int:
    try:
        n = int(value)
    except (TypeError, ValueError):
        return 0
    return n if n > 0 else 0


def _hf_hit_repo_id(hit: dict) -> str:
    """Repo id of one Hub search hit (``id``/``modelId``), "" when unusable."""
    for key in ("id", "modelId", "name"):
        s = str(hit.get(key) or "").strip()
        if "/" in s:
            return s
    return ""


def _hf_hit_sibling_names(hit: dict) -> list[str] | None:
    """File names of one hit's ``siblings``; ``None`` when the payload has none.

    ``None`` (not ``[]``) is the signal for "the search response carried no file
    list" — the caller then detail-fetches the repo so the EXACT-file match can
    still be scored. An empty list means the repo genuinely ships no files.
    """
    sibs = hit.get("siblings")
    if not isinstance(sibs, list):
        return None
    names: list[str] = []
    for s in sibs:
        raw = str((s or {}).get("rfilename") or "") if isinstance(s, dict) else str(s or "")
        if raw.strip():
            names.append(raw.strip().rsplit("/", 1)[-1])
    return names


def _hf_model_sibling_names(
    repo_id: str, *, hf_token: str | None = None, timeout: float = HF_API_TIMEOUT_SEC
) -> list[str] | None:
    """File list of ONE repo via the detail endpoint; ``None`` when unfetchable."""
    data = _hf_api_json(f"{HF_API_MODELS_URL}/{repo_id}", hf_token=hf_token, timeout=timeout)
    if not isinstance(data, dict):
        return None
    return _hf_hit_sibling_names(data)


def _score_hub_repo(
    repo_id: str,
    siblings: list[str] | None,
    *,
    file_name: str,
    stems: list[str],
    downloads: int = 0,
    likes: int = 0,
) -> int:
    """Match score of one Hub repo for one GGUF file (0 = no match at all).

    Ladder (see the ``HF_SCORE_*`` constants): shipping EXACTLY this file wins
    outright, then a ``.gguf`` sibling carrying the stem, then the repo-id shapes
    ``<stem>-GGUF`` / ``<stem>...`` / ``...<stem>...``, plus a small bonus for
    shipping any GGUF at all. Downloads/likes only break ties and are capped
    below ``HF_REPO_MATCH_MIN_SCORE`` so popularity can never promote a
    substring match into an answer.
    """
    rid = str(repo_id or "").strip()
    if not rid or "/" not in rid:
        return 0
    tail = rid.rsplit("/", 1)[-1].lower()
    stems_l = [str(s).lower() for s in (stems or ()) if str(s).strip()]
    if not stems_l:
        return 0
    fn_l = str(file_name or "").strip().lower()
    sib_names = [str(s).strip().lower() for s in (siblings or []) if str(s).strip()]
    gguf_sibs = [n for n in sib_names if n.endswith(".gguf")]
    score = 0
    if fn_l and fn_l in sib_names:
        score += HF_SCORE_EXACT_FILE
    if gguf_sibs and any(any(st in n for st in stems_l) for n in gguf_sibs):
        score += HF_SCORE_STEM_GGUF_FILE
    if tail in {f"{st}-gguf" for st in stems_l}:
        score += HF_SCORE_TAIL_IS_STEM_GGUF
    elif any(tail.startswith(st) for st in stems_l):
        score += HF_SCORE_TAIL_STARTS_WITH_STEM
    elif any(st in tail for st in stems_l):
        score += HF_SCORE_TAIL_CONTAINS_STEM
    if gguf_sibs:
        score += HF_SCORE_SHIPS_GGUF
    popularity = min(downloads / 1000.0, HF_SCORE_POPULARITY_MAX - 10.0) + min(likes, 10.0)
    return int(score + min(popularity, HF_SCORE_POPULARITY_MAX))


def _resolve_from_hits(
    hits: list,
    *,
    file_name: str,
    stems: list[str],
    hf_token: str | None = None,
    timeout: float = HF_API_TIMEOUT_SEC,
) -> str:
    """Best repo id among Hub search hits ("" when nothing clears the floor).

    Hits that arrived WITHOUT a file list (``expand[]=siblings`` unsupported) are
    provisionally ranked on repo-id shape only; the most plausible few get their
    file list detail-fetched and are re-scored, so the exact-file match can still
    win. Bounded: at most ``HF_REPO_DETAIL_FETCH_LIMIT`` extra HTTP calls.
    """
    rows: list[dict] = []
    for hit in hits or []:
        if not isinstance(hit, dict):
            continue
        repo_id = _hf_hit_repo_id(hit)
        if not repo_id:
            continue
        rows.append({
            "repo_id": repo_id,
            "siblings": _hf_hit_sibling_names(hit),
            "downloads": _hf_int(hit.get("downloads")),
            "likes": _hf_int(hit.get("likes")),
        })
    if not rows:
        return ""

    def _score(row: dict) -> int:
        return _score_hub_repo(
            row["repo_id"], row["siblings"], file_name=file_name, stems=stems,
            downloads=row["downloads"], likes=row["likes"],
        )

    rows.sort(key=_score, reverse=True)
    fetched = 0
    for row in rows:
        if row["siblings"] is not None or fetched >= HF_REPO_DETAIL_FETCH_LIMIT:
            continue
        if _score(row) < HF_REPO_MATCH_MIN_SCORE // 2:  # not plausible: skip the call
            continue
        row["siblings"] = _hf_model_sibling_names(row["repo_id"], hf_token=hf_token, timeout=timeout) or []
        fetched += 1
    rows.sort(key=_score, reverse=True)
    best = rows[0] if rows else None
    if best is None or _score(best) < HF_REPO_MATCH_MIN_SCORE:
        return ""
    return str(best["repo_id"])


def resolve_hf_repo_for_gguf(
    gguf_path_or_name: Any,
    hf_token: str | None = None,
    *,
    timeout: float = HF_API_TIMEOUT_SEC,
    limit: int = HF_SEARCH_LIMIT,
) -> str | None:
    """Official Hugging Face repo id behind a LOCAL model — ``None`` when unknown.

    ``resolve_hf_repo_for_gguf("KTS-Bilge-9B-Sohbet-Q8_0.gguf")`` ->
    ``"AlperKTS/KTS-Bilge-9B-Sohbet-GGUF"``: the file carries no ``org/`` prefix,
    but its official repo ships the ``README.md`` / tags / languages the Tier-1
    scorer and the Tier-2 judge prompt live on.

    UNIFIED for every LOCAL source (2026-12-24): the argument may be a local GGUF
    file (path or name), a local HF path / cache directory, an ``Ollama`` /
    ``LM Studio`` / ``Unsloth`` / ``vLLM`` bridge model id (``qwen3:8b``,
    ``SparkLLM/Spark-X2.6-4B:latest``) or a ``Custom`` local-URL model —
    :func:`normalize_local_model_query` turns all of them into the same ordered
    candidate list. Resolution order:

    1. an ``org/repo`` id passed straight through (idempotent — callers may hand
       either shape to the same helper);
    2. the GGUF header's ``general.repo_url`` / ``general.url`` (authoritative,
       zero network — a converted file names its own source repo);
    3. a DIRECT ``GET /api/models/<org>/<repo>`` for the first ``org/repo``
       candidate (one call, exact: a namespaced bridge id such as
       ``SparkLLM/Spark-X2.6-4B:latest`` resolves without any fuzzy search);
    4. the Hub search ladder over the remaining candidates
       (``<stem>-GGUF``, then ``<stem>``), scored by :func:`_score_hub_repo` so
       the repo that actually SHIPS the file wins and substring coincidences are
       rejected. Bridge / path targets (no ``.gguf`` in the identifier) ask the
       Hub for the results SORTED BY DOWNLOADS, since a bridge model id carries no
       exact-file signal to rank on; the GGUF ladder keeps its historical request
       contract (its own exact-file scoring already outranks popularity).

    Offline-safe by contract: a dead Hub, a timeout, an HTTP error or "no match"
    all return ``None`` and never raise, so Tier-1 profiling and the Tier-2 model
    card keep working exactly as before on a machine with no connectivity.

    Session memoization (2026-12-23): the discovered repo id — INCLUDING ``None``
    (offline / unmatched) — is cached in ``_GGUF_REPO_CACHE`` under the canonical
    file name + token presence, so Tier-1 (Model A + Model B) and the Tier-2
    worker steps resolve the same local model with ONE Hub round-trip per session
    instead of one per call. The ``org/repo`` passthrough is deliberately NOT
    cached: it performs no lookup, and its lossy file-name key must never shadow
    a different repo. ``clear_hub_lookup_caches()`` empties the cache.
    """
    raw = str(gguf_path_or_name or "").strip()
    if not raw:
        return None
    # A COLON-TAGGED id (``SparkLLM/Spark-X2.6-4B:latest``) holds a "/" too, so
    # ``is_hf_repo_id`` alone would pass the tagged string straight through and the
    # Hub would 404 on it — the colon guard keeps registry ids on the discovery
    # leg, where ``normalize_local_model_query`` strips the tag.
    if is_hf_repo_id(raw) and ":" not in raw:
        return raw  # already a clean repo id — nothing to discover
    cache_key = _gguf_repo_cache_key(raw, hf_token)
    with _HUB_CACHE_LOCK:
        if cache_key in _GGUF_REPO_CACHE:
            return _GGUF_REPO_CACHE[cache_key]
    # A bridge / local-path identifier (``qwen3:8b``, ``~/.cache/.../X``) has no
    # GGUF file to score, so its Hub search is ordered by downloads; a GGUF target
    # keeps the historical (unsorted) request whose exact-file ladder decides.
    sort_by_downloads = ".gguf" not in raw.lower()
    repo = _discover_hf_repo_for_gguf(
        raw, hf_token=hf_token, timeout=timeout, limit=limit, sort_by_downloads=sort_by_downloads
    )
    with _HUB_CACHE_LOCK:
        _GGUF_REPO_CACHE[cache_key] = repo
    return repo


def _hf_direct_repo_exists(repo_id: str, *, hf_token: str | None = None, timeout: float = HF_API_TIMEOUT_SEC) -> bool:
    """True when ``GET /api/models/<repo_id>`` answers with that exact repo (any failure -> False)."""
    ref = str(repo_id or "").strip()
    if not ref:
        return False
    try:
        data = _hf_api_json(f"{HF_API_MODELS_URL}/{ref}", hf_token=hf_token, timeout=timeout)
    except Exception as exc:  # a stubbed/odd transport must not escape
        logger.warning("HF direct lookup failed for %r: %s: %s", ref, type(exc).__name__, exc)
        return False
    if not isinstance(data, dict):
        return False
    return bool(str(data.get("id") or "").strip() or str(data.get("modelId") or "").strip())


def _discover_hf_repo_for_gguf(
    raw: str,
    *,
    hf_token: str | None = None,
    timeout: float = HF_API_TIMEOUT_SEC,
    limit: int = HF_SEARCH_LIMIT,
    sort_by_downloads: bool | None = None,
) -> str | None:
    """One UNMEMOIZED discovery run: GGUF header -> direct ``org/repo`` -> Hub search.

    Every local source funnels through the SAME ladder here (2026-12-24): the
    authoritative GGUF header first, then :func:`normalize_local_model_query`'s
    ordered candidates — a direct Hub lookup for the ``org/repo`` shape, then the
    scored search ladder over the bare stems.
    """
    # 1) GGUF header first: authoritative and free (no HTTP at all).
    header_repo = _repo_id_from_gguf_header(raw)
    if header_repo:
        logger.info("Resolved local GGUF %r -> HF repo %r (GGUF header)", _gguf_file_name(raw), header_repo)
        return header_repo

    # 2) Canonical candidates for ANY local shape (bridge id / HF cache dir /
    #    local path / GGUF file name) — one vocabulary, every local source.
    candidates = normalize_local_model_query(raw)
    if not candidates:
        return None

    # 3) DIRECT org/repo lookup: exact, one call, no fuzzy search (a namespaced
    #    bridge id — "SparkLLM/Spark-X2.6-4B:latest" — resolves right here).
    for cand in candidates:
        if "/" not in cand:
            continue
        if _hf_direct_repo_exists(cand, hf_token=hf_token, timeout=timeout):
            logger.info("Resolved local model %r -> HF repo %r (direct lookup)", raw, cand)
            return cand

    # 4) Hub search ladder on the bare stems (scored, popularity-ordered for
    #    bridge / path targets — see ``resolve_hf_repo_for_gguf``).
    stems: list[str] = []
    for cand in candidates:
        stem = cand.rsplit("/", 1)[-1]
        if stem and stem not in stems:
            stems.append(stem)
    # A stem below ``HF_SEARCH_MIN_STEM_LEN`` matches every repo on the Hub, so
    # short/junk identifiers (``".gguf"``, ``"v2"``) are dropped here and NEVER
    # spend a round-trip (no ``or stems`` fallback).
    searchable = [s for s in stems if len(s) >= HF_SEARCH_MIN_STEM_LEN]
    if not searchable:
        return None
    if sort_by_downloads is None:
        sort_by_downloads = ".gguf" not in str(raw).lower()
    params_extra = {"sort": "downloads", "direction": "-1"} if sort_by_downloads else {}
    file_name = _gguf_file_name(raw)
    for stem in searchable:
        for query in (f"{stem}-GGUF", stem):
            try:
                data = _hf_api_json(
                    HF_API_MODELS_URL,
                    params={"search": query, "limit": int(limit), "expand[]": "siblings", **params_extra},
                    hf_token=hf_token,
                    timeout=timeout,
                )
            except Exception as exc:  # a stubbed/odd transport must not escape
                logger.warning("HF repo search failed for %r: %s: %s", query, type(exc).__name__, exc)
                continue
            if not isinstance(data, list):
                continue
            repo = _resolve_from_hits(
                data, file_name=file_name, stems=searchable, hf_token=hf_token, timeout=timeout
            )
            if repo:
                logger.info("Resolved local model %r -> HF repo %r (search %r)", file_name, repo, query)
                return repo
    logger.info("No Hugging Face repo found for local model %r (offline or unmatched)", file_name)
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


# --- Tier 1: pure-Python weighted keyword scoring ----------------------------------------
def _match_scores(
    evidence: dict[str, str],
    pattern_rows: list[dict],
    groups: list[str],
) -> dict[str, float]:
    """Weighted literal keyword matching — the pure-Python scoring core.

    Windows hardening (2026-12-24): this used to run through Polars (a
    long-format keyword frame LEFT JOINed against the evidence frame, then
    ``with_columns(str.count_matches(pattern, literal=True))`` +
    ``group_by(...).sum()``); Polars' native Rust kernels inside
    ``with_columns`` raised ``Windows fatal exception: access violation`` when
    ``profile_model(...)`` ran on Streamlit's worker thread
    (``_run_script_thread``, Python 3.12 / Windows). The IDENTICAL computation
    now runs in pure Python — fuzz-verified bit-exact against the old Polars
    path (values, ``float`` types, key ordering, float precision):

    * the keyword-row build (blank-pattern filter, lowercase, weight coercion,
      ``"all"`` field default) is unchanged;
    * the evidence frame becomes a ``field -> [lowercased texts]`` map (blank
      fields skipped) PLUS the unconditional ``"all"`` concatenation — kept as
      a LIST so a literal ``"all"`` evidence key reproduces the old
      duplicate-key left join exactly;
    * hits = ``str.count(pattern)`` — the non-overlapping literal count,
      identical to ``count_matches(pattern, literal=True)`` for the non-empty
      patterns that survive the filter (a left-join null text counted 0);
    * per-group totals accumulate ``hits * weight`` sequentially in
      keyword-row order (the taxonomy weights are exact binary fractions, so
      the sums are float-exact), and the final ``float(total or 0.0)``
      normalization mirrors the old ``iter_rows`` loop.

    Returns ``{group: weighted hits}`` for every group in ``groups`` (0.0 when
    nothing matched), in ``groups`` order.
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
    # Evidence-frame equivalent: field -> lowercased non-blank texts, then the
    # unconditional "all" concatenation row (old ev_df build, byte-identical).
    ev_by_field: dict[str, list[str]] = {}
    for f, t in evidence.items():
        if (t or "").strip():
            ev_by_field.setdefault(str(f), []).append((t or "").lower())
    ev_by_field.setdefault("all", []).append(
        " ".join((t or "").lower() for t in evidence.values()).strip()
    )
    totals: dict[str, float] = {}
    for r in rows:
        # Left join: a keyword whose field matched no evidence text scored 0.
        for text in ev_by_field.get(r["field"], ()):
            totals[r["group"]] = totals.get(r["group"], 0.0) + text.count(r["pattern"]) * r["weight"]
    for g, total in totals.items():
        if g in scores:
            scores[g] = float(total or 0.0)
    return scores


def score_specialties(evidence: dict[str, str], taxonomy: dict) -> dict[str, float]:
    """Tier-1 specialty scores: weighted keyword hits per specialty (pure Python)."""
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

    Unified LOCAL Hub discovery (2026-12-23 -> 2026-12-24): when
    ``allow_network=True`` and the target is NOT a clean ``org/model`` repo id,
    :func:`resolve_hf_repo_for_gguf` recovers the model's official Hub repo and
    its ``README.md`` / tags / languages feed Tier-1 exactly like a repo-id
    profile's do (the resolved id is recorded as ``profile['hf_repo']``; the
    cache KEY stays the local identifier). That covers EVERY local source — a
    GGUF file (``gguf_path`` or a ``.gguf`` ``model_id``), a local HF path / cache
    directory, and an Ollama / LM Studio / Unsloth / vLLM / Custom-URL bridge
    model whose id may still carry a registry tag (``qwen3:8b``,
    ``SparkLLM/Spark-X2.6-4B:latest``) that :func:`normalize_local_model_query`
    strips before the Hub is asked anything. Offline or unmatched -> no
    enrichment, no error.

    base_model card fallback (2026-12-24): a quantization / conversion repo
    (``unsloth/Qwen4-35B-A3B-GGUF``) declares its upstream model via
    ``base_model`` (``Qwen/Qwen4-35B-A3B``) — the repo that actually holds the
    benchmarks, specialty keywords and languages. With ``allow_network=True`` the
    merged upstream metadata + README feed the SAME evidence pipeline
    (:func:`merge_base_model_evidence`), so Tier-1 scores real capabilities and
    the provenance id is recorded as ``profile['base_model']``. The display-label
    cleanup (``strip_gguf_display_labels``) keeps multi-part GGUF ids
    (``...-00001-of-00002.gguf (2 parts)``) on their canonical shard file name.
    """
    sid = strip_gguf_display_labels(model_id)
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
    # A COLON-TAGGED id (``SparkLLM/Spark-X2.6-4B:latest``, ``qwen3:8b``) is a LOCAL
    # BRIDGE identifier, never a Hub repo id: ``is_hf_repo_id`` only looks for a
    # "/" and would mistake the namespaced shape for one, handing the tagged string
    # to the Hub to 404 on. The colon guard keeps it on the discovery leg below.
    is_repo = is_hf_repo_id(sid) and ":" not in sid
    # Unified LOCAL discovery (2026-12-24): every NON-repo-id target enters
    # ``resolve_hf_repo_for_gguf`` — a local GGUF file (2026-12-23), a local HF
    # path / cache directory, an Ollama / LM Studio / Unsloth / vLLM bridge model
    # and a Custom local-URL model alike. ``normalize_local_model_query`` inside
    # the resolver turns all of those shapes into canonical Hub candidates, and
    # the profile then ingests exactly the evidence a repo-id profile gets (Hub
    # metadata + README.md + the upstream ``base_model`` card). Network stays
    # strictly opt-in and the result is best-effort: offline / unmatched -> ""
    # and the profile is unchanged (the cache key stays the local identifier).
    resolved_repo = ""
    if allow_network and not is_repo:
        target = str(gguf_path or "").strip() or sid
        try:
            resolved_repo = str(
                resolve_hf_repo_for_gguf(target, hf_token=hf_token) or ""
            ).strip()
        except Exception as exc:  # discovery is an enrichment, never a failure mode
            logger.warning("HF repo discovery failed for %s: %s: %s", sid, type(exc).__name__, exc)
            resolved_repo = ""
    hub_repo = sid if is_repo else resolved_repo
    if hf_metadata is None and allow_network and hub_repo:
        hf_metadata = fetch_hf_metadata(hub_repo, hf_token=hf_token)
    if readme_text is None and hub_repo:
        if allow_network:
            readme_text = fetch_readme_text(hub_repo, hf_token=hf_token)
        elif use_local_hf_cache:
            snap = _hf_snapshot_dir(hub_repo)
            readme_file = snap / "README.md" if snap is not None else None
            if readme_file is not None and readme_file.is_file():
                try:
                    readme_text = readme_file.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    readme_text = None
    if config is None and config_path is None and use_local_hf_cache and hub_repo:
        snap = _hf_snapshot_dir(hub_repo)
        if snap is not None:
            config = load_config_json(snap / "config.json")
    if config is None and config_path is not None:
        config = load_config_json(config_path)

    # base_model card fallback (2026-12-24): quant repos ship llama.cpp usage
    # instructions, not capabilities — when their metadata declares an upstream
    # ``base_model``, merge that repo's metadata + README into the evidence so
    # Tier-1 scores the REAL model (non-zero specialty confidence). Opt-in with
    # the network leg and best-effort by contract: offline / unmatched -> the
    # inputs come back unchanged (``merge_base_model_evidence`` never raises).
    base_repo = ""
    if allow_network and hub_repo:
        hf_metadata, readme_text, base_repo = merge_base_model_evidence(
            hf_metadata, readme_text, hub_repo=hub_repo, hf_token=hf_token
        )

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
    if resolved_repo:
        # Provenance of the Hub evidence a local GGUF profile just ingested
        # (the cache KEY stays the canonical local file name — this is a
        # reference, never a key).
        profile["hf_repo"] = resolved_repo
    if base_repo:
        # Provenance of the UPSTREAM card whose README/tags/languages were merged
        # in (``unsloth/Qwen4-35B-A3B-GGUF`` -> ``Qwen/Qwen4-35B-A3B``) — again a
        # reference, never a cache key.
        profile["base_model"] = base_repo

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
