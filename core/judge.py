from __future__ import annotations

import html
import json
import logging
import math
import os
import random
import re
import time
import urllib.request
from pathlib import Path
from datetime import date, datetime

from typing import Any, Callable

# --- Lazy openai import (cold-start pass 2, 2026-12-23) -------------------------
# ``openai`` costs ~1.4-1.8 s to import and this module sits on app.py's startup
# path (app -> core.judge). The module attribute STAYS DEFINED (``None`` until
# first use) so ``monkeypatch.setattr(judge, "OpenAI", factory)``-style test
# patching (tests/test_anthropic_integration.py) keeps working; ``_use_openai()``
# imports on demand, never clobbers a patched global, and caches the class on
# the module global (one import per process at most).
OpenAI = None  # lazy — _use_openai(); kept as a module attr for test patching


def _use_openai():
    """Return the module-global ``OpenAI``, importing the real class on first use.

    Honours monkeypatched globals (tests patch ``judge.OpenAI``): a non-None
    value is returned as-is and never overwritten.
    """
    global OpenAI
    if OpenAI is None:
        from openai import OpenAI as _OpenAI

        OpenAI = _OpenAI
    return OpenAI

from core.data_engine import WINNER_BASE, WINNER_GGUF, WINNER_TIE
from core.metrics import check_programmatic_rule

DEPRECATIONS_URL = "https://developers.openai.com/api/docs/deprecations.md"
_MODEL_RE = re.compile(r"\b(gpt-[\w.-]+|o\d[\w.-]*|chatgpt-[\w.-]+)\b")
_DATE_RE = re.compile(r"\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2},?\s+\d{4}\b", re.IGNORECASE,)
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_TOOLS_DIR = _PROJECT_ROOT / "tools"
# Deprecation caches live OUTSIDE tools/ so the llama.cpp installer's
# tools/ cleanup can never delete approved model-routing rules (fix N1).
_CACHE_DIR = _PROJECT_ROOT / ".cache"
ACTIVE_CACHE_FILE = _CACHE_DIR / "openai_deprecations_active.json"
PENDING_CACHE_FILE = _CACHE_DIR / "openai_deprecations_pending.json"
PRICING_URL = "https://developers.openai.com/api/docs/pricing.md"
PRICING_CACHE_FILE = _CACHE_DIR / "openai_pricing_cache.json"
# Offline baseline snapshot — a DATA file (assets/pricing_seed.json), NOT prices
# hardcoded in code. The live JSON cache always wins over the seed, and the seed
# is optional: delete the file and the pricing tiers degrade gracefully to 'none'.
PRICING_SEED_FILE = _PROJECT_ROOT / "assets" / "pricing_seed.json"
# Curated judge data (catalog, seed judge, UI labels, judge prompt) lives OUTSIDE
# the code in assets/judge_data.json — same pattern as pricing_seed.json. The gavel
# icon is a separate asset file (assets/gavel_icon.svg).
JUDGE_DATA_FILE = _PROJECT_ROOT / "assets" / "judge_data.json"
GAVEL_ICON_FILE = _PROJECT_ROOT / "assets" / "gavel_icon.svg"
_PRICE_CELL_RE = re.compile(r"\$\s*(\d+(?:\.\d+)?)")

LEGACY_ACTIVE_CACHE_FILE = _TOOLS_DIR / "openai_deprecations_active.json"
LEGACY_PENDING_CACHE_FILE = _TOOLS_DIR / "openai_deprecations_pending.json"
CHECK_INTERVAL_SEC = 86400  # 24 hours
# Online re-verification policy for pricing (fix: 'cached' label stuck on screen
# after reconnecting). After a SUCCESS the data counts as 'live' for 15 min, then
# the source is re-checked. After a FAILURE the local cache/seed is served and the
# network is retried at most every 60 s — 'live' returns quickly when the internet
# comes back, without stalling the UI on every widget click.
PRICING_SUCCESS_TTL_SEC = 900
PRICING_FAIL_RETRY_SEC = 60

# --- Judge-catalog freshness (24h TTL validation against the official docs) ----
# MODELS_URL follows the same official-docs base as DEPRECATIONS_URL / PRICING_URL
# (model facts are grounded in developers.openai.com docs — never in code). The
# freshness run validates assets/judge_data.json against the live models.md and
# SURFACES drift as suggestions only; the catalog itself is never auto-rewritten.
MODELS_URL = "https://developers.openai.com/api/docs/models.md"
JUDGE_CATALOG_TTL_SEC = 86400  # 24 hours — same rhythm as CHECK_INTERVAL_SEC
# Offline resilience mirrors the pricing policy: after a FAILED check the network
# is retried at most every 60s so the sidebar never stalls on every rerun.
JUDGE_CATALOG_FAIL_RETRY_SEC = 60
JUDGE_CATALOG_STATUS_FILE = _CACHE_DIR / "judge_catalog_status.json"

logger = logging.getLogger(__name__)


def _build_judge_system_prompt(reason_lang: str = "tr") -> str:
    """Assemble the judge system prompt from assets/judge_data.json ('judge_prompts')."""
    prompts = _load_judge_data().get("judge_prompts", {})
    base = prompts.get("base", "")
    if (reason_lang or "en").lower() == "tr":
        base += prompts.get("tr_suffix", "")
    return base


# Pointwise (1-10 single-answer) judging contract — Step 5 (core/eval_judge.py).
# Data-first like the pairwise prompt: assets/judge_data.json 'judge_prompts'
# ('pointwise' + optional 'pointwise_tr_suffix'); this built-in English contract
# is the graceful fallback when the asset keys are missing (convention #8).
_POINTWISE_PROMPT_FALLBACK = (
    'You are an impartial, strict AI evaluator scoring a single model answer on a 1-10 scale '
    '(10 = excellent, 1 = useless or wrong). Judge factual accuracy against the reference answer '
    'when one is provided, plus instruction/format adherence, completeness and clarity. '
    'Return ONLY valid JSON with keys: {"score": int (1-10), "reason": "1-2 sentence justification"}.'
)


def _build_pointwise_system_prompt(reason_lang: str = "tr") -> str:
    """Assemble the POINTWISE judge system prompt (assets first, built-in fallback)."""
    prompts = _load_judge_data().get("judge_prompts", {})
    base = str(prompts.get("pointwise") or "").strip() or _POINTWISE_PROMPT_FALLBACK
    if (reason_lang or "en").lower() == "tr":
        base += str(prompts.get("pointwise_tr_suffix") or "")
    return base


def _load_gavel_icon_svg() -> str:
    """Judge verdict gavel icon — an external asset (assets/gavel_icon.svg).

    Loaded once at import time so page imports (`from core.judge import GAVEL_ICON_SVG`)
    keep working unchanged; edit the .svg file and restart to see icon changes.
    """
    try:
        return GAVEL_ICON_FILE.read_text(encoding="utf-8")
    except OSError:
        logger.warning("GAVEL icon asset missing: %s", GAVEL_ICON_FILE)
        return ""


GAVEL_ICON_SVG = _load_gavel_icon_svg()


# Interface contract with the pages (they index these keys directly); values are
# DATA and live in assets/judge_data.json ('ui_labels'). The skeleton below only
# keeps the key set so a missing data file degrades to empty labels, never KeyError.
_LABEL_FALLBACK_KEYS = (
    "verdict_title", "winner", "tie", "won_suffix", "score_a", "score_b",
    "reason", "eval_heading", "reasons_title", "tokens", "prompt_tok", "comp_tok", "total_tok",
)


def get_judge_ui_labels(lang: str = "tr") -> dict[str, str]:
    """Return localized UI labels for Judge verdict cards (defaults to Turkish)."""
    key = "tr" if (lang or "tr").lower() == "tr" else "en"
    table = _load_judge_data().get("ui_labels", {}).get(key)
    if isinstance(table, dict) and table:
        return dict(table)
    logger.error("Judge UI labels missing for '%s' in %s; using empty skeleton.", key, JUDGE_DATA_FILE)
    return {k: "" for k in _LABEL_FALLBACK_KEYS}


# Report / verdict-card phrases (comparison interpretation package, 2026-12-19).
# Same degradation contract as get_judge_ui_labels: a missing/invalid data file
# yields an empty-string skeleton, so callers (core.analysis, pages) never KeyError.
_REPORT_FALLBACK_CARD_KEYS = (
    "title", "no_judge", "labels_missing_note",
    "winner_b", "winner_a", "winner_tie",
    "score_line", "ci_line_sig", "ci_line_similar", "ci_line_none",
    "seg_rules", "seg_rouge", "extra_line",
    "speed_line", "speed_line_equal",
    "decision_heading", "decision_quality", "decision_speed",
    "decision_reason_clear", "decision_similar", "decision_leading", "decision_speed_none",
    "report_meta", "report_table_heading", "report_verdict_heading",
)


def get_report_labels(lang: str = "tr") -> dict:
    """Return localized verdict-card phrases + metric glossary (defaults to Turkish).

    Structure: {'card': {...phrase templates with {placeholders}...},
                'glossary': {...one-line metric explanations...}}.
    Used by core.analysis (verdict cards, report export) and the pages (glossary
    expander). The user's judge-language choice (judge_lang) routes both, so the
    whole comparison layer speaks the language the judge was run in.
    """
    key = "tr" if (lang or "tr").lower() == "tr" else "en"
    rl = _load_judge_data().get("report_labels")
    table = rl.get(key) if isinstance(rl, dict) else None
    card = table.get("card") if isinstance(table, dict) else None
    glossary = table.get("glossary") if isinstance(table, dict) else None
    if isinstance(card, dict) and card:
        return {
            "card": dict(card),
            "glossary": dict(glossary) if isinstance(glossary, dict) else {},
        }
    logger.error("Report labels missing for '%s' in %s; using empty skeleton.", key, JUDGE_DATA_FILE)
    return {"card": {k: "" for k in _REPORT_FALLBACK_CARD_KEYS}, "glossary": {}}


def _parse_shutdown_iso(cell_text: str) -> str:
    """Extract 'Mon DD, YYYY' from a table cell and return 'YYYY-MM-DD' (or '')."""
    m = _DATE_RE.search(cell_text)
    if not m:
        return ""
    raw = m.group(0)
    parts = raw.split()
    mon_abbr = parts[0][:3].capitalize()
    normalized = f"{mon_abbr} {' '.join(parts[1:])}"
    for fmt in ("%b %d, %Y", "%B %d, %Y", "%b %d %Y", "%B %d %Y"):
        try:
            return datetime.strptime(normalized, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return ""


def _parse_pricing_md(md_text: str) -> dict[str, dict[str, float]]:
    """Parse OpenAI pricing.md tables into {model_id: {'input_per_1m': float, 'output_per_1m': float}}."""
    prices: dict[str, dict[str, float]] = {}
    in_i = out_i = model_i = None

    for line in md_text.splitlines():
        s = line.strip()
        if not s.startswith("|"):
            continue
        cols = [c.strip() for c in s.strip("|").split("|")]
        if all(re.fullmatch(r":?-{3,}:?", c) for c in cols):
            continue
        low = [c.lower() for c in cols]
        if "input" in low and "output" in low:
            model_i = next((i for i, c in enumerate(low) if "model" in c), 0)
            in_i = next((i for i, c in enumerate(low) if c == "input" or "standard input" in c), None)
            out_i = next((i for i, c in enumerate(low) if c == "output" or "standard output" in c), None)
            continue
        if model_i is None or in_i is None or out_i is None or len(cols) <= max(model_i, in_i, out_i):
            continue

        m_model = _MODEL_RE.search(cols[model_i])
        m_in = _PRICE_CELL_RE.search(cols[in_i])
        m_out = _PRICE_CELL_RE.search(cols[out_i])
        if not (m_model and m_in and m_out):
            continue

        mid = m_model.group(1).lower()
        if mid not in prices:
            prices[mid] = {
                "input_per_1m": float(m_in.group(1)),
                "output_per_1m": float(m_out.group(1)),
            }
    return prices


def _read_json_safe(path: Path, default: dict) -> dict:
    try:
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
    except Exception:
        pass
    return dict(default)


_JUDGE_DATA_CACHE: dict[str, Any] = {"stamp": "INIT", "data": {}}


def _load_judge_data() -> dict:
    """Curated judge data (catalog / seed judge / UI labels / prompt) from
    assets/judge_data.json — memoized by file mtime so edits apply WITHOUT a restart.

    Same philosophy as pricing_seed.json: data lives OUTSIDE the code. A missing or
    invalid file degrades gracefully (empty data + warning) instead of crashing.
    """
    try:
        stamp = JUDGE_DATA_FILE.stat().st_mtime
    except OSError:
        stamp = None
    if _JUDGE_DATA_CACHE["stamp"] != stamp:
        data = _read_json_safe(JUDGE_DATA_FILE, {})
        if not isinstance(data.get("catalog"), list) or not data["catalog"]:
            logger.warning("Judge catalog missing/invalid in %s; recommendations degraded.", JUDGE_DATA_FILE)
        _JUDGE_DATA_CACHE.update({"stamp": stamp, "data": data})
    return _JUDGE_DATA_CACHE["data"]


_PRICING_SOURCE: dict[str, Any] = {}


def _seed_prices() -> dict[str, dict[str, float]]:
    """Load the offline baseline snapshot (assets/pricing_seed.json — a data file)."""
    return _read_json_safe(PRICING_SEED_FILE, {}).get("prices", {})


def get_pricing_source() -> dict:
    """UI meta without network: where the current pricing data comes from.

    source: 'live' (fetched from OpenAI just now) | 'cache' (local JSON snapshot)
    | 'seed' (bundled baseline) | 'none' (no data yet).
    """
    if _PRICING_SOURCE:
        return dict(_PRICING_SOURCE)
    cached = _read_json_safe(PRICING_CACHE_FILE, {"prices": {}, "updated_at": ""})
    if cached.get("prices"):
        return {"source": "cache", "updated_at": cached.get("updated_at", ""), "model_count": len(cached["prices"])}
    seed = _seed_prices()
    if seed:
        snap = _read_json_safe(PRICING_SEED_FILE, {})
        return {"source": "seed", "updated_at": snap.get("snapshot_date", ""), "model_count": len(seed)}
    return {"source": "none", "updated_at": "", "model_count": 0}


def sync_openai_pricing_cache(force: bool = False) -> dict[str, dict[str, float]]:
    """OpenAI 1M-token pricing, offline-resilient and free of hardcoded prices.

    Online re-verification policy:
    - After a SUCCESSFUL fetch the data counts as 'live' for PRICING_SUCCESS_TTL_SEC
      (15 min) and is served instantly without a network round-trip.
    - After a FAILED fetch (offline) the local JSON cache (or bundled seed) is
      served, labelled 'cached price info <date>', and the network is retried at
      most every PRICING_FAIL_RETRY_SEC (60 s) — so the 'live' label returns
      quickly once the internet is back, without stalling every widget click.
    """
    cached = _read_json_safe(PRICING_CACHE_FILE, {"prices": {}, "last_checked": 0, "last_attempt": 0, "updated_at": ""})
    now = time.time()
    last_ok = float(cached.get("last_checked", 0) or 0)
    last_try = float(cached.get("last_attempt", 0) or 0)

    def _serve_cache() -> dict[str, dict[str, float]]:
        _PRICING_SOURCE.update({"source": "cache", "updated_at": cached.get("updated_at", ""), "model_count": len(cached["prices"])})
        return cached["prices"]

    def _serve_seed_or_empty() -> dict[str, dict[str, float]]:
        seed = _seed_prices()
        if seed:
            snap = _read_json_safe(PRICING_SEED_FILE, {})
            _PRICING_SOURCE.update({"source": "seed", "updated_at": snap.get("snapshot_date", ""), "model_count": len(seed)})
            return seed
        _PRICING_SOURCE.update({"source": "none", "updated_at": "", "model_count": 0})
        return {}

    def _persist_last_attempt(ts: float) -> None:
        # Remember the failed attempt so the UI is not re-stalled on every click.
        try:
            cached["last_attempt"] = ts
            _CACHE_DIR.mkdir(parents=True, exist_ok=True)
            PRICING_CACHE_FILE.write_text(json.dumps(cached, indent=2), encoding="utf-8")
        except Exception:
            pass

    verified_live = bool(cached.get("prices")) and last_ok >= last_try and (now - last_ok) < PRICING_SUCCESS_TTL_SEC
    if not force:
        if verified_live:
            # Data was live-verified moments ago: serve instantly as 'live'.
            _PRICING_SOURCE.update({"source": "live", "updated_at": cached.get("updated_at", ""), "model_count": len(cached["prices"])})
            return cached["prices"]
        last_event = max(last_ok, last_try)
        cooldown = PRICING_FAIL_RETRY_SEC if last_try > last_ok else PRICING_SUCCESS_TTL_SEC
        if (now - last_event) < cooldown:
            if cached.get("prices"):
                return _serve_cache()
            return _serve_seed_or_empty()

    try:
        req = urllib.request.Request(PRICING_URL, headers={"User-Agent": "LLM-Eval-Lab/1.0"})
        with urllib.request.urlopen(req, timeout=8.0) as resp:
            md_text = resp.read().decode("utf-8", errors="replace")
    except Exception as exc:
        _persist_last_attempt(now)
        if force:
            raise RuntimeError(f"Failed to fetch OpenAI pricing: {exc}") from exc
        logger.debug("Live OpenAI pricing fetch skipped (%s); using local JSON cache/seed.", exc)
        if cached.get("prices"):
            return _serve_cache()
        return _serve_seed_or_empty()

    parsed = _parse_pricing_md(md_text)
    if not parsed:
        # Fetched OK but 0 prices parsed -> page format may have changed.
        logger.warning("Pricing page fetched but 0 prices parsed; URL/format may have changed.")
        _persist_last_attempt(now)
        if force:
            raise RuntimeError("OpenAI pricing page fetched but 0 prices parsed; format may have changed.")
        if cached.get("prices"):
            return _serve_cache()
        return _serve_seed_or_empty()

    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    updated_at = time.strftime("%Y-%m-%d %H:%M:%S")
    PRICING_CACHE_FILE.write_text(
        json.dumps({"prices": parsed, "last_checked": now, "last_attempt": now, "updated_at": updated_at}, indent=2),
        encoding="utf-8",
    )
    _PRICING_SOURCE.update({"source": "live", "updated_at": updated_at, "model_count": len(parsed)})
    return parsed


def get_model_1m_pricing(model_id: str, force_refresh: bool = False) -> tuple[float | None, float | None, str]:
    """Return (input_per_1m, output_per_1m, source) — source: 'live'|'cache'|'seed'|'none'.

    Prices come ONLY from the fetched/cached/seeded OpenAI table; there is no
    hardcoded price table in the code anymore (the old FALLBACK_MODEL_PRICING
    went stale — e.g. gpt-6-luna was listed at half its real price).
    """
    clean = (model_id or "").strip().lower()
    if not clean:
        return None, None, "none"
    prices = sync_openai_pricing_cache(force=force_refresh)
    source = _PRICING_SOURCE.get("source", "none")

    if clean in prices:
        v = prices[clean]
        return float(v["input_per_1m"]), float(v["output_per_1m"]), source
    # Dated-variant fallback (gpt-4.1-2025-04-14 -> gpt-4.1); the LONGEST
    # matching key wins so 'gpt-6-astra-law' is preferred over 'gpt-6-astra'.
    best_k = None
    for k in prices:
        if clean.startswith(k) and (best_k is None or len(k) > len(best_k)):
            best_k = k
    if best_k:
        v = prices[best_k]
        return float(v["input_per_1m"]), float(v["output_per_1m"]), source
    return None, None, source


def _parse_deprecations_md(md_text: str) -> dict[str, dict[str, str]]:
    """Parse deprecations.md tables into {model_id: {'replacement': str, 'shutdown_date': str}}."""
    mapping: dict[str, dict[str, str]] = {}
    date_i = old_i = new_i = None
    for line in md_text.splitlines():
        s = line.strip()
        if not s.startswith("|"):
            continue
        cols = [c.strip() for c in s.strip("|").split("|")]
        if all(re.fullmatch(r":?-{3,}:?", c) for c in cols):
            continue
        low = [c.lower() for c in cols]
        if any("shutdown date" in c for c in low):
            date_i = next((i for i, c in enumerate(low) if "shutdown date" in c), None)
            old_i = next((i for i, c in enumerate(low) if c.startswith(("affected", "model"))), None)
            new_i = next((i for i, c in enumerate(low) if "replacement" in c), None)
            continue
        if date_i is None or old_i is None or new_i is None or len(cols) <= max(date_i, old_i, new_i):
            continue
        m = _MODEL_RE.search(cols[new_i])
        if not m:
            continue
        iso_date = _parse_shutdown_iso(cols[date_i])
        old_cell = re.sub(r"<a\b[^>]*>\s*</a>", "", cols[old_i])
        for oid in _MODEL_RE.findall(old_cell):
            if oid.lower() != m.group(1).lower():
                mapping[oid.lower()] = {
                    "replacement": m.group(1),
                    "shutdown_date": iso_date,
                }
    return mapping


def _read_cache_json(path: Path, legacy_path: Path, default: dict) -> dict:
    """Read a cache file with fallback to the legacy tools/ location (fix N1)."""
    if path.exists():
        return _read_json_safe(path, default)
    if legacy_path.exists():
        return _read_json_safe(legacy_path, default)
    return dict(default)


def get_deprecation_status() -> dict:
    """Return current active map and any pending unapproved update without network calls."""
    active_data = _read_cache_json(ACTIVE_CACHE_FILE, LEGACY_ACTIVE_CACHE_FILE, {"map": {}, "last_checked": 0, "updated_at": ""})
    pending_data = _read_cache_json(PENDING_CACHE_FILE, LEGACY_PENDING_CACHE_FILE, {"map": {}, "changes": [], "fetched_at": ""})
    changes = pending_data.get("changes", [])
    return {
        "has_pending": bool(changes),
        "changes": changes,
        "fetched_at": pending_data.get("fetched_at", ""),
        "active_count": len(active_data.get("map", {})),
        "last_checked": active_data.get("last_checked", 0),
        "parse_warning": bool(active_data.get("parse_warning", False)),
    }


def check_deprecation_updates(force: bool = False) -> dict:
    """Check OpenAI deprecations.md every 24h (or when forced) and stage changes for user approval."""
    active_data = _read_cache_json(ACTIVE_CACHE_FILE, LEGACY_ACTIVE_CACHE_FILE, {"map": {}, "last_checked": 0, "updated_at": ""})
    now = time.time()

    if not force and (now - float(active_data.get("last_checked", 0))) < CHECK_INTERVAL_SEC:
        return get_deprecation_status()

    try:
        req = urllib.request.Request(
            DEPRECATIONS_URL,
            headers={"User-Agent": "LLM-Eval-Lab/1.0"},
        )
        with urllib.request.urlopen(req, timeout=8.0) as resp:
            md_text = resp.read().decode("utf-8", errors="replace")

        fetched_map = _parse_deprecations_md(md_text)
        active_data["last_checked"] = now
        if not fetched_map:
            # Fix #15: fetched OK but 0 rules parsed -> page format may have changed.
            logger.warning("Deprecations page fetched but 0 rules parsed; table format may have changed.")
        active_data["parse_warning"] = not fetched_map
        _CACHE_DIR.mkdir(parents=True, exist_ok=True)
        ACTIVE_CACHE_FILE.write_text(json.dumps(active_data, indent=2), encoding="utf-8")
        # One-time migration off the legacy tools/ caches (fix N1).
        LEGACY_ACTIVE_CACHE_FILE.unlink(missing_ok=True)
        if LEGACY_PENDING_CACHE_FILE.exists():
            if not PENDING_CACHE_FILE.exists():
                LEGACY_PENDING_CACHE_FILE.replace(PENDING_CACHE_FILE)
            else:
                LEGACY_PENDING_CACHE_FILE.unlink(missing_ok=True)

        if fetched_map:
            old_map: dict[str, dict[str, str]] = active_data.get("map", {})

            def _fmt_entry(ent: dict[str, str] | str | None) -> str:
                if not ent:
                    return "— (None)"
                if isinstance(ent, str):
                    return ent
                rep = ent.get("replacement", "")
                dt = ent.get("shutdown_date", "")
                return f"{rep} ({dt})" if dt else rep

            changes = [
                {
                    "model": k,
                    "before": _fmt_entry(old_map.get(k)),
                    "after": _fmt_entry(v),
                }
                for k, v in sorted(fetched_map.items())
                if old_map.get(k) != v
            ]
            if changes:
                pending_payload = {
                    "map": fetched_map,
                    "changes": changes,
                    "fetched_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                }
                PENDING_CACHE_FILE.write_text(json.dumps(pending_payload, indent=2), encoding="utf-8")
            else:
                PENDING_CACHE_FILE.unlink(missing_ok=True)
                LEGACY_PENDING_CACHE_FILE.unlink(missing_ok=True)
    except Exception as exc:
        if force:
            raise RuntimeError(f"Failed to check OpenAI deprecations: {exc}") from exc

    return get_deprecation_status()


def apply_pending_deprecation_update() -> int:
    """Approve and activate staged deprecation replacements; returns number of applied rules."""
    src = PENDING_CACHE_FILE if PENDING_CACHE_FILE.exists() else LEGACY_PENDING_CACHE_FILE
    if not src.exists():
        return 0
    # Fix #14: a corrupt payload or a missing/invalid 'map' must NEVER wipe the
    # active routing map. Discard the bad file and leave 'active' untouched.
    try:
        pending = json.loads(src.read_text(encoding="utf-8"))
    except Exception:
        pending = None
    if not isinstance(pending, dict) or not isinstance(pending.get("map"), dict):
        logger.warning("Discarding corrupt pending deprecation file (%s); active rules untouched.", src)
        src.unlink(missing_ok=True)
        LEGACY_PENDING_CACHE_FILE.unlink(missing_ok=True)
        return 0
    new_map = pending["map"]
    active_data = {
        "map": new_map,
        "last_checked": time.time(),
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "parse_warning": False,
    }
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    ACTIVE_CACHE_FILE.write_text(json.dumps(active_data, indent=2), encoding="utf-8")
    src.unlink(missing_ok=True)
    LEGACY_PENDING_CACHE_FILE.unlink(missing_ok=True)
    LEGACY_ACTIVE_CACHE_FILE.unlink(missing_ok=True)
    return len(new_map)


def _follow_replacement_chain(start_model: str, active_map: dict, today_iso: str) -> tuple[str, list[str], str | None]:
    """Follow retired model replacements iteratively (A -> B -> C) until an active model is reached."""
    curr = start_model
    visited: set[str] = set()
    chain: list[str] = []
    upcoming_warn: str | None = None

    while True:
        if curr.lower() in visited:
            # Fix #25: cyclic replacement map -> keep the requested model instead
            # of ping-ponging through retired models.
            logger.warning("Judge replacement cycle detected at %r; keeping %r.", curr, start_model)
            return start_model, [], upcoming_warn
        visited.add(curr.lower())
        entry = active_map.get(curr.lower())
        if not isinstance(entry, dict):
            break
        repl = (entry.get("replacement") or "").strip()
        s_date = (entry.get("shutdown_date") or "").strip()
        if not repl:
            break
        if s_date and s_date > today_iso:
            upcoming_warn = (
                f"`{curr}` is scheduled for shutdown on **{s_date}** (recommended replacement: `{repl}`). "
                f"Running with `{curr}` as requested."
            )
            break
        chain.append(f"{curr} → {repl}" + (f" ({s_date})" if s_date else ""))
        curr = repl

    return curr, chain, upcoming_warn


_ACTIVE_MAP_CACHE: dict[str, Any] = {"stamp": "INIT", "map": {}}


def _active_cache_stamp() -> tuple:
    """(mtime_primary, mtime_legacy): any cache change invalidates the memo."""
    stamps = []
    for p in (ACTIVE_CACHE_FILE, LEGACY_ACTIVE_CACHE_FILE):
        try:
            stamps.append(p.stat().st_mtime)
        except OSError:
            stamps.append(None)
    return tuple(stamps)


def _active_map_cached() -> dict:
    """Fix #28: memoize the active map by cache-file stamp (was re-read per candidate)."""
    stamp = _active_cache_stamp()
    if _ACTIVE_MAP_CACHE["stamp"] != stamp:
        _ACTIVE_MAP_CACHE["map"] = _read_cache_json(
            ACTIVE_CACHE_FILE, LEGACY_ACTIVE_CACHE_FILE, {"map": {}}
        ).get("map", {})
        _ACTIVE_MAP_CACHE["stamp"] = stamp
    return _ACTIVE_MAP_CACHE["map"]


def get_default_judge_model(seed: str | None = None) -> str:
    """Return the latest active successor for the default seed judge model.

    The seed itself comes from assets/judge_data.json ('default_seed_judge');
    the `seed` argument overrides it for callers that need a different one.
    """
    seed = (seed or _load_judge_data().get("default_seed_judge", "")).strip()
    if not seed:
        logger.error("No default judge seed configured in %s.", JUDGE_DATA_FILE)
        return ""
    active_map = _active_map_cached()
    resolved, _, _ = _follow_replacement_chain(seed, active_map, date.today().isoformat())
    return resolved


def resolve_judge_model(requested_model: str) -> tuple[str, str | None]:
    """Auto-route retired models across chains; warn on upcoming deprecations without overriding user choice."""
    clean = (requested_model or "").strip() or get_default_judge_model()
    active_map = _active_map_cached()
    resolved, chain, upcoming_warn = _follow_replacement_chain(clean, active_map, date.today().isoformat())

    if chain:
        path_str = " | ".join(chain)
        return resolved, f"`{clean}` is retired by OpenAI ({path_str}); automatically routed to `{resolved}`."
    return resolved, upcoming_warn


_TIER_ORDER = {"standard": 1, "strong": 2, "flagship": 3}
_COST_ORDER = {"budget": 1, "balanced": 2, "premium": 3}

# Per-priority dimension weights: (reasoning_tier, cost, latency, context, json).
# The tier weight stays high in ALL modes, so the Optimization Priority choice can
# trade COST PROFILE but can never trade down the requested judging depth.
_PRIO_WEIGHTS: dict[str, tuple[float, float, float, float, float]] = {
    "balanced": (3.0, 1.0, 0.6, 0.4, 0.6),
    "latency": (3.0, 0.8, 1.6, 0.2, 0.4),
    "context": (3.0, 0.8, 0.3, 1.6, 0.4),
    "json": (3.0, 0.8, 0.4, 0.2, 1.6),
}


def _ctx_score(context_k: int) -> int:
    """Coarse context class: 0 = 1M-class (>=500K), 1 = mid (>=200K), 2 = small."""
    return 0 if context_k >= 500 else (1 if context_k >= 200 else 2)


def _sanitize_judge_catalog(raw: Any) -> list[dict[str, Any]]:
    """Defensive pass over the raw ``catalog`` list from assets/judge_data.json.

    Phase-3 hardening (2026-12-22): a hand-edited or corrupt catalog must never
    crash the recommender, the 404 fallback chain or the trending helpers. The
    pass DROPS entries that are not dicts or carry no non-empty ``model`` id
    (duplicate ids collapse to the first occurrence) and COERCES the optional
    scoring fields to safe types (missing/corrupt -> neutral defaults), so every
    returned entry is guaranteed to have all the keys those callers index
    directly: ``model``, ``reasoning_tier``, ``cost_profile``, ``latency_rank``,
    ``context_k``, ``json_rank``. Extra curation fields are preserved as-is.
    """
    if not isinstance(raw, list):
        return []
    cleaned: list[dict[str, Any]] = []
    seen: set[str] = set()
    for entry in raw:
        if not isinstance(entry, dict):
            continue
        model = str(entry.get("model") or "").strip()
        if not model or model in seen:
            continue
        seen.add(model)
        out = dict(entry)  # keep any extra curation fields intact
        out["model"] = model
        out["reasoning_tier"] = str(entry.get("reasoning_tier") or "").strip().lower()
        out["cost_profile"] = str(entry.get("cost_profile") or "").strip().lower()
        out["latency_rank"] = _num_or(entry.get("latency_rank"), int, 0)
        out["context_k"] = _num_or(entry.get("context_k"), int, 0)
        out["json_rank"] = _num_or(entry.get("json_rank"), int, 0)
        cleaned.append(out)
    return cleaned


def recommend_judge_model(
    reasoning_tier: str = "strong",
    cost_profile: str = "balanced",
    priority: str = "balanced",
) -> dict[str, Any]:
    """Recommend the best active OpenAI judge model matching reasoning, cost, and priority criteria.

    Scoring is a weighted sum (see _PRIO_WEIGHTS): the reasoning tier carries a large
    weight in every mode, so the Optimization Priority choice can trade COST PROFILE
    but can never trade down the requested judging depth. Within a tier, the
    latency / context / JSON-reliability weights make the priority selector an active
    decision factor instead of a last-resort tie-breaker (the old tuple-sort only
    consulted priority after tier+cost had already produced a unique winner, which
    made the selector a no-op in 9/9 tier+cost cells).
    """
    req_tier = (reasoning_tier or "strong").strip().lower()
    req_cost = (cost_profile or "balanced").strip().lower()
    req_prio = (priority or "balanced").strip().lower()

    t_target = _TIER_ORDER.get(req_tier, 2)
    c_target = _COST_ORDER.get(req_cost, 2)
    wt, wc, wl, wx, wj = _PRIO_WEIGHTS.get(req_prio, _PRIO_WEIGHTS["balanced"])

    # Sanitized (Phase-3): malformed entries dropped, optional fields coerced —
    # _score_candidate below indexes every field directly and can no longer KeyError.
    catalog = _sanitize_judge_catalog(_load_judge_data().get("catalog", []))
    if not catalog:
        logger.warning("Judge catalog missing/invalid in %s; recommendation unavailable.", JUDGE_DATA_FILE)
        return {
            "model": "", "catalog_model": "",
            "reasoning_tier": req_tier, "cost_profile": req_cost, "context_k": 0,
            "input_per_1m": None, "output_per_1m": None,
            "price_label": f"Judge catalog unavailable — {JUDGE_DATA_FILE.name} missing",
            "equivalents": [], "route_note": "",
        }

    def _score_candidate(entry: dict[str, Any]) -> tuple:
        t_dist = abs(_TIER_ORDER.get(entry["reasoning_tier"], 2) - t_target)
        c_dist = abs(_COST_ORDER.get(entry["cost_profile"], 2) - c_target)
        score = (
            wt * t_dist
            + wc * c_dist
            + wl * entry["latency_rank"]
            + wx * _ctx_score(entry["context_k"])
            + wj * entry["json_rank"]
        )
        # Deterministic tie-breaks: tier fit, cost fit, raw context, JSON rank, latency.
        return (round(score, 6), t_dist, c_dist, -entry["context_k"], entry["json_rank"], entry["latency_rank"])

    ranked = sorted(catalog, key=_score_candidate)
    best = ranked[0]
    # Models that tie the winner on EVERY scored axis are spec-equivalent within
    # this tier/cost class (verified against the official model pages: e.g.
    # gpt-6.1-sol and gpt-6.2-sol share 1.05M ctx, the same price band, and the
    # same rate limits). Surfacing them lets the UI explain a stable pick instead
    # of looking like a broken priority selector.
    best_key = _score_candidate(best)
    equivalents = [e["model"] for e in ranked[1:] if _score_candidate(e) == best_key]
    active_model, route_note = resolve_judge_model(best["model"])
    in_p, out_p, source = get_model_1m_pricing(active_model)
    if in_p is not None and out_p is not None:
        meta = get_pricing_source()
        snap_date = str(meta.get("updated_at", ""))[:10]
        base = f"${in_p:.2f} in / ${out_p:.2f} out per 1M tok"
        if source == "live":
            price_label = f"{base} (live)"
        elif source in ("cache", "seed"):
            price_label = f"{base} (cached price info {snap_date})"
        else:
            price_label = f"{base} (no local data yet)"
    else:
        price_label = "Pricing unavailable — connect to the internet once to fetch"

    return {
        "model": active_model,
        "catalog_model": best["model"],
        "reasoning_tier": best["reasoning_tier"],
        "cost_profile": best["cost_profile"],
        "context_k": best["context_k"],
        "input_per_1m": in_p,
        "output_per_1m": out_p,
        "price_label": price_label,
        "equivalents": equivalents,
        "route_note": route_note or "",
    }

_NON_JUDGE_HINTS = (
    "healthcare", "-law", "cyber", "rosalind", "audio", "image", "live",
    "realtime", "transcribe", "whisper", "embedding", "moderation", "oss",
    "search", "codex",
)

_GEN_VERSION_RE = re.compile(r"^gpt-(\d+(?:\.\d+)?)", re.IGNORECASE)
_VARIANT_PRIORITY: dict[str, int] = {
    "astra": 50,
    "sol": 45,
    "terra": 40,
    "luna": 35,
    "pro": 30,
    "mini": 20,
    "nano": 15,
}


def _model_trend_rank(model_id: str, catalog_order: dict[str, int]) -> tuple:
    """Rank active OpenAI judge models from newest/most trending to older generations."""
    low = model_id.lower()
    is_dated = 1 if re.search(r"-20\d{2}-\d{2}-\d{2}$", low) else 0
    m = _GEN_VERSION_RE.match(low)
    gen_num = float(m.group(1)) if m else 0.0
    var_score = max((pts for tag, pts in _VARIANT_PRIORITY.items() if tag in low), default=25)
    cat_idx = catalog_order.get(low, 999)
    return (is_dated, -gen_num, -var_score, cat_idx, low)


def get_trending_judge_models() -> list[str]:
    """Return active OpenAI judge models ordered from newest/most trending down to older models."""
    # Sanitized (Phase-3): every entry is a dict with a guaranteed model id.
    catalog = _sanitize_judge_catalog(_load_judge_data().get("catalog", []))
    catalog_order = {
        str(e["model"]).strip().lower(): idx
        for idx, e in enumerate(catalog)
    }

    raw_pool: list[str] = []
    seed = get_default_judge_model()
    if seed:
        raw_pool.append(seed)
    for m in catalog_order:
        raw_pool.append(m)

    try:
        live_prices = sync_openai_pricing_cache(force=False)
        for mid in live_prices:
            low = mid.lower()
            if (
                low.startswith("gpt-")
                and not any(h in low for h in _NON_JUDGE_HINTS)
                and not re.search(r"-20\d{2}-\d{2}-\d{2}$", low)
            ):
                raw_pool.append(low)
    except Exception:
        pass

    active_models: list[str] = []
    seen: set[str] = set()
    for mid in raw_pool:
        resolved, _ = resolve_judge_model(mid)
        r_low = resolved.lower()
        if r_low and r_low not in seen and not any(h in r_low for h in _NON_JUDGE_HINTS):
            seen.add(r_low)
            active_models.append(resolved)

    active_models.sort(key=lambda m: _model_trend_rank(m, catalog_order))
    return active_models


# ---------------------------------------------------------------- catalog freshness
# The curated judge catalog (assets/judge_data.json) can silently drift away from
# the official model lineup: OpenAI documents new models (possible judge-worthy
# candidates for the user to curate) and the docs/pricing tables drop retired ones
# (dead catalog entries). These helpers validate the catalog against the official
# models.md + the pricing cache on a 24h TTL and SURFACE the drift in the sidebar.
# They never rewrite the catalog: tier/cost/rank fields are human curation
# decisions, so candidates are suggestions only (user-approval convention).

# The official models.md lists models as links whose URL slug IS the model id:
#   - [GPT-6.3 Astra](/api/docs/models/gpt-6.3-astra.md): Our flagship model ...
# The id lives in the slug, NOT in the display text (display names carry spaces
# and capitalization, and can diverge from the API id).
_DOCS_MODEL_RE = re.compile(r"\]\((?:/)?api/docs/models/([^)\s#]+?)(?:\.md)?\)", re.IGNORECASE)
_DOCS_NON_MODEL_SLUGS = frozenset({"all"})  # /api/docs/models/all.md is the index page


def _fetch_models_md() -> str:
    """Fetch the official models.md (split out so tests can inject content)."""
    req = urllib.request.Request(MODELS_URL, headers={"User-Agent": "LLM-Eval-Lab/1.0"})
    with urllib.request.urlopen(req, timeout=8.0) as resp:
        return resp.read().decode("utf-8", errors="replace")


def _parse_models_md_ids(md_text: str) -> list[str]:
    """Model ids listed in the official models.md (lowercase, unique, document order)."""
    ids: list[str] = []
    seen: set[str] = set()
    for m in _DOCS_MODEL_RE.finditer(md_text):
        slug = m.group(1).strip().lower()
        if not slug or slug in _DOCS_NON_MODEL_SLUGS:
            continue
        if slug not in seen:
            seen.add(slug)
            ids.append(slug)
    return ids


def _judge_catalog_drift(catalog_ids: list[str], docs_ids: list[str], priced_ids: list[str]) -> dict:
    """Compare the curated catalog against the official docs + live pricing.

    - 'candidates': judge-suitable models documented in models.md but ABSENT from
      the curated catalog. Same suitability filter as get_trending_judge_models()
      (gpt-* family; specialized variants via the shared _NON_JUDGE_HINTS and
      dated snapshots excluded — single definition, no duplication). Suggestions
      only: adding them is a curation decision for the user.
    - 'missing': catalog entries that appear in NEITHER the docs NOR the pricing
      table (dead entries — the removed gpt-4.1-nano pattern).
    """
    cat = [str(m).strip().lower() for m in catalog_ids if str(m).strip()]
    cat_set = set(cat)
    docs_set = {str(m).strip().lower() for m in docs_ids}
    priced_set = {str(m).strip().lower() for m in priced_ids}

    candidates: list[str] = []
    seen: set[str] = set()
    for m in docs_ids:
        low = str(m).strip().lower()
        if not low or low in cat_set or low in seen:
            continue
        if (
            low.startswith("gpt-")
            and not any(h in low for h in _NON_JUDGE_HINTS)
            and not re.search(r"-20\d{2}-\d{2}-\d{2}$", low)
        ):
            seen.add(low)
            candidates.append(low)
    missing = [low for low in cat if low not in docs_set and low not in priced_set]
    return {"candidates": candidates, "missing": missing}


def _num_or(value, cast, default=0):
    """Coerce a cached JSON value; corrupt types degrade to the default (UI-safe)."""
    try:
        return cast(value)
    except (TypeError, ValueError):
        return default


def get_judge_catalog_status() -> dict:
    """The last persisted freshness status WITHOUT any network call (UI-safe).

    A missing/corrupt status file degrades to an empty skeleton — the sidebar
    must never crash because a cache file is absent (graceful degradation).
    """
    data = _read_json_safe(JUDGE_CATALOG_STATUS_FILE, {})

    def _str_list(key: str) -> list[str]:
        val = data.get(key)
        return [str(x) for x in val] if isinstance(val, list) else []

    return {
        "checked_at": str(data.get("checked_at", "") or ""),
        "checked_ts": _num_or(data.get("checked_ts"), float),
        "last_attempt": _num_or(data.get("last_attempt"), float),
        "source": str(data.get("source", "") or ""),
        "docs_model_count": _num_or(data.get("docs_model_count"), int),
        "candidates": _str_list("candidates"),
        "missing": _str_list("missing"),
        "parse_warning": bool(data.get("parse_warning", False)),
        "last_error": str(data.get("last_error", "") or ""),
    }


def sync_judge_catalog_status(force: bool = False) -> dict:
    """Validate the curated judge catalog against the official models.md + pricing cache.

    24h TTL: within JUDGE_CATALOG_TTL_SEC of the last successful check the
    persisted status is served without any network call. Offline-resilient: a
    failed fetch serves the last known status (or a 'never-checked' skeleton),
    records the attempt, and retries the network at most every
    JUDGE_CATALOG_FAIL_RETRY_SEC so reruns never stall. force=True raises a
    clear RuntimeError instead of degrading (the manual button path).

    The result is ADVICE ONLY: 'candidates'/'missing' are surfaced in the UI;
    assets/judge_data.json is never rewritten automatically.
    """
    now = time.time()
    cached = _read_json_safe(JUDGE_CATALOG_STATUS_FILE, {})
    last_ok = _num_or(cached.get("checked_ts"), float)
    last_try = _num_or(cached.get("last_attempt"), float)

    if not force:
        if cached.get("checked_at") and (now - last_ok) < JUDGE_CATALOG_TTL_SEC:
            status = get_judge_catalog_status()
            status["source"] = "cache"
            return status
        if last_try > last_ok and (now - last_try) < JUDGE_CATALOG_FAIL_RETRY_SEC:
            status = get_judge_catalog_status()
            status["source"] = "stale" if status["checked_at"] else "never"
            return status

    try:
        md_text = _fetch_models_md()
        docs_ids = _parse_models_md_ids(md_text)
        if not docs_ids:
            raise ValueError("models.md fetched but 0 model ids parsed; page format may have changed.")
        # Sanitized (Phase-3): drift check compares against well-formed ids only.
        catalog_ids = [
            e["model"]
            for e in _sanitize_judge_catalog(_load_judge_data().get("catalog", []))
        ]
        try:
            priced_ids = list(sync_openai_pricing_cache(force=False).keys())
        except Exception:
            priced_ids = []  # pricing unavailable -> drift check still works vs the docs alone
        drift = _judge_catalog_drift(catalog_ids, docs_ids, priced_ids)
        payload = {
            "checked_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "checked_ts": now,
            "last_attempt": now,
            "source": "live",
            "docs_model_count": len(docs_ids),
            "candidates": drift["candidates"],
            "missing": drift["missing"],
            "parse_warning": False,
            "last_error": "",
        }
        _CACHE_DIR.mkdir(parents=True, exist_ok=True)
        JUDGE_CATALOG_STATUS_FILE.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return dict(payload)
    except Exception as exc:
        if force:
            raise RuntimeError(f"Failed to validate judge catalog against models.md: {exc}") from exc
        logger.warning("Judge catalog freshness check skipped (%s); serving last known status.", exc)
        try:
            prev = _read_json_safe(JUDGE_CATALOG_STATUS_FILE, {})
            prev["last_attempt"] = now
            prev["last_error"] = str(exc)[:200]
            prev["parse_warning"] = "0 model ids parsed" in str(exc)
            _CACHE_DIR.mkdir(parents=True, exist_ok=True)
            JUDGE_CATALOG_STATUS_FILE.write_text(json.dumps(prev, indent=2), encoding="utf-8")
        except Exception:
            pass
        status = get_judge_catalog_status()
        status["source"] = "stale" if status["checked_at"] else "never"
        return status


def _remap_judge_reason(
    reason: str,
    b_is_first: bool,
    label_a: str = "Model A",
    label_b: str = "Model B",
) -> str:
    """Map Assistant A/B labels in the judge's reason back to clean, blue-highlighted Model A / Model B labels."""
    if not reason:
        return ""

    clean_a = f'<span class="judge-model-ref">{html.escape(label_a)}</span>'
    clean_b = f'<span class="judge-model-ref">{html.escape(label_b)}</span>'

    text = reason
    text = re.sub(r"\bAssistant\s+A\b", "__FIRST__", text, flags=re.IGNORECASE)
    text = re.sub(r"\bAssistant\s+B\b", "__SECOND__", text, flags=re.IGNORECASE)
    # Fix #2: consume "Model A"/"Model B" BEFORE the bare-letter regexes so a
    # judge echoing the labels cannot produce "Model <span>Model A</span>".
    text = re.sub(r"\bModel\s+A\b", "__FIRST__", text, flags=re.IGNORECASE)
    text = re.sub(r"\bModel\s+B\b", "__SECOND__", text, flags=re.IGNORECASE)
    # fix: sinirlara '-' da eklendi; "Model-A"/"A-side" gibi birlesik yazim bolunmesin
    text = re.sub(r"(?<![A-Za-z0-9_-])A(?![A-Za-z0-9_-])", "__FIRST__", text)
    text = re.sub(r"(?<![A-Za-z0-9_-])B(?![A-Za-z0-9_-])", "__SECOND__", text)

    if b_is_first:
        text = text.replace("__FIRST__", clean_b).replace("__SECOND__", clean_a)
    else:
        text = text.replace("__FIRST__", clean_a).replace("__SECOND__", clean_b)

    return text.strip()


def _fallback_judge_candidates() -> list[str]:
    """Dynamic 404-fallback chain — replaces the old hardcoded model tuple.

    Order: the resolved default seed judge first, then every catalog model by
    reasoning tier (best first), then cost profile (cheapest first), then catalog
    order — all derived from assets/judge_data.json, so the chain can never drift
    out of sync with the external catalog.
    """
    chain: list[str] = []

    def _add(model_id: str) -> None:
        resolved, _ = resolve_judge_model(model_id)
        if resolved not in chain:
            chain.append(resolved)

    judge_data = _load_judge_data()
    seed = (judge_data.get("default_seed_judge") or "").strip()
    if seed:
        _add(seed)
    # Sanitized (Phase-3): the sort key + _add index the tier/cost/model fields
    # directly — a malformed catalog entry can no longer break the 404 chain.
    for _, entry in sorted(
        enumerate(_sanitize_judge_catalog(judge_data.get("catalog", []))),
        key=lambda p: (
            -_TIER_ORDER.get(p[1]["reasoning_tier"], 2),
            _COST_ORDER.get(p[1]["cost_profile"], 2),
            p[0],
        ),
    ):
        _add(entry["model"])
    return chain


def _call_judge_with_fallback(client: OpenAI, requested_model: str, messages: list[dict]) -> tuple[Any, str, str | None]:
    """Call chat completions with deprecation routing and multi-candidate 404 fallback."""
    active_model, route_note = resolve_judge_model(requested_model)
    candidates: list[str] = [active_model]
    for cand in _fallback_judge_candidates():
        if cand not in candidates:
            candidates.append(cand)

    last_exc: Exception | None = None
    for idx, cand_model in enumerate(candidates):
        try:
            try:
                resp = client.chat.completions.create(
                    model=cand_model,
                    messages=messages,
                    response_format={"type": "json_object"},
                )
            except Exception as exc_fmt:
                # Fix #27: some models reject response_format (400) -> retry plain.
                low_fmt = str(exc_fmt).lower()
                if "400" in low_fmt or "response_format" in low_fmt or "json_object" in low_fmt:
                    # Expected, self-healing parameter fallback: DEBUG only, so a
                    # normal run stays quiet while the step stays inspectable.
                    logger.debug(
                        "Judge endpoint rejected 'response_format' for '%s'; retrying without it.",
                        cand_model,
                    )
                    resp = client.chat.completions.create(model=cand_model, messages=messages)
                else:
                    raise
            if idx > 0:
                route_note = f"`{active_model}` is deprecated/unavailable (404); automatically fell back to `{cand_model}`."
            return resp, cand_model, route_note
        except Exception as exc:
            err_low = str(exc).lower()
            if "deprecated" in err_low or "model_not_found" in err_low or "404" in err_low:
                last_exc = exc
                continue
            raise
    raise last_exc if last_exc else RuntimeError("All fallback judge models failed.")


def call_judge_model(client: OpenAI, judge_model: str, messages: list[dict]) -> tuple[Any, str, str | None]:
    """Direct single-model judge call — NO OpenAI deprecation routing / 404 fallback chain.

    Mirrors ``_call_judge_with_fallback``'s ``response_format`` -> plain-call
    degradation (some endpoints reject ``response_format`` with 400/422), but the
    requested model is NEVER swapped for another catalog model. Added for the
    2026-12-21 Anthropic task: non-OpenAI cloud providers (Claude via
    ``https://api.anthropic.com/v1``) must not run through the OpenAI deprecation
    map or the OpenAI 404 fallback chain — leaking an OpenAI model id (or key)
    into an Anthropic request is exactly what the provider isolation forbids.
    Returns ``(resp, judge_model, None)`` so callers can reuse the fallback
    path's verdict shape.
    """
    try:
        resp = client.chat.completions.create(
            model=judge_model,
            messages=messages,
            response_format={"type": "json_object"},
        )
    except Exception as exc_fmt:
        low = str(exc_fmt).lower()
        if any(t in low for t in ("400", "422", "response_format", "json_object", "unsupported", "not supported")):
            logger.debug(
                "Judge endpoint rejected 'response_format' for '%s'; retrying without it.",
                judge_model,
            )
            resp = client.chat.completions.create(model=judge_model, messages=messages)
        else:
            raise
    return resp, judge_model, None


def _coerce_score(raw: Any) -> int:
    """Judge skorlarini saglam al: sayi veya sayi-string kabul et, 1-10 araligina kirp.

    fix: '8.5' gibi string/float skorlarda int() patliyordu; 11 veya -3 gibi
    sinir disu skorlar sessizce raporaasiyordu.
    """
    try:
        val = float(str(raw).strip())
    except (TypeError, ValueError):
        raise ValueError(f"judge returned a non-numeric score: {raw!r}") from None
    if not math.isfinite(val):
        raise ValueError(f"judge returned a non-finite score: {raw!r}")
    return max(1, min(10, int(round(val))))


def _build_pair_messages(
    prompt: str,
    reference: str,
    ans_model_a: str,
    ans_model_b: str,
    seed: int,
    reason_lang: str,
) -> tuple[list[dict], bool]:
    """Blind A/B judge messagesi kurar; (messages, b_is_first) doner. Cloud + lokal judge paylasir."""
    rng = random.Random(seed)
    b_is_first = rng.choice([True, False])
    first_ans, second_ans = (ans_model_b, ans_model_a) if b_is_first else (ans_model_a, ans_model_b)

    ref_block = f"### Reference Answer:\n{reference}\n\n" if (reference or "").strip() else ""
    user_prompt = (
        f"### User Instruction:\n{prompt}\n\n"
        f"{ref_block}"
        f"### Assistant A:\n{first_ans}\n\n"
        f"### Assistant B:\n{second_ans}"
    )
    messages = [
        {"role": "system", "content": _build_judge_system_prompt(reason_lang)},
        {"role": "user", "content": user_prompt},
    ]
    return messages, b_is_first


def _verdict_from_content(content: str, b_is_first: bool, label_a: str, label_b: str) -> dict:
    """Ham judge cikisini (JSON, ``` fence'li olabilir) kanonik verdict alanlarina cevirir."""
    # fix: bazi sunucular response_format'a ragmen JSON'u ``` fence icine sarıyor
    if content.startswith("```"):
        content = re.sub(r"^```(?:json)?\s*", "", content)
        content = re.sub(r"\s*```$", "", content).strip()
    if not content:
        content = "{}"
    try:
        verdict = json.loads(content)
    except json.JSONDecodeError as exc:
        raise ValueError(f"judge response is not valid JSON ({exc}): {content[:120]!r}") from exc
    if not isinstance(verdict, dict):
        raise ValueError(f"judge response is not a JSON object: {content[:120]!r}")
    for key in ("score_a", "score_b"):
        if key not in verdict:
            raise ValueError(f"judge response is missing required key '{key}'")

    score_b = _coerce_score(verdict["score_a"] if b_is_first else verdict["score_b"])
    score_a = _coerce_score(verdict["score_b"] if b_is_first else verdict["score_a"])

    raw_winner = str(verdict.get("winner", "")).upper()
    if raw_winner == "TIE":
        winner = WINNER_TIE
    elif raw_winner in ("A", "B"):
        # Fix #3: only valid A/B labels map to a winner ("A" = first-presented;
        # b_is_first means the GGUF answer was presented first). Invalid labels
        # must never silently count as a Base win.
        winner = WINNER_GGUF if ((raw_winner == "A") == b_is_first) else WINNER_BASE
    else:
        raise ValueError(f"judge returned an invalid winner label: {verdict.get('winner')!r}")

    return {
        "score_base": score_a,
        "score_gguf": score_b,
        "winner": winner,
        "reason": _remap_judge_reason(str(verdict.get("reason", "")), b_is_first, label_a, label_b),
    }


# --- Public wrappers (2026-12-20): pages/llama.cpp judge path needs the same
# prompt-building and parsing pieces without touching OpenAI clients. ---


def build_judge_system_prompt(reason_lang: str = "tr") -> str:
    """Public alias of _build_judge_system_prompt — local (llama.cpp) judge system prompt."""
    return _build_judge_system_prompt(reason_lang)


def build_pointwise_system_prompt(reason_lang: str = "tr") -> str:
    """Public alias of _build_pointwise_system_prompt — pointwise (1-10) judge prompt.

    Used by ``core/eval_judge.py`` for ``single``-mode runs: the judge scores ONE
    answer against the prompt (+ optional reference) instead of comparing a pair.
    """
    return _build_pointwise_system_prompt(reason_lang)


def build_pair_messages(
    prompt: str,
    reference: str,
    ans_model_a: str,
    ans_model_b: str,
    seed: int,
    reason_lang: str,
) -> tuple[list[dict], bool]:
    """Public alias of _build_pair_messages — blind A/B messages + (b_is_first)."""
    return _build_pair_messages(prompt, reference, ans_model_a, ans_model_b, seed, reason_lang)


def judge_verdict_from_content(content: str, b_is_first: bool, label_a: str, label_b: str) -> dict:
    """Public alias of _verdict_from_content — parses raw judge JSON output."""
    return _verdict_from_content(content, b_is_first, label_a, label_b)


def evaluate_single_pair(
    client: OpenAI,
    judge_model: str,
    prompt: str,
    reference: str,
    ans_model_a: str,
    ans_model_b: str,
    seed: int = 42,
    label_a: str = "Model A",
    label_b: str = "Model B",
    reason_lang: str = "tr",
) -> dict:
    """Blindly score Model A vs. Model B on a single prompt with automatic deprecated-model routing."""
    messages, b_is_first = _build_pair_messages(
        prompt, reference, ans_model_a, ans_model_b, seed, reason_lang
    )

    resp, active_model, route_note = _call_judge_with_fallback(client, judge_model, messages)
    usage = getattr(resp, "usage", None)
    prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
    completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
    total_tokens = int(getattr(usage, "total_tokens", 0) or (prompt_tokens + completion_tokens))

    content = (resp.choices[0].message.content or "").strip()
    parsed = _verdict_from_content(content, b_is_first, label_a, label_b)

    return {
        "judge_model": active_model,
        "judge_kind": "cloud",
        "route_note": route_note or "",
        **parsed,
        "judge_prompt_tokens": prompt_tokens,
        "judge_completion_tokens": completion_tokens,
        "judge_total_tokens": total_tokens,
    }


def evaluate_single_pair_anthropic(
    api_key: str,
    judge_model: str,
    prompt: str,
    reference: str,
    ans_model_a: str,
    ans_model_b: str,
    seed: int = 42,
    label_a: str = "Model A",
    label_b: str = "Model B",
    reason_lang: str = "tr",
    timeout: float = 120.0,
) -> dict:
    """Blind A/B scoring with **Claude as judge** via Anthropic's OpenAI-compatible endpoint.

    Added 2026-12-21 (Anthropic task). Same prompt + JSON verdict contract as
    :func:`evaluate_single_pair`, but:

    * the client targets ``ANTHROPIC_BASE_URL`` (``https://api.anthropic.com/v1``)
      with the ``api_key`` argument — falling back to ``ANTHROPIC_API_KEY`` from
      the environment (loaded from ``.env``) — and ONLY that credential; the
      OpenAI key is never sent to Anthropic (provider isolation);
    * the OpenAI deprecation routing / 404 fallback chain is skipped
      (:func:`call_judge_model`): a Claude model id is never rewritten into an
      OpenAI model, and an OpenAI fallback candidate is never fired at the
      Anthropic endpoint.

    The verdict keeps ``judge_kind='cloud'`` (history badges keep working) and
    adds ``judge_base_url`` so the Anthropic route stays visible in saved
    sessions / judge-run records.
    """
    from core.runner import ANTHROPIC_BASE_URL  # lazy: core.runner pulls torch

    key = (api_key or "").strip() or (os.getenv("ANTHROPIC_API_KEY", "") or "").strip()
    if not key:
        raise ValueError("Anthropic judge requires an API key (ANTHROPIC_API_KEY).")
    model = (judge_model or "").strip()
    if not model:
        raise ValueError("Anthropic judge requires a Claude model id.")

    _use_openai()  # lazy openai (cold-start pass 2); test-patchable module global
    client = OpenAI(base_url=ANTHROPIC_BASE_URL, api_key=key, timeout=timeout, max_retries=1)
    messages, b_is_first = _build_pair_messages(
        prompt, reference, ans_model_a, ans_model_b, seed, reason_lang
    )
    resp, active_model, route_note = call_judge_model(client, model, messages)
    usage = getattr(resp, "usage", None)
    prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
    completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
    total_tokens = int(getattr(usage, "total_tokens", 0) or (prompt_tokens + completion_tokens))

    content = (resp.choices[0].message.content or "").strip()
    parsed = _verdict_from_content(content, b_is_first, label_a, label_b)

    return {
        "judge_model": active_model,
        "judge_kind": "cloud",
        "judge_base_url": ANTHROPIC_BASE_URL,
        "route_note": route_note or "",
        **parsed,
        "judge_prompt_tokens": prompt_tokens,
        "judge_completion_tokens": completion_tokens,
        "judge_total_tokens": total_tokens,
    }


def evaluate_single_pair_local(
    base_url: str,
    local_model: str,
    prompt: str,
    reference: str,
    ans_model_a: str,
    ans_model_b: str,
    seed: int = 42,
    label_a: str = "Model A",
    label_b: str = "Model B",
    reason_lang: str = "tr",
    timeout: float = 600.0,
    api_key: str = "",
) -> dict:
    """Score A vs B with a LOCAL OpenAI-compatible endpoint (Ollama / LM Studio / llama.cpp / vLLM).

    Ayni kör A/B prompt'u ve JSON verdict sozlesmesi; deprecation routing veya
    bulut fallback'i UYGULANMAZ (model yerel). Sonuc sozlugune judge_kind='local'
    ve judge_base_url eklenir — History karti bulut/lokal judge'i ayirir.

    ``api_key`` (2026-12-21 .env-key task): the caller-resolved credential for the
    endpoint — the UI layers resolve it via ``core.runner.resolve_local_api_key``
    (sidebar Custom API Key → .env family var: UNSLOTH_API_KEY/UNSLOTH_TOKEN,
    OLLAMA_API_KEY, LM_STUDIO_API_KEY → "not-needed") and forward it here, so an
    Unsloth Studio with a real key (and **Keyless API access** OFF) judges fine.
    Empty keeps the historical keyless "local" sentinel.
    """
    clean_url = (base_url or "").strip().rstrip("/")
    if not clean_url:
        raise ValueError("Local judge Base URL is empty.")
    if not clean_url.endswith("/v1"):
        clean_url = f"{clean_url}/v1"

    messages, b_is_first = _build_pair_messages(
        prompt, reference, ans_model_a, ans_model_b, seed, reason_lang
    )
    _use_openai()  # lazy openai (cold-start pass 2); test-patchable module global
    client = OpenAI(
        base_url=clean_url,
        api_key=(api_key or "").strip() or "local",
        timeout=timeout,
        max_retries=0,
    )
    try:
        resp = client.chat.completions.create(
            model=local_model,
            messages=messages,
            response_format={"type": "json_object"},
        )
    except Exception as exc:
        # Cogu lokal sunucu response_format'i reddeder (400/422/'unsupported') -> duz deneme
        low = str(exc).lower()
        if any(t in low for t in ("400", "422", "response_format", "json", "unsupported", "not supported")):
            logger.debug(
                "Local judge endpoint rejected 'response_format' for '%s'; retrying without it.",
                local_model,
            )
            resp = client.chat.completions.create(model=local_model, messages=messages)
        else:
            raise

    usage = getattr(resp, "usage", None)
    prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
    completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
    total_tokens = int(getattr(usage, "total_tokens", 0) or (prompt_tokens + completion_tokens))

    content = (resp.choices[0].message.content or "").strip()
    parsed = _verdict_from_content(content, b_is_first, label_a, label_b)

    return {
        "judge_model": local_model,
        "judge_kind": "local",
        "judge_base_url": clean_url,
        "route_note": "",
        **parsed,
        "judge_prompt_tokens": prompt_tokens,
        "judge_completion_tokens": completion_tokens,
        "judge_total_tokens": total_tokens,
    }



def evaluate_batch_with_judge(
    suite: list[dict],
    base_map: dict[str, dict],
    gguf_map: dict[str, dict],
    judge_model: str | None = None,
    api_key: str | None = None,
    seed: int = 42,
    progress_cb: Callable[[int, int, str], None] | None = None,
    results_path: str | None = None,
    label_a: str = "Model A",
    label_b: str = "Model B",
    should_stop: Callable[[], bool] | None = None,
    reason_lang: str = "tr",
) -> list[dict]:
    """Evaluate the entire test suite with the LLM judge and track token usage per item."""
    key = (api_key or os.getenv("OPENAI_API_KEY", "")).strip()
    if not key:
        raise ValueError("OPENAI_API_KEY is not set.")

    judge_model = (judge_model or get_default_judge_model()).strip()
    if not judge_model:
        raise ValueError(f"No judge model configured — check 'default_seed_judge' in {JUDGE_DATA_FILE}.")

    # fix: timeout=120 + max_retries=1 — asili kalan API cagrisu UI'i varsayilan 600sn
    # boyunca (x2 retry) kilitlemesin
    _use_openai()  # lazy openai (cold-start pass 2); test-patchable module global
    client = OpenAI(api_key=key, timeout=120.0, max_retries=1)
    results: list[dict] = []
    total = len(suite)
    out_fh = open(results_path, "w", encoding="utf-8") if results_path else None

    try:
        for idx, item in enumerate(suite, start=1):
            if should_stop is not None and should_stop():
                break

            tid = item["id"]
            b_ans = (base_map.get(tid) or {}).get("answer", "")
            g_ans = (gguf_map.get(tid) or {}).get("answer", "")
            rule = item.get("rule")

            row: dict = {
                "id": tid,
                "test_type": item.get("test_type", "unknown"),
                "category": item.get("category", "general"),
                "score_base": None,
                "score_gguf": None,
                "winner": None,
                "reason": "",
                "judge_prompt_tokens": 0,
                "judge_completion_tokens": 0,
                "judge_total_tokens": 0,
            }

            missing = [
                name
                for name, present in (("base_map", tid in base_map), ("gguf_map", tid in gguf_map))
                if not present
            ]
            if missing:
                row["reason"] = f"no model result for this id (missing from {', '.join(missing)})"
            else:
                try:
                    verdict = evaluate_single_pair(
                        client=client,
                        judge_model=judge_model,
                        prompt=item["prompt"],
                        reference=item.get("reference", ""),
                        ans_model_a=b_ans,
                        ans_model_b=g_ans,
                        seed=seed + idx,
                        label_a=label_a,
                        label_b=label_b,
                        reason_lang=reason_lang,
                    )
                    row.update(verdict)
                except Exception as e:
                    row["reason"] = f"judge error: {type(e).__name__}: {e}"

            row["rule_pass_base"] = check_programmatic_rule(rule, b_ans)
            row["rule_pass_gguf"] = check_programmatic_rule(rule, g_ans)

            results.append(row)
            if out_fh is not None:
                out_fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                out_fh.flush()

            if progress_cb:
                used_m = row.get("judge_model") or judge_model
                progress_cb(idx, total, f"[{used_m}] {idx}/{total} judged")
    finally:
        if out_fh is not None:
            out_fh.close()

    return results
