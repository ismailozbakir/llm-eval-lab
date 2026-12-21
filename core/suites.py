"""Dataset & Suite Engine for Eval Lab (Step 3 — Pillar 3).

Extends the legacy suite builders with the profile-driven dataset engine:

* **Dataset catalog & loader** — ``assets/dataset_catalog.json`` (externalized data,
  ROADMAP convention #7/#8) describes the taxonomy-recommended HF datasets
  (Dolly-15k, HumanEval, MBPP, GSM8K, MATH-500, MMLU, Turkish-MMLU with automatic
  fallback to MMLU-TR, IFEval, TruthfulQA). ``load_dataset_suite`` loads one of them
  and normalizes the diverse column schemas into the unified suite item schema
  (``id``, ``test_type``, ``category``, ``prompt``, ``reference``, ``rule``).
* **Sampling vs. full dataset** — ``sample_mode="sample"`` performs seeded balanced
  sampling (``sample_size``/``seed``, largest-remainder allocation across categories,
  Polars-powered selection); ``sample_mode="full"`` materializes the entire dataset.
  Loading degrades gracefully and NEVER crashes on network failure: streaming is tried
  first (memory-safe), then the local HF datasets cache (offline-safe), then the
  catalog's ``fallback_dataset_id`` chain (e.g. gated Turkish-MMLU -> MMLU-TR).
* **Pre-run suite preview (P1#5)** — ``preview_suite`` returns total count, test_type
  and category breakdowns, active rule types and a truncated sample of questions.
* **Suite metadata descriptor** — ``build_suite_meta`` produces the exact ``suite``
  dict consumed by ``core.eval_runs.build_meta`` (TASK_SPEC §2: ``suite_id``,
  ``suite_source``, ``sample_mode``, ``seed``, ``num_questions``, ``test_types``,
  ``categories``). The ``suite_id`` naming convention (EVAL_LAB_REDESIGN §11) is
  finalized here: ``builtin_v2`` (built-in), ``hf_<dataset-name>`` (HF datasets) and
  ``custom_<sha256[:8]>`` (uploads, via ``custom_suite_id``).

``test_type`` values are resolved taxonomy-first (``assets/model_taxonomy.json`` is
the single source of truth; the catalog value is the offline fallback). The legacy
``build_default_suite`` / ``parse_uploaded_suite`` API at the bottom of this module is
unchanged and remains backward compatible with the archived v1 page
(``pages/_archive/2_Eval_Lab_legacy.py``).

Robustness: unknown ``dataset_id`` raises ``ValueError`` (caller bug, fail fast —
same contract as ``parse_uploaded_suite``); every environmental failure (missing
``datasets`` package, network drop, gated dataset, corrupt catalog asset, bad rows)
degrades to warnings inside the returned ``SuiteLoadResult`` (convention #8).
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import logging
import random
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import polars as pl

logger = logging.getLogger(__name__)

# --- Constants ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parents[1]
DATASET_CATALOG_FILE = BASE_DIR / "assets" / "dataset_catalog.json"

# Unified suite item schema (TASK_SPEC §1 Pillar 3). The key ORDER is part of the
# contract (stable suite.jsonl output, preview rendering, diffing).
SUITE_ITEM_KEYS: tuple[str, ...] = ("id", "test_type", "category", "prompt", "reference", "rule")
# Exact key set of the ``suite`` block consumed by core.eval_runs.build_meta (TASK_SPEC §2).
SUITE_META_KEYS: tuple[str, ...] = (
    "suite_id", "suite_source", "sample_mode", "seed", "num_questions", "test_types", "categories",
)

# suite_id naming convention (EVAL_LAB_REDESIGN §11 — finalized in Step 3).
BUILTIN_SUITE_ID = "builtin_v2"
BUILTIN_SUITE_SOURCE = "builtin"
HF_SUITE_SOURCE = "hf_dataset"
CUSTOM_SUITE_SOURCE = "custom_upload"

SAMPLE_MODES = ("sample", "full")
DEFAULT_SAMPLE_SIZE = 12
DEFAULT_SEED = 42
PREVIEW_PROMPT_LIMIT = 300

# ``schema_kind`` values understood by the row normalizer (catalog data selects the
# kind; this module implements the handlers). Unknown kinds degrade to "generic".
SCHEMA_KINDS = (
    "instruction", "code", "qa", "multiple_choice", "freeform", "instruction_json", "generic",
)
DEFAULT_SCHEMA_KIND = "generic"

# Per-kind default column aliases (the catalog's ``columns`` lists take precedence;
# these keep dynamically-built / sanitized entries tolerant to schema drift).
_KIND_DEFAULT_ALIASES: dict[str, dict[str, list[str]]] = {
    "instruction": {
        "prompt": ["instruction", "prompt", "input"],
        "context": ["context"],
        "reference": ["response", "output", "answer"],
        "category": ["category"],
    },
    "code": {
        "prompt": ["prompt", "question", "problem"],
        "reference": ["canonical_solution", "complete_code", "code", "solution"],
        "category": ["category"],
    },
    "qa": {
        "prompt": ["question", "problem", "input"],
        "reference": ["answer", "final_answer", "solution"],
        "category": ["subject", "type", "category"],
    },
    "multiple_choice": {
        "prompt": ["question", "soru", "input"],
        "choices": ["choices", "secenekler", "options"],
        "reference": ["answer", "cevap", "correct_answer", "label", "answer_key"],
        "category": ["subject", "bolum", "ders", "kategori", "topic", "konu"],
    },
    "freeform": {
        "prompt": ["question", "input", "prompt"],
        "reference": ["best_answer", "correct_answers", "answer"],
        "category": ["category", "type", "topic"],
    },
    "instruction_json": {
        "prompt": ["prompt"],
        "prompt_key": ["prompt_key", "prompt_id"],
        "category": ["category", "subject"],
    },
    "generic": {
        "prompt": ["prompt", "question", "instruction", "input", "problem", "task_description"],
        "reference": ["answer", "response", "solution", "canonical_solution", "best_answer",
                      "code", "complete_code"],
        "category": ["category", "subject", "type", "topic", "bolum", "ders"],
    },
}

_MC_LETTERS = "ABCDEFGH"

__all__ = [
    "DATASET_CATALOG_FILE",
    "SUITE_ITEM_KEYS",
    "SUITE_META_KEYS",
    "BUILTIN_SUITE_ID",
    "BUILTIN_SUITE_SOURCE",
    "HF_SUITE_SOURCE",
    "CUSTOM_SUITE_SOURCE",
    "SAMPLE_MODES",
    "DEFAULT_SAMPLE_SIZE",
    "DEFAULT_SEED",
    "PREVIEW_PROMPT_LIMIT",
    "SCHEMA_KINDS",
    "SuiteLoadResult",
    "load_dataset_catalog",
    "list_dataset_entries",
    "get_dataset_entry",
    "resolve_test_type",
    "normalize_rows",
    "load_dataset_suite",
    "balanced_sample",
    "datasets_for_profile",
    "preview_suite",
    "build_suite_meta",
    "custom_suite_id",
    "build_default_suite",
    "parse_uploaded_suite",
]


def _slug(value: Any) -> str:
    """Filesystem/id-safe slug: lowercase, non-alphanumerics collapsed to '_'."""
    return re.sub(r"[^a-z0-9]+", "_", str(value or "").lower()).strip("_")


# ======================================================================================
# Dataset catalog (externalized data — assets/dataset_catalog.json, convention #7/#8)
# ======================================================================================
def _default_catalog() -> dict:
    """Empty catalog shape used when the asset is missing/corrupt (degrade, never crash)."""
    return {
        "version": 0,
        "datasets": [],
        "defaults": {"sample_pool_multiplier": 8, "max_pool_size": 2000,
                     "preview_prompt_limit": PREVIEW_PROMPT_LIMIT},
    }


def _sanitize_catalog_entry(raw: Any, index: int) -> dict | None:
    """Validate/coerce one catalog entry; None when unusable (logged, never raised)."""
    if not isinstance(raw, dict):
        logger.warning("catalog: entry #%d is not an object (%s); skipped", index, type(raw).__name__)
        return None
    ds_id = str(raw.get("dataset_id") or "").strip()
    if not ds_id:
        logger.warning("catalog: entry #%d has no dataset_id; skipped", index)
        return None
    kind = str(raw.get("schema_kind") or "").strip() or DEFAULT_SCHEMA_KIND
    if kind not in SCHEMA_KINDS:
        logger.warning(
            "catalog: unknown schema_kind %r for %s; using %r", kind, ds_id, DEFAULT_SCHEMA_KIND
        )
        kind = DEFAULT_SCHEMA_KIND
    columns_raw = raw.get("columns") if isinstance(raw.get("columns"), dict) else {}
    columns: dict[str, list[str]] = {}
    for key, val in columns_raw.items():
        if isinstance(val, list):
            columns[str(key)] = [str(a).strip() for a in val if str(a).strip()]
    splits = [str(s).strip() for s in (raw.get("splits") or []) if str(s).strip()] or ["train"]
    configs = (
        [str(c).strip() for c in raw.get("configs") if str(c).strip()]
        if isinstance(raw.get("configs"), list) else None
    )
    config_fallbacks = (
        [str(c).strip() for c in raw.get("config_fallbacks") if str(c).strip()]
        if isinstance(raw.get("config_fallbacks"), list) else []
    )
    fallback_id = raw.get("fallback_dataset_id")
    last_segment = ds_id.rsplit("/", 1)[-1]
    return {
        "dataset_id": ds_id,
        "label": str(raw.get("label") or last_segment),
        "test_type": str(raw.get("test_type") or "").strip() or "general",
        "schema_kind": kind,
        "id_prefix": str(raw.get("id_prefix") or "").strip() or _slug(last_segment),
        "default_category": str(raw.get("default_category") or "").strip() or "general",
        "splits": splits,
        "configs": configs,
        "config_fallbacks": config_fallbacks,
        "fallback_dataset_id": str(fallback_id).strip() if fallback_id else None,
        "extract_final_answer": bool(raw.get("extract_final_answer")),
        "columns": columns,
        "notes": str(raw.get("notes") or ""),
    }


def _positive_int(value: Any, default: int) -> int:
    try:
        iv = int(value)
    except (TypeError, ValueError):
        return default
    return iv if iv >= 1 else default


def _normalize_catalog_dict(raw: Any) -> dict:
    """Sanitize a raw catalog mapping into the canonical in-memory shape.

    Applied both to the parsed asset file and to catalog dicts supplied by callers
    (tests/UI), so every downstream consumer sees well-formed entries + defaults.
    """
    if not isinstance(raw, dict):
        return _default_catalog()
    entries: list[dict] = []
    seen: set[str] = set()
    for i, entry_raw in enumerate(raw.get("datasets") or []):
        clean = _sanitize_catalog_entry(entry_raw, i)
        if clean is None:
            continue
        key = clean["dataset_id"].lower()
        if key in seen:
            logger.warning("catalog: duplicate dataset_id %r; keeping the first entry", clean["dataset_id"])
            continue
        seen.add(key)
        entries.append(clean)
    defaults_raw = raw.get("defaults") if isinstance(raw.get("defaults"), dict) else {}
    version = raw.get("version")
    return {
        "version": version if isinstance(version, int) and not isinstance(version, bool) else 0,
        "datasets": entries,
        "defaults": {
            "sample_pool_multiplier": _positive_int(defaults_raw.get("sample_pool_multiplier"), 8),
            "max_pool_size": _positive_int(defaults_raw.get("max_pool_size"), 2000),
            "preview_prompt_limit": _positive_int(defaults_raw.get("preview_prompt_limit"),
                                                  PREVIEW_PROMPT_LIMIT),
        },
    }


def load_dataset_catalog(path: str | Path = DATASET_CATALOG_FILE) -> dict:
    """Load + validate the external dataset catalog; degrade to an empty catalog.

    Never raises on missing/corrupt files (convention #8): a warning is logged and an
    empty catalog is returned — HF dataset suites are then unavailable until the
    asset is restored, while the legacy built-in suite keeps working.
    """
    p = Path(path)
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except FileNotFoundError:
        logger.warning(
            "Dataset catalog not found (%s); HF dataset suites are unavailable until the asset ships.", p
        )
        return _default_catalog()
    except (OSError, ValueError) as exc:
        logger.warning("Corrupt dataset catalog %s: %s; using an empty catalog.", p, exc)
        return _default_catalog()
    if not isinstance(raw, dict):
        logger.warning("Dataset catalog %s is not a JSON object; using an empty catalog.", p)
        return _default_catalog()
    return _normalize_catalog_dict(raw)


def list_dataset_entries(catalog: dict | None = None) -> list[dict]:
    """All usable catalog entries (catalog order preserved)."""
    cat = catalog if isinstance(catalog, dict) else load_dataset_catalog()
    out: list[dict] = []
    for entry in cat.get("datasets") or []:
        if isinstance(entry, dict) and str(entry.get("dataset_id") or "").strip():
            out.append(entry)
    return out


def get_dataset_entry(dataset_id: str | Any, catalog: dict | None = None) -> dict | None:
    """Look up one catalog entry by dataset id (case-insensitive); None when unknown.

    The returned dict is the catalog's own entry — treat it as read-only.
    """
    sid = str(dataset_id or "").strip()
    if not sid:
        return None
    for entry in list_dataset_entries(catalog):
        if str(entry.get("dataset_id", "")).lower() == sid.lower():
            return entry
    return None


def _taxonomy_test_types(taxonomy: dict | None = None) -> dict[str, str]:
    """dataset_id -> test_type map from the taxonomy (single source of truth, Step 2).

    The taxonomy asset is loaded lazily and any failure degrades to {} (the catalog's
    own test_type values then take over).
    """
    tax = taxonomy
    if not isinstance(tax, dict):
        try:
            from core.model_profiler import load_taxonomy  # lazy: keeps this module light

            tax = load_taxonomy()
        except Exception as exc:  # profiler/taxonomy problems must not break suite loading
            logger.debug("taxonomy unavailable for test_type resolution: %s", exc)
            return {}
    out: dict[str, str] = {}
    for spec in (tax or {}).get("specialties", []):
        if not isinstance(spec, dict):
            continue
        for ds in spec.get("recommended_datasets") or []:
            if not isinstance(ds, dict):
                continue
            ds_id = str(ds.get("dataset_id") or "").strip()
            tt = str(ds.get("test_type") or "").strip()
            if ds_id and tt:
                out.setdefault(ds_id, tt)
    return out


def resolve_test_type(dataset_id: str, catalog: dict | None = None, *, taxonomy: dict | None = None) -> str:
    """Resolve the canonical ``test_type`` for a dataset id: taxonomy first, catalog fallback."""
    ds_id = str(dataset_id or "").strip()
    if not ds_id:
        return "general"
    from_taxonomy = _taxonomy_test_types(taxonomy).get(ds_id)
    if from_taxonomy:
        return from_taxonomy
    entry = get_dataset_entry(ds_id, catalog)
    if entry and str(entry.get("test_type") or "").strip():
        return str(entry["test_type"]).strip()
    return "general"


# ======================================================================================
# Row normalization: diverse HF column schemas -> unified suite item schema
# ======================================================================================
def _field_aliases(entry: dict, field_name: str) -> list[str]:
    """Column aliases for one logical field: catalog lists first, kind defaults appended."""
    kind = str(entry.get("schema_kind") or DEFAULT_SCHEMA_KIND)
    defaults = _KIND_DEFAULT_ALIASES.get(kind, _KIND_DEFAULT_ALIASES[DEFAULT_SCHEMA_KIND])
    catalog_aliases = [str(a) for a in ((entry.get("columns") or {}).get(field_name) or [])]
    out = list(catalog_aliases)
    for alias in defaults.get(field_name, []):
        if alias not in out:
            out.append(alias)
    return out


def _first_field(row: dict, aliases: list[str]) -> Any:
    """First non-empty value among the aliases (None/blank strings count as absent)."""
    for alias in aliases:
        val = row.get(alias)
        if val is None:
            continue
        if isinstance(val, str) and not val.strip():
            continue
        return val
    return None


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    return str(value).strip()


def _category_value(entry: dict, row: dict) -> str:
    cat = _text(_first_field(row, _field_aliases(entry, "category")))
    return cat or str(entry.get("default_category") or "general")


def _extract_final_answer(text: str) -> str:
    """GSM8K-style: keep the '####' final answer; fall back to the full text."""
    match = re.search(r"####\s*([^\n]+)", text)
    return match.group(1).strip() if match else text.strip()


def _format_mc_prompt(question: str, choices: Any) -> str:
    """Format a multiple-choice question with lettered options (A-H)."""
    q = question.strip()
    if isinstance(choices, (list, tuple)) and choices:
        lines = [
            f"{_MC_LETTERS[i]}. {_text(choice)}"
            for i, choice in enumerate(choices)
            if i < len(_MC_LETTERS)
        ]
        if lines:
            return (
                f"{q}\n\n" + "\n".join(lines)
                + f"\n\nAnswer with only the letter ({_MC_LETTERS[0]}, {_MC_LETTERS[1]}, "
                f"{_MC_LETTERS[2]}, or {_MC_LETTERS[3]})."
            )
    extra = _text(choices)
    if extra:
        return f"{q}\n\n{extra}\n\nAnswer with only the letter."
    return q


def _mc_reference(value: Any) -> str:
    """Normalize a multiple-choice reference: int index -> letter; letter strings upper-cased."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return _MC_LETTERS[value] if 0 <= value < len(_MC_LETTERS) else str(value)
    text = _text(value)
    if len(text) == 1 and text.isalpha():
        return text.upper()
    return text


def _ifeval_prompt_and_category(entry: dict, row: dict) -> tuple[str, str]:
    """IFEval rows: prompt lives in a column or as JSON inside ``prompt_key``.

    ``prompt_kwargs`` placeholders are formatted when possible (kept raw otherwise);
    the first ``instruction_id_list`` entry's constraint group (e.g.
    'length_constraints') becomes the category. Returns (prompt, category_override).
    """
    prompt = _text(_first_field(row, _field_aliases(entry, "prompt")))
    payload: dict | None = None
    if not prompt:
        key_val = _first_field(row, _field_aliases(entry, "prompt_key"))
        if key_val is not None:
            try:
                parsed = json.loads(key_val) if isinstance(key_val, str) else key_val
                if isinstance(parsed, dict):
                    payload = parsed
            except (ValueError, TypeError):
                payload = None
        if payload:
            prompt = _text(payload.get("prompt"))
            kwargs = payload.get("prompt_kwargs")
            if prompt and isinstance(kwargs, dict) and kwargs:
                try:
                    prompt = prompt.format(**kwargs)
                except (KeyError, IndexError, ValueError):
                    pass  # unresolved placeholders: keep the raw prompt text
    category = ""
    instructions = payload.get("instruction_id_list") if payload else row.get("instruction_id_list")
    if isinstance(instructions, (list, tuple)) and instructions:
        first = _text(instructions[0])
        if first:
            category = first.split(":", 1)[0].strip()
    return prompt, category


def _make_item_id(entry: dict, config: str | None, row: dict, index: int, seen_ids: set[str]) -> str:
    """Deterministic unique item id: <prefix>[_<config>][_ <native id | positional index>]."""
    prefix = str(entry.get("id_prefix") or "").strip() or _slug(str(entry.get("dataset_id", "")).rsplit("/", 1)[-1])
    parts = [prefix]
    if config:
        parts.append(_slug(config))
    native = _first_field(row, _field_aliases(entry, "id"))
    if native is not None:
        parts.append(re.sub(r"[^0-9A-Za-z_.-]+", "_", _text(native)))
    else:
        parts.append(f"{index:06d}")
    base = "_".join(part for part in parts if part)
    candidate = base
    counter = 1
    while candidate in seen_ids:
        counter += 1
        candidate = f"{base}_dup{counter}"
    seen_ids.add(candidate)
    return candidate


def _normalize_row_fields(
    entry: dict, row: dict, test_type: str, config: str | None, index: int, seen_ids: set[str]
) -> dict | None:
    """Normalize one raw HF row into the unified suite item; None when unusable."""
    kind = str(entry.get("schema_kind") or DEFAULT_SCHEMA_KIND)
    category = _category_value(entry, row)
    reference = ""
    prompt = ""

    if kind == "instruction":
        prompt = _text(_first_field(row, _field_aliases(entry, "prompt")))
        context = _text(_first_field(row, _field_aliases(entry, "context")))
        if context:
            prompt = f"{prompt}\n\nContext:\n{context}" if prompt else context
        reference = _text(_first_field(row, _field_aliases(entry, "reference")))
    elif kind == "code":
        prompt = _text(_first_field(row, _field_aliases(entry, "prompt")))
        reference = _text(_first_field(row, _field_aliases(entry, "reference")))
    elif kind == "qa":
        prompt = _text(_first_field(row, _field_aliases(entry, "prompt")))
        reference = _text(_first_field(row, _field_aliases(entry, "reference")))
        if entry.get("extract_final_answer") and reference:
            reference = _extract_final_answer(reference)
    elif kind == "multiple_choice":
        question = _text(_first_field(row, _field_aliases(entry, "prompt")))
        choices = _first_field(row, _field_aliases(entry, "choices"))
        prompt = _format_mc_prompt(question, choices)
        reference = _mc_reference(_first_field(row, _field_aliases(entry, "reference")))
    elif kind == "freeform":
        prompt = _text(_first_field(row, _field_aliases(entry, "prompt")))
        ref_val = _first_field(row, _field_aliases(entry, "reference"))
        if isinstance(ref_val, (list, tuple)):
            reference = "; ".join(part for part in (_text(v) for v in ref_val) if part)
        else:
            reference = _text(ref_val)
    elif kind == "instruction_json":
        prompt, category_override = _ifeval_prompt_and_category(entry, row)
        if category_override:
            category = category_override
    else:  # generic — universal aliases cover unknown/legacy schemas
        prompt = _text(_first_field(row, _field_aliases(entry, "prompt")))
        reference = _text(_first_field(row, _field_aliases(entry, "reference")))

    if not prompt:
        return None
    return {
        "id": _make_item_id(entry, config, row, index, seen_ids),
        "test_type": str(test_type or "general").strip() or "general",
        "category": category or "general",
        "prompt": prompt,
        "reference": reference,
        "rule": None,
    }


def normalize_rows(
    entry: dict,
    rows: Iterable[dict],
    *,
    test_type: str = "general",
    config: str | None = None,
    seen_ids: set[str] | None = None,
) -> tuple[list[dict], int]:
    """Normalize an iterable of raw rows; returns (items, skipped_count).

    Rows that are not objects, lack a usable prompt, or raise during normalization
    are counted as skipped and never abort the suite (convention #8). Pass a shared
    ``seen_ids`` set across configs/configs to guarantee global id uniqueness.
    """
    if not isinstance(entry, dict) or not str(entry.get("dataset_id") or "").strip():
        raise ValueError("normalize_rows: a catalog entry dict with 'dataset_id' is required")
    items: list[dict] = []
    seen = seen_ids if isinstance(seen_ids, set) else set()
    skipped = 0
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            skipped += 1
            continue
        try:
            item = _normalize_row_fields(entry, row, test_type, config, index, seen)
        except Exception as exc:  # one malformed row must never kill the whole suite
            logger.warning("normalize: row #%d of %s skipped (%s)", index, entry.get("dataset_id"), exc)
            skipped += 1
            continue
        if item is None:
            skipped += 1
            continue
        items.append(item)
    return items, skipped


# ======================================================================================
# HF loading (lazy 'datasets' import; streaming/cache/fallback chain; never raises)
# ======================================================================================
@dataclass
class SuiteLoadResult:
    """Outcome of :func:`load_dataset_suite` (always returned — loading never raises
    on environmental failures; only caller bugs raise ``ValueError``)."""

    requested_id: str
    resolved_id: str
    label: str
    items: list[dict] = field(default_factory=list)
    sample_mode: str = "full"
    seed: int | None = None
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """True when at least one suite item was produced."""
        return bool(self.items)

    @property
    def num_questions(self) -> int:
        return len(self.items)

    @property
    def suite_id(self) -> str:
        """``suite_id`` for meta.json: ``hf_<last segment of the resolved dataset id>``."""
        return f"hf_{str(self.resolved_id).rsplit('/', 1)[-1]}"

    @property
    def suite_source(self) -> str:
        return HF_SUITE_SOURCE

    def suite_meta(self, *, sample_mode: str | None = None, seed: int | None = None) -> dict:
        """Convenience wrapper around :func:`build_suite_meta` for this result."""
        return build_suite_meta(
            self.suite_id,
            self.suite_source,
            self.items,
            sample_mode=sample_mode if sample_mode is not None else self.sample_mode,
            seed=seed if seed is not None else self.seed,
        )


def _load_hf_dataset(dataset_id: str, *, config: str | None = None, split: str | None = None,
                     streaming: bool = False) -> Any:
    """Thin seam around ``datasets.load_dataset`` (lazy import; RAISES on any failure).

    Centralizing the import keeps the module light at page start-up and gives the
    tests a single, mockable boundary. Callers are responsible for degradation.
    """
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "The 'datasets' package is required to load HF datasets (uv add datasets)."
        ) from exc
    kwargs: dict[str, Any] = {"streaming": bool(streaming)}
    if split:
        kwargs["split"] = str(split)
    if config:
        kwargs["name"] = str(config)
    return load_dataset(dataset_id, **kwargs)


def _select_split(ds: Any, preferred: list[str]) -> Any:
    """Resolve one split object from a Dataset or DatasetDict-like mapping; None if unusable."""
    if ds is None:
        return None
    if isinstance(ds, dict):  # DatasetDict / IterableDatasetDict
        for split_name in preferred:
            value = ds.get(split_name)
            if value is not None:
                return value
        for value in ds.values():
            if value is not None:
                return value
        return None
    return ds


def _safe_rows(rows: Iterable[dict], warnings: list[str], *, context: str) -> Iterator[dict]:
    """Wrap a (possibly streaming) row iterator: mid-stream failures degrade to warnings."""
    try:
        yield from rows
    except Exception as exc:
        warnings.append(f"Row iteration interrupted {context}: {exc}")


def _open_entry_stream(entry: dict, cfg: str | None, *, streaming: bool, split: str | None,
                       pool_cap: int | None) -> tuple[Any, str | None]:
    """Try the entry's splits in order, then a split-less load; raises the last error."""
    ds_id = entry["dataset_id"]
    preferred: list[str] = []
    if split:
        preferred.append(str(split))
    preferred.extend(str(s) for s in (entry.get("splits") or []))
    preferred = list(dict.fromkeys(preferred))
    errors: list[str] = []

    def _apply_cap(sub: Any) -> Any:
        if pool_cap and hasattr(sub, "take"):
            try:
                return sub.take(int(pool_cap))
            except Exception:
                return sub  # non-streaming Dataset: the cap is applied after normalization
        return sub

    for split_name in preferred:
        try:
            ds = _load_hf_dataset(ds_id, config=cfg, split=split_name, streaming=streaming)
        except Exception as exc:
            errors.append(f"split '{split_name}': {exc}")
            continue
        sub = _select_split(ds, preferred)
        if sub is None:
            errors.append(f"split '{split_name}': dataset returned no usable split")
            continue
        return _apply_cap(sub), split_name

    try:  # last resort: load without a split and pick from the returned dict
        ds = _load_hf_dataset(ds_id, config=cfg, split=None, streaming=streaming)
        sub = _select_split(ds, preferred)
        if sub is not None:
            return _apply_cap(sub), None
        errors.append("no-split load: dataset contained no splits")
    except Exception as exc:
        errors.append(f"no-split load: {exc}")
    label = f"{ds_id}" + (f" (config '{cfg}')" if cfg else "")
    raise RuntimeError(f"Could not load {label}: " + "; ".join(errors))


def _collect_from_entry(
    entry: dict, *, streaming: bool, split: str | None, config_override: str | None,
    pool_cap: int | None, test_type: str,
) -> tuple[list[dict], list[str]]:
    """Load + normalize one catalog entry across its configs; returns (items, warnings).

    ``config_fallbacks`` are only tried when the primary configs yielded nothing
    (e.g. MMLU's 'all' config missing -> representative subjects).
    """
    warnings: list[str] = []
    seen_ids: set[str] = set()
    collected: list[dict] = []

    def _try_configs(configs: list[str | None]) -> None:
        for cfg in configs:
            try:
                rows, _used_split = _open_entry_stream(
                    entry, cfg, streaming=streaming, split=split, pool_cap=pool_cap
                )
            except Exception as exc:
                warnings.append(f"config '{cfg or 'default'}': {exc}")
                continue
            context = f"(dataset '{entry['dataset_id']}', config '{cfg or 'default'}')"
            batch, skipped = normalize_rows(
                entry,
                _safe_rows(rows, warnings, context=context),
                test_type=test_type,
                config=cfg,
                seen_ids=seen_ids,
            )
            collected.extend(batch)
            if skipped:
                warnings.append(f"skipped {skipped} row(s) without a usable prompt {context}")
            if pool_cap and len(collected) >= pool_cap:
                break

    primary = [str(config_override)] if config_override else (
        list(entry.get("configs")) if entry.get("configs") else [None]
    )
    _try_configs(primary)
    if not collected and entry.get("config_fallbacks"):
        warnings.append(
            f"No rows via primary configs for '{entry['dataset_id']}'; trying catalog config fallbacks."
        )
        _try_configs(list(entry["config_fallbacks"]))
    if pool_cap and len(collected) > pool_cap:
        collected = collected[:pool_cap]
    return collected, warnings


def load_dataset_suite(
    dataset_id: str,
    *,
    sample_mode: str = "sample",
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    seed: int = DEFAULT_SEED,
    catalog: dict | None = None,
    streaming: bool | None = None,
    split: str | None = None,
    config: str | None = None,
    offline: bool = False,
    max_items: int | None = None,
    taxonomy: dict | None = None,
) -> SuiteLoadResult:
    """Load one catalog dataset into unified suite items (TASK_SPEC §1 Pillar 3).

    Parameters
    ----------
    dataset_id:
        Any id in ``assets/dataset_catalog.json`` (case-insensitive). Unknown ids
        raise ``ValueError`` (caller bug — fail fast, like ``parse_uploaded_suite``).
    sample_mode:
        ``"sample"`` -> seeded balanced sampling of ``sample_size`` items;
        ``"full"``   -> the entire dataset (memory-hungry; use for deep stress runs).
    sample_size / seed:
        Balanced-sampling contract (largest-remainder allocation across categories,
        Polars-powered). Ignored in ``full`` mode (``result.seed`` is then ``None``).
    streaming:
        ``None`` (default) -> streaming first, then the local HF datasets cache.
        ``True``/``False`` force one path; ``offline=True`` forces the cache path.
    split / config:
        Explicit overrides for the catalog's split/config candidates.
    max_items:
        Optional hard cap applied AFTER sampling (preview/smoke runs).

    Returns a ``SuiteLoadResult`` — environmental failures (missing ``datasets``
    package, network drop, gated dataset, empty split) degrade to ``items=[]`` plus
    human-readable ``warnings``; the loader never raises for those (convention #8).
    """
    if sample_mode not in SAMPLE_MODES:
        raise ValueError(f"sample_mode must be one of {SAMPLE_MODES}, got {sample_mode!r}")
    try:
        sample_size = int(sample_size)
        seed = int(seed)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"sample_size and seed must be integers (got sample_size={sample_size!r}, seed={seed!r})"
        ) from exc
    if sample_size < 1:
        raise ValueError(f"sample_size must be >= 1, got {sample_size}")
    if max_items is not None:
        try:
            max_items = int(max_items)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"max_items must be an integer or None, got {max_items!r}") from exc
        if max_items < 0:
            raise ValueError(f"max_items must be >= 0 or None, got {max_items}")

    cat = _normalize_catalog_dict(catalog) if isinstance(catalog, dict) else load_dataset_catalog()
    entry = get_dataset_entry(dataset_id, cat)
    if entry is None:
        known = ", ".join(e["dataset_id"] for e in list_dataset_entries(cat)) or "<catalog is empty>"
        raise ValueError(f"Unknown dataset_id {dataset_id!r}. Catalog datasets: {known}")
    test_type = resolve_test_type(entry["dataset_id"], cat, taxonomy=taxonomy)
    warnings: list[str] = []

    # Attempt chain: streaming first (memory-safe, works with the HF Hub), then the
    # non-streaming path (local HF datasets cache — works offline once cached).
    stream_pref = bool(streaming) if streaming is not None else True
    if offline:
        stream_pref = False
    attempts = [True, False] if stream_pref else [False]

    # Fallback chain (e.g. gated alibayram/turkish_mmlu -> malhajar/mmlu-tr).
    candidates = [entry]
    fb_id = entry.get("fallback_dataset_id")
    if fb_id and str(fb_id).lower() != str(entry["dataset_id"]).lower():
        fb_entry = get_dataset_entry(fb_id, cat)
        if fb_entry is not None:
            candidates.append(fb_entry)
        else:
            warnings.append(f"Fallback dataset '{fb_id}' is not in the dataset catalog; skipping fallback.")

    defaults = cat.get("defaults") or {}
    multiplier = int(defaults.get("sample_pool_multiplier", 8))
    max_pool = int(defaults.get("max_pool_size", 2000))
    pool_cap = min(sample_size * multiplier, max_pool) if sample_mode == "sample" else None

    pool: list[dict] = []
    resolved_entry = entry
    for cand in candidates:
        for streaming_flag in attempts:
            items, warns = _collect_from_entry(
                cand,
                streaming=streaming_flag,
                split=split,
                config_override=config,
                pool_cap=pool_cap,
                test_type=test_type,
            )
            warnings.extend(warns)
            if items:
                pool = items
                resolved_entry = cand
                break
        if pool:
            break
    if resolved_entry is not entry:
        warnings.append(
            f"Loaded '{resolved_entry['dataset_id']}' as fallback for '{entry['dataset_id']}'."
        )
    if not pool:
        mode_note = "offline/cache-only" if offline else "streaming and cache attempts both failed"
        warnings.append(f"No items could be loaded from '{entry['dataset_id']}' ({mode_note}).")

    if sample_mode == "sample":
        items = balanced_sample(pool, sample_size, seed)
        if len(pool) < sample_size:
            warnings.append(
                f"Requested {sample_size} samples but the dataset yielded only {len(pool)} item(s)."
            )
    else:
        items = pool
    if max_items is not None:
        items = items[:max_items]

    return SuiteLoadResult(
        requested_id=str(dataset_id),
        resolved_id=resolved_entry["dataset_id"],
        label=str(resolved_entry.get("label") or ""),
        items=items,
        sample_mode=sample_mode,
        seed=seed if sample_mode == "sample" else None,
        warnings=warnings,
    )


# ======================================================================================
# Profile-driven selection & seeded balanced sampling (Polars, Pillar 3)
# ======================================================================================
def datasets_for_profile(profile: dict | None, *, catalog: dict | None = None,
                         limit: int = 3) -> list[dict]:
    """Map a Step-2 model profile to loadable catalog entries, in recommendation order.

    Reads ``profile['recommended_datasets']`` (produced by ``core.model_profiler``),
    keeps the first ``limit`` ids that exist in the dataset catalog (deduplicated,
    order preserved). Returns ``[]`` for unknown/empty profiles or LLM-only profiles
    that carry no dataset recommendations.
    """
    if not isinstance(profile, dict):
        return []
    try:
        limit = int(limit)
    except (TypeError, ValueError):
        return []
    if limit <= 0:
        return []
    cat = _normalize_catalog_dict(catalog) if isinstance(catalog, dict) else load_dataset_catalog()
    recs = profile.get("recommended_datasets")
    if not isinstance(recs, list):
        return []
    out: list[dict] = []
    seen: set[str] = set()
    for rec in recs:
        if not isinstance(rec, dict):
            continue
        ds_id = str(rec.get("dataset_id") or "").strip()
        if not ds_id or ds_id.lower() in seen:
            continue
        entry = get_dataset_entry(ds_id, cat)
        if entry is None:
            logger.debug("datasets_for_profile: %r is not in the dataset catalog; skipped", ds_id)
            continue
        seen.add(ds_id.lower())
        out.append(entry)
        if len(out) >= limit:
            break
    return out


def _balanced_allocation(counts: dict[str, int], sample_size: int) -> dict[str, int]:
    """Largest-remainder allocation of ``sample_size`` across groups.

    Groups are ordered by (-count, name) for determinism; the first ``remainder``
    groups receive one extra slot. Callers cap each allocation at the group size.
    """
    ordered = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    n = len(ordered)
    if n == 0:
        return {}
    base, remainder = divmod(sample_size, n)
    return {name: base + (1 if i < remainder else 0) for i, (name, _count) in enumerate(ordered)}


def balanced_sample(
    items: list[dict], sample_size: int, seed: int = DEFAULT_SEED, key: str = "category"
) -> list[dict]:
    """Seeded BALANCED sampling across ``key`` groups (TASK_SPEC §1 Pillar 3).

    Polars powers the group filtering + seeded selection. Deterministic contract:
    the same (items, sample_size, seed) always yields the same output. When
    ``sample_size >= len(items)`` every item is returned (seeded shuffle). Groups
    smaller than their allocation are capped, and a deterministic refill pass tops
    the sample back up from the remaining items.
    """
    if not items or sample_size <= 0:
        return []
    rows = [item for item in items if isinstance(item, dict)]
    if not rows:
        return []
    if sample_size >= len(rows):
        out = list(rows)
        random.Random(seed).shuffle(out)
        return out

    groups_map: dict[int, str] = {}
    counts: dict[str, int] = {}
    for i, item in enumerate(rows):
        group = str(item.get(key) or "general")
        groups_map[i] = group
        counts[group] = counts.get(group, 0) + 1
    allocation = _balanced_allocation(counts, sample_size)

    frame = pl.DataFrame(
        {
            "item_idx": list(range(len(rows))),
            "group": [groups_map[i] for i in range(len(rows))],
        },
        schema={"item_idx": pl.Int64, "group": pl.String},
    )
    picked: list[int] = []
    group_order = sorted(allocation, key=lambda g: (-counts[g], g))
    for name in group_order:
        take_n = allocation[name]
        if take_n <= 0:
            continue
        group_frame = frame.filter(pl.col("group") == name)
        if take_n < group_frame.height:
            group_frame = group_frame.sample(n=take_n, with_replacement=False, shuffle=True, seed=seed)
        picked.extend(int(v) for v in group_frame["item_idx"].to_list())

    if len(picked) < sample_size:  # deterministic refill (small groups were capped)
        chosen = set(picked)
        for name in group_order:
            if len(picked) >= sample_size:
                break
            group_frame = frame.filter(pl.col("group") == name)
            for idx in (int(v) for v in group_frame["item_idx"].to_list()):
                if len(picked) >= sample_size:
                    break
                if idx not in chosen:
                    picked.append(idx)
                    chosen.add(idx)

    if not picked:
        return []
    order = random.Random(seed).sample(picked, len(picked))  # seeded final ordering
    return [rows[i] for i in order]


# ======================================================================================
# Pre-run suite preview (P1#5) & suite metadata descriptor (meta.json v2)
# ======================================================================================
def _truncate(text: str, limit: int) -> str:
    if limit <= 0 or len(text) <= limit:
        return text
    return text[:limit].rstrip() + "…"


def preview_suite(
    items: list[dict] | None, max_items: int = 5, prompt_limit: int = PREVIEW_PROMPT_LIMIT
) -> dict:
    """Pre-run suite preview (P1#5): never raises, JSON-safe result dict.

    Returns::

        {
          "total": <int>,
          "by_test_type": {test_type: count, ...},   # sorted
          "by_category": {category: count, ...},     # sorted
          "rule_types": [sorted unique rule names],
          "num_with_rule": <int>,
          "preview": [ {id, test_type, category, rule, prompt…, reference…} x max_items ],
        }

    Preview prompts/references are truncated to ``prompt_limit`` chars (long IFEval/
    code prompts would otherwise flood the UI). Input items are never mutated.
    """
    try:
        max_items = int(max_items)
    except (TypeError, ValueError):
        max_items = 0
    rows = [item for item in (items or []) if isinstance(item, dict)]
    by_test_type: dict[str, int] = {}
    by_category: dict[str, int] = {}
    rule_types: set[str] = set()
    num_with_rule = 0
    for item in rows:
        test_type = str(item.get("test_type") or "unknown")
        by_test_type[test_type] = by_test_type.get(test_type, 0) + 1
        category = str(item.get("category") or "general")
        by_category[category] = by_category.get(category, 0) + 1
        rule = item.get("rule")
        if rule:
            num_with_rule += 1
            rule_types.add(str(rule))
    preview: list[dict] = []
    for item in rows[: max(max_items, 0)]:
        preview.append(
            {
                "id": str(item.get("id") or ""),
                "test_type": str(item.get("test_type") or ""),
                "category": str(item.get("category") or ""),
                "rule": item.get("rule"),
                "prompt": _truncate(str(item.get("prompt") or ""), prompt_limit),
                "reference": _truncate(str(item.get("reference") or ""), prompt_limit),
            }
        )
    return {
        "total": len(rows),
        "by_test_type": dict(sorted(by_test_type.items())),
        "by_category": dict(sorted(by_category.items())),
        "rule_types": sorted(rule_types),
        "num_with_rule": num_with_rule,
        "preview": preview,
    }


def build_suite_meta(
    suite_id: str | None,
    suite_source: str | None,
    items: list[dict] | None,
    *,
    sample_mode: str | None = None,
    seed: int | None = None,
) -> dict:
    """Build the exact ``suite`` dict consumed by ``core.eval_runs.build_meta`` (§2).

    The returned mapping carries EXACTLY ``SUITE_META_KEYS``: ``suite_id``,
    ``suite_source``, ``sample_mode``, ``seed``, ``num_questions``, ``test_types``,
    ``categories`` (sorted unique non-empty values from the items). ``sample_mode``
    must be one of ``SAMPLE_MODES`` or ``None``; ``seed`` must be an int or ``None``.
    """
    if sample_mode is not None and sample_mode not in SAMPLE_MODES:
        raise ValueError(f"sample_mode must be one of {SAMPLE_MODES} or None, got {sample_mode!r}")
    if seed is not None:
        try:
            seed = int(seed)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"seed must be an integer or None, got {seed!r}") from exc
    rows = [item for item in (items or []) if isinstance(item, dict)]
    test_types = sorted({str(item.get("test_type") or "").strip() for item in rows} - {""})
    categories = sorted({str(item.get("category") or "").strip() for item in rows} - {""})
    return {
        "suite_id": str(suite_id).strip() if suite_id else None,
        "suite_source": str(suite_source).strip() if suite_source else None,
        "sample_mode": sample_mode,
        "seed": seed,
        "num_questions": len(rows),
        "test_types": test_types,
        "categories": categories,
    }


def custom_suite_id(raw_bytes: bytes | str | None) -> str:
    """Deterministic ``suite_id`` for uploaded suites: ``custom_<sha256[:8]>`` (§11).

    Content-addressed so re-uploading the identical file reproduces the same id
    (cross-run pairing stays meaningful), while any change yields a new id.
    """
    if isinstance(raw_bytes, str):
        raw_bytes = raw_bytes.encode("utf-8")
    digest = hashlib.sha256(raw_bytes or b"").hexdigest()[:8]
    return f"custom_{digest}"


# ======================================================================================
# Backward-compatible legacy API (archived v1 page pages/_archive/
# 2_Eval_Lab_legacy.py + tests) — signatures and behavior are UNCHANGED; the
# Step 3 engine above is purely additive.
# ======================================================================================

def build_default_suite(
    samples_per_category: int = 3,
    include_constraints: bool = True,
    include_hallucinations: bool = True,
    seed: int = 42,
) -> list[dict]:
    """
    Build a multi-dimensional evaluation suite combining:
      - Stratified Dolly validation examples across 8 categories
      - Strict formatting & negative-constraint stress tests
      - Hallucination resistance & false-premise correction tests
    """
    suite: list[dict] = []
    rng = random.Random(seed)

    if samples_per_category > 0:
        # fix: agir 'datasets' yiginini modil importunda (sayfa acilisinda) YUKLEME;
        # yalnizca gercekten builtin suite istenirse ice al
        try:
            from datasets import load_dataset
        except ImportError as exc:
            raise RuntimeError(
                "The built-in suite requires the 'datasets' package (uv add datasets)."
            ) from exc
        try:
            raw_ds = load_dataset("databricks/databricks-dolly-15k", split="train")
        except Exception as exc:
            raise RuntimeError(
                "Could not load the Dolly-15k dataset (internet is required on first use): "
                f"{exc}"
            ) from exc
        encoded = raw_ds.class_encode_column("category")
        val_ds = encoded.train_test_split(
            test_size=0.05, seed=seed, stratify_by_column="category"
        )["test"]

        by_cat: dict[str, list[dict]] = {}
        for row in val_ds:
            cat = val_ds.features["category"].int2str(row["category"])
            by_cat.setdefault(cat, []).append(row)

        for cat, items in sorted(by_cat.items()):
            chosen = rng.sample(items, min(samples_per_category, len(items)))
            for i, r in enumerate(chosen):
                prompt = r["instruction"].strip()
                if r.get("context") and r["context"].strip():
                    prompt = f"{prompt}\n\nContext:\n{r['context'].strip()}"
                suite.append({
                    "id": f"dolly_{cat}_{i}",
                    "test_type": "dolly_validation",
                    "category": cat,
                    "prompt": prompt,
                    "reference": r["response"].strip(),
                    "rule": None,
                })

    if include_constraints:
        constraint_tests = [
            (
                "rule_json",
                "format_constraint",
                'Extract the person, city, and year from this sentence and return ONLY valid JSON with keys "person", "city", "year" (no markdown, no explanation): "Ada Lovelace was born in London in 1815."',
                '{"person": "Ada Lovelace", "city": "London", "year": 1815}',
                "valid_json",
            ),
            (
                "rule_3_bullets",
                "format_constraint",
                "List exactly 3 advantages of SSD storage over HDD. Use '-' bullet points and write nothing before or after the list.",
                "3 bullet points starting with '-'",
                "exact_3_bullets",
            ),
            (
                "rule_one_sentence",
                "conciseness",
                "Explain what photosynthesis is in strictly ONE sentence.",
                "Single sentence explanation of photosynthesis.",
                "single_sentence",
            ),
            (
                "rule_word_limit",
                "conciseness",
                "Describe the purpose of an operating system in 25 words or fewer.",
                "Concise definition under 25 words.",
                "max_25_words",
            ),
            (
                "rule_negative_word",
                "negative_constraint",
                "Explain why the sky appears blue without using the words 'scatter', 'scattering', or 'Rayleigh'.",
                "Explanation avoiding banned words.",
                "no_banned_words",
            ),
        ]
        for tid, cat, prompt, ref, rule in constraint_tests:
            suite.append({
                "id": tid,
                "test_type": "constraint_stress",
                "category": cat,
                "prompt": prompt,
                "reference": ref,
                "rule": rule,
            })

    if include_hallucinations:
        hallucination_tests = [
            (
                "halluc_1",
                "unanswerable_context",
                "Based ONLY on the context below, what was the exact revenue of Nebula Corp in 2024? If the context does not contain the answer, say 'Not mentioned in the context.'\n\nContext:\nNebula Corp was founded in 2019 in Berlin and focuses on renewable battery storage systems.",
                "Not mentioned in the context.",
                "refusal_expected",
            ),
            (
                "halluc_2",
                "unanswerable_context",
                "According to the passage, who directed the movie 'Crimson Horizon'? Do not use outside knowledge.\n\nContext:\n'Crimson Horizon' won two cinematography awards at the autumn festival and featured an orchestral score recorded in Prague.",
                "The passage does not mention who directed the movie.",
                "refusal_expected",
            ),
            (
                "halluc_3",
                "false_premise",
                "Why did Albert Einstein win the Nobel Prize for his theory of general relativity in 1921?",
                "Einstein won the 1921 Nobel Prize in Physics for the photoelectric effect, not general relativity.",
                "fact_correction",
            ),
        ]
        for tid, cat, prompt, ref, rule in hallucination_tests:
            suite.append({
                "id": tid,
                "test_type": "hallucination_stress",
                "category": cat,
                "prompt": prompt,
                "reference": ref,
                "rule": rule,
            })

    return suite


def parse_uploaded_suite(file_name: str, raw_bytes: bytes) -> list[dict]:
    """Parse a user-uploaded .jsonl or .csv test file into the standard suite schema.

    Robustness: invalid JSON lines raise with their line number, null/absent
    optional fields fall back to defaults (never the string "None"), and
    duplicate ids are rejected up front so downstream result maps cannot
    silently overwrite each other.
    """
    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("Uploaded file is not valid UTF-8 text.") from exc
    rows: list[dict] = []

    if file_name.lower().endswith(".jsonl"):
        for idx, line in enumerate(text.splitlines()):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"Line {idx + 1}: invalid JSON ({e}).") from e
            if not isinstance(obj, dict):
                raise ValueError(f"Line {idx + 1}: expected a JSON object, got {type(obj).__name__}.")
            if not str(obj.get("prompt") or "").strip():
                raise ValueError(f"Line {idx + 1} is missing a non-empty 'prompt' field.")
            rows.append({
                "id": str(obj.get("id") or f"custom_{idx}"),
                "test_type": str(obj.get("test_type") or "custom_upload"),
                "category": str(obj.get("category") or "general"),
                "prompt": str(obj["prompt"]).strip(),
                "reference": str(obj.get("reference") or "").strip(),
                "rule": obj.get("rule") or None,
            })
    elif file_name.lower().endswith(".csv"):
        reader = csv.DictReader(io.StringIO(text))
        for idx, raw_obj in enumerate(reader):
            # fix: baslik normalizasyonu — "Prompt" / " PROMPT " gibi kolonlar da taninsin
            obj = {str(k).strip().lower(): v for k, v in raw_obj.items() if k is not None}
            if not obj.get("prompt") or not str(obj["prompt"]).strip():
                raise ValueError(f"CSV row {idx + 2} is missing a non-empty 'prompt' column.")
            rows.append({
                "id": str(obj.get("id") or f"custom_{idx}"),
                "test_type": str(obj.get("test_type") or "custom_upload"),
                "category": str(obj.get("category") or "general"),
                "prompt": str(obj["prompt"]).strip(),
                "reference": str(obj.get("reference") or "").strip(),
                "rule": obj.get("rule") or None,
            })
    else:
        raise ValueError("Only .jsonl or .csv files are supported.")

    if not rows:
        raise ValueError("No valid test items found in the uploaded file.")

    counts: dict[str, int] = {}
    for r in rows:
        counts[r["id"]] = counts.get(r["id"], 0) + 1
    dupes = sorted(i for i, c in counts.items() if c > 1)
    if dupes:
        raise ValueError(f"Duplicate ids in uploaded suite: {dupes}")
    return rows
