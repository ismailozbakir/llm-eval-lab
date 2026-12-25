"""Unified chat-capable model filter (all three model sources).

One classifier decides whether a model can generate chat text, so the UI can
hide the non-chat models it discovers — **without ever hiding a multimodal
chat/VLM model** (Qwen-VL, LLaVA, Gemma-3, InternVL, MiniCPM-V, Pixtral … all
DO generate text and stay visible). Sources, in the order the app discovers
them:

1. **OpenAI-Compatible API** (Unsloth Studio / Ollama / LM Studio / vLLM /
   Cloud): ``/v1/models`` ids — name-pattern classification only.
2. **Hugging Face ID / Path** (typed repo id, local HF cache, local folder):
   ``config.json`` (``architectures`` / ``model_type`` / ``pipeline_tag``,
   resolved OFFLINE from the local cache snapshot first) + repo-id name
   patterns. Optional ``hf_metadata`` (Hub API ``pipeline_tag``/``tags``) may
   be forwarded by callers that already fetched it.
3. **Local GGUF** (``models/``, HF cache, LM Studio, Ollama blobs): filename
   patterns (aux sidecars like ``mmproj``) + the GGUF header
   ``general.architecture`` (read via ``core.runner._read_gguf_metadata`` —
   lazy-imported because that module pulls torch; header read is <1 ms).

Decision policy (conservative, **default = keep**): a model is hidden ONLY on
positive non-chat evidence — an auxiliary sidecar filename, a non-chat
architecture / model_type / pipeline_tag, or a non-chat name pattern
(embedding / reranker / audio / diffusion / vision / OCR / reward). Unknown
models are always kept, so the filter can never silently eat a new chat model.
Keep-families (``keep_name_patterns``) are checked BEFORE name patterns so a
VLM family marker wins over an over-eager pattern.

Robustness (conventions #8/#10): every rule list is externalized data in
``assets/chat_model_filter.json`` — never hardcode patterns in .py; a
missing/corrupt asset degrades to a minimal emergency fallback (warning log,
filter keeps working); the loader is mtime-memoized like ``core.judge``.
This module is UI-agnostic and import-light: no streamlit/torch/polars at
module level (``core.runner`` is lazy-imported inside the GGUF helper only).
"""
from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parents[1]
FILTER_FILE = BASE_DIR / "assets" / "chat_model_filter.json"

__all__ = [
    "FILTER_FILE",
    "FilterVerdict",
    "load_filter_config",
    "chat_only_enabled",
    "classify_api_model",
    "classify_gguf",
    "classify_hf_config",
    "classify_hf_repo",
    "filter_api_models",
    "filter_gguf_paths",
    "filter_hf_gguf_files",
    "filter_local_entries",
    "get_filter_ui_labels",
    "format_filter_caption",
    "format_count_caption",
    "format_all_hidden_note",
    "format_non_chat_typed_note",
]

# Emergency fallback rules: ONLY used when assets/chat_model_filter.json is
# missing or corrupt (convention #10: degrade, never crash). Deliberately
# minimal — the full rule set lives in externalized data (convention #8),
# mirroring core/model_profiler._FALLBACK_TAXONOMY.
_FALLBACK_FILTER: dict[str, Any] = {
    "version": 0,
    "keep_name_patterns": [
        {"pattern": "llava", "mode": "substring"},
        {"pattern": "internvl", "mode": "substring"},
        {"pattern": "gemma-3", "mode": "substring"},
    ],
    "non_chat_name_patterns": [
        {"pattern": "text-embedding", "mode": "substring", "category": "embedding"},
        {"pattern": "embed", "mode": "substring", "category": "embedding"},
        {"pattern": "rerank", "mode": "substring", "category": "reranker"},
        {"pattern": "whisper", "mode": "substring", "category": "audio"},
        {"pattern": "tts", "mode": "substring", "category": "audio"},
        {"pattern": "stable-diffusion", "mode": "substring", "category": "diffusion"},
        {"pattern": "flux", "mode": "substring", "category": "vision"},
    ],
    "gguf_aux_patterns": [
        {"pattern": "mmproj", "mode": "substring"},
        {"pattern": "dflash", "mode": "substring"},
        {"pattern": "projector", "mode": "substring"},
        {"pattern": "draft", "mode": "substring"},
        {"pattern": "assistant", "mode": "substring"},
    ],
    "non_chat_gguf_architectures": [
        "bert", "nomic-bert", "jina-bert-v2", "whisper", "clip",
        "t5encoder", "mamba-embed",
    ],
    "non_chat_hf_model_types": ["bert", "whisper", "clip", "siglip", "wav2vec2", "t5encoder", "mamba-embed"],
    "non_chat_hf_architectures": [
        "BertModel", "RobertaModel", "XLMRobertaModel",
        "WhisperForConditionalGeneration", "CLIPModel", "AutoModelForSequenceClassification",
    ],
    "non_chat_hf_arch_suffixes": ["forsequenceclassification", "fortokenclassification", "forquestionanswering"],
    "chat_hf_architectures": ["InternVLChatModel", "MiniCPMV"],
    "chat_hf_arch_suffixes": ["forcausallm", "forconditionalgeneration", "seq2seqlm"],
    "chat_hf_arch_substrings": ["lmheadmodel"],
    "non_chat_pipeline_tags": [
        "feature-extraction", "sentence-similarity", "automatic-speech-recognition", "text-to-speech",
        "text-to-image", "image-classification", "object-detection", "zero-shot-classification",
    ],
    "chat_pipeline_tags": ["text-generation", "text2text-generation"],
    "ui": {
        "toggle_label_en": "💬 Chat-only models",
        "toggle_label_tr": "💬 Sadece sohbet modelleri",
        "caption_en": "{chat} chat {chat_word} · {hidden} non-chat hidden",
        "caption_tr": "{chat} sohbet modeli · {hidden} sohbet dışı gizlendi",
        "count_caption_en": "{chat} chat {chat_word}",
        "count_caption_tr": "{chat} sohbet modeli",
        "total_caption_en": "{total} model",
        "total_caption_tr": "{total} model",
        "all_hidden_en": "All {total} discovered models are non-chat — turn the filter off to show them.",
        "all_hidden_tr": "Bulunan {total} modelin tamamı sohbet dışı — filtreyi kapatınca hepsi görünür.",
        "non_chat_typed_en": "⚠️ `{model}` looks like a non-chat model ({category}) — blocked by the chat-only filter.",
        "non_chat_typed_tr": "⚠️ `{model}` sohbet dışı bir model gibi görünüyor ({category}) — chat-only filtresi engelledi.",
    },
}


@dataclass(frozen=True)
class FilterVerdict:
    """Classification result for one model.

    ``is_chat`` False means "hide when the chat-only filter is ON".
    ``category`` is a coarse bucket ("chat", "auxiliary", "embedding",
    "reranker", "audio", "vision", "diffusion", "ocr", "reward",
    "architecture", "model_type", "pipeline_tag"). ``reason`` is a short
    machine-facing string ("name_pattern:embed", "gguf_arch:bert",
    "hf_arch:CLIPModel", "keep_family:llava", "default_keep", ...).
    """

    is_chat: bool
    category: str
    reason: str
    matched: str = ""


# --- Config loading (externalized data, path-aware mtime-memoized, graceful fallback) ---
# Path-aware memo (cold-start hardening, 2026-12-23): the cache used to be a SINGLE
# slot ({"stamp", "data"}), so loading an alternate ``config_path`` (tests, per-
# deployment rule overrides) clobbered the default ``assets/chat_model_filter.json``
# entry and every subsequent default load re-read (and re-warned) from disk. The
# cache is now a dict keyed by ``(os.fspath(resolved_path), st_mtime_ns)`` — each
# canonical path memoizes INDEPENDENTLY, and an mtime bump on one file invalidates
# only THAT file's entry. Bounded FIFO (at most ``_FILTER_CONFIG_CACHE_MAX`` entries)
# so a pathological caller cycling thousands of paths cannot grow it without bound.
_FILTER_CONFIG_CACHE: dict[tuple[str, Any], dict] = {}
_FILTER_CONFIG_CACHE_MAX = 8


def _filter_cache_key(p: Path) -> tuple[str, Any]:
    """Canonical ``(resolved path string, st_mtime_ns)`` memo key.

    ``resolve()`` makes the key path-aware in the strong sense (``models/../assets/...``
    and symlinks collapse onto one entry); a missing/unstat-able file memoizes under
    ``mtime=None`` so the emergency-fallback path stays memoized too (convention #10).
    """
    resolved = os.fspath(Path(p).resolve())
    try:
        return (resolved, Path(p).stat().st_mtime_ns)
    except OSError:
        return (resolved, None)

_REQUIRED_LIST_KEYS = (
    "keep_name_patterns",
    "non_chat_name_patterns",
    "gguf_aux_patterns",
    "non_chat_gguf_architectures",
    "non_chat_hf_model_types",
    "non_chat_hf_architectures",
    "non_chat_hf_arch_suffixes",
    "chat_hf_architectures",
    "chat_hf_arch_suffixes",
    "chat_hf_arch_substrings",
    "non_chat_pipeline_tags",
    "chat_pipeline_tags",
)


def _sanitize(raw: dict) -> dict | None:
    """Drop malformed entries; require the structural keys to exist (shape-checked)."""
    if not isinstance(raw, dict):
        return None
    out: dict[str, Any] = {}
    for key in _REQUIRED_LIST_KEYS:
        val = raw.get(key)
        if not isinstance(val, list):
            logger.warning("chat_model_filter: key %r missing/not a list; using fallback for it.", key)
            fb = _FALLBACK_FILTER.get(key, [])
            out[key] = list(fb)
            continue
        if key.endswith("patterns"):
            clean = [e for e in val if isinstance(e, dict) and str(e.get("pattern") or "").strip()]
        else:
            clean = [str(e).strip() for e in val if str(e or "").strip()]
        out[key] = clean
    ui = raw.get("ui")
    out["ui"] = ui if isinstance(ui, dict) else dict(_FALLBACK_FILTER["ui"])
    out["version"] = raw.get("version", 0)
    return out


def load_filter_config(path: str | Path = FILTER_FILE) -> dict:
    """Load + validate the external filter rules; mtime-memoized (convention #8).

    The memo is PATH-AWARE (2026-12-23): keyed by ``(resolved path, st_mtime_ns)``,
    so an alternate ``config_path`` never evicts/clobbers the default catalog's
    entry and repeated loads of EITHER path stay O(1) object-identity hits.

    Missing/corrupt file -> warning + minimal emergency fallback (deep copy),
    so the filter keeps working with its core rules instead of crashing the UI.
    """
    p = Path(path)
    key = _filter_cache_key(p)
    cached = _FILTER_CONFIG_CACHE.get(key)
    if cached is not None:
        return cached
    # One live generation per path: an mtime bump must not leave the OLD entry
    # in the memo forever (it would only ever be reclaimed by FIFO eviction —
    # and could even evict a MORE useful entry before its own stale sibling).
    for stale in [k for k in _FILTER_CONFIG_CACHE if k[0] == key[0]]:
        del _FILTER_CONFIG_CACHE[stale]
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except FileNotFoundError:
        logger.warning("Chat filter asset not found (%s); using minimal fallback rules.", p)
        data = json.loads(json.dumps(_FALLBACK_FILTER))
    except (OSError, ValueError) as exc:
        logger.warning("Corrupt chat filter asset (%s): %s; using minimal fallback rules.", p, exc)
        data = json.loads(json.dumps(_FALLBACK_FILTER))
    else:
        clean = _sanitize(raw) if isinstance(raw, dict) else None
        if clean is None:
            logger.warning("Chat filter asset %s is not a JSON object; using minimal fallback.", p)
            clean = json.loads(json.dumps(_FALLBACK_FILTER))
        data = clean
    # Bounded FIFO eviction: in practice the process touches 1-2 paths (the default
    # catalog + at most one override); the cap only guards against pathological churn
    # (stale generations of the same path are already dropped above, so the entry
    # count tracks DISTINCT paths, not reloads).
    while len(_FILTER_CONFIG_CACHE) >= _FILTER_CONFIG_CACHE_MAX:
        _FILTER_CONFIG_CACHE.pop(next(iter(_FILTER_CONFIG_CACHE)), None)
    _FILTER_CONFIG_CACHE[key] = data
    return data


# --- Name matching (substring / token modes) ----------------------------------------
_SPLIT_RE = re.compile(r"[-_/:.\s]+")


def _tokenize(name: str) -> list[str]:
    """Split an identifier into lowercase tokens on - _ / : . \\ and whitespace."""
    return [t for t in _SPLIT_RE.split(str(name or "").lower()) if t]


def _pattern_matches(name: str, entry: dict) -> bool:
    """One externalized pattern entry against ``name`` (substring or exact-token)."""
    pat = str(entry.get("pattern") or "").strip().lower()
    if not pat:
        return False
    low = str(name or "").lower()
    if str(entry.get("mode") or "substring").lower() == "token":
        return pat in _tokenize(low)
    return pat in low


def _match_patterns(name: str, entries: Iterable[dict]) -> dict | None:
    for entry in entries:
        if _pattern_matches(name, entry):
            return entry
    return None


# --- Per-source classifiers ------------------------------------------------------------
def classify_api_model(model_id: str, *, cfg: dict | None = None) -> FilterVerdict:
    """Classify an OpenAI-compatible ``/v1/models`` id (Unsloth/Ollama/LM Studio/Cloud).

    Order: keep-families -> non-chat name patterns -> default keep. There is no
    metadata for API ids, so name evidence is all there is (and all we use).
    """
    cfg = cfg if isinstance(cfg, dict) else load_filter_config()
    name = str(model_id or "").strip()
    if not name:
        return FilterVerdict(True, "chat", "empty_id_default_keep")
    keep = _match_patterns(name, cfg.get("keep_name_patterns") or [])
    if keep:
        return FilterVerdict(True, "chat", f"keep_family:{keep.get('family') or keep.get('pattern')}", str(keep.get("pattern")))
    hit = _match_patterns(name, cfg.get("non_chat_name_patterns") or [])
    if hit:
        return FilterVerdict(False, str(hit.get("category") or "non_chat"), f"name_pattern:{hit.get('pattern')}", str(hit.get("pattern")))
    return FilterVerdict(True, "chat", "default_keep")


def _default_gguf_architecture(path: Path) -> str:
    """``general.architecture`` via core.runner._read_gguf_metadata (lazy: torch-heavy).

    Returns "" when the file is missing/unreadable or the import fails — the
    classifier then falls back to filename evidence only (never crashes).
    """
    try:
        from core.runner import _read_gguf_metadata

        meta = _read_gguf_metadata(path) or {}
        return str(meta.get("general.architecture") or "").strip().lower()
    except Exception:
        return ""


def classify_gguf(
    path_or_name: str | Path,
    *,
    name: str | None = None,
    cfg: dict | None = None,
    meta_reader: Callable[[Path], str] | None = None,
) -> FilterVerdict:
    """Classify a local GGUF by filename + (when the file exists) GGUF header.

    ``name`` overrides the display name used for pattern matching (Ollama blobs
    have opaque ``sha256-…`` paths — pass the model label like ``qwen2.5:14b``).
    ``meta_reader`` injects the header-architecture reader (tests); the default
    lazy-imports ``core.runner._read_gguf_metadata`` and degrades to "" on any
    failure (filename-only classification).

    Order: aux sidecar filename -> header architecture -> keep-families ->
    non-chat name patterns -> default keep.
    """
    cfg = cfg if isinstance(cfg, dict) else load_filter_config()
    raw = Path(str(path_or_name))
    display = str(name or "").strip() or raw.name
    # 1. auxiliary sidecars (mmproj / projector / draft / ...) — never chat models.
    aux = _match_patterns(display, cfg.get("gguf_aux_patterns") or []) or _match_patterns(
        raw.name, cfg.get("gguf_aux_patterns") or []
    )
    if aux:
        return FilterVerdict(False, "auxiliary", f"aux:{aux.get('pattern')}", str(aux.get("pattern")))
    # 2. GGUF header architecture (authoritative metadata when readable).
    arch = ""
    if raw.exists() and raw.is_file():
        reader = meta_reader or _default_gguf_architecture
        try:
            arch = str(reader(raw) or "").strip().lower()
        except Exception:
            arch = ""
    if arch and arch in {str(a).lower() for a in cfg.get("non_chat_gguf_architectures") or []}:
        return FilterVerdict(False, "architecture", f"gguf_arch:{arch}", arch)
    # 3. keep-families (VLM chat GGUFs win over name patterns).
    keep = _match_patterns(display, cfg.get("keep_name_patterns") or []) or _match_patterns(
        raw.name, cfg.get("keep_name_patterns") or []
    )
    if keep:
        return FilterVerdict(True, "chat", f"keep_family:{keep.get('family') or keep.get('pattern')}", str(keep.get("pattern")))
    # 4. non-chat name patterns.
    hit = _match_patterns(display, cfg.get("non_chat_name_patterns") or []) or _match_patterns(
        raw.name, cfg.get("non_chat_name_patterns") or []
    )
    if hit:
        return FilterVerdict(False, str(hit.get("category") or "non_chat"), f"name_pattern:{hit.get('pattern')}", str(hit.get("pattern")))
    # 5. default keep (unknown architectures stay visible).
    return FilterVerdict(True, "chat", "default_keep")


def classify_hf_config(
    config: dict,
    *,
    cfg: dict | None = None,
    pipeline_tag: str | None = None,
) -> FilterVerdict:
    """Classify from a ``config.json`` dict (architectures / model_type / pipeline_tag).

    Order: exact non-chat architectures -> non-chat architecture suffixes ->
    explicit multimodal chat architectures -> chat suffixes/substrings
    (CausalLM / Seq2SeqLM / ForConditionalGeneration / LMHeadModel) ->
    non-chat model_type -> pipeline_tag -> default keep. Exact non-chat names
    are checked FIRST so ``WhisperForConditionalGeneration`` /
    ``TrOCRForCausalLM`` are hidden despite their chat-looking suffixes.
    """
    cfg = cfg if isinstance(cfg, dict) else load_filter_config()
    if not isinstance(config, dict):
        return FilterVerdict(True, "chat", "no_config_default_keep")
    archs = [str(a).strip().lower() for a in (config.get("architectures") or []) if str(a or "").strip()]
    model_type = str(config.get("model_type") or "").strip().lower()
    tag = str(pipeline_tag or config.get("pipeline_tag") or "").strip().lower()

    non_chat_archs = {str(a).strip().lower() for a in cfg.get("non_chat_hf_architectures") or []}
    bad_suffixes = [str(s).strip().lower() for s in cfg.get("non_chat_hf_arch_suffixes") or []]
    chat_archs = {str(a).strip().lower() for a in cfg.get("chat_hf_architectures") or []}
    chat_suffixes = [str(s).strip().lower() for s in cfg.get("chat_hf_arch_suffixes") or []]
    chat_substrings = [str(s).strip().lower() for s in cfg.get("chat_hf_arch_substrings") or []]
    non_chat_types = {str(t).strip().lower() for t in cfg.get("non_chat_hf_model_types") or []}
    bad_tags = {str(t).strip().lower() for t in cfg.get("non_chat_pipeline_tags") or []}
    chat_tags = {str(t).strip().lower() for t in cfg.get("chat_pipeline_tags") or []}

    for a in archs:
        if a in non_chat_archs:
            return FilterVerdict(False, "architecture", f"hf_arch:{a}", a)
    for a in archs:
        for suf in bad_suffixes:
            if suf and a.endswith(suf):
                return FilterVerdict(False, "architecture", f"hf_arch_suffix:{suf}", a)
    for a in archs:
        if a in chat_archs:
            return FilterVerdict(True, "chat", f"chat_arch:{a}", a)
    for a in archs:
        for suf in chat_suffixes:
            if suf and a.endswith(suf):
                return FilterVerdict(True, "chat", f"chat_suffix:{suf}", a)
        for sub in chat_substrings:
            if sub and sub in a:
                return FilterVerdict(True, "chat", f"chat_substring:{sub}", a)
    if model_type and model_type in non_chat_types:
        return FilterVerdict(False, "model_type", f"hf_model_type:{model_type}", model_type)
    if tag:
        if tag in bad_tags:
            return FilterVerdict(False, "pipeline_tag", f"pipeline_tag:{tag}", tag)
        if tag in chat_tags:
            return FilterVerdict(True, "chat", f"chat_pipeline_tag:{tag}", tag)
    return FilterVerdict(True, "chat", "default_keep")


def _hf_snapshot_dir(repo_id: str) -> Path | None:
    """Newest local HF cache snapshot folder for a repo id (offline), else None.

    Mirrors the snapshot resolution in ``core.model_profiler._hf_snapshot_dir``
    without importing that module (keeps this filter dependency-free).
    """
    s = str(repo_id or "").strip()
    if not s or "/" not in s:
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


def _resolve_hf_config(model_id: str) -> dict | None:
    """config.json for a repo id / local path: local folder first, then HF cache."""
    s = str(model_id or "").strip()
    if not s:
        return None
    p = Path(s)
    try:
        if p.is_dir():
            cfg_path = p / "config.json"
        else:
            snap = _hf_snapshot_dir(s)
            cfg_path = (snap / "config.json") if snap else None
        if cfg_path and cfg_path.exists():
            data = json.loads(cfg_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        pass
    return None


def classify_hf_repo(
    model_id: str,
    *,
    cfg: dict | None = None,
    config: dict | None = None,
    pipeline_tag: str | None = None,
    hf_metadata: dict | None = None,
) -> FilterVerdict:
    """Classify a Hugging Face repo id / local path (offline-first).

    Evidence order: ``config.json`` structural rules (exact architectures →
    suffixes) → repo-id keep-families → repo-id name patterns → config chat
    suffixes (CausalLM/Seq2Seq/ForConditionalGeneration) → config ``model_type``
    → ``pipeline_tag`` (parameter / ``hf_metadata`` / config.json) → default
    keep. Name patterns run BEFORE the CausalLM keep-suffix on purpose: causal
    LM-based embedding families (``e5-mistral``, ``qwen3-embedding``) carry a
    chat-looking architecture but ARE embeddings. ``config``/``pipeline_tag``/
    ``hf_metadata`` are optional caller-provided evidence (no network is ever
    made here — pass Hub metadata if you already have it).
    """
    cfg = cfg if isinstance(cfg, dict) else load_filter_config()
    name = str(model_id or "").strip()
    if not name:
        return FilterVerdict(True, "chat", "empty_id_default_keep")
    if not isinstance(config, dict):
        config = _resolve_hf_config(name)
    if isinstance(hf_metadata, dict):
        pipeline_tag = pipeline_tag or str(hf_metadata.get("pipeline_tag") or "").strip() or None

    # 1-2. config structural non-chat evidence (authoritative).
    if isinstance(config, dict):
        archs = [str(a).strip().lower() for a in (config.get("architectures") or []) if str(a or "").strip()]
        non_chat_archs = {str(a).strip().lower() for a in cfg.get("non_chat_hf_architectures") or []}
        bad_suffixes = [str(s).strip().lower() for s in cfg.get("non_chat_hf_arch_suffixes") or []]
        for a in archs:
            if a in non_chat_archs:
                return FilterVerdict(False, "architecture", f"hf_arch:{a}", a)
        for a in archs:
            for suf in bad_suffixes:
                if suf and a.endswith(suf):
                    return FilterVerdict(False, "architecture", f"hf_arch_suffix:{suf}", a)

    # 3. keep-families on the repo id (VLM chat protection).
    keep = _match_patterns(name, cfg.get("keep_name_patterns") or [])
    if keep:
        return FilterVerdict(True, "chat", f"keep_family:{keep.get('family') or keep.get('pattern')}", str(keep.get("pattern")))

    # 4. non-chat name patterns on the repo id (bge-*, e5, whisper, ...).
    hit = _match_patterns(name, cfg.get("non_chat_name_patterns") or [])
    if hit:
        return FilterVerdict(False, str(hit.get("category") or "non_chat"), f"name_pattern:{hit.get('pattern')}", str(hit.get("pattern")))

    # 5-7. remaining config evidence (chat suffixes, model_type, pipeline_tag).
    verdict = classify_hf_config(config or {}, cfg=cfg, pipeline_tag=pipeline_tag)
    if verdict.reason != "default_keep":
        return verdict
    # 8. default keep (nothing conclusive found).
    return FilterVerdict(True, "chat", "default_keep")


# --- List filters (UI-facing helpers) ----------------------------------------------------
def chat_only_enabled(value: Any) -> bool:
    """Resolve the toggle state: missing/None -> True (filter is default-ON)."""
    if value is None:
        return True
    return bool(value)


def filter_api_models(
    model_ids: Iterable[str], *, chat_only: bool = True, cfg: dict | None = None
) -> tuple[list[str], list[tuple[str, FilterVerdict]]]:
    """Split API model ids into (chat ids kept, [(id, verdict), ...] hidden)."""
    ids = [str(m) for m in (model_ids or [])]
    if not chat_only:
        return ids, []
    cfg = cfg if isinstance(cfg, dict) else load_filter_config()
    kept: list[str] = []
    hidden: list[tuple[str, FilterVerdict]] = []
    for mid in ids:
        verdict = classify_api_model(mid, cfg=cfg)
        (kept if verdict.is_chat else hidden).append(mid if verdict.is_chat else (mid, verdict))
    return kept, hidden


def filter_gguf_paths(
    paths: Iterable[str | Path], *, chat_only: bool = True, cfg: dict | None = None,
    meta_reader: Callable[[Path], str] | None = None,
) -> tuple[list[Path], list[tuple[Path, FilterVerdict]]]:
    """Split local GGUF paths into (kept paths, [(path, verdict), ...] hidden)."""
    items = [Path(p) for p in (paths or [])]
    if not chat_only:
        return items, []
    cfg = cfg if isinstance(cfg, dict) else load_filter_config()
    kept: list[Path] = []
    hidden: list[tuple[Path, FilterVerdict]] = []
    for p in items:
        verdict = classify_gguf(p, cfg=cfg, meta_reader=meta_reader)
        (kept if verdict.is_chat else hidden).append(p if verdict.is_chat else (p, verdict))
    return kept, hidden


def filter_hf_gguf_files(
    files: Iterable[tuple[str, int]], *, chat_only: bool = True, cfg: dict | None = None
) -> tuple[list[tuple[str, int]], list[tuple[str, FilterVerdict]]]:
    """Split ``(filename, size)`` GGUF candidates (HF repo listing) by FILENAME rules.

    The header cannot be read before download, so aux sidecars (mmproj/...) and
    non-chat names are the evidence; the runtime download path stays guarded by
    ``core.runner`` validation as a backstop.
    """
    items = [(str(f), int(sz)) for f, sz in (files or [])]
    if not chat_only:
        return items, []
    cfg = cfg if isinstance(cfg, dict) else load_filter_config()
    kept: list[tuple[str, int]] = []
    hidden: list[tuple[str, FilterVerdict]] = []
    for fname, sz in items:
        verdict = classify_gguf(fname, cfg=cfg)
        (kept if verdict.is_chat else hidden).append((fname, sz) if verdict.is_chat else (fname, verdict))
    return kept, hidden


def filter_local_entries(
    entries: Iterable[dict], *, chat_only: bool = True, cfg: dict | None = None,
    meta_reader: Callable[[Path], str] | None = None,
) -> tuple[list[dict], list[tuple[dict, FilterVerdict]]]:
    """Split ``_scan_local_model_sources`` entries ({type: gguf|hf, value, label, ...}).

    GGUF entries are classified by path + label (Ollama blob labels included);
    HF (safetensors cache) entries by repo-id evidence (local cache config.json).
    """
    items = [e for e in (entries or []) if isinstance(e, dict)]
    if not chat_only:
        return items, []
    cfg = cfg if isinstance(cfg, dict) else load_filter_config()
    kept: list[dict] = []
    hidden: list[tuple[dict, FilterVerdict]] = []
    for entry in items:
        etype = str(entry.get("type") or "").strip().lower()
        value = str(entry.get("value") or "")
        label = str(entry.get("label") or value)
        if etype == "gguf":
            verdict = classify_gguf(value, name=label, cfg=cfg, meta_reader=meta_reader)
        else:
            verdict = classify_hf_repo(value, cfg=cfg)
        (kept if verdict.is_chat else hidden).append(entry if verdict.is_chat else (entry, verdict))
    return kept, hidden


# --- UI strings (externalized in the asset; this module stays Streamlit-free) -----------
def get_filter_ui_labels(lang: str = "en", *, cfg: dict | None = None) -> dict:
    """Toggle label/help + caption templates for ``lang`` ('tr' -> Turkish)."""
    cfg = cfg if isinstance(cfg, dict) else load_filter_config()
    ui = cfg.get("ui") if isinstance(cfg.get("ui"), dict) else _FALLBACK_FILTER["ui"]
    suffix = "_tr" if str(lang or "").strip().lower().startswith("tr") else "_en"

    def _pick(key: str) -> str:
        val = str(ui.get(key + suffix) or "").strip()
        if val:
            return val
        # Language-correct fallback FIRST: the emergency table carries the
        # localized strings too (e.g. count_caption/total_caption), so a key the
        # asset does not define degrades to the fallback's ``suffix`` language
        # before falling back to English.
        return str(
            ui.get(key + "_en")
            or _FALLBACK_FILTER["ui"].get(key + suffix)
            or _FALLBACK_FILTER["ui"].get(key + "_en")
            or key
        )

    return {
        "toggle_label": _pick("toggle_label"),
        "toggle_help": _pick("toggle_help"),
        "caption": _pick("caption"),
        "count_caption": _pick("count_caption"),
        "total_caption": _pick("total_caption"),
        "all_hidden": _pick("all_hidden"),
        "non_chat_typed": _pick("non_chat_typed"),
    }


def format_filter_caption(chat_count: int, hidden_count: int, *, lang: str = "en", cfg: dict | None = None) -> str:
    """Subtle selector caption: '54 chat models · 24 non-chat hidden' (TR/EN)."""
    labels = get_filter_ui_labels(lang, cfg=cfg)
    try:
        return labels["caption"].format(
            chat=int(chat_count), hidden=int(hidden_count),
            chat_word="model" if int(chat_count) == 1 else "models",
        )
    except (KeyError, IndexError, ValueError):
        return f"{chat_count} chat models · {hidden_count} non-chat hidden"


def format_count_caption(count: int, *, chat_only: bool = True, lang: str = "en", cfg: dict | None = None) -> str:
    """Count-only caption for when NOTHING is hidden (or the filter is off).

    2026-12-24 consistency task: ``model_selector``'s API branch used to render
    the count caption ONLY when ``hidden_count > 0`` — an all-chat endpoint
    (e.g. the Anthropic Claude list, ``hidden_count == 0``) showed no caption
    at all while OpenAI Cloud showed "83 sohbet modeli · 12 sohbet dışı
    gizlendi". The discovered count now ALWAYS renders:

    * ``chat_only=True``  -> "83 chat models" / "83 sohbet modeli" (singular
      "1 chat model" in English; Turkish is count-invariant).
    * ``chat_only=False`` -> "83 model" (the same word in both languages —
      with the filter off, every discovered model counts).
    """
    n = int(count)
    labels = get_filter_ui_labels(lang, cfg=cfg)
    try:
        return labels["count_caption" if chat_only else "total_caption"].format(
            chat=n, total=n, count=n,
            chat_word="model" if n == 1 else "models",
        )
    except (KeyError, IndexError, ValueError):
        if not chat_only:
            return f"{n} model"
        return f"{n} chat model" if n == 1 else f"{n} chat models"


def format_all_hidden_note(total: int, *, lang: str = "en", cfg: dict | None = None) -> str:
    labels = get_filter_ui_labels(lang, cfg=cfg)
    try:
        return labels["all_hidden"].format(total=int(total))
    except (KeyError, IndexError, ValueError):
        return f"All {total} discovered models are non-chat."


def format_non_chat_typed_note(model: str, category: str, *, lang: str = "en", cfg: dict | None = None) -> str:
    labels = get_filter_ui_labels(lang, cfg=cfg)
    try:
        return labels["non_chat_typed"].format(model=str(model), category=str(category))
    except (KeyError, IndexError, ValueError):
        return f"⚠️ `{model}` looks like a non-chat model ({category})."
