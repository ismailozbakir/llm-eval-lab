"""Offline tests for the unified chat-capable model filter (rev. 5, 2026-12-21).

Covers the whole Priority-2 "Text-only modality guard" surface — fully hermetic
(no network, no model execution, no real HF/Ollama/Hub calls):

* ``assets/chat_model_filter.json`` integrity (externalized rule set, convention
  #8) and ``load_filter_config`` robustness: missing / corrupt / non-object /
  partial files degrade to the minimal emergency fallback (convention #10),
  mtime memoization, partial-key sanitization.
* Per-source classification: ``classify_api_model`` (OpenAI-compatible ids),
  ``classify_gguf`` (filename + injected header reader + Ollama label override),
  ``classify_hf_config`` / ``classify_hf_repo`` (structural config rules, name
  evidence, keep-families beating non-chat patterns — VLM preservation).
* ``filter_*`` list helpers: kept/hidden counts, ``chat_only=False`` passthrough,
  ``meta_reader`` injection, mixed local entries.
* Localized UI strings: EN/TR captions (incl. the 2026-12-24 count-only
  captions for ``hidden_count == 0``), all-hidden note, typed non-chat warning,
  toggle labels/help (``get_filter_ui_labels`` / ``format_*``).
* Unified selector integration: ``app.collect_local_matches`` (the ONE
  discovery + filter path behind every local-model picker since the 2026-12-24
  unification) filters GGUF candidates via ``classify_gguf`` and HF-cache
  candidates via ``classify_hf_repo`` (replacing the old ad-hoc "embed"/"rerank"
  checks) and populates the hidden ``(entry, verdict)`` list.
* AppTest driving ``app.model_selector``: the default-ON \U0001f4ac toggle hides
  non-chat models in all three sources (GGUF / HF typed repo / OpenAI-compatible
  API), toggle-OFF reveals everything, the all-hidden GGUF info note + empty
  spec, the API manual-text-input fallback, the API count caption that ALWAYS
  renders (Anthropic Claude list, ``hidden_count == 0`` — Model A / Model B
  count parity, 2026-12-24), TR localization — VLM chat models (LLaVA, Qwen-VL)
  stay visible throughout.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("POLARS_SKIP_CPU_CHECK", "1")

import pytest
from streamlit.testing.v1 import AppTest

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import core.model_filter as mf

# The first AppTest run imports torch/streamlit in-process; later runs reuse caches.
TIMEOUT = 240.0


# --- Asset integrity (convention #8: rules live OUTSIDE code) ---------------------

def test_asset_exists_and_is_wellformed():
    """The externalized rule set ships with the project and is structurally valid."""
    assert mf.FILTER_FILE.is_file(), "assets/chat_model_filter.json must ship with the project"
    raw = json.loads(mf.FILTER_FILE.read_text(encoding="utf-8"))
    assert isinstance(raw, dict)
    assert int(raw.get("version", 0)) >= 1
    for key in mf._REQUIRED_LIST_KEYS:
        assert isinstance(raw.get(key), list), f"missing list key: {key}"
    for key in ("keep_name_patterns", "non_chat_name_patterns", "gguf_aux_patterns"):
        for entry in raw[key]:
            assert isinstance(entry, dict), f"{key}: entry is not an object"
            assert str(entry.get("pattern") or "").strip(), f"{key}: empty pattern"
            assert str(entry.get("mode") or "substring").lower() in ("substring", "token")
    for entry in raw["non_chat_name_patterns"]:
        assert str(entry.get("category") or "").strip(), "non-chat pattern without category"


def test_asset_ui_strings_complete_in_both_languages():
    """Every UI string exists in EN + TR with intact format placeholders; VLM families present."""
    cfg = mf.load_filter_config()
    ui = cfg["ui"]
    for key in ("toggle_label", "toggle_help", "caption", "all_hidden", "non_chat_typed"):
        assert str(ui.get(f"{key}_en") or "").strip(), f"missing {key}_en"
        assert str(ui.get(f"{key}_tr") or "").strip(), f"missing {key}_tr"
    assert "{chat}" in ui["caption_en"] and "{hidden}" in ui["caption_en"]
    assert "{total}" in ui["all_hidden_en"] and "{total}" in ui["all_hidden_tr"]
    assert "{model}" in ui["non_chat_typed_en"] and "{category}" in ui["non_chat_typed_en"]
    # VLM keep-families (multimodal chat preservation) must all be present.
    families = {str(e.get("family") or "") for e in cfg["keep_name_patterns"]}
    assert {"llava", "internvl", "qwen-vl", "gemma-3", "minicpm-v", "pixtral", "paligemma"} <= families


# --- Config loading robustness (convention #10: degrade, never crash) --------------

def test_load_filter_config_memoizes_until_mtime_changes(tmp_path):
    src = tmp_path / "rules.json"
    src.write_text(json.dumps({"version": 1}), encoding="utf-8")
    first = mf.load_filter_config(src)
    assert mf.load_filter_config(src) is first  # same mtime -> memoized object
    src.write_text(json.dumps({"version": 2}), encoding="utf-8")
    st = src.stat()
    os.utime(src, ns=(st.st_atime_ns, st.st_mtime_ns + 20_000_000))  # +20 ms
    assert mf.load_filter_config(src)["version"] == 2


def test_missing_asset_degrades_to_emergency_fallback(tmp_path, caplog):
    with caplog.at_level("WARNING", logger=mf.logger.name):
        cfg = mf.load_filter_config(tmp_path / "does_not_exist.json")
    assert cfg["version"] == 0  # fallback marker
    assert any("fallback" in rec.message.lower() for rec in caplog.records)
    # The emergency rules still cover the core cases (keep-families + aux + embed).
    assert not mf.classify_api_model("nomic-embed-text", cfg=cfg).is_chat
    assert not mf.classify_gguf("mmproj-model-f16.gguf", cfg=cfg).is_chat
    assert mf.classify_api_model("llava-v1.6-mistral-7b", cfg=cfg).is_chat


def test_corrupt_and_non_object_assets_degrade_to_fallback(tmp_path):
    bad = tmp_path / "corrupt.json"
    bad.write_text("{ this is not json", encoding="utf-8")
    assert mf.load_filter_config(bad)["version"] == 0
    arr = tmp_path / "array.json"
    arr.write_text("[1, 2, 3]", encoding="utf-8")
    assert mf.load_filter_config(arr)["version"] == 0


def test_partial_asset_missing_keys_fill_from_fallback(tmp_path):
    partial = tmp_path / "partial.json"
    partial.write_text(
        json.dumps({"version": 7, "keep_name_patterns": [{"pattern": "llava", "mode": "substring"}]}),
        encoding="utf-8",
    )
    cfg = mf.load_filter_config(partial)
    assert cfg["version"] == 7
    assert cfg["keep_name_patterns"] == [{"pattern": "llava", "mode": "substring"}]
    # Missing structural keys degrade to the emergency fallback rules (with a warning).
    assert any("text-embedding" in str(e.get("pattern")) for e in cfg["non_chat_name_patterns"])


def test_chat_only_enabled_default_on():
    """The filter is DEFAULT-ON: missing/None resolves to True."""
    assert mf.chat_only_enabled(None) is True
    assert mf.chat_only_enabled(True) is True
    assert mf.chat_only_enabled(False) is False
    assert mf.chat_only_enabled(0) is False
    assert mf.chat_only_enabled(1) is True


# --- classify_api_model (OpenAI-compatible /v1/models ids) --------------------------

CHAT_API_IDS = [
    "gpt-4o-mini", "gpt-4.1", "o3-mini", "qwen3:8b",
    "llama3.3-70b-versatile", "Qwen/Qwen3-32B",
    "mistralai/Mistral-Small-3.1-24B-Instruct",
]

# Multimodal chat models — they DO generate text and must never be hidden.
VLM_API_IDS = [
    "Qwen/Qwen2.5-VL-7B-Instruct", "Qwen/Qwen3-VL-8B", "llava-v1.6-mistral-7b",
    "google/gemma-3-27b-it", "OpenGVLab/InternVL3-78B", "openbmb/MiniCPM-V-2_6",
    "mistralai/Pixtral-12B-2409",
]

# id -> expected category (locked against the externalized asset).
NON_CHAT_API_IDS = {
    "text-embedding-3-small": "embedding",
    "text-embedding-3-large": "embedding",
    "nomic-embed-text": "embedding",
    "mxbai-embed-large": "embedding",
    "snowflake/arctic-embed-l-v2.0": "embedding",
    "sentence-transformers/all-MiniLM-L6-v2": "embedding",
    "BAAI/bge-m3": "embedding",
    "intfloat/e5-mistral-7b-instruct": "embedding",
    "mxbai-rerank-large-v1": "reranker",
    "cohere/rerank-english-v3.0": "reranker",
    "cross-encoder/stsb-roberta-large": "reranker",
    "whisper-large-v3": "audio",
    "openai/whisper-large-v3-turbo": "audio",
    "tts-1": "audio",
    "hexgrad/Kokoro-82M": "audio",
    "suno/bark": "audio",
    "stable-diffusion-v1-5": "diffusion",
    "stabilityai/stable-diffusion-xl-base-1.0": "diffusion",
    "dall-e-3": "diffusion",
    "black-forest-labs/FLUX.1-dev": "vision",   # asset maps flux -> vision
    "openai/clip-vit-large-patch14": "vision",
    "Ultralytics/yolov8": "vision",
    "microsoft/trocr-base-handwritten": "ocr",
    "OpenAssistant/reward-model-deberta-v3-large": "reward",
}


@pytest.mark.parametrize("mid", CHAT_API_IDS)
def test_classify_api_model_chat_ids_kept(mid):
    v = mf.classify_api_model(mid)
    assert v.is_chat, f"{mid} classified non-chat ({v.reason})"


@pytest.mark.parametrize("mid", VLM_API_IDS)
def test_classify_api_model_vlm_chat_kept(mid):
    v = mf.classify_api_model(mid)
    assert v.is_chat, f"VLM {mid} hidden ({v.reason})"
    assert v.reason.startswith("keep_family"), f"{mid}: expected keep-family evidence"


@pytest.mark.parametrize("mid,category", sorted(NON_CHAT_API_IDS.items()))
def test_classify_api_model_non_chat_hidden(mid, category):
    v = mf.classify_api_model(mid)
    assert not v.is_chat, f"{mid} (expected {category}) was kept"
    assert v.category == category, f"{mid}: category {v.category} != {category}"
    assert v.reason.startswith("name_pattern:")


def test_classify_api_model_empty_id_default_keep():
    v = mf.classify_api_model("")
    assert v.is_chat and v.reason == "empty_id_default_keep"


# --- classify_gguf (filename + header + label override) ------------------------------

def test_classify_gguf_aux_sidecars_hidden():
    """mmproj/dflash/projector/draft/assistant sidecars are never standalone chat models."""
    for fname in ("mmproj-model-f16.gguf", "mmproj.meta.gguf", "draft-qwen.gguf",
                  "projector-f16.gguf", "dflash.gguf", "assistant-model-q4.gguf"):
        v = mf.classify_gguf(fname)
        assert not v.is_chat and v.category == "auxiliary", fname
        assert v.reason.startswith("aux:")


def test_classify_gguf_header_arch_via_injected_reader(tmp_path):
    """general.architecture evidence (injected reader — no real GGUF/torch needed)."""
    p = tmp_path / "whatever.gguf"
    p.write_bytes(b"x" * 32)  # dummy: unreadable header -> reader decides
    v = mf.classify_gguf(p, meta_reader=lambda path: "bert")
    assert not v.is_chat and v.category == "architecture"
    assert v.reason == "gguf_arch:bert"
    v2 = mf.classify_gguf(p, meta_reader=lambda path: "qwen2")
    assert v2.is_chat and v2.reason == "default_keep"  # unknown arch -> conservative keep
    v3 = mf.classify_gguf(p, meta_reader=lambda path: "whisper")
    assert not v3.is_chat and v3.reason == "gguf_arch:whisper"


def test_classify_gguf_filename_evidence():
    v = mf.classify_gguf("qwen2.5-14b-instruct-q4_k_m.gguf")
    assert v.is_chat and v.reason == "default_keep"
    v = mf.classify_gguf("nomic-embed-text-f16.gguf")
    assert not v.is_chat and v.category == "embedding"
    v = mf.classify_gguf("whisper-large-v3-q5_k_m.gguf")
    assert not v.is_chat and v.category == "audio"
    v = mf.classify_gguf("bge-m3-q4_k_m.gguf")
    assert not v.is_chat and v.category == "embedding"


@pytest.mark.parametrize("fname", [
    "qwen2.5-vl-7b-instruct-q4_k_m.gguf", "qwen2-vl-7b-chat-q5.gguf",
    "llava-v1.6-mistral-7b-q4_k_m.gguf", "llava-ocr-7b-q4.gguf",  # keep beats "ocr"
    "gemma-3-12b-it-q4_k_m.gguf", "gemma3-27b-it-q4.gguf",
    "InternVL3-8B-q4_k_m.gguf", "MiniCPM-V-2.6-q4.gguf", "pixtral-12b-q4.gguf",
])
def test_classify_gguf_vlm_chat_preserved(fname):
    v = mf.classify_gguf(fname)
    assert v.is_chat, f"VLM GGUF {fname} hidden ({v.reason})"
    assert v.reason.startswith("keep_family")


def test_classify_gguf_ollama_blob_label_override():
    """Opaquate sha256 blob paths: the human label must drive the classification."""
    v = mf.classify_gguf("sha256:9f2d1234abcd", name="qwen2.5:14b")
    assert v.is_chat
    v = mf.classify_gguf("sha256:111122223333", name="nomic-embed-text:latest")
    assert not v.is_chat and v.category == "embedding"


# --- classify_hf_config / classify_hf_repo -------------------------------------------

HF_CONFIG_CASES = [
    # (config, pipeline_tag, expected_is_chat)
    ({"architectures": ["BertModel"]}, None, False),
    ({"architectures": ["BertForMaskedLM"]}, None, False),
    ({"architectures": ["RobertaModel"]}, None, False),
    ({"architectures": ["CLIPModel"]}, None, False),
    # exact non-chat names beat chat-looking suffixes:
    ({"architectures": ["WhisperForConditionalGeneration"]}, None, False),
    ({"architectures": ["TrOCRForCausalLM"]}, None, False),
    ({"architectures": ["AutoModelForSequenceClassification"]}, None, False),
    ({"architectures": ["CustomForSequenceClassification"]}, None, False),  # bad suffix
    # chat architectures / suffixes / substrings:
    ({"architectures": ["Qwen2ForCausalLM"]}, None, True),
    ({"architectures": ["LlamaForCausalLM"]}, None, True),
    ({"architectures": ["Qwen2_5_VLForConditionalGeneration"]}, None, True),
    ({"architectures": ["Gemma3ForConditionalGeneration"]}, None, True),
    ({"architectures": ["InternVLChatModel"]}, None, True),
    ({"architectures": ["SomeSeq2SeqLM"]}, None, True),
    ({"architectures": ["CustomLMHeadModel"]}, None, True),
    # model_type evidence:
    ({"model_type": "bert"}, None, False),
    ({"model_type": "whisper"}, None, False),
    ({"model_type": "clip"}, None, False),
    ({"model_type": "mamba-embed"}, None, False),
    ({"model_type": "trocr"}, None, False),
    # pipeline_tag evidence (parameter / config.json):
    ({}, "feature-extraction", False),
    ({}, "sentence-similarity", False),
    ({}, "automatic-speech-recognition", False),
    ({}, "text-to-speech", False),
    ({}, "text-to-image", False),
    ({}, "image-classification", False),
    ({"pipeline_tag": "automatic-speech-recognition"}, None, False),
    ({}, "text-generation", True),
    ({}, "text2text-generation", True),
    ({}, None, True),  # unknown -> conservative default keep
]


@pytest.mark.parametrize("config,tag,expected", HF_CONFIG_CASES)
def test_classify_hf_config_structural_rules(config, tag, expected):
    v = mf.classify_hf_config(config, pipeline_tag=tag)
    assert v.is_chat is expected, f"{config} tag={tag} -> reason={v.reason} category={v.category}"


def test_classify_hf_config_non_dict_default_keep():
    assert mf.classify_hf_config(None).is_chat
    assert mf.classify_hf_config("not-a-dict").is_chat


def test_classify_hf_repo_name_evidence_isolated_from_cache():
    """config={} short-circuits the local-cache lookup -> pure repo-id name evidence."""
    v = mf.classify_hf_repo("BAAI/bge-m3", config={})
    assert not v.is_chat and v.category == "embedding" and v.reason == "name_pattern:bge-"
    v = mf.classify_hf_repo("intfloat/e5-mistral-7b-instruct", config={})
    assert not v.is_chat and v.category == "embedding"  # e5 token
    v = mf.classify_hf_repo("openai/clip-vit-base-patch32", config={})
    assert not v.is_chat and v.category == "vision"
    v = mf.classify_hf_repo("openai/whisper-large-v3", config={})
    assert not v.is_chat and v.category == "audio"
    # Causal-LM-based embedding families: name evidence beats the CausalLM keep-suffix.
    v = mf.classify_hf_repo("intfloat/e5-mistral-7b-instruct",
                            config={"architectures": ["MistralForCausalLM"], "model_type": "mistral"})
    assert not v.is_chat and v.category == "embedding"
    v = mf.classify_hf_repo("Qwen/Qwen3-Embedding-8B",
                            config={"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3"})
    assert not v.is_chat and v.category == "embedding"


@pytest.mark.parametrize("rid", [
    "Qwen/Qwen2.5-VL-7B-Instruct", "Qwen/Qwen3-VL-8B", "llava-hf/llava-v1.6-mistral-7b",
    "google/gemma-3-4b-it", "OpenGVLab/InternVL2_5-78B", "mistralai/Pixtral-12B-2409",
    "openbmb/MiniCPM-V-2_6", "Qwen/Qwen3-32B", "meta-llama/Llama-3.1-8B-Instruct",
])
def test_classify_hf_repo_chat_and_vlm_kept(rid):
    v = mf.classify_hf_repo(rid, config={})
    assert v.is_chat, f"{rid} hidden ({v.reason})"


def test_classify_hf_repo_vlm_keep_family_with_chat_config():
    # Keep-families run before the config chat-suffix evidence; both agree here —
    # the point is a VLM repo with a ConditionalGeneration config stays visible.
    v = mf.classify_hf_repo("llava-hf/llava-v1.6-mistral-7b",
                            config={"architectures": ["LlavaForConditionalGeneration"], "model_type": "llava"})
    assert v.is_chat and v.reason.startswith("keep_family")


def test_classify_hf_repo_pipeline_tag_and_metadata():
    v = mf.classify_hf_repo("mock-org/mock-model", config={}, pipeline_tag="automatic-speech-recognition")
    assert not v.is_chat and v.category == "pipeline_tag"
    v = mf.classify_hf_repo("mock-org/mock-model", config={}, hf_metadata={"pipeline_tag": "text-to-image"})
    assert not v.is_chat and v.category == "pipeline_tag"
    v = mf.classify_hf_repo("mock-org/mock-model", config={}, hf_metadata={"pipeline_tag": "text-generation"})
    assert v.is_chat


def test_classify_hf_repo_local_folder_config(tmp_path):
    """A local folder target is classified from its config.json (offline)."""
    bert_dir = tmp_path / "local-bert"
    bert_dir.mkdir()
    (bert_dir / "config.json").write_text(
        json.dumps({"architectures": ["BertModel"], "model_type": "bert"}), encoding="utf-8")
    v = mf.classify_hf_repo(str(bert_dir))
    assert not v.is_chat and v.category == "architecture"
    chat_dir = tmp_path / "local-chat"
    chat_dir.mkdir()
    (chat_dir / "config.json").write_text(
        json.dumps({"architectures": ["LlamaForCausalLM"], "model_type": "llama"}), encoding="utf-8")
    v2 = mf.classify_hf_repo(str(chat_dir))
    assert v2.is_chat


def test_classify_hf_repo_empty_id_default_keep():
    v = mf.classify_hf_repo("")
    assert v.is_chat and v.reason == "empty_id_default_keep"


# --- filter_* list helpers ------------------------------------------------------------

def test_filter_api_models_counts_and_passthrough():
    ids = ["gpt-4o-mini", "nomic-embed-text", "whisper-1", "Qwen/Qwen2.5-VL-7B", "bge-reranker-v2-m3"]
    kept, hidden = mf.filter_api_models(ids)  # default chat_only=True
    assert kept == ["gpt-4o-mini", "Qwen/Qwen2.5-VL-7B"]
    assert [m for m, _ in hidden] == ["nomic-embed-text", "whisper-1", "bge-reranker-v2-m3"]
    kept2, hidden2 = mf.filter_api_models(ids, chat_only=False)
    assert kept2 == ids and hidden2 == []
    assert mf.filter_api_models([]) == ([], [])


def test_filter_gguf_paths_counts(tmp_path):
    paths = []
    for name in ("chat-a-q4.gguf", "chat-b-q8.gguf", "nomic-embed-text-f16.gguf", "mmproj-model-f16.gguf"):
        p = tmp_path / name
        p.write_bytes(b"x" * 8)
        paths.append(p)
    kept, hidden = mf.filter_gguf_paths(paths)  # default ON
    assert [p.name for p in kept] == ["chat-a-q4.gguf", "chat-b-q8.gguf"]
    assert [p.name for p, _ in hidden] == ["nomic-embed-text-f16.gguf", "mmproj-model-f16.gguf"]
    kept2, hidden2 = mf.filter_gguf_paths(paths, chat_only=False)
    assert len(kept2) == 4 and hidden2 == []
    # meta_reader injection: header evidence without real GGUF files.
    kept3, hidden3 = mf.filter_gguf_paths(paths[:1], meta_reader=lambda p: "bert")
    assert kept3 == [] and len(hidden3) == 1


def test_filter_hf_gguf_files_counts():
    files = [
        ("Model-Q4_K_M.gguf", 4_000_000_000),
        ("mmproj-model-f16.gguf", 900_000_000),
        ("Model-nomic-embed-f16.gguf", 300_000_000),
        ("Model-Q8_0.gguf", 8_000_000_000),
    ]
    kept, hidden = mf.filter_hf_gguf_files(files)
    assert kept == [("Model-Q4_K_M.gguf", 4_000_000_000), ("Model-Q8_0.gguf", 8_000_000_000)]
    assert [f for f, _ in hidden] == ["mmproj-model-f16.gguf", "Model-nomic-embed-f16.gguf"]
    kept2, hidden2 = mf.filter_hf_gguf_files(files, chat_only=False)
    assert kept2 == files and hidden2 == []


def test_filter_local_entries_mixed_sources(tmp_path):
    entries = [
        {"type": "gguf", "value": str(tmp_path / "qwen.gguf"), "label": "qwen2.5:14b (Ollama)"},
        {"type": "gguf", "value": str(tmp_path / "embed.gguf"), "label": "nomic-embed-text (Ollama)"},
        {"type": "hf", "value": "mock-org/mock-chat-model"},
        {"type": "hf", "value": "mock-org/mock-embed-model"},
    ]
    kept, hidden = mf.filter_local_entries(entries)
    assert kept == [entries[0], entries[2]]
    # HF entries carry no "label" — fall back to the repo id for the assertion.
    assert [ent.get("label") or ent["value"] for ent, _ in hidden] == [
        "nomic-embed-text (Ollama)", "mock-org/mock-embed-model",
    ]
    assert [v.category for _, v in hidden] == ["embedding", "embedding"]
    kept2, hidden2 = mf.filter_local_entries(entries, chat_only=False)
    assert kept2 == entries and hidden2 == []


# --- Localized UI strings ----------------------------------------------------------------

def test_format_filter_caption_en_tr():
    assert mf.format_filter_caption(54, 24, lang="en") == "54 chat models · 24 non-chat hidden"
    assert mf.format_filter_caption(1, 0, lang="en") == "1 chat model · 0 non-chat hidden"
    assert mf.format_filter_caption(3, 2, lang="tr") == "3 sohbet modeli · 2 sohbet dışı gizlendi"
    assert mf.format_filter_caption(1, 2, lang="tr") == "1 sohbet modeli · 2 sohbet dışı gizlendi"
    # default language is English
    assert mf.format_filter_caption(2, 1) == "2 chat models · 1 non-chat hidden"


def test_format_count_caption_en_tr():
    """Count-only caption (2026-12-24 consistency task): the discovered count
    renders even when ``hidden_count == 0`` — chat_only ON -> "{chat} chat
    models" / "{chat} sohbet modeli"; OFF -> "{total} model" (both languages)."""
    assert mf.format_count_caption(83, lang="tr") == "83 sohbet modeli"
    assert mf.format_count_caption(83, lang="en") == "83 chat models"
    assert mf.format_count_caption(1, lang="en") == "1 chat model"   # EN singular
    assert mf.format_count_caption(1, lang="tr") == "1 sohbet modeli"
    # default language is English; chat_only=False -> plain "{total} model"
    assert mf.format_count_caption(83) == "83 chat models"
    assert mf.format_count_caption(83, chat_only=False, lang="en") == "83 model"
    assert mf.format_count_caption(83, chat_only=False, lang="tr") == "83 model"


def test_format_all_hidden_note_en_tr():
    en = mf.format_all_hidden_note(12)
    assert "12" in en and "non-chat" in en
    tr = mf.format_all_hidden_note(12, lang="tr")
    assert "12" in tr and "sohbet dışı" in tr


def test_format_non_chat_typed_note_en_tr():
    en = mf.format_non_chat_typed_note("mock-org/mock-embed-model", "embedding")
    assert "mock-org/mock-embed-model" in en and "embedding" in en
    tr = mf.format_non_chat_typed_note("mock-org/mock-embed-model", "embedding", lang="tr")
    assert "mock-org/mock-embed-model" in tr and "sohbet dışı" in tr


def test_get_filter_ui_labels_language_selection():
    en = mf.get_filter_ui_labels("en")
    tr = mf.get_filter_ui_labels("tr")
    assert en["toggle_label"] == "\U0001f4ac Chat-only models"
    assert tr["toggle_label"] == "\U0001f4ac Sadece sohbet modelleri"
    for key in ("toggle_label", "toggle_help", "caption", "count_caption", "total_caption", "all_hidden", "non_chat_typed"):
        assert str(en[key]).strip() and str(tr[key]).strip()
    # unknown language falls back to English; "tr-TR"-style codes pick Turkish
    assert mf.get_filter_ui_labels("de")["toggle_label"] == en["toggle_label"]
    assert mf.get_filter_ui_labels("tr-TR")["toggle_label"] == tr["toggle_label"]


# --- Unified selector integration: app.collect_local_matches -----------------------------
# The judge pickers (Arena's judge panel + Eval Lab's Tier-2 local judge) and
# the shared local-model selector ALL resolve candidates through
# ``app.collect_local_matches`` — ONE discovery, ONE chat-only filter
# (classify_gguf / classify_hf_repo via core.model_filter.filter_local_entries,
# returning [(entry, FilterVerdict), ...] for the localized hidden-count
# caption). The old ``pages/1_Arena._local_judge_options`` tests were removed
# with the 2026-12-24 unified-selector refactor; these drive the shared helper
# directly with fake scans (fully hermetic — no real models/ or HF cache).


def _entry_label(entry: dict) -> str:
    return str(entry.get("label") or entry.get("value"))


@pytest.fixture(scope="module")
def app_mod():
    """The main app module, imported once (BASE_DIR is on sys.path above)."""
    import app
    return app


@pytest.fixture
def selector_env(app_mod, monkeypatch, tmp_path):
    """Hermetic discovery env: fake on-disk scans (GGUF + HF-cache entries)."""
    chat = tmp_path / "qwen2.5-14b-instruct-q4_k_m.gguf"; chat.write_bytes(b"x" * 8)
    emb = tmp_path / "nomic-embed-text-f16.gguf"; emb.write_bytes(b"x" * 8)
    mm = tmp_path / "mmproj-model-f16.gguf"; mm.write_bytes(b"x" * 8)
    entries = [
        {"type": "gguf", "value": str(chat), "label": "qwen2.5:14b", "size_bytes": 9_000_000_000, "source_tag": "models"},
        {"type": "gguf", "value": str(emb), "label": "nomic-embed-text", "size_bytes": 500_000_000, "source_tag": "models"},
        {"type": "gguf", "value": str(mm), "label": "mmproj-model", "size_bytes": 100_000_000, "source_tag": "models"},
        {"type": "hf", "value": "mock-org/mock-embed-model", "size_bytes": 2_000_000_000, "source_tag": "HF Cache"},
        {"type": "hf", "value": "mock-org/mock-chat-model", "size_bytes": 15_000_000_000, "source_tag": "HF Cache"},
    ]
    # collect_local_matches resolves BOTH cached scans as module globals —
    # patching them here bypasses st.cache_data AND the real directory walk.
    monkeypatch.setattr(app_mod, "_cached_search_local_models", lambda q: [dict(e) for e in entries])
    monkeypatch.setattr(app_mod, "_cached_discover_local_models", lambda: [dict(e) for e in entries])
    return app_mod, entries, {"chat": chat, "emb": emb, "mm": mm}


def test_collect_local_matches_filters_non_chat(selector_env):
    """classify_gguf/classify_hf_repo drive the chat-only filter; hidden populates."""
    app, entries, _ = selector_env
    matches, hidden = app.collect_local_matches("", chat_only=True)
    labels = {_entry_label(m) for m in matches}
    assert "qwen2.5:14b" in labels
    assert "mock-org/mock-chat-model" in labels
    assert "nomic-embed-text" not in labels           # embedding
    assert "mmproj-model" not in labels               # aux sidecar
    assert "mock-org/mock-embed-model" not in labels  # embedding repo
    hidden_by_label = {_entry_label(e): verdict for e, verdict in hidden}
    assert set(hidden_by_label) == {"nomic-embed-text", "mmproj-model", "mock-org/mock-embed-model"}
    assert hidden_by_label["nomic-embed-text"].category == "embedding"
    assert hidden_by_label["mmproj-model"].category == "auxiliary"
    assert hidden_by_label["mock-org/mock-embed-model"].category == "embedding"
    # Every hidden entry is non-chat by definition (the UI caption counts these).
    assert all(not verdict.is_chat for verdict in hidden_by_label.values())


def test_collect_local_matches_default_and_off(selector_env):
    app, entries, _ = selector_env
    matches_default, hidden_default = app.collect_local_matches("")  # None -> default ON
    assert "nomic-embed-text" not in {_entry_label(m) for m in matches_default}
    assert hidden_default
    matches_off, hidden_off = app.collect_local_matches("", chat_only=False)
    assert hidden_off == []
    assert {_entry_label(m) for m in matches_off} == {_entry_label(e) for e in entries}


def test_collect_local_matches_query_mode_filters(selector_env, monkeypatch):
    """len(query) >= 2 -> keyword search over ALL sources, then the same filter."""
    app, entries, paths = selector_env
    chat, emb = paths["chat"], paths["emb"]
    monkeypatch.setattr(app, "_cached_search_local_models", lambda q: [
        {"type": "gguf", "value": str(chat), "label": "qwen2.5:14b", "size_bytes": 9_000_000_000, "source_tag": "models"},
        {"type": "gguf", "value": str(emb), "label": "nomic-embed-text", "size_bytes": 500_000_000, "source_tag": "models"},
        {"type": "hf", "value": "mock-org/mock-embed-model", "size_bytes": 2_000_000_000, "source_tag": "HF Cache"},
    ])
    matches, hidden = app.collect_local_matches("qwen", chat_only=True)
    assert [_entry_label(m) for m in matches] == ["qwen2.5:14b"]
    assert {_entry_label(e) for e, _v in hidden} == {"nomic-embed-text", "mock-org/mock-embed-model"}


def test_collect_local_matches_single_char_query_is_empty(selector_env):
    """Legacy Model A/B typing contract: 1 char -> no matches yet (the full
    disk list only returns for the empty query; >= 2 chars searches)."""
    app, entries, _ = selector_env
    matches, hidden = app.collect_local_matches("q")
    assert matches == [] and hidden == []


# --- AppTest: app.model_selector with the 💬 toggle ---------------------------------------

GGUF_NAMES = [
    "qwen2.5-14b-instruct-q4_k_m.gguf",    # chat (default keep)
    "llava-v1.6-mistral-7b-q4_k_m.gguf",   # VLM chat — preserved
    "qwen2.5-vl-7b-instruct-q4_k_m.gguf",  # VLM chat — preserved
    "nomic-embed-text-f16.gguf",           # embedding — hidden
    "bge-reranker-v2-m3-q4_k_m.gguf",      # reranker — hidden
    "mmproj-model-f16.gguf",               # aux sidecar — hidden
    "whisper-large-v3-q5_k_m.gguf",        # audio — hidden
]
CHAT_GGUF_NAMES = {
    "qwen2.5-14b-instruct-q4_k_m.gguf",
    "llava-v1.6-mistral-7b-q4_k_m.gguf",
    "qwen2.5-vl-7b-instruct-q4_k_m.gguf",
}

GGUF_DRIVER_BODY = """
_FILES = [Path(p) for p in {files!r}]
_spec = model_selector("Model A", "tst", _FILES, default_idx=0)
st.session_state["selector_spec"] = _spec
"""


def _write_driver(tmp_path: Path, name: str, body: str) -> str:
    """Generate a tiny Streamlit driver script that calls model_selector once."""
    script = tmp_path / f"driver_{name}.py"
    script.write_text(
        "import sys\n"
        f"sys.path.insert(0, {str(BASE_DIR)!r})\n"
        "from pathlib import Path\n"
        "import streamlit as st\n"
        "import app as _app\n"
        "from app import model_selector\n"
        + body,
        encoding="utf-8",
    )
    return str(script)


def _gguf_selector_app(tmp_path: Path, name: str, gguf_names=GGUF_NAMES) -> AppTest:
    files = []
    for fname in gguf_names:
        p = tmp_path / fname
        p.write_bytes(b"x" * 32)  # dummy: unreadable header -> filename evidence
        files.append(str(p))
    driver = _write_driver(tmp_path, name, GGUF_DRIVER_BODY.format(files=files))
    at = AppTest.from_file(driver, default_timeout=TIMEOUT)
    at.session_state["tst_mode"] = "gguf"
    return at


def test_app_model_selector_gguf_toggle_default_on_hides_non_chat(tmp_path):
    at = _gguf_selector_app(tmp_path, "gguf_en")
    at.session_state["judge_lang"] = "en"
    at.run()
    assert not at.exception
    # Default-ON toggle, localized EN.
    assert len(at.toggle) == 1
    assert at.toggle[0].label == "\U0001f4ac Chat-only models"
    assert at.toggle[0].value is True
    # Hidden-count caption + VLM preservation (LLaVA / Qwen-VL stay visible).
    caps = [c.value for c in at.caption]
    assert "3 chat models · 4 non-chat hidden" in caps
    sel = next(sb for sb in at.selectbox if sb.label == "Select Model A")
    # AppTest exposes the FORMATTED option strings ("name.gguf (size)").
    assert {o.rsplit(" (", 1)[0] for o in sel.options} == CHAT_GGUF_NAMES
    spec = at.session_state["selector_spec"]
    assert spec["type"] == "gguf"
    assert spec["label"] == "qwen2.5-14b-instruct-q4_k_m.gguf"
    assert Path(spec["value"]).exists()


def test_app_model_selector_gguf_toggle_off_reveals_all(tmp_path):
    at = _gguf_selector_app(tmp_path, "gguf_off")
    at.session_state["judge_lang"] = "en"
    at.run()
    assert not at.exception
    at.toggle[0].set_value(False)
    at.run()
    assert not at.exception
    assert at.toggle[0].value is False
    sel = next(sb for sb in at.selectbox if sb.label == "Select Model A")
    assert {o.rsplit(" (", 1)[0] for o in sel.options} == set(GGUF_NAMES)
    # No hidden models -> no caption.
    assert not any("non-chat hidden" in c.value for c in at.caption)


def test_app_model_selector_gguf_all_hidden_shows_info_and_empty_spec(tmp_path):
    at = _gguf_selector_app(
        tmp_path, "gguf_all_hidden",
        gguf_names=["nomic-embed-text-f16.gguf", "mmproj-model-f16.gguf"],
    )
    at.session_state["judge_lang"] = "en"
    at.run()
    assert not at.exception
    assert any("non-chat" in i.value and "turn the" in i.value.lower() for i in at.info)
    assert not any(sb.label == "Select Model A" for sb in at.selectbox)
    assert at.session_state["selector_spec"] == {"type": "gguf", "value": "", "label": "None"}


def test_app_model_selector_gguf_toggle_label_localized_tr(tmp_path):
    at = _gguf_selector_app(tmp_path, "gguf_tr")
    at.session_state["judge_lang"] = "tr"
    at.run()
    assert not at.exception
    assert at.toggle[0].label == "\U0001f4ac Sadece sohbet modelleri"
    assert "3 sohbet modeli · 4 sohbet dışı gizlendi" in [c.value for c in at.caption]


# --- AppTest: app.model_selector is NEVER restricted (ONE selector component) ---------------
# The Tier-2 / Arena judge pickers embed THIS selector UNCHANGED — the original,
# canonical three-option widget (``Hugging Face ID / Path`` | ``OpenAI-Compatible
# API`` | ``Local GGUF (models/)``); there is no ``allowed_sources`` parameter
# and no wrapper, so EVERY embedded call renders the full 3-option radio.

_JUDGE_PICKER_DRIVER_BODY = """
_spec = model_selector("Local model", "tst", [])
st.session_state["selector_spec"] = _spec
"""

_DEFAULT_ALL_DRIVER_BODY = """
_spec = model_selector("Model A", "tst", [])
st.session_state["selector_spec"] = _spec
"""


def test_app_model_selector_judge_picker_embed_keeps_three_source_radio(tmp_path):
    """A judge-picker-style embed (the EXACT call the pages make) renders ALL
    three radios — there is no restricted variant anywhere.

    gguf mode + an empty file list keeps the driver fully offline (no HF Hub
    listing / cache probing); the 💬 toggle + spec contract stay identical.
    """
    driver = _write_driver(tmp_path, "judge_picker_embed", _JUDGE_PICKER_DRIVER_BODY)
    at = AppTest.from_file(driver, default_timeout=TIMEOUT)
    at.session_state["judge_lang"] = "en"
    at.session_state["tst_mode"] = "gguf"  # all three sources always offered
    at.run()
    assert not at.exception
    opts = [str(o) for o in at.radio[0].options]
    assert len(opts) == 3
    assert any("Hugging Face ID / Path" in o for o in opts)
    assert any("OpenAI-Compatible API" in o for o in opts)
    assert any("Local GGUF (models/)" in o for o in opts)
    # The 💬 toggle is part of the embedded widget (one per picker instance).
    assert len(at.toggle) == 1
    # Empty models/ dir -> the actionable warning + the empty placeholder spec.
    assert at.session_state["selector_spec"] == {"type": "gguf", "value": "", "label": "None"}


def test_app_model_selector_default_keeps_three_source_radio(tmp_path):
    """The default (Model A / Model B) call renders the original canonical
    three-option radio — every label exactly as designed."""
    driver = _write_driver(tmp_path, "allowed_full", _DEFAULT_ALL_DRIVER_BODY)
    at = AppTest.from_file(driver, default_timeout=TIMEOUT)
    at.session_state["judge_lang"] = "en"
    at.session_state["tst_mode"] = "gguf"
    at.run()
    assert not at.exception
    opts = [str(o) for o in at.radio[0].options]
    assert len(opts) == 3
    assert any("OpenAI-Compatible API" in o for o in opts)
    assert any("Hugging Face" in o for o in opts)
    assert any("Local GGUF" in o for o in opts)


API_DRIVER_BODY = """
_spec = model_selector("Model A", "tst", [], default_idx=0)
st.session_state["selector_spec"] = _spec
"""


def _api_app(tmp_path: Path, name: str, models: list) -> AppTest:
    # _render_model_badges patched out (badge specs may probe local servers);
    # pre-seeded preset + last_preset -> NO auto-probe -> fully offline.
    driver = _write_driver(
        tmp_path, name,
        "_app._render_model_badges = lambda spec: spec\n" + API_DRIVER_BODY,
    )
    at = AppTest.from_file(driver, default_timeout=TIMEOUT)
    at.session_state["tst_mode"] = "api"
    at.session_state["judge_lang"] = "en"
    at.session_state["tst_api_preset"] = "OpenAI Cloud"
    at.session_state["tst_api_last_preset"] = "OpenAI Cloud"
    at.session_state["tst_api_models"] = models
    at.session_state["tst_api_sizes"] = {}
    return at


def test_app_model_selector_api_filter_hides_non_chat(tmp_path):
    at = _api_app(tmp_path, "api", [
        "gpt-4o-mini", "text-embedding-3-small", "whisper-1", "Qwen/Qwen2.5-VL-7B-Instruct",
    ])
    at.run()
    assert not at.exception
    assert at.toggle[0].value is True
    assert "2 chat models · 2 non-chat hidden" in [c.value for c in at.caption]
    sel = next(sb for sb in at.selectbox if sb.label == "Select Model A Model")
    assert set(sel.options) == {"gpt-4o-mini", "Qwen/Qwen2.5-VL-7B-Instruct"}
    spec = at.session_state["selector_spec"]
    assert spec["type"] == "api"
    assert spec["value"] == "gpt-4o-mini"
    assert spec["base_url"] == "https://api.openai.com/v1"
    assert spec["label"] == "gpt-4o-mini (OpenAI Cloud)"


def test_app_model_selector_api_all_filtered_falls_back_to_text_input(tmp_path):
    at = _api_app(tmp_path, "api_all_hidden", ["text-embedding-3-small", "whisper-1"])
    at.run()
    assert not at.exception
    assert "0 chat models · 2 non-chat hidden" in [c.value for c in at.caption]
    # No model selectbox -> the manual text input takes over cleanly.
    assert not any(sb.label == "Select Model A Model" for sb in at.selectbox)
    assert any(ti.label == "Model A Model ID" for ti in at.text_input)
    spec = at.session_state["selector_spec"]
    assert spec["type"] == "api" and spec["value"] == "" and spec["label"] == "API Model"


# --- Restored local bridge presets in model_selector's "api" branch (2026-12-24 restore) ----
# The unification refactor had replaced the ORIGINAL local server bridge options
# (Ollama / LM Studio / Unsloth / Custom URL — the way to reach LOCAL models over
# local OpenAI-compatible bridges) with cloud-only presets. The restore brings
# them back INSIDE the ONE unrestricted model_selector; the tests below pin the
# preset list, the inline URL defaults (the sidebar expander stays removed —
# model_selector reads the api_* session keys with these defaults), the
# keyless "not-needed" placeholder credential and the stripped server_tag.
LOCAL_BRIDGE_DRIVER_BODY = """
import os as _os
for _k in ("OLLAMA_API_KEY", "LM_STUDIO_API_KEY", "UNSLOTH_API_KEY", "UNSLOTH_TOKEN",
           "ANTHROPIC_API_KEY", "OPENAI_API_KEY"):
    _os.environ.pop(_k, None)
_app._render_model_badges = lambda spec: spec
_spec = model_selector("Model A", "tst", [], default_idx=0)
st.session_state["selector_spec"] = _spec
"""


def _local_bridge_app(tmp_path: Path, name: str, preset: str, models: list) -> AppTest:
    # Same offline contract as ``_api_app`` (badges patched out, preset +
    # last_preset pre-seeded -> NO auto-probe -> fully offline), with the
    # local-bridge family env keys cleared INSIDE the driver so the
    # "not-needed" placeholder is deterministic regardless of the .env.
    driver = _write_driver(tmp_path, name, LOCAL_BRIDGE_DRIVER_BODY)
    at = AppTest.from_file(driver, default_timeout=TIMEOUT)
    at.session_state["tst_mode"] = "api"
    at.session_state["judge_lang"] = "en"
    at.session_state["tst_api_preset"] = preset
    at.session_state["tst_api_last_preset"] = preset
    at.session_state["tst_api_models"] = models
    at.session_state["tst_api_sizes"] = {}
    return at


def test_app_model_selector_api_local_bridge_presets_restored(tmp_path):
    """The "OpenAI-Compatible API" branch offers the ORIGINAL local bridge
    presets (Ollama / LM Studio / Unsloth / Custom URL) alongside the two
    cloud presets — in the original order."""
    at = _local_bridge_app(tmp_path, "api_bridges", "Ollama (Local)", ["qwen3:8b"])
    at.run()
    assert not at.exception
    sel = next(sb for sb in at.selectbox if sb.label == "Model A Server")
    assert sel.options == [
        "Ollama (Local)", "LM Studio (Local)", "Unsloth / vLLM (Local)",
        "OpenAI Cloud", "Anthropic (Claude)", "Custom URL",
    ]
    spec = at.session_state["selector_spec"]
    assert spec["type"] == "api"
    assert spec["value"] == "qwen3:8b"
    assert spec["base_url"] == "http://localhost:11434/v1"
    assert spec["api_key"] == "not-needed"  # keyless local bridge placeholder
    assert spec["label"] == "qwen3:8b (Ollama)"  # server_tag strips " (Local)"


def test_app_model_selector_api_local_bridge_url_defaults(tmp_path):
    """LM Studio / Unsloth presets keep the inline URL defaults (IPv4 loopback
    for Unsloth — Studio's official Windows bind)."""
    at = _local_bridge_app(tmp_path, "api_lms", "LM Studio (Local)", ["qwen3:8b"])
    at.run()
    assert not at.exception
    spec = at.session_state["selector_spec"]
    assert spec["base_url"] == "http://localhost:1234/v1"
    assert spec["api_key"] == "not-needed"
    assert spec["label"] == "qwen3:8b (LM Studio)"

    at = _local_bridge_app(tmp_path, "api_unsloth", "Unsloth / vLLM (Local)", ["qwen3:8b"])
    at.run()
    assert not at.exception
    spec = at.session_state["selector_spec"]
    assert spec["base_url"] == "http://127.0.0.1:8888/v1"
    assert spec["api_key"] == "not-needed"
    assert spec["label"] == "qwen3:8b (Unsloth / vLLM)"


def test_app_model_selector_api_custom_url_falls_back_to_manual_input(tmp_path):
    """Custom URL with nothing configured: no probe, the manual model-ID input
    takes over, and the empty-base_url spec still carries the keyless
    placeholder credential."""
    at = _local_bridge_app(tmp_path, "api_custom", "Custom URL", [])
    at.run()
    assert not at.exception
    assert not any(sb.label == "Select Model A Model" for sb in at.selectbox)
    assert any(ti.label == "Model A Model ID" for ti in at.text_input)
    spec = at.session_state["selector_spec"]
    assert spec == {
        "type": "api", "value": "", "base_url": "",
        "api_key": "not-needed", "label": "API Model",
    }


def test_app_model_selector_api_caption_renders_when_nothing_hidden(tmp_path):
    """2026-12-24 consistency task: the "api" branch ALWAYS renders the
    discovered count — the Anthropic (Claude) list is all-chat
    (``hidden_count == 0``), which used to skip the caption entirely while
    Model A's OpenAI Cloud list showed "83 sohbet modeli · 12 sohbet dışı
    gizlendi". Both selectors must display their live model count."""
    at = _local_bridge_app(tmp_path, "api_anthropic_caption", "Anthropic (Claude)", [
        "claude-sonnet-4-5", "claude-opus-4-1", "claude-haiku-4-5",
    ])
    at.run()
    assert not at.exception
    caps = [c.value for c in at.caption]
    assert "3 chat models" in caps                        # count-only caption, EN
    assert not any("non-chat hidden" in c for c in caps)  # no hidden segment
    sel = next(sb for sb in at.selectbox if sb.label == "Select Model A Model")
    assert set(sel.options) == {"claude-sonnet-4-5", "claude-opus-4-1", "claude-haiku-4-5"}

    # TR localization: the same count caption renders as "{chat} sohbet modeli".
    at.session_state["judge_lang"] = "tr"
    at.run()
    assert not at.exception
    assert "3 sohbet modeli" in [c.value for c in at.caption]

    # \U0001f4ac toggle OFF: every discovered model counts -> "{total} model".
    at.toggle[0].set_value(False)
    at.run()
    assert not at.exception
    caps_off = [c.value for c in at.caption]
    assert "3 model" in caps_off
    assert not any("non-chat hidden" in c for c in caps_off)


HF_DRIVER_BODY = """
_app._cached_search_local_models = lambda q: []
_app._cached_list_hf_ggufs = lambda repo, tok: []
_app._render_model_badges = lambda spec: spec
_spec = model_selector("Model A", "tst", [], default_idx=0)
st.session_state["selector_spec"] = _spec
"""


def _hf_app(tmp_path: Path, name: str, repo_id: str) -> AppTest:
    driver = _write_driver(tmp_path, name, HF_DRIVER_BODY)
    at = AppTest.from_file(driver, default_timeout=TIMEOUT)
    at.session_state["tst_mode"] = "hf"
    at.session_state["judge_lang"] = "en"
    at.session_state["tst_hf"] = repo_id
    return at


def test_app_model_selector_hf_blocks_non_chat_typed_repo(tmp_path):
    at = _hf_app(tmp_path, "hf_blocked", "mock-org/mock-embed-model")
    at.run()
    assert not at.exception
    assert at.toggle[0].value is True
    warnings = [w.value for w in at.warning]
    assert any("mock-org/mock-embed-model" in w and "blocked by the chat-only filter" in w
               for w in warnings)
    assert at.session_state["selector_spec"] == {"type": "hf", "value": "", "label": "None"}
    # Documented escape hatch: turning the filter off unblocks the selection.
    at.toggle[0].set_value(False)
    at.run()
    assert not at.exception
    assert not at.warning
    assert at.session_state["selector_spec"] == {
        "type": "hf", "value": "mock-org/mock-embed-model", "label": "mock-org/mock-embed-model",
    }


def test_app_model_selector_hf_keeps_chat_typed_repo(tmp_path):
    at = _hf_app(tmp_path, "hf_kept", "mock-org/mock-chat-model")
    at.run()
    assert not at.exception
    assert not at.warning
    assert at.session_state["selector_spec"] == {
        "type": "hf", "value": "mock-org/mock-chat-model", "label": "mock-org/mock-chat-model",
    }


# --- Path-aware memoization (cold-start hardening, 2026-12-23) --------------------

def test_load_filter_config_caches_custom_and_default_paths_independently(tmp_path):
    """``_FILTER_CONFIG_CACHE`` is keyed by ``(resolved path, st_mtime_ns)``.

    The old single-slot cache ({"stamp", "data"}) meant loading an alternate
    ``config_path`` CLOBBERED the default ``assets/chat_model_filter.json``
    entry — every subsequent default load re-read (and re-warned) from disk,
    and alternating the two paths thrashed forever. This offline test pins the
    fix: both entries coexist, each reload is an O(1) object-identity hit, and
    an mtime bump on ONE file invalidates only that file's entry.
    """
    custom = tmp_path / "custom_filter.json"
    doc = json.loads(mf.FILTER_FILE.read_text(encoding="utf-8"))
    doc["version"] = 99
    custom.write_text(json.dumps(doc), encoding="utf-8")

    # Hermetic start: the memo is module-global and earlier tests in this module
    # legitimately churn it (tmp_path rule files, missing/corrupt assets) — clear
    # it so THIS test's identity assertions cannot be perturbed by eviction.
    mf._FILTER_CONFIG_CACHE.clear()

    default_cfg = mf.load_filter_config()      # default catalog first...
    custom_cfg = mf.load_filter_config(custom)  # ...then the override
    assert custom_cfg["version"] == 99
    assert default_cfg["version"] != 99         # the default catalog survived untouched

    # Both entries coexist, keyed by (os.fspath(resolved path), st_mtime_ns).
    keys = set(mf._FILTER_CONFIG_CACHE)
    assert all(isinstance(k, tuple) and len(k) == 2 for k in keys), f"bad cache keys: {keys!r}"
    assert (os.fspath(mf.FILTER_FILE.resolve()), mf.FILTER_FILE.stat().st_mtime_ns) in keys
    assert (os.fspath(custom.resolve()), custom.stat().st_mtime_ns) in keys

    # Reloading EITHER path is a memo hit returning the SAME object — no clobbering.
    assert mf.load_filter_config() is default_cfg
    assert mf.load_filter_config(custom) is custom_cfg

    # An mtime bump on the custom file invalidates ONLY its entry (st_mtime_ns key).
    stt = custom.stat()
    os.utime(custom, ns=(stt.st_atime_ns, stt.st_mtime_ns + 20_000_000))  # +20 ms
    reloaded = mf.load_filter_config(custom)
    assert reloaded is not custom_cfg           # stale entry dropped, re-read from disk
    assert reloaded["version"] == 99
    assert mf.load_filter_config() is default_cfg  # the default entry was never touched
