"""Unit tests for core/model_profiler.py (Eval Lab — Step 2, Pillar 2).

Everything runs OFFLINE: HF network calls and judge completions are mocked with
monkeypatch (the torch-heavy ``core.runner`` is stubbed via ``sys.modules``), GGUF
header reads are stubbed at module level, and caches point at ``tmp_path``. The
real ``assets/model_taxonomy.json`` is exercised as a read-only integration check
(it ships with the repo and must stay consistent with the profiler's contract).
"""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

from core import model_profiler as mp


@pytest.fixture(scope="module")
def taxonomy() -> dict:
    return mp.load_taxonomy()


@pytest.fixture()
def cache_path(tmp_path) -> Path:
    return tmp_path / "cache" / "model_profiles.json"


# --- Taxonomy asset (externalized data, convention #7/#8) ------------------------------

def test_load_taxonomy_real_asset(taxonomy):
    assert taxonomy["version"] >= 1
    ids = [s["id"] for s in taxonomy["specialties"]]
    assert ids == [
        "coding", "turkish", "math_reasoning", "general_chat",
        "instruction_following", "hallucination_safety",
    ]
    for s in taxonomy["specialties"]:
        assert s["keywords"] and s["recommended_datasets"]
        for kw in s["keywords"]:
            assert kw["pattern"] == kw["pattern"].lower()  # matching is case-insensitive by design
            assert float(kw["weight"]) > 0
        for ds in s["recommended_datasets"]:
            assert "/" in ds["dataset_id"] or ds["dataset_id"] == "mbpp"  # canonical HF ids
    bench_ids = {b["id"] for b in taxonomy["benchmarks"]}
    assert {"humaneval", "mbpp", "gsm8k", "math", "mmlu", "turkish_mmlu", "ifeval", "truthfulqa", "dolly"} <= bench_ids
    for b in taxonomy["benchmarks"]:
        assert b["specialty"] in ids and b["dataset_id"] and b["patterns"]
    assert taxonomy["defaults"]["fallback_specialty"] == "general_chat"
    # Dolly id must stay in sync with the project's built-in suite (core/suites.py).
    assert "databricks/databricks-dolly-15k" in taxonomy["defaults"]["fallback_datasets"]
    assert any("databricks/databricks-dolly-15k" == ds["dataset_id"]
               for s in taxonomy["specialties"] for ds in s["recommended_datasets"])


def test_load_taxonomy_missing_file_falls_back(tmp_path):
    tax = mp.load_taxonomy(tmp_path / "nope.json")
    assert tax["version"] == 0
    assert [s["id"] for s in tax["specialties"]] == ["general_chat"]
    # Deep-copied: mutating the result must not poison later loads
    tax["specialties"].append({"id": "x"})
    assert len(mp.load_taxonomy(tmp_path / "nope.json")["specialties"]) == 1


def test_load_taxonomy_corrupt_file_falls_back(tmp_path):
    p = tmp_path / "tax.json"
    p.write_text("{not valid json", encoding="utf-8")
    assert mp.load_taxonomy(p)["version"] == 0


def test_load_taxonomy_non_object_falls_back(tmp_path):
    p = tmp_path / "tax.json"
    p.write_text("[1, 2, 3]", encoding="utf-8")
    assert mp.load_taxonomy(p)["version"] == 0


def test_load_taxonomy_no_valid_specialties_falls_back(tmp_path):
    p = tmp_path / "tax.json"
    p.write_text(json.dumps({"version": 1, "specialties": []}), encoding="utf-8")
    assert mp.load_taxonomy(p)["version"] == 0


def test_load_taxonomy_sanitizes_malformed_entries(tmp_path):
    raw = {
        "version": 9,
        "specialties": [
            {"id": "good", "keywords": [{"pattern": "ok", "weight": 1}],
             "recommended_datasets": [{"dataset_id": "d1"}]},
            {"keywords": []},   # no id -> skipped
            "junk",             # not a dict -> skipped
        ],
        "language_markers": {"tr": ["turk", ""], "en": "not-a-list"},
        "benchmarks": [{"id": "b1", "patterns": ["p"]}, {"id": "", "patterns": ["x"]}],
        "defaults": {"fallback_specialty": "good"},
    }
    p = tmp_path / "tax.json"
    p.write_text(json.dumps(raw), encoding="utf-8")
    tax = mp.load_taxonomy(p)
    assert tax["version"] == 9
    assert [s["id"] for s in tax["specialties"]] == ["good"]
    assert tax["language_markers"] == {"tr": ["turk"]}
    assert [b["id"] for b in tax["benchmarks"]] == ["b1"]
    assert tax["defaults"]["fallback_specialty"] == "good"


# --- Persistent profile cache (disk-first) -------------------------------------------------

def test_profile_cache_missing_and_corrupt(tmp_path):
    p = tmp_path / "c.json"
    assert mp.load_profile_cache(p) == {}
    p.write_text("{{{", encoding="utf-8")
    assert mp.load_profile_cache(p) == {}
    p.write_text('["not", "a", "dict"]', encoding="utf-8")
    assert mp.load_profile_cache(p) == {}


def test_cache_roundtrip_creates_dirs_no_tmp_files(tmp_path):
    p = tmp_path / "nested" / "c.json"
    mp.cache_profile({"model_id": "m1", "specialty": "coding"}, p)
    assert p.is_file()
    assert mp.get_cached_profile("m1", p)["specialty"] == "coding"
    assert mp.get_cached_profile("m2", p) is None
    mp.cache_profile({"model_id": "m2", "specialty": "turkish"}, p)
    assert set(mp.load_profile_cache(p)) == {"m1", "m2"}
    assert [f.name for f in p.parent.iterdir()] == ["c.json"]  # atomic write: no .tmp leftovers
    mp.cache_profile({"no_id": 1}, p)  # profile without model_id is ignored
    mp.cache_profile(None, p)  # type: ignore[arg-type]
    assert set(mp.load_profile_cache(p)) == {"m1", "m2"}


# --- Evidence collection --------------------------------------------------------------------

def test_collect_evidence_fields(tmp_path):
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps({"model_type": "qwen2", "architectures": ["Qwen2ForCausalLM"]}), encoding="utf-8")
    ev = mp.collect_evidence(
        "org/model-x",
        config=mp.load_config_json(cfg),
        hf_metadata={"tags": ["code", "python"], "language": ["en"], "pipeline_tag": "text-generation"},
        readme_text="short readme",
    )
    assert set(ev) == {"name", "gguf", "config", "hf", "readme"}  # all keys always present
    assert ev["name"] == "org/model-x"
    assert "qwen2" in ev["config"]
    assert "code" in ev["hf"] and "text-generation" in ev["hf"] and "en" in ev["hf"]
    assert ev["readme"] == "short readme"
    assert ev["gguf"] == ""


def test_collect_evidence_readme_smart_truncated():
    ev = mp.collect_evidence("m", readme_text="A" * 40_000)
    assert len(ev["readme"]) < 40_000
    assert "omitted by smart_truncate" in ev["readme"]


def test_collect_evidence_bad_inputs_ignored():
    ev = mp.collect_evidence("m", config="not-a-dict", hf_metadata="nope")  # type: ignore[arg-type]
    assert ev["config"] == "" and ev["hf"] == ""


def test_collect_evidence_gguf_missing_file_graceful(tmp_path):
    missing = tmp_path / "ghost.gguf"
    ev = mp.collect_evidence("m", gguf_path=missing)
    assert ev["gguf"] == ""
    assert mp._gguf_signals(None) == ("", {})
    assert mp._gguf_signals(missing) == ("", {})


def test_collect_evidence_gguf_wiring(monkeypatch):
    # Stub the runner-backed GGUF reader (avoids the torch-heavy import in tests)
    monkeypatch.setattr(
        mp, "_gguf_signals", lambda p: ("qwen2 7.0B", {"parameter_count": 7_000_000_000, "size_gb": 4.2})
    )
    ev = mp.collect_evidence("m", gguf_path="whatever.gguf")
    assert ev["gguf"] == "qwen2 7.0B"


def test_load_config_json_defensive(tmp_path):
    good = tmp_path / "config.json"
    good.write_text(json.dumps({"model_type": "llama"}), encoding="utf-8")
    assert mp.load_config_json(good) == {"model_type": "llama"}
    bad = tmp_path / "bad.json"
    bad.write_text("{oops", encoding="utf-8")
    assert mp.load_config_json(bad) is None
    assert mp.load_config_json(tmp_path / "missing.json") is None


# --- HF repo id helpers ----------------------------------------------------------------------

def test_is_hf_repo_id():
    assert mp.is_hf_repo_id("Qwen/Qwen2.5-7B") is True
    assert mp.is_hf_repo_id("local.gguf") is False
    assert mp.is_hf_repo_id("model-Q8_0.gguf") is False
    assert mp.is_hf_repo_id("") is False
    assert mp.is_hf_repo_id("no-slash") is False


# --- Tier-1 Polars scoring ---------------------------------------------------------------------

def _top(scores: dict[str, float]) -> str:
    return max(scores.items(), key=lambda kv: kv[1])[0]


def test_score_specialties_coding(taxonomy):
    scores = mp.score_specialties({"name": "Qwen/Qwen2.5-Coder-7B-Instruct"}, taxonomy)
    assert _top(scores) == "coding"
    assert scores["coding"] > scores["general_chat"]


def test_score_specialties_turkish(taxonomy):
    scores = mp.score_specialties({"name": "turkish-llm-3b"}, taxonomy)
    assert _top(scores) == "turkish"
    assert scores["turkish"] > 0


def test_score_specialties_math_and_reasoning(taxonomy):
    scores = mp.score_specialties({"name": "openmath-r1-distill"}, taxonomy)
    assert _top(scores) == "math_reasoning"


def test_score_specialties_instruction_and_safety(taxonomy):
    s1 = mp.score_specialties({"name": "Tulu-3-Instruction-Model"}, taxonomy)
    assert _top(s1) == "instruction_following"
    s2 = mp.score_specialties({"name": "Llama-Guard-Safety-8B"}, taxonomy)
    assert _top(s2) == "hallucination_safety"


def test_score_specialties_case_insensitive(taxonomy):
    lower = mp.score_specialties({"name": "codellama-7b"}, taxonomy)
    upper = mp.score_specialties({"name": "CODELLAMA-7B"}, taxonomy)
    assert lower == upper


def test_score_specialties_zero_signal(taxonomy):
    scores = mp.score_specialties({"name": "zzzz"}, taxonomy)
    assert set(scores.values()) == {0.0}
    assert set(scores) == {s["id"] for s in taxonomy["specialties"]}  # every specialty present


def test_score_specialties_uses_all_evidence_fields(taxonomy):
    base = mp.score_specialties({"name": "generic-model"}, taxonomy)
    with_readme = mp.score_specialties(
        {"name": "generic-model", "readme": "Built on StarCoder for code generation tasks."}, taxonomy
    )
    assert with_readme["coding"] > base["coding"]


def test_detect_languages(taxonomy):
    langs = mp.detect_languages({"name": "model-turkce-v1"}, taxonomy)
    assert langs["tr"] > 0
    plain = mp.detect_languages({"name": "plain-model"}, taxonomy)
    assert set(plain.values()) == {0}


def test_detect_benchmarks(taxonomy):
    detected = mp.detect_benchmarks({"readme": "Evaluated on GSM8K, HumanEval and IFEval."}, taxonomy)
    assert set(detected) == {"gsm8k", "humaneval", "ifeval"}
    # Detection order follows the taxonomy benchmark order
    order = [str(b["id"]) for b in taxonomy["benchmarks"]]
    assert detected == [gid for gid in order if gid in detected]
    assert mp.detect_benchmarks({"name": "nothing-special"}, taxonomy) == []


def test_apply_benchmark_boost(taxonomy):
    scores = {"general_chat": 0.0, "math_reasoning": 1.0, "coding": 0.0}
    out = mp._apply_benchmark_boost(scores, ["gsm8k", "gsm8k"], taxonomy)
    assert out["math_reasoning"] == pytest.approx(1.0 + 2 * mp.BENCHMARK_SPECIALTY_BOOST)
    assert out["coding"] == 0.0
    assert scores["math_reasoning"] == 1.0  # input not mutated
    # unknown benchmark ids are ignored
    assert mp._apply_benchmark_boost(scores, ["does-not-exist"], taxonomy) == scores


def test_benchmark_signal_sets_specialty(cache_path):
    # "dolly-Qwen3-8B" has no specialty keyword, but the Dolly benchmark maps to
    # general_chat -> this must be a confident specialty, not a hard fallback
    p = mp.profile_model("dolly-Qwen3-8B-Q4_K_M.gguf", cache_path=cache_path,
                         use_local_hf_cache=False)
    assert p["detected_benchmarks"] == ["dolly"]
    assert p["specialty"] == "general_chat"
    assert p["confidence"] > 0


def test_score_specialties_turkish_sohbet_marker(taxonomy):
    # the Turkish chat word "sohbet" (as in legacy KTS-Bilge-...-Sohbet models)
    # must trigger the turkish specialty at Tier 1
    scores = mp.score_specialties({"name": "KTS-Bilge-9B-Sohbet-Q8_0.gguf"}, taxonomy)
    assert scores["turkish"] > 0
    assert max(scores, key=lambda k: scores[k]) == "turkish"
    langs = mp.detect_languages({"name": "KTS-Bilge-9B-Sohbet-Q8_0.gguf"}, taxonomy)
    assert langs["tr"] > 0


# --- Dataset recommendations -------------------------------------------------------------------

def test_recommend_datasets_specialty_order(taxonomy):
    recs = mp.recommend_datasets({"coding": 5.0, "general_chat": 1.0}, [], taxonomy)
    assert recs[0]["dataset_id"] == "openai/openai_humaneval"
    assert recs[0]["source"] == "specialty"
    assert any(r["dataset_id"] == "mbpp" for r in recs)


def test_recommend_datasets_benchmark_boost(taxonomy):
    recs = mp.recommend_datasets({"math_reasoning": 2.0}, ["gsm8k"], taxonomy)
    assert recs[0]["dataset_id"] == "openai/gsm8k"
    assert recs[0]["source"] == "benchmark"


def test_recommend_datasets_fallback_when_no_signal(taxonomy):
    recs = mp.recommend_datasets({"coding": 0.0}, [], taxonomy)
    assert recs and recs[0]["source"] == "default"
    assert recs[0]["dataset_id"] == "databricks/databricks-dolly-15k"


def test_recommend_datasets_dedupe_and_cap(taxonomy):
    recs = mp.recommend_datasets(
        {"coding": 5.0, "general_chat": 4.0, "turkish": 3.0},
        ["humaneval", "mbpp"],
        taxonomy,
        max_items=4,
    )
    ids = [r["dataset_id"] for r in recs]
    assert len(ids) == len(set(ids)) == 4
    assert ids[0] == "openai/openai_humaneval" and ids[1] == "mbpp"  # benchmark boosts lead


# --- profile_model end-to-end (offline, tmp cache) --------------------------------------------

def test_profile_model_end_to_end_offline(cache_path, taxonomy):
    p = mp.profile_model("Qwen/Qwen2.5-Coder-7B", cache_path=cache_path, use_local_hf_cache=False)
    assert p["specialty"] == "coding"
    assert p["confidence"] > 0
    assert p["tier"] == 1
    assert p["taxonomy_version"] == taxonomy["version"]
    assert p["llm_analysis"] is None
    assert p["recommended_datasets"][0]["dataset_id"] == "openai/openai_humaneval"
    assert set(p) >= {
        "model_id", "generated_at", "tier", "taxonomy_version", "specialty", "specialty_label",
        "specialty_label_tr", "confidence", "specialty_scores", "language_scores", "hf_languages",
        "detected_benchmarks", "recommended_datasets", "evidence_sources", "llm_analysis",
    }
    assert p["evidence_sources"] == ["name"]  # only the repo id was available
    # Persisted to the disk-first cache
    assert mp.get_cached_profile("Qwen/Qwen2.5-Coder-7B", cache_path) == p


def test_profile_model_unknown_model_falls_back(cache_path):
    p = mp.profile_model("zzz-unknown-model", cache_path=cache_path, use_local_hf_cache=False)
    assert p["specialty"] == "general_chat"
    assert p["confidence"] == 0.0
    assert p["recommended_datasets"][0]["dataset_id"] == "databricks/databricks-dolly-15k"


def test_profile_model_cache_hit_skips_evidence(cache_path, monkeypatch):
    mp.profile_model("org/model-a", cache_path=cache_path, use_local_hf_cache=False)

    def _boom(*a, **k):
        raise AssertionError("collect_evidence must not run on a cache hit")

    monkeypatch.setattr(mp, "collect_evidence", _boom)
    p = mp.profile_model("org/model-a", cache_path=cache_path, use_local_hf_cache=False)
    assert p["model_id"] == "org/model-a"


def test_profile_model_fresh_evidence_recomputes_and_preserves_llm(cache_path, taxonomy):
    mp.cache_profile(
        {
            "model_id": "org/model-b", "generated_at": "2020-01-01T00:00:00", "tier": 2,
            "taxonomy_version": taxonomy["version"], "specialty": "turkish",
            "llm_analysis": {"source": "llm", "summary": "old analysis"},
        },
        cache_path,
    )
    p = mp.profile_model(
        "org/model-b", readme_text="A StarCoder-based code generation model.",
        cache_path=cache_path, use_local_hf_cache=False,
    )
    assert p["specialty"] == "coding"  # recomputed from the fresh README evidence
    assert p["llm_analysis"] == {"source": "llm", "summary": "old analysis"}  # Tier-2 preserved
    assert p["tier"] == 2


def test_profile_model_recompute_preserves_per_lang_analyses(cache_path, taxonomy):
    """Tier-1 recompute keeps EVERY (model_id, lang) Tier-2 slot, not just the newest."""
    tr = {"source": "llm", "lang": "tr", "summary": "tr-özet"}
    en = {"source": "llm", "lang": "en", "summary": "en-summary"}
    mp.cache_profile(
        {
            "model_id": "org/f", "generated_at": "2020-01-01T00:00:00", "tier": 2,
            "taxonomy_version": taxonomy["version"], "specialty": "turkish",
            "llm_analysis": en, "llm_analysis_lang": "en",
            "llm_analyses_by_lang": {"tr": tr, "en": en},
        },
        cache_path,
    )
    p = mp.profile_model(
        "org/f", readme_text="A Turkish chat model for sohbet.",
        cache_path=cache_path, use_local_hf_cache=False,
    )
    assert p["llm_analyses_by_lang"] == {"tr": tr, "en": en}  # both survive the recompute
    assert p["llm_analysis"] == en and p["llm_analysis_lang"] == "en"
    assert p["tier"] == 2


def test_profile_model_refresh_clears_llm(cache_path, taxonomy):
    mp.cache_profile(
        {"model_id": "org/c", "taxonomy_version": taxonomy["version"],
         "specialty": "coding", "llm_analysis": {"source": "llm"},
         "llm_analysis_lang": "tr", "llm_analyses_by_lang": {"tr": {"source": "llm"}}},
        cache_path,
    )
    p = mp.profile_model("org/c", cache_path=cache_path, refresh=True, use_local_hf_cache=False)
    assert p["llm_analysis"] is None
    assert not p.get("llm_analyses_by_lang")  # refresh clears EVERY language slot
    assert p["tier"] == 1


def test_profile_model_stale_taxonomy_version_recomputes(cache_path):
    mp.cache_profile({"model_id": "org/d", "taxonomy_version": 0, "specialty": "zzz"}, cache_path)
    p = mp.profile_model("org/d", cache_path=cache_path, use_local_hf_cache=False)
    assert p["specialty"] != "zzz"
    assert p["taxonomy_version"] == mp.load_taxonomy()["version"]


def test_profile_model_corrupt_cache_recovers(cache_path):
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text("}corrupt{", encoding="utf-8")
    p = mp.profile_model("org/e", cache_path=cache_path, use_local_hf_cache=False)
    assert p["model_id"] == "org/e"
    assert json.loads(cache_path.read_text(encoding="utf-8"))["org/e"]["model_id"] == "org/e"


def test_profile_model_empty_id_raises(cache_path):
    with pytest.raises(ValueError):
        mp.profile_model("", cache_path=cache_path)


def test_profile_model_config_path_argument(tmp_path, cache_path):
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps({"model_type": "starcoderbase", "architectures": ["StarcoderForCausalLM"]}), encoding="utf-8")
    p = mp.profile_model("local-thing", config_path=cfg, cache_path=cache_path, use_local_hf_cache=False)
    assert p["specialty"] == "coding"
    assert "config" in p["evidence_sources"]


def test_profile_model_network_is_opt_in(cache_path, monkeypatch):
    def _boom(*a, **k):
        raise AssertionError("network must not be touched without allow_network=True")

    monkeypatch.setattr(mp, "fetch_hf_metadata", _boom)
    monkeypatch.setattr(mp, "fetch_readme_text", _boom)
    p = mp.profile_model("org/f", cache_path=cache_path, use_local_hf_cache=False)
    assert p["hf_languages"] == []

    calls: list[str] = []
    monkeypatch.setattr(
        mp, "fetch_hf_metadata",
        lambda repo_id, hf_token=None: (calls.append(repo_id),
                                        {"tags": ["code-generation"], "language": ["tr", "en"],
                                         "pipeline_tag": "text-generation"})[1],
    )
    monkeypatch.setattr(mp, "fetch_readme_text", lambda repo_id, hf_token=None: (calls.append(repo_id), None)[1])
    # allow_network bypasses the cache read (an online request must not get a stale offline entry)
    p2 = mp.profile_model("org/f", cache_path=cache_path, allow_network=True, use_local_hf_cache=False)
    assert calls == ["org/f", "org/f"]
    assert p2["hf_languages"] == ["tr", "en"]
    assert "hf" in p2["evidence_sources"]


def test_profile_model_local_hf_cache_offline(tmp_path, cache_path, monkeypatch):
    snap = tmp_path / "snapshot"
    snap.mkdir()
    (snap / "config.json").write_text(
        json.dumps({"model_type": "starcoder", "architectures": ["StarcoderForCausalLM"]}), encoding="utf-8"
    )
    (snap / "README.md").write_text("# StarCoder-like\nA code generation model for Python.", encoding="utf-8")
    monkeypatch.setattr(mp, "_hf_snapshot_dir", lambda repo_id: snap if repo_id == "bigcode/starcoder" else None)
    # use_local_hf_cache defaults to True: snapshot config.json + README.md feed Tier 1 offline
    p = mp.profile_model("bigcode/starcoder", cache_path=cache_path)
    assert "config" in p["evidence_sources"] and "readme" in p["evidence_sources"]
    assert p["specialty"] == "coding"
    # Disabled -> the snapshot is not consulted at all
    p2 = mp.profile_model(
        "bigcode/starcoder", cache_path=cache_path, refresh=True, use_local_hf_cache=False
    )
    assert p2["evidence_sources"] == ["name"]


def test_to_meta_profile(cache_path):
    p = mp.profile_model("Qwen/Qwen2.5-Coder-7B", cache_path=cache_path, use_local_hf_cache=False)
    assert mp.to_meta_profile(p) == {"specialty": "coding", "top_dataset": "openai/openai_humaneval"}
    assert mp.to_meta_profile({"specialty": None, "recommended_datasets": []}) == {
        "specialty": None, "top_dataset": None,
    }


# --- Tier 2: LLM deep analysis (mocked judge, smart truncation) ----------------------------------

def test_smart_truncate_boundaries():
    assert mp.smart_truncate("x" * 15_000) == "x" * 15_000  # <= limit -> full text
    assert mp.smart_truncate("short") == "short"
    assert mp.smart_truncate(None) == ""
    long_text = "A" * 10_000 + "M" * 100_000 + "Z" * 5_000
    t = mp.smart_truncate(long_text)
    assert t.startswith("A" * 100) and t.endswith("Z" * 100)  # first 10,000 + last 5,000
    assert "M" not in t                                        # middle dropped
    assert "100,000" in t                                      # omission count in marker
    assert len(t) < len(long_text)
    # Custom limits are honored
    custom = mp.smart_truncate("abcdef", full_limit=3, head=2, tail=1)
    assert custom.startswith("ab") and custom.endswith("f") and "3" in custom


def test_build_readme_analysis_messages(taxonomy):
    msgs = mp.build_readme_analysis_messages("org/model", "README BODY", taxonomy, lang="tr")
    assert [m["role"] for m in msgs] == ["system", "user"]
    system = msgs[0]["content"]
    for s in taxonomy["specialties"]:
        assert f'"{s["id"]}"' in system  # specialty ids injected from the taxonomy
    assert "GSM8K" in system              # benchmark labels injected
    assert "Turkish" in system            # lang=tr -> free text in Turkish
    assert "org/model" in msgs[1]["content"] and "README BODY" in msgs[1]["content"]
    en_msgs = mp.build_readme_analysis_messages("m", "x", taxonomy, lang="en")
    assert "English" in en_msgs[0]["content"]


def test_normalize_lang():
    """Canonical tr/en codes from the UI's loose spellings (cache key + prompt rules)."""
    assert mp.normalize_lang("TR") == "tr"
    assert mp.normalize_lang("tr") == "tr"
    assert mp.normalize_lang("  tr-TR  ") == "tr"
    assert mp.normalize_lang("Türkçe") == "tr"
    assert mp.normalize_lang("EN") == "en"
    assert mp.normalize_lang("English") == "en"
    assert mp.normalize_lang("") == "en"
    assert mp.normalize_lang(None) == "en"


def test_build_readme_analysis_messages_turkish_tdk_rules(taxonomy):
    """lang=tr -> TDK-strict, natural-Turkish free-text rules; English mode has none."""
    system = mp.build_readme_analysis_messages("org/model", "README", taxonomy, lang="TR")[0]["content"]
    assert "TDK" in system and "Türk Dil Kurumu" in system   # named authority
    assert "translationese" in system                        # no çeviri kokan edilgen/devrik
    assert "Title Case" in system                            # TR capitalization rule
    assert "de/da" in system                                 # conjunctions stay separate words
    assert "JSON'a" in system                                # acronym apostrophe example
    assert "Türkçenin" in system and "Türkçe'nin" in system  # right form vs. wrong form
    # Technical identifiers stay accurate while explained in plain Turkish
    for ident in ("JSON", "ROUGE", "IFEval", "HumanEval", "GSM8K"):
        assert ident in system
    en_system = mp.build_readme_analysis_messages("m", "x", taxonomy, lang="EN")[0]["content"]
    assert "English" in en_system
    assert "TDK" not in en_system and "Türkçenin" not in en_system  # rules are TR-only


def test_extract_json_object():
    assert mp.extract_json_object('{"a": 1}') == {"a": 1}
    assert mp.extract_json_object('```json\n{"a": 1}\n```') == {"a": 1}
    assert mp.extract_json_object('Sure!\n{"a": {"b": [1, 2]}}\nHope it helps.') == {"a": {"b": [1, 2]}}
    assert mp.extract_json_object("no json at all") is None
    assert mp.extract_json_object("[1, 2]") is None   # arrays are not objects
    assert mp.extract_json_object('{"broken": ') is None
    assert mp.extract_json_object(None) is None
    assert mp.extract_json_object("") is None


def _stub_runner(monkeypatch, fake_create) -> None:
    """Stub ``core.runner`` in sys.modules so Tier 2 never imports torch in tests."""
    stub = types.ModuleType("core.runner")
    stub._create_completion = fake_create
    monkeypatch.setitem(sys.modules, "core.runner", stub)


def test_analyze_model_card_with_llm_success(monkeypatch):
    captured: dict = {}

    def fake_create(client, model_name, messages, max_tokens, temperature, enable_thinking,
                    on_chunk=None, should_stop=None):
        captured.update(client=client, model_name=model_name, messages=messages,
                        max_tokens=max_tokens, temperature=temperature, enable_thinking=enable_thinking,
                        should_stop=should_stop)
        payload = {
            "specialty_scores": {"coding": 3, "instruction_following": 9, "math_reasoning": "2",
                                 "bogus_specialty": 3},
            "capabilities": [" Python code generation ", "Turkish QA", 42],
            "recommended_tests": [{"test_type": "code_generation", "why": "Strong coding signal"},
                                  "constraint_stress", {"why": "no test_type"}],
            "summary": "Coder model.",
        }
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))]
        )

    _stub_runner(monkeypatch, fake_create)
    stop = lambda: False  # noqa: E731 - sentinel for should_stop pass-through
    res = mp.analyze_model_card_with_llm(
        "# Coder\nCode generation specialist.", client=object(), model_name="judge-1",
        model_id="org/coder", should_stop=stop,
    )
    assert res is not None
    assert res["source"] == "llm" and res["judge_model"] == "judge-1" and res["model_id"] == "org/coder"
    # Scores: unknown specialties dropped, numeric strings coerced, values clamped to 0..3
    assert res["specialty_scores"] == {"coding": 3, "instruction_following": 3, "math_reasoning": 2}
    assert res["suggested_specialty"] == "coding"  # tie -> taxonomy order
    assert res["capabilities"] == ["Python code generation", "Turkish QA"]  # stripped; non-strings dropped
    assert res["recommended_tests"][0] == {"test_type": "code_generation", "why": "Strong coding signal"}
    assert res["recommended_tests"][1] == {"test_type": "constraint_stress", "why": ""}
    assert len(res["recommended_tests"]) == 2  # dict without test_type dropped
    # Judge-call conventions: _create_completion pass-through (convention #3) + stop predicate (#2)
    assert captured["enable_thinking"] is False
    assert captured["temperature"] == 0.0
    assert captured["max_tokens"] == mp.LLM_ANALYSIS_MAX_TOKENS
    assert captured["should_stop"] is stop
    assert captured["messages"][0]["role"] == "system"
    assert res["lang"] == "en"  # default language recorded on the analysis


def test_analyze_model_card_with_llm_tr_rules_and_lang_recorded(monkeypatch):
    """lang=TR -> TDK-strict Turkish system prompt + the analysis records lang=tr."""
    captured: dict = {}

    def fake_create(client, model_name, messages, max_tokens, temperature, enable_thinking,
                    on_chunk=None, should_stop=None):
        captured["messages"] = messages
        payload = {
            "specialty_scores": {"turkish": 3},
            "capabilities": ["Türkçe sohbet"],
            "recommended_tests": [{"test_type": "tr_qa", "why": "Kart Türkçe yetenekleri beyan ediyor."}],
            "summary": "Türkçe odaklı bir model.",
        }
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(
                content=json.dumps(payload, ensure_ascii=False)))]
        )

    _stub_runner(monkeypatch, fake_create)
    res = mp.analyze_model_card_with_llm(
        "# Türkçe model kartı", client=object(), model_name="j", model_id="org/tr", lang="TR"
    )
    assert res is not None
    assert res["lang"] == "tr"  # UI language recorded on the stored analysis
    system = captured["messages"][0]["content"]
    assert "TDK" in system and "Türk Dil Kurumu" in system
    assert "Turkish" in system


def test_analyze_model_card_with_llm_judge_error(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("judge down")

    _stub_runner(monkeypatch, boom)
    assert mp.analyze_model_card_with_llm("readme", client=object(), model_name="j") is None


def test_analyze_model_card_with_llm_unparseable(monkeypatch):
    _stub_runner(monkeypatch, lambda *a, **k: SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="I cannot help with that."))]))
    assert mp.analyze_model_card_with_llm("readme", client=object(), model_name="j") is None


def test_analyze_model_card_with_llm_no_signal(monkeypatch):
    _stub_runner(monkeypatch, lambda *a, **k: SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="{}"))]))
    assert mp.analyze_model_card_with_llm("readme", client=object(), model_name="j") is None


def test_analyze_model_card_with_llm_empty_readme(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("judge must not be called for an empty README")

    _stub_runner(monkeypatch, boom)
    assert mp.analyze_model_card_with_llm("   ", client=object(), model_name="j") is None
    assert mp.analyze_model_card_with_llm(None, client=object(), model_name="j") is None


def test_analyze_and_cache(monkeypatch, cache_path):
    fake_llm = {
        "source": "llm", "model_id": "local-model", "judge_model": "j",
        "specialty_scores": {"coding": 2}, "suggested_specialty": "coding",
        "capabilities": [], "recommended_tests": [], "summary": "s", "analyzed_at": "x",
    }
    monkeypatch.setattr(mp, "analyze_model_card_with_llm", lambda *a, **k: dict(fake_llm))
    p = mp.analyze_and_cache("local-model", "# readme", client=object(), model_name="j", cache_path=cache_path)
    assert p is not None and p["tier"] == 2
    assert p["llm_analysis"] == fake_llm
    stored = mp.get_cached_profile("local-model", cache_path)
    assert stored["tier"] == 2 and stored["llm_analysis"] == fake_llm
    assert stored["llm_analysis_lang"] == "en"                      # default language slot
    assert stored["llm_analyses_by_lang"]["en"] == fake_llm        # (model_id, lang) keying
    # Failure path leaves the cached profile untouched
    monkeypatch.setattr(mp, "analyze_model_card_with_llm", lambda *a, **k: None)
    assert mp.analyze_and_cache("local-model", "# readme", client=object(), model_name="j", cache_path=cache_path) is None
    assert mp.get_cached_profile("local-model", cache_path)["tier"] == 2


def test_analyze_and_cache_keys_results_by_model_and_lang(monkeypatch, cache_path):
    """TR and EN analyses coexist per (model_id, lang) — neither clobbers the other."""
    calls: list[str] = []

    def fake_analyze(readme_text, **kw):
        calls.append(str(kw.get("lang")))
        lang = mp.normalize_lang(kw.get("lang", "en"))
        return {"source": "llm", "model_id": "org/m", "judge_model": "j", "lang": lang,
                "specialty_scores": {"coding": 3}, "suggested_specialty": "coding",
                "capabilities": [], "recommended_tests": [],
                "summary": f"özet-{lang}", "analyzed_at": "x"}

    monkeypatch.setattr(mp, "analyze_model_card_with_llm", fake_analyze)
    mp.analyze_and_cache("org/m", "# readme", client=object(), model_name="j", lang="TR", cache_path=cache_path)
    mp.analyze_and_cache("org/m", "# readme", client=object(), model_name="j", lang="EN", cache_path=cache_path)
    assert calls == ["tr", "en"]  # UI language forwarded (canonically normalized)
    stored = mp.get_cached_profile("org/m", cache_path)
    by_lang = stored["llm_analyses_by_lang"]
    assert set(by_lang) == {"tr", "en"}               # both slots survive
    assert by_lang["tr"]["summary"] == "özet-tr"
    assert by_lang["en"]["summary"] == "özet-en"
    assert stored["llm_analysis_lang"] == "en"        # newest wins the display slot
    assert stored["llm_analysis"] == by_lang["en"]
    # A second TR pass keeps the EN slot intact (a single-slot cache would clobber it)
    mp.analyze_and_cache("org/m", "# readme", client=object(), model_name="j", lang="tr", cache_path=cache_path)
    stored2 = mp.get_cached_profile("org/m", cache_path)
    assert set(stored2["llm_analyses_by_lang"]) == {"tr", "en"}
    assert stored2["llm_analysis_lang"] == "tr"
    assert stored2["llm_analysis"] == stored2["llm_analyses_by_lang"]["tr"]


def test_analyze_and_cache_empty_id_raises(cache_path):
    with pytest.raises(ValueError):
        mp.analyze_and_cache("", "readme", client=object(), model_name="j", cache_path=cache_path)


# --- Fix 2 (2026-12-21): Tier-2 error surfacing + max_completion_tokens compatibility ----------

class _FakeStatusError(Exception):
    """Mimics openai.APIStatusError (carries .status_code)."""

    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.status_code = status_code


MAX_TOKENS_400 = (
    "Error code: 400 - {'error': {'message': \"Unsupported parameter: 'max_tokens' "
    "is not supported with this model. Use 'max_completion_tokens' instead.\"}}"
)


def test_analyze_model_card_with_llm_surfaces_judge_error_reason(monkeypatch):
    """Tier-2 failures carry a concise reason for the UI warning banner (Fix 2)."""

    def boom(*a, **k):
        raise _FakeStatusError(MAX_TOKENS_400)

    _stub_runner(monkeypatch, boom)
    error_out: dict = {}
    res = mp.analyze_model_card_with_llm(
        "# Card", client=object(), model_name="Qwen/Qwen3.5-9B",
        model_id="Qwen/Qwen3.5-9B", error_out=error_out,
    )
    assert res is None
    assert error_out["stage"] == "judge_call"
    assert "max_tokens" in error_out["reason"]
    assert "_FakeStatusError" in error_out["reason"]


def test_analyze_model_card_with_llm_reasons_for_parse_no_signal_and_empty(monkeypatch):
    _stub_runner(monkeypatch, lambda *a, **k: SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="no json here"))]))
    err: dict = {}
    assert mp.analyze_model_card_with_llm("readme", client=object(), model_name="j", error_out=err) is None
    assert err["stage"] == "parse" and "JSON" in err["reason"]

    _stub_runner(monkeypatch, lambda *a, **k: SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="{}"))]))
    err2: dict = {}
    assert mp.analyze_model_card_with_llm("readme", client=object(), model_name="j", error_out=err2) is None
    assert err2["stage"] == "normalize"

    err3: dict = {}
    assert mp.analyze_model_card_with_llm("   ", client=object(), model_name="j", error_out=err3) is None
    assert err3["stage"] == "input"


def test_analyze_and_cache_error_out_passthrough(monkeypatch, cache_path):
    def boom(*a, **k):
        raise RuntimeError("judge down")

    _stub_runner(monkeypatch, boom)
    err: dict = {}
    assert mp.analyze_and_cache(
        "m", "# readme", client=object(), model_name="j", error_out=err, cache_path=cache_path
    ) is None
    assert err["stage"] == "judge_call" and "judge down" in err["reason"]
    assert mp.get_cached_profile("m", cache_path) is None  # failure leaves cache untouched


# --- Reasoning-model headroom (2026-12-21): 3000-token default + EMPTY-content retry ------------
# gpt-6-luna-style reasoning models consume the whole budget on internal thinking
# tokens -> `_create_completion` raises "'...' returned EMPTY content". The Tier-2
# judge call now defaults to 3000 tokens and retries ONCE at a higher ceiling.

def test_llm_analysis_max_tokens_leaves_reasoning_headroom():
    """The default Tier-2 budget must be the reasoning-safe 3000 (was 700)."""
    assert mp.LLM_ANALYSIS_MAX_TOKENS >= 3000
    # The automatic-retry ceiling must be strictly larger than the default budget.
    assert mp.LLM_ANALYSIS_EMPTY_RETRY_MAX_TOKENS > mp.LLM_ANALYSIS_MAX_TOKENS


def test_is_empty_content_error_matches_runner_messages():
    """The retry trigger recognizes both EMPTY-content RuntimeError shapes."""
    assert mp._is_empty_content_error(
        RuntimeError("'gpt-6-luna' returned EMPTY content on all 3 request variants. "
                     "Last attempt -> api: HTTP 200 but EMPTY content (finish_reason=length)."))
    assert mp._is_empty_content_error(
        RuntimeError("'gpt-6-luna' returned EMPTY content (non-streaming, both with and "
                     "without chat_template_kwargs)."))
    assert not mp._is_empty_content_error(RuntimeError("judge down"))
    assert not mp._is_empty_content_error(ValueError("rate limit"))
    assert not mp._is_empty_content_error(None)


def test_analyze_model_card_with_llm_retries_empty_content_with_higher_max_tokens(monkeypatch):
    """EMPTY content (reasoning tokens ate the budget) -> ONE retry at a higher ceiling."""
    calls: list[int] = []

    def fake_create(client, model_name, messages, max_tokens, temperature, enable_thinking,
                    on_chunk=None, should_stop=None):
        calls.append(max_tokens)
        if len(calls) == 1:
            raise RuntimeError(f"'{model_name}' returned EMPTY content on all 3 request variants.")
        payload = {"specialty_scores": {"coding": 2}, "summary": "Reasoning model output."}
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))]
        )

    _stub_runner(monkeypatch, fake_create)
    res = mp.analyze_model_card_with_llm(
        "# Reasoning card", client=object(), model_name="gpt-6-luna", model_id="org/reasoner"
    )
    assert res is not None
    assert res["summary"] == "Reasoning model output."  # the retry's JSON is parsed normally
    assert calls[0] == mp.LLM_ANALYSIS_MAX_TOKENS       # first shot: the (higher) default budget
    assert calls[1] == max(mp.LLM_ANALYSIS_MAX_TOKENS * 2, mp.LLM_ANALYSIS_EMPTY_RETRY_MAX_TOKENS)
    assert calls[1] > calls[0]                          # the retry ceiling is strictly higher


def test_analyze_model_card_with_llm_empty_content_retry_exhausted(monkeypatch):
    """If the retry ALSO returns EMPTY content: give up (None) with the reason surfaced."""
    calls: list[int] = []

    def always_empty(client, model_name, messages, max_tokens, temperature, enable_thinking,
                     on_chunk=None, should_stop=None):
        calls.append(max_tokens)
        raise RuntimeError(f"'{model_name}' returned EMPTY content (non-streaming).")

    _stub_runner(monkeypatch, always_empty)
    err: dict = {}
    assert mp.analyze_model_card_with_llm(
        "readme", client=object(), model_name="gpt-6-luna", error_out=err
    ) is None
    assert len(calls) == 2                        # exactly ONE automatic retry, then give up
    assert calls[1] > calls[0]
    assert err["stage"] == "judge_call"
    assert "EMPTY content" in err["reason"]


def test_analyze_model_card_with_llm_other_errors_are_not_retried(monkeypatch):
    """Only EMPTY content gets the headroom retry — other judge errors fire exactly once."""
    calls: list[int] = []

    def boom(client, model_name, messages, max_tokens, temperature, enable_thinking,
             on_chunk=None, should_stop=None):
        calls.append(max_tokens)
        raise RuntimeError("judge down")

    _stub_runner(monkeypatch, boom)
    err: dict = {}
    assert mp.analyze_model_card_with_llm(
        "readme", client=object(), model_name="j", error_out=err
    ) is None
    assert len(calls) == 1
    assert err["reason"] == "RuntimeError: judge down"


# --- _create_completion max_completion_tokens translation (REAL core.runner) --------------------
# The torch-heavy module is imported lazily inside the tests; the per-test sys.modules stubs
# from _stub_runner are restored by monkeypatch and never leak into these.

class _RecordingCompletions:
    """Fake chat.completions that rejects max_tokens with HTTP 400 until renamed."""

    def __init__(self):
        self.calls: list[dict] = []

    def create(self, **kw):
        self.calls.append(kw)
        if "max_tokens" in kw:
            raise _FakeStatusError(MAX_TOKENS_400)
        if kw.get("stream"):
            def _gen():
                yield SimpleNamespace(
                    choices=[SimpleNamespace(
                        delta=SimpleNamespace(content="ok", reasoning_content=None),
                        finish_reason=None)],
                    usage=None,
                )
            return _gen()
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="ok", reasoning_content=None))],
            usage=SimpleNamespace(completion_tokens=1),
        )


def _fake_client():
    return SimpleNamespace(chat=SimpleNamespace(completions=_RecordingCompletions()))


def test_create_completion_retries_with_max_completion_tokens():
    from core.runner import _create_completion

    client = _fake_client()
    resp = _create_completion(client, "Qwen/Qwen3.5-9B", [{"role": "user", "content": "hi"}], 700, 0.0, False)
    calls = client.chat.completions.calls
    assert len(calls) == 2
    assert "max_tokens" in calls[0] and "max_completion_tokens" not in calls[0]
    assert "max_completion_tokens" in calls[1] and "max_tokens" not in calls[1]
    assert calls[1]["max_completion_tokens"] == 700
    assert resp.choices[0].message.content == "ok"


def test_create_completion_stream_retries_with_max_completion_tokens():
    from core.runner import _create_completion

    client = _fake_client()
    chunks: list[int] = []
    resp = _create_completion(
        client, "m", [{"role": "user", "content": "hi"}], 100, 0.0, False,
        on_chunk=lambda n: chunks.append(n),
    )
    calls = client.chat.completions.calls
    assert len(calls) == 2
    assert "max_completion_tokens" in calls[1] and "max_tokens" not in calls[1]
    assert chunks == [1]
    assert resp.choices[0].message.content == "ok"


def test_is_max_tokens_param_error_only_matches_real_rejections():
    from core.runner import _is_max_tokens_param_error

    assert _is_max_tokens_param_error(_FakeStatusError(MAX_TOKENS_400))
    assert not _is_max_tokens_param_error(_FakeStatusError("Invalid API key", 401))
    assert not _is_max_tokens_param_error(_FakeStatusError("Rate limit", 429))
    assert not _is_max_tokens_param_error(_FakeStatusError("Unsupported parameter: 'temperature'", 400))
    assert not _is_max_tokens_param_error(RuntimeError("max_tokens not supported"))  # no status_code


# --- Fix 3 (2026-12-21): temperature=0.0 rejection ladder (REAL core.runner) ---------------------
# Reasoning models also reject an explicit temperature — "Unsupported value:
# 'temperature' does not support 0.0 with this model. Only the default (1) value is
# supported." (surfaced live right after the max_completion_tokens fix). The shared
# _laddered_create ladder must drop temperature AND keep the max_completion_tokens
# rename, so ONE ladder covers models that reject BOTH parameters.

TEMPERATURE_400 = (
    "Error code: 400 - Unsupported value: 'temperature' does not support 0.0 "
    "with this model. Only the default (1) value is supported."
)


class _RejectingCompletions:
    """Fake chat.completions that rejects max_tokens AND a non-default temperature.

    Mirrors the live reasoning-model gateway: ONE offending parameter is reported
    per 400 (max_tokens first, temperature only after the rename), so the retry
    ladder needs two sequential fixes before it converges. ``_rejection`` is the
    overridable policy hook (see ``_CombinedCompletions`` below); recording stays
    in ``create`` so subclasses never double-count a call.
    """

    def __init__(self):
        self.calls: list[dict] = []

    def _rejection(self, kw: dict) -> Exception | None:
        if "max_tokens" in kw:
            return _FakeStatusError(MAX_TOKENS_400)
        temp = kw.get("temperature")
        if temp is not None and float(temp) != 1:
            return _FakeStatusError(TEMPERATURE_400)
        return None

    def create(self, **kw):
        self.calls.append(kw)
        rej = self._rejection(kw)
        if rej is not None:
            raise rej
        if kw.get("stream"):
            def _gen():
                yield SimpleNamespace(
                    choices=[SimpleNamespace(
                        delta=SimpleNamespace(content="ok", reasoning_content=None),
                        finish_reason=None)],
                    usage=None,
                )
            return _gen()
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="ok", reasoning_content=None))],
            usage=SimpleNamespace(completion_tokens=1),
        )


def _rejecting_client():
    return SimpleNamespace(chat=SimpleNamespace(completions=_RejectingCompletions()))


def test_create_completion_ladder_handles_max_tokens_and_temperature_rejections():
    """Non-streaming: 400(max_tokens) -> 400(temperature) -> success; the final call
    carries max_completion_tokens and NO temperature (server default 1 applies)."""
    from core.runner import _create_completion

    client = _rejecting_client()
    resp = _create_completion(
        client, "gpt-5-mini", [{"role": "user", "content": "hi"}], 700, 0.0, False
    )
    calls = client.chat.completions.calls
    assert len(calls) == 3
    # step 1: canonical payload rejected on max_tokens (temperature still sent)
    assert "max_tokens" in calls[0] and "max_completion_tokens" not in calls[0]
    assert calls[0].get("temperature") == 0.0
    # step 2: token param renamed, but temperature=0.0 is rejected next
    assert "max_completion_tokens" in calls[1] and "max_tokens" not in calls[1]
    assert calls[1].get("temperature") == 0.0
    # step 3: temperature dropped entirely -> server uses its default (1)
    assert "temperature" not in calls[2]
    assert calls[2]["max_completion_tokens"] == 700
    assert resp.choices[0].message.content == "ok"


def test_create_completion_stream_ladder_handles_max_tokens_and_temperature_rejections():
    """Streaming path runs the SAME ladder: final variant omits temperature."""
    from core.runner import _create_completion

    client = _rejecting_client()
    chunks: list[int] = []
    resp = _create_completion(
        client, "gpt-5-mini", [{"role": "user", "content": "hi"}], 100, 0.0, False,
        on_chunk=lambda n: chunks.append(n),
    )
    calls = client.chat.completions.calls
    assert len(calls) == 3
    assert "max_completion_tokens" in calls[1] and "max_tokens" not in calls[1]
    assert calls[1].get("temperature") == 0.0
    assert "temperature" not in calls[2]
    assert calls[2]["max_completion_tokens"] == 100
    assert all("stream" in c for c in calls)  # streaming preserved on every retry
    assert chunks == [1]
    assert resp.choices[0].message.content == "ok"


def test_create_completion_combined_param_400_fixed_in_single_retry():
    """A gateway complaining about BOTH params in ONE 400 is fixed in ONE retry."""
    from core.runner import _create_completion

    class _CombinedCompletions(_RejectingCompletions):
        def _rejection(self, kw: dict) -> Exception | None:
            if "max_tokens" in kw and kw.get("temperature") is not None:
                return _FakeStatusError(
                    "Error code: 400 - Unsupported value: 'temperature' does not support "
                    "0.0 with this model. Only the default (1) value is supported. "
                    "Unsupported parameter: 'max_tokens' is not supported with this model. "
                    "Use 'max_completion_tokens' instead."
                )
            return super()._rejection(kw)

    client = SimpleNamespace(chat=SimpleNamespace(completions=_CombinedCompletions()))
    resp = _create_completion(
        client, "m", [{"role": "user", "content": "hi"}], 500, 0.0, False
    )
    calls = client.chat.completions.calls
    assert len(calls) == 2
    assert "temperature" not in calls[1] and "max_tokens" not in calls[1]
    assert calls[1]["max_completion_tokens"] == 500
    assert resp.choices[0].message.content == "ok"


def test_is_temperature_param_error_only_matches_real_rejections():
    from core.runner import _is_temperature_param_error

    assert _is_temperature_param_error(_FakeStatusError(TEMPERATURE_400))
    assert _is_temperature_param_error(_FakeStatusError("Unsupported value: 'temperature'", 400))
    assert _is_temperature_param_error(_FakeStatusError("'temperature' does not support 0.0", 400))
    assert _is_temperature_param_error(_FakeStatusError("Unsupported parameter: 'temperature'", 400))
    assert not _is_temperature_param_error(_FakeStatusError(MAX_TOKENS_400))  # max_tokens issue only
    assert not _is_temperature_param_error(_FakeStatusError("Invalid API key", 401))
    assert not _is_temperature_param_error(_FakeStatusError("Rate limit", 429))
    assert not _is_temperature_param_error(_FakeStatusError("temperature is a fine parameter", 400))  # no complaint
    assert not _is_temperature_param_error(RuntimeError(TEMPERATURE_400))  # no status_code
