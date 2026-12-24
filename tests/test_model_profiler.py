"""Unit tests for core/model_profiler.py (Eval Lab — Step 2, Pillar 2).

Everything runs OFFLINE: HF network calls and judge completions are mocked with
monkeypatch (the torch-heavy ``core.runner`` is stubbed via ``sys.modules``), GGUF
header reads are stubbed at module level, and caches point at ``tmp_path``. The
real ``assets/model_taxonomy.json`` is exercised as a read-only integration check
(it ships with the repo and must stay consistent with the profiler's contract).
"""
from __future__ import annotations

import errno
import json
import struct
import sys
import types
import urllib.error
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


@pytest.fixture(autouse=True)
def _clear_hub_lookup_caches():
    """Isolate EVERY test in this module from the session-scoped Hub lookup caches (2026-12-23).

    ``resolve_hf_repo_for_gguf`` / ``fetch_readme_text`` memoize their outcomes in the
    module-level ``_GGUF_REPO_CACHE`` / ``_README_TEXT_CACHE`` for the lifetime of the
    process; without this hook, a cached entry from one test would silently satisfy — or
    mask — the next test's stubs. Cleared before AND after each test so the suite is
    order-independent in both directions.
    """
    mp.clear_hub_lookup_caches()
    yield
    mp.clear_hub_lookup_caches()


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


# --- Hugging Face repo discovery for LOCAL GGUF files (2026-12-23) --------------------------------
# A locally downloaded quant (``models/KTS-Bilge-9B-Sohbet-Q8_0.gguf``) carries no ``org/``
# prefix, so ``is_hf_repo_id`` treated it as purely offline and the whole Hub half of the
# evidence (``README.md`` / tags / languages) stayed unreachable — even though its official
# repo (``AlperKTS/KTS-Bilge-9B-Sohbet-GGUF``) ships a rich model card. ``resolve_hf_repo_for_gguf``
# closes that gap: the GGUF header's ``general.repo_url`` / ``general.url`` first (authoritative,
# zero network), then a quant-stripped Hub search over ``gguf_search_stems``; ``profile_model``
# then ingests that repo's README/tags for a local-GGUF profile — WITHOUT ever moving the
# cache key off the file name.
#
# OFFLINE and HERMETIC by construction: the module's single network primitive
# (``mp._hf_api_json``) is monkeypatched everywhere, and every GGUF header is SYNTHETIC
# (built byte-exact under ``tmp_path``) — this suite never reads the real multi-GB quants
# under ``models/`` and never opens a socket.

_HUB_REPO = "AlperKTS/KTS-Bilge-9B-Sohbet-GGUF"
_GGUF_NAME = "KTS-Bilge-9B-Sohbet-Q8_0.gguf"
_HUB_README = (
    "# KTS-Bilge-9B-Sohbet-GGUF\n\n"
    "Türkçe sohbet asistanı — Qwen2 tabanlı 9B model.\n"
    "Benchmarklar: MMLU-TR, Turkish MMLU, GSM8K, HumanEval.\n"
)
_HUB_METADATA = {
    "tags": ["turkish", "chat", "mmlu-tr", "code-generation"],
    "language": ["tr", "en"],
    "pipeline_tag": "text-generation",
}


# --- (1) gguf_search_stems: quant-peeled Hub search stems ------------------------------------------

@pytest.mark.parametrize(
    ("file_name", "stem", "bare"),
    [
        # the quants actually shipped under ``models/`` + the Unsloth XL packaging tag
        ("KTS-Bilge-9B-Sohbet-Q8_0.gguf", "KTS-Bilge-9B-Sohbet", "KTS-Bilge-9B-Sohbet-Q8_0"),
        ("KTS-Bilge-9B-Sohbet-Q5_K_M.gguf", "KTS-Bilge-9B-Sohbet", "KTS-Bilge-9B-Sohbet-Q5_K_M"),
        ("KTS-Bilge-9B-Sohbet-UD-Q5_K_XL.gguf", "KTS-Bilge-9B-Sohbet", "KTS-Bilge-9B-Sohbet-UD-Q5_K_XL"),
        # precision labels peel too; the widest stem stays as the second candidate
        ("KTS-Bilge-9B-Sohbet-BF16.gguf", "KTS-Bilge-9B-Sohbet", "KTS-Bilge-9B-Sohbet-BF16"),
        ("Qwen3-8B-IQ4_XS.gguf", "Qwen3-8B", "Qwen3-8B-IQ4_XS"),
        # IDENTITY tokens survive the peel (only quant / packaging tokens are dropped)
        ("KTS-Bilge-9B-Sohbet-Instruct-Q8_0.gguf", "KTS-Bilge-9B-Sohbet-Instruct",
         "KTS-Bilge-9B-Sohbet-Instruct-Q8_0"),
        ("KTS-Bilge-9B-Sohbet-DPO-Q8_0.gguf", "KTS-Bilge-9B-Sohbet-DPO", "KTS-Bilge-9B-Sohbet-DPO-Q8_0"),
    ],
)
def test_gguf_search_stems_peel_quantization_suffixes(file_name, stem, bare):
    """Trailing quant/precision tokens peel off; the widest stem stays as 2nd candidate.

    ``[stem, bare]`` is the search ladder: ``resolve_hf_repo_for_gguf`` queries
    ``<stem>-GGUF`` first, then ``<stem>``, then the same two shapes of ``bare``.
    """
    assert mp.gguf_search_stems(file_name) == [stem, bare]
    # the widest (quant-stripped) stem leads; the bare name stays as the fallback candidate
    assert bare.startswith(f"{stem}-") and bare != stem
    assert len(stem) >= mp.HF_SEARCH_MIN_STEM_LEN  # every emitted stem clears the search floor


def test_gguf_search_stems_are_separator_agnostic():
    """Windows backslashes / POSIX paths / relative paths / bare names -> SAME stems."""
    expected = ["KTS-Bilge-9B-Sohbet", "KTS-Bilge-9B-Sohbet-Q8_0"]
    for form in (
        _GGUF_NAME,
        r"C:\Users\dev\projects\models\KTS-Bilge-9B-Sohbet-Q8_0.gguf",
        r"..\models\KTS-Bilge-9B-Sohbet-Q8_0.gguf",
        "/home/dev/projects/models/KTS-Bilge-9B-Sohbet-Q8_0.gguf",
        f"models/{_GGUF_NAME}",
        f"  {_GGUF_NAME}  ",
    ):
        assert mp.gguf_search_stems(form) == expected, form
    # the extension match is case-insensitive (some downloaders keep an upper-case suffix)
    assert mp.gguf_search_stems("KTS-Bilge-9B-Sohbet-Q8_0.GGUF")[:1] == ["KTS-Bilge-9B-Sohbet"]


def test_gguf_search_stems_junk_yields_no_stems():
    """Junk in -> ``[]`` out: never raises, and a search on junk would be pure noise."""
    for junk in ("", "   ", None, ".gguf", "  .GGUF  ", "models/.gguf", "Q.gguf", "abc.gguf",
                 123, [], {}):
        assert mp.gguf_search_stems(junk) == [], junk
    # ``HF_SEARCH_MIN_STEM_LEN`` (4) is the floor: a bare quant token is all there is,
    # so it is kept (searching "Q8_0" beats searching nothing) — one char shorter is junk.
    assert mp.gguf_search_stems("Q8_0.gguf") == ["Q8_0"]
    assert mp.gguf_search_stems("Q4.gguf") == []


# --- (2) synthetic GGUF v3 headers: repo_url stamped AFTER a giant tokenizer array -----------------
# The production header walk must survive the FLAT string arrays a real converter bakes in
# (``tokenizer.ggml.tokens`` is 144k entries in the 9.6 GB reference quant). These fixtures
# reproduce the hard case SYNTHETICALLY: a ~70k-entry STRING array (~1.6 MB — several 512 KiB
# buffered-chunk refills, with entries straddling those boundaries) placed BEFORE
# ``general.repo_url`` / ``general.url``, so a walker that drifts by even ONE byte over the
# arrays fails on every KV that follows them.

_GGUF_READ_CHUNK = 512 * 1024  # ``_gguf_header_string_meta``'s buffered chunk size
_GGUF_TOKEN_COUNT = 70_000     # ~1.6 MB of STRING array -> multiple chunk refills
_GGUF_MERGE_COUNT = 5_000
_LATE_TEMPLATE = "{% for message in messages %}{{ '<|im_start|>' + message.role }}\n"


def _synthetic_vocab(count: int = _GGUF_TOKEN_COUNT) -> list[str]:
    """Varying-length vocabulary (uniform entries would never straddle a chunk boundary)."""
    return [f"tok{i:06d}" + "x" * (i % 24) for i in range(count)]


def _gguf_kv_str(key: str, value: str) -> bytes:
    """One GGUF KV pair: key STRING + vtype 8 (STRING) + value STRING."""
    kb, vb = key.encode("utf-8"), value.encode("utf-8")
    return struct.pack("<Q", len(kb)) + kb + struct.pack("<I", 8) + struct.pack("<Q", len(vb)) + vb


def _gguf_kv_u32(key: str, value: int) -> bytes:
    """One GGUF KV pair: key STRING + vtype 4 (UINT32) + little-endian uint32."""
    kb = key.encode("utf-8")
    return struct.pack("<Q", len(kb)) + kb + struct.pack("<I", 4) + struct.pack("<I", value)


def _gguf_kv_str_array(key: str, values: list[str]) -> bytes:
    """GGUF ARRAY KV (vtype 9) of ``len(values)`` FLAT strings (uint64 length + bytes each)."""
    kb = key.encode("utf-8")
    head = struct.pack("<Q", len(kb)) + kb + struct.pack("<I", 9) + struct.pack("<IQ", 8, len(values))
    return head + b"".join(struct.pack("<Q", len(v.encode("utf-8"))) + v.encode("utf-8") for v in values)


def _build_synthetic_gguf(
    path: Path,
    *,
    repo_url: str | None = None,
    url: str | None = None,
    token_count: int = _GGUF_TOKEN_COUNT,
    merge_count: int = _GGUF_MERGE_COUNT,
    trailer: bytes = b"TENSOR-DATA" + b"\x00" * 56,
) -> dict:
    """Write a SYNTHETIC GGUF v3 file and return its exact byte layout.

    KV order mirrors a real converter's output: identity/architecture scalars, the GIANT
    ``tokenizer.ggml.tokens`` STRING array, a second (``merges``) string array, and ONLY
    THEN ``general.repo_url`` / ``general.url`` plus one late KV. The returned layout maps
    every KV — and both array PAYLOADS — to its byte range, so a test can prove the array
    crossed the reader's 512 KiB chunk boundaries and still landed exactly on the KVs after.
    """
    entries: list[tuple[str, bytes]] = [
        ("general.name", _gguf_kv_str("general.name", "KTS-Bilge-9B-Sohbet")),
        ("general.architecture", _gguf_kv_str("general.architecture", "qwen2")),
        ("general.layer_count", _gguf_kv_u32("general.layer_count", 48)),
        ("tokenizer.ggml.tokens", _gguf_kv_str_array("tokenizer.ggml.tokens", _synthetic_vocab(token_count))),
        ("tokenizer.ggml.merges", _gguf_kv_str_array(
            "tokenizer.ggml.merges", [f"{i % 997} {i % 991}" for i in range(merge_count)])),
    ]
    if repo_url is not None:
        entries.append(("general.repo_url", _gguf_kv_str("general.repo_url", repo_url)))
    if url is not None:
        entries.append(("general.url", _gguf_kv_str("general.url", url)))
    entries.append(("tokenizer.chat_template", _gguf_kv_str("tokenizer.chat_template", _LATE_TEMPLATE)))

    preamble = 4 + struct.calcsize("<IQQ")  # magic + version(3) + tensor_count + kv_count
    body, spans = b"", {}
    pos = preamble
    for key, blob in entries:
        spans[key] = (pos, pos + len(blob))
        pos += len(blob)
        body += blob
    kv_end = pos

    def _payload_span(key: str) -> tuple[int, int]:
        """Byte range of an ARRAY KV's payload (past key + vtype + elem_type + count)."""
        start, end = spans[key]
        return start + 8 + len(key) + 4 + 12, end

    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, len(entries)) + body + trailer)
    return {
        "preamble": preamble,
        "kv": spans,
        "payloads": {k: _payload_span(k) for k in ("tokenizer.ggml.tokens", "tokenizer.ggml.merges")},
        "kv_end": kv_end,
        "size": kv_end + len(trailer),
        "trailer": trailer,
    }


@pytest.fixture(scope="module")
def big_synthetic_gguf(tmp_path_factory) -> tuple[Path, dict]:
    """The ~1.6 MB synthetic GGUF, built ONCE per module (it is this file's big fixture)."""
    path = tmp_path_factory.mktemp("gguf") / _GGUF_NAME
    repo_url = f"https://huggingface.co/{_HUB_REPO}"
    return path, _build_synthetic_gguf(path, repo_url=repo_url, url=repo_url)


def test_repo_id_from_gguf_header_reads_url_stamped_after_giant_token_array(big_synthetic_gguf):
    """Header-only repo recovery across a chunk-crossing STRING array (2026-12-23).

    ``general.repo_url`` / ``general.url`` sit AFTER a ~70k-entry ``tokenizer.ggml.tokens``
    STRING array (~1.6 MB, several 512 KiB refills, entries straddling the boundaries) and
    after a second ``merges`` array — the shape that broke the first "read every length
    prefix, then seek past the total" walk. The contract: the repo id comes back AND every
    KV around/after the arrays parses byte-exact (exact stream alignment).
    """
    path, layout = big_synthetic_gguf
    assert path.stat().st_size == layout["size"]  # the fixture is exactly what we think it is

    # (a) the array is GENUINELY huge: it spans several 512 KiB reader chunks and
    #     individual entries straddle those chunk boundaries.
    p0, p1 = layout["payloads"]["tokenizer.ggml.tokens"]
    assert p1 - p0 > _GGUF_READ_CHUNK
    boundaries = [p0 + k * _GGUF_READ_CHUNK for k in range(1, (p1 - p0) // _GGUF_READ_CHUNK + 1)]
    cursor, straddles = p0, 0
    for tok in _synthetic_vocab():
        end = cursor + 8 + len(tok.encode("utf-8"))
        straddles += sum(1 for b in boundaries if cursor < b < end)
        cursor = end
    assert cursor == p1  # the builder's math and the payload span agree
    assert straddles >= 2, "the vocab must cross the reader's chunk boundaries to be a real test"
    assert layout["kv"]["general.repo_url"][0] > p1  # ... and repo_url sits AFTER them

    # (b) THE contract: the repo id is recovered from a header whose arrays come first.
    assert mp._repo_id_from_gguf_header(path) == _HUB_REPO

    # (c) exact stream alignment: EVERY KV before/after the arrays parses byte-exact.
    #     A one-byte drift over the arrays would corrupt the key lengths and lose these.
    meta = mp._gguf_header_string_meta(
        path, ("general.architecture", "general.repo_url", "general.url", "tokenizer.chat_template")
    )
    assert meta == {
        "general.architecture": "qwen2",
        "general.repo_url": f"https://huggingface.co/{_HUB_REPO}",
        "general.url": f"https://huggingface.co/{_HUB_REPO}",
        "tokenizer.chat_template": _LATE_TEMPLATE,
    }


def test_repo_id_from_gguf_header_degrades_on_junk_and_truncation(tmp_path):
    """Non-GGUF / missing / truncated headers degrade to "" — they never raise (convention #8)."""
    junk = tmp_path / "not-a-model.bin"
    junk.write_bytes(b"NOTGGUF" + b"\x00" * 64)
    assert mp._repo_id_from_gguf_header(junk) == ""
    assert mp._gguf_header_string_meta(junk, mp._GGUF_REPO_URL_KEYS) == {}
    assert mp._repo_id_from_gguf_header(tmp_path / "missing.gguf") == ""  # absent file
    assert mp._repo_id_from_gguf_header("") == ""  # junk input
    assert mp._gguf_header_string_meta(tmp_path, mp._GGUF_REPO_URL_KEYS) == {}  # a DIRECTORY
    assert mp._gguf_header_string_meta(junk, ()) == {}  # nothing wanted -> no read at all

    # Truncated INSIDE the giant array -> the walk keeps whatever it parsed ({} here).
    big = tmp_path / _GGUF_NAME
    _build_synthetic_gguf(big, repo_url=f"https://huggingface.co/{_HUB_REPO}",
                          token_count=4_096, merge_count=0)
    cut = tmp_path / "cut.gguf"
    cut.write_bytes(big.read_bytes()[:4_096])
    assert mp._repo_id_from_gguf_header(cut) == ""
    assert mp._gguf_header_string_meta(cut, mp._GGUF_REPO_URL_KEYS) == {}


# --- (3) resolve_hf_repo_for_gguf: header first, Hub search second, None when offline -------------

def _search_leg_only(monkeypatch) -> None:
    """Force the SEARCH leg (no on-disk file to probe) — hermetic regardless of the cwd."""
    monkeypatch.setattr(mp, "_repo_id_from_gguf_header", lambda path: "")


def test_resolve_hf_repo_for_gguf_finds_the_official_repo_via_hub_search(monkeypatch):
    """Quant-stripped Hub search: the repo that SHIPS the file outranks a name-only mirror."""
    calls: list[tuple[str, dict]] = []

    def fake_api(url, *, params=None, hf_token=None, timeout=None):
        calls.append((url, dict(params or {})))
        if (params or {}).get("search") == "KTS-Bilge-9B-Sohbet-GGUF":
            return [
                # a name-only mirror: hugely popular, but it ships NO gguf at all
                {"id": "mirror-of/KTS-Bilge-9B-Sohbet-GGUF-copy", "downloads": 9_000, "likes": 300,
                 "siblings": [{"rfilename": "README.md"}]},
                # the OFFICIAL repo: it actually ships this exact quant
                {"id": _HUB_REPO, "downloads": 1_234, "likes": 42,
                 "siblings": [{"rfilename": "README.md"}, {"rfilename": _GGUF_NAME},
                              {"rfilename": "KTS-Bilge-9B-Sohbet-Q4_K_M.gguf"}]},
            ]
        return []

    monkeypatch.setattr(mp, "_hf_api_json", fake_api)
    _search_leg_only(monkeypatch)
    assert mp.resolve_hf_repo_for_gguf(_GGUF_NAME) == _HUB_REPO
    # Exactly ONE round-trip: the "<stem>-GGUF" query already settles it (no bare-stem retry).
    assert calls == [(mp.HF_API_MODELS_URL,
                      {"search": "KTS-Bilge-9B-Sohbet-GGUF", "limit": mp.HF_SEARCH_LIMIT,
                       "expand[]": "siblings"})]


def test_resolve_hf_repo_for_gguf_detail_fetches_hits_that_carry_no_file_list(monkeypatch):
    """``expand[]=siblings`` unsupported -> the detail endpoint rescues the exact-file match."""
    calls: list[str] = []

    def fake_api(url, *, params=None, hf_token=None, timeout=None):
        calls.append(url)
        if url == mp.HF_API_MODELS_URL:  # the SEARCH response carries no file list at all
            return [{"id": _HUB_REPO, "downloads": 7, "likes": 2}]
        if url.endswith(f"/{_HUB_REPO}"):  # the DETAIL response does
            return {"id": _HUB_REPO, "siblings": [{"rfilename": _GGUF_NAME}]}
        return None

    monkeypatch.setattr(mp, "_hf_api_json", fake_api)
    _search_leg_only(monkeypatch)
    assert mp.resolve_hf_repo_for_gguf(_GGUF_NAME) == _HUB_REPO
    assert calls == [mp.HF_API_MODELS_URL, f"{mp.HF_API_MODELS_URL}/{_HUB_REPO}"]


def test_resolve_hf_repo_for_gguf_passes_repo_ids_through_without_any_probe(monkeypatch):
    """Idempotent by contract: an ``org/repo`` id is returned as-is, probing nothing."""
    calls: list[str] = []
    monkeypatch.setattr(mp, "_hf_api_json", lambda url, **kw: calls.append(url))
    monkeypatch.setattr(
        mp, "_repo_id_from_gguf_header", lambda path: calls.append(f"header:{path}") or ""
    )
    assert mp.resolve_hf_repo_for_gguf(_HUB_REPO) == _HUB_REPO
    assert mp.resolve_hf_repo_for_gguf(f"  {_HUB_REPO}  ") == _HUB_REPO
    assert calls == []  # neither a header probe nor a search
    for junk in ("", "   ", None):
        assert mp.resolve_hf_repo_for_gguf(junk) is None, junk
    assert calls == []


def test_resolve_hf_repo_for_gguf_prefers_the_gguf_header_over_a_search(monkeypatch, tmp_path):
    """A stamped ``general.repo_url`` short-circuits the Hub search entirely (zero network)."""
    path = tmp_path / _GGUF_NAME
    _build_synthetic_gguf(path, repo_url=f"https://huggingface.co/{_HUB_REPO}",
                          token_count=64, merge_count=8)
    calls: list[str] = []
    monkeypatch.setattr(mp, "_hf_api_json", lambda url, **kw: calls.append(url))
    assert mp.resolve_hf_repo_for_gguf(str(path)) == _HUB_REPO
    assert calls == []  # the header is authoritative: no round-trip is spent on it

    # ``general.url`` alone is enough (fallback key), and a URL carrying extra path
    # segments ("/tree/main") still yields the bare org/repo.
    other = tmp_path / "only-url.gguf"
    _build_synthetic_gguf(other, url=f"https://huggingface.co/{_HUB_REPO}/tree/main",
                          token_count=8, merge_count=0)
    assert mp._repo_id_from_gguf_header(other) == _HUB_REPO
    assert mp.resolve_hf_repo_for_gguf(str(other)) == _HUB_REPO
    assert calls == []


def test_resolve_hf_repo_for_gguf_is_none_when_offline_or_unmatched(monkeypatch):
    """Offline / raising transport / unmatched hits / stemless names all -> ``None``.

    Each phase re-stubs the transport, so the session cache is cleared between phases:
    without that, the ``None`` memoized by phase (a) would silently satisfy — and mask
    the stubs of — phases (b)/(c). Every assert below must exercise what it claims.
    """
    _search_leg_only(monkeypatch)

    # (a) OFFLINE: the single network primitive degrades to None for every query.
    monkeypatch.setattr(mp, "_hf_api_json", lambda url, **kw: None)
    assert mp.resolve_hf_repo_for_gguf(_GGUF_NAME) is None
    mp.clear_hub_lookup_caches()  # phase isolation: the memoized None must not mask what follows

    # (b) a transport that RAISES is contained too — discovery is never a failure mode.
    def _reset(url, **kw):
        raise ConnectionResetError("hub unreachable")

    monkeypatch.setattr(mp, "_hf_api_json", _reset)
    assert mp.resolve_hf_repo_for_gguf(_GGUF_NAME) is None
    mp.clear_hub_lookup_caches()

    # (c) UNMATCHED: hits that never clear the acceptance floor. Popularity alone is
    #     capped BELOW it, so a substring coincidence can never masquerade as an answer.
    monkeypatch.setattr(mp, "_hf_api_json", lambda url, **kw: [
        {"id": "random-user/completely-different-model", "downloads": 1_000_000, "likes": 9_999,
         "siblings": [{"rfilename": "README.md"}]},
        {"id": "someone/else", "downloads": "not-a-number", "likes": None},
    ])
    assert mp.resolve_hf_repo_for_gguf(_GGUF_NAME) is None
    mp.clear_hub_lookup_caches()

    # (d) a name with no usable stem never spends a round-trip at all.
    calls: list[str] = []
    monkeypatch.setattr(mp, "_hf_api_json", lambda url, **kw: calls.append(url))
    assert mp.resolve_hf_repo_for_gguf(".gguf") is None
    assert calls == []


# --- (4) profile_model: opt-in Hub ingestion, cache keyed by the GGUF FILE NAME -------------------

def _stub_hub_evidence(monkeypatch, repo: str = _HUB_REPO) -> dict[str, list]:
    """Route the three network entry points to recorders; returns the recorded calls."""
    calls: dict[str, list] = {"resolve": [], "meta": [], "readme": []}
    monkeypatch.setattr(
        mp, "resolve_hf_repo_for_gguf",
        lambda target, hf_token=None: (calls["resolve"].append(str(target)), repo)[1],
    )
    monkeypatch.setattr(
        mp, "fetch_hf_metadata",
        lambda repo_id, hf_token=None: (calls["meta"].append(repo_id), dict(_HUB_METADATA))[1],
    )
    monkeypatch.setattr(
        mp, "fetch_readme_text",
        lambda repo_id, hf_token=None: (calls["readme"].append(repo_id), _HUB_README)[1],
    )
    return calls


def test_profile_model_local_gguf_ingests_hub_evidence_but_caches_under_the_file_name(
    cache_path, monkeypatch
):
    """``allow_network=True``: a local GGUF ingests its repo's README/tags, cache key = FILE NAME."""
    calls = _stub_hub_evidence(monkeypatch)
    p = mp.profile_model(_GGUF_NAME, cache_path=cache_path, allow_network=True,
                         use_local_hf_cache=False)

    assert calls["resolve"] == [_GGUF_NAME]  # discovery ran for the FILE ...
    assert calls["meta"] == calls["readme"] == [_HUB_REPO]  # ... whose Hub evidence was ingested
    assert p["model_id"] == _GGUF_NAME
    assert p["hf_repo"] == _HUB_REPO  # provenance of the evidence — never a cache key
    assert p["hf_languages"] == ["tr", "en"]
    assert {"name", "hf", "readme"} <= set(p["evidence_sources"])
    assert p["specialty"] == "turkish"
    cache = mp.load_profile_cache(cache_path)
    assert list(cache) == [_GGUF_NAME]  # THE cache key stays the GGUF file name
    assert cache[_GGUF_NAME]["hf_repo"] == _HUB_REPO


def test_profile_model_local_gguf_discovery_target_is_the_gguf_path_argument(
    cache_path, monkeypatch, tmp_path
):
    """With ``gguf_path=`` set, THAT file is the discovery target (not the bare model id)."""
    calls = _stub_hub_evidence(monkeypatch)
    gguf_arg = tmp_path / "KTS-Bilge-9B-Sohbet-Q4_K_M.gguf"  # absent on disk: no header to read
    p = mp.profile_model("my-local-quant", gguf_path=gguf_arg, cache_path=cache_path,
                         allow_network=True, use_local_hf_cache=False)
    assert calls["resolve"] == [str(gguf_arg)]
    assert calls["meta"] == calls["readme"] == [_HUB_REPO]
    assert p["hf_repo"] == _HUB_REPO
    assert "my-local-quant" in mp.load_profile_cache(cache_path)


def test_profile_model_local_gguf_hub_discovery_is_opt_in(cache_path, monkeypatch):
    """``allow_network=False`` (the default): NO discovery, NO Hub evidence, no error."""
    def _boom(*args, **kwargs):
        raise AssertionError("Hub discovery must not run without allow_network=True")

    monkeypatch.setattr(mp, "resolve_hf_repo_for_gguf", _boom)
    monkeypatch.setattr(mp, "fetch_hf_metadata", _boom)
    monkeypatch.setattr(mp, "fetch_readme_text", _boom)
    monkeypatch.setattr(mp, "_hf_snapshot_dir", _boom)

    p = mp.profile_model(_GGUF_NAME, cache_path=cache_path, refresh=True, use_local_hf_cache=False)
    assert "hf_repo" not in p
    assert p["hf_languages"] == []
    assert p["evidence_sources"] == ["name"]  # name-only, like every other offline GGUF
    assert list(mp.load_profile_cache(cache_path)) == [_GGUF_NAME]


# --- Transient network resets: bounded retries in the three Hub fetch primitives (2026-12-23/24) ----
# Windows drops occasional TCP resets against huggingface.co mid-flight (WinError 10054,
# "Varolan bir bağlantı uzaktaki bir ana bilgisayar tarafından zorla kapatıldı" = "Connection
# aborted."). The raw fault surfaces WRAPPED by requests — requests.exceptions.ConnectionError is
# an OSError but NOT a built-in ConnectionError — so ``_is_transient_network_error`` must unwrap
# the args/__cause__/__context__/.error chain. All three primitives (_hf_api_json / fetch_readme_text
# / fetch_hf_metadata — the last joined on 2026-12-24 after the live terminal showed its single
# attempt dying on the same fault the other two recovered from) retry a bounded number of times
# (HF_HTTP_MAX_ATTEMPTS total, backoff HF_HTTP_RETRY_BACKOFF_SEC * attempt) and still degrade to
# None — convention #8. OFFLINE and hermetic: requests.get / HfApi are
# monkeypatched, time.sleep is recorded (never really waits), and no socket is opened.


def _win_conn_reset_10054() -> ConnectionResetError:
    """The exact live fault: ConnectionResetError(10054) with the Turkish Windows message."""
    return ConnectionResetError(
        10054,
        "Varolan bir bağlantı uzaktaki bir ana bilgisayar tarafından zorla kapatıldı",
        None,
        10054,
        None,
    )


def _wrapped_like_requests(reset: Exception) -> Exception:
    """Re-create the captured terminal line structurally: requests re-raises the raw socket
    fault as its own ConnectionError wrapping urllib3's ProtocolError, so str() is exactly
    ``('Connection aborted.', ConnectionResetError(10054, ...))`` and the fault sits in args."""
    import requests
    from urllib3.exceptions import ProtocolError

    return requests.exceptions.ConnectionError(ProtocolError("Connection aborted.", reset))


def _http_response(status_code: int = 200, payload=None, text: str = "") -> SimpleNamespace:
    return SimpleNamespace(status_code=status_code, json=lambda: payload, text=text)


def _record_sleeps(monkeypatch) -> list[float]:
    """Record backoff sleeps instead of really waiting (fast + deterministic suite)."""
    delays: list[float] = []
    monkeypatch.setattr(mp.time, "sleep", delays.append)
    return delays


def test_is_transient_network_error_classification():
    """The classifier: resets / timeouts / URLErrors / errno-10054 — INCLUDING wrapped faults."""
    reset = _win_conn_reset_10054()
    assert mp._is_transient_network_error(reset)                       # built-in ConnectionResetError
    assert mp._is_transient_network_error(TimeoutError("read timed out"))  # py3.10: socket.timeout
    assert mp._is_transient_network_error(urllib.error.URLError(reset))
    assert mp._is_transient_network_error(OSError(10054, "WSAECONNRESET"))  # raw, untyped errno
    assert mp._is_transient_network_error(_wrapped_like_requests(reset))    # the live wrapper form
    # deterministic faults are NOT transient: no point burning retries on them
    assert not mp._is_transient_network_error(OSError(errno.ENOSPC, "disk full"))
    assert not mp._is_transient_network_error(ValueError("Expecting value: line 1 column 1"))
    assert not mp._is_transient_network_error(Exception("boom"))


def test_hf_api_json_retries_transient_reset_then_succeeds(monkeypatch):
    """Recovery: attempt #1 raises ConnectionResetError(10054) -> attempt #2 parses the JSON."""
    import requests

    delays = _record_sleeps(monkeypatch)
    calls: list[str] = []

    def fake_get(url, **kwargs):
        calls.append(url)
        if len(calls) == 1:
            raise _win_conn_reset_10054()
        return _http_response(payload={"id": "org/repo", "tags": ["code-generation"]})

    monkeypatch.setattr(requests, "get", fake_get)
    out = mp._hf_api_json(f"{mp.HF_API_MODELS_URL}/org/repo", params={"expand[]": "siblings"})
    assert out == {"id": "org/repo", "tags": ["code-generation"]}
    assert calls == [f"{mp.HF_API_MODELS_URL}/org/repo"] * 2  # exactly ONE retry, same URL
    assert delays == [pytest.approx(mp.HF_HTTP_RETRY_BACKOFF_SEC)]  # 0.35s * attempt(1)


def test_hf_api_json_retries_the_wrapped_live_connection_error(monkeypatch):
    """The captured terminal fault — requests' ConnectionError('Connection aborted.',
    ConnectionResetError(10054, ...)) — is transient THROUGH what it wraps."""
    import requests

    delays = _record_sleeps(monkeypatch)
    calls: list[str] = []

    def fake_get(url, **kwargs):
        calls.append(url)
        if len(calls) == 1:
            raise _wrapped_like_requests(_win_conn_reset_10054())
        return _http_response(payload=[{"id": "org/repo"}])

    monkeypatch.setattr(requests, "get", fake_get)
    assert mp._hf_api_json(mp.HF_API_MODELS_URL, params={"search": "x"}) == [{"id": "org/repo"}]
    assert len(calls) == 2
    assert delays == [pytest.approx(mp.HF_HTTP_RETRY_BACKOFF_SEC)]


def test_hf_api_json_gives_up_after_max_attempts_and_never_raises(monkeypatch):
    """Bounded retries: exactly HF_HTTP_MAX_ATTEMPTS tries, 0.35s then 0.70s backoff, then None."""
    import requests

    delays = _record_sleeps(monkeypatch)
    calls: list[str] = []

    def fake_get(url, **kwargs):
        calls.append(url)
        raise ConnectionResetError(10054, "connection aborted by the host", None, 10054, None)

    monkeypatch.setattr(requests, "get", fake_get)
    assert mp._hf_api_json(mp.HF_API_MODELS_URL) is None  # degrades, never raises (convention #8)
    assert len(calls) == mp.HF_HTTP_MAX_ATTEMPTS == 3
    assert delays == [pytest.approx(mp.HF_HTTP_RETRY_BACKOFF_SEC),
                      pytest.approx(2 * mp.HF_HTTP_RETRY_BACKOFF_SEC)]


def test_hf_api_json_does_not_retry_non_transient_errors(monkeypatch):
    """Deterministic faults burn exactly ONE attempt: an HTTP 500 and a bad JSON body alike."""
    import requests

    delays = _record_sleeps(monkeypatch)
    calls: list[str] = []

    def fake_500(url, **kwargs):
        calls.append(url)
        return _http_response(status_code=500)

    monkeypatch.setattr(requests, "get", fake_500)
    assert mp._hf_api_json(mp.HF_API_MODELS_URL) is None
    assert len(calls) == 1 and delays == []  # a 5xx from the Hub is deterministic: no retry

    class _BadJson:
        status_code = 200
        text = "{oops"

        @staticmethod
        def json():
            raise ValueError("Expecting value: line 1 column 2 (char 1)")

    monkeypatch.setattr(requests, "get", lambda url, **kw: (calls.append(url), _BadJson())[1])
    assert mp._hf_api_json(mp.HF_API_MODELS_URL) is None
    assert len(calls) == 2 and delays == []  # bad JSON is deterministic too: one attempt each


def test_fetch_readme_text_retries_transient_reset_then_succeeds(monkeypatch):
    """README leg: attempt #1 raises ConnectionResetError(10054) -> attempt #2 returns the card."""
    import requests

    delays = _record_sleeps(monkeypatch)
    calls: list[str] = []

    def fake_get(url, **kwargs):
        calls.append(url)
        if len(calls) == 1:
            raise _win_conn_reset_10054()
        return _http_response(text="# KTS-Bilge-9B-Sohbet-GGUF\n\nTürkçe sohbet asistanı.\n")

    monkeypatch.setattr(requests, "get", fake_get)
    monkeypatch.setattr(mp, "_hf_snapshot_dir", lambda repo_id: None)  # skip the offline cache leg
    out = mp.fetch_readme_text("AlperKTS/KTS-Bilge-9B-Sohbet-GGUF")
    assert out == "# KTS-Bilge-9B-Sohbet-GGUF\n\nTürkçe sohbet asistanı.\n"
    assert calls == ["https://huggingface.co/AlperKTS/KTS-Bilge-9B-Sohbet-GGUF/resolve/main/README.md"] * 2
    assert delays == [pytest.approx(mp.HF_HTTP_RETRY_BACKOFF_SEC)]


def test_fetch_readme_text_exhausts_retries_and_returns_none(monkeypatch):
    """When ALL attempts hit the wrapped live fault, the sentinel stays None (never raises)."""
    import requests

    delays = _record_sleeps(monkeypatch)
    calls: list[str] = []

    def fake_get(url, **kwargs):
        calls.append(url)
        raise _wrapped_like_requests(_win_conn_reset_10054())

    monkeypatch.setattr(requests, "get", fake_get)
    monkeypatch.setattr(mp, "_hf_snapshot_dir", lambda repo_id: None)
    assert mp.fetch_readme_text("org/repo") is None
    assert len(calls) == mp.HF_HTTP_MAX_ATTEMPTS == 3
    assert delays == [pytest.approx(mp.HF_HTTP_RETRY_BACKOFF_SEC),
                      pytest.approx(2 * mp.HF_HTTP_RETRY_BACKOFF_SEC)]


def _fake_hf_api(monkeypatch, model_info) -> list:
    """Route ``huggingface_hub.HfApi`` (imported INSIDE the metadata helper at call
    time) to a fake whose ``model_info(repo_id=...)`` is ``model_info``; returns a
call recorder list."""
    import huggingface_hub

    calls: list = []

    class _FakeHfApi:
        def __init__(self, token=None):
            self.token = token

        def model_info(self, repo_id):
            return model_info(calls, repo_id)

    monkeypatch.setattr(huggingface_hub, "HfApi", _FakeHfApi)
    return calls


def test_fetch_hf_metadata_retries_transient_reset_then_succeeds(monkeypatch):
    """Metadata leg (2026-12-24): attempt #1 raises ConnectionResetError(10054) -> #2 parses.

    The live WinError-10054 fault — the "HF metadata fetch failed for ... zorla
    kapatıldı" terminal line that used to end the lookup in ONE attempt — must no
    longer be fatal: the retry loop recovers on attempt #2, and the recovered dict
    is memoized like any success (a rerun is a pure cache hit, zero extra calls).
    """
    delays = _record_sleeps(monkeypatch)
    info = SimpleNamespace(
        tags=["chat", "turkish"], language=["tr"], pipeline_tag="text-generation",
        library_name="transformers", downloads=1234, likes=56,
        safetensors=SimpleNamespace(parameters={"Total": 9_000_000_000}),
    )

    def model_info(calls, repo_id):
        calls.append(repo_id)
        if len(calls) == 1:
            raise _win_conn_reset_10054()
        return info

    repo = "AlperKTS/KTS-Bilge-9B-Sohbet-GGUF"
    calls = _fake_hf_api(monkeypatch, model_info)

    out = mp.fetch_hf_metadata(repo)
    assert out is not None
    assert out["tags"] == ["chat", "turkish"]
    assert out["language"] == ["tr"]
    assert out["safetensors_parameters"] == {"Total": 9_000_000_000}
    assert calls == [repo] * 2  # exactly ONE retry, same repo
    assert delays == [pytest.approx(mp.HF_HTTP_RETRY_BACKOFF_SEC)]  # 0.35s * attempt(1)

    # The recovered dict is memoized: the next rerun is a pure cache hit.
    assert mp.fetch_hf_metadata(repo) == out
    assert len(calls) == 2 and len(delays) == 1


def test_fetch_hf_metadata_transient_exhaustion_is_not_memoized_and_recovers(monkeypatch):
    """ALL attempts reset -> None to the caller, NO memo entry — the next rerun recovers.

    Pins the memo policy fix (2026-12-24): only a genuine HTTP-404 negative may
    occupy ``_HF_METADATA_CACHE``; a transient WinError-10054 exhaustion (even after
    all ``HF_HTTP_MAX_ATTEMPTS`` tries) must NOT poison the session, so once the
    network settles the very next lookup re-queries and succeeds.
    """
    delays = _record_sleeps(monkeypatch)
    ok_info = SimpleNamespace(
        tags=["chat"], language=["tr"], pipeline_tag=None, library_name=None,
        downloads=None, likes=None, safetensors=None,
    )
    network: dict = {"up": False}  # flipped to True below: the ONE shared recorder

    def model_info(calls, repo_id):
        calls.append(repo_id)
        if not network["up"]:
            raise _win_conn_reset_10054()
        return ok_info

    calls = _fake_hf_api(monkeypatch, model_info)
    assert mp.fetch_hf_metadata("org/repo") is None  # degrades, never raises (convention #8)
    assert len(calls) == mp.HF_HTTP_MAX_ATTEMPTS == 3
    assert delays == [pytest.approx(mp.HF_HTTP_RETRY_BACKOFF_SEC),
                      pytest.approx(2 * mp.HF_HTTP_RETRY_BACKOFF_SEC)]
    assert mp._HF_METADATA_CACHE == {}  # a transient failure NEVER occupies a memo slot

    # The rerun (network settled): the SAME key re-queries and recovers.
    network["up"] = True
    out = mp.fetch_hf_metadata("org/repo")
    assert out is not None and out["tags"] == ["chat"]
    assert len(calls) == 4  # 3 exhausted attempts + 1 recovered lookup
    assert mp._HF_METADATA_CACHE  # ... and THIS success is memoized


# --- (5) In-memory session cache: the Hub is queried at most ONCE per session ----------------------
# Tier-1 profiling (Model A + Model B) and the Tier-2 worker steps resolve the SAME local GGUF and
# fetch the SAME repo README over and over (once per Streamlit rerun). ``_GGUF_REPO_CACHE`` /
# ``_README_TEXT_CACHE`` (guarded by ``_HUB_CACHE_LOCK``, reset through ``clear_hub_lookup_caches()``
# — see the autouse fixture at the top of this file) memoize those lookups INCLUDING their negative
# results, so a rerun never re-queries huggingface.co. OFFLINE and hermetic like the rest of the
# suite: the transport primitives are monkeypatched and every round-trip is counted.


def test_resolve_hf_repo_for_gguf_hits_the_hub_exactly_once_per_session(monkeypatch):
    """Two resolves of the same GGUF name -> exactly ONE ``_hf_api_json`` round-trip."""
    calls: list[str] = []

    def fake_api(url, *, params=None, hf_token=None, timeout=None):
        calls.append(url)
        if (params or {}).get("search") == "KTS-Bilge-9B-Sohbet-GGUF":
            return [{"id": _HUB_REPO, "downloads": 1_234, "likes": 42,
                     "siblings": [{"rfilename": _GGUF_NAME}]}]
        return []

    monkeypatch.setattr(mp, "_hf_api_json", fake_api)
    _search_leg_only(monkeypatch)  # no on-disk file to probe: force the Hub-search leg

    assert mp.resolve_hf_repo_for_gguf(_GGUF_NAME) == _HUB_REPO
    assert len(calls) == 1  # the "<stem>-GGUF" query settles it in one round-trip
    # Second call (the Tier-2 rerun, another page, whatever): pure cache hit, zero extra traffic.
    assert mp.resolve_hf_repo_for_gguf(_GGUF_NAME) == _HUB_REPO
    assert len(calls) == 1


def test_resolve_hf_repo_for_gguf_cache_key_is_the_canonical_file_name(monkeypatch):
    """Path shapes / casing of the SAME file share ONE entry; token presence splits the key."""
    calls: list[str] = []

    def fake_api(url, *, params=None, hf_token=None, timeout=None):
        calls.append(url)
        if (params or {}).get("search") == "KTS-Bilge-9B-Sohbet-GGUF":
            return [{"id": _HUB_REPO, "downloads": 1, "likes": 1,
                     "siblings": [{"rfilename": _GGUF_NAME}]}]
        return []

    monkeypatch.setattr(mp, "_hf_api_json", fake_api)
    _search_leg_only(monkeypatch)

    assert mp.resolve_hf_repo_for_gguf(_GGUF_NAME) == _HUB_REPO
    # Same file through other path shapes / spellings -> SAME canonical key -> cache hits.
    for spelling in (f"models/{_GGUF_NAME}", f"  {_GGUF_NAME}  ", _GGUF_NAME.upper(),
                     _GGUF_NAME.replace(".gguf", ".GGUF")):
        assert mp.resolve_hf_repo_for_gguf(spelling) == _HUB_REPO, spelling
        assert len(calls) == 1, spelling
    # Token PRESENCE is part of the key: a token-supplied lookup is a different entry -> one more query.
    assert mp.resolve_hf_repo_for_gguf(_GGUF_NAME, hf_token="hf_secret") == _HUB_REPO
    assert len(calls) == 2
    # ... and the token-less entry is still there, still free:
    assert mp.resolve_hf_repo_for_gguf(_GGUF_NAME) == _HUB_REPO
    assert len(calls) == 2


def test_resolve_hf_repo_for_gguf_caches_negative_results(monkeypatch):
    """An unmatched/offline GGUF is memoized as None: reruns never re-query the Hub."""
    calls: list[str] = []
    monkeypatch.setattr(mp, "_hf_api_json", lambda url, **kw: calls.append(url))
    _search_leg_only(monkeypatch)

    assert mp.resolve_hf_repo_for_gguf(_GGUF_NAME) is None
    n = len(calls)
    assert n >= 1  # the search ladder really ran (and found nothing)
    # Rerun: the NEGATIVE result is served from cache — zero extra round-trips.
    assert mp.resolve_hf_repo_for_gguf(_GGUF_NAME) is None
    assert len(calls) == n


def test_fetch_readme_text_hits_requests_get_exactly_once_per_session(monkeypatch):
    """Two fetches of the same repo -> exactly ONE ``requests.get`` round-trip."""
    import requests

    calls: list[str] = []

    def fake_get(url, **kwargs):
        calls.append(url)
        return _http_response(text=_HUB_README)

    monkeypatch.setattr(requests, "get", fake_get)
    monkeypatch.setattr(mp, "_hf_snapshot_dir", lambda repo_id: None)  # skip the offline leg

    repo = "AlperKTS/KTS-Bilge-9B-Sohbet-GGUF"
    assert mp.fetch_readme_text(repo) == _HUB_README
    assert len(calls) == 1
    # Same repo, whitespace-padded -> the key STRIPS it -> same cache entry, zero extra traffic.
    assert mp.fetch_readme_text(f"  {repo}  ") == _HUB_README
    assert len(calls) == 1


def test_fetch_readme_text_caches_misses_too(monkeypatch):
    """A missing README (HTTP 404 -> None) is memoized: it must not re-fetch per rerun."""
    import requests

    calls: list[str] = []
    monkeypatch.setattr(
        requests, "get",
        lambda url, **kw: (calls.append(url), _http_response(status_code=404))[1],
    )
    monkeypatch.setattr(mp, "_hf_snapshot_dir", lambda repo_id: None)

    assert mp.fetch_readme_text("org/no-readme-here") is None
    assert len(calls) == 1  # a 404 is deterministic: ONE attempt, no retries
    assert mp.fetch_readme_text("org/no-readme-here") is None
    assert len(calls) == 1  # negative result served from cache


def test_clear_hub_lookup_caches_empties_all_three_session_caches(monkeypatch):
    """The reset hook (used by the autouse fixture) empties ALL THREE dicts — then re-queries.

    2026-12-23: the metadata leg joined the GGUF-repo + README caches, so the
    three Hub primitives a local-GGUF enrichment issues are all session-memoized
    and all cleared by the same hook.
    """
    import requests

    calls: list[str] = []
    meta_calls: list[str] = []
    monkeypatch.setattr(
        requests, "get",
        lambda url, **kw: (calls.append(url), _http_response(text=_HUB_README))[1],
    )
    monkeypatch.setattr(mp, "_hf_snapshot_dir", lambda repo_id: None)
    monkeypatch.setattr(mp, "_repo_id_from_gguf_header", lambda path: "")
    monkeypatch.setattr(
        mp, "_hf_api_json",
        lambda url, **kw: [{"id": _HUB_REPO, "siblings": [{"rfilename": _GGUF_NAME}]}],
    )
    monkeypatch.setattr(
        mp, "_fetch_hf_metadata_uncached",
        lambda repo_id, hf_token=None: (meta_calls.append(repo_id), dict(_HUB_METADATA))[1],
    )

    assert mp.resolve_hf_repo_for_gguf(_GGUF_NAME) == _HUB_REPO
    assert mp.fetch_hf_metadata(_HUB_REPO) == _HUB_METADATA
    assert mp.fetch_readme_text(_HUB_REPO) == _HUB_README
    assert mp._GGUF_REPO_CACHE and mp._README_TEXT_CACHE and mp._HF_METADATA_CACHE  # populated ...

    mp.clear_hub_lookup_caches()
    assert mp._GGUF_REPO_CACHE == {}  # ... and ALL of them emptied
    assert mp._README_TEXT_CACHE == {} and mp._HF_METADATA_CACHE == {}

    # After the reset the very next calls go to the transport again (no stale memo):
    # every leg is fetched once per cache generation -> 2 hits each in total.
    assert mp.resolve_hf_repo_for_gguf(_GGUF_NAME) == _HUB_REPO
    assert mp.fetch_hf_metadata(_HUB_REPO) == _HUB_METADATA
    assert mp.fetch_readme_text(_HUB_REPO) == _HUB_README
    assert len(calls) == 2 and len(meta_calls) == 2


# --- (6) fetch_hf_metadata: session memoization symmetric with the README leg (2026-12-23) -------------
# A local-GGUF Tier-1 enrichment issues THREE Hub calls for one repo — repo discovery,
# ``model_info`` metadata and the README. The first two were already memoized; the
# metadata leg re-queried huggingface.co on every Streamlit rerun. These tests pin the
# new ``_HF_METADATA_CACHE`` contract (same key grammar, same negative-result rule,
# same reset hook) and prove Tier-1 now touches the Hub ONCE per session.


def test_fetch_hf_metadata_is_memoized_per_repo_and_token(monkeypatch):
    """ONE ``model_info`` call per ``(repo_id.strip(), bool(hf_token))`` per session."""
    calls: list[tuple[str, object]] = []

    def _fake(repo_id, hf_token=None):
        calls.append((repo_id, hf_token))
        return dict(_HUB_METADATA)

    monkeypatch.setattr(mp, "_fetch_hf_metadata_uncached", _fake)

    first = mp.fetch_hf_metadata(" org/f ")
    second = mp.fetch_hf_metadata("org/f")  # whitespace-padded -> SAME key, no second call
    assert calls == [("org/f", None)], "the second lookup must be served from _HF_METADATA_CACHE"
    assert first == second == _HUB_METADATA

    mp.fetch_hf_metadata("org/f", hf_token="tok")  # token PRESENCE splits the key ...
    assert calls == [("org/f", None), ("org/f", "tok")]
    mp.fetch_hf_metadata("org/f", hf_token="")     # ... and an empty token does not
    assert len(calls) == 2
    mp.fetch_hf_metadata("org/other")              # a different repo is a different entry
    assert len(calls) == 3
    assert set(mp._HF_METADATA_CACHE) == {"org/f|0", "org/f|1", "org/other|0"}


def test_fetch_hf_metadata_memoizes_negative_results(monkeypatch):
    """A failed/offline lookup is memoized too — and junk ids never occupy a slot."""
    calls: list[str] = []
    monkeypatch.setattr(
        mp, "_fetch_hf_metadata_uncached",
        lambda repo_id, hf_token=None: (calls.append(repo_id), None)[1],
    )

    assert mp.fetch_hf_metadata("org/missing") is None
    assert mp.fetch_hf_metadata("org/missing") is None
    assert calls == ["org/missing"], "a None/miss must not re-query the Hub on every rerun"

    # Not a repo id -> no lookup at all AND no cache entry (nothing to memoize).
    assert mp.fetch_hf_metadata("no-slash") is None
    assert mp.fetch_hf_metadata("") is None
    assert calls == ["org/missing"]
    assert list(mp._HF_METADATA_CACHE) == ["org/missing|0"]


def test_fetch_hf_metadata_cache_hands_back_a_deep_copy(monkeypatch):
    """A caller mutating the returned dict must not poison the memoized entry."""
    monkeypatch.setattr(
        mp, "_fetch_hf_metadata_uncached",
        lambda repo_id, hf_token=None: {"tags": ["x"], "language": ["tr"]},
    )

    got = mp.fetch_hf_metadata("org/copy")
    got["tags"].append("MUTATED")
    got["language"].clear()
    got["pipeline_tag"] = "injected"

    assert mp.fetch_hf_metadata("org/copy") == {"tags": ["x"], "language": ["tr"]}
    assert mp.fetch_hf_metadata("org/copy") is not mp.fetch_hf_metadata("org/copy")


def test_profile_model_hub_enrichment_touches_the_hub_once_per_session(monkeypatch, cache_path):
    """End-to-end: two Tier-1 enrichments of the SAME local GGUF resolve/discover/
    fetch the Hub exactly ONCE each — the metadata leg included (2026-12-23)."""
    resolve_calls: list[str] = []
    meta_calls: list[str] = []
    readme_calls: list[str] = []
    # Stub the three INNER transport legs, never the memoizing wrappers: the
    # session caches live IN the wrappers, so replacing those would measure
    # nothing. ``_hf_snapshot_dir`` -> None keeps the offline README leg out.
    monkeypatch.setattr(mp, "_hf_snapshot_dir", lambda repo_id: None)
    monkeypatch.setattr(
        mp, "_discover_hf_repo_for_gguf",
        lambda target, **kw: (resolve_calls.append(str(target)), _HUB_REPO)[1],
    )
    monkeypatch.setattr(
        mp, "_fetch_hf_metadata_uncached",
        lambda repo_id, hf_token=None: (meta_calls.append(repo_id), dict(_HUB_METADATA))[1],
    )
    monkeypatch.setattr(
        mp, "_fetch_readme_text_uncached",
        lambda repo_id, hf_token=None: (readme_calls.append(repo_id), _HUB_README)[1],
    )

    # refresh=True keeps the PROFILE cache out of the equation: only the three Hub
    # lookup caches may absorb the second run.
    p1 = mp.profile_model(_GGUF_NAME, cache_path=cache_path, allow_network=True,
                          use_local_hf_cache=False, refresh=True)
    p2 = mp.profile_model(_GGUF_NAME, cache_path=cache_path, allow_network=True,
                          use_local_hf_cache=False, refresh=True)

    assert resolve_calls == [_GGUF_NAME]      # discovery: memoized
    assert meta_calls == [_HUB_REPO]          # metadata:   memoized (the 2026-12-23 fix)
    assert readme_calls == [_HUB_REPO]        # README:     memoized
    # A third run changes nothing: all three legs stay memoized for the session.
    mp.profile_model(_GGUF_NAME, cache_path=cache_path, allow_network=True,
                     use_local_hf_cache=False, refresh=True)
    assert len(resolve_calls) == len(meta_calls) == len(readme_calls) == 1
    assert p1["hf_repo"] == p2["hf_repo"] == _HUB_REPO
    assert p1["hf_languages"] == p2["hf_languages"] == ["tr", "en"]
    assert "hf" in p1["evidence_sources"] and "hf" in p2["evidence_sources"]


# --- (7) Split-GGUF display labels + base_model card fallback (2026-12-24 task) --------------------
# The multi-part HF Cache entry "[HF Cache] unsloth/Qwen4-35B-A3B-GGUF /
# Qwen4-35B-A3B-UD-Q5_K_XL.gguf (2 parts) (40.23 GB)" used to profile as
# "General Chat — Confidence 0%": the "(2 parts)" label broke the shard/stem
# resolution, and the quant repo's own README is llama.cpp USAGE instructions —
# the real benchmarks/specialty signals live on the upstream ``base_model`` repo
# (``Qwen/Qwen4-35B-A3B``) that the Hub metadata points at. Both legs are covered
# here, fully offline (the module's network entry points are monkeypatched).

_QUANT_REPO = "unsloth/Qwen4-35B-A3B-GGUF"
_UPSTREAM_REPO = "Qwen/Qwen4-35B-A3B"
_SPLIT_SHARD = "Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf"
_QUANT_USAGE_README = (
    "# Qwen4-35B-A3B-GGUF\n\n"
    "Quantized with Unsloth. Run it with llama.cpp:\n\n"
    "    ./llama-cli -m Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf\n"
)
_UPSTREAM_CAP_README = (
    "# Qwen4-35B-A3B\n\n"
    "A Mixture-of-Experts model with strong coding and math reasoning.\n"
    "Benchmarks: HumanEval 88, MBPP 74, GSM8K 95, MATH 80.\n"
)


def test_strip_gguf_display_labels_peels_tag_parts_and_size():
    """``[HF Cache]`` tag + ``(N parts)`` + ``(40.23 GB)`` labels all peel; clean ids don't."""
    assert mp.strip_gguf_display_labels(
        "[HF Cache] unsloth/Qwen4-35B-A3B-GGUF / Qwen4-35B-A3B-UD-Q5_K_XL.gguf (2 parts) (40.23 GB)"
    ) == "unsloth/Qwen4-35B-A3B-GGUF / Qwen4-35B-A3B-UD-Q5_K_XL.gguf"
    # label order does not matter; singular "(1 part)" too
    assert mp.strip_gguf_display_labels("X.gguf (40.23 GB) (2 parts)") == "X.gguf"
    assert mp.strip_gguf_display_labels("X.gguf (1 part)") == "X.gguf"
    # clean ids / repo ids pass through UNCHANGED; junk -> ""
    assert mp.strip_gguf_display_labels(_GGUF_NAME) == _GGUF_NAME
    assert mp.strip_gguf_display_labels(_HUB_REPO) == _HUB_REPO
    assert mp.strip_gguf_display_labels(None) == ""
    assert mp.strip_gguf_display_labels("   ") == ""


@pytest.mark.parametrize(
    "model_id",
    [
        _SPLIT_SHARD,                                       # bare first-shard file name
        "Qwen4-35B-A3B-UD-Q5_K_XL.gguf (2 parts)",          # the grouped display label
        f"[HF Cache] {_QUANT_REPO} / Qwen4-35B-A3B-UD-Q5_K_XL.gguf (2 parts) (40.23 GB)",
        "C:\\hf-cache\\models--unsloth--Qwen4-35B-A3B-GGUF\\snapshots\\abc"
        "\\Qwen4-35B-A3B-UD-Q5_K_XL-00002-of-00002.gguf (2 parts)",
    ],
)
def test_gguf_search_stems_split_parts_labels_and_shard_suffixes(model_id):
    """Every multi-part display shape yields the SAME identity stems (shard suffix peels too).

    The ``-0000N-of-0000N`` shard suffix is packaging, so the ladder leads with
    ``Qwen4-35B-A3B`` — the Hub search on ``<stem>-GGUF`` lands on the exact
    quant repo (``unsloth/Qwen4-35B-A3B-GGUF``).
    """
    assert mp.gguf_search_stems(model_id) == ["Qwen4-35B-A3B", "Qwen4-35B-A3B-UD-Q5_K_XL"]


def test_fetch_hf_metadata_extracts_base_model_from_card_data(monkeypatch):
    """``info.card_data.base_model`` (str OR list) becomes the metadata's ``base_model``."""
    for raw in ("Qwen/Qwen4-35B-A3B", ["Qwen/Qwen4-35B-A3B"]):
        mp.clear_hub_lookup_caches()
        info = SimpleNamespace(
            tags=["gguf", "unsloth"], language=[], pipeline_tag="text-generation",
            library_name="gguf", downloads=10, likes=1, safetensors=None,
            card_data=SimpleNamespace(base_model=raw),
        )
        _fake_hf_api(monkeypatch, lambda calls, repo_id, _info=info: (calls.append(repo_id), _info)[1])
        out = mp.fetch_hf_metadata(_QUANT_REPO)
        assert out["base_model"] == _UPSTREAM_REPO


def test_fetch_hf_metadata_extracts_base_model_from_quantized_tag(monkeypatch):
    """No ``card_data`` -> the ``base_model:quantized:org/name`` TAG carries the pointer."""
    info = SimpleNamespace(
        tags=["gguf", "base_model:quantized:Qwen/Qwen4-35B-A3B"], language=[],
        pipeline_tag="text-generation", library_name=None, downloads=None, likes=None,
        safetensors=None, card_data=None,
    )
    _fake_hf_api(monkeypatch, lambda calls, repo_id, _info=info: (calls.append(repo_id), _info)[1])
    out = mp.fetch_hf_metadata(_QUANT_REPO)
    assert out["base_model"] == _UPSTREAM_REPO
    # a repo WITHOUT any base_model declaration gets an explicit None (never raises)
    mp.clear_hub_lookup_caches()
    plain = SimpleNamespace(
        tags=["chat"], language=["en"], pipeline_tag="text-generation", library_name=None,
        downloads=None, likes=None, safetensors=None, card_data=None,
    )
    _fake_hf_api(monkeypatch, lambda calls, repo_id, _info=plain: (calls.append(repo_id), _info)[1])
    assert mp.fetch_hf_metadata("org/plain")["base_model"] is None


def test_resolve_base_model_repo_variants():
    """The dict-level resolver: key first, tag fallback, strict ``org/repo`` shape only."""
    assert mp.resolve_base_model_repo({"base_model": " Qwen/Qwen4-35B-A3B "}) == _UPSTREAM_REPO
    assert mp.resolve_base_model_repo(
        {"tags": ["base_model:quantized:Qwen/Qwen4-35B-A3B", "gguf"]}
    ) == _UPSTREAM_REPO
    assert mp.resolve_base_model_repo({"tags": ["base_model:Qwen/Qwen4-35B-A3B"]}) == _UPSTREAM_REPO
    # junk / single-word / over-split candidates are never a repo id
    assert mp.resolve_base_model_repo({"base_model": "Qwen4-35B-A3B"}) == ""
    assert mp.resolve_base_model_repo({"base_model": "org/repo/extra"}) == ""
    assert mp.resolve_base_model_repo({"tags": ["base_model:singleword"]}) == ""
    assert mp.resolve_base_model_repo(None) == ""
    assert mp.resolve_base_model_repo({"tags": None}) == ""


def test_merge_base_model_evidence_no_base_model_is_a_zero_call_no_op(monkeypatch):
    """Without a declared ``base_model`` the fetch helpers are NEVER touched."""
    def _boom(*args, **kwargs):
        raise AssertionError("upstream fetch must not run without a base_model pointer")

    monkeypatch.setattr(mp, "fetch_hf_metadata", _boom)
    monkeypatch.setattr(mp, "fetch_readme_text", _boom)
    meta, readme, base = mp.merge_base_model_evidence(
        {"tags": ["gguf"]}, "own card", hub_repo=_QUANT_REPO
    )
    assert (meta, readme, base) == ({"tags": ["gguf"]}, "own card", "")
    # a pointer to the repo ITSELF is not an upstream either (no self-fetch)
    meta, readme, base = mp.merge_base_model_evidence(
        {"base_model": _QUANT_REPO}, "own card", hub_repo=_QUANT_REPO
    )
    assert base == ""


def test_profile_model_quant_gguf_enriches_tier1_from_base_model_upstream(cache_path, monkeypatch):
    """THE fix: a split multi-part GGUF of a quant repo scores the UPSTREAM card.

    ``allow_network=True`` on ``...-00001-of-00002.gguf (2 parts)``: the display
    label resolves to the quant repo, whose metadata declares
    ``base_model:quantized:Qwen/Qwen4-35B-A3B`` — so the upstream metadata +
    README merge into the evidence and Tier-1 lands on a REAL specialty with
    non-zero confidence (previously "General Chat — Confidence 0%"), while the
    cache KEY stays the clean shard file name.
    """
    meta_calls: list[str] = []
    readme_calls: list[str] = []

    def fake_meta(repo_id, hf_token=None):
        meta_calls.append(repo_id)
        if repo_id == _QUANT_REPO:
            return {"tags": ["gguf", "unsloth", "base_model:quantized:Qwen/Qwen4-35B-A3B"],
                    "language": [], "pipeline_tag": "text-generation"}
        if repo_id == _UPSTREAM_REPO:
            return {"tags": ["chat"], "language": ["en", "zh"], "pipeline_tag": "text-generation"}
        return None

    def fake_readme(repo_id, hf_token=None):
        readme_calls.append(repo_id)
        if repo_id == _QUANT_REPO:
            return _QUANT_USAGE_README
        if repo_id == _UPSTREAM_REPO:
            return _UPSTREAM_CAP_README
        return None

    monkeypatch.setattr(mp, "resolve_hf_repo_for_gguf", lambda target, hf_token=None: _QUANT_REPO)
    monkeypatch.setattr(mp, "fetch_hf_metadata", fake_meta)
    monkeypatch.setattr(mp, "fetch_readme_text", fake_readme)

    p = mp.profile_model(f"{_SPLIT_SHARD} (2 parts)", cache_path=cache_path,
                         allow_network=True, use_local_hf_cache=False)

    # (1) BOTH repos were consulted — the quant repo AND its upstream base_model.
    assert meta_calls == [_QUANT_REPO, _UPSTREAM_REPO]
    assert readme_calls == [_QUANT_REPO, _UPSTREAM_REPO]
    # (2) The upstream card fed the evidence: real specialty, NON-ZERO confidence.
    assert p["specialty"] in {"math_reasoning", "coding"}  # upstream README signals won
    assert p["confidence"] > 0
    assert "humaneval" in p["detected_benchmarks"] and "gsm8k" in p["detected_benchmarks"]
    assert {"hf", "readme"} <= set(p["evidence_sources"])
    assert set(p["hf_languages"]) == {"en", "zh"}  # languages UNIONed from upstream
    # (3) Provenance + hermetic cache contract: upstream id recorded, KEY = shard name.
    assert p["base_model"] == _UPSTREAM_REPO
    assert p["model_id"] == _SPLIT_SHARD  # "(2 parts)" label stripped from the key
    cache = mp.load_profile_cache(cache_path)
    assert list(cache) == [_SPLIT_SHARD]
    assert cache[_SPLIT_SHARD]["base_model"] == _UPSTREAM_REPO


# --- _match_scores: pure-Python scoring core (2026-12-24 Windows AV fix) --------------------

def test_match_scores_never_imports_polars(monkeypatch):
    """Windows regression: ``_match_scores`` used to run Polars' Rust
    ``with_columns`` kernels inside Streamlit's worker thread
    (``_run_script_thread``, Python 3.12 / Windows) and died with
    ``Windows fatal exception: access violation`` at
    ``core/model_profiler.py`` (called from ``profile_model``). The scoring
    core is pure Python now — block the polars import COMPLETELY and prove it
    still scores (no native C/Rust code path can run)."""
    import builtins

    real_import = builtins.__import__

    def _blocked(name, *args, **kwargs):
        if name == "polars" or name.startswith("polars."):
            raise ImportError("polars must never be imported by core.model_profiler")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _blocked)
    evidence = {
        "name": "qwen2.5-coder",
        "readme": "A MATH model with GSM8K reasoning. Coding: PYTHON.",
    }
    rows = [
        {"group": "math", "pattern": "gsm8k", "weight": 2.0, "field": "all"},
        {"group": "math", "pattern": "reasoning", "weight": 1.5, "field": "readme"},
        {"group": "coding", "pattern": "python", "weight": 1.0, "field": "readme"},
        {"group": "coding", "pattern": "   ", "weight": 9.0, "field": "readme"},        # blank -> filtered
        {"group": "chat", "pattern": "missing-keyword", "weight": 3.0, "field": "all"},  # 0 hits
        {"group": "chat", "pattern": "no-such", "weight": 3.0, "field": "config"},      # field absent
    ]
    scores = mp._match_scores(evidence, rows, ["math", "coding", "chat", "unused"])
    assert scores == {"math": 3.5, "coding": 1.0, "chat": 0.0, "unused": 0.0}
    assert all(isinstance(v, float) for v in scores.values())
    assert list(scores) == ["math", "coding", "chat", "unused"]  # groups order preserved


def test_match_scores_values_match_the_old_polars_computation():
    """Bit-identical value/type/order contract (fuzz-verified against Polars
    2.2.0 — 400 random + edge + real-taxonomy cases): ``str.count`` ==
    ``count_matches(literal=True)`` NON-overlapping counts; a literal ``"all"``
    evidence key reproduces the old duplicate-key left join (BOTH the ``"x"``
    row and the appended ``"aaa x"`` concatenation match field "all"); negative
    weights accumulate; zero-hit groups stay ``0.0``; casing is folded on both
    sides exactly like before."""
    # field "all" matches BOTH ev rows: "x".count("aa")=0 + "aaa x".count("aa")=1 -> 1.0
    scores = mp._match_scores(
        {"name": "aaa", "all": "x"},
        [{"group": "g", "pattern": "aa", "weight": 1.0, "field": "all"}],
        ["g"],
    )
    assert scores == {"g": 1.0} and isinstance(scores["g"], float)
    # "aaa".count("aa") == 1 (NON-overlapping, like Polars' literal count_matches).
    scores = mp._match_scores(
        {"readme": "aaa"},
        [{"group": "g", "pattern": "aa", "weight": 1.0}],
        ["g"],
    )
    assert scores == {"g": 1.0}
    # Empty rows / empty evidence -> every group 0.0, groups order preserved.
    empty = mp._match_scores({"name": "x"}, [], ["a", "b"])
    assert empty == {"a": 0.0, "b": 0.0} and list(empty) == ["a", "b"]
    nonev = mp._match_scores({}, [{"group": "a", "pattern": "x"}], ["a", "b"])
    assert nonev == {"a": 0.0, "b": 0.0} and list(nonev) == ["a", "b"]
    # Negative weights + a zero-hit row: 3*(-1.0) + 0*(-2.0) -> -3.0.
    scores = mp._match_scores(
        {"readme": "aaa"},
        [{"group": "g", "pattern": "a", "weight": -1.0},
         {"group": "g", "pattern": "zzz", "weight": -2.0}],
        ["g"],
    )
    assert scores == {"g": -3.0}
    # Case-insensitive both ways (pattern + evidence lowercased, as before).
    scores = mp._match_scores(
        {"readme": "GSM8K"},
        [{"group": "g", "pattern": "gsm8k", "weight": 2.5}],
        ["g"],
    )
    assert scores == {"g": 2.5}


# --- (8) Unified Tier-1 Hub enrichment for EVERY local source (2026-12-24) ------------------------
# The Tier-1 evidence discovery used to be GGUF-ONLY: ``profile_model`` reached
# ``resolve_hf_repo_for_gguf`` through a ``.gguf`` test, so a model picked from an
# OpenAI-compatible LOCAL bridge (Ollama / LM Studio / Unsloth / vLLM / Custom
# URL) was profiled with ``allow_network=False`` -- no repo, no README, no tags --
# and its card read "General Chat -- Confidence 0% / Evidence sources: 1" even
# though the same model ships a rich card on huggingface.co.
# ``normalize_local_model_query`` is now the ONE normalization point for every
# local identifier shape, and ``profile_model`` opens the discovery leg to ANY
# non-clean-repo-id target.
#
# OFFLINE and HERMETIC by construction: the module's single network primitive
# (``mp._hf_api_json``) and the two un-memoized fetch legs are monkeypatched
# everywhere; nothing here opens a socket or reads the real ``models/`` quants.

_BRIDGE_QUANT_REPO = "unsloth/Qwen3-8B-GGUF"      # the repo the Hub search lands on
_BRIDGE_UPSTREAM_REPO = "Qwen/Qwen3-8B"           # its declared base_model (the real card)
_OLLAMA_MODEL = "qwen3:8b"                        # an Ollama registry id (with a tag)
_OLLAMA_LABEL = "qwen3:8b (Ollama)"               # the label app.model_selector renders
_SPARK_MODEL = "SparkLLM/Spark-X2.6-4B:latest"    # a NAMESPACED Ollama id
_SPARK_REPO = "SparkLLM/Spark-X2.6-4B"
_OLLAMA_USAGE_README = (
    "# Qwen3-8B-GGUF\n\n"
    "Quantized with llama.cpp. Run it with Ollama:\n\n"
    "    ollama run qwen3:8b\n"
)
_OLLAMA_UPSTREAM_README = (
    "# Qwen3-8B\n\n"
    "An instruction-tuned model with strong coding and math reasoning.\n"
    "Benchmarks: HumanEval 88, MBPP 74, GSM8K 95, MATH 80.\n"
)
_SPARK_README = (
    "# Spark-X2.6-4B\n\n"
    "A multilingual Turkish-first chat assistant.\n"
    "Turkish sohbet, MMLU-TR, Turkish MMLU.\n"
)


# --- (8.1) normalize_local_model_query: one vocabulary for every local shape ----------------------

@pytest.mark.parametrize(
    ("model_name", "expected"),
    [
        # Ollama: a meaningful tag is IDENTITY (name-tag AND the bare name) ...
        ("qwen3:8b", ["qwen3-8b", "qwen3"]),
        ("qwen3:8b (Ollama)", ["qwen3-8b", "qwen3"]),
        # ... while a contentless ":latest" tag is dropped, org/ preserved.
        ("SparkLLM/Spark-X2.6-4B:latest", ["SparkLLM/Spark-X2.6-4B", "Spark-X2.6-4B"]),
        ("SparkLLM/Spark-X2.6-4B:latest (Ollama)", ["SparkLLM/Spark-X2.6-4B", "Spark-X2.6-4B"]),
        # LM Studio: a namespaced quant repo + its quant tag.
        ("lmstudio-community/Meta-Llama-3.1-8B-Instruct-GGUF:Q4_K_M (LM Studio)", [
            "lmstudio-community/Meta-Llama-3.1-8B-Instruct-GGUF",
            "lmstudio-community/Meta-Llama-3.1-8B-Instruct",
            "Meta-Llama-3.1-8B-Instruct",
        ]),
        # Unsloth / vLLM: the UD- packaging tag peels off the tail too.
        ("unsloth/Qwen4-35B-A3B-GGUF:UD-Q5_K_XL (Unsloth / vLLM)", [
            "unsloth/Qwen4-35B-A3B-GGUF", "unsloth/Qwen4-35B-A3B", "Qwen4-35B-A3B",
        ]),
        # Custom local URL: the id is whatever the endpoint serves -- same ladder.
        ("mistralai/Mistral-7B-Instruct-v0.3:latest (Custom URL)", [
            "mistralai/Mistral-7B-Instruct-v0.3", "Mistral-7B-Instruct-v0.3",
        ]),
        # Local GGUF: relative path, Windows path and the split-shard display label
        # ALL collapse onto the quant-stripped identity.
        ("models/KTS-Bilge-9B-Sohbet-Q8_0.gguf", ["KTS-Bilge-9B-Sohbet"]),
        (r"C:\models\KTS-Bilge-9B-Sohbet-Q8_0.gguf", ["KTS-Bilge-9B-Sohbet"]),
        ("Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf (2 parts)", ["Qwen4-35B-A3B"]),
        # The full HF-Cache display string: repo half first, then the bare stem.
        ("[HF Cache] unsloth/Qwen4-35B-A3B-GGUF / "
         "Qwen4-35B-A3B-UD-Q5_K_XL.gguf (2 parts) (40.23 GB)",
         ["unsloth/Qwen4-35B-A3B-GGUF", "unsloth/Qwen4-35B-A3B", "Qwen4-35B-A3B"]),
        # A local HF-cache DIRECTORY names its repo through the models--org--repo shape.
        (r"C:\Users\dev\.cache\huggingface\hub\models--Qwen--Qwen3-8B\snapshots"
         r"\9e063d2c5b6c2ce1bd8aa7b3ab4e3d05cf69eff1", ["Qwen/Qwen3-8B", "Qwen3-8B"]),
        # A clean repo id is idempotent (and still yields its bare stem).
        ("Qwen/Qwen2.5-Coder-7B-Instruct",
         ["Qwen/Qwen2.5-Coder-7B-Instruct", "Qwen2.5-Coder-7B-Instruct"]),
        # A bare local name stays searchable.
        ("my-local-quant", ["my-local-quant"]),
    ],
)
def test_normalize_local_model_query_covers_every_local_source(model_name, expected):
    """One normalization vocabulary: GGUF file / HF path / Ollama / LM Studio / vLLM / Custom."""
    assert mp.normalize_local_model_query(model_name) == expected


@pytest.mark.parametrize("junk", ["", "   ", None, ".gguf", "gguf", "()", "[]", "-", "/"])
def test_normalize_local_model_query_junk_yields_no_candidates(junk):
    """Packaging-only / empty identifiers yield NO candidate -> zero Hub round-trips."""
    assert mp.normalize_local_model_query(junk) == []


def test_normalize_local_model_query_never_reads_a_drive_letter_as_a_registry_tag():
    """``C:\\models\\X.gguf`` is a PATH, not ``C:`` + a tag (and never leaks a colon)."""
    out = mp.normalize_local_model_query(r"C:\models\KTS-Bilge-9B-Sohbet-Q8_0.gguf")
    assert out == ["KTS-Bilge-9B-Sohbet"]
    assert not any(":" in c or "\\" in c or "/" in c for c in out)


def test_normalize_local_model_query_is_pure_and_dedupes():
    """Deterministic, order-stable, junk-tolerant -- and never raises."""
    assert mp.normalize_local_model_query("qwen3:8b") == mp.normalize_local_model_query("qwen3:8b")
    assert mp.normalize_local_model_query(None) == []
    assert mp.normalize_local_model_query(12345) == []  # non-str input degrades, never raises
    out = mp.normalize_local_model_query("QWEN3:8B qwen3-8B")
    assert len(out) == len({c.lower() for c in out})  # no duplicates under any casing


# --- (8.2) resolve: direct org/repo lookup, downloads-sorted search, zero-junk round-trips --------

def _search_leg_only(monkeypatch) -> None:
    """Force the SEARCH leg (no on-disk file to probe) -- hermetic regardless of cwd."""
    monkeypatch.setattr(mp, "_repo_id_from_gguf_header", lambda path: "")


def test_resolve_hf_repo_for_gguf_resolves_a_namespaced_ollama_id_with_one_direct_lookup(
    monkeypatch
):
    """``org/model:latest`` resolves through the DIRECT endpoint -- no fuzzy search at all."""
    calls: list[tuple[str, dict]] = []

    def fake_api(url, *, params=None, hf_token=None, timeout=None):
        calls.append((url, dict(params or {})))
        if url == f"{mp.HF_API_MODELS_URL}/{_SPARK_REPO}":
            return {"id": _SPARK_REPO, "siblings": [{"rfilename": "README.md"}]}
        return []

    monkeypatch.setattr(mp, "_hf_api_json", fake_api)
    _search_leg_only(monkeypatch)
    assert mp.resolve_hf_repo_for_gguf(f"{_SPARK_MODEL} (Ollama)") == _SPARK_REPO
    assert [url for url, _ in calls] == [f"{mp.HF_API_MODELS_URL}/{_SPARK_REPO}"]


def test_resolve_hf_repo_for_gguf_searches_the_hub_sorted_by_downloads_for_a_bridge_model(
    monkeypatch
):
    """A bridge id carries no exact-file signal, so its search asks for downloads order."""
    calls: list[dict] = []

    def fake_api(url, *, params=None, hf_token=None, timeout=None):
        calls.append(dict(params or {}))
        if (params or {}).get("search") == "qwen3-8b-GGUF":
            return [{"id": _BRIDGE_QUANT_REPO, "downloads": 5_000, "likes": 40,
                     "siblings": [{"rfilename": "README.md"},
                                  {"rfilename": "Qwen3-8B-Q4_K_M.gguf"}]}]
        return []

    monkeypatch.setattr(mp, "_hf_api_json", fake_api)
    _search_leg_only(monkeypatch)
    assert mp.resolve_hf_repo_for_gguf(_OLLAMA_MODEL) == _BRIDGE_QUANT_REPO
    assert calls == [{"search": "qwen3-8b-GGUF", "limit": mp.HF_SEARCH_LIMIT,
                      "expand[]": "siblings", "sort": "downloads", "direction": "-1"}]


def test_resolve_hf_repo_for_gguf_keeps_the_gguf_search_request_contract(monkeypatch):
    """A GGUF target keeps its historical (unsorted) request: exact-file scoring decides."""
    calls: list[dict] = []

    def fake_api(url, *, params=None, hf_token=None, timeout=None):
        calls.append(dict(params or {}))
        return [{"id": _HUB_REPO, "downloads": 10, "likes": 1,
                 "siblings": [{"rfilename": _GGUF_NAME}]}]

    monkeypatch.setattr(mp, "_hf_api_json", fake_api)
    _search_leg_only(monkeypatch)
    assert mp.resolve_hf_repo_for_gguf(_GGUF_NAME) == _HUB_REPO
    assert calls == [{"search": "KTS-Bilge-9B-Sohbet-GGUF", "limit": mp.HF_SEARCH_LIMIT,
                      "expand[]": "siblings"}]


def test_resolve_hf_repo_for_gguf_spends_zero_round_trips_on_a_packaging_only_name(monkeypatch):
    """``".gguf"`` normalizes to NO stem -> the Hub is never called (0 requests)."""
    calls: list[str] = []
    monkeypatch.setattr(mp, "_hf_api_json", lambda url, **kw: calls.append(url))
    _search_leg_only(monkeypatch)
    assert mp.resolve_hf_repo_for_gguf(".gguf") is None
    assert mp.resolve_hf_repo_for_gguf("gguf") is None
    assert calls == []


def test_resolve_hf_repo_for_gguf_local_hf_cache_directory_resolves_its_repo(monkeypatch):
    """A ``models--org--repo/snapshots/<rev>`` DIRECTORY names its own repo (no search)."""
    calls: list[str] = []
    cache_dir = (
        r"C:\Users\dev\.cache\huggingface\hub\models--Qwen--Qwen3-8B"
        r"\snapshots\9e063d2c5b6c2ce1bd8aa7b3ab4e3d05cf69eff1"
    )

    def fake_api(url, *, params=None, hf_token=None, timeout=None):
        calls.append(url)
        if url == f"{mp.HF_API_MODELS_URL}/Qwen/Qwen3-8B":
            return {"id": "Qwen/Qwen3-8B", "siblings": [{"rfilename": "README.md"}]}
        return None

    monkeypatch.setattr(mp, "_hf_api_json", fake_api)
    _search_leg_only(monkeypatch)
    assert mp.resolve_hf_repo_for_gguf(cache_dir) == "Qwen/Qwen3-8B"
    assert calls == [f"{mp.HF_API_MODELS_URL}/Qwen/Qwen3-8B"]


# --- (8.3) profile_model: the discovery gate is open to EVERY local shape -------------------------

def test_profile_model_colon_tagged_id_is_a_local_target_not_a_repo_id(cache_path, monkeypatch):
    """``SparkLLM/Spark-X2.6-4B:latest`` must NOT be handed to the Hub raw (404)."""
    seen: dict[str, list] = {"resolve": [], "meta": [], "readme": []}
    monkeypatch.setattr(
        mp, "resolve_hf_repo_for_gguf",
        lambda target, hf_token=None: (seen["resolve"].append(str(target)), _SPARK_REPO)[1],
    )
    monkeypatch.setattr(
        mp, "fetch_hf_metadata",
        lambda repo_id, hf_token=None: (seen["meta"].append(repo_id),
                                        {"tags": ["chat", "turkish"], "language": ["tr", "en"],
                                         "pipeline_tag": "text-generation"})[1],
    )
    monkeypatch.setattr(
        mp, "fetch_readme_text",
        lambda repo_id, hf_token=None: (seen["readme"].append(repo_id), _SPARK_README)[1],
    )
    p = mp.profile_model(f"{_SPARK_MODEL} (Ollama)", cache_path=cache_path,
                         allow_network=True, use_local_hf_cache=False)

    assert seen["resolve"] == [f"{_SPARK_MODEL} (Ollama)"]  # discovery ran on the tagged id
    assert seen["meta"] == seen["readme"] == [_SPARK_REPO]  # the TAG never reaches the Hub
    assert p["hf_repo"] == _SPARK_REPO
    assert set(p["hf_languages"]) == {"tr", "en"}
    assert p["confidence"] > 0
    assert {"hf", "readme"} <= set(p["evidence_sources"])
    # The cache KEY stays the local identifier (never a discovered repo id).
    assert list(mp.load_profile_cache(cache_path)) == [f"{_SPARK_MODEL} (Ollama)"]


def test_profile_model_bare_local_name_enters_discovery_too(cache_path, monkeypatch):
    """Any non-repo-id target reaches the resolver under ``allow_network=True``."""
    resolve_calls: list[str] = []
    monkeypatch.setattr(
        mp, "resolve_hf_repo_for_gguf",
        lambda target, hf_token=None: (resolve_calls.append(str(target)), None)[1],
    )
    monkeypatch.setattr(mp, "_hf_snapshot_dir", lambda repo_id: None)
    p = mp.profile_model("my-local-quant", cache_path=cache_path, allow_network=True,
                         use_local_hf_cache=False)
    assert resolve_calls == ["my-local-quant"]
    assert "hf_repo" not in p  # unmatched -> no provenance, no error


def _stub_bridge_hub(monkeypatch) -> dict[str, list]:
    """Hermetic Hub for a bridge model: search -> quant repo -> upstream base_model card.

    Stubs the INNER transports (never the memoizing wrappers), so the real
    ``resolve_hf_repo_for_gguf`` / ``fetch_hf_metadata`` / ``fetch_readme_text``
    and their session caches all run for real.
    """
    calls: dict[str, list] = {"search": [], "meta": [], "readme": []}
    monkeypatch.setattr(mp, "_repo_id_from_gguf_header", lambda path: "")
    monkeypatch.setattr(mp, "_hf_snapshot_dir", lambda repo_id: None)

    def fake_api(url, *, params=None, hf_token=None, timeout=None):
        params = dict(params or {})
        calls["search"].append(params.get("search", ""))
        if params.get("search") == "qwen3-8b-GGUF":
            return [
                # a hugely popular name-only decoy: ships NO gguf at all
                {"id": "mirror-of/qwen3-8b-gguf-copy", "downloads": 900_000, "likes": 999,
                 "siblings": [{"rfilename": "README.md"}]},
                {"id": _BRIDGE_QUANT_REPO, "downloads": 5_000, "likes": 40,
                 "siblings": [{"rfilename": "README.md"},
                              {"rfilename": "Qwen3-8B-Q4_K_M.gguf"}]},
            ]
        return []

    def fake_meta(repo_id, hf_token=None):
        calls["meta"].append(repo_id)
        if repo_id == _BRIDGE_QUANT_REPO:
            return {"tags": ["gguf", "base_model:quantized:Qwen/Qwen3-8B"], "language": [],
                    "pipeline_tag": "text-generation", "base_model": _BRIDGE_UPSTREAM_REPO}
        if repo_id == _BRIDGE_UPSTREAM_REPO:
            return {"tags": ["chat"], "language": ["en"], "pipeline_tag": "text-generation"}
        return None

    def fake_readme(repo_id, hf_token=None):
        calls["readme"].append(repo_id)
        return {_BRIDGE_QUANT_REPO: _OLLAMA_USAGE_README,
                _BRIDGE_UPSTREAM_REPO: _OLLAMA_UPSTREAM_README}.get(repo_id)

    monkeypatch.setattr(mp, "_hf_api_json", fake_api)
    monkeypatch.setattr(mp, "_fetch_hf_metadata_uncached", fake_meta)
    monkeypatch.setattr(mp, "_fetch_readme_text_uncached", fake_readme)
    return calls


@pytest.mark.parametrize("model_id", [_OLLAMA_MODEL, _OLLAMA_LABEL])
def test_profile_model_ollama_bridge_model_scores_the_upstream_card(cache_path, monkeypatch,
                                                                    model_id):
    """THE fix: an Ollama model (tagged or labelled) reaches the real Hub card.

    ``qwen3:8b`` / ``qwen3:8b (Ollama)`` previously profiled blind
    ("General Chat -- Confidence 0%", one evidence source). Now the registry tag
    is normalized, the quant repo is discovered through the downloads-sorted
    search, its ``base_model`` pointer is followed and Tier-1 lands on a REAL
    specialty with non-zero confidence -- while the cache KEY stays the id.
    """
    calls = _stub_bridge_hub(monkeypatch)
    p = mp.profile_model(model_id, cache_path=cache_path, allow_network=True,
                         use_local_hf_cache=False)

    # (1) the bridge id was normalized into a real search (tag + label alike)
    assert "qwen3-8b-GGUF" in calls["search"]
    # (2) BOTH repos were consulted: the quant repo AND its upstream base_model
    assert calls["meta"][0] == _BRIDGE_QUANT_REPO
    assert _BRIDGE_UPSTREAM_REPO in calls["meta"]
    assert _BRIDGE_UPSTREAM_REPO in calls["readme"]
    # (3) provenance + a REAL specialty with NON-ZERO confidence
    assert p["hf_repo"] == _BRIDGE_QUANT_REPO
    assert p["base_model"] == _BRIDGE_UPSTREAM_REPO
    assert p["specialty"] in {"math_reasoning", "coding"}  # upstream card signals won
    assert p["confidence"] > 0
    assert {"hf", "readme", "name"} <= set(p["evidence_sources"])
    assert len(p["evidence_sources"]) > 1  # not the blind "Evidence sources: 1" card
    assert "humaneval" in p["detected_benchmarks"] and "gsm8k" in p["detected_benchmarks"]
    # (4) hermetic cache contract: the KEY is the local identifier, never the repo id
    key = mp.strip_gguf_display_labels(model_id)
    cache = mp.load_profile_cache(cache_path)
    assert list(cache) == [key]
    assert cache[key]["hf_repo"] == _BRIDGE_QUANT_REPO


def test_profile_model_bridge_discovery_is_still_strictly_opt_in(cache_path, monkeypatch):
    """``allow_network=False`` (the default): a bridge id never touches the Hub."""
    def _boom(*args, **kwargs):
        raise AssertionError("Hub discovery must not run without allow_network=True")

    monkeypatch.setattr(mp, "resolve_hf_repo_for_gguf", _boom)
    monkeypatch.setattr(mp, "fetch_hf_metadata", _boom)
    monkeypatch.setattr(mp, "fetch_readme_text", _boom)
    monkeypatch.setattr(mp, "_hf_snapshot_dir", _boom)

    p = mp.profile_model(_OLLAMA_MODEL, cache_path=cache_path, refresh=True,
                         use_local_hf_cache=False)
    assert "hf_repo" not in p
    assert p["evidence_sources"] == ["name"]  # blind, exactly like every offline target


def test_profile_model_lm_studio_and_vllm_bridge_models_resolve_their_repos(cache_path,
                                                                            monkeypatch):
    """LM Studio + Unsloth/vLLM ids resolve through the SAME ladder (quant tag peeled)."""
    seen: list[str] = []
    monkeypatch.setattr(
        mp, "resolve_hf_repo_for_gguf",
        lambda target, hf_token=None: (seen.append(str(target)), _BRIDGE_QUANT_REPO)[1],
    )
    monkeypatch.setattr(mp, "_hf_snapshot_dir", lambda repo_id: None)
    monkeypatch.setattr(
        mp, "fetch_hf_metadata",
        lambda repo_id, hf_token=None: {"tags": ["chat"], "language": ["en"],
                                        "pipeline_tag": "text-generation"},
    )
    monkeypatch.setattr(mp, "fetch_readme_text",
                        lambda repo_id, hf_token=None: _OLLAMA_USAGE_README)

    lm_studio = "lmstudio-community/Meta-Llama-3.1-8B-Instruct-GGUF:Q4_K_M (LM Studio)"
    vllm = "unsloth/Qwen4-35B-A3B-GGUF:UD-Q5_K_XL (Unsloth / vLLM)"
    for model_id in (lm_studio, vllm):
        seen.clear()
        p = mp.profile_model(model_id, cache_path=cache_path, allow_network=True,
                             use_local_hf_cache=False, refresh=True)
        assert seen == [model_id]              # the raw local id is the discovery target
        assert p["hf_repo"] == _BRIDGE_QUANT_REPO
        assert p["confidence"] > 0
        key = mp.strip_gguf_display_labels(model_id)
        assert list(mp.load_profile_cache(cache_path))[-1] == key  # KEY = the local id
