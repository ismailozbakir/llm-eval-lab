"""test_judge_catalog_freshness.py — core/judge.py katalog freshness kontrolleri.

Kapsam (2026-12-19, ROADMAP Priority 0 — catalog freshness mechanism):
  * _parse_models_md_ids   : resmi models.md link-slug formatindan id cikarma
  * _judge_catalog_drift   : katalog vs docs+pricing — candidates / missing
  * sync_judge_catalog_status : 24h TTL, offline-resilient, force=raise, cooldown

Tum ag erisimi enjeksiyonla kapatilir (monkeypatch) — testler INTERNETSIZ kosar.
"""
from __future__ import annotations

import json

import pytest

import core.judge as J


# Gercek models.md formatinin kucultilmis sentetigi: id'ler URL slug'inda,
# display name'lerde degil; 'all' index sayikasi; model olmayan linkler; prose.
SAMPLE_MODELS_MD = """# Models

> Explore models available on the OpenAI API.

## Featured models

- [GPT-6.3 Astra](/api/docs/models/gpt-6.3-astra.md): Our flagship model.
- [GPT-6.2 Sol](/api/docs/models/gpt-6.2-sol): Balance intelligence and cost.

## Browse our full catalog

Browse [all models](/api/docs/models/all.md), including deprecated models.

- [GPT-5.2](/api/docs/models/gpt-5.2.md): Previous flagship.
- [GPT-5.6 Cyber](/api/docs/models/gpt-5.6-cyber.md): Cybersecurity model.
- [GPT-6 Luna](/api/docs/models/gpt-6-luna.md): Most efficient.
- [GPT-Rosalind](/api/docs/pricing#specialized-models): Life sciences. Model ID: `gpt-rosalind-research`.
- [text-embedding-3-large](/api/docs/models/text-embedding-3-large.md): Embeddings.
"""


@pytest.fixture
def isolated_status_file(tmp_path, monkeypatch):
    """Freshness durum dosyasini tmp yola tasiyir (gercek .cache/'e dokunmaz)."""
    monkeypatch.setattr(J, "JUDGE_CATALOG_STATUS_FILE", tmp_path / "judge_catalog_status.json")
    return J.JUDGE_CATALOG_STATUS_FILE


@pytest.fixture(autouse=True)
def _reset_judge_data_memo():
    """_load_judge_data'nin mtime memo'u testler arasi guvenli olsun: her testte taze yukle."""
    J._JUDGE_DATA_CACHE["stamp"] = "INIT"
    yield
    J._JUDGE_DATA_CACHE["stamp"] = "INIT"


# ---------------------------------------------------------------- parser
def test_parse_models_md_ids_extracts_slugs_in_order_and_dedupes():
    ids = J._parse_models_md_ids(SAMPLE_MODELS_MD)
    assert ids == [
        "gpt-6.3-astra", "gpt-6.2-sol", "gpt-5.2",
        "gpt-5.6-cyber", "gpt-6-luna", "text-embedding-3-large",
    ]
    # 'all' index sayikasi ve model-olmayan linkler (/pricing#...) elenir;
    # display name'ler (bosluklu/buyuk harfli) sizmaz.
    assert "all" not in ids
    assert "gpt-rosalind-research" not in ids


def test_parse_models_md_ids_handles_prose_mentions_and_duplicates():
    # Link disi prose'da gecen id'ler ALINMAZ (sadece link-slug'lar gecerlidir)
    assert J._parse_models_md_ids("prose about gpt-5.2 but no links") == []
    # Ayni slug iki kez linklenirse tekil kalir
    md = "- [A](/api/docs/models/gpt-6-luna.md)\n- [B](/api/docs/models/gpt-6-luna)\n"
    assert J._parse_models_md_ids(md) == ["gpt-6-luna"]


def test_parse_models_md_ids_empty_text():
    assert J._parse_models_md_ids("") == []


# ---------------------------------------------------------------- drift
def test_judge_catalog_drift_candidates_and_missing():
    catalog = ["gpt-6.3-astra", "gpt-6-luna", "gpt-4o", "gpt-dead-model"]
    docs = ["gpt-6.3-astra", "gpt-6.2-sol", "gpt-5.2", "gpt-5.6-cyber", "gpt-6-luna",
            "gpt-image-2.6-flare", "text-embedding-3-large", "gpt-5.2-2026-01-01"]
    priced = ["gpt-6.3-astra", "gpt-6-luna", "gpt-4o"]
    drift = J._judge_catalog_drift(catalog, docs, priced)
    # candidates: docs'ta, katalogda olmayan, judge-uygun (gpt-*, ozel varyant degil, dated degil)
    assert drift["candidates"] == ["gpt-6.2-sol", "gpt-5.2"]
    # missing: ne docs'ta ne pricing'de (gpt-4o pricing'de VAR -> korunur)
    assert drift["missing"] == ["gpt-dead-model"]


def test_judge_catalog_drift_filters_specialized_variants_and_dated_snapshots():
    drift = J._judge_catalog_drift(
        [],
        ["gpt-5.6-cyber", "gpt-realtime-2.1", "gpt-oss-20b", "gpt-audio-1.5",
         "gpt-6-astra-2026-05-01", "gpt-6-astra"],
        [],
    )
    assert drift["candidates"] == ["gpt-6-astra"]


def test_judge_catalog_drift_case_and_whitespace_insensitive():
    drift = J._judge_catalog_drift([" GPT-6-Luna "], ["gpt-6-luna", "GPT-5.2"], ["GPT-6-LUNA"])
    assert drift["candidates"] == ["gpt-5.2"]
    assert drift["missing"] == []


# ---------------------------------------------------------------- sync: offline & force
def test_sync_offline_never_checked_returns_skeleton_and_records_attempt(isolated_status_file, monkeypatch):
    monkeypatch.setattr(J, "MODELS_URL", "http://127.0.0.1:9/models.md")  # anlasilamaz yerel port
    status = J.sync_judge_catalog_status(force=False)
    assert status["source"] == "never"
    assert status["candidates"] == [] and status["missing"] == []
    # basarisiz deneme kaydedildi -> tekrar denemeler 60s cooldown'a tabi (UI kitlenmez)
    assert isolated_status_file.exists()
    data = json.loads(isolated_status_file.read_text(encoding="utf-8"))
    assert data["last_attempt"] > 0 and data["last_error"]


def test_sync_force_raises_clear_runtime_error_when_offline(isolated_status_file, monkeypatch):
    monkeypatch.setattr(J, "MODELS_URL", "http://127.0.0.1:9/models.md")
    with pytest.raises(RuntimeError, match="models.md"):
        J.sync_judge_catalog_status(force=True)


def test_sync_failure_cooldown_prevents_refetch_stall(isolated_status_file, monkeypatch):
    calls = {"n": 0}

    def failing_fetch():
        calls["n"] += 1
        raise OSError("simulated offline")

    monkeypatch.setattr(J, "_fetch_models_md", failing_fetch)
    s1 = J.sync_judge_catalog_status(force=False)
    s2 = J.sync_judge_catalog_status(force=False)  # 60s icinde -> ikinci ag denemesi YOK
    assert calls["n"] == 1
    assert s1["source"] == "never" and s2["source"] == "never"


# ---------------------------------------------------------------- sync: basari + TTL
def test_sync_success_persists_status_and_ttl_serves_cache_without_fetch(isolated_status_file, monkeypatch):
    calls = {"n": 0}

    def fake_fetch():
        calls["n"] += 1
        return SAMPLE_MODELS_MD

    monkeypatch.setattr(J, "_fetch_models_md", fake_fetch)
    monkeypatch.setattr(J, "sync_openai_pricing_cache",
                        lambda force=False: {"gpt-6.3-astra": {}, "gpt-6-luna": {}})
    # sentetik katalog (gercek assets/judge_data.json'a dokunmaz)
    jd = isolated_status_file.parent / "judge_data.json"
    jd.write_text(json.dumps({"catalog": [{"model": "gpt-6.3-astra"}, {"model": "gpt-6-luna"},
                                          {"model": "gpt-gone"}]}), encoding="utf-8")
    monkeypatch.setattr(J, "JUDGE_DATA_FILE", jd)

    s1 = J.sync_judge_catalog_status(force=True)
    assert s1["source"] == "live"
    assert s1["docs_model_count"] == 6
    assert s1["candidates"] == ["gpt-6.2-sol", "gpt-5.2"]
    assert s1["missing"] == ["gpt-gone"]
    assert isolated_status_file.exists()

    s2 = J.sync_judge_catalog_status(force=False)  # TTL icinde -> ikinci fetch YOK
    assert s2["source"] == "cache"
    assert s2["candidates"] == ["gpt-6.2-sol", "gpt-5.2"]
    assert calls["n"] == 1


def test_sync_nonforce_zero_ids_flags_parse_warning(isolated_status_file, monkeypatch):
    monkeypatch.setattr(J, "_fetch_models_md", lambda: "# Models\n\nno links at all")
    status = J.sync_judge_catalog_status(force=False)
    assert status["source"] == "never"
    assert status["parse_warning"] is True  # docs cekildi ama 0 id -> format degismis olabilir


def test_sync_force_raises_when_zero_ids_parsed(isolated_status_file, monkeypatch):
    monkeypatch.setattr(J, "_fetch_models_md", lambda: "# Models\n\nno links at all")
    with pytest.raises(RuntimeError, match="0 model ids parsed"):
        J.sync_judge_catalog_status(force=True)


def test_sync_offline_serves_last_good_status_as_stale(isolated_status_file, monkeypatch):
    # once basarili kontrol (sentetik katalogla durum dosyasi dolar), sonra ag kesilir
    jd = isolated_status_file.parent / "judge_data.json"
    jd.write_text(json.dumps({"catalog": [{"model": "gpt-6.3-astra"}, {"model": "gpt-6-luna"},
                                          {"model": "gpt-gone"}]}), encoding="utf-8")
    monkeypatch.setattr(J, "JUDGE_DATA_FILE", jd)
    monkeypatch.setattr(J, "_fetch_models_md", lambda: SAMPLE_MODELS_MD)
    monkeypatch.setattr(J, "sync_openai_pricing_cache", lambda force=False: {})
    J.sync_judge_catalog_status(force=True)

    def failing_fetch():
        raise OSError("simulated offline")

    monkeypatch.setattr(J, "_fetch_models_md", failing_fetch)
    monkeypatch.setattr(J, "JUDGE_CATALOG_TTL_SEC", 0)  # TTL'i sonlandir -> yeni deneme zorunlu
    status = J.sync_judge_catalog_status(force=False)
    assert status["source"] == "stale"
    assert status["candidates"] == ["gpt-6.2-sol", "gpt-5.2"]  # son bilinen durum korunur


# ---------------------------------------------------------------- status okuma saglamaligi
def test_get_judge_catalog_status_corrupt_file_is_safe(isolated_status_file):
    isolated_status_file.write_text("{not json at all", encoding="utf-8")
    status = J.get_judge_catalog_status()
    assert status["candidates"] == [] and status["missing"] == []
    assert status["checked_ts"] == 0.0 and status["docs_model_count"] == 0


def test_get_judge_catalog_status_missing_file_is_safe(isolated_status_file):
    status = J.get_judge_catalog_status()
    assert status["source"] == "" and status["checked_at"] == ""
