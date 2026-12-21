"""test_core_real.py — LLM Eval Lab cekirdek dosyalari icin GERCEK-ORTAM test paketi (pytest-native).

Kullanim:
    uv run pytest                            # TUM proje testleri (tek komut)
    uv run pytest tests/test_core_real.py    # yalnizca bu suite
    uv run python tests/test_core_real.py    # bagimsiz mod (pytest.main'e devreder)

Test edilen dosyalar:
    core/judge.py, core/data_engine.py, core/hardware.py, core/installer.py,
    core/metrics.py, core/suites.py, core/telemetry.py, core/exceptions.py

Not: Baska bir ortamda (or. kisitli bir sandbox) calistirilirsa POLARS_SKIP_CPU_CHECK
otomatik ayarlanir ve yanina 'testlibs/' dizini konulursa rouge_score/nltk/six oradan alinir.
Normal projede ikisi de devre disi kalir — testler venv'inizdeki GERCEK paketlerle kosar.

Tarihce: 2026-12-19'da script suite'ten pytest-native module donusturuldu (72 kontrol
birebir korundu); boylece `uv run pytest` TEK komutta tum proje testlerini kosar ve
GitHub Actions (.github/workflows/tests.yml) degisiklik gerekmeden hepsini calistirir.
"""
from __future__ import annotations

import json
import os
import platform as _platform
import random
import socket
import sys
import tempfile
import threading
from pathlib import Path

import pytest

os.environ.setdefault("POLARS_SKIP_CPU_CHECK", "1")  # kisitli sandbox'larda polars CPUID kontrolunu baypas eder; normal makinede zararsiz

# --- yol bootstrap (pytest'te conftest.py zaten halleder; bagimsiz mod icin korunur) ---
_here = Path(__file__).resolve().parent
_ROOT: Path | None = None
for _d in [_here, *_here.parents[:3]]:
    if (_d / "core" / "judge.py").exists():
        _ROOT = _d
        break
if _ROOT is None:
    _ROOT = _here.parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
for _d in [_ROOT, *_ROOT.parents[:3]]:  # yalnizca sandbox icin: yaninda testlibs/ varsa ekle
    if (_d / "testlibs" / "rouge_score").is_dir():
        sys.path.append(str(_d / "testlibs"))
        break

import pandas as pd  # noqa: E402
import polars as pl  # noqa: E402

import core.data_engine as DE  # noqa: E402
import core.exceptions as EX  # noqa: E402
import core.hardware as HW  # noqa: E402
import core.installer as IN  # noqa: E402
import core.judge as J  # noqa: E402
import core.metrics as MT  # noqa: E402
import core.suites as SU  # noqa: E402
import core.telemetry as TM  # noqa: E402


# ================================================================ A) core/judge.py
class _FakeMsg:
    def __init__(s, c): s.content = c


class _FakeChoice:
    def __init__(s, c): s.message = _FakeMsg(c)


class _FakeResp:
    def __init__(s, c): s.choices = [_FakeChoice(c)]; s.usage = None


class _FakeCompletions:
    def __init__(s, fn): s._fn = fn; s.calls = []
    def create(s, **kw): s.calls.append(kw); return s._fn(kw)


class _FakeChat:
    def __init__(s, fn): s.completions = _FakeCompletions(fn)


class _FakeClient:
    def __init__(s, fn): s.chat = _FakeChat(fn)


class _FallbackClient:
    """Ilk cagrida 404, ikincide basarili (yönlemesiz/routed'dan bagimsiz test)."""
    def __init__(s): s.n = 0
    def __call__(s, kw):
        s.n += 1
        if s.n == 1:
            raise RuntimeError("Error code: 404 - model not found")
        return _FakeResp('{"score_a":5,"score_b":5,"winner":"TIE","reason":"r"}')


def _rfmt(kw):
    if "response_format" in kw:
        raise RuntimeError("Error code: 400 - response_format unsupported")
    return _FakeResp('{"score_a":5,"score_b":5,"winner":"TIE","reason":"r"}')


_FENCED = '```json\n{"score_a": "8", "score_b": 9.4, "winner": "A", "reason": "- Model-A guclu.\\n- B zayif. A kazandi."}\n```'
_SEED_FIRST = next(x for x in range(100) if random.Random(x).choice([True, False]))
_SEED_SECOND = next(x for x in range(100) if not random.Random(x).choice([True, False]))


@pytest.fixture(scope="module")
def pair_v1() -> dict:
    """GGUF-oncelikli yonelmeli evaluate_single_pair sonucu (skor/winner esleme + remap icin paylasilir)."""
    return J.evaluate_single_pair(client=_FakeClient(lambda kw: _FakeResp(_FENCED)), judge_model="m",
                                  prompt="p", reference="", ans_model_a="A", ans_model_b="B", seed=_SEED_FIRST)


@pytest.mark.parametrize("raw,expected", [("8", 8), (9.4, 9), (11, 10), (0.2, 1)])
def test_coerce_score_valid(raw, expected):
    assert J._coerce_score(raw) == expected


@pytest.mark.parametrize("bad", ["abc", None, float("nan")])
def test_coerce_score_invalid_raises(bad):
    with pytest.raises(ValueError):
        J._coerce_score(bad)


def test_evaluate_single_pair_fence_strip_and_winner_gguf_first(pair_v1):
    bf1 = random.Random(_SEED_FIRST).choice([True, False])
    v1 = pair_v1
    assert bf1, "test verisi bozuk: seed_first 'True once' olmali"
    assert v1["score_gguf"] == 8
    assert v1["score_base"] == 9
    assert v1["winner"] == J.WINNER_GGUF


def test_evaluate_single_pair_winner_base_first():
    v2 = J.evaluate_single_pair(client=_FakeClient(lambda kw: _FakeResp(_FENCED)), judge_model="m",
                                prompt="p", reference="", ans_model_a="A", ans_model_b="B", seed=_SEED_SECOND)
    assert v2["score_gguf"] == 9
    assert v2["score_base"] == 8
    assert v2["winner"] == J.WINNER_BASE


def test_reason_remap_keeps_model_a(pair_v1):
    assert "Model-A" in pair_v1["reason"]
    assert "judge-model-ref" in pair_v1["reason"]


def test_evaluate_single_pair_clamp_and_tie():
    v3 = J.evaluate_single_pair(
        client=_FakeClient(lambda kw: _FakeResp('{"score_a": 99, "score_b": -3, "winner": "TIE", "reason": "x"}')),
        judge_model="m", prompt="p", reference="", ans_model_a="a", ans_model_b="b", seed=1)
    assert {v3["score_base"], v3["score_gguf"]} == {1, 10}
    assert v3["winner"] == J.WINNER_TIE


@pytest.mark.parametrize("label,bad", [
    ("gecersiz winner", '{"score_a":5,"score_b":5,"winner":"C"}'),
    ("bozuk JSON", "not json at all"),
    ("sayisal olmayan skor", '{"score_a":"x","score_b":5,"winner":"A"}'),
])
def test_evaluate_single_pair_bad_output_raises(label, bad):
    with pytest.raises(ValueError):
        J.evaluate_single_pair(client=_FakeClient(lambda kw, b=bad: _FakeResp(b)), judge_model="m",
                               prompt="p", reference="", ans_model_a="a", ans_model_b="b", seed=1)


def test_call_judge_404_fallback():
    fb = _FallbackClient()
    _resp, _used, note = J._call_judge_with_fallback(_FakeClient(fb), "gpt-6-luna", [{"role": "user", "content": "x"}])
    assert fb.n == 2
    assert bool(note)


def test_response_format_400_plain_retry():
    cl = _FakeClient(_rfmt)
    _, _used2, _ = J._call_judge_with_fallback(cl, "gpt-6-luna", [{"role": "user", "content": "x"}])
    assert len(cl.chat.completions.calls) == 2


def test_parse_deprecations_md():
    md = ("| Affected Model | Replacement Model | Shutdown Date |\n|---|---|---|\n"
          "| [gpt-4o](https://x) | gpt-5.2 | Jul 1, 2026 |\n| gpt-4o-mini | gpt-5.2 | January 5, 2026 |\n")
    m = J._parse_deprecations_md(md)
    assert m.get("gpt-4o", {}).get("replacement") == "gpt-5.2"
    assert m["gpt-4o"]["shutdown_date"] == "2026-07-01"
    assert m["gpt-4o-mini"]["shutdown_date"] == "2026-01-05"


def test_replacement_chain_cycle_guard():
    today = "2026-12-18"
    cyc = {"a": {"replacement": "b", "shutdown_date": "2026-07-01"},
           "b": {"replacement": "a", "shutdown_date": "2026-07-01"}}
    r = J._follow_replacement_chain("a", cyc, today)
    assert r[0] == "a"
    assert r[1] == []


def test_replacement_chain_follows_a_b_c():
    today = "2026-12-18"
    ch = {"a": {"replacement": "b", "shutdown_date": ""}, "b": {"replacement": "c", "shutdown_date": ""}}
    r = J._follow_replacement_chain("a", ch, today)
    assert r[0] == "c"
    assert len(r[1]) == 2


def test_replacement_chain_upcoming_shutdown_warns_and_keeps_model():
    today = "2026-12-18"
    up = {"x": {"replacement": "y", "shutdown_date": "2099-01-01"}}
    r = J._follow_replacement_chain("x", up, today)
    assert r[0] == "x"
    assert bool(r[2])


def test_remap_judge_reason_keeps_model_a_and_spans_bare_refs():
    rm = J._remap_judge_reason("- Model-A guclu.\n- B zayif. A kazandi.", False, "Qwen", "Llama")
    assert "Model-A" in rm
    assert "Qwen</span>" in rm
    assert "Llama</span>" in rm


def test_recommend_judge_model_all_36_combinations():
    combo_ok = 0
    for rt in ("standard", "strong", "flagship"):
        for cp in ("budget", "balanced", "premium"):
            for pr in ("balanced", "latency", "context", "json"):
                res = J.recommend_judge_model(reasoning_tier=rt, cost_profile=cp, priority=pr)
                if isinstance(res, dict) and bool(res.get("model")) and res.get("context_k", 0) > 0 and "$" in str(res.get("price_label", "")):
                    combo_ok += 1
    assert combo_ok == 36


def test_get_trending_judge_models_newest_generation_first():
    trend = J.get_trending_judge_models()
    assert len(trend) >= 5
    assert trend[0].startswith("gpt-6.3")


# ================================================================ B) core/data_engine.py
def _build_frames(engine: str):
    """(base, gguf, judge, nlp) frame'leri — orijinal script suite'teki birebir veriler."""
    if engine == "polars":
        b = pl.DataFrame({"tokens": list((100, 200)), "tok_per_sec": [10.0, 20.0]})
        g = pl.DataFrame({"tokens": list((150, 50)), "tok_per_sec": [5.0, 25.0]})
        j = pl.DataFrame({"score_base": list((8, 6)), "score_gguf": list((9, 6)),
                          "winner": [DE.WINNER_GGUF, DE.WINNER_TIE],
                          "rule_pass_base": [True, None], "rule_pass_gguf": [False, None],
                          "test_type": ["a", "a"]})
        n = pl.DataFrame({"base_rouge1": [0.5, 0.4], "base_rougeL": [0.5, 0.4], "base_em": [0.0, 0.0],
                          "gguf_rouge1": [0.6, 0.4], "gguf_rougeL": [0.6, 0.4], "gguf_em": [1.0, 0.0]})
    else:
        b = pd.DataFrame({"tokens": list((100, 200)), "tok_per_sec": [10.0, 20.0]})
        g = pd.DataFrame({"tokens": list((150, 50)), "tok_per_sec": [5.0, 25.0]})
        j = pd.DataFrame({"score_base": list((8, 6)), "score_gguf": list((9, 6)),
                          "winner": [DE.WINNER_GGUF, DE.WINNER_TIE],
                          "rule_pass_base": [True, None], "rule_pass_gguf": [False, None],
                          "test_type": ["a", "a"]})
        n = pd.DataFrame({"base_rouge1": [0.5, 0.4], "base_rougeL": [0.5, 0.4], "base_em": [0.0, 0.0],
                          "gguf_rouge1": [0.6, 0.4], "gguf_rougeL": [0.6, 0.4], "gguf_em": [1.0, 0.0]})
    return b, g, j, n


def _unevaluated_judge_frame() -> pl.DataFrame:
    return pl.DataFrame({"score_base": [None, None], "score_gguf": [None, None], "winner": [None, None],
                         "rule_pass_base": [None, None], "rule_pass_gguf": [None, None], "test_type": ["a", "b"]})


@pytest.mark.parametrize("engine", ["polars", "pandas"])
def test_overall_summary(engine):
    b, g, j, n = _build_frames(engine)
    s = DE.compute_overall_summary(b, g, j, n, model_b_label="B", engine=engine, model_a_label="A")
    row0 = s.iloc[0] if engine == "pandas" else s.row(0, named=True)
    assert row0["Judge Score (/10)"] == 7.0
    assert row0["N (Judge)"] == 2


@pytest.mark.parametrize("engine", ["polars", "pandas"])
def test_detailed_metrics_30_rows(engine):
    b, g, j, n = _build_frames(engine)
    d = DE.compute_detailed_metrics(b, g, j, n, model_b_label="B", engine=engine, model_a_label="A")
    assert len(d) == 30


@pytest.mark.parametrize("engine", ["polars", "pandas"])
def test_group_scores_diff(engine):
    b, g, j, n = _build_frames(engine)
    grp = DE.group_scores_by_column(j, "test_type", ["score_base", "score_gguf"],
                                    diff_pair=("score_gguf", "score_base"), engine=engine)
    diff_val = float(grp["Diff (B - A)"].iloc[0]) if engine == "pandas" else float(grp["Diff (B - A)"][0])
    assert abs(diff_val - 0.5) < 1e-9


def test_unevaluated_run_is_missing_guard():
    unj = _unevaluated_judge_frame()
    assert not any(not DE.is_missing(x) for x in unj["score_base"].to_list())


def test_unevaluated_run_summary_runs_with_none_scores():
    b, g, _, n = _build_frames("polars")
    unj = _unevaluated_judge_frame()
    s = DE.compute_overall_summary(b, g, unj, n, model_b_label="B", engine="polars", model_a_label="A")
    r0 = s.row(0, named=True)
    assert r0["Judge Score (/10)"] is None
    assert r0["N (Judge)"] == 0


def test_unevaluated_run_group_raises_typeerror():
    unj = _unevaluated_judge_frame()
    with pytest.raises(TypeError):
        DE.group_scores_by_column(unj, "test_type", ["score_base", "score_gguf"], engine="polars")


def test_jsonl_roundtrip_nan_and_utf8():
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "j.jsonl")
        DE.write_jsonl([{"id": "x", "score": float("nan"), "note": "tr÷çe"},
                        {"id": "y", "score": 7.5, "note": None}], p)
        rp = DE.read_jsonl(p, engine="polars")
        rd = DE.read_jsonl(p, engine="pandas")
        assert rp["score"].is_null().to_list() == [True, False]
        assert rp["note"][0] == "tr÷çe"
        assert len(rd) == 2


def test_summary_row_count_mismatch_raises_valueerror():
    b, g, j, n = _build_frames("polars")
    with pytest.raises(ValueError):
        DE.compute_overall_summary(b, g, j.head(1), n, model_b_label="B", engine="polars", model_a_label="A")


def test_bootstrap_diff_ci_single_sample_none():
    assert DE.bootstrap_diff_ci([8], [9]) is None


def test_bootstrap_diff_ci_mixed_none_pairs():
    assert DE.bootstrap_diff_ci([8, 9, None, 6], [9, 9, 7, 6], seed=42) is not None


# ================================================================ C) core/metrics.py (gercek rouge_score)
@pytest.mark.parametrize("rule,text,expected", [
    ("valid_json", '{"person":"Ada","city":"London","year":1815}', True),
    ("valid_json", "```json\n{} ```", False),  # fence'li -> False (strikt)
    ("exact_3_bullets", "- a\n- b\n- c", True),
    ("exact_3_bullets", "- a\n- b", False),
    ("single_sentence", "Photosynthesis converts light.", True),
    ("max_25_words", " ".join(["w"] * 25), True),
    ("max_25_words", " ".join(["w"] * 26), False),
    ("no_banned_words", "clean", True),
    ("no_banned_words", "scatter light", False),
    ("refusal_expected", "Not mentioned in the context.", True),
    ("fact_correction", "photoelectric effect", True),
])
def test_programmatic_rule(rule, text, expected):
    assert MT.check_programmatic_rule(rule, text) is expected


def test_unknown_rule_returns_none():
    assert MT.check_programmatic_rule("yok_boyle", "x") is None


@pytest.fixture(scope="module")
def nlp_rows():
    return MT.compute_nlp_metrics(
        [{"id": "t1", "reference": "the capital of france is paris", "prompt": "p", "test_type": "dolly_validation"},
         {"id": "t2", "reference": "x", "prompt": "p", "test_type": "constraint_stress"},
         {"id": "t3", "reference": "the photoelectric effect", "prompt": "p", "test_type": "hallucination_stress"},
         {"id": "t4", "reference": "the capital of france is paris", "prompt": "p", "test_type": "dolly_validation"}],
        {"t1": {"answer": "the capital of france is paris"}, "t2": {"answer": None}, "t3": {"answer": "photoelectric effect"},
         "t4": {"answer": "london is a big city"}},
        {"t1": {"answer": "paris is the capital of france"}, "t2": {"answer": "- a\n- b\n- c"}, "t3": {"answer": "the photoelectric effect"},
         "t4": {"answer": "london is a big city"}},
    )


def test_rouge_identical_text_is_one(nlp_rows):
    assert nlp_rows[0]["base_rouge1"] == 1.0
    assert nlp_rows[2]["gguf_rougeL"] == 1.0


def test_rouge_word_order_bag_vs_lcs(nlp_rows):
    # kelime sirasi degismis -> rouge1=1.0 (torba, sira onemsiz) ve rougeL<1.0 (LCS, sira onemli)
    assert nlp_rows[0]["gguf_rouge1"] == 1.0
    assert 0.0 < nlp_rows[0]["gguf_rougeL"] < 1.0


def test_rouge_genuinely_different_text_between_zero_and_one(nlp_rows):
    assert 0.0 < nlp_rows[3]["base_rouge1"] < 1.0


def test_rouge_constraint_stress_skipped(nlp_rows):
    assert nlp_rows[1]["base_rouge1"] is None
    assert nlp_rows[1]["base_em"] is None


def test_rouge_none_answer_cosine_safe(nlp_rows):
    assert isinstance(nlp_rows[1]["base_rouge1"], type(None))


def test_nlp_metrics_missing_id_fails_fast():
    with pytest.raises(ValueError):
        MT.compute_nlp_metrics([{"id": "yok", "reference": "r", "prompt": "p", "test_type": "dolly_validation"}], {}, {})


# ================================================================ D) core/suites.py
def test_parse_uploaded_suite_jsonl():
    jl = SU.parse_uploaded_suite("t.jsonl", b'{"prompt":"a"}\n{"id":"x2","prompt":"b","rule":"valid_json"}\n\n')
    assert len(jl) == 2
    assert jl[0]["id"] == "custom_0"
    assert jl[1]["rule"] == "valid_json"


def test_parse_uploaded_suite_csv_header_normalization():
    csv_rows = SU.parse_uploaded_suite("t.csv", "Prompt,Reference,ID\nhello,world,r1\n".encode("utf-8-sig"))
    assert csv_rows[0]["prompt"] == "hello"
    assert csv_rows[0]["id"] == "r1"


def test_duplicate_ids_rejected():
    with pytest.raises(ValueError):
        SU.parse_uploaded_suite("t.jsonl", b'{"prompt":"a","id":"dup"}\n{"prompt":"b","id":"dup"}\n')


def test_corrupt_utf8_clean_value_error():
    with pytest.raises(ValueError):
        SU.parse_uploaded_suite("t.jsonl", b"\xff\xfe\x00bad")


def test_builtin_suite_eight_unique_items_without_datasets():
    suite = SU.build_default_suite(samples_per_category=0, include_constraints=True, include_hallucinations=True)
    ids = [x["id"] for x in suite]
    assert len(suite) == 8
    assert len(set(ids)) == 8


# ================================================================ E) core/installer.py
def test_cuda_version_numeric_sorting():
    key = IN._cuda_version_key
    assert key("llama-b1-bin-win-cuda-13.5-x64.zip") > key("llama-b1-bin-win-cuda-12.8-x64.zip")


def _host_arch() -> str:
    return "arm64" if _platform.machine().lower() in ("arm64", "aarch64") else "x64"


def test_windows_selects_highest_cuda_and_matching_cudart():
    arch = _host_arch()
    assets = [
        {"name": f"llama-b7000-bin-win-cuda-12.4-{arch}.zip"},
        {"name": f"cudart-llama-bin-win-cuda-12.4-{arch}.zip"},
        {"name": f"llama-b7000-bin-win-cpu-{arch}.zip"},
        {"name": f"llama-b7000-bin-win-cuda-13.5-{arch}.zip"},
        {"name": f"cudart-llama-bin-win-cuda-13.5-{arch}.zip"},
    ]
    sel = IN._select_platform_assets(assets, "windows")
    assert len(sel) == 2
    assert sel[0]["name"].endswith(f"13.5-{arch}.zip")
    assert "cudart" in sel[1]["name"]
    assert "13.5" in sel[1]["name"]


def test_mismatched_cudart_rejected():
    arch = _host_arch()
    assets_mix = [
        {"name": f"llama-b7000-bin-win-cuda-13.5-{arch}.zip"},
        {"name": f"cudart-llama-bin-win-cuda-12.4-{arch}.zip"},
    ]
    assert len(IN._select_platform_assets(assets_mix, "windows")) == 1


def test_macos_numeric_sorting_b10000_over_b999():
    arch = _host_arch()
    assets_mac = [
        {"name": f"llama-b999-bin-macos-{arch}.tar.gz"},
        {"name": f"llama-b10000-bin-macos-{arch}.tar.gz"},
    ]
    assert IN._select_platform_assets(assets_mac, "macos")[0]["name"].startswith("llama-b10000")


@pytest.mark.skipif(sys.platform != "win32", reason="Kilitli-dosya testi yalnizca Windows'ta gecerli")
def test_purge_tools_dir_locked_binary_windows():
    with tempfile.TemporaryDirectory() as td:
        tools = Path(td) / "tools"; tools.mkdir()
        staging = tools / "_staging_tmp"; staging.mkdir()
        (tools / "normal.exe").write_text("x")
        (staging / "keep.bin").write_text("y")
        locked = tools / "llama-server.exe"; locked.write_text("z")
        fh = open(locked, "r+b")
        try:
            with pytest.raises(RuntimeError) as ei:
                IN._purge_tools_dir(tools, staging, "llama-server.exe")
            assert "currently in use" in str(ei.value)
            # staging korunur, kilotsizler silinir
            assert (staging / "keep.bin").exists()
            assert not (tools / "normal.exe").exists()
        finally:
            fh.close()
        IN._purge_tools_dir(tools, staging, "baska.exe")
        assert not (tools / "llama-server.exe").exists()


# ================================================================ F) core/hardware.py
class _Tier:
    def __init__(s, t): s.tier = t


@pytest.mark.parametrize("requested,tier_name,expected", [
    (2048, "high", 4096),
    (512, "mid", 2048),
    (8192, "high", 16384),  # cap
])
def test_recommended_context_size(requested, tier_name, expected):
    assert HW.recommended_context_size(requested, _Tier(tier_name)) == expected


def test_detect_network_info_returns_3tuple_without_exception():
    lbl, sub, _tip = HW._detect_network_info()
    assert isinstance(lbl, str) and bool(lbl) and bool(sub)


def test_detect_cpu_usage_pct_in_range():
    pct = HW._detect_cpu_usage_pct()
    assert 0.0 <= pct <= 100.0


# ================================================================ G) core/telemetry.py
@pytest.fixture(scope="module")
def telemetry_url() -> str:
    return TM.ensure_telemetry_server(str(_ROOT))


def test_telemetry_url_format(telemetry_url):
    assert telemetry_url.startswith("http://127.0.0.1:")
    assert telemetry_url.endswith("/metrics")


def test_metrics_endpoint_returns_200_with_all_keys(telemetry_url):
    port = int(telemetry_url.rsplit(":", 1)[1].split("/")[0])
    s = socket.create_connection(("127.0.0.1", port), timeout=10)
    try:
        s.sendall(b"GET /metrics HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
        raw = b""
        while True:
            chunk = s.recv(65536)
            if not chunk:
                break
            raw += chunk
    finally:
        s.close()
    head, _, body = raw.partition(b"\r\n\r\n")
    data = json.loads(body.decode())
    need = {"gpu_util_str", "gpu_pct", "ram_pct_str", "ram_pct", "cpu_pct_str", "cpu_pct",
            "disk_val", "disk_pct_str", "disk_pct", "net_in", "net_out"}
    assert b"200" in head.split(b"\r\n")[0]
    assert need.issubset(data.keys())


def test_concurrent_collect_live_metrics_net_lock():
    errs: list = []

    def worker():
        try:
            for _ in range(3):
                TM.collect_live_metrics(str(_ROOT))
        except Exception as exc:
            errs.append(repr(exc))

    ths = [threading.Thread(target=worker) for _ in range(8)]
    [t.start() for t in ths]
    [t.join() for t in ths]
    assert not errs


# ================================================================ H) core/exceptions.py
def test_download_cancelled_is_runtime_error_subclass():
    assert issubclass(EX.DownloadCancelled, RuntimeError)


# ================================================================ bagimsiz (script) mod
if __name__ == "__main__":
    raise SystemExit(pytest.main([str(Path(__file__).resolve()), "-v"]))
