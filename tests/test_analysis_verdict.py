"""test_analysis_verdict.py — core/analysis.py yorulum katmani testleri (P-A/P-B/P-C).

Soz dizmesi assets/judge_data.json ('report_labels') curated verisidir; testler
exact cumle metnini degil RENDER mantigini, anlamlilik kurallarini, yukselson
bozunmeyi (graceful degradation) ve determinizmi dogrular.
"""
from __future__ import annotations

import pytest

import core.analysis as AN
import core.judge as J
from core.data_engine import WINNER_BASE, WINNER_GGUF, WINNER_TIE


@pytest.fixture(autouse=True)
def _reset_judge_data_memo():
    """_load_judge_data mtime memo'su testler arasi guvenli olsun."""
    J._JUDGE_DATA_CACHE["stamp"] = "INIT"
    yield
    J._JUDGE_DATA_CACHE["stamp"] = "INIT"


BASE_KW = dict(
    label_a="Base-Qwen", label_b="Finetuned-Q4",
    scores_a=[7, 8, 6, 9, 5], scores_b=[8, 9, 7, 8, 7],
    winners=[WINNER_GGUF, WINNER_GGUF, WINNER_BASE, WINNER_GGUF, WINNER_TIE],
    diff_ci=(0.4, 1.6),
)


# ---------------------------------------------------------------- P-A: ozet
def test_summary_b_better_significant():
    s = AN.build_verdict_summary(**BASE_KW)
    assert s["state"] == "ok"
    assert s["headline"] == "b_better"
    st = s["stats"]
    assert (st["wins_b"], st["wins_a"], st["ties"]) == (3, 1, 1)
    assert st["significant"] is True
    assert st["mean_a"] == pytest.approx(7.0)
    assert st["mean_b"] == pytest.approx(7.8)
    assert s["lines"] and any("Hakem değerlendirmesinde" in l for l in s["lines"])


def test_summary_a_better_significant():
    kw = dict(BASE_KW)
    kw["scores_a"] = [9, 9, 8, 9, 9]
    kw["scores_b"] = [6, 7, 5, 6, 7]
    kw["winners"] = [WINNER_BASE] * 4 + [WINNER_TIE]
    kw["diff_ci"] = (-2.0, -0.8)
    s = AN.build_verdict_summary(**kw)
    assert s["headline"] == "a_better"
    assert s["stats"]["significant"] is True
    assert any("Özet Karar" in l for l in s["lines"])  # karar blogu


def test_summary_ci_covers_zero_not_significant():
    kw = dict(BASE_KW)
    kw["diff_ci"] = (-0.5, 0.9)
    s = AN.build_verdict_summary(**kw)
    assert s["stats"]["significant"] is False
    # One cikan model var ama kanitlanamadi -> "Bu karsilastirmada one cikan" maddesi
    # (banner ile celiskili gorunmez; decision_similar yalniz gercek beraberede)
    assert any("Bu karşılaştırmada öne çıkan" in l for l in s["lines"])


def test_summary_no_scores_state():
    s = AN.build_verdict_summary(label_a="A", label_b="B", scores_a=[], scores_b=[], winners=[])
    assert s["state"] == "no_judge"
    assert s["lines"], "no_judge bilgilendirme satiri bos olmamali"


def test_summary_ci_none_single_pair_sig_none():
    s = AN.build_verdict_summary(label_a="A", label_b="B", scores_a=[8], scores_b=[7],
                                 winners=[WINNER_BASE], diff_ci=None)
    assert s["state"] == "ok"
    assert s["stats"]["significant"] is None
    assert any("hesaplanamadı" in l or "unavailable" in l for l in s["lines"])


def test_summary_headline_tie_from_wins():
    s = AN.build_verdict_summary(label_a="A", label_b="B", scores_a=[7, 7], scores_b=[7, 7],
                                 winners=[WINNER_TIE, WINNER_TIE], diff_ci=(-0.2, 0.2))
    assert s["headline"] == "tie"


def test_summary_headline_from_mean_diff_without_winners():
    # winner kolonu yoksa headline ortalama farktacik turetilir
    s = AN.build_verdict_summary(label_a="A", label_b="B", scores_a=[5, 5, 5], scores_b=[9, 9, 9],
                                 winners=[], diff_ci=None)
    assert s["headline"] == "b_better"


def test_summary_labels_missing_degrades(monkeypatch, tmp_path):
    monkeypatch.setattr(J, "JUDGE_DATA_FILE", tmp_path / "nope.json")
    s = AN.build_verdict_summary(**BASE_KW)
    assert s["state"] == "labels_missing"
    assert s["lines"] == []


def test_summary_speed_direction_and_ratio():
    s = AN.build_verdict_summary(label_a="A", label_b="B", scores_a=[7], scores_b=[8],
                                 winners=[], speed_a=[10.0], speed_b=[20.0],
                                 latency_a=[2.0], latency_b=[1.0])
    st = s["stats"]
    assert st["speed_faster"] == "B"
    assert st["speed_ratio"] == pytest.approx(2.0)
    assert any("hızlı" in l or "faster" in l for l in s["lines"])


def test_summary_speed_zero_guard():
    s = AN.build_verdict_summary(label_a="A", label_b="B", scores_a=[7], scores_b=[8],
                                 winners=[], speed_a=[0.0], speed_b=[0.0])
    assert s["stats"]["speed_ratio"] is None


def test_summary_english_lang():
    s = AN.build_verdict_summary(judge_lang="en", **BASE_KW)
    assert s["lang"] == "en"
    assert any("judge evaluation" in l for l in s["lines"])


# ---------------------------------------------------------------- P-D: etiketler
def test_report_labels_tr_en_key_parity():
    tr = J.get_report_labels("tr")
    en = J.get_report_labels("en")
    assert set(tr["card"]) == set(en["card"])
    assert set(tr["glossary"]) == set(en["glossary"])
    assert tr["card"]["title"] and en["card"]["title"]
    assert tr["card"]["title"] != en["card"]["title"]


def test_report_labels_missing_file_skeleton(monkeypatch, tmp_path):
    monkeypatch.setattr(J, "JUDGE_DATA_FILE", tmp_path / "nope.json")
    lab = J.get_report_labels("en")
    assert lab["card"]["title"] == ""  # bos-string iskelet — KeyError yok
    assert lab["glossary"] == {}


# ---------------------------------------------------------------- P-B: barlar
def test_bars_html_renders_and_escapes():
    h = AN.comparison_bars_html(
        [{"name": "Judge <score>", "a": 7.0, "b": 8.2, "fmt": ".1f", "max": 10.0},
         {"name": "Rule Pass", "a": None, "b": 90.0, "percent": True, "fmt": ".0f"}],
        "A&B", "B<C")
    assert "Judge &lt;score&gt;" in h
    assert "A&amp;B" in h and "B&lt;C" in h
    assert "\u2014" in h  # None deger -> em dash
    assert h.count("vc-bar-row") >= 2


def test_bars_html_none_renders_em_dash():
    h = AN.comparison_bars_html([{"name": "x", "a": None, "b": 1.0}], "A", "B")
    assert "\u2014" in h


def test_bars_html_zero_scale_guard():
    h = AN.comparison_bars_html([{"name": "x", "a": 0.0, "b": 0.0}], "A", "B")
    assert "vc-bar-row" in h  # ZeroDivisionError yok


def test_bars_html_delta_direction():
    # A'ya gore B daha iyi (yuksek olan iyi) -> yesil delta; lower_better -> tersi
    h1 = AN.comparison_bars_html([{"name": "score", "a": 5.0, "b": 8.0, "delta_fmt": "+.1f"}], "A", "B")
    assert "#4ade80" in h1  # delta YESIL (B daha yuksek)
    h2 = AN.comparison_bars_html([{"name": "latency", "a": 5.0, "b": 8.0, "lower_better": True}], "A", "B")
    assert "#f87171" in h2  # latency'de B yuksek -> KIRMIZI


# ---------------------------------------------------------------- P-C: markdown raporu
def test_report_markdown_core_content_deterministic():
    s = AN.build_verdict_summary(**BASE_KW)
    kw = dict(
        title="Run X",
        label_a="A",
        label_b="B",
        judge_model="gpt-6.1-terra",
        judge_lang="tr",
        summary=s,
        generated_at="2026-12-19 12:00",
    )
    md1 = AN.build_report_markdown(**kw)
    md2 = AN.build_report_markdown(**kw)
    assert md1 == md2
    assert "# Run X" in md1
    assert "gpt-6.1-terra" in md1
    assert "Hakem değerlendirmesinde" in md1  # <-- Eskiden burada "Kazanan" yazıyordu
    assert "LLM Eval Lab" in md1


def test_report_markdown_table_rows_and_heading():
    s = AN.build_verdict_summary(**BASE_KW)
    md = AN.build_report_markdown(title="R", label_a="A", label_b="B", judge_model="m",
                                  judge_lang="en", summary=s,
                                  table_rows=[("Judge Score", "7.0", "7.8")],
                                  generated_at="t")
    assert "## Results" in md
    assert "| Judge Score | 7.0 | 7.8 |" in md


def test_report_markdown_no_judge_state():
    s = AN.build_verdict_summary(label_a="A", label_b="B", scores_a=[], scores_b=[], winners=[])
    md = AN.build_report_markdown(title="R", label_a="A", label_b="B", judge_model="",
                                  judge_lang="tr", summary=s, generated_at="t")
    assert "henüz judge skoru yok" in md


def test_fmt_renders_real_numbers_regression():
    # Regresyon (2026-12-19): format() spec'i bukurssluz olmali — "{:.1f}" tarzı
    # süslü spec ValueError -> _fmt sessizce em-dash donuyordu.
    assert AN._fmt(8.2) == "8.2"
    assert AN._fmt(7.25, ".2f") == "7.25"
    assert AN._fmt(41.0, ".0f") == "41"
    s = AN.build_verdict_summary(label_a="A", label_b="B",
                                 scores_a=[8], scores_b=[7],
                                 winners=[WINNER_GGUF])
    assert any("8.0" in ln and "7.0" in ln for ln in s["lines"])


def test_bars_render_numeric_values():
    h = AN.comparison_bars_html(
        [{"name": "S", "a": 7.0, "b": 8.2, "fmt": ".1f", "max": 10.0}], "A", "B")
    assert "7.0" in h and "8.2" in h


def test_decision_bullets_significant():
    s = AN.build_verdict_summary(**BASE_KW, speed_a=[50.0]*5, speed_b=[40.0]*5)
    blocks = [l for l in s["lines"] if "Özet Karar" in l]
    assert blocks, "karar blogu yok"
    block = blocks[0]
    assert "Kalite öncelikliyse" in block and "Hız öncelikliyse" in block
    # hiz maddesi hizli olanı (A=Base-Qwen) adlandirmali
    assert "Base-Qwen" in block.split("Hız öncelikliyse")[1]


def test_decision_similar_wording():
    # Gerçek berabere (kazananlar da tie) -> decision_similar; dogal dil dokum
    kw = dict(BASE_KW); kw["diff_ci"] = (-0.5, 0.9); kw["winners"] = [WINNER_TIE] * 5
    s = AN.build_verdict_summary(**kw)
    line = next(l for l in s["lines"] if "Bu karşılaştırmada net bir kazanan çıkmadı" in l)
    assert "beşinde berabere kaldılar" in line


def test_decision_leading_when_not_significant():
    # Regresyon: one cikan model var (kazanma bazli) ama CI 0'i kapsiyor ->
    # banner ile karar maddesi celismemeli; dogal dil kazanma dokumu gelmeli.
    kw = dict(BASE_KW); kw["diff_ci"] = (-0.5, 0.9)   # kazanma: B 3 · A 1 · T 1 -> b_better
    s = AN.build_verdict_summary(**kw)
    block = next(l for l in s["lines"] if "Bu karşılaştırmada öne çıkan" in l)
    assert "Model B" in block and "Finetuned-Q4" in block
    # Dogal dil dokum (2026-12-20): A=1, B=3, T=1
    assert "bir tanesinde A (`Base-Qwen`)" in block
    assert "üçünde B (`Finetuned-Q4`)" in block
    assert "bir tanesinde berabere kaldılar" in block
    assert "5 soru" in block
    # Duzen (2026-12-20): "Modellere verilen..." kendi madde satirinda,
    # dokum maddeleri girintili (2 bosluk = iceriden ul)
    assert "\n- Modellere verilen prompt'lardan:" in block
    assert "\n  - üçünde B" in block
    # Kazanan banner'i da yerinde (celiski yok)
    assert any("öne geçti" in l for l in s["lines"])


def test_md_bullets_nested():
    # 2026-12-20: girintili maddeler iceriden <ul> uretmeli (kazanma dokumu)
    html = AN.md_bullets_html("- a\n  - b\n  - c\n- d")
    assert html == "<ul><li>a<ul><li>b</li><li>c</li></ul></li><li>d</li></ul>"
    # duz (girintisiz) liste eski davranisini korumali
    assert AN.md_bullets_html("- a\n- b") == "<ul><li>a</li><li>b</li></ul>"


def test_extra_metrics_percent_style_tr():
    s = AN.build_verdict_summary(**BASE_KW, rule_a=[True]*8+[False]*2, rule_b=[True]*9+[False])
    line = next(l for l in s["lines"] if "Ek Metrikler" in l)
    assert "%80" in line and "%90" in line  # TR yuzde oneki


def test_speed_subject_not_inverted_regression():
    # Regresyon (kullanicinin yakaladigi bug): B kalitede kazanir + B yavas
    # -> hiz satiri ve karar maddesi hizli olanı (A) dogru adlandirmali.
    s = AN.build_verdict_summary(label_a="A-model", label_b="B-model",
                                 scores_a=[7]*4, scores_b=[8]*4,
                                 winners=[WINNER_GGUF]*4,
                                 speed_a=[57.0]*4, speed_b=[41.0]*4,
                                 diff_ci=(0.3, 1.3))
    sp = next(l for l in s["lines"] if "Hız ve Gecikme" in l)
    assert "A-model" in sp.split("daha hızlı")[0]
    dec = next(l for l in s["lines"] if "Özet Karar" in l)
    assert "A-model" in dec.split("Hız öncelikliyse")[1]


def test_bars_delta_precision_follows_fmt():
    # Regresyon: delta, deger formatinin hassasiyetini izlemeli ("+46.20" degil "+46.2")
    h = AN.comparison_bars_html([{"name": "S", "a": 19.7, "b": 65.9, "fmt": ".1f"}], "A", "B")
    assert "+46.2" in h and "+46.20" not in h
    h2 = AN.comparison_bars_html([{"name": "L", "a": 6.3, "b": 0.8, "fmt": ".1f", "lower_better": True}], "A", "B")
    assert "-5.5" in h2 and "-5.51" not in h2


def test_bars_delta_has_own_column():
    h = AN.comparison_bars_html([{"name": "x", "a": 1.0, "b": 2.0}], "A", "B")
    assert "vc-bar-delta" in h
    assert "vc-bar-head" in h


def test_winner_line_n1_fluent_turkish():
    s = AN.build_verdict_summary(
        label_a="A",
        label_b="B",
        scores_a=[8],
        scores_b=[9],
        winners=[WINNER_GGUF],
        judge_lang="tr",
    )
    line = next(l for l in s["lines"] if "Hakem değerlendirmesinde" in l)
    assert line == "Hakem değerlendirmesinde **Model B** (`B`) öne geçti."


def test_speed_line_explicit_a_b_labels():
    s = AN.build_verdict_summary(
        label_a="A-model",
        label_b="B-model",
        scores_a=[7] * 4,
        scores_b=[8] * 4,
        winners=[WINNER_GGUF] * 4,
        speed_a=[20.6] * 4,
        speed_b=[65.8] * 4,
        latency_a=[6.0] * 4,
        latency_b=[0.8] * 4,
        diff_ci=(0.3, 1.3),
    )
    sp = next(l for l in s["lines"] if "Hız ve Gecikme" in l)
    assert "Model A **20.6** · Model B **65.8** tok/sn" in sp
    assert "Model A **6.0 sn** · Model B **0.8 sn**" in sp


def test_score_line_clarity():
    s = AN.build_verdict_summary(
        label_a="A",
        label_b="B",
        scores_a=[8],
        scores_b=[9],
        winners=[WINNER_GGUF],
    )
    line = next(l for l in s["lines"] if "Ortalama Skor" in l)
    assert "10 üzerinden" in line and "puan farkı" in line and "+1.0" in line


def test_summary_line_keys_parallel():
    s = AN.build_verdict_summary(**BASE_KW)
    assert len(s["line_keys"]) == len(s["lines"])
    assert "score_line" in s["line_keys"]
    assert s["line_keys"][0] in ("winner_b", "winner_a", "winner_tie")


def test_bars_html_has_column_headers():
    h = AN.comparison_bars_html([{"name": "Judge Score (/10)", "a": 7.0, "b": 8.0}], "A", "B")
    assert "vc-bar-head" in h
    assert "Fark (B−A)" in h


# ---------------------------------------------------------------- birlesik karar karti (2026-12-19)
def test_verdict_card_html_structure():
    s = AN.build_verdict_summary(**BASE_KW)
    h = AN.verdict_card_html(
        title="\u2696\ufe0f Genel De\u011ferlendirme ve Karar",
        judge_model="gpt-6.1-terra",
        heading="Genel De\u011ferlendirme",
        body_markdown="- **G\u00fccenilirlik:** `[-1.0, +2.0]` \u2192 anlaml\u0131 de\u011fil\n- **H\u0131z:** B daha h\u0131zl\u0131",
        score_a=s["stats"]["mean_a"], score_b=s["stats"]["mean_b"],
        score_label_a="Model \U0001F170\ufe0f Puan\u0131", score_label_b="Model \U0001F171\ufe0f Puan\u0131",
        banner_markdown=AN.summary_banner_markdown(s),
        bars=([{"name": "Judge Score (/10)", "a": 7.0, "b": 8.0, "max": 10.0}], "Base-Qwen", "Finetuned-Q4"),
        tokens_note="\U0001FA99 Toplam: **699**",
    )
    # 1) Baslik: ortalanmis ⚖️ + baslik + judge rozeti
    assert '<div class="vcb-title">' in h
    assert '<span class="vcb-icon">\u2696\ufe0f</span>' in h
    assert 'Genel De\u011ferlendirme ve Karar' in h
    assert 'class="vcb-badge"' in h and "gpt-6.1-terra" in h
    # 2) Kazanan seridi (st.success benzeri sarit)
    assert '<div class="vcb-banner">' in h and "Hakem de\u011ferlendirmesinde" in h
    # 3) Puan kutulari + delta haplari (iki kutu; B one gecti -> ↑ yesil / ↓ kirmizi)
    assert h.count('class="vcb-mbox"') == 2
    assert "vcb-pill up" in h and "vcb-pill dn" in h
    # 4) Altin tokmak + bolum basligi + madde govdesi
    assert '<div class="vcb-sec-head">' in h and '<span class="vcb-gavel">' in h
    assert "Genel De\u011ferlendirme:" in h
    assert "<li><strong>G\u00fccenilirlik:</strong>" in h
    # 5) Cubuklar + 6) token notu
    assert "vc-bars-wrap" in h
    assert '<div class="vcb-tokens">' in h and "699" in h


def test_verdict_card_html_escapes_and_degrades():
    h = AN.verdict_card_html(
        title="T", judge_model="", heading="Gerek\u00e7e",
        body_markdown="- <script>x</script> **kal\u0131n**",
        score_a=None, score_b=8.0,
        score_label_a="Model \U0001F170\ufe0f Puan\u0131", score_label_b="Model \U0001F171\ufe0f Puan\u0131",
        banner_markdown="<script>y</script>",
    )
    assert "<script>" not in h                    # banner + govde escape edildi
    assert 'class="vcb-badge"' not in h           # bos judge -> rozet yok (CSS sinifi sayilmiyor)
    assert "<strong>kal\u0131n</strong>" in h     # md-lite yine calisir
    assert '<span class="vcb-pill' not in h       # bir taraf None -> delta hapi yok
    assert "\u2014" in h                          # None puan -> em dash


def test_verdict_card_score_format_and_arrows():
    h = AN.verdict_card_html(
        title="T", judge_model="j", heading="H", body_markdown="",
        score_a=8.0, score_b=9.0,
        score_label_a="Model \U0001F170\ufe0f Puan\u0131", score_label_b="Model \U0001F171\ufe0f Puan\u0131",
    )
    assert ">8 / 10</div>" in h and ">9 / 10</div>" in h    # tam sayi -> ondalik yok
    assert "\u2193 -1</span>" in h and "\u2191 +1</span>" in h   # delta oklari
    h2 = AN.verdict_card_html(
        title="T", judge_model="j", heading="H", body_markdown="",
        score_a=8.7, score_b=7.0,
        score_label_a="A", score_label_b="B",
    )
    assert ">8.7 / 10</div>" in h2 and "\u2191 +1.7</span>" in h2


def test_md_bullets_html_groups_and_escapes():
    out = AN.md_bullets_html("- a\n- b\n\n**\u00d6zet:**\n- c")
    assert out.count("<ul>") == 2                 # bos satir listeyi boler
    assert "<li>a</li>" in out and "<li>c</li>" in out
    assert "<p><strong>\u00d6zet:</strong></p>" in out
    esc = AN.md_bullets_html("- <b>x</b>")
    assert "<b>" not in esc and "&lt;b&gt;" in esc
    assert AN.md_bullets_html("") == ""
    assert AN.md_bullets_html(None) == ""


def test_md_bullets_renders_model_ref_spans():
    # core.judge reason'a <span class="judge-model-ref"> enjekte eder; render
    # bunu .vcb-model-ref span'ina cevirir — ham kod sizmamali (kullanici raporu).
    raw = ('- <span class="judge-model-ref">Model A (Qwen)</span> daha iyi; '
           '<span class="judge-model-ref">Model B</span> zayif.')
    out = AN.md_bullets_html(raw)
    assert '<span class="vcb-model-ref">Model A (Qwen)</span>' in out
    assert "&lt;span" not in out          # escape edilmis ham span kodu sizmiyor
    assert "judge-model-ref" not in out   # eski sinif adi kaldirildi
    # Diger HTML'ler yine escape edilir
    out2 = AN.md_bullets_html("- <script>x</script>")
    assert "<script>" not in out2 and "&lt;script&gt;" in out2
    # Cift escape onlenir: judge.py tarafindan escape edilmis icerik normalize edilir
    out3 = AN.md_bullets_html('- <span class="judge-model-ref">Q&amp;Q</span>')
    assert ">Q&amp;Q<" in out3


def test_winner_banner_markdown_tr_en():
    tr = J.get_judge_ui_labels("tr")
    en = J.get_judge_ui_labels("en")
    assert AN.winner_banner_markdown(WINNER_GGUF, label_a="La", label_b="Lb", ui_labels=tr) == \
        "\U0001F3C6 **Kazanan:** \U0001F171\ufe0F `Lb`"
    assert AN.winner_banner_markdown(WINNER_BASE, label_a="La", label_b="Lb", ui_labels=tr) == \
        "\U0001F3C6 **Kazanan:** \U0001F170\ufe0F `La`"
    assert AN.winner_banner_markdown(WINNER_TIE, label_a="La", label_b="Lb", ui_labels=tr) == \
        "\U0001F91D **Berabere**"
    assert AN.winner_banner_markdown(None, label_a="La", label_b="Lb", ui_labels=tr) == ""
    assert AN.winner_banner_markdown(WINNER_GGUF, label_a="La", label_b="Lb", ui_labels=en) == \
        "\U0001F3C6 **Winner:** \U0001F171\ufe0F `Lb`"


def test_summary_banner_markdown():
    s = AN.build_verdict_summary(**BASE_KW)
    b = AN.summary_banner_markdown(s)
    assert b.startswith("\U0001F3C6 ") and "Hakem de\u011ferlendirmesinde" in b
    s_tie = AN.build_verdict_summary(label_a="A", label_b="B", scores_a=[7], scores_b=[7],
                                     winners=[WINNER_TIE])
    assert AN.summary_banner_markdown(s_tie).startswith("\U0001F91D ")
    s_none = AN.build_verdict_summary(label_a="A", label_b="B", scores_a=[], scores_b=[], winners=[])
    assert AN.summary_banner_markdown(s_none) == ""


def test_ui_labels_eval_heading_parity():
    tr = J.get_judge_ui_labels("tr")
    en = J.get_judge_ui_labels("en")
    assert set(tr) == set(en)                     # TR/EN etiket paritesi
    assert tr["eval_heading"] == "Genel De\u011ferlendirme"
    assert en["eval_heading"] == "Overall Evaluation"
    assert tr["reason"] == "Gerek\u00e7e" and en["reason"] == "Rationale"
    assert "{n}" in tr["reasons_title"] and "{n}" in en["reasons_title"]
