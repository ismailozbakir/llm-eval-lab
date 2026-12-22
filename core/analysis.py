"""core/analysis.py — Karşılaştırma yorum katmanı (karar kartı, barlar, rapor dışa aktarımı)."""
from __future__ import annotations

import html
import logging
import re
import time
from typing import Any, Sequence

from core.data_engine import WINNER_BASE, WINNER_GGUF, WINNER_TIE
from core.judge import GAVEL_ICON_SVG, get_report_labels

logger = logging.getLogger(__name__)

SPEED_EQUIVALENT_RATIO = 1.15
_EM_DASH = "—"


def _mean(values: Sequence[Any] | None) -> float | None:
    if not values:
        return None
    vals: list[float] = []
    for v in values:
        if v is None:
            continue
        try:
            vals.append(float(v))
        except (TypeError, ValueError):
            continue
    return (sum(vals) / len(vals)) if vals else None


def _pct_true(values: Sequence[Any] | None) -> float | None:
    if not values:
        return None
    vals = [v for v in values if v is not None]
    if not vals:
        return None
    return round(sum(1 for v in vals if bool(v)) / len(vals) * 100.0, 1)


def _fmt(x: float | None, spec: str = ".1f") -> str:
    if x is None:
        return _EM_DASH
    try:
        return format(float(x), spec)
    except (TypeError, ValueError):
        return _EM_DASH


def _as_float_or_none(v: Any) -> float | None:
    if v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


# Dogal dil sayi bicimleri (2026-12-20): kazanma dokumu "ucunde A, bir tanesinde B"
# seklinde okunur — sayi yerine kelime. >11 icin "N tanesinde" yedek bicim.
_TR_LOC: dict[int, str] = {
    1: "bir tanesinde", 2: "ikisinde", 3: "üçünde", 4: "dördünde", 5: "beşinde",
    # 6 icin kulaga dogru tek bicim "alti tanesinde" (kisa bicimi yok);
    # 7-10 kisa bicimler. 11+ icin yedek "N tanesinde".
    6: "altı tanesinde", 7: "yedinde", 8: "sekizinde", 9: "dokuzunda", 10: "onunda",
}
_EN_NUM: dict[int, str] = {
    1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven",
    8: "eight", 9: "nine", 10: "ten", 11: "eleven",
}


def _loc_tr(n: int) -> str:
    return _TR_LOC.get(int(n), f"{int(n)} tanesinde")


def _loc_en(n: int) -> str:
    w = _EN_NUM.get(int(n), str(int(n)))
    return f"in {w} prompt{'s' if w != 'one' else ''}"


def build_verdict_summary(
    *,
    label_a: str,
    label_b: str,
    scores_a: Sequence[Any],
    scores_b: Sequence[Any],
    winners: Sequence[Any] = (),
    rule_a: Sequence[Any] | None = None,
    rule_b: Sequence[Any] | None = None,
    rouge_a: Sequence[Any] | None = None,
    rouge_b: Sequence[Any] | None = None,
    latency_a: Sequence[Any] | None = None,
    latency_b: Sequence[Any] | None = None,
    speed_a: Sequence[Any] | None = None,
    speed_b: Sequence[Any] | None = None,
    diff_ci: tuple[float, float] | None = None,
    judge_lang: str = "tr",
) -> dict:
    lang = "tr" if (judge_lang or "tr").lower() == "tr" else "en"
    card = get_report_labels(lang).get("card") or {}
    if not card.get("title"):
        logger.error("report_labels.card missing/empty in judge data; verdict card degraded.")
        return {
            "lang": lang,
            "state": "labels_missing",
            "headline": None,
            "stats": {},
            "lines": [],
            "line_keys": [],
        }

    def _render(key: str, **ctx: Any) -> str:
        tpl = card.get(key, "")
        if not tpl:
            return ""
        try:
            return tpl.format(**ctx)
        except (KeyError, IndexError, ValueError) as exc:
            logger.warning("verdict_card label %r could not be formatted (%s).", key, exc)
            return tpl

    def _add(key: str, text: str) -> None:
        if text:
            lines.append(text)
            line_keys.append(key)

    paired = [
        (float(a), float(b))
        for a, b in zip(scores_a, scores_b)
        if _as_float_or_none(a) is not None and _as_float_or_none(b) is not None
    ]
    n_judged = len(paired)
    if n_judged == 0:
        return {
            "lang": lang,
            "state": "no_judge",
            "headline": None,
            "stats": {"n_judged": 0},
            "lines": [card.get("no_judge", "")],
            "line_keys": ["no_judge"],
        }

    sa = [a for a, _ in paired]
    sb = [b for _, b in paired]
    mean_a = _mean(sa)
    mean_b = _mean(sb)
    mean_diff = (mean_b - mean_a) if (mean_a is not None and mean_b is not None) else None

    wins_a = sum(1 for w in winners if w == WINNER_BASE)
    wins_b = sum(1 for w in winners if w == WINNER_GGUF)
    ties = sum(1 for w in winners if w == WINNER_TIE)

    significant: bool | None = None
    ci_str = _EM_DASH
    if diff_ci is not None:
        try:
            lo, hi = float(diff_ci[0]), float(diff_ci[1])
            significant = bool(lo > 0 or hi < 0)
            ci_str = f"[{lo:+.2f}, {hi:+.2f}]"
        except (TypeError, ValueError, IndexError):
            significant = None

    if wins_a + wins_b + ties > 0:
        headline = "b_better" if wins_b > wins_a else ("a_better" if wins_a > wins_b else "tie")
    elif mean_diff is not None:
        headline = "b_better" if mean_diff > 0.25 else ("a_better" if mean_diff < -0.25 else "tie")
    else:
        headline = None

    rule_pa = _pct_true(rule_a)
    rule_pb = _pct_true(rule_b)
    rg_a = _mean(rouge_a)
    rg_b = _mean(rouge_b)
    lat_a = _mean(latency_a)
    lat_b = _mean(latency_b)
    sp_a = _mean(speed_a)
    sp_b = _mean(speed_b)

    speed_ratio: float | None = None
    faster: str | None = None
    if sp_a is not None and sp_b is not None and sp_a > 0 and sp_b > 0:
        hi_sp, lo_sp = max(sp_a, sp_b), min(sp_a, sp_b)
        speed_ratio = round(hi_sp / lo_sp, 2)
        faster = "A" if sp_a >= sp_b else "B"

    lines: list[str] = []
    line_keys: list[str] = []
    ctx_common = dict(
        label_a=label_a,
        label_b=label_b,
    )

    if headline == "b_better":
        _add("winner_b", _render("winner_b", **ctx_common))
    elif headline == "a_better":
        _add("winner_a", _render("winner_a", **ctx_common))
    elif headline == "tie":
        _add("winner_tie", _render("winner_tie", **ctx_common))

    if mean_a is not None and mean_b is not None:
        _add(
            "score_line",
            _render(
                "score_line",
                mean_b=_fmt(mean_b),
                mean_a=_fmt(mean_a),
                diff=_fmt(mean_diff, "+.1f"),
            ),
        )
        ci_key = (
            "ci_line_sig"
            if significant is True
            else "ci_line_similar" if significant is False else "ci_line_none"
        )
        _add(ci_key, _render(ci_key, ci=ci_str))

    segments: list[str] = []
    if rule_pa is not None or rule_pb is not None:
        segments.append(
            _render("seg_rules", rule_b=_fmt(rule_pb, ".0f"), rule_a=_fmt(rule_pa, ".0f"))
        )
    if rg_a is not None or rg_b is not None:
        segments.append(
            _render("seg_rouge", rouge_b=_fmt(rg_b, ".2f"), rouge_a=_fmt(rg_a, ".2f"))
        )
    if segments:
        _add("extra_line", _render("extra_line", segments=" \u00b7 ".join(segments)))

    fast_label: str | None = None
    if speed_ratio is not None and faster is not None and speed_ratio >= SPEED_EQUIVALENT_RATIO:
        if faster == "A":
            fast_label, slow_label = f"Model A (`{label_a}`)", f"Model B (`{label_b}`)"
            fast_sp, slow_sp = sp_a, sp_b
            fast_lat, slow_lat = lat_a, lat_b
        else:
            fast_label, slow_label = f"Model B (`{label_b}`)", f"Model A (`{label_a}`)"
            fast_sp, slow_sp = sp_b, sp_a
            fast_lat, slow_lat = lat_b, lat_a
        _add(
            "speed_line",
            _render(
                "speed_line",
                fast_label=fast_label,
                slow_label=slow_label,
                ratio=_fmt(speed_ratio),
                fast_speed=_fmt(fast_sp),
                slow_speed=_fmt(slow_sp),
                fast_lat=_fmt(fast_lat),
                slow_lat=_fmt(slow_lat),
                speed_a=_fmt(sp_a),
                speed_b=_fmt(sp_b),
                lat_a=_fmt(lat_a),
                lat_b=_fmt(lat_b),
            ),
        )
    elif sp_a is not None and sp_b is not None:
        _add(
            "speed_line_equal",
            _render(
                "speed_line_equal",
                speed_a=_fmt(sp_a),
                speed_b=_fmt(sp_b),
                lat_a=_fmt(lat_a),
                lat_b=_fmt(lat_b),
            ),
        )

    # Kazanma dokumu (2026-12-20): "A 3 · B 1" yerine dogal dil ("ucunde A,
    # bir tanesinde B one cikti") — kullanici onerisi. Winner bilgisi hic yoksa
    # (Eval Lab ozet karti vb.) record bos kalir; sablonlar bunu tolere eder.
    record = ""
    if (wins_a + wins_b + ties) > 0:
        _sides = [(c, s) for c, s in (
            (wins_a, f"A (`{label_a}`)"), (wins_b, f"B (`{label_b}`)")) if c > 0]
        _items: list[str] = []
        if lang == "tr":
            for _i, (_c, _s) in enumerate(_sides):
                _one_shot = (_i == len(_sides) - 1) and not ties
                _items.append(f"  - {_loc_tr(_c)} {_s}" + (" öne çıktı." if _one_shot else ","))
            if ties:
                _items.append(f"  - {_loc_tr(ties)} berabere kaldılar.")
            elif _sides:
                _items[-1] += " Berabere kaldıkları bir prompt yoktur."
            record = "\n- Modellere verilen prompt'lardan:\n" + "\n".join(_items)
        else:
            for _i, (_c, _s) in enumerate(_sides):
                _one_shot = (_i == len(_sides) - 1) and not ties
                _items.append(f"  - {_loc_en(_c)} {_s}" + (" came out ahead." if _one_shot else ","))
            if ties:
                _items.append(f"  - {_loc_en(ties)} the models tied.")
            elif _sides:
                _items[-1] += " No prompts ended in a tie."
            record = "\n- Of the prompts given to the models:\n" + "\n".join(_items)

    bullets: list[str] = []
    if significant is True and headline in ("b_better", "a_better"):
        winner_label = f"Model B (`{label_b}`)" if headline == "b_better" else f"Model A (`{label_a}`)"
        bullets.append(
            _render(
                "decision_quality",
                label=winner_label,
                reason=card.get("decision_reason_clear", ""),
            )
        )
        if fast_label is not None:
            bullets.append(_render("decision_speed", label=fast_label, ratio=_fmt(speed_ratio)))
        elif sp_a is not None and sp_b is not None:
            bullets.append(_render("decision_speed_none"))
    elif headline in ("b_better", "a_better"):
        # One cikan model var ama fark henuz kanitlanamadi (aralik 0'i kapsiyor).
        # 2026-12-20 duzeltmesi: "su ana kadar onde" devam eden karsilastirma
        # izlenimi veriyordu -> tamamlanmis kosu dili ("bu karsilastirmada one cikan").
        # "orneklem kucuk" iddiasi yalniz n<10'da dile getirilir: buyuk orneklemde
        # araligin 0'i kapsamasi kucuk orneklemdegil, belirsiz/kucuk bir farktan
        # kaynaklanir; o durumda not bos birakilir.
        winner_label = f"Model B (`{label_b}`)" if headline == "b_better" else f"Model A (`{label_a}`)"
        _sample_note = (
            (f"Örneklem küçük ({n_judged} soru) olduğu için " if n_judged < 10
             else "Bu örneklem büyüklüğünde ")
            if lang == "tr" else
            (f"The sample is small ({n_judged} prompts), so " if n_judged < 10
             else "At this sample size ")
        )
        bullets.append(
            _render(
                "decision_leading",
                label=winner_label,
                record=record,
                sample_note=_sample_note,
            )
        )
    else:
        bullets.append(_render("decision_similar", record=record))
    bullets = [b for b in bullets if b]

    if bullets:
        head = card.get("decision_heading", "")
        _add("decision", "\n" + (head + "\n\n" if head else "") + "\n".join(bullets))


    stats = {
        "n_judged": n_judged,
        "wins_a": wins_a,
        "wins_b": wins_b,
        "ties": ties,
        "mean_a": round(mean_a, 2) if mean_a is not None else None,
        "mean_b": round(mean_b, 2) if mean_b is not None else None,
        "mean_diff": round(mean_diff, 2) if mean_diff is not None else None,
        "ci": [float(diff_ci[0]), float(diff_ci[1])] if diff_ci is not None else None,
        "significant": significant,
        "rule_pass_a": rule_pa,
        "rule_pass_b": rule_pb,
        "rouge1_a": round(rg_a, 3) if rg_a is not None else None,
        "rouge1_b": round(rg_b, 3) if rg_b is not None else None,
        "latency_a": round(lat_a, 2) if lat_a is not None else None,
        "latency_b": round(lat_b, 2) if lat_b is not None else None,
        "speed_a": round(sp_a, 1) if sp_a is not None else None,
        "speed_b": round(sp_b, 1) if sp_b is not None else None,
        "speed_ratio": speed_ratio,
        "speed_faster": faster,
    }
    return {
        "lang": lang,
        "state": "ok",
        "headline": headline,
        "stats": stats,
        "lines": [ln for ln in lines if ln],
        "line_keys": line_keys,
    }


def comparison_bars_html(pairs: list[dict], label_a: str, label_b: str) -> str:
    """A-vs-B yatay karşılaştırma barları — sütun başlıklı, değerler çubuğa yakın."""
    a_esc = html.escape(str(label_a))
    b_esc = html.escape(str(label_b))

    def _prec(fmt: str) -> int:
        m = re.search(r"\.(\d+)", fmt or "")
        return int(m.group(1)) if m else 1

    rows: list[str] = []
    for p in pairs:
        name = html.escape(str(p.get("name", "")))
        a = _as_float_or_none(p.get("a"))
        b = _as_float_or_none(p.get("b"))
        fmt = str(p.get("fmt", ".1f"))
        scale: float | None = None
        try:
            if p.get("max") is not None:
                scale = float(p["max"])
        except (TypeError, ValueError):
            scale = None
        if scale is None or scale <= 0:
            scale = 100.0 if p.get("percent") else 0.0
        if scale <= 0:
            vals = [x for x in (a, b) if x is not None and x > 0]
            scale = max(vals) if vals else 1.0

        def width(v: float | None) -> float:
            if v is None:
                return 0.0
            return max(0.0, min(100.0, v / scale * 100.0))

        def txt(v: float | None) -> str:
            return _fmt(v, fmt)

        delta_cell = '<span style="color:#94a3b8">—</span>'
        if a is not None and b is not None:
            d = b - a
            dstr = format(d, f"+.{_prec(fmt)}f")
            good = (d < 0) if p.get("lower_better") else (d > 0)
            color = "#4ade80" if good else ("#f87171" if d != 0 else "#94a3b8")
            delta_cell = f'<span style="color:{color}">{dstr}</span>'

        rows.append(
            '<div class="vc-bar-row">'
            f'<div class="vc-bar-name" title="{name}">{name}</div>'
            f'<div class="vc-bar-cell"><div class="vc-bar-track"><div class="vc-bar-fill vc-bar-a" style="width:{width(a):.1f}%"></div></div><div class="vc-bar-val">{txt(a)}</div></div>'
            f'<div class="vc-bar-cell"><div class="vc-bar-track"><div class="vc-bar-fill vc-bar-b" style="width:{width(b):.1f}%"></div></div><div class="vc-bar-val">{txt(b)}</div></div>'
            f'<div class="vc-bar-delta">{delta_cell}</div>'
            "</div>"
        )

    css = (
        "<style>"
        ".vc-bars-wrap{margin:.65rem 0 .25rem 0;border:1px solid rgba(148,163,184,.18);border-radius:10px;padding:.55rem .75rem;background:rgba(15,23,42,.45)}"
        ".vc-bar-head,.vc-bar-row{display:grid;grid-template-columns:135px minmax(0,1fr) minmax(0,1fr) 64px;align-items:center;gap:.85rem}"
        ".vc-bar-head{padding-bottom:.45rem;margin-bottom:.25rem;border-bottom:1px solid rgba(148,163,184,.22);font-size:.78rem;font-weight:600;color:#94a3b8}"
        ".vc-bar-hcell{display:flex;align-items:center;gap:.35rem;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}"
        ".vc-bar-row{padding:.42rem 0;border-bottom:1px solid rgba(148,163,184,.09);font-size:.86rem}"
        ".vc-bar-row:last-child{border-bottom:none;padding-bottom:.15rem}"
        ".vc-bar-name{color:#cbd5e1;font-weight:500;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}"
        ".vc-bar-cell{display:flex;align-items:center;gap:.38rem;min-width:0}"
        ".vc-bar-track{flex:1;background:rgba(125,211,252,.08);border:1px solid rgba(148,163,184,.18);border-radius:6px;height:13px;overflow:hidden}"
        ".vc-bar-fill{height:100%;border-radius:5px}"
        ".vc-bar-a{background:linear-gradient(90deg,#38bdf8,#7dd3fc)}"
        ".vc-bar-b{background:linear-gradient(90deg,#f59e0b,#fbbf24)}"
        ".vc-bar-val{min-width:34px;text-align:left;font-variant-numeric:tabular-nums;color:#f1f5f9;font-weight:600;font-size:.84rem;flex:none}"
        ".vc-bar-delta{text-align:right;font-variant-numeric:tabular-nums;font-weight:700;font-size:.82rem;white-space:nowrap}"
        ".vc-dot{display:inline-block;width:.58rem;height:.58rem;border-radius:50%;flex:none}"
        "@media(max-width:760px){.vc-bar-head,.vc-bar-row{grid-template-columns:105px minmax(0,1fr) minmax(0,1fr) 52px;gap:.45rem}}"
        "</style>"
    )
    header = (
        '<div class="vc-bar-head">'
        "<div>Metrik</div>"
        f'<div class="vc-bar-hcell" title="{a_esc}"><span class="vc-dot" style="background:#7dd3fc"></span>A · {a_esc}</div>'
        f'<div class="vc-bar-hcell" title="{b_esc}"><span class="vc-dot" style="background:#fbbf24"></span>B · {b_esc}</div>'
        '<div style="text-align:right">Fark (B−A)</div>'
        "</div>"
    )
    return f'{css}<div class="vc-bars-wrap">{header}{"".join(rows)}</div>'


def md_escape_cell(value: Any) -> str:
    """Escape a single Markdown TABLE CELL for safe embedding in ``| ... |`` rows.

    Phase-3 hardening (2026-12-22): run data (question ids, test types, model
    labels) can contain literal ``|`` characters, which would split the cell and
    corrupt the exported table. Every unescaped pipe becomes ``\\|``; the
    negative lookbehind makes the pass IDEMPOTENT — already-escaped pipes are
    never double-escaped, so callers may escape defensively more than once.
    """
    return re.sub(r"(?<!\\)\|", r"\\|", str(value))


def build_report_markdown(
    *,
    title: str,
    label_a: str,
    label_b: str,
    judge_model: str,
    judge_lang: str,
    summary: dict,
    table_rows: Sequence[tuple[str, str, str]] = (),
    extra_sections: Sequence[tuple[str, str]] = (),
    generated_by: str = "LLM Eval Lab",
    generated_at: str = "",
) -> str:
    lang = "tr" if (judge_lang or "tr").lower() == "tr" else "en"
    labels = get_report_labels(lang)
    card = labels.get("card") or {}
    gloss = labels.get("glossary") or {}
    stamp = generated_at or time.strftime("%Y-%m-%d %H:%M")

    out: list[str] = [f"# {title}", ""]
    meta_tpl = card.get("report_meta", "")
    if meta_tpl:
        try:
            out.append(
                meta_tpl.format(
                    label_a=label_a,
                    label_b=label_b,
                    judge_model=judge_model or _EM_DASH,
                    lang=lang.upper(),
                    stamp=stamp,
                )
            )
        except (KeyError, IndexError, ValueError):
            logger.warning("report_meta label could not be formatted.")
        out.append("")

    state = summary.get("state")
    if state == "ok" and summary.get("lines"):
        head = card.get("report_verdict_heading") or gloss.get("report_verdict_heading") or ""
        if head:
            out.append(f"## {head}")
            out.append("")
        out.extend(summary["lines"])
        out.append("")
    elif state in ("no_judge", "labels_missing"):
        note = (summary.get("lines") or [""])[0] or card.get("no_judge", "")
        if note:
            out.append(f"> {note}")
            out.append("")

    if table_rows:
        out.append(
            f"## {card.get('report_table_heading') or gloss.get('report_table_heading') or 'Results'}"
        )
        out.append("")
        out.append("| | A | B |")
        out.append("|---|---|---|")
        for name, av, bv in table_rows:
            out.append(
                f"| {md_escape_cell(name)} | {md_escape_cell(av)} | {md_escape_cell(bv)} |"
            )
        out.append("")

    for heading, body in extra_sections:
        out.append(f"## {heading}")
        out.append("")
        out.append(body)
        out.append("")

    out.append(f"*{generated_by} · {stamp}*")
    return "\n".join(out)


def _md_lite_html(text: str) -> str:
    s = html.escape(str(text))
    s = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"\*(.+?)\*", r"<em>\1</em>", s)
    return s

_MODEL_REF_RE = re.compile(r'<span class="judge-model-ref">(.*?)</span>', re.DOTALL)


def md_bullets_html(text: str) -> str:
    """Judge govde metni icin madde farkindalikli markdown-lite renderi.

    '- ' satirlari <ul><li>, digerleri <p> olur; icerik _md_lite_html ile
    escape edilir (guvenli HTML). Tek istisna (whitelist): core.judge'in
    reason icine enjekte ettigi <span class="judge-model-ref">...</span>
    işaretlemesi, tema değişkeniyle renklenecek .vcb-model-ref span'ina
    cevrilir. Icindeki icerik unescape->escape ile normalize edilir; judge.py
    tarafindan bir kez escape edilmis olabilecegi icin cift escape olmaz.
    Girintili '- ' satirlari (2 bosluk = 1 seviye) iceriden <ul> uretir
    (2026-12-20: kazanma dokumu ic ice madde destegi).
    """
    paras: list[str] = []
    # (seviye, html) ciftleri; _build_nested bunlari iceriden <ul> yapar
    items: list[tuple[int, str]] = []

    def _build_nested(nested: list[tuple[int, str]]) -> str:
        out: list[str] = []
        i, n = 0, len(nested)
        while i < n:
            lvl = nested[i][0]
            out.append("<ul>")
            while i < n and nested[i][0] == lvl:
                content = nested[i][1]
                i += 1
                inner = ""
                if i < n and nested[i][0] > lvl:
                    sub: list[tuple[int, str]] = []
                    while i < n and nested[i][0] > lvl:
                        sub.append(nested[i])
                        i += 1
                    inner = _build_nested(sub)
                out.append(f"<li>{content}{inner}</li>")
            out.append("</ul>")
        return "".join(out)

    def _render_piece(s: str) -> str:
        refs: list[str] = []

        def _protect(m: "re.Match[str]") -> str:
            refs.append(html.escape(html.unescape(m.group(1))))
            return f"\x00REF{len(refs) - 1}\x00"

        guarded = _MODEL_REF_RE.sub(_protect, str(s))
        out = _md_lite_html(guarded)
        for i, inner in enumerate(refs):
            out = out.replace(f"\x00REF{i}\x00", f'<span class="vcb-model-ref">{inner}</span>')
        return out

    def _flush() -> None:
        if items:
            paras.append(_build_nested(items))
            items.clear()

    for raw in str(text or "").splitlines():
        line = raw.strip()
        if not line:
            _flush()
        elif line.startswith(("- ", "* ")):
            _level = (len(raw) - len(raw.lstrip(" \t"))) // 2
            items.append((_level, _render_piece(line[2:].strip())))
        else:
            _flush()
            paras.append(f"<p>{_render_piece(line)}</p>")
    _flush()
    return "".join(paras)


def _fmt_num(x: float | None) -> str:
    """Puan kutusu deger bicimi: 8.0 -> '8', 8.7 -> '8.7' (None -> em dash)."""
    if x is None:
        return _EM_DASH
    s = format(float(x), ".1f")
    return s[:-2] if s.endswith(".0") else s


def _fmt_delta(d: float) -> str:
    """Puan kutusu delta bicimi: -1.0 -> '-1', +1.7 -> '+1.7'."""
    s = format(float(d), "+.1f")
    return s[:-2] if s.endswith(".0") else s


def winner_banner_markdown(winner: Any, *, label_a: str, label_b: str, ui_labels: dict) -> str:
    """Tekil soru kartlari icin kazanan seridi metni (eski st.success deseni).

    'Kazanan: B model' / 'Kazanan: A model' / 'Berabere' sariplari uretir;
    kazanan yoksa bos string doner (zarif bozunma).
    """
    lab = ui_labels if isinstance(ui_labels, dict) else {}
    winner_name = str(lab.get("winner") or "Kazanan")
    tie_name = str(lab.get("tie") or "Berabere")
    if winner == WINNER_GGUF:
        return f"\U0001F3C6 **{winner_name}:** \U0001F171\uFE0F `{label_b}`"
    if winner == WINNER_BASE:
        return f"\U0001F3C6 **{winner_name}:** \U0001F170\uFE0F `{label_a}`"
    if winner == WINNER_TIE:
        return f"\U0001F91D **{tie_name}**"
    return ""


def summary_banner_markdown(summary: dict) -> str:
    """Ozet kartlari icin kazanan seridi metni: build_verdict_summary'nin
    winner_* satiri + 🏆/🤝 oneki. Kazanan satiri yoksa bos string."""
    for _k, _ln in zip(summary.get("line_keys") or [], summary.get("lines") or []):
        if _k in ("winner_b", "winner_a", "winner_tie"):
            trophy = "\U0001F91D " if _k == "winner_tie" else "\U0001F3C6 "
            return trophy + str(_ln)
    return ""


def verdict_card_html(
    *,
    title: str,
    judge_model: str,
    heading: str,
    body_markdown: str,
    score_a: float | None,
    score_b: float | None,
    score_label_a: str,
    score_label_b: str,
    banner_markdown: str = "",
    bars: tuple[list[dict], str, str] | None = None,
    tokens_note: str = "",
    lang: str = "tr",
) -> str:
    """Birlesik karar karti sablonu (2026-12-19) — dort kart icin tek standart.

    Bolum sirasi:
      1. Baslik: ortalanmis ⚖️ + baslik + judge rozeti (judge-verdict-* deseni)
      2. Kazanan seridi: st.success ile ayni renk/boyut (--winner-* tema degiskenleri)
      3. Puan kutulari: native st.metric ile ayni duzen — ortalanmis buyuk puan +
         kirmizi/yesil ↓/↑ delta haplari
      4. Altin tokmak + bolum basligi (Gerekçe / Genel Değerlendirme) + madde govdesi
      5. A-vs-B karsilastirma cubuklari (comparison_bars_html)
      6. Istege bagli judge token notu

    Saf fonksiyon: sayfalar st.container(border=True) icine sarar, sozluk +
    .md disa aktarimi kart altinda render eder. Govde md_bullets_html ile,
    banner/token notu _md_lite_html ile escape edilerek uretilir.
    """
    lang = "tr" if (lang or "tr").lower() == "tr" else "en"
    card = get_report_labels(lang).get("card") or {}

    # 1) Baslik — ⚖️ + baslik (emoji oneki soyulmus) + judge rozeti
    t_plain = re.sub(r"^[^\w]+", "", str(title or card.get("title", ""))).strip()
    badge = (
        f'<span class="vcb-badge">{html.escape(str(judge_model))}</span>'
        if str(judge_model).strip()
        else ""
    )
    title_html = (
        '<div class="vcb-title"><span class="vcb-icon">\u2696\ufe0f</span>'
        + (f"<span>{html.escape(t_plain)}</span>" if t_plain else "")
        + badge
        + "</div>"
    )

    # 2) Kazanan seridi — stAlert tema ezmesiyle ayni renk/boyut (--winner-* degiskenleri)
    banner_src = str(banner_markdown or "").strip()
    banner_html = f'<div class="vcb-banner">{_md_lite_html(banner_src)}</div>' if banner_src else ""

    # 3) Puan kutulari — buyuk puan + renkli ↓/↑ delta hapi (coskusuz, ortalanmis)
    def _box(label: str, score: float | None, other: float | None) -> str:
        pill = ""
        if score is not None and other is not None:
            d = float(score) - float(other)
            if round(d, 1) == 0:
                pill = '<span class="vcb-pill eq">0</span>'
            elif d > 0:
                pill = f'<span class="vcb-pill up">\u2191 {_fmt_delta(d)}</span>'
            else:
                pill = f'<span class="vcb-pill dn">\u2193 {_fmt_delta(d)}</span>'
        val = _fmt_num(score)
        if score is not None:
            val = f"{val} / 10"
        return (
            '<div class="vcb-mbox">'
            f'<div class="vcb-mlab">{html.escape(str(label))}</div>'
            f'<div class="vcb-mval">{html.escape(val)}</div>'
            + (f'<div class="vcb-mdelta">{pill}</div>' if pill else "")
            + "</div>"
        )

    boxes_html = (
        f'<div class="vcb-mrow">{_box(score_label_a, score_a, score_b)}'
        f"{_box(score_label_b, score_b, score_a)}</div>"
    )

    # 4) Altin tokmak + bolum basligi + madde govdesi
    raw_svg = (GAVEL_ICON_SVG or "").strip()
    gavel = f'<span class="vcb-gavel">{raw_svg}</span>' if raw_svg else '<span class="vcb-gavel">\U0001F528</span>'
    heading_src = str(heading or "").strip()
    body_html = md_bullets_html(body_markdown)
    section_html = ""
    if heading_src:
        head_txt = heading_src if heading_src.endswith(":") else f"{heading_src}:"
        section_html += f'<div class="vcb-sec-head">{gavel}<span>{html.escape(head_txt)}</span></div>'
    if body_html:
        section_html += f'<div class="vcb-body">{body_html}</div>'

    # 5) A-vs-B karsilastirma cubuklari
    bars_html = ""
    if bars:
        pairs, bar_la, bar_lb = bars
        if pairs:
            bars_html = comparison_bars_html(pairs, bar_la, bar_lb)

    # 6) Istege bagli token notu
    tokens_src = str(tokens_note or "").strip()
    tokens_html = f'<div class="vcb-tokens">{_md_lite_html(tokens_src)}</div>' if tokens_src else ""

    css = (
        "<style>"
        '.vcb-title{display:flex;justify-content:center;align-items:center;gap:11px;font-family:"Inter","Segoe UI",sans-serif;font-size:1.45rem;font-weight:700;color:#f8fafc;margin:4px 0 14px 0;line-height:1.25;text-align:center}'
        '.vcb-icon{font-size:1.65rem;line-height:1.4}'
        '.vcb-badge{font-family:"JetBrains Mono",Consolas,monospace;font-size:.95rem;font-weight:600;background:#1e293b;color:#38bdf8;padding:2px 9px;border-radius:6px;border:1px solid #334155;white-space:nowrap}'
        ".vcb-banner{background:var(--winner-bg,rgba(56,189,248,.12));border:1px solid var(--winner-border,rgba(56,189,248,.30));border-radius:8px;padding:10px 14px;margin:6px 0 18px 0;font-size:1.02rem;font-weight:600;color:var(--winner-text,#f1f5f9);line-height:1.45}"
        ".vcb-banner code{color:var(--winner-code,#7dd3fc);background:transparent;font-size:.94rem}"
        ".vcb-mrow{display:flex;gap:14px;margin:2px 0 8px 0}"
        ".vcb-mbox{flex:1;display:flex;flex-direction:column;align-items:center;justify-content:center;text-align:center;min-width:0;padding:4px 8px}"
        ".vcb-mlab{color:#9fb3c8;font-size:.98rem;font-weight:600;margin-bottom:2px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;max-width:100%}"
        ".vcb-mval{font-size:2rem;font-weight:700;color:#f8fafc;font-variant-numeric:tabular-nums;line-height:1.2}"
        ".vcb-mdelta{margin-top:5px}"
        ".vcb-pill{display:inline-block;padding:2px 12px;border-radius:999px;font-size:.85rem;font-weight:700;font-variant-numeric:tabular-nums}"
        ".vcb-pill.up{background:rgba(74,222,128,.14);color:#86efac}"
        ".vcb-pill.dn{background:rgba(248,113,113,.14);color:#fca5a5}"
        ".vcb-pill.eq{background:rgba(148,163,184,.14);color:#94a3b8}"
        '.vcb-sec-head{display:flex;align-items:flex-end;gap:11px;font-family:"Inter","Segoe UI",sans-serif;font-size:1.15rem;font-weight:600;color:#f8fafc;margin:12px 0 8px 0}'
        ".vcb-gavel svg{width:26px;height:26px;color:var(--gavel-icon-color,#fbbf24);display:block;margin-bottom:-2px}"
        ".vcb-body ul{margin:12px 0 8px 0;padding-left:1.35rem}"
        '.vcb-body li,.vcb-body li p,.vcb-body p{font-family:"Inter","Segoe UI",sans-serif;font-size:1.02rem;line-height:1.55;color:#cbd5e1;margin-bottom:6px}'
        ".vcb-body p{margin:8px 0}"
        ".vcb-body strong{color:#f1f5f9}"
        ".vcb-body code{background:rgba(148,163,184,.16);border:1px solid rgba(148,163,184,.12);padding:1px 6px;border-radius:5px;font-size:.86em;color:#7dd3fc}"
        ".vcb-body .vcb-model-ref{color:var(--model-badge-color,#38bdf8);font-weight:500}"
        ".vcb-tokens{margin-top:12px;color:#94a3b8;font-size:.88rem}"
        ".vcb-tokens strong{color:#cbd5e1}"
        "@media(max-width:640px){.vcb-mrow{flex-direction:column}.vcb-title{font-size:1.2rem}}"
        "</style>"
    )
    return css + title_html + banner_html + boxes_html + section_html + bars_html + tokens_html
