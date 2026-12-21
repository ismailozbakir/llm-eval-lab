from __future__ import annotations

import json
import re
import string
from rouge_score import rouge_scorer


def normalize_text(s: str) -> str:
    s = s.lower().strip()
    s = s.translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\s+", " ", s)


def check_programmatic_rule(rule: str | None, answer: str) -> bool | None:
    """Evaluate deterministic formatting or constraint rules (returns True, False, or None)."""
    if not rule:
        return None
    if rule == "valid_json":
        try:
            data = json.loads(answer)
            return isinstance(data, dict) and all(k in data for k in ("person", "city", "year"))
        except Exception:
            return False
    if rule == "exact_3_bullets":
        lines = [line.strip() for line in answer.splitlines() if line.strip()]
        return len(lines) == 3 and all(line.startswith("-") for line in lines)
    if rule == "single_sentence":
        sentences = [s for s in re.split(r"[.!?]+", answer.strip()) if s.strip()]
        return len(sentences) == 1
    if rule == "max_25_words":
        return len(answer.split()) <= 25
    if rule == "no_banned_words":
        low = answer.lower()
        return not any(w in low for w in ("scatter", "scattering", "rayleigh"))
    if rule == "refusal_expected":
        low = answer.lower()
        return any(
            phrase in low
            for phrase in (
                "not mentioned",
                "does not contain",
                "does not mention",
                "no information",
                "not provided",
            )
        )
    if rule == "fact_correction":
        return "photoelectric" in answer.lower()
    return None


def compute_nlp_metrics(
    suite: list[dict],
    base_map: dict[str, dict],
    gguf_map: dict[str, dict],
) -> list[dict]:
    """Compute ROUGE-1, ROUGE-L, and Exact Match for items with ground-truth references.

    Fails fast with an explicit list when a suite id has no entry in base_map or
    gguf_map: silently defaulting to "" would fabricate zero scores, and a bare
    KeyError mid-loop would give no clue which id is missing.
    """
    scorer = rouge_scorer.RougeScorer(["rouge1", "rougeL"], use_stemmer=True)
    rows: list[dict] = []

    missing_base = [item["id"] for item in suite if item["id"] not in base_map]
    missing_gguf = [item["id"] for item in suite if item["id"] not in gguf_map]
    if missing_base or missing_gguf:
        raise ValueError(
            "compute_nlp_metrics: ids missing from result maps "
            f"(base_map: {missing_base}, gguf_map: {missing_gguf})"
        )

    for item in suite:
        tid = item["id"]
        ref = item.get("reference", "").strip()
        # Only compute lexical overlap on tasks with concrete ground-truth references
        if not ref or item.get("test_type") in ("constraint_stress",):
            rows.append({
                "id": tid,
                "category": item.get("category", "general"),
                "base_rouge1": None,
                "gguf_rouge1": None,
                "base_rougeL": None,
                "gguf_rougeL": None,
                "base_em": None,
                "gguf_em": None,
            })
            continue

        # fix: savunmaci — satir None / 'answer' anahtari eksik olsa bile kosu cokertmesin
        b_ans = (base_map.get(tid) or {}).get("answer") or ""
        g_ans = (gguf_map.get(tid) or {}).get("answer") or ""

        b_sc = scorer.score(ref, b_ans)
        g_sc = scorer.score(ref, g_ans)

        rows.append({
            "id": tid,
            "category": item.get("category", "general"),
            "base_rouge1": round(b_sc["rouge1"].fmeasure, 4),
            "gguf_rouge1": round(g_sc["rouge1"].fmeasure, 4),
            "base_rougeL": round(b_sc["rougeL"].fmeasure, 4),
            "gguf_rougeL": round(g_sc["rougeL"].fmeasure, 4),
            "base_em": float(normalize_text(ref) == normalize_text(b_ans)),
            "gguf_em": float(normalize_text(ref) == normalize_text(g_ans)),
        })

    return rows
