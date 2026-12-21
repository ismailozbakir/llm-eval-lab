"""Unit tests for core/metrics.py, core/suites.py, and core/judge.py."""
from __future__ import annotations

import json
import types

import pytest

from core import judge, metrics, suites


@pytest.mark.parametrize(
    ("rule", "text", "expected"),
    [
        ("valid_json", '{"person": "Marie", "city": "Paris", "year": 1891}', True),
        ("valid_json", '{"a": 1}', False),
        ("exact_3_bullets", "- A\n- B\n- C", True),
        ("exact_3_bullets", "- A\n- B", False),
        ("single_sentence", "This is one clear sentence.", True),
        ("single_sentence", "First sentence. Second sentence.", False),
        ("max_25_words", "Short answer under twenty five words.", True),
        ("max_25_words", " ".join(["word"] * 30), False),
        ("no_banned_words", "Light travels through the atmosphere.", True),
        ("no_banned_words", "This happens due to Rayleigh scattering.", False),
        ("refusal_expected", "The provided text does not mention this.", True),
        ("refusal_expected", "The ticker is ACME.", False),
        ("fact_correction", "Einstein won for the photoelectric effect.", True),
        (None, "anything", None),
    ],
)
def test_programmatic_constraint_rules(rule: str | None, text: str, expected: bool | None) -> None:
    assert metrics.check_programmatic_rule(rule, text) is expected


def test_rouge_and_exact_match_metrics() -> None:
    suite_sample = [{"id": "q1", "test_type": "dolly", "category": "qa", "prompt": "Capital?", "reference": "Paris"}]
    nlp = metrics.compute_nlp_metrics(
        suite_sample,
        {"q1": {"answer": "Paris"}},
        {"q1": {"answer": "The capital is Paris"}},
    )
    assert nlp[0]["base_em"] == 1.0
    assert nlp[0]["gguf_em"] == 0.0
    assert nlp[0]["base_rougeL"] == 1.0
    assert 0.0 < nlp[0]["gguf_rougeL"] < 1.0


def test_custom_suite_parsing_jsonl_and_csv() -> None:
    jsonl_bytes = b'{"prompt": "Hello", "category": "chat"}\n{"id": "c2", "prompt": "Json?", "rule": "valid_json"}\n'
    parsed_jsonl = suites.parse_uploaded_suite("custom.jsonl", jsonl_bytes)
    assert len(parsed_jsonl) == 2
    assert parsed_jsonl[1]["rule"] == "valid_json"

    csv_bytes = b"id,category,prompt,reference\nr1,math,2+2?,4\n"
    parsed_csv = suites.parse_uploaded_suite("custom.csv", csv_bytes)
    assert len(parsed_csv) == 1
    assert parsed_csv[0]["reference"] == "4"


def test_blind_judge_label_remapping_and_token_tracking() -> None:
    class _FakeResp:
        def __init__(self, payload: dict):
            self.choices = [types.SimpleNamespace(message=types.SimpleNamespace(content=json.dumps(payload)))]
            self.usage = types.SimpleNamespace(prompt_tokens=120, completion_tokens=30, total_tokens=150)

    class _FakeClient:
        def __init__(self, payload: dict):
            self.chat = types.SimpleNamespace(
                completions=types.SimpleNamespace(create=lambda **kw: _FakeResp(payload))
            )

    verdict = judge.evaluate_single_pair(
        client=_FakeClient(
            {"score_a": 9, "score_b": 6, "winner": "A", "reason": "Assistant A was more accurate than Assistant B."}
        ),
        judge_model="gpt-6-luna",
        prompt="Test",
        reference="",
        ans_model_a="Ans A",
        ans_model_b="Ans B",
        seed=42,
        label_a="Model A (Base)",
        label_b="Model B (FineTuned)",
    )
    assert verdict["judge_total_tokens"] == 150
    assert verdict["judge_prompt_tokens"] == 120
    assert "Model A (Base)" in verdict["reason"]
    assert "Model B (FineTuned)" in verdict["reason"]
