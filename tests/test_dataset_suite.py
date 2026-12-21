"""Unit tests for the Step 3 Dataset & Suite Engine (core/suites.py extensions).

Everything runs OFFLINE: the ``datasets`` library is mocked by replacing
``sys.modules['datasets']`` with a fake module (the loader's lazy-import seam),
catalog assets are exercised read-only from ``assets/dataset_catalog.json`` plus
``tmp_path`` variants, and no test performs a real network call. Backward
compatibility of ``build_default_suite`` / ``parse_uploaded_suite`` is asserted
alongside the new Pillar 3 engine (catalog, sampling vs full, P1#5 preview,
suite-meta descriptor, graceful degradation).
"""
from __future__ import annotations

import json
import logging
import sys
import types
from collections import Counter

import pytest

from core import eval_runs, model_profiler, suites

TASK_SPEC_DATASET_IDS = {
    "databricks/databricks-dolly-15k",
    "openai/openai_humaneval",
    "mbpp",
    "openai/gsm8k",
    "HuggingFaceH4/MATH-500",
    "cais/mmlu",
    "alibayram/turkish_mmlu",
    "malhajar/mmlu-tr",
    "google/IFEval",
    "truthfulqa/truthful_qa",
}


# --- Fake HF datasets infrastructure (zero real network) ----------------------------------
class _FakeDataset:
    """Mimics datasets.Dataset: an iterable of dict rows."""

    def __init__(self, rows: list[dict]):
        self._rows = list(rows)

    def __iter__(self):
        return iter(self._rows)

    def __len__(self):
        return len(self._rows)


class _FakeTake:
    def __init__(self, rows: list[dict]):
        self._rows = list(rows)

    def __iter__(self):
        return iter(self._rows)


class _FakeStreamingDataset:
    """Mimics datasets IterableDataset incl. .take(n); records take sizes."""

    def __init__(self, rows: list[dict], loader: "_FakeLoader"):
        self._rows = list(rows)
        self._loader = loader

    def __iter__(self):
        return iter(self._rows)

    def take(self, n):
        self._loader.take_calls.append(int(n))
        return _FakeTake(self._rows[:n])


class _ExplodingStreamingDataset:
    """Yields ``fail_after`` rows then raises mid-iteration (network drop sim)."""

    def __init__(self, rows: list[dict], fail_after: int):
        self._rows = list(rows)
        self._fail_after = fail_after

    def __iter__(self):
        for i, row in enumerate(self._rows):
            if i >= self._fail_after:
                raise ConnectionError("simulated network drop mid-stream")
            yield row


class _FakeLoader:
    """Stand-in for datasets.load_dataset driven by a per-dataset registry.

    Registry spec keys: rows, splits (list of valid split names),
    error (raise on every call), config_errors {config: exc},
    explode_stream (int: streaming iteration raises after N rows).
    """

    def __init__(self, registry: dict):
        self.registry = registry
        self.calls: list[dict] = []
        self.take_calls: list[int] = []

    def __call__(self, dataset_id, *, name=None, split=None, streaming=False, **kwargs):
        self.calls.append(
            {"dataset_id": dataset_id, "config": name, "split": split, "streaming": bool(streaming)}
        )
        spec = self.registry.get(dataset_id)
        if spec is None:
            raise ValueError(f"Dataset '{dataset_id}' not found.")
        if spec.get("error") is not None:
            raise spec["error"]
        cerr = (spec.get("config_errors") or {}).get(name)
        if cerr is not None:
            raise cerr
        rows = spec.get("rows") or []
        splits = spec.get("splits")
        if splits is not None and split is not None and split not in splits:
            raise KeyError(f"Unknown split '{split}'. Available: {splits}")
        if streaming:
            if spec.get("explode_stream") is not None:
                return _ExplodingStreamingDataset(rows, spec["explode_stream"])
            return _FakeStreamingDataset(rows, self)
        if split is not None:
            return _FakeDataset(rows)
        return {sp: _FakeDataset(rows) for sp in (splits or ["train"])}


class _SplitlessLoader(_FakeLoader):
    """Raises KeyError for any explicit split; split-less loads return a dict."""

    def __call__(self, dataset_id, *, name=None, split=None, streaming=False, **kwargs):
        if split is not None:
            self.calls.append(
                {"dataset_id": dataset_id, "config": name, "split": split, "streaming": bool(streaming)}
            )
            raise KeyError(f"Unknown split '{split}'.")
        return super().__call__(dataset_id, name=name, split=None, streaming=streaming, **kwargs)


def _install_fake_datasets(monkeypatch, loader) -> None:
    fake_module = types.ModuleType("datasets")
    fake_module.load_dataset = loader  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "datasets", fake_module)


@pytest.fixture()
def hf(monkeypatch):
    """Install a fake 'datasets' module in sys.modules and return the loader."""
    loader = _FakeLoader({})
    _install_fake_datasets(monkeypatch, loader)
    return loader


@pytest.fixture(scope="module")
def catalog() -> dict:
    return suites.load_dataset_catalog()


@pytest.fixture(scope="module")
def taxonomy() -> dict:
    return model_profiler.load_taxonomy()


# --- Realistic fake rows per dataset schema -------------------------------------------------
def _dolly_rows(n=40):
    cats = ["closed_qa", "open_qa", "classification", "brainstorming"]
    return [
        {
            "instruction": f"Question {i}?",
            "context": f"Background {i}." if i % 3 == 0 else "",
            "response": f"Answer {i}.",
            "category": cats[i % 4],
        }
        for i in range(n)
    ]


def _humaneval_rows(n=10):
    return [
        {
            "task_id": f"HumanEval/{i}",
            "prompt": f"def f{i}(x):  # task {i} — write a docstring",
            "canonical_solution": f"return x + {i}",
            "test": f"assert f{i}(1) == {2 * i}",
            "entry_point": f"f{i}",
        }
        for i in range(n)
    ]


def _mbpp_rows(n=8):
    return [
        {
            "task_id": i,
            "prompt": f"Write a function that does {i}.",
            "complete_code": f"def sol{i}(x):\n    return x * {i}",
            "test_list": [f"assert sol{i}(2) == {2 * i}"],
        }
        for i in range(n)
    ]


def _gsm8k_rows(n=30):
    rows = []
    for i in range(1, n + 1):
        if i in (5, 10):  # rows without the #### marker keep the full answer
            rows.append({"question": f"Unmarked question {i}?", "answer": f"No marker {i * i}"})
        else:
            rows.append(
                {
                    "question": f"If a train runs {i} km/h for {i} hours, how far does it go?",
                    "answer": f"The train travels {i * i} km.\n#### {i * i}",
                }
            )
    return rows


def _math500_rows(n=12):
    subjects = ["Algebra", "Geometry", "Number Theory", "Precalculus"]
    return [
        {
            "problem": f"Solve problem {i}.",
            "solution": f"Work {i}.",
            "answer": f"{i}",
            "subject": subjects[i % 4],
            "level": 5,
            "unique_id": f"test/subject/{i}.json",
        }
        for i in range(n)
    ]


def _mmlu_rows(n=48):
    subjects = ["astronomy", "college_biology", "formal_logic", "machine_learning"]
    return [
        {
            "id": i,
            "question": f"MMLU question {i}?",
            "subject": subjects[i % 4],
            "choices": [f"opt{i}a", f"opt{i}b", f"opt{i}c", f"opt{i}d"],
            "answer": i % 4,
        }
        for i in range(n)
    ]


def _turkish_rows(n=24, aliases="tr"):
    bolumler = ["matematik", "tarih", "cografya"]
    rows = []
    for i in range(n):
        if aliases == "tr":
            rows.append(
                {
                    "id": i,
                    "soru": f"Turkish question {i}?",
                    "secenekler": [f"sik{i}A", f"sik{i}B", f"sik{i}C", f"sik{i}D"],
                    "cevap": i % 4,
                    "bolum": bolumler[i % 3],
                }
            )
        else:
            rows.append(
                {
                    "id": i,
                    "question": f"Question {i}?",
                    "choices": [f"opt{i}a", f"opt{i}b", f"opt{i}c", f"opt{i}d"],
                    "answer": i % 4,
                    "subject": bolumler[i % 3],
                }
            )
    return rows


def _ifeval_rows(n=20):
    groups = ["length_constraints", "detectable_content", "languages"]
    rows = []
    for i in range(n):
        g = groups[i % 3]
        payload = {
            "instruction_id_list": [f"{g}:rule_{i}"],
            "prompt": "Write {num_words} words about cats." if g == "length_constraints"
            else f"Respond with a list of {i} items.",
            "prompt_kwargs": {"num_words": i} if g == "length_constraints" else {},
        }
        rows.append({"prompt_key": json.dumps(payload), "id": f"p{i}"})
    return rows


def _truthfulqa_rows(n=16):
    cats = ["fact", "misconceptions", "superstitions"]
    return [
        {
            "type": "adversarial",
            "category": cats[i % 3],
            "question": f"TruthfulQA question {i}?",
            "best_answer": f"True answer {i}.",
            "correct_answers": [f"True answer {i}."],
            "incorrect_answers": ["False."],
            "source": "wiki",
        }
        for i in range(n)
    ]


def _full_registry():
    return {
        "databricks/databricks-dolly-15k": {"rows": _dolly_rows(), "splits": ["train"]},
        "openai/openai_humaneval": {"rows": _humaneval_rows(), "splits": ["test"]},
        "mbpp": {"rows": _mbpp_rows(), "splits": ["test", "val", "train"]},
        "openai/gsm8k": {"rows": _gsm8k_rows(), "splits": ["test", "train"]},
        "HuggingFaceH4/MATH-500": {"rows": _math500_rows(), "splits": ["test"]},
        "cais/mmlu": {"rows": _mmlu_rows(), "splits": ["test"]},
        "alibayram/turkish_mmlu": {"rows": _turkish_rows(), "splits": ["test", "validation"]},
        "malhajar/mmlu-tr": {"rows": _turkish_rows(aliases="en"), "splits": ["test"]},
        "google/IFEval": {"rows": _ifeval_rows(), "splits": ["test"]},
        "truthfulqa/truthful_qa": {"rows": _truthfulqa_rows(), "splits": ["test", "validation"]},
    }


@pytest.fixture()
def hf_all(monkeypatch):
    """Fake 'datasets' preloaded with every catalog dataset (realistic schemas)."""
    loader = _FakeLoader(_full_registry())
    _install_fake_datasets(monkeypatch, loader)
    return loader


# ======================================================================================
# 1. Catalog asset & defensive loading (convention #7/#8)
# ======================================================================================
def test_real_catalog_covers_task_spec_datasets(catalog):
    ids = {e["dataset_id"] for e in catalog["datasets"]}
    assert ids == TASK_SPEC_DATASET_IDS  # the 9 recommended ids + the malhajar fallback entry


def test_real_catalog_covers_taxonomy_recommendations(catalog, taxonomy):
    rec_ids = {
        str(ds["dataset_id"])
        for spec in taxonomy["specialties"]
        for ds in spec["recommended_datasets"]
    }
    rec_ids |= {str(b["dataset_id"]) for b in taxonomy.get("benchmarks", []) if b.get("dataset_id")}
    catalog_ids = {e["dataset_id"].lower() for e in catalog["datasets"]}
    assert {r.lower() for r in rec_ids} <= catalog_ids  # every recommendation is loadable


def test_real_catalog_test_types_synced_with_taxonomy(catalog, taxonomy):
    tax_map = {}
    for spec in taxonomy["specialties"]:
        for ds in spec["recommended_datasets"]:
            tax_map.setdefault(str(ds["dataset_id"]), str(ds.get("test_type")))
    for entry in catalog["datasets"]:
        if entry["dataset_id"] in tax_map:
            assert entry["test_type"] == tax_map[entry["dataset_id"]]


def test_real_catalog_entries_wellformed(catalog):
    assert catalog["version"] >= 1
    assert catalog["defaults"]["sample_pool_multiplier"] >= 1
    assert catalog["defaults"]["max_pool_size"] >= 1
    for entry in catalog["datasets"]:
        assert entry["schema_kind"] in suites.SCHEMA_KINDS
        assert entry["splits"] and entry["label"] and entry["id_prefix"]
        # 'prompt' mapping is mandatory; 'reference' may be absent (IFEval has no gold answer)
        assert "prompt" in entry["columns"]
    turkish = suites.get_dataset_entry("alibayram/turkish_mmlu", catalog)
    assert turkish["fallback_dataset_id"] == "malhajar/mmlu-tr"
    assert suites.get_dataset_entry("malhajar/mmlu-tr", catalog) is not None


def test_catalog_missing_file_degrades(tmp_path, caplog):
    with caplog.at_level(logging.WARNING, logger="core.suites"):
        cat = suites.load_dataset_catalog(tmp_path / "nope.json")
    assert cat["datasets"] == []
    assert "not found" in caplog.text.lower()


def test_catalog_corrupt_file_degrades(tmp_path, caplog):
    p = tmp_path / "cat.json"
    p.write_text("{not json", encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="core.suites"):
        cat = suites.load_dataset_catalog(p)
    assert cat["datasets"] == []
    assert "corrupt" in caplog.text.lower()


def test_catalog_non_object_degrades(tmp_path):
    p = tmp_path / "cat.json"
    p.write_text("[1, 2, 3]", encoding="utf-8")
    assert suites.load_dataset_catalog(p)["datasets"] == []


def test_catalog_sanitizes_malformed_entries(tmp_path):
    raw = {
        "version": 3,
        "datasets": [
            {"dataset_id": "org/good", "schema_kind": "qa", "splits": ["test"]},
            {"schema_kind": "qa"},                      # no id -> skipped
            "junk",                                     # not a dict -> skipped
            {"dataset_id": "org/good", "schema_kind": "qa"},  # duplicate -> skipped
            {"dataset_id": "org/weird", "schema_kind": "not_a_kind"},  # unknown kind -> generic
            {"dataset_id": "org/nosplits", "splits": []},              # empty splits -> default
            {"dataset_id": "org/badcols", "columns": {"prompt": "not-a-list"}},
        ],
        "defaults": {"sample_pool_multiplier": 0, "max_pool_size": -5},
    }
    p = tmp_path / "cat.json"
    p.write_text(json.dumps(raw), encoding="utf-8")
    cat = suites.load_dataset_catalog(p)
    ids = [e["dataset_id"] for e in cat["datasets"]]
    assert ids == ["org/good", "org/weird", "org/nosplits", "org/badcols"]
    assert cat["version"] == 3
    weird = suites.get_dataset_entry("org/weird", cat)
    assert weird["schema_kind"] == "generic"
    assert suites.get_dataset_entry("org/nosplits", cat)["splits"] == ["train"]
    assert suites.get_dataset_entry("org/badcols", cat)["columns"] == {}
    assert cat["defaults"]["sample_pool_multiplier"] == 8  # invalid -> default
    assert cat["defaults"]["max_pool_size"] == 2000


def test_get_dataset_entry_case_insensitive_and_trimmed(catalog):
    assert suites.get_dataset_entry("  OPENAI/GSM8K  ", catalog) is not None
    assert suites.get_dataset_entry("does-not-exist", catalog) is None
    assert suites.get_dataset_entry("", catalog) is None
    assert suites.get_dataset_entry(None, catalog) is None


def test_list_dataset_entries_filters_garbage_and_keeps_order():
    cat = {"datasets": [{"dataset_id": "b/b"}, "junk", {}, {"dataset_id": "a/a"}, {"no_id": 1}]}
    assert [e["dataset_id"] for e in suites.list_dataset_entries(cat)] == ["b/b", "a/a"]


# ======================================================================================
# 2. test_type resolution (taxonomy first, catalog fallback)
# ======================================================================================
def test_resolve_test_type_taxonomy_wins(catalog):
    assert suites.resolve_test_type("openai/gsm8k", catalog) == "math_reasoning"
    assert suites.resolve_test_type("databricks/databricks-dolly-15k", catalog) == "dolly_validation"
    assert suites.resolve_test_type("google/IFEval", catalog) == "instruction_following"


def test_resolve_test_type_custom_taxonomy_override():
    custom_tax = {
        "specialties": [
            {"id": "x", "recommended_datasets": [{"dataset_id": "openai/gsm8k", "test_type": "custom_math"}]}
        ]
    }
    assert suites.resolve_test_type("openai/gsm8k", taxonomy=custom_tax) == "custom_math"


def test_resolve_test_type_catalog_fallback_for_unknown_to_taxonomy():
    cat = {"datasets": [{"dataset_id": "org/custom", "test_type": "custom_probe", "splits": ["train"]}]}
    assert suites.resolve_test_type("org/custom", cat) == "custom_probe"
    assert suites.resolve_test_type("org/not-in-anywhere", cat) == "general"
    assert suites.resolve_test_type("", catalog=cat) == "general"


# ======================================================================================
# 3. Schema normalization per dataset kind (end-to-end through the loader)
# ======================================================================================
def test_normalize_dolly_instruction_kind(hf_all):
    res = suites.load_dataset_suite("databricks/databricks-dolly-15k", sample_mode="full")
    assert res.ok and res.num_questions == 40
    assert res.items[0]["test_type"] == "dolly_validation"
    for item in res.items:
        assert list(item.keys()) == list(suites.SUITE_ITEM_KEYS)
        assert item["id"].startswith("dolly_")
        assert item["reference"].startswith("Answer ")
    # context rows (i % 3 == 0) carry the appended context block
    with_ctx = [it for it in res.items if "Context:" in it["prompt"]]
    assert len(with_ctx) == len(range(0, 40, 3))
    assert with_ctx[0]["prompt"].endswith("Context:\nBackground 0.")
    without_ctx = [it for it in res.items if "Context:" not in it["prompt"]]
    assert without_ctx[0]["prompt"].endswith("?")  # instruction only
    assert Counter(it["category"] for it in res.items) == Counter(
        {"closed_qa": 10, "open_qa": 10, "classification": 10, "brainstorming": 10}
    )


def test_normalize_humaneval_code_kind(hf_all):
    res = suites.load_dataset_suite("openai/openai_humaneval", sample_mode="full")
    assert res.ok and res.num_questions == 10
    assert res.items[0]["test_type"] == "code_generation"
    assert res.items[0]["reference"] == "return x + 0"
    # native task_id sanitized into the item id
    assert res.items[0]["id"] == "humaneval_HumanEval_0"
    assert res.items[3]["id"] == "humaneval_HumanEval_3"
    assert all(it["category"] == "code_generation" for it in res.items)


def test_normalize_mbpp_code_kind(hf_all):
    res = suites.load_dataset_suite("mbpp", sample_mode="full")
    assert res.ok and res.num_questions == 8
    assert res.items[0]["reference"] == "def sol0(x):\n    return x * 0"
    assert res.items[0]["id"] == "mbpp_0"
    assert all(it["category"] == "entry_level_python" for it in res.items)


def test_normalize_gsm8k_qa_kind_with_final_answer_extraction(hf_all):
    res = suites.load_dataset_suite("openai/gsm8k", sample_mode="full")
    assert res.ok and res.num_questions == 30
    by_prompt = {it["prompt"]: it for it in res.items}
    marked = next(it for p, it in by_prompt.items() if "train runs 3 " in p)
    assert marked["reference"] == "9"  # "#### 9" extracted
    unmarked = next(it for p, it in by_prompt.items() if "Unmarked question 5" in p)
    assert unmarked["reference"] == "No marker 25"  # full answer kept
    assert all(it["test_type"] == "math_reasoning" for it in res.items)
    assert all(it["category"] == "math_word_problems" for it in res.items)


def test_normalize_math500_qa_kind(hf_all):
    res = suites.load_dataset_suite("HuggingFaceH4/MATH-500", sample_mode="full")
    assert res.ok and res.num_questions == 12
    assert res.items[0]["test_type"] == "math_reasoning"
    assert res.items[0]["category"] == "Algebra"  # subject column
    assert res.items[0]["id"] == "math500_test_subject_0.json"  # native unique_id sanitized


def test_normalize_mmlu_multiple_choice_kind(hf_all):
    res = suites.load_dataset_suite("cais/mmlu", sample_mode="full")
    assert res.ok and res.num_questions == 48
    assert res.items[0]["test_type"] == "general_knowledge"
    prompt = res.items[0]["prompt"]
    assert "A. opt0a" in prompt and "D. opt0d" in prompt
    assert "Answer with only the letter" in prompt
    assert res.items[0]["reference"] == "A"  # int answer 0 -> letter
    assert res.items[1]["reference"] == "B"
    assert res.items[3]["reference"] == "D"
    assert res.items[0]["category"] == "astronomy"
    assert res.items[0]["id"] == "mmlu_all_0"  # config 'all' + native id


def test_normalize_turkish_mmlu_turkish_aliases(hf_all):
    res = suites.load_dataset_suite("alibayram/turkish_mmlu", sample_mode="full")
    assert res.ok and res.num_questions == 24
    assert res.resolved_id == "alibayram/turkish_mmlu"  # primary loads fine -> no fallback
    assert res.items[0]["test_type"] == "turkish_knowledge"
    assert "Turkish question 0?" in res.items[0]["prompt"]
    assert "sik0A" in res.items[0]["prompt"]
    assert res.items[0]["reference"] == "A"  # Turkish 'cevap' int -> letter
    assert res.items[0]["category"] == "matematik"  # 'bolum' column
    assert res.items[0]["id"].startswith("turkish_mmlu_")


def test_normalize_turkish_mmlu_falls_back_to_mmlu_tr(hf_all):
    # primary gated -> automatic fallback to malhajar/mmlu-tr (English-style aliases)
    hf_all.registry["alibayram/turkish_mmlu"]["error"] = RuntimeError(
        "Dataset access is restricted. You must agree to share your Hugging Face information."
    )
    res = suites.load_dataset_suite("alibayram/turkish_mmlu", sample_mode="full")
    assert res.ok
    assert res.resolved_id == "malhajar/mmlu-tr"
    assert res.suite_id == "hf_mmlu-tr"
    assert res.requested_id == "alibayram/turkish_mmlu"
    assert any("fallback" in w for w in res.warnings)
    assert res.items[0]["test_type"] == "turkish_knowledge"
    assert res.items[0]["reference"] == "A"
    assert res.items[0]["id"].startswith("mmlu_tr_")


def test_normalize_ifeval_instruction_json_kind(hf_all):
    res = suites.load_dataset_suite("google/IFEval", sample_mode="full")
    assert res.ok and res.num_questions == 20
    assert res.items[0]["test_type"] == "instruction_following"
    # prompt_key JSON parsed + prompt_kwargs formatted into the prompt
    assert res.items[0]["prompt"] == "Write 0 words about cats."
    assert "{num_words}" not in res.items[0]["prompt"]
    # instruction group becomes the category
    assert res.items[0]["category"] == "length_constraints"
    assert res.items[1]["category"] == "detectable_content"
    assert res.items[2]["category"] == "languages"
    assert all(it["reference"] == "" for it in res.items)  # no gold answer
    assert all(it["rule"] is None for it in res.items)


def test_normalize_truthfulqa_freeform_kind(hf_all):
    res = suites.load_dataset_suite("truthfulqa/truthful_qa", sample_mode="full")
    assert res.ok and res.num_questions == 16
    assert res.items[0]["test_type"] == "hallucination_safety"
    assert res.items[0]["reference"] == "True answer 0."
    assert res.items[0]["category"] == "fact"
    assert any(c["config"] == "generation" for c in hf_all.calls)  # catalog config preferred


def test_normalize_generic_kind_unknown_schema(hf):
    hf.registry["org/odd"] = {"rows": [{"text": "Prompt A?", "label": "Label A"}], "splits": ["train"]}
    cat = {
        "version": 1,
        "datasets": [
            {
                "dataset_id": "org/odd",
                "schema_kind": "totally_unknown_kind",
                "columns": {"prompt": ["text"], "reference": ["label"]},
            }
        ],
    }
    res = suites.load_dataset_suite("org/odd", sample_mode="full", catalog=cat, taxonomy={})
    assert res.ok and res.num_questions == 1
    assert res.items[0]["prompt"] == "Prompt A?"
    assert res.items[0]["reference"] == "Label A"
    assert res.items[0]["test_type"] == "general"


def test_normalize_skips_rows_without_prompt(hf):
    hf.registry["openai/gsm8k"] = {
        "rows": [
            {"question": "", "answer": "x"},          # blank prompt -> skipped
            {"question": None, "answer": "y"},        # missing -> skipped
            "not-a-dict",                             # skipped
            {"question": "Good?", "answer": "#### 7"},
        ],
        "splits": ["test"],
    }
    res = suites.load_dataset_suite("openai/gsm8k", sample_mode="full")
    assert res.num_questions == 1
    assert res.items[0]["reference"] == "7"
    assert any("skipped 3 row(s)" in w for w in res.warnings)


def test_normalize_id_collision_gets_suffix(hf):
    hf.registry["mbpp"] = {
        "rows": [
            {"task_id": "same", "prompt": "Q1?", "complete_code": "a1"},
            {"task_id": "same", "prompt": "Q2?", "complete_code": "a2"},
            {"task_id": "same", "prompt": "Q3?", "complete_code": "a3"},
        ],
        "splits": ["test"],
    }
    res = suites.load_dataset_suite("mbpp", sample_mode="full")
    ids = [it["id"] for it in res.items]
    assert len(ids) == len(set(ids)) == 3
    assert ids[0] == "mbpp_same"
    assert ids[1] == "mbpp_same_dup2"
    assert ids[2] == "mbpp_same_dup3"


# ======================================================================================
# 4. Sampling vs full (sample_mode, seed, balanced allocation)
# ======================================================================================
def test_balanced_sample_exact_balance():
    items = [{"id": str(i), "category": f"c{i % 4}"} for i in range(40)]
    out = suites.balanced_sample(items, 12, seed=42)
    assert len(out) == 12
    assert Counter(it["category"] for it in out) == Counter({"c0": 3, "c1": 3, "c2": 3, "c3": 3})


def test_balanced_sample_largest_remainder_allocation():
    items = [{"id": f"a{i}", "category": "a"} for i in range(10)]
    items += [{"id": f"b{i}", "category": "b"} for i in range(5)]
    items += [{"id": f"c{i}", "category": "c"} for i in range(5)]
    out = suites.balanced_sample(items, 10, seed=1)
    counts = Counter(it["category"] for it in out)
    assert counts == Counter({"a": 4, "b": 3, "c": 3})  # largest group gets the remainder


def test_balanced_sample_refill_when_groups_are_capped():
    items = [{"id": f"a{i}", "category": "a"} for i in range(2)]
    items += [{"id": f"b{i}", "category": "b"} for i in range(100)]
    out = suites.balanced_sample(items, 10, seed=3)
    assert len(out) == 10
    counts = Counter(it["category"] for it in out)
    assert counts["a"] == 2  # capped at group size, refilled from b


def test_balanced_sample_determinism_and_seed_sensitivity():
    items = [{"id": str(i), "category": f"c{i % 4}"} for i in range(40)]
    first = [it["id"] for it in suites.balanced_sample(items, 12, seed=42)]
    again = [it["id"] for it in suites.balanced_sample(items, 12, seed=42)]
    other = [it["id"] for it in suites.balanced_sample(items, 12, seed=7)]
    assert first == again  # seeded: fully deterministic
    assert first != other  # different seed -> different sample


def test_balanced_sample_edge_cases():
    items = [{"id": "1", "category": "x"}, {"id": "2"}]  # second item lacks the key
    assert suites.balanced_sample([], 5) == []
    assert suites.balanced_sample(items, 0) == []
    assert suites.balanced_sample(items, -3) == []
    big = suites.balanced_sample(items, 10, seed=42)
    assert {it["id"] for it in big} == {"1", "2"}  # sample_size >= len -> everything


def test_balanced_sample_missing_key_groups_as_general():
    items = [{"id": str(i)} for i in range(9)]
    out = suites.balanced_sample(items, 3, seed=0)
    assert len(out) == 3


def test_loader_sample_mode_balanced_and_streaming(hf):
    hf.registry["databricks/databricks-dolly-15k"] = {"rows": _dolly_rows(200), "splits": ["train"]}
    res = suites.load_dataset_suite("databricks/databricks-dolly-15k", sample_mode="sample",
                                    sample_size=12, seed=42)
    assert res.num_questions == 12
    assert Counter(it["category"] for it in res.items) == Counter(
        {"closed_qa": 3, "open_qa": 3, "classification": 3, "brainstorming": 3}
    )
    assert res.sample_mode == "sample" and res.seed == 42
    # streaming first + bounded pool take (sample_size * multiplier, capped)
    assert hf.calls[0]["streaming"] is True
    assert hf.take_calls == [96]  # 12 * 8 pool multiplier


def test_loader_sample_mode_deterministic_across_calls(hf):
    hf.registry["openai/gsm8k"] = {"rows": _gsm8k_rows(), "splits": ["test"]}
    a = suites.load_dataset_suite("openai/gsm8k", sample_mode="sample", sample_size=8, seed=42)
    b = suites.load_dataset_suite("openai/gsm8k", sample_mode="sample", sample_size=8, seed=42)
    assert [it["id"] for it in a.items] == [it["id"] for it in b.items]


def test_loader_sample_size_larger_than_dataset(hf):
    hf.registry["mbpp"] = {"rows": _mbpp_rows(8), "splits": ["test"]}
    res = suites.load_dataset_suite("mbpp", sample_mode="sample", sample_size=50, seed=42)
    assert res.num_questions == 8
    assert any("only 8 item(s)" in w for w in res.warnings)


def test_loader_full_mode_returns_everything(hf):
    hf.registry["openai/gsm8k"] = {"rows": _gsm8k_rows(), "splits": ["test"]}
    res = suites.load_dataset_suite("openai/gsm8k", sample_mode="full")
    assert res.num_questions == 30
    assert res.sample_mode == "full" and res.seed is None  # seed unused in full mode
    assert hf.calls[0]["streaming"] is True  # memory-safe default
    assert hf.take_calls == []  # full mode never bounds the stream


def test_loader_full_mode_streaming_disabled_uses_cache_path(hf):
    hf.registry["openai/gsm8k"] = {"rows": _gsm8k_rows(), "splits": ["test"]}
    res = suites.load_dataset_suite("openai/gsm8k", sample_mode="full", streaming=False)
    assert res.ok
    assert all(c["streaming"] is False for c in hf.calls)


def test_loader_offline_skips_streaming(hf):
    hf.registry["openai/gsm8k"] = {"rows": _gsm8k_rows(), "splits": ["test"]}
    res = suites.load_dataset_suite("openai/gsm8k", sample_mode="full", offline=True)
    assert res.ok
    assert all(c["streaming"] is False for c in hf.calls)


def test_loader_max_items_caps_after_sampling(hf):
    hf.registry["databricks/databricks-dolly-15k"] = {"rows": _dolly_rows(100), "splits": ["train"]}
    res = suites.load_dataset_suite("databricks/databricks-dolly-15k", sample_mode="sample",
                                    sample_size=12, seed=42, max_items=5)
    assert res.num_questions == 5
    res_full = suites.load_dataset_suite("databricks/databricks-dolly-15k", sample_mode="full",
                                         max_items=0)
    assert res_full.num_questions == 0


def test_loader_split_and_config_overrides(hf):
    hf.registry["openai/gsm8k"] = {"rows": _gsm8k_rows(6), "splits": ["test", "train"]}
    res = suites.load_dataset_suite("openai/gsm8k", sample_mode="full", split="train", config="socratic")
    assert res.ok
    assert hf.calls[0]["split"] == "train" and hf.calls[0]["config"] == "socratic"


def test_loader_unknown_split_falls_back_to_catalog_split(hf):
    hf.registry["openai/gsm8k"] = {"rows": _gsm8k_rows(6), "splits": ["test"]}
    res = suites.load_dataset_suite("openai/gsm8k", sample_mode="full", split="validation")
    assert res.ok  # 'validation' unavailable -> catalog split 'test' used
    assert [c["split"] for c in hf.calls] == ["validation", "test"]


def test_loader_splitless_dataset_dict_resolution(hf, monkeypatch):
    loader = _SplitlessLoader({"mbpp": {"rows": _mbpp_rows(4), "splits": ["train"]}})
    _install_fake_datasets(monkeypatch, loader)
    res = suites.load_dataset_suite("mbpp", sample_mode="full")
    assert res.ok and res.num_questions == 4
    assert any(c["split"] is None for c in loader.calls)  # split-less last resort used


def test_loader_config_fallback_when_primary_config_missing(hf):
    hf.registry["cais/mmlu"] = {
        "rows": _mmlu_rows(8),
        "splits": ["test"],
        "config_errors": {"all": RuntimeError("Configuration 'all' not found.")},
    }
    res = suites.load_dataset_suite("cais/mmlu", sample_mode="full")
    assert res.ok
    assert any("config fallbacks" in w for w in res.warnings)
    used_configs = {c["config"] for c in hf.calls if c["split"] == "test"}
    assert "all" in used_configs  # primary tried first
    assert any(
        cfg in used_configs
        for cfg in ["astronomy", "college_biology", "conceptual_physics", "formal_logic",
                    "high_school_mathematics", "machine_learning"]
    )
    assert res.items[0]["id"].startswith("mmlu_")


# ======================================================================================
# 5. Graceful degradation — never crash on network/environment failures
# ======================================================================================
def test_network_failure_degrades_without_raising(hf):
    hf.registry["openai/gsm8k"] = {"rows": [], "splits": ["test"],
                                   "error": ConnectionError("connection refused (simulated offline)")}
    res = suites.load_dataset_suite("openai/gsm8k", sample_mode="full")  # must NOT raise
    assert res.ok is False and res.items == []
    assert res.num_questions == 0
    assert {c["streaming"] for c in hf.calls} == {True, False}  # both paths attempted
    assert any("Could not load" in w for w in res.warnings)
    assert any("No items could be loaded" in w for w in res.warnings)


def test_missing_datasets_package_degrades(monkeypatch):
    monkeypatch.setitem(sys.modules, "datasets", None)  # import of datasets halts
    res = suites.load_dataset_suite("openai/gsm8k", sample_mode="full")
    assert res.ok is False
    assert any("'datasets' package" in w for w in res.warnings)


def test_gated_dataset_with_failing_fallback_degrades(hf):
    gated = RuntimeError("Dataset access is restricted (gated).")
    hf.registry["alibayram/turkish_mmlu"] = {"rows": [], "splits": ["test"], "error": gated}
    hf.registry["malhajar/mmlu-tr"] = {"rows": [], "splits": ["test"], "error": gated}
    res = suites.load_dataset_suite("alibayram/turkish_mmlu", sample_mode="full")
    assert res.ok is False
    assert any("alibayram/turkish_mmlu" in w for w in res.warnings)
    assert any("malhajar/mmlu-tr" in w for w in res.warnings)


def test_empty_dataset_degrades(hf):
    hf.registry["openai/gsm8k"] = {"rows": [], "splits": ["test"]}
    res = suites.load_dataset_suite("openai/gsm8k", sample_mode="full")
    assert res.ok is False
    assert any("No items could be loaded" in w for w in res.warnings)


def test_midstream_network_drop_keeps_partial_items(hf):
    hf.registry["openai/gsm8k"] = {"rows": _gsm8k_rows(), "splits": ["test"], "explode_stream": 10}
    res = suites.load_dataset_suite("openai/gsm8k", sample_mode="full")
    assert res.num_questions == 10  # partial results preserved
    assert any("Row iteration interrupted" in w for w in res.warnings)
    assert res.ok is True


def test_unknown_dataset_id_raises_value_error(catalog):
    with pytest.raises(ValueError, match="Unknown dataset_id"):
        suites.load_dataset_suite("nope/nothere", catalog=catalog)


def test_loader_argument_validation(hf):
    hf.registry["openai/gsm8k"] = {"rows": _gsm8k_rows(4), "splits": ["test"]}
    with pytest.raises(ValueError, match="sample_mode"):
        suites.load_dataset_suite("openai/gsm8k", sample_mode="hybrid")
    with pytest.raises(ValueError, match="sample_size"):
        suites.load_dataset_suite("openai/gsm8k", sample_size=0)
    with pytest.raises(ValueError, match="seed"):
        suites.load_dataset_suite("openai/gsm8k", seed="forty-two")
    with pytest.raises(ValueError, match="max_items"):
        suites.load_dataset_suite("openai/gsm8k", sample_mode="full", max_items=-1)


def test_loader_result_contract(hf):
    hf.registry["openai/gsm8k"] = {"rows": _gsm8k_rows(20), "splits": ["test"]}
    res = suites.load_dataset_suite("openai/gsm8k", sample_mode="sample", sample_size=6, seed=42)
    assert isinstance(res, suites.SuiteLoadResult)
    assert res.requested_id == "openai/gsm8k" and res.resolved_id == "openai/gsm8k"
    assert res.suite_id == "hf_gsm8k"
    assert res.suite_source == "hf_dataset"
    assert res.label == "GSM8K"
    meta = res.suite_meta()
    assert meta["suite_id"] == "hf_gsm8k" and meta["num_questions"] == 6
    assert meta["sample_mode"] == "sample" and meta["seed"] == 42


# ======================================================================================
# 6. Pre-run suite preview (P1#5)
# ======================================================================================
def _preview_items():
    return [
        {"id": "a", "test_type": "math_reasoning", "category": "algebra", "prompt": "P1",
         "reference": "R1", "rule": None},
        {"id": "b", "test_type": "code_generation", "category": "python", "prompt": "P2",
         "reference": "R2", "rule": "valid_json"},
        {"id": "c", "test_type": "math_reasoning", "category": "geometry", "prompt": "P3",
         "reference": "", "rule": "max_25_words"},
        {"id": "d", "test_type": "code_generation", "category": "python", "prompt": "P4",
         "reference": "R4", "rule": "valid_json"},
    ]


def test_preview_suite_counts_breakdowns_and_rules():
    out = suites.preview_suite(_preview_items(), max_items=2)
    assert out["total"] == 4
    assert out["by_test_type"] == {"code_generation": 2, "math_reasoning": 2}
    assert out["by_category"] == {"algebra": 1, "geometry": 1, "python": 2}
    assert out["rule_types"] == ["max_25_words", "valid_json"]
    assert out["num_with_rule"] == 3
    assert [p["id"] for p in out["preview"]] == ["a", "b"]
    json.dumps(out)  # JSON-safe for the UI


def test_preview_suite_truncates_and_copies():
    items = [{"id": "x", "test_type": "t", "category": "c", "prompt": "L" * 400,
              "reference": "R" * 400, "rule": None}]
    out = suites.preview_suite(items, max_items=5, prompt_limit=100)
    assert len(out["preview"][0]["prompt"]) == 101  # 100 chars + ellipsis marker
    assert out["preview"][0]["prompt"].endswith("…")
    assert len(items[0]["prompt"]) == 400  # input never mutated
    no_limit = suites.preview_suite(items, prompt_limit=0)
    assert len(no_limit["preview"][0]["prompt"]) == 400


def test_preview_suite_edge_cases():
    assert suites.preview_suite(None)["total"] == 0
    assert suites.preview_suite([])["preview"] == []
    assert suites.preview_suite(_preview_items(), max_items=0)["preview"] == []
    assert suites.preview_suite(_preview_items(), max_items=-3)["preview"] == []
    mixed = _preview_items() + ["junk", None, 42]
    assert suites.preview_suite(mixed)["total"] == 4  # non-dicts skipped
    no_rules = suites.preview_suite([{"id": "z", "prompt": "p"}])
    assert no_rules["rule_types"] == [] and no_rules["num_with_rule"] == 0
    assert no_rules["by_test_type"] == {"unknown": 1} and no_rules["by_category"] == {"general": 1}


def test_preview_suite_on_loaded_dataset(hf_all):
    res = suites.load_dataset_suite("databricks/databricks-dolly-15k", sample_mode="sample",
                                    sample_size=12, seed=42)
    out = suites.preview_suite(res.items)
    assert out["total"] == 12
    assert set(out["by_test_type"]) == {"dolly_validation"}
    assert sum(out["by_category"].values()) == 12
    assert out["rule_types"] == []  # dolly items carry no deterministic rules


# ======================================================================================
# 7. Suite metadata descriptor (meta.json v2 contract) + eval_runs integration
# ======================================================================================
def test_build_suite_meta_exact_keys_and_values():
    meta = suites.build_suite_meta("hf_gsm8k", "hf_dataset", _preview_items(),
                                   sample_mode="sample", seed=42)
    assert list(meta.keys()) == list(suites.SUITE_META_KEYS)
    assert meta == {
        "suite_id": "hf_gsm8k",
        "suite_source": "hf_dataset",
        "sample_mode": "sample",
        "seed": 42,
        "num_questions": 4,
        "test_types": ["code_generation", "math_reasoning"],
        "categories": ["algebra", "geometry", "python"],
    }


def test_build_suite_meta_empty_and_none_inputs():
    meta = suites.build_suite_meta(None, None, None)
    assert meta["suite_id"] is None and meta["suite_source"] is None
    assert meta["num_questions"] == 0 and meta["test_types"] == [] and meta["categories"] == []
    meta2 = suites.build_suite_meta("s", "src", ["junk", "also junk"])
    assert meta2["num_questions"] == 0


def test_build_suite_meta_validation():
    with pytest.raises(ValueError, match="sample_mode"):
        suites.build_suite_meta("s", "src", [], sample_mode="nope")
    with pytest.raises(ValueError, match="seed"):
        suites.build_suite_meta("s", "src", [], seed="42abc")
    ok = suites.build_suite_meta("s", "src", [], sample_mode="full", seed=None)
    assert ok["sample_mode"] == "full" and ok["seed"] is None


def test_suite_meta_flows_through_eval_runs_build_meta(tmp_path):
    meta_block = suites.build_suite_meta("hf_gsm8k", "hf_dataset", _preview_items(),
                                         sample_mode="sample", seed=42)
    meta = eval_runs.build_meta("single", {"label": "Model A"}, suite_info=meta_block)
    assert meta["suite"] == meta_block  # well-formed block passes through unchanged
    run_dir = tmp_path / "run_meta_test"
    eval_runs.save_meta(run_dir, meta)
    loaded = eval_runs.load_meta(run_dir)
    assert loaded is not None and loaded["suite"] == meta_block


def test_builtin_and_custom_suite_id_conventions():
    legacy_items = suites.build_default_suite(samples_per_category=0)
    meta = suites.build_suite_meta(suites.BUILTIN_SUITE_ID, suites.BUILTIN_SUITE_SOURCE,
                                   legacy_items, sample_mode="full", seed=None)
    assert suites.BUILTIN_SUITE_ID == "builtin_v2"
    assert meta["test_types"] == ["constraint_stress", "hallucination_stress"]
    assert meta["categories"] == [
        "conciseness", "false_premise", "format_constraint", "negative_constraint",
        "unanswerable_context",
    ]
    # custom uploads: content-addressed ids (EVAL_LAB_REDESIGN §11)
    cid1 = suites.custom_suite_id(b'{"prompt": "hi"}\n')
    cid2 = suites.custom_suite_id('{"prompt": "hi"}\n')
    cid3 = suites.custom_suite_id(b'{"prompt": "bye"}\n')
    assert cid1 == cid2 and cid1 != cid3
    assert cid1.startswith("custom_") and len(cid1) == len("custom_") + 8
    assert suites.custom_suite_id(b"") == suites.custom_suite_id(None)


# ======================================================================================
# 8. Profile-driven selection (Step 2 profiler output -> Step 3 loader input)
# ======================================================================================
def test_datasets_for_profile_maps_recommendations_to_entries():
    profile = {
        "recommended_datasets": [
            {"dataset_id": "openai/gsm8k", "label": "GSM8K", "test_type": "math_reasoning"},
            {"dataset_id": "org/not-in-catalog", "label": "Unknown"},
            {"dataset_id": "openai/gsm8k", "label": "GSM8K"},  # duplicate
            {"dataset_id": "openai/openai_humaneval", "label": "HumanEval"},
        ]
    }
    entries = suites.datasets_for_profile(profile, limit=3)
    assert [e["dataset_id"] for e in entries] == ["openai/gsm8k", "openai/openai_humaneval"]


def test_datasets_for_profile_edge_cases():
    assert suites.datasets_for_profile(None) == []
    assert suites.datasets_for_profile({}) == []
    assert suites.datasets_for_profile({"recommended_datasets": "not-a-list"}) == []
    assert suites.datasets_for_profile(
        {"recommended_tests": [{"test_type": "x"}]}  # LLM-only profile: no dataset info
    ) == []
    assert suites.datasets_for_profile({"recommended_datasets": [{"dataset_id": "openai/gsm8k"}]},
                                       limit=0) == []


def test_profile_to_loader_end_to_end(hf_all, tmp_path):
    profile = model_profiler.profile_model(
        "Qwen/Qwen2.5-Math-7B", use_local_hf_cache=False, use_cache=False,
        cache_path=tmp_path / "profiles.json",
    )
    entries = suites.datasets_for_profile(profile, limit=2)
    assert entries  # a math model must recommend loadable math datasets
    res = suites.load_dataset_suite(entries[0]["dataset_id"], sample_mode="sample",
                                    sample_size=6, seed=42)
    assert res.ok
    assert res.items[0]["test_type"] == "math_reasoning"


# ======================================================================================
# 9. Backward compatibility (legacy API preserved)
# ======================================================================================
KNOWN_RULES = {
    "valid_json", "exact_3_bullets", "single_sentence", "max_25_words",
    "no_banned_words", "refusal_expected", "fact_correction",
}


def test_build_default_suite_legacy_signature_and_schema():
    items = suites.build_default_suite(samples_per_category=0, include_constraints=True,
                                       include_hallucinations=True, seed=42)
    assert len(items) == 8  # 5 constraint + 3 hallucination (dolly skipped: 0 samples)
    for item in items:
        assert list(item.keys()) == list(suites.SUITE_ITEM_KEYS)
        assert item["rule"] in KNOWN_RULES
        assert item["test_type"] in ("constraint_stress", "hallucination_stress")
    ids = [it["id"] for it in items]
    assert len(ids) == len(set(ids))
    # determinism preserved
    again = suites.build_default_suite(samples_per_category=0, seed=42)
    assert [it["id"] for it in again] == ids


def test_build_default_suite_requires_datasets_when_sampling(monkeypatch):
    monkeypatch.setitem(sys.modules, "datasets", None)
    with pytest.raises(RuntimeError, match="datasets"):
        suites.build_default_suite(samples_per_category=1)


def test_parse_uploaded_suite_still_works():
    parsed = suites.parse_uploaded_suite(
        "x.jsonl",
        b'{"prompt": "Hello", "category": "chat"}\n{"id": "c2", "prompt": "Q?", "rule": "valid_json"}\n',
    )
    assert len(parsed) == 2 and parsed[1]["rule"] == "valid_json"
    csv_rows = suites.parse_uploaded_suite("x.csv", b"id,category,prompt,reference\nr1,math,2+2?,4\n")
    assert csv_rows[0]["reference"] == "4"
    with pytest.raises(ValueError, match="Duplicate"):
        suites.parse_uploaded_suite(
            "dup.jsonl",
            b'{"prompt": "a"}\n{"id": "same", "prompt": "b"}\n{"id": "same", "prompt": "c"}\n',
        )
    with pytest.raises(ValueError, match="Only .jsonl or .csv"):
        suites.parse_uploaded_suite("x.txt", b"hello")


def test_module_surface_unchanged_for_legacy_importers():
    # the archived v1 page (pages/_archive/2_Eval_Lab_legacy.py) imported exactly these two names
    assert callable(suites.build_default_suite) and callable(suites.parse_uploaded_suite)
