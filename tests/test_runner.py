"""Comprehensive test suite for core/runner.py."""
from __future__ import annotations

import contextlib
import io
import json
import logging
import os
import re
import socket
import sys
import threading
import time
import types
import urllib.error
import urllib.request
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ASSETS = HERE / "test_assets"
REQ_LOG = ASSETS / "mock_requests.jsonl"

TAG_OPEN = "<" + "think>"
TAG_CLOSE = "<" + "/think>"
TAG_PREFIX = "<" + "think"
SYS_PROMPT_TR = "sen bir yardimcisın"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _reset_reqlog() -> None:
    REQ_LOG.write_text("", encoding="utf-8")


def _reqlog() -> list[dict]:
    if not REQ_LOG.exists():
        return []
    return [json.loads(line) for line in REQ_LOG.read_text(encoding="utf-8").splitlines() if line.strip()]


class _StubAPIError(Exception):
    def __init__(self, status_code: int, message: str):
        super().__init__(f"HTTP {status_code}: {message}")
        self.status_code = status_code


def _wrap(d):
    if isinstance(d, dict):
        return types.SimpleNamespace(**{k: _wrap(v) for k, v in d.items()})
    if isinstance(d, list):
        return [_wrap(x) for x in d]
    return d


class _StubOpenAI:
    def __init__(self, base_url=None, api_key=None, timeout=None, max_retries=None):
        self.base_url = str(base_url).rstrip("/")
        self.api_key = api_key
        self.timeout = timeout if timeout is not None else 60
        self.max_retries = max_retries
        outer = self

        class _Completions:
            def create(self, **kw):
                extra = kw.pop("extra_body", None) or {}
                payload = {**kw, **extra}
                wants_stream = bool(payload.get("stream"))
                req = urllib.request.Request(
                    outer.base_url + "/chat/completions",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                try:
                    with urllib.request.urlopen(req, timeout=outer.timeout) as r:
                        data = json.loads(r.read().decode("utf-8"))
                except urllib.error.HTTPError as e:
                    raise _StubAPIError(e.code, e.read().decode("utf-8", "replace")[:200]) from None
                if not wants_stream:
                    return _wrap(data)
                # v2 stream contract: stream=True must return an iterable of chunk
                # objects. Adapt the fake server's full JSON into a single-chunk
                # stream (generator: iterable AND close()-able, like the real SDK).
                choice = (data.get("choices") or [{}])[0]
                msg = choice.get("message") or choice.get("delta") or {}
                chunk = {
                    "id": data.get("id", "chatcmpl-stub"),
                    "object": "chat.completion.chunk",
                    "model": data.get("model"),
                    "created": data.get("created", 0),
                    "choices": [{
                        "index": choice.get("index", 0),
                        "delta": msg,
                        "message": msg,  # delta.message fallback reads this too
                        "finish_reason": choice.get("finish_reason"),
                    }],
                }
                if data.get("usage") is not None:
                    chunk["usage"] = data["usage"]

                def _gen():
                    yield _wrap(chunk)

                return _gen()

        class _Models:
            def list(self):
                with urllib.request.urlopen(outer.base_url + "/models", timeout=outer.timeout) as r:
                    return _wrap(json.loads(r.read().decode("utf-8")))

        self.chat = types.SimpleNamespace(completions=_Completions())
        self.models = _Models()


@pytest.fixture(autouse=True)
def stub_ml_dependencies(monkeypatch: pytest.MonkeyPatch) -> dict:
    """Isolate openai, torch, and transformers stubs per test."""
    calls: dict[str, list] = {"tok": [], "model": [], "tpl": [], "gen": [], "enc": []}

    openai_stub = types.ModuleType("openai")
    openai_stub.OpenAI = _StubOpenAI

    torch_stub = types.ModuleType("torch")
    torch_stub.cuda = types.SimpleNamespace(
        is_available=lambda: False,
        synchronize=lambda: None,
        empty_cache=lambda: None,
        ipc_collect=lambda: None,
    )
    torch_stub.backends = types.SimpleNamespace(
        mps=types.SimpleNamespace(is_available=lambda: False),
    )
    torch_stub.bfloat16 = "bfloat16"
    torch_stub.float32 = "float32"
    torch_stub.manual_seed = lambda seed: None

    @contextlib.contextmanager
    def _inf_mode():
        yield

    torch_stub.inference_mode = _inf_mode

    class _FakeIds2d:
        def __init__(self, n: int):
            self.shape = (1, n)

    class _FakeEnc(dict):
        def __init__(self, n: int):
            super().__init__(input_ids=_FakeIds2d(n))

        def to(self, device):
            return self

    class _FakeTokenizer:
        eos_token_id = 2
        pad_token_id = None

        def __init__(self, name: str):
            self.name = name

        @classmethod
        def from_pretrained(cls, name: str, **kw):
            calls["tok"].append(name)
            return cls(name)

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kw):
            calls["tpl"].append(bool(kw))
            if kw:
                raise TypeError("this chat template does not support 'enable_thinking'")
            return "TEMPLATE(" + messages[-1]["content"] + ")"

        def __call__(self, text: str, return_tensors=None, truncation=False, max_length=None, **kw):
            # v2 runner hardening passes truncation_side="left" (and may add more
            # tokenizer kwargs later); accept-and-ignore keeps the stub future-proof.
            calls["enc"].append((text, truncation, max_length))
            return _FakeEnc(max(1, len(text.split())))

        def decode(self, ids, skip_special_tokens=True) -> str:
            return "hf answer " + "-".join(str(i) for i in ids)

    class _NewTokens:
        def __getitem__(self, sl):
            return [11, 12, 13]

    class _FakeOut:
        def __getitem__(self, i):
            return _NewTokens()

    class _FakeModel:
        def __init__(self):
            self.config = types.SimpleNamespace(model_max_length=4096)

        @classmethod
        def from_pretrained(cls, name: str, **kw):
            calls["model"].append(kw)
            return cls()

        def to(self, device):
            return self

        def eval(self):
            return None

        def generate(self, **kw):
            calls["gen"].append(kw)
            return _FakeOut()

    tf_stub = types.ModuleType("transformers")
    tf_stub.__version__ = "4.56.0"
    tf_stub.AutoConfig = types.SimpleNamespace(from_pretrained=lambda *a, **kw: None)
    tf_stub.AutoTokenizer = _FakeTokenizer
    tf_stub.AutoModelForCausalLM = _FakeModel
    tf_stub.StoppingCriteria = object
    tf_stub.StoppingCriteriaList = list

    monkeypatch.setitem(sys.modules, "openai", openai_stub)
    monkeypatch.setitem(sys.modules, "torch", torch_stub)
    monkeypatch.setitem(sys.modules, "transformers", tf_stub)

    from core import runner
    monkeypatch.setattr(runner, "OpenAI", _StubOpenAI)
    monkeypatch.setattr(runner, "torch", torch_stub)
    monkeypatch.setattr(runner, "transformers", tf_stub)
    monkeypatch.setattr(runner, "AutoConfig", tf_stub.AutoConfig)
    monkeypatch.setattr(runner, "AutoTokenizer", _FakeTokenizer)
    monkeypatch.setattr(runner, "AutoModelForCausalLM", _FakeModel)

    return {"calls": calls, "tf": tf_stub}


@pytest.fixture
def runner_env(tmp_path: Path) -> dict:
    assert (ASSETS / "mock_server.py").exists(), "test_assets/mock_server.py is missing"

    dummy = tmp_path / "dummy.gguf"
    dummy.write_bytes(b"GGUFdummy")
    dying = tmp_path / "dying.gguf"
    dying.write_bytes(b"GGUFdummy")
    preval = tmp_path / "prevalence.gguf"
    preval.write_bytes(b"GGUFdummy")

    py = getattr(sys, "_base_executable", None) or sys.executable
    if sys.platform == "win32":
        fake_bin = tmp_path / "fake_server.bat"
        fake_bin.write_text(f'@echo off\r\n"{py}" "{ASSETS / "mock_server.py"}" %*\r\n', encoding="utf-8")

        dying_bin = tmp_path / "dying_server.bat"
        dying_bin.write_text("@echo off\r\necho FATAL: model load failed (fake OOM) 1>&2\r\nexit /b 3\r\n", encoding="utf-8")
    else:
        fake_bin = tmp_path / "fake_server.sh"
        fake_bin.write_text(f'#!/bin/sh\nexec "{py}" "{ASSETS / "mock_server.py"}" "$@"\n', encoding="utf-8")
        fake_bin.chmod(0o755)

        dying_bin = tmp_path / "dying_server.sh"
        dying_bin.write_text('#!/bin/sh\necho "FATAL: model load failed (fake OOM)" >&2\nexit 3\n', encoding="utf-8")
        dying_bin.chmod(0o755)

    return {
        "rundir": tmp_path,
        "dummy": dummy,
        "dying": dying,
        "preval": preval,
        "fake_bin": fake_bin,
        "dying_bin": dying_bin,
    }



def test_t1_gguf_batch_happy_path(runner_env: dict) -> None:
    from core import runner

    _reset_reqlog()
    port = _free_port()
    prog: list[tuple] = []

    res = runner.run_gguf_batch(
        runner_env["dummy"],
        runner_env["fake_bin"],
        [{"id": 1, "prompt": "hello"}, {"id": 2, "prompt": "THINK about it"}],
        system_prompt=SYS_PROMPT_TR,
        enable_thinking=False,
        port=port,
        progress_cb=lambda i, t, m: prog.append((i, t, m)),
    )

    assert len(res) == 2
    assert set(res[0]) == {"id", "answer", "tokens", "latency_sec", "tok_per_sec", "error", "thinking_warning"}
    assert res[0]["answer"] == "mock answer: hello"
    assert TAG_PREFIX not in res[1]["answer"] and "result: thinking finished" in res[1]["answer"]
    # Holds by construction, not by luck: runner._report_timing floors a
    # successful item's latency at 1 ms, so a loopback server answering in
    # well under a millisecond still reports positive latency and tok/s.
    assert all(r["tokens"] > 0 and r["latency_sec"] > 0 and r["tok_per_sec"] > 0 for r in res)
    assert all(r["error"] == "" for r in res)
    # v2 progress contract: fine-grained monotonic fractions ending at 1.0
    # (loading band 15->40%, then per-chunk generation band ->100%), not the
    # legacy (item_idx, total) tuple shape this test was written against.
    fracs = [p[0] for p in prog]
    assert len(fracs) >= 2 and fracs == sorted(fracs) and fracs[-1] == 1.0

    rl = _reqlog()
    assert len(rl) == 2
    assert rl[0]["messages"][0]["role"] == "system" and rl[0]["messages"][1]["role"] == "user"
    assert rl[0]["messages"][0]["content"] == SYS_PROMPT_TR
    assert rl[0]["chat_template_kwargs"] == {"enable_thinking": False}

    t0 = time.time()
    while time.time() - t0 < 6 and not runner._port_free(port):
        time.sleep(0.25)
    assert runner._port_free(port)
    # Per-run log filename (2026-12-22 audit): llama-server-<stem>-<pid>-<ts>.log
    assert list(runner_env["rundir"].glob("llama-server-dummy-*.log"))


def test_t1b_sub_millisecond_response_never_reports_zero_timing(
    runner_env: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression for the Linux CI timing flake (mock server answering < 1 ms).

    ``round(0.0004, 3)`` is ``0.0``, so ``run_gguf_batch`` used to hand back a
    ``latency_sec`` of ``0.0`` for a request that plainly succeeded, breaking the
    positive-timing contract asserted in :func:`test_t1_gguf_batch_happy_path`.
    The 1 ms floor in ``runner._report_timing`` makes that unrepresentable.
    """
    from core import runner

    class _SubMsClock:
        """The real ``time`` module with a 0.4 ms-stepping ``perf_counter``.

        ``runner`` times completions with ``perf_counter`` and everything else
        (server health polling, progress sleeps) with ``monotonic``/``sleep``,
        so shadowing only ``perf_counter`` on this shim -- rather than patching
        the process-wide ``time`` module -- leaves the HTTP stack untouched and
        makes the sub-millisecond case deterministic instead of racy.
        """

        def __init__(self, step: float) -> None:
            self._now = 1000.0
            self._step = step

        def perf_counter(self) -> float:
            self._now += self._step
            return self._now

        def __getattr__(self, name):  # monotonic/sleep/time/... stay the real ones
            return getattr(time, name)

    monkeypatch.setattr(runner, "time", _SubMsClock(0.0004))

    _reset_reqlog()
    port = _free_port()
    res = runner.run_gguf_batch(
        runner_env["dummy"],
        runner_env["fake_bin"],
        [{"id": 1, "prompt": "hello"}],
        port=port,
    )

    assert res[0]["error"] == ""
    assert res[0]["tokens"] > 0
    # The CI contract first: positive latency and speed. Pre-fix this row carried
    # latency_sec=0.0, because elapsed was 0.0004 s and round(..., 3) == 0.0.
    assert res[0]["latency_sec"] > 0 and res[0]["tok_per_sec"] > 0
    # ...then the mechanism: the value is the 1 ms floor, not a real 0.0.
    assert res[0]["latency_sec"] == runner.MIN_REPORTED_LATENCY_SEC

    t0 = time.time()
    while time.time() - t0 < 6 and not runner._port_free(port):
        time.sleep(0.25)
    assert runner._port_free(port)


def test_t1c_report_timing_floor_edges() -> None:
    """``runner._report_timing`` floors sub-ms successes and leaves others exact."""
    from core import runner

    floor = runner.MIN_REPORTED_LATENCY_SEC

    # Sub-millisecond: floored to 1 ms instead of collapsing to 0.0.
    assert runner._report_timing(0.0004, 3) == (floor, 7500.0)
    # A clock that reads identically twice (elapsed == 0) still reports > 0.
    assert runner._report_timing(0.0, 5) == (floor, 5_000_000.0)
    # At/above the floor the pair is exactly what was measured, and speed keeps
    # dividing by RAW elapsed rather than the 1 ms-quantised latency.
    assert runner._report_timing(0.001, 2) == (0.001, 2000.0)
    assert runner._report_timing(1.2345, 10) == (1.234, 8.1)
    assert runner._report_timing(12.3456, 50) == (12.346, 4.05)
    # A zero-token success keeps its real latency but honestly reports 0.0 tok/s.
    assert runner._report_timing(2.5, 0) == (2.5, 0.0)


def test_t2_http_400_chat_template_kwargs_fallback(runner_env: dict) -> None:
    from core import runner

    _reset_reqlog()
    port = _free_port()
    res = runner.run_gguf_batch(
        runner_env["dummy"],
        runner_env["fake_bin"],
        [{"id": 1, "prompt": "NOKWARGS test"}],
        enable_thinking=True,
        port=port,
    )
    assert res[0]["error"] == "" and res[0]["answer"] == "mock answer: NOKWARGS test"

    rl = _reqlog()
    assert len(rl) == 2
    assert "chat_template_kwargs" in rl[0]
    assert "chat_template_kwargs" not in rl[1]


def test_t3_http_500_per_item_error_batch_continues(runner_env: dict) -> None:
    from core import runner

    _reset_reqlog()
    port = _free_port()
    res = runner.run_gguf_batch(
        runner_env["dummy"],
        runner_env["fake_bin"],
        [{"id": 1, "prompt": "BOOM x"}, {"id": 2, "prompt": "normal"}],
        port=port,
    )
    assert res[0]["error"] != "" and "500" in res[0]["error"]
    assert res[0]["answer"] == "" and res[0]["tokens"] == 0
    assert res[1]["error"] == "" and res[1]["answer"] == "mock answer: normal"
    assert [r["id"] for r in res] == [1, 2]


def test_t4_port_occupied_automatic_free_port_selection(runner_env: dict) -> None:
    from core import runner

    port = _free_port()
    occupier = socket.socket()
    occupier.bind(("127.0.0.1", port))
    occupier.listen(16)
    _reset_reqlog()
    try:
        res = runner.run_gguf_batch(
            runner_env["dummy"],
            runner_env["fake_bin"],
            [{"id": 1, "prompt": "port test"}],
            port=port,
        )
        assert res[0]["error"] == "" and res[0]["answer"] == "mock answer: port test"
        assert runner._port_free(port) is False
        assert len(_reqlog()) == 1
    finally:
        occupier.close()


def test_t5_dying_binary_fail_fast_and_log_tail(runner_env: dict) -> None:
    from core import runner

    t0 = time.time()
    with pytest.raises(RuntimeError, match="fake OOM"):
        runner.run_gguf_batch(runner_env["dying"], runner_env["dying_bin"], [{"id": 1, "prompt": "x"}], port=_free_port())
    elapsed = time.time() - t0
    assert elapsed < 30
    # Per-run log filename (2026-12-22 audit): llama-server-<stem>-<pid>-<ts>.log
    log_files = list(runner_env["rundir"].glob("llama-server-dying-*.log"))
    assert len(log_files) == 1
    log_text = log_files[0].read_text(encoding="utf-8", errors="replace")
    assert "FATAL" in log_text


def test_t6_pre_validation_missing_key_server_never_starts(runner_env: dict) -> None:
    from core import runner

    with pytest.raises(ValueError, match="prompt"):
        runner.run_gguf_batch(runner_env["preval"], runner_env["fake_bin"], [{"id": 1}], port=_free_port())
    # Per-run log filename (2026-12-22 audit): pre-validation failure starts no
    # server, so no per-run log file is created either.
    assert not list(runner_env["rundir"].glob("llama-server-prevalence-*.log"))


def test_t7_hf_path_template_fallback_dtype_eos_prevalidation(
    stub_ml_dependencies: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    from core import runner

    calls = stub_ml_dependencies["calls"]
    monkeypatch.setattr(runner, "_ensure_hf_model_cached", lambda *a, **kw: None)

    res = runner.run_hf_batch("fake-model", [{"id": 1, "prompt": "selam"}], enable_thinking=True)
    assert res[0]["error"] == ""
    assert res[0]["tokens"] == 3
    assert res[0]["answer"] == "hf answer 11-12-13"
    assert "does not support reasoning mode" in res[0]["thinking_warning"]

    mkw = calls["model"][0]
    assert "dtype" in mkw and "torch_dtype" not in mkw
    assert mkw.get("use_kernels") is False and mkw.get("attn_implementation") == "sdpa"
    assert calls["tpl"] == [True, False]

    gk = calls["gen"][0]
    assert gk.get("eos_token_id") == 2
    assert gk.get("do_sample") is False and "temperature" not in gk
    assert calls["enc"][0][1] is True and calls["enc"][0][2] == 4096 - 256

    tok_count = len(calls["tok"])
    with pytest.raises(ValueError):
        runner.run_hf_batch("fake-model", [{"id": 2}])
    assert len(calls["tok"]) == tok_count


def test_t8_unit_helpers_and_validation(
    stub_ml_dependencies: dict, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from core import runner

    assert runner._strip_think_tags("a " + TAG_OPEN + "x" + TAG_CLOSE + " b") == "a  b"
    assert runner._strip_think_tags("a " + TAG_OPEN + "partial") == "a"
    assert runner._strip_think_tags("plain answer") == "plain answer"

    tf_stub = stub_ml_dependencies["tf"]
    monkeypatch.setattr(
        tf_stub.AutoConfig,
        "from_pretrained",
        lambda *a, **kw: types.SimpleNamespace(architectures=["XLMRobertaModel"], model_type="xlm-roberta"),
    )
    with pytest.raises(RuntimeError, match="Incompatible Model Architecture"):
        runner._validate_causal_lm_config("BAAI/bge-m3")

    sub = tmp_path / "md"
    sub.mkdir()
    (sub / "B.gguf").write_bytes(b"x")
    (sub / "a.gguf").write_bytes(b"x")
    assert [p.name for p in runner.discover_gguf_models(sub)] == ["a.gguf", "B.gguf"]
    assert runner.discover_gguf_models(tmp_path / "yok") == []

    with pytest.raises(ValueError):
        runner._validate_items(["not-a-dict"])
    runner._validate_items([])


def _isolate_model_sources(tmp_path, monkeypatch):
    """HF cache / Ollama / LM Studio taramalarını tmp_path'e izole eder (2026-12-20)."""
    import huggingface_hub.constants as hfc

    monkeypatch.setattr(hfc, "HF_HUB_CACHE", str(tmp_path / "hfhub"))  # yok → HF atlanır
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("OLLAMA_MODELS", str(tmp_path / "ollama-yok"))  # yok → Ollama atlanır


def test_discover_local_models_finds_ollama_gguf(tmp_path, monkeypatch):
    """Ollama manifest+blob taraması: digest → blob yolu çözülür (filtresiz discover)."""
    from core import runner

    _isolate_model_sources(tmp_path, monkeypatch)
    ollama = tmp_path / "ollama"
    monkeypatch.setenv("OLLAMA_MODELS", str(ollama))  # izolasyonu test köküne yönlendir
    man_dir = ollama / "manifests" / "registry.ollama.ai" / "library" / "testmod"
    man_dir.mkdir(parents=True)
    blob_dir = ollama / "blobs"
    blob_dir.mkdir()
    blob = blob_dir / "sha256-abc123"
    blob.write_bytes(b"x" * 123)
    (man_dir / "latest").write_text(json.dumps({
        "layers": [{"mediaType": "application/vnd.ollama.image.model", "digest": "sha256:abc123"}],
    }), encoding="utf-8")

    res = runner.discover_local_models(tmp_path / "models-yok")
    oll_items = [r for r in res if r["source_tag"] == "Ollama"]
    assert len(oll_items) == 1
    assert oll_items[0]["value"] == str(blob)
    assert oll_items[0]["type"] == "gguf"
    assert oll_items[0]["size_bytes"] == 123
    assert "testmod:latest" in oll_items[0]["label"]


def test_discover_local_models_models_dir_and_lmstudio(tmp_path, monkeypatch):
    """models/ + LM Studio kaynakları filtreSİZ listelenir (öncelik sırası korunur)."""
    from core import runner

    _isolate_model_sources(tmp_path, monkeypatch)
    mdir = tmp_path / "models"
    mdir.mkdir()
    (mdir / "alpha.gguf").write_bytes(b"x" * 10)
    lms = tmp_path / ".cache" / "lm-studio" / "models" / "org" / "mod"
    lms.mkdir(parents=True)
    (lms / "beta.gguf").write_bytes(b"y" * 20)

    res = runner.discover_local_models(mdir)
    srcs = [r["source_tag"] for r in res]
    assert set(srcs) == {"models/", "LM Studio"}
    assert srcs.index("models/") < srcs.index("LM Studio")  # öncelik: models/ önce
    labels = {r["label"] for r in res}
    assert labels == {"alpha.gguf", "beta.gguf"}


def test_discover_local_models_hf_cache_multiparts_merged(tmp_path, monkeypatch):
    """HF cache GGUF repoları taranır; çok parçalı dosyalar tek girdide birleşir."""
    from core import runner
    import huggingface_hub.constants as hfc

    _isolate_model_sources(tmp_path, monkeypatch)
    hf = tmp_path / "hfhub"
    snap = hf / "models--org--repo" / "snapshots" / "rev123"
    snap.mkdir(parents=True)
    (snap / "big-model-00001-of-00002.gguf").write_bytes(b"x" * 100)
    (snap / "big-model-00002-of-00002.gguf").write_bytes(b"y" * 50)
    monkeypatch.setattr(hfc, "HF_HUB_CACHE", str(hf))

    res = runner.discover_local_models(tmp_path / "models-yok")
    hf_items = [r for r in res if r["source_tag"] == "HF Cache"]
    assert len(hf_items) == 1
    assert "(2 parts)" in hf_items[0]["label"]
    assert hf_items[0]["size_bytes"] == 150  # toplam boyut
    assert hf_items[0]["value"].endswith("big-model-00001-of-00002.gguf")  # primary = parça 1


def test_search_local_models_contract_unchanged(tmp_path, monkeypatch):
    """search_local_models sözleşmesi: <2 karakter → [], eşleşme yok → [], adla filtre."""
    from core import runner

    _isolate_model_sources(tmp_path, monkeypatch)
    mdir = tmp_path / "models"
    mdir.mkdir()
    (mdir / "qwen-test.gguf").write_bytes(b"x" * 10)

    assert runner.search_local_models("q", mdir) == []  # <2 karakter
    assert runner.search_local_models("zzz-yok", mdir) == []  # eşleşme yok
    res = runner.search_local_models("qwen", mdir)
    assert len(res) == 1
    assert res[0]["label"] == "qwen-test.gguf"
    assert res[0]["source_tag"] == "models/"


# --- fetch_openai_models progress_cb (2026-12-21): "List models" loading-feedback hook ---------
# Hermetic (no network/subprocess): the OpenAI client + server auto-start are
# stubbed, so the stage callbacks are the only thing under test.

def test_fetch_openai_models_progress_cb_reports_probe_stages(monkeypatch):
    """localhost probe -> auto-start + /v1/models stage callbacks fire in order."""
    from core import runner

    stages: list[str] = []
    monkeypatch.setattr(runner, "ensure_local_api_server",
                        lambda url, unsloth_start_cmd="", lang="tr", stop_check=None: (True, "server ready"))

    class _FakeModels:
        def list(self):
            return types.SimpleNamespace(data=[
                types.SimpleNamespace(id="llama3.1:8b"),
                types.SimpleNamespace(id="qwen2.5-coder:7b"),
                types.SimpleNamespace(id=None),  # junk id dropped by the fetch
            ])

    class _FakeClient:
        def __init__(self, **kw):
            self.models = _FakeModels()

    monkeypatch.setattr(runner, "OpenAI", _FakeClient)
    models = runner.fetch_openai_models(
        "http://localhost:11434/v1", api_key="local", progress_cb=stages.append,
    )
    assert models == ["llama3.1:8b", "qwen2.5-coder:7b"]  # sorted, junk dropped
    assert len(stages) == 2
    assert "auto-start" in stages[0].lower()   # localhost -> ensure-server stage first
    assert "/v1/models" in stages[1]           # then the primary query stage


def test_fetch_openai_models_progress_cb_announces_ollama_fallback(monkeypatch):
    """Ollama primary failure -> the /api/tags fallback stage is announced before the retry."""
    from core import runner

    stages: list[str] = []
    monkeypatch.setattr(runner, "ensure_local_api_server",
                        lambda url, unsloth_start_cmd="", lang="tr", stop_check=None: (True, "server ready"))

    class _BoomModels:
        def list(self):
            raise RuntimeError("primary down")

    class _BoomClient:
        def __init__(self, **kw):
            self.models = _BoomModels()

    monkeypatch.setattr(runner, "OpenAI", _BoomClient)

    class _FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps({"models": [{"name": "llama3"}, {"name": "qwen2.5"}]}).encode()

    class _FakeOpener:
        def open(self, url, timeout=None):
            assert url.endswith("/api/tags")  # root URL (the /v1 suffix is stripped)
            return _FakeResp()

    monkeypatch.setattr(runner, "_NO_PROXY_OPENER", _FakeOpener())
    models = runner.fetch_openai_models("http://localhost:11434/v1", progress_cb=stages.append)
    assert models == ["llama3", "qwen2.5"]       # tags sorted
    assert any("/api/tags" in s for s in stages)  # fallback stage announced
    assert len(stages) == 3                       # auto_start + query + fallback


# --- Unsloth / Unsloth Studio auto-start (2026-12-21): detection, launch, fallback -----------
# Hermetic: no real `unsloth` binary, no network, no Popen — the probe opener and
# subprocess.Popen are stubbed, mirroring the Ollama/LM Studio auto-start contract.

class _DeadOpener:
    """Opener stub where every probe fails instantly (nothing listens)."""

    def open(self, url, timeout=None):
        raise OSError("connection refused")


def test_find_unsloth_binary_path_then_default_locations(tmp_path, monkeypatch):
    """PATH hit wins; then ~/.unsloth/bin, Studio venv, ~/.local/bin; None when absent."""
    from core import runner

    # 1) `unsloth` on PATH short-circuits the filesystem search.
    monkeypatch.setattr(runner.shutil, "which", lambda name: "/fake/bin/unsloth" if name == "unsloth" else None)
    assert runner._find_unsloth_binary(home=tmp_path) == "/fake/bin/unsloth"

    # 2) Nothing on PATH + nothing on disk -> None.
    monkeypatch.setattr(runner.shutil, "which", lambda name: None)
    assert runner._find_unsloth_binary(home=tmp_path) is None

    # 3) Default install location (~/.unsloth/bin) is detected.
    exe = "unsloth.exe" if runner._IS_WINDOWS else "unsloth"
    bin_dir = tmp_path / ".unsloth" / "bin"
    bin_dir.mkdir(parents=True)
    fake_cli = bin_dir / exe
    fake_cli.write_text("")
    assert runner._find_unsloth_binary(home=tmp_path) == str(fake_cli)

    # 4) Studio venv layout (~/.unsloth/studio/.venv/{Scripts,bin}/unsloth) is detected too.
    tmp_path2 = tmp_path / "home2"
    venv_sub = "Scripts" if runner._IS_WINDOWS else "bin"
    venv_bin = tmp_path2 / ".unsloth" / "studio" / ".venv" / venv_sub
    venv_bin.mkdir(parents=True)
    fake_venv_cli = venv_bin / exe
    fake_venv_cli.write_text("")
    assert runner._find_unsloth_binary(home=tmp_path2) == str(fake_venv_cli)


def test_find_unsloth_llama_server_bundled_layout(tmp_path):
    """The bundled llama.cpp server (~/.unsloth/llama.cpp/build/bin) is found; absent -> None."""
    from core import runner

    assert runner._find_unsloth_llama_server(home=tmp_path) is None
    name = "llama-server.exe" if runner._IS_WINDOWS else "llama-server"
    srv = tmp_path / ".unsloth" / "llama.cpp" / "build" / "bin" / name
    srv.parent.mkdir(parents=True)
    srv.write_text("")
    assert runner._find_unsloth_llama_server(home=tmp_path) == str(srv)


def test_ensure_local_api_server_unsloth_guidance_when_no_launcher(tmp_path, monkeypatch):
    """No CLI + no llama-server + dead Studio port -> actionable guidance + keyless-API
    activation guide (TR), nothing launched. Default URL = http://127.0.0.1:8888/v1
    (IPv4 loopback — 2026-12-21 task: Studio's official Windows bind)."""
    from core import runner

    monkeypatch.delenv("UNSLOTH_DESKTOP_PORT", raising=False)
    monkeypatch.setattr(runner, "_NO_PROXY_OPENER", _DeadOpener())
    monkeypatch.setattr(runner, "_find_unsloth_binary", lambda home=None: None)
    monkeypatch.setattr(runner, "_find_unsloth_llama_server", lambda home=None: None)
    spawned: list = []
    monkeypatch.setattr(runner.subprocess, "Popen", lambda *a, **kw: spawned.append(a))

    ok, msg = runner.ensure_local_api_server("http://127.0.0.1:8888/v1", wait_sec=0.2, lang="tr")
    assert ok is False
    assert "not running at" in msg
    assert "auto-start command" in msg and "Sidebar → API Server Settings" in msg
    # 2026-12-21 UX task: the failure carries the localized step-by-step guide
    # (Studio blocks unauthenticated calls until Keyless API access is ON).
    assert "Unsloth Studio sunucusuna bağlanılamadı (http://127.0.0.1:8888/v1)" in msg
    assert "Keyless API access" in msg and "Remote & LAN" in msg
    assert "List models" in msg
    assert spawned == []  # guidance-only: no process is launched


def test_ensure_local_api_server_unsloth_reports_bundled_llama_server(tmp_path, monkeypatch):
    """llama-server detected but not launchable (needs -m model) -> message names the binary."""
    from core import runner

    monkeypatch.delenv("UNSLOTH_DESKTOP_PORT", raising=False)
    monkeypatch.setattr(runner, "_NO_PROXY_OPENER", _DeadOpener())
    monkeypatch.setattr(runner, "_find_unsloth_binary", lambda home=None: None)
    fake_srv = str(tmp_path / "llama-server.exe")
    monkeypatch.setattr(runner, "_find_unsloth_llama_server", lambda home=None: fake_srv)
    spawned: list = []
    monkeypatch.setattr(runner.subprocess, "Popen", lambda *a, **kw: spawned.append(a))

    ok, msg = runner.ensure_local_api_server("http://127.0.0.1:8888/v1", wait_sec=0.2)
    assert ok is False
    assert fake_srv in msg and "llama.cpp" in msg
    assert "Keyless API access" in msg  # localized guide rides along (default lang=tr)
    assert spawned == []


def test_ensure_local_api_server_unsloth_launches_detected_cli(monkeypatch):
    """`unsloth` CLI found -> `unsloth studio` is spawned and the server is awaited."""
    from core import runner

    monkeypatch.delenv("UNSLOTH_DESKTOP_PORT", raising=False)
    fake_cli = str(Path.home() / ".unsloth" / "bin" / ("unsloth.exe" if runner._IS_WINDOWS else "unsloth"))
    monkeypatch.setattr(runner, "_find_unsloth_binary", lambda home=None: fake_cli)

    state = {"up": False}

    class _Opener:
        def open(self, url, timeout=None):
            if state["up"]:  # the spawned CLI brought the configured endpoint up
                return contextlib.nullcontext(types.SimpleNamespace(status=200))
            raise OSError("connection refused")

    spawned: list = []

    def _fake_popen(cmd, **kw):
        state["up"] = True
        spawned.append((cmd, kw))

    monkeypatch.setattr(runner, "_NO_PROXY_OPENER", _Opener())
    monkeypatch.setattr(runner.subprocess, "Popen", _fake_popen)

    # New default URL (IPv4 loopback http://127.0.0.1:8888/v1) — the detected CLI is spawned.
    ok, msg = runner.ensure_local_api_server("http://127.0.0.1:8888/v1", wait_sec=2.0)
    assert ok is True and "started automatically" in msg
    assert len(spawned) == 1
    cmd, kw = spawned[0]
    assert cmd == [fake_cli, "studio"]  # detected CLI + Studio subcommand
    assert kw.get("shell", False) is False


def test_ensure_local_api_server_unsloth_ipv4_loopback_retry(monkeypatch):
    """Windows root cause at the liveness-probe level: the configured
    http://localhost:8888/v1 is ::1-refused while Studio binds the IPv4
    loopback 127.0.0.1 -> _is_alive retries the IPv4 form, reports Connected
    and launches nothing (2026-12-21 task)."""
    from core import runner

    monkeypatch.delenv("UNSLOTH_DESKTOP_PORT", raising=False)

    class _Opener:
        def open(self, url, timeout=None):
            if url.startswith("http://127.0.0.1:8888/"):  # IPv4 loopback only
                return contextlib.nullcontext(types.SimpleNamespace(status=200))
            raise OSError("connection refused")  # localhost -> ::1 refused on Windows

    monkeypatch.setattr(runner, "_NO_PROXY_OPENER", _Opener())
    spawned: list = []
    monkeypatch.setattr(runner.subprocess, "Popen", lambda cmd, **kw: spawned.append(cmd))

    ok, msg = runner.ensure_local_api_server("http://localhost:8888/v1", wait_sec=0.2)
    assert ok is True and msg == "Connected"  # found via the IPv4 retry
    assert spawned == []  # nothing launched — the server was already up

    # The reverse direction works too: an IPv6-bound listener behind 127.0.0.1.
    class _OpenerRev:
        def open(self, url, timeout=None):
            if url.startswith("http://localhost:8888/"):
                return contextlib.nullcontext(types.SimpleNamespace(status=200))
            raise OSError("connection refused")

    monkeypatch.setattr(runner, "_NO_PROXY_OPENER", _OpenerRev())
    ok, msg = runner.ensure_local_api_server("http://127.0.0.1:8888/v1", wait_sec=0.2)
    assert ok is True and msg == "Connected"
    assert spawned == []


def test_ensure_local_api_server_unsloth_user_cmd_wins(monkeypatch):
    """A sidebar-configured auto-start command takes precedence over CLI detection."""
    from core import runner

    monkeypatch.delenv("UNSLOTH_DESKTOP_PORT", raising=False)

    def _boom(*a, **kw):  # detection must NOT run when the user command is set
        raise AssertionError("_find_unsloth_binary must not be consulted")

    monkeypatch.setattr(runner, "_find_unsloth_binary", _boom)

    state = {"up": False}

    class _Opener:
        def open(self, url, timeout=None):
            if state["up"]:
                return contextlib.nullcontext(types.SimpleNamespace(status=200))
            raise OSError("connection refused")

    spawned: list = []

    def _fake_popen(cmd, **kw):
        state["up"] = True
        spawned.append((cmd, kw))

    monkeypatch.setattr(runner, "_NO_PROXY_OPENER", _Opener())
    monkeypatch.setattr(runner.subprocess, "Popen", _fake_popen)

    ok, _msg = runner.ensure_local_api_server(
        "http://localhost:8000/v1", unsloth_start_cmd="unsloth studio --port 8000", wait_sec=1.0,
    )
    assert ok is True
    cmd, kw = spawned[0]
    assert cmd == "unsloth studio --port 8000" and kw.get("shell") is True


def test_ensure_local_api_server_unsloth_reports_live_studio_port(monkeypatch):
    """Configured :8000 (legacy `unsloth run` fallback) is dead but Studio serves on :8888
    -> the failure message points at the port the server actually came up on (caller must
    not query a dead URL) AND carries the localized keyless-API activation guide."""
    from core import runner

    monkeypatch.delenv("UNSLOTH_DESKTOP_PORT", raising=False)
    monkeypatch.setattr(runner, "_find_unsloth_binary", lambda home=None: None)
    monkeypatch.setattr(runner, "_find_unsloth_llama_server", lambda home=None: None)

    class _Opener:
        def open(self, url, timeout=None):
            if ":8888/" in url:  # Studio is live on its default port only
                return contextlib.nullcontext(types.SimpleNamespace(status=200))
            raise OSError("connection refused")

    spawned: list = []
    monkeypatch.setattr(runner, "_NO_PROXY_OPENER", _Opener())
    monkeypatch.setattr(runner.subprocess, "Popen", lambda cmd, **kw: spawned.append(cmd))

    ok, msg = runner.ensure_local_api_server("http://localhost:8000/v1", wait_sec=0.2, lang="en")
    assert ok is False  # the configured URL is still dead — the caller must not query it
    assert "8888" in msg and "Sidebar → API Server Settings" in msg
    # 2026-12-21 UX task: EN guide appended (lang forwarded from judge_lang).
    assert "Could not connect to Unsloth Studio (http://localhost:8000/v1)" in msg
    assert "Keyless API access" in msg and "Remote & LAN" in msg
    assert spawned == []  # no CLI on this machine -> guidance only


def test_probe_unsloth_studio_url_finds_live_port_and_honours_env(monkeypatch):
    """Studio port probe: 8888 first (401 counts as alive), IPv4 hosts probed first
    (Windows ::1 fix), the official 8888–8908 range + :8000 fallback are scanned,
    UNSLOTH_DESKTOP_PORT overrides (probed first), and exclude_url skips the
    already-configured endpoint."""
    from core import runner

    monkeypatch.delenv("UNSLOTH_DESKTOP_PORT", raising=False)

    class _Opener8888:
        def open(self, url, timeout=None):
            if url == "http://localhost:8888/v1/models":
                return contextlib.nullcontext(types.SimpleNamespace(status=401))  # auth-gated = alive
            raise OSError("connection refused")

    monkeypatch.setattr(runner, "_NO_PROXY_OPENER", _Opener8888())
    assert runner._probe_unsloth_studio_url(exclude_url="http://localhost:8000/v1") == "http://localhost:8888/v1"
    assert runner._probe_unsloth_studio_url(exclude_url="http://localhost:8888/v1") is None  # excluded

    # Official auto-scan range: a busy port shifting Studio to 8893 is found (IPv4 host).
    class _Opener8893:
        def open(self, url, timeout=None):
            if url == "http://127.0.0.1:8893/v1/models":
                return contextlib.nullcontext(types.SimpleNamespace(status=200))
            raise OSError("connection refused")

    monkeypatch.setattr(runner, "_NO_PROXY_OPENER", _Opener8893())
    assert runner._probe_unsloth_studio_url(exclude_url="http://127.0.0.1:8888/v1") == "http://127.0.0.1:8893/v1"

    # Last-resort :8000 (`unsloth run`) fallback is scanned after the whole range.
    class _Opener8000:
        def open(self, url, timeout=None):
            if url == "http://127.0.0.1:8000/v1/models":
                return contextlib.nullcontext(types.SimpleNamespace(status=200))
            raise OSError("connection refused")

    monkeypatch.setattr(runner, "_NO_PROXY_OPENER", _Opener8000())
    assert runner._probe_unsloth_studio_url(exclude_url="http://127.0.0.1:8888/v1") == "http://127.0.0.1:8000/v1"

    # UNSLOTH_DESKTOP_PORT moves the probe to the configured port (busy-port setups),
    # and IPv4 127.0.0.1 is probed BEFORE localhost (Windows ::1 refusal fix).
    monkeypatch.setenv("UNSLOTH_DESKTOP_PORT", "9000")

    class _Opener9000:
        def open(self, url, timeout=None):
            if ":9000/" in url:
                return contextlib.nullcontext(types.SimpleNamespace(status=200))
            raise OSError("connection refused")

    monkeypatch.setattr(runner, "_NO_PROXY_OPENER", _Opener9000())
    assert runner._probe_unsloth_studio_url() == "http://127.0.0.1:9000/v1"


def test_unsloth_studio_port_candidates_official_range(monkeypatch):
    """Port candidates: contiguous official 8888–8908 range, UNSLOTH_DESKTOP_PORT
    first when set, :8000 (`unsloth run`) fallback last, no duplicates."""
    from core import runner

    monkeypatch.delenv("UNSLOTH_DESKTOP_PORT", raising=False)
    ports = runner._unsloth_studio_port_candidates()
    assert ports[:21] == list(range(8888, 8909))  # official range, inclusive
    assert ports[-1] == 8000                      # `unsloth run` fallback last
    assert len(ports) == 22 and len(set(ports)) == 22

    monkeypatch.setenv("UNSLOTH_DESKTOP_PORT", "9000")
    ports = runner._unsloth_studio_port_candidates()
    assert ports[0] == 9000                       # env override probes first
    assert ports[1:22] == list(range(8888, 8909))
    assert ports[-1] == 8000 and len(ports) == 23


def test_unsloth_endpoint_candidates_ipv4_first_and_range(monkeypatch):
    """Candidate order for the loopback resolver: IPv4-swapped configured URL FIRST
    (Windows ::1 fix), then the 8888–8908 range + :8000 on 127.0.0.1, configured
    URL last. The loopback gate only fires for Unsloth-family local URLs."""
    from core import runner

    monkeypatch.delenv("UNSLOTH_DESKTOP_PORT", raising=False)
    cands = runner._unsloth_endpoint_candidates("http://localhost:8888/v1")
    assert cands[0] == "http://127.0.0.1:8888/v1"   # IPv4 swap first (::1 refusal fix)
    assert "http://127.0.0.1:8889/v1" in cands      # official range scanned
    assert "http://127.0.0.1:8908/v1" in cands
    assert "http://127.0.0.1:8000/v1" in cands      # `unsloth run` fallback
    assert cands[-1] == "http://localhost:8888/v1"  # configured URL = last resort
    assert len(cands) == 23

    # Already-IPv4 URL: no duplicates, itself stays the first candidate.
    cands2 = runner._unsloth_endpoint_candidates("http://127.0.0.1:8888/v1")
    assert cands2[0] == "http://127.0.0.1:8888/v1"
    assert cands2.count("http://127.0.0.1:8888/v1") == 1
    assert len(cands2) == 22  # itself + 8889–8908 (20) + 8000

    # Loopback gate: only Unsloth-family local URLs trigger the resolver.
    assert runner._is_unsloth_loopback_url("http://localhost:8888/v1")
    assert runner._is_unsloth_loopback_url("http://127.0.0.1:8888/v1")
    assert runner._is_unsloth_loopback_url("http://localhost:8000/v1")  # legacy
    assert not runner._is_unsloth_loopback_url("http://10.0.0.5:8888/v1")    # LAN host
    assert not runner._is_unsloth_loopback_url("http://localhost:11434/v1")  # Ollama
    assert not runner._is_unsloth_loopback_url("https://api.openai.com/v1")


def test_fetch_openai_models_unsloth_forwards_cmd_and_studio_port_suffix(monkeypatch):
    """unsloth_start_cmd + lang are forwarded to the auto-start hook; the new IPv4
    default :8888 gets the /v1 suffix; the loopback resolver stays hermetic."""
    from core import runner

    seen: dict = {}

    def _fake_ensure(url, unsloth_start_cmd="", lang="tr", stop_check=None):
        seen["url"] = url
        seen["cmd"] = unsloth_start_cmd
        seen["lang"] = lang
        return (True, "server ready")

    class _FakeModels:
        def list(self):
            return types.SimpleNamespace(data=[types.SimpleNamespace(id="gemma-4-26b")])

    class _FakeClient:
        def __init__(self, **kw):
            seen["base_url"] = kw.get("base_url")
            self.models = _FakeModels()

    monkeypatch.setattr(runner, "_NO_PROXY_OPENER", _DeadOpener())  # hermetic resolution
    monkeypatch.setattr(runner, "ensure_local_api_server", _fake_ensure)
    monkeypatch.setattr(runner, "OpenAI", _FakeClient)

    models = runner.fetch_openai_models(
        "http://127.0.0.1:8888", unsloth_start_cmd="unsloth studio", lang="en"
    )
    assert models == ["gemma-4-26b"]
    assert seen["cmd"] == "unsloth studio"                      # forwarded to auto-start
    assert seen["url"] == "http://127.0.0.1:8888/v1"            # IPv4 default -> /v1 appended
    assert seen["base_url"] == "http://127.0.0.1:8888/v1"       # and used for the query
    assert seen["lang"] == "en"                                 # judge_lang forwarded


# --- Unsloth Studio keyless-API activation guide (2026-12-21 UX task) -----------------------
# Studio blocks unauthenticated local API calls until **Keyless API access → Chat and
# inference** is enabled in-app; every Unsloth-family 401/403 / connection failure must
# surface the localized step-by-step guide (sidebar judge_lang) instead of a bare error.

def test_unsloth_studio_setup_text_exact_templates():
    """The localized activation guide matches the 2026-12-21 spec exactly (TR + EN)."""
    from core import runner

    tr = runner.unsloth_studio_setup_text("http://127.0.0.1:8888/v1", lang="tr")
    assert tr == (
        "❌ Unsloth Studio sunucusuna bağlanılamadı (http://127.0.0.1:8888/v1). Yerel API erişimini açmak için Unsloth Studio içinde şu adımları izleyin:\n"
        "1. Sol menüden **Ayarlar → Uzak ve LAN (Remote & LAN)** bölümüne girin.\n"
        "2. **Keyless API access** altında **Chat and inference** seçeneğini **Açık (ON)** yapın (isteğe bağlı olarak üstteki **Start automatically** ayarını da açabilirsiniz).\n"
        "3. Ardından burada tekrar **List models** butonuna basın."
    )
    en = runner.unsloth_studio_setup_text("http://127.0.0.1:8888/v1", lang="en")
    assert en == (
        "❌ Could not connect to Unsloth Studio (http://127.0.0.1:8888/v1). To enable local API access inside Unsloth Studio:\n"
        "1. Open **Settings → Remote & LAN** in Unsloth Studio's left sidebar.\n"
        "2. Under **Keyless API access**, turn **Chat and inference** **ON** (optionally enable **Start automatically** at the top).\n"
        "3. Return here and click **List models** again."
    )
    # Language resolution: TR prefix match, EN fallback, "?" for an empty URL.
    assert runner.unsloth_studio_setup_text("http://127.0.0.1:8888/v1", lang="TR") == tr
    assert runner.unsloth_studio_setup_text("http://127.0.0.1:8888/v1", lang="tr-TR") == tr
    assert runner.unsloth_studio_setup_text("http://127.0.0.1:8888/v1", lang="en-US") == en
    assert runner.unsloth_studio_setup_text("", lang="tr").startswith(
        "❌ Unsloth Studio sunucusuna bağlanılamadı (?)."
    )
    # Family detection shared with ensure_local_api_server / the Arena probe copy.
    assert runner.is_unsloth_family_url("http://127.0.0.1:8888/v1")  # new IPv4 default
    assert runner.is_unsloth_family_url("http://localhost:8888/v1")  # legacy localhost form
    assert runner.is_unsloth_family_url("http://localhost:8000/v1")  # legacy `unsloth run`
    assert runner.is_unsloth_family_url("http://box:9000/unsloth/v1")
    assert not runner.is_unsloth_family_url("http://localhost:11434/v1")  # Ollama
    assert not runner.is_unsloth_family_url("http://localhost:1234/v1")  # LM Studio
    assert not runner.is_unsloth_family_url("https://api.openai.com/v1")


def test_unsloth_studio_setup_text_auth_rejected_templates():
    """The 401/403 variant matches the 2026-12-21 .env-key spec exactly (TR + EN).

    Auth-rejected copy says the server IS running at the URL but rejected the
    credentials, and offers BOTH fixes (.env UNSLOTH_API_KEY or in-app Keyless
    API access) — and never claims the port is dead ('bağlanılamadı' /
    'Could not connect' belong to the connection-refused guide only).
    """
    from core import runner

    url = "http://127.0.0.1:8888/v1"
    tr = runner.unsloth_studio_setup_text(url, lang="tr", auth_rejected=True)
    assert tr == (
        "❌ Unsloth Studio (http://127.0.0.1:8888/v1) çalışıyor ancak kimlik doğrulamayı reddetti (HTTP 401/403) — "
        "sunucu ayakta; yerel API erişimi bir anahtar istiyor. Şunlardan birini yapın:\n"
        "1. Proje kökündeki `.env` dosyasına gerçek anahtarınızı yazın: `UNSLOTH_API_KEY=...` (ardından uygulamayı yeniden başlatın), veya\n"
        "2. Unsloth Studio'da Sol Menü → **Ayarlar → Uzak ve LAN (Remote & LAN)** → **Keyless API access** altında **Chat and inference** seçeneğini **Açık (ON)** yapın.\n"
        "3. Ardından burada tekrar **List models** butonuna basın."
    )
    en = runner.unsloth_studio_setup_text(url, lang="en", auth_rejected=True)
    assert en == (
        "❌ Unsloth Studio (http://127.0.0.1:8888/v1) is running but rejected authentication (HTTP 401/403) — "
        "the server is reachable; local API access just requires a key. Do one of the following:\n"
        "1. Put your real key in the project's `.env` file: `UNSLOTH_API_KEY=...` (then restart the app), or\n"
        "2. In Unsloth Studio open Sidebar → **Settings → Remote & LAN** and under **Keyless API access** turn **Chat and inference** **ON**.\n"
        "3. Return here and click **List models** again."
    )
    # Distinct from the connection-refused guide (default auth_rejected=False).
    conn_tr = runner.unsloth_studio_setup_text(url, lang="tr")
    conn_en = runner.unsloth_studio_setup_text(url, lang="en")
    assert tr != conn_tr and en != conn_en
    assert "bağlanılamadı" not in tr and "Could not connect" not in en
    assert "bağlanılamadı" in conn_tr and "Could not connect" in conn_en
    # Both fixes are mentioned in every auth-rejected variant.
    for text in (tr, en):
        assert "UNSLOTH_API_KEY" in text and ".env" in text
        assert "Keyless API access" in text and "Chat and inference" in text
    # Language resolution matches the connection guide's contract (TR prefix, EN fallback, "?").
    assert runner.unsloth_studio_setup_text(url, lang="TR", auth_rejected=True) == tr
    assert runner.unsloth_studio_setup_text(url, lang="en-US", auth_rejected=True) == en
    assert runner.unsloth_studio_setup_text("", lang="tr", auth_rejected=True).startswith(
        "❌ Unsloth Studio (?) çalışıyor ancak"
    )


def test_fetch_openai_models_unsloth_auth_failure_shows_auth_rejected_guidance(monkeypatch):
    """Studio 401/403 -> the server IS reachable: auth-rejected guidance (2026-12-21
    .env-key task), NOT the dead-port 'could not connect' copy. The raised error is
    UnslothAuthRejectedError (a RuntimeError subclass) carrying the status code."""
    from core import runner

    class _BoomModels:
        def __init__(self, status):
            self.status = status

        def list(self):
            raise _StubAPIError(self.status, "unauthorized")  # .status_code = 401/403

    def _boom_client(status):
        class _Client:
            def __init__(self, **kw):
                self.models = _BoomModels(status)
        return _Client

    monkeypatch.setattr(runner, "_NO_PROXY_OPENER", _DeadOpener())  # hermetic resolution
    monkeypatch.setattr(runner, "ensure_local_api_server",
                        lambda url, unsloth_start_cmd="", lang="tr", stop_check=None: (True, "Connected"))

    # 401 -> TR auth-rejected guidance by default (judge_lang default = tr)
    monkeypatch.setattr(runner, "OpenAI", _boom_client(401))
    with pytest.raises(runner.UnslothAuthRejectedError) as ei:
        runner.fetch_openai_models("http://127.0.0.1:8888/v1")
    msg = str(ei.value)
    assert (
        "Unsloth Studio (http://127.0.0.1:8888/v1) çalışıyor ancak "
        "kimlik doğrulamayı reddetti (HTTP 401/403)" in msg
    )
    assert ".env" in msg and "UNSLOTH_API_KEY" in msg                     # .env fix path
    assert "Keyless API access" in msg and "Chat and inference" in msg    # in-app fix path
    assert "List models" in msg
    assert "bağlanılamadı" not in msg                                      # NOT the dead-port copy
    assert "Could not fetch models" not in msg  # bare probe error is replaced
    assert ei.value.status_code == 401
    assert ei.value.base_url == "http://127.0.0.1:8888/v1"
    assert isinstance(ei.value, RuntimeError)  # backward compatible with every except clause

    # 403 + EN sidebar language -> EN auth-rejected guidance
    monkeypatch.setattr(runner, "OpenAI", _boom_client(403))
    with pytest.raises(runner.UnslothAuthRejectedError) as ei:
        runner.fetch_openai_models("http://127.0.0.1:8888/v1", lang="en")
    msg = str(ei.value)
    assert "is running but rejected authentication (HTTP 401/403)" in msg
    assert "UNSLOTH_API_KEY" in msg and ".env" in msg
    assert "Settings → Remote & LAN" in msg
    assert "Could not connect" not in msg  # dead-port copy must NOT leak into 401/403
    assert ei.value.status_code == 403


# --- .env API-key resolution for local endpoints (2026-12-21 .env-key task) ----------------------
# resolve_local_api_key is the single source: explicit sidebar key -> family env var
# (UNSLOTH_API_KEY/UNSLOTH_TOKEN, OLLAMA_API_KEY, LM_STUDIO_API_KEY — loaded from .env by
# app.py's load_dotenv) -> "not-needed". The OpenAI cloud key is NEVER sent to a local server.

def test_resolve_local_api_key_reads_env_for_local_families(monkeypatch):
    """Precedence chain + family detection (label AND URL) for all three local families."""
    from core import runner

    for var in ("UNSLOTH_API_KEY", "UNSLOTH_TOKEN", "OLLAMA_API_KEY", "LM_STUDIO_API_KEY"):
        monkeypatch.delenv(var, raising=False)

    unsloth_url = "http://127.0.0.1:8888/v1"
    # Unsloth family: UNSLOTH_API_KEY wins ...
    monkeypatch.setenv("UNSLOTH_API_KEY", "sk-unsloth-env")
    assert runner.resolve_local_api_key(unsloth_url) == "sk-unsloth-env"
    # ... then UNSLOTH_TOKEN when the primary is unset ...
    monkeypatch.delenv("UNSLOTH_API_KEY")
    monkeypatch.setenv("UNSLOTH_TOKEN", "unsloth-tok")
    assert runner.resolve_local_api_key(unsloth_url) == "unsloth-tok"
    # ... then "not-needed" — and NEVER the OpenAI cloud key for a local server.
    monkeypatch.delenv("UNSLOTH_TOKEN")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-proj-should-not-leak")
    assert runner.resolve_local_api_key(unsloth_url) == "not-needed"

    # Label-based detection: the picker preset "Unsloth / vLLM" on a non-signature URL.
    assert runner.resolve_local_api_key("http://10.0.0.5:9999/v1", server_label="Unsloth / vLLM") == "not-needed"
    monkeypatch.setenv("UNSLOTH_API_KEY", "sk-unsloth-env")
    assert runner.resolve_local_api_key(
        "http://10.0.0.5:9999/v1", server_label="Unsloth / vLLM"
    ) == "sk-unsloth-env"
    # Explicit sidebar key always wins (and is stripped).
    assert runner.resolve_local_api_key(
        unsloth_url, server_label="Ollama", explicit="  sk-user  "
    ) == "sk-user"

    # Ollama family.
    monkeypatch.delenv("UNSLOTH_API_KEY")
    assert runner.resolve_local_api_key("http://localhost:11434/v1") == "not-needed"
    monkeypatch.setenv("OLLAMA_API_KEY", "oll-tok")
    assert runner.resolve_local_api_key("http://localhost:11434/v1") == "oll-tok"
    # LM Studio family (label + URL).
    assert runner.resolve_local_api_key("http://localhost:1234/v1", server_label="LM Studio (Local)") == "not-needed"
    monkeypatch.setenv("LM_STUDIO_API_KEY", "lms-tok")
    assert runner.resolve_local_api_key("http://localhost:1234/v1", server_label="LM Studio (Local)") == "lms-tok"

    # Cloud / family-less endpoints -> the caller's default (no family match).
    assert runner.local_api_key_family("https://api.openai.com/v1") == ""
    assert runner.local_api_key_family("", server_label="Custom URL") == ""
    assert runner.resolve_local_api_key("https://api.openai.com/v1") == "not-needed"
    # Family detection basics.
    assert runner.local_api_key_family(unsloth_url) == "unsloth"
    assert runner.local_api_key_family("http://localhost:8000/v1") == "unsloth"   # legacy `unsloth run`
    assert runner.local_api_key_family("http://box:9000/vllm/v1") == "unsloth"
    assert runner.local_api_key_family("http://localhost:11434/v1") == "ollama"
    assert runner.local_api_key_family("http://localhost:1234/v1") == "lmstudio"


def test_fetch_openai_models_forwards_env_unsloth_key(monkeypatch):
    """Empty explicit key + UNSLOTH_API_KEY in .env -> the family key reaches the client
    (the OPENAI_API_KEY fallback is skipped for local families); unset -> 'not-needed'."""
    from core import runner

    seen: dict = {}

    class _FakeModels:
        def list(self):
            return types.SimpleNamespace(data=[types.SimpleNamespace(id="gemma-4-26b")])

    class _FakeClient:
        def __init__(self, **kw):
            seen["api_key"] = kw.get("api_key")
            seen["base_url"] = kw.get("base_url")
            self.models = _FakeModels()

    monkeypatch.setattr(runner, "_NO_PROXY_OPENER", _DeadOpener())  # hermetic resolution
    monkeypatch.setattr(runner, "OpenAI", _FakeClient)
    for var in ("UNSLOTH_API_KEY", "UNSLOTH_TOKEN"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-proj-should-not-leak")

    models = runner.fetch_openai_models("http://127.0.0.1:8888/v1", api_key="", auto_start=False)
    assert models == ["gemma-4-26b"]
    assert seen["api_key"] == "not-needed"  # nothing in .env -> sentinel, never the cloud key

    monkeypatch.setenv("UNSLOTH_API_KEY", "sk-unsloth-env")
    runner.fetch_openai_models("http://127.0.0.1:8888/v1", api_key="", auto_start=False)
    assert seen["api_key"] == "sk-unsloth-env"  # .env key forwarded to the client

    runner.fetch_openai_models("http://127.0.0.1:8888/v1", api_key="sk-explicit", auto_start=False)
    assert seen["api_key"] == "sk-explicit"  # explicit caller key still wins


def test_fetch_openai_models_unsloth_connection_failure_shows_keyless_guide(monkeypatch):
    """Dead Studio port (connection refused) -> guide; non-Unsloth errors stay generic."""
    from core import runner

    class _BoomModels:
        def __init__(self, exc):
            self.exc = exc

        def list(self):
            raise self.exc

    monkeypatch.setattr(runner, "_NO_PROXY_OPENER", _DeadOpener())  # hermetic resolution
    monkeypatch.setattr(runner, "OpenAI",
                        lambda **kw: types.SimpleNamespace(models=_BoomModels(RuntimeError("connection refused"))))

    # Unsloth family + connection failure -> EN guide (auto_start off: port is simply dead)
    with pytest.raises(RuntimeError) as ei:
        runner.fetch_openai_models("http://127.0.0.1:8888/v1", auto_start=False, lang="en")
    msg = str(ei.value)
    assert "Could not connect to Unsloth Studio (http://127.0.0.1:8888/v1)" in msg
    assert "1. Open **Settings → Remote & LAN**" in msg

    # Non-Unsloth endpoint -> generic probe error (guide must NOT leak into other families)
    monkeypatch.setattr(runner, "OpenAI",
                        lambda **kw: types.SimpleNamespace(models=_BoomModels(RuntimeError("boom 500"))))
    with pytest.raises(RuntimeError) as ei:
        runner.fetch_openai_models("http://localhost:1234/v1", auto_start=False)
    assert "Could not fetch models from 'http://localhost:1234/v1'" in str(ei.value)
    assert "Unsloth Studio" not in str(ei.value)


# --- Unsloth loopback auto-discovery (2026-12-21 IPv4 task) ---------------------------------
# Studio's official Windows curl snippet binds http://127.0.0.1:8888/v1 (IPv4) while
# `localhost` may resolve to ::1 and get refused; Desktop also shifts busy ports across
# its official 8888–8908 range. fetch_openai_models must resolve the live endpoint
# automatically instead of failing with a bare connection error.

def test_fetch_openai_models_unsloth_localhost_ipv4_swap(monkeypatch):
    """Configured http://localhost:8888/v1 is ::1-refused while Studio binds the
    IPv4 loopback 127.0.0.1:8888 -> fetch resolves the live endpoint BEFORE
    querying and uses it (no refusal, no false error, no auto-start)."""
    from core import runner

    seen: dict = {}

    class _Opener:
        def open(self, url, timeout=None):
            if url == "http://127.0.0.1:8888/v1/models":  # IPv4 loopback only
                return contextlib.nullcontext(types.SimpleNamespace(status=200))
            raise OSError("connection refused")  # localhost -> ::1 on Windows

    class _FakeModels:
        def list(self):
            return types.SimpleNamespace(data=[types.SimpleNamespace(id="gemma-4-26b")])

    class _FakeClient:
        def __init__(self, **kw):
            seen["base_url"] = kw.get("base_url")
            self.models = _FakeModels()

    monkeypatch.setattr(runner, "_NO_PROXY_OPENER", _Opener())
    monkeypatch.setattr(runner, "OpenAI", _FakeClient)

    stages: list[str] = []
    models = runner.fetch_openai_models("http://localhost:8888/v1", progress_cb=stages.append)
    assert models == ["gemma-4-26b"]
    assert seen["base_url"] == "http://127.0.0.1:8888/v1"  # IPv4 swap used for the query
    assert any("127.0.0.1:8888" in s for s in stages)      # resolution stage announced


def test_fetch_openai_models_unsloth_port_range_scan(monkeypatch):
    """Studio shifted to a busy port (8893 — inside the official 8888–8908 range)
    while the configured :8888 is dead -> fetch auto-finds the live /v1/models
    endpoint and queries it."""
    from core import runner

    seen: dict = {}

    class _Opener:
        def open(self, url, timeout=None):
            if url == "http://127.0.0.1:8893/v1/models":  # busy-port shift target
                return contextlib.nullcontext(types.SimpleNamespace(status=200))
            raise OSError("connection refused")

    class _FakeModels:
        def list(self):
            return types.SimpleNamespace(data=[types.SimpleNamespace(id="qwen3-coder")])

    class _FakeClient:
        def __init__(self, **kw):
            seen["base_url"] = kw.get("base_url")
            self.models = _FakeModels()

    monkeypatch.delenv("UNSLOTH_DESKTOP_PORT", raising=False)
    monkeypatch.setattr(runner, "_NO_PROXY_OPENER", _Opener())
    monkeypatch.setattr(runner, "OpenAI", _FakeClient)

    stages: list[str] = []
    models = runner.fetch_openai_models("http://127.0.0.1:8888/v1", progress_cb=stages.append)
    assert models == ["qwen3-coder"]
    assert seen["base_url"] == "http://127.0.0.1:8893/v1"  # scanned range found the live port
    assert any("8893" in s for s in stages)


def test_fetch_openai_models_unsloth_ipv4_retry_after_auto_start(monkeypatch):
    """Server came up on the IPv4 loopback DURING auto-start while the configured
    `localhost` form stays ::1-refused at query time -> the one-shot host-swapped
    retry in the failure path saves the query (2026-12-21 task)."""
    from core import runner

    state = {"up": False}

    class _Opener:
        """Liveness probes: localhost refused; the IPv4 loopback only comes up
        after the auto-start CLI has been spawned."""
        def open(self, url, timeout=None):
            if state["up"] and url.startswith("http://127.0.0.1:8888/"):
                return contextlib.nullcontext(types.SimpleNamespace(status=200))
            raise OSError("connection refused")

    class _FakeModels:
        def __init__(self, host):
            self.host = host

        def list(self):
            if self.host != "127.0.0.1":
                raise OSError("connection refused")  # ::1 still refused on the query path
            return types.SimpleNamespace(data=[types.SimpleNamespace(id="studio-model")])

    class _FakeClient:
        def __init__(self, **kw):
            base = str(kw.get("base_url", ""))
            self.models = _FakeModels("127.0.0.1" if "127.0.0.1" in base else "localhost")

    def _fake_popen(cmd, **kw):
        state["up"] = True  # `unsloth studio` spawned -> IPv4 loopback comes up

    monkeypatch.setattr(
        runner, "_find_unsloth_binary",
        lambda home=None: str(
            Path.home() / ".unsloth" / "bin" / ("unsloth.exe" if runner._IS_WINDOWS else "unsloth")
        ),
    )
    monkeypatch.setattr(runner, "_NO_PROXY_OPENER", _Opener())
    monkeypatch.setattr(runner, "OpenAI", _FakeClient)
    monkeypatch.setattr(runner.subprocess, "Popen", _fake_popen)

    models = runner.fetch_openai_models("http://localhost:8888/v1")
    assert models == ["studio-model"]  # saved by the IPv4 host-swapped retry
    assert state["up"] is True         # auto-start spawned the CLI along the way


# --- Cooperative stop via stop_check (2026-12-21 cancel task) ----------------------------------
# The "⏹️ İptal Et / ⏹️ Cancel" button next to "🔎 List models": the UI passes
# stop_check=make_stop_check(stop_event) into fetch_openai_models /
# ensure_local_api_server. A triggered stop must abort the probe IMMEDIATELY
# with RunStopped — between 8888–8908 port-scan iterations, before HTTP
# requests and during the auto-start wait (purging the half-started orphan).
# All hermetic: no network, no subprocesses, no real CLIs.


def test_fetch_openai_models_stop_check_aborts_mid_port_scan(monkeypatch):
    """stop_check fires between port-scan iterations -> RunStopped immediately, no query."""
    from core import runner

    probed: list[str] = []
    stop_flag = {"stop": False}

    def fake_probe_alive(url, timeout=0.6):
        probed.append(url)
        if len(probed) >= 3:      # user hits ⏹️ after the 3rd candidate
            stop_flag["stop"] = True
        return False              # nothing live -> the scan would continue

    monkeypatch.setattr(runner, "_unsloth_probe_alive", fake_probe_alive)

    queried: list[str] = []

    class _SpyClient:
        def __init__(self, **kw):
            queried.append(str(kw.get("base_url", "")))
            raise AssertionError("must not reach /v1/models after cancellation")

    monkeypatch.setattr(runner, "OpenAI", _SpyClient)

    with pytest.raises(runner.RunStopped):
        runner.fetch_openai_models(
            "http://localhost:8888/v1",
            auto_start=False,
            stop_check=lambda: stop_flag["stop"],
        )

    total = len(runner._unsloth_endpoint_candidates("http://localhost:8888/v1"))
    # Aborted IMMEDIATELY between iterations: 3 probes, NOT the full 8888–8908
    # scan (22 candidates), and the models query never ran.
    assert len(probed) == 3
    assert 0 < len(probed) < total
    assert not queried


def test_fetch_openai_models_stop_check_entry_aborts_before_http(monkeypatch):
    """stop_check already triggered -> RunStopped before ANY client/HTTP work."""
    from core import runner

    class _BoomClient:
        def __init__(self, **kw):
            raise AssertionError("must not construct the OpenAI client after cancellation")

    monkeypatch.setattr(runner, "OpenAI", _BoomClient)

    with pytest.raises(runner.RunStopped):
        runner.fetch_openai_models(
            "http://localhost:11434/v1",
            api_key="local",
            auto_start=False,
            stop_check=lambda: True,
        )


def test_fetch_openai_models_stop_during_query_raises_runstopped_not_error(monkeypatch):
    """Cancel landing while /v1/models is in flight -> RunStopped, never a confusing error.

    The 11434 URL would otherwise fall through to the Ollama /api/tags fallback
    and surface a misleading connection error for what is actually a cancel.
    """
    from core import runner

    stop_flag = {"stop": False}

    class _SlowModels:
        def list(self):
            stop_flag["stop"] = True   # user hits ⏹️ while the query is in flight
            raise OSError("connection reset")

    class _Client:
        def __init__(self, **kw):
            self.models = _SlowModels()

    monkeypatch.setattr(runner, "OpenAI", _Client)

    with pytest.raises(runner.RunStopped):
        runner.fetch_openai_models(
            "http://localhost:11434/v1",
            api_key="local",
            auto_start=False,
            stop_check=lambda: stop_flag["stop"],
        )


def test_ensure_local_api_server_stop_check_entry_aborts_before_spawn(monkeypatch):
    """stop_check already triggered -> RunStopped before subprocess.Popen."""
    from core import runner

    spawned: list = []
    monkeypatch.setattr(runner.subprocess, "Popen", lambda *a, **kw: spawned.append(1))

    with pytest.raises(runner.RunStopped):
        runner.ensure_local_api_server(
            "http://localhost:11434/v1", stop_check=lambda: True
        )
    assert not spawned


def test_ensure_local_api_server_stop_during_wait_purges_half_started_proc(monkeypatch):
    """Cancel during the auto-start wait -> RunStopped + the half-started child is terminated.

    2026-12-21 cancel task + convention #5 hygiene: the process ensure_local_api_server
    launched must not survive a user cancellation. Hermetic: dead liveness
    probe + fake Popen; the wait loop polls stop_check in short 0.1 s slices.
    """
    from core import runner

    class _DeadOpener:
        def open(self, url, timeout=None):
            raise OSError("connection refused")

    monkeypatch.setattr(runner, "_NO_PROXY_OPENER", _DeadOpener())

    class _FakeProc:
        def __init__(self):
            self.terminated = False

        def terminate(self):
            self.terminated = True

        def wait(self, timeout=None):
            return 0

        def poll(self):
            return None

    proc = _FakeProc()
    monkeypatch.setattr(runner.subprocess, "Popen", lambda *a, **kw: proc)
    # Ollama path: `ollama` on PATH -> `ollama serve` auto-start.
    monkeypatch.setattr(runner.shutil, "which", lambda name: "/fake/bin/ollama")

    calls = {"n": 0}

    def stop_check():
        calls["n"] += 1
        return calls["n"] > 2  # stop after the entry check + first wait-loop poll

    with pytest.raises(runner.RunStopped):
        runner.ensure_local_api_server(
            "http://localhost:11434/v1", wait_sec=5.0, stop_check=stop_check
        )
    assert proc.terminated  # half-started orphan purged on cancel


# --- Phase 1 cross-audit unit tests (2026-12-22) --------------------------------
# Coverage: _is_retryable_status matrix, _streamlit_has_pending_rerun public/
# private queue polling (Streamlit 1.68 rename), download size integrity
# (.part rejection + <dest>.size sidecars) for both download paths, and
# _start_verified_server BaseException cleanup + per-run log filenames.


def test_is_retryable_status_matrix():
    """408/429/5xx are retryable; other 4xx, 6xx and status-less errors are not."""
    from core import runner

    assert runner._is_retryable_status(_StubAPIError(408, "timeout"))
    assert runner._is_retryable_status(_StubAPIError(429, "slow down"))
    for code in (500, 502, 503, 504, 599):
        assert runner._is_retryable_status(_StubAPIError(code, "boom")), code
    for code in (400, 401, 403, 404, 422, 499):
        assert not runner._is_retryable_status(_StubAPIError(code, "nope")), code
    assert not runner._is_retryable_status(_StubAPIError(600, "weird"))
    assert not runner._is_retryable_status(RuntimeError("no status_code attr"))
    # bool is an int subclass — a stray status_code=True must not qualify.
    assert not runner._is_retryable_status(_StubAPIError(True, "weird"))


def _install_fake_scriptrunner(monkeypatch: pytest.MonkeyPatch, ctx) -> None:
    """Point ``streamlit.runtime.scriptrunner.get_script_run_ctx`` at a fake ctx."""
    mod = types.ModuleType("streamlit.runtime.scriptrunner")
    mod.get_script_run_ctx = lambda: ctx
    monkeypatch.setitem(sys.modules, "streamlit", types.ModuleType("streamlit"))
    monkeypatch.setitem(sys.modules, "streamlit.runtime", types.ModuleType("streamlit.runtime"))
    monkeypatch.setitem(sys.modules, "streamlit.runtime.scriptrunner", mod)


def test_streamlit_pending_rerun_reads_public_and_legacy_queues(monkeypatch):
    """Streamlit 1.68 renamed _script_requests -> script_requests; BOTH polled.

    Pre-fix, polling only the private attribute silently disabled Stop rerun
    detection on 1.68+ (the field the public API exposes is ``script_requests``).
    """
    from core import runner

    # Public field (1.68+): queued RERUN detected.
    _install_fake_scriptrunner(monkeypatch, types.SimpleNamespace(
        script_requests=types.SimpleNamespace(_state="ScriptRequestType.RERUN")))
    assert runner._streamlit_has_pending_rerun() is True

    # Legacy private field still honored (older Streamlit).
    _install_fake_scriptrunner(monkeypatch, types.SimpleNamespace(
        _script_requests=types.SimpleNamespace(_state="ScriptRequestsState.RERUN")))
    assert runner._streamlit_has_pending_rerun() is True

    # Not a rerun state -> False.
    _install_fake_scriptrunner(monkeypatch, types.SimpleNamespace(
        script_requests=types.SimpleNamespace(_state="ScriptRequestType.CONTINUE")))
    assert runner._streamlit_has_pending_rerun() is False

    # No ctx at all (outside a script run) -> False.
    _install_fake_scriptrunner(monkeypatch, None)
    assert runner._streamlit_has_pending_rerun() is False


def test_streamlit_pending_rerun_warns_once_when_queue_attr_missing(monkeypatch, caplog):
    """Neither queue attribute -> False + exactly ONE logger.warning per process."""
    from core import runner

    monkeypatch.setattr(runner, "_NO_SCRIPT_REQUESTS_WARNED", False)
    _install_fake_scriptrunner(monkeypatch, types.SimpleNamespace())  # no queue attrs

    with caplog.at_level(logging.WARNING, logger="core.runner"):
        assert runner._streamlit_has_pending_rerun() is False
        assert runner._streamlit_has_pending_rerun() is False
        assert runner._streamlit_has_pending_rerun() is False

    warns = [r for r in caplog.records
             if r.name == "core.runner" and "script_requests" in r.getMessage()]
    assert len(warns) == 1


class _FakeHTTPResponse:
    """Minimal context-managed HTTP response for urlopen monkeypatching."""

    def __init__(self, content_length: str, payload: bytes):
        self.headers = {"Content-Length": content_length}
        self._payload = payload

    def read(self, n=-1):
        if n is None or n < 0:
            data, self._payload = self._payload, b""
            return data
        data, self._payload = self._payload[:n], self._payload[n:]
        return data

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_ensure_hf_gguf_truncated_download_rejected(tmp_path, monkeypatch):
    """Content-Length promises 1000 bytes, 400 arrive -> RuntimeError, no artifact."""
    from core import runner

    calls = []

    def _fake_urlopen(req, timeout=None):
        calls.append(req)
        return _FakeHTTPResponse("1000", b"x" * 400)

    monkeypatch.setattr(runner.urllib.request, "urlopen", _fake_urlopen)

    with pytest.raises(RuntimeError, match="Truncated download"):
        runner.ensure_hf_gguf_downloaded("org/repo", "model.gguf", tmp_path)

    assert len(calls) == 1
    assert not (tmp_path / "model.gguf").exists()        # .part never promoted
    assert not list(tmp_path.glob("*.part"))             # .part deleted
    assert not (tmp_path / "model.gguf.size").exists()   # no sidecar for a failed download


def test_ensure_hf_gguf_sidecar_written_and_cache_hit_validation(tmp_path, monkeypatch):
    """Sidecar lifecycle: written post-promotion; matching = cache hit;
    mismatched = stale -> re-download."""
    from core import runner

    calls = []

    def _fake_urlopen(req, timeout=None):
        calls.append(req)
        return _FakeHTTPResponse("7", b"1234567")  # 7 bytes

    monkeypatch.setattr(runner.urllib.request, "urlopen", _fake_urlopen)

    # 1) Fresh download writes the sidecar with the verified byte count.
    dest = runner.ensure_hf_gguf_downloaded("org/repo", "model.gguf", tmp_path)
    assert dest.read_bytes() == b"1234567"
    assert (tmp_path / "model.gguf.size").read_text(encoding="utf-8") == "7"
    assert len(calls) == 1

    # 2) Matching sidecar + intact file -> cache hit, NO new request.
    seen_msgs: list[str] = []
    out = runner.ensure_hf_gguf_downloaded(
        "org/repo", "model.gguf", tmp_path,
        progress_cb=lambda msg, frac: seen_msgs.append(msg),
    )
    assert out == dest
    assert len(calls) == 1                       # no second download
    assert any("Using cached GGUF" in m for m in seen_msgs)

    # 3) Sidecar disagrees with the on-disk size -> stale -> re-download.
    (tmp_path / "model.gguf.size").write_text("999", encoding="utf-8")
    out = runner.ensure_hf_gguf_downloaded("org/repo", "model.gguf", tmp_path)
    assert len(calls) == 2
    assert (tmp_path / "model.gguf.size").read_text(encoding="utf-8") == "7"  # rewritten


def test_ensure_hf_model_cached_truncated_download_rejected(tmp_path, monkeypatch):
    """Manifest says 1000 bytes, 400 arrive -> RuntimeError; snapshot stays clean."""
    from core import runner
    import huggingface_hub
    import huggingface_hub.constants as hfc

    monkeypatch.setattr(hfc, "HF_HUB_CACHE", str(tmp_path / "hfhub"))

    def _no_local_snapshot(**kw):
        raise RuntimeError("not cached locally")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", _no_local_snapshot)

    class _FakeApi:
        def __init__(self, token=None):
            pass

        def model_info(self, repo_id, files_metadata=False):
            return types.SimpleNamespace(
                sha="deadbeef",
                siblings=[types.SimpleNamespace(rfilename="model.safetensors", size=1000)],
            )

    monkeypatch.setattr(runner, "HfApi", _FakeApi)

    calls = []

    def _fake_urlopen(req, timeout=None):
        calls.append(req)
        return _FakeHTTPResponse("1000", b"x" * 400)

    monkeypatch.setattr(runner.urllib.request, "urlopen", _fake_urlopen)

    with pytest.raises(RuntimeError, match="Truncated download"):
        runner._ensure_hf_model_cached("org/repo")

    assert len(calls) == 1
    snap = tmp_path / "hfhub" / "models--org--repo" / "snapshots" / "deadbeef"
    assert not (snap / "model.safetensors").exists()
    assert not list(tmp_path.rglob("*.part"))
    assert not list(tmp_path.rglob("*.size"))


def test_start_verified_server_basexception_cleanup_and_per_run_logs(tmp_path, monkeypatch):
    """KeyboardInterrupt between Popen and readiness must not orphan the server.

    Also pins the per-run log filename contract
    (llama-server-<stem>-<pid>-<ts>.log) that replaced the fixed per-model
    name, which truncated the previous run's log on every start.
    """
    from core import runner

    model_file = tmp_path / "m.gguf"
    model_file.write_bytes(b"x")
    binary = tmp_path / "llama-server"
    binary.write_bytes(b"")

    spawned: list = []

    class _FakeProc:
        def __init__(self):
            self.terminated = False
            self.killed = False
            self.returncode = None

        def terminate(self):
            self.terminated = True

        def wait(self, timeout=None):
            self.returncode = 0
            return 0

        def kill(self):
            self.killed = True

        def poll(self):
            return self.returncode

    def _fake_popen(cmd, **kw):
        p = _FakeProc()
        spawned.append(p)
        return p

    monkeypatch.setattr(runner, "_port_free", lambda port: True)
    monkeypatch.setattr(runner.subprocess, "Popen", _fake_popen)

    def _interrupt(*a, **kw):
        raise KeyboardInterrupt

    monkeypatch.setattr(runner, "_wait_for_server", _interrupt)

    # 1) BaseException (KeyboardInterrupt) during the startup wait: the
    #    half-started proc is terminated + untracked, then re-raised.
    with pytest.raises(KeyboardInterrupt):
        runner._start_verified_server(binary, model_file, 0.0, 9311, timeout_sec=1)
    assert len(spawned) == 1
    assert spawned[0].terminated
    assert spawned[0] not in runner._ACTIVE_SERVER_PROCS

    # 2) Per-run log filename: <stem>-<pid>-<ts> (never the old fixed name).
    logs = list(tmp_path.glob("llama-server-m-*.log"))
    assert len(logs) == 1
    assert re.fullmatch(rf"llama-server-m-{os.getpid()}-\d{{8}}_\d{{6}}\.log", logs[0].name)
    assert not (tmp_path / "llama-server-m.log").exists()

    # 3) A second interrupted run gets a DIFFERENT log file (no truncation of
    #    the previous run's forensics). Deterministic: the clock shim advances
    #    the timestamp on every call (same second -> same fixed ts otherwise).
    class _AdvancingClock:
        def __init__(self):
            self.n = 0

        def strftime(self, fmt, *a):
            self.n += 1
            return f"20260101_00000{self.n}"

        def __getattr__(self, name):
            return getattr(time, name)

    monkeypatch.setattr(runner, "time", _AdvancingClock())
    with pytest.raises(KeyboardInterrupt):
        runner._start_verified_server(binary, model_file, 0.0, 9321, timeout_sec=1)
    assert len(spawned) == 2
    assert spawned[1].terminated
    assert len(list(tmp_path.glob("llama-server-m-*.log"))) == 2


# ==============================================================================================
# HTTP 400 parameter fallback: QUIET (DEBUG-only) logging + per-endpoint capability cache.
# Reasoning-era OpenAI-compatible endpoints (gpt-6-luna & co.) reject the canonical payload
# with a cascade of HTTP 400s. Those adaptations are (a) expected noise -> DEBUG only, never a
# console print, and (b) stable per endpoint+model -> learned once, reused on the next call.
# Every test below is fully offline: the endpoint is a fake client, zero real HTTP.
# ==============================================================================================

MAX_TOKENS_400 = (
    "Unsupported parameter: 'max_tokens' is not supported with this model. "
    "Use 'max_completion_tokens' instead."
)
TEMPERATURE_400 = (
    "Unsupported value: 'temperature' does not support 0.0 with this model. "
    "Only the default (1) value is supported."
)
CHAT_TEMPLATE_KWARGS_400 = "Unsupported parameter: 'chat_template_kwargs' is not supported by this endpoint."

# The three fallback messages the ladder emits (one per rejected parameter).
_FALLBACK_HINT_RE = re.compile(
    r"retrying with 'max_completion_tokens'|retrying without it", re.IGNORECASE
)


@pytest.fixture(autouse=True)
def _isolate_capability_cache():
    """Keep the process-wide capability cache from leaking across tests (in either direction)."""
    from core import runner

    runner.clear_capability_cache()
    yield
    runner.clear_capability_cache()


def _chunk(text: str) -> types.SimpleNamespace:
    """One streaming delta chunk, shaped exactly like the OpenAI SDK's."""
    return types.SimpleNamespace(
        choices=[types.SimpleNamespace(
            delta=types.SimpleNamespace(content=text, reasoning_content=None),
            finish_reason=None,
        )],
        usage=None,
    )


def _strict_reasoning_client(base_url: str = "http://127.0.0.1:9999/v1"):
    """Fake OpenAI client that behaves like a reasoning-era endpoint (gpt-6-luna).

    It rejects ONE offender per attempt — exactly like the live endpoint — and answers
    200 with a non-empty completion once the payload is clean:

      1. ``max_tokens`` present               -> HTTP 400 (rename to max_completion_tokens)
      2. explicit ``temperature`` present     -> HTTP 400 (drop it, server default 1)
      3. ``chat_template_kwargs`` extra body  -> HTTP 400 (strip it)

    ``client.calls`` records every payload the ladder actually put on the wire, which is
    what the tests assert on. The append is lock-guarded so concurrency tests are safe.
    """
    lock = threading.Lock()
    calls: list[dict] = []

    def create(**kw):
        with lock:
            calls.append(dict(kw))
        if "max_tokens" in kw:
            raise _StubAPIError(400, MAX_TOKENS_400)
        if "temperature" in kw:
            raise _StubAPIError(400, TEMPERATURE_400)
        extra = kw.get("extra_body")
        if isinstance(extra, dict) and "chat_template_kwargs" in extra:
            raise _StubAPIError(400, CHAT_TEMPLATE_KWARGS_400)
        if kw.get("stream"):
            def _gen():
                yield _chunk("luna says hi")
            return _gen()
        return types.SimpleNamespace(
            choices=[types.SimpleNamespace(
                message=types.SimpleNamespace(content="luna says hi", reasoning_content=None),
                finish_reason="stop",
            )],
            usage=types.SimpleNamespace(completion_tokens=4),
        )

    client = types.SimpleNamespace(
        base_url=base_url,
        chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=create)),
    )
    client.calls = calls
    return client


def _assert_accepted_payload(kw: dict) -> None:
    """The payload a learning endpoint accepts on the FIRST try."""
    assert "max_completion_tokens" in kw and "max_tokens" not in kw
    assert "temperature" not in kw
    extra = kw.get("extra_body")
    assert not (isinstance(extra, dict) and "chat_template_kwargs" in extra)


def test_parameter_fallback_logs_at_debug_and_prints_nothing(caplog) -> None:
    """(a) The HTTP 400 fallback steps are logger.debug records — no print() to stdout."""
    from core import runner

    client = _strict_reasoning_client()
    stdout = io.StringIO()
    with caplog.at_level(logging.DEBUG, logger="core.runner"):
        with contextlib.redirect_stdout(stdout):
            resp = runner._create_completion(
                client, "gpt-6-luna", [{"role": "user", "content": "hi"}], 256, 0.0, True,
            )

    assert resp.choices[0].message.content == "luna says hi"
    assert len(client.calls) == 4  # 3 rejected payloads + 1 accepted one

    msgs = [r.getMessage() for r in caplog.records]
    # Every one of the three adaptations is reported ...
    assert any("'max_tokens'" in m and "max_completion_tokens" in m for m in msgs)
    assert any("'temperature'" in m and "retrying without it" in m for m in msgs)
    assert any("'chat_template_kwargs'" in m and "retrying without it" in m for m in msgs)

    # ... at DEBUG level ONLY: a default-configured Streamlit terminal stays clean.
    fallback = [r for r in caplog.records if _FALLBACK_HINT_RE.search(r.getMessage())]
    assert len(fallback) == 3
    assert all(r.levelno == logging.DEBUG for r in fallback)
    assert all(r.name == "core.runner" for r in fallback)
    runner_records = [r for r in caplog.records if r.name == "core.runner"]
    assert not [r for r in runner_records if r.levelno >= logging.WARNING]

    # Nothing at all was written to stdout (no raw print in the ladder).
    assert stdout.getvalue() == ""


def test_capability_cache_second_call_succeeds_on_attempt_one() -> None:
    """(b) The 2nd call to the same (base_url, model) reuses the learned flags: 1 round-trip."""
    from core import runner

    client = _strict_reasoning_client()
    msgs = [{"role": "user", "content": "hi"}]

    # 1st call: the ladder learns all three rejections the hard way (3 extra 400s).
    resp1 = runner._create_completion(client, "gpt-6-luna", msgs, 256, 0.0, True)
    assert resp1.choices[0].message.content == "luna says hi"
    assert len(client.calls) == 4

    caps = runner._get_capabilities(runner._capability_key(client, "gpt-6-luna"))
    assert caps.uses_max_completion_tokens is True
    assert caps.rejects_temperature is True
    assert caps.rejects_chat_template_kwargs is True

    # 2nd call, same endpoint+model: the accepted payload goes out on attempt 1.
    resp2 = runner._create_completion(client, "gpt-6-luna", msgs, 256, 0.0, True)
    assert resp2.choices[0].message.content == "luna says hi"
    assert len(client.calls) == 5  # exactly ONE new round-trip, no 400s
    _assert_accepted_payload(client.calls[-1])
    assert client.calls[-1]["max_completion_tokens"] == 256

    # ... and so does every later call (the profile is monotonic, never re-learned).
    runner._create_completion(client, "gpt-6-luna", msgs, 256, 0.0, True)
    assert len(client.calls) == 6
    _assert_accepted_payload(client.calls[-1])


def test_capability_cache_applies_to_the_streaming_path() -> None:
    """The streaming ladder (the default for OpenAI-compatible runs) reuses the profile too."""
    from core import runner

    client = _strict_reasoning_client()
    msgs = [{"role": "user", "content": "hi"}]
    chunks: list[int] = []

    runner._create_completion(
        client, "gpt-6-luna", msgs, 128, 0.0, True, on_chunk=lambda n: chunks.append(n),
    )
    assert len(client.calls) == 4 and all("stream" in c for c in client.calls)

    resp = runner._create_completion(
        client, "gpt-6-luna", msgs, 128, 0.0, True, on_chunk=lambda n: chunks.append(n),
    )
    assert len(client.calls) == 5
    _assert_accepted_payload(client.calls[-1])
    assert client.calls[-1]["stream"] is True
    assert resp.choices[0].message.content == "luna says hi"


def test_capability_cache_is_keyed_per_endpoint_and_model() -> None:
    """Learned rules never leak to another model or another server; twins DO share them."""
    from core import runner

    msgs = [{"role": "user", "content": "hi"}]

    strict = _strict_reasoning_client("http://LocalHost:8080/v1/")
    runner._create_completion(strict, "gpt-6-luna", msgs, 256, 0.0, True)
    assert len(strict.calls) == 4

    # Normalization: scheme/host case and a trailing slash describe the same endpoint.
    assert runner._capability_key(strict, "gpt-6-luna") == (
        "http://localhost:8080/v1", "gpt-6-luna",
    )

    twin = _strict_reasoning_client("http://LOCALHOST:8080/v1")
    assert runner._capability_key(twin, "gpt-6-luna") == runner._capability_key(strict, "gpt-6-luna")
    runner._create_completion(twin, "gpt-6-luna", msgs, 256, 0.0, True)
    assert len(twin.calls) == 1
    _assert_accepted_payload(twin.calls[0])

    # A DIFFERENT model on the SAME server starts from the canonical payload.
    other_model = _strict_reasoning_client("http://localhost:8080/v1")
    runner._create_completion(other_model, "gpt-7-sol", msgs, 256, 0.0, True)
    assert len(other_model.calls) == 4
    assert "max_tokens" in other_model.calls[0] and "temperature" in other_model.calls[0]

    # The SAME model on a DIFFERENT server is likewise not pre-seeded.
    other_host = _strict_reasoning_client("http://127.0.0.1:9998/v1")
    runner._create_completion(other_host, "gpt-6-luna", msgs, 256, 0.0, True)
    assert len(other_host.calls) == 4
    assert "max_tokens" in other_host.calls[0]


def test_capability_cache_is_thread_safe_under_concurrent_first_calls() -> None:
    """Concurrent batch workers learning the same endpoint never corrupt or duplicate state."""
    from core import runner

    client = _strict_reasoning_client()
    msgs = [{"role": "user", "content": "hi"}]
    results: list[str] = []
    errors: list[BaseException] = []

    def worker() -> None:
        try:
            resp = runner._create_completion(client, "gpt-6-luna", msgs, 128, 0.0, True)
            results.append(resp.choices[0].message.content)
        except BaseException as exc:  # noqa: BLE001 - asserted on below, never swallowed
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)

    assert not errors, f"concurrent ladder runs raised: {errors!r}"
    assert results == ["luna says hi"] * 8

    caps = runner._get_capabilities(runner._capability_key(client, "gpt-6-luna"))
    assert caps.uses_max_completion_tokens and caps.rejects_temperature
    assert caps.rejects_chat_template_kwargs

    # With the profile learned, a post-concurrency call is a single round-trip.
    before = len(client.calls)
    runner._create_completion(client, "gpt-6-luna", msgs, 128, 0.0, True)
    assert len(client.calls) == before + 1


def test_capability_cache_helpers_stay_inert_without_a_base_url() -> None:
    """Keyless stub clients (bare SimpleNamespace fakes) learn nothing and cache nothing."""
    from core import runner

    seen: list[dict] = []

    def create(**kw):
        seen.append(kw)
        if "max_tokens" in kw:
            raise _StubAPIError(400, MAX_TOKENS_400)
        return types.SimpleNamespace(
            choices=[types.SimpleNamespace(
                message=types.SimpleNamespace(content="ok", reasoning_content=None),
                finish_reason="stop",
            )],
            usage=types.SimpleNamespace(completion_tokens=1),
        )

    client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=create)))
    assert runner._capability_key(client, "no-base-url-model") is None
    assert runner._get_capabilities(None) == runner.EndpointCapabilities()

    for _ in range(2):  # no cache -> both calls re-run the ladder (legacy behavior intact)
        runner._create_completion(client, "no-base-url-model", [{"role": "user", "content": "hi"}], 64, 0.0, False)
    assert len(seen) == 4
    assert runner.clear_capability_cache() == 0
