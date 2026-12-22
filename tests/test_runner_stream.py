r"""test_runner_stream.py — core/runner.py streaming+yeniden-deneme merdiveni test paketi (pytest-native).

Kullanim:
    uv run pytest tests/test_runner_stream.py    # yalnizca bu suite
    uv run python tests/test_runner_stream.py    # bagimsiz mod (pytest.main'e devreder)

Neden var: delivery v1 paketinde _create_completion deneme merdiveninden
"stream": True kaybmis; tum istekler non-stream gitmis, ChatCompletion nesnesi
stream gibi dongulep SESSIZCE bos icerik donmustu (Arena'da "(Empty response)").
Bu paket, streaming yolunu GERCEK bir mock OpenAI-uyumlu HTTP sunucusu uzerinde
dogrular (localhost; hicbir dis agbagimliligi yok).

Test edilen davranislar:
  A) Degenerate sunucu: 2. denemede kurtarir + _retry_note
  B) Normal akis: tek istekte icerik + usage token
  C) Tum varyantlar bos: RuntimeError + finish_reason teshisi
  D) Stop: mid-stream should_stop -> RunStopped (2026-12-22 audit)
  E) Non-stream yol: kwargs'siz retry + stream=True gonderilmedigi
  F) Batch entegrasyonu: thinking_warning'e retry notu / error'a teshis
  G) Retryable status (429): varyant dususu YOK — tek stop-aware backoff retry
  H) Stream close: mid-stream istisnasinda da stream.close() calisir

Tarihce: 2026-12-19'da script suite'ten pytest-native module donusturuldu (31 kontrol
8 senaryo testinde birebir korundu); mock HTTP sunucusu artik modül-kapsamli fixture.
"""
from __future__ import annotations

import json
import sys
import threading
import time
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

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

from openai import OpenAI, RateLimitError  # noqa: E402

import core.runner as R  # noqa: E402


class MockHandler(BaseHTTPRequestHandler):
    """llama-server / Ollama benzeri mock: mod='degenerate' iken yalnizca
    chat_template_kwargs iceren isteklerde 200+ Bos icerik doner (kullanicinin
    goruldugu vaka). mod='all-empty' hep bos doner."""
    mode = "normal"
    seen: list = []

    def log_message(self, *a):
        pass

    def _send_error(self, code: int) -> None:
        body = json.dumps({"error": {"message": "Rate limit exceeded, retry later.",
                                     "type": "rate_limit_error"}}).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n) or b"{}") if n else {}
        MockHandler.seen.append(body)
        # 2026-12-22 audit: transient retryable statuses. "rate-limit-once"
        # 429's the FIRST request only (one backoff retry then succeeds);
        # "rate-limit-always" 429's everything (the single retry must then
        # re-raise — no variant fall-through beyond it).
        if MockHandler.mode == "rate-limit-always" or (
            MockHandler.mode == "rate-limit-once" and len(MockHandler.seen) == 1
        ):
            self._send_error(429)
            return
        has_think = "chat_template_kwargs" in body
        has_sopt = "stream_options" in body
        model = body.get("model", "m")
        created = int(time.time())

        if not body.get("stream", False):
            if MockHandler.mode == "degenerate" and has_think:
                content = ""
            elif MockHandler.mode == "all-empty":
                content = ""
            else:
                content = "MOCK ANSWER: RAM is volatile working memory; SSD is persistent storage."
            resp = {"id": "x", "object": "chat.completion", "created": created, "model": model,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": content},
                                 "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 7, "total_tokens": 12}}
            data = json.dumps(resp).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        empty = (MockHandler.mode == "degenerate" and has_think) or MockHandler.mode == "all-empty"
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()

        def sse(obj):
            self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode())
            self.wfile.flush()

        def chunk(delta, fr=None, choices=None, usage=None):
            o = {"id": "x", "object": "chat.completion.chunk", "created": created, "model": model}
            o["choices"] = choices if choices is not None else [{"index": 0, "delta": delta, "finish_reason": fr}]
            if usage is not None:
                o["usage"] = usage
            return o

        sse(chunk({"role": "assistant"}))
        if not empty:
            for piece in ["MOCK ", "ANSWER ", "TEXT."]:
                sse(chunk({"content": piece}))
            sse(chunk({}, fr="stop"))
        else:
            sse(chunk({}, fr="stop"))
        if has_sopt:
            sse(chunk({}, choices=[], usage={"prompt_tokens": 5,
                                              "completion_tokens": 0 if empty else 3,
                                              "total_tokens": 5}))
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


_MSGS = [{"role": "user", "content": "RAM vs SSD farki?"}]


def _reset(mode: str) -> None:
    MockHandler.mode = mode
    MockHandler.seen = []


@pytest.fixture(scope="module")
def mock_server():
    """Modül-kapsamlı mock OpenAI-uyumlu SSE/JSON sunucusu (ephemeral port)."""
    srv = ThreadingHTTPServer(("127.0.0.1", 0), MockHandler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{port}/v1"
    finally:
        srv.shutdown()
        srv.server_close()


@pytest.fixture
def client(mock_server):
    return OpenAI(base_url=mock_server, api_key="test", timeout=20, max_retries=0)


# ================================================================ A) Degenerate + streaming
def test_a_degenerate_server_streaming_recovery(client):
    _reset("degenerate")
    r = R._create_completion(client, "mock", _MSGS, 512, 0.0, False, on_chunk=lambda n: None)
    ans = r.choices[0].message.content
    assert ans.startswith("MOCK ANSWER TEXT."), ans[:60]          # A1 icerik kurtarildi
    assert bool(getattr(r, "_retry_note", ""))                     # A2 _retry_note set
    assert len(MockHandler.seen) == 2                              # A3 2 istek atildi
    assert "chat_template_kwargs" in MockHandler.seen[0]           # A4 1. istekte kwargs VARDI
    assert "chat_template_kwargs" not in MockHandler.seen[1]       # A5 2. istekte kwargs YOK
    assert all(b.get("stream") is True for b in MockHandler.seen)  # A6 TUM isteklerde stream=True


# ================================================================ B) Normal akis + streaming
def test_b_normal_streaming_flow(client):
    _reset("normal")
    r = R._create_completion(client, "mock", _MSGS, 512, 0.0, False, on_chunk=lambda n: None)
    assert r.choices[0].message.content.startswith("MOCK ANSWER TEXT.")  # B1
    assert not getattr(r, "_retry_note", "")                             # B2 retry note YOK
    assert len(MockHandler.seen) == 1                                    # B3 tek istek
    assert MockHandler.seen[0].get("stream") is True                     # B4
    assert r.usage.completion_tokens == 3                                # B5 usage token


# ================================================================ C) Tum varyantlar bos
def test_c_all_empty_raises_with_diagnostics(client):
    _reset("all-empty")
    with pytest.raises(RuntimeError) as ei:
        R._create_completion(client, "mock", _MSGS, 512, 0.0, False, on_chunk=lambda n: None)
    m = str(ei.value)
    assert "3 request variants" in m   # C2 teshis
    assert "finish_reason=stop" in m   # C3 finish_reason teshisi
    assert len(MockHandler.seen) == 3  # C4 3 istek atildi


# ================================================================ D) Stop (2026-12-22: RunStopped)
def test_d_stop_raises_run_stopped_mid_stream(client):
    """Mid-stream Stop propagates RunStopped (was: a silent empty response).

    The batch runners re-raise RunStopped through their per-item handlers, so
    a user Stop must surface as a cancellation — never as an empty answer or
    an empty-content diagnostic error.
    """
    _reset("normal")
    with pytest.raises(R.RunStopped):
        R._create_completion(client, "mock", _MSGS, 512, 0.0, False,
                             on_chunk=lambda n: None, should_stop=lambda: True)
    assert len(MockHandler.seen) == 1                # D3 tek istek, sonra iptal


# ================================================================ E) Non-stream yol
def test_e1_nonstream_degenerate_recovery(client):
    _reset("degenerate")
    r = R._create_completion(client, "mock", _MSGS, 512, 0.0, False, on_chunk=None)
    assert r.choices[0].message.content.startswith("MOCK ANSWER")  # E1
    assert bool(getattr(r, "_retry_note", ""))                     # E2
    assert len(MockHandler.seen) == 2                              # E3
    assert all(b.get("stream") is not True for b in MockHandler.seen)  # E4 stream=True YOK


def test_e2_nonstream_all_empty_raises(client):
    _reset("all-empty")
    with pytest.raises(RuntimeError) as ei:
        R._create_completion(client, "mock", _MSGS, 512, 0.0, False, on_chunk=None)
    assert "EMPTY content" in str(ei.value)     # E5
    assert len(MockHandler.seen) == 2           # E6


# ================================================================ F) Batch entegrasyonu
def _run_batch(base_url: str):
    return R.run_openai_compatible_batch(
        base_url=base_url, model_name="mock", items=[{"id": "t1", "prompt": "selam"}],
        api_key="test", system_prompt="", temperature=0.0, max_tokens=512,
        enable_thinking=False, progress_cb=lambda i, t, m: None, request_timeout=20,
    )


def test_f1_batch_degenerate_recovers(mock_server):
    _reset("degenerate")
    row = _run_batch(mock_server)[0]
    assert row["answer"].startswith("MOCK ANSWER"), row["answer"][:50]   # F1
    assert row["error"] == ""                                            # F2
    assert "EMPTY content" in row["thinking_warning"], row["thinking_warning"][:80]  # F3
    assert row["tokens"] > 0                                             # F4


def test_f2_batch_all_empty_error_diagnostics(mock_server):
    _reset("all-empty")
    row = _run_batch(mock_server)[0]
    assert "EMPTY content on all 3" in row["error"], row["error"][:100]  # F5
    assert "finish_reason=stop" in row["error"]                          # F6
    assert row["answer"] == ""                                           # F7


# ================================================================ G) Retryable status (429) exclusion
# 2026-12-22 audit: 408/429/5xx are transient — they must NOT fall through the
# parameter-variant ladder (a lighter variant cannot fix a rate limit). The
# contract: at most ONE stop-aware backoff retry of the SAME variant, then
# re-raise.


def test_g1_429_retries_same_variant_with_backoff(client, monkeypatch):
    _reset("rate-limit-once")
    monkeypatch.setattr(R, "_RETRYABLE_BACKOFF_SEC", 0.05)
    r = R._create_completion(client, "mock", _MSGS, 512, 0.0, False, on_chunk=lambda n: None)
    assert r.choices[0].message.content.startswith("MOCK ANSWER TEXT.")  # G1 kurtarildi
    assert len(MockHandler.seen) == 2                                    # G2 1 + 1 retry
    assert MockHandler.seen[0] == MockHandler.seen[1]                    # G3 AYNI varyant
    assert "chat_template_kwargs" in MockHandler.seen[1]                 # G4 dusus yok


def test_g2_429_twice_reraises_after_single_retry(client, monkeypatch):
    _reset("rate-limit-always")
    monkeypatch.setattr(R, "_RETRYABLE_BACKOFF_SEC", 0.05)
    with pytest.raises(RateLimitError) as ei:
        R._create_completion(client, "mock", _MSGS, 512, 0.0, False, on_chunk=lambda n: None)
    assert getattr(ei.value, "status_code", None) == 429
    # 1 original + 1 retry ONLY: no fall-through to variants 2/3 (that would be 3+).
    assert len(MockHandler.seen) == 2
    assert MockHandler.seen[0] == MockHandler.seen[1]


def test_g3_nonstream_429_backoff_retry_same_payload(client, monkeypatch):
    _reset("rate-limit-once")
    monkeypatch.setattr(R, "_RETRYABLE_BACKOFF_SEC", 0.05)
    r = R._create_completion(client, "mock", _MSGS, 512, 0.0, False, on_chunk=None)
    assert r.choices[0].message.content.startswith("MOCK ANSWER")
    assert len(MockHandler.seen) == 2
    assert all(b.get("stream") is not True for b in MockHandler.seen)     # non-stream
    assert "chat_template_kwargs" in MockHandler.seen[0]
    assert "chat_template_kwargs" in MockHandler.seen[1]                  # payload aynen


def test_g4_batch_stop_propagates_runstopped(mock_server):
    """Mid-stream Stop inside run_openai_compatible_batch surfaces as RunStopped.

    The per-item handler re-raises RunStopped instead of recording it as an
    error row and continuing the batch (2026-12-22 audit).
    """
    _reset("normal")
    with pytest.raises(R.RunStopped):
        R.run_openai_compatible_batch(
            base_url=mock_server, model_name="mock", items=[{"id": "t1", "prompt": "selam"}],
            api_key="test", system_prompt="", temperature=0.0, max_tokens=512,
            enable_thinking=False, progress_cb=lambda i, t, m: None, request_timeout=20,
            should_stop=lambda: len(MockHandler.seen) >= 1,
        )
    assert len(MockHandler.seen) == 1


# ================================================================ H) Stream close on mid-stream failure
# 2026-12-22 audit: `for chunk in stream:` is wrapped in try/finally so
# stream.close() ALWAYS runs — a mid-stream exception must not leak the
# underlying HTTP connection. Hermetic fake client (no HTTP involved).


def _ns(d):
    """dict/list -> SimpleNamespace tree (SDK chunk objects use attribute access)."""
    if isinstance(d, dict):
        return types.SimpleNamespace(**{k: _ns(v) for k, v in d.items()})
    if isinstance(d, list):
        return [_ns(v) for v in d]
    return d


class _FakeStream:
    """SDK-like stream: iterable, close()-able; optionally raises mid-iteration."""

    def __init__(self, chunks, raise_after=None, exc=None):
        self._chunks = list(chunks)
        self.raise_after = raise_after
        self.exc = exc or RuntimeError("mid-stream boom")
        self.closed = False
        self.iterated = 0

    def __iter__(self):
        # ``raise_after=N`` means "the connection drops AFTER N chunks": the
        # check must run on the pull FOLLOWING each yield, not at the top of a
        # for-loop over ``self._chunks`` (which never re-enters the body once
        # the chunk list is exhausted, so a single-chunk stream with
        # raise_after=1 would silently end instead of raising).
        i = 0
        while True:
            if self.raise_after is not None and i >= self.raise_after:
                raise self.exc
            if i >= len(self._chunks):
                return
            self.iterated += 1
            yield self._chunks[i]
            i += 1

    def close(self):
        self.closed = True


class _FakeClient:
    def __init__(self, stream):
        self.chat = types.SimpleNamespace(
            completions=types.SimpleNamespace(create=lambda **kw: stream)
        )


_OK_CHUNK = _ns({"choices": [{"index": 0, "delta": {"content": "ok"}}]})


def test_h1_stream_closed_on_midstream_exception():
    stream = _FakeStream([_OK_CHUNK], raise_after=1)
    with pytest.raises(RuntimeError, match="mid-stream boom"):
        R._create_completion(_FakeClient(stream), "mock", _MSGS, 512, 0.0, False,
                             on_chunk=lambda n: None)
    assert stream.closed          # finally closed the stream despite the exception
    assert stream.iterated == 1


def test_h2_midstream_stop_raises_runstopped_and_closes_stream():
    stream = _FakeStream([_OK_CHUNK])
    with pytest.raises(R.RunStopped):
        R._create_completion(_FakeClient(stream), "mock", _MSGS, 512, 0.0, False,
                             on_chunk=lambda n: None, should_stop=lambda: True)
    assert stream.closed


def test_h3_stream_closed_after_normal_completion():
    stream = _FakeStream([_OK_CHUNK])
    r = R._create_completion(_FakeClient(stream), "mock", _MSGS, 512, 0.0, False,
                             on_chunk=lambda n: None)
    assert r.choices[0].message.content == "ok"
    assert stream.closed


# ================================================================ bagimsiz (script) mod
if __name__ == "__main__":
    raise SystemExit(pytest.main([str(Path(__file__).resolve()), "-v"]))
