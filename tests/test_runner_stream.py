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
  D) Stop: istisna yok, bos resp (mevcut davranis korunur)
  E) Non-stream yol: kwargs'siz retry + stream=True gonderilmedigi
  F) Batch entegrasyonu: thinking_warning'e retry notu / error'a teshis

Tarihce: 2026-12-19'da script suite'ten pytest-native module donusturuldu (31 kontrol
8 senaryo testinde birebir korundu); mock HTTP sunucusu artik modül-kapsamli fixture.
"""
from __future__ import annotations

import json
import sys
import threading
import time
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

from openai import OpenAI  # noqa: E402

import core.runner as R  # noqa: E402


class MockHandler(BaseHTTPRequestHandler):
    """llama-server / Ollama benzeri mock: mod='degenerate' iken yalnizca
    chat_template_kwargs iceren isteklerde 200+ Bos icerik doner (kullanicinin
    goruldugu vaka). mod='all-empty' hep bos doner."""
    mode = "normal"
    seen: list = []

    def log_message(self, *a):
        pass

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n) or b"{}") if n else {}
        MockHandler.seen.append(body)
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


# ================================================================ D) Stop
def test_d_stop_returns_empty_without_exception(client):
    _reset("normal")
    r = R._create_completion(client, "mock", _MSGS, 512, 0.0, False,
                             on_chunk=lambda n: None, should_stop=lambda: True)
    assert r.choices[0].message.content == ""        # D1 bos icerik, istisna yok
    assert not getattr(r, "_retry_note", "")         # D2 retry note YOK
    assert len(MockHandler.seen) == 1                # D3 tek istek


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


# ================================================================ bagimsiz (script) mod
if __name__ == "__main__":
    raise SystemExit(pytest.main([str(Path(__file__).resolve()), "-v"]))
