"""Offline tests for the Anthropic (Claude) integration (2026-12-21 Anthropic task).

Covers, fully offline (every network seam is a stub client; zero real requests):

* **Credential resolution & isolation** — ``local_api_key_family`` detects the
  ``anthropic`` family from the "Anthropic (Claude)" label AND any
  ``api.anthropic.com`` URL; ``resolve_local_api_key`` reads ONLY
  ``ANTHROPIC_API_KEY`` for that family (empty string = "key missing", never
  ``OPENAI_API_KEY``), and the OpenAI family never reads ``ANTHROPIC_API_KEY``.
* **Externalized Claude catalog** — ``assets/anthropic_models.json`` (convention
  #8) is well-formed; ``load_anthropic_model_catalog`` is mtime-memoized and
  degrades to the emergency fallback list on missing/corrupt assets
  (convention #10).
* **``fetch_openai_models`` against api.anthropic.com/v1** — live listing, the
  automatic ``/v1`` suffix, catalog fallback on 401 / connection errors / empty
  lists, and the no-key path that serves the catalog WITHOUT constructing a
  client (the OpenAI SDK rejects empty credentials) — while the OPENAI_API_KEY
  chain stays untouched for the OpenAI cloud root.
* **``run_openai_compatible_batch``** — a clear ANTHROPIC_API_KEY error on the
  missing-key path (inference can never fall back to the OpenAI key) and the
  env-key inference path.
* **``_create_completion`` compatibility** — the strict-gateway strip ladder
  (``stream_options`` / ``chat_template_kwargs`` rejections are stripped and
  retried once), the untouched ``max_tokens`` -> ``max_completion_tokens``
  ladder, and bounded propagation of unnamed 4xx errors.
* **Judge routing** — ``core.judge.call_judge_model`` never swaps the model
  (no OpenAI 404 fallback chain for Claude); ``evaluate_single_pair_anthropic``
  targets ANTHROPIC_BASE_URL with the Anthropic credential and stamps
  ``judge_kind='cloud'`` + ``judge_base_url``; ``core.eval_judge``'s cloud loop
  + ``_validate_judge_config`` route anthropic-family JudgeConfigs through the
  ANTHROPIC_API_KEY chain only.
* **Preset availability (static guards)** — the "Anthropic (Claude)" preset in
  ``app.py``'s ``model_selector``, the cloud-provider selector in the shared
  Arena judge picker (reused by Eval Lab), the enlarged sidebar-nav CSS, and the
  ``.env.example`` documentation.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("POLARS_SKIP_CPU_CHECK", "1")

import pytest

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import core.eval_judge as ej
import core.judge as cj
import core.runner as runner

APP_PY = BASE_DIR / "app.py"
ARENA_PY = BASE_DIR / "pages" / "1_Arena.py"
EVAL_PY = BASE_DIR / "pages" / "2_Eval_Lab.py"
ANTHROPIC_URL = "https://api.anthropic.com/v1"


# --- Fixtures & stubs ---------------------------------------------------------------------------

@pytest.fixture
def env_keys(monkeypatch):
    """Deterministic credential env for isolation tests.

    AppTest modules load the project ``.env`` (``load_dotenv(override=True)``)
    into ``os.environ`` for the whole session, so every provider variable under
    test is explicitly cleared first — tests set only what they need.
    """
    for name in (
        "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "UNSLOTH_API_KEY", "UNSLOTH_TOKEN",
        "OLLAMA_API_KEY", "LM_STUDIO_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


@pytest.fixture
def catalog_cache():
    """Save/restore the mtime-memoized Claude catalog cache around each test."""
    saved = dict(runner._ANTHROPIC_CATALOG_CACHE)
    yield runner._ANTHROPIC_CATALOG_CACHE
    runner._ANTHROPIC_CATALOG_CACHE.clear()
    runner._ANTHROPIC_CATALOG_CACHE.update(saved)


class _APIError(Exception):
    """Stand-in for the SDK's status-carrying API errors (``.status_code``)."""

    def __init__(self, message: str, status_code: int):
        super().__init__(message)
        self.status_code = status_code


def _resp(content: str, *, prompt_tokens: int = 10, completion_tokens: int = 5):
    """Canned non-streaming chat completion response (verdict-JSON ready)."""
    msg = SimpleNamespace(content=content, reasoning_content="")
    usage = SimpleNamespace(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
    )
    return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="stop")], usage=usage)


def _chunk(text: str):
    """Canned streaming delta chunk."""
    delta = SimpleNamespace(content=text, reasoning_content=None)
    return SimpleNamespace(choices=[SimpleNamespace(delta=delta, finish_reason=None)], usage=None)


class _FakeClient:
    """Minimal OpenAI-client stand-in: ``models.list`` + ``chat.completions.create``."""

    def __init__(self, *, model_ids=(), list_exc=None, chat_handler=None):
        self._model_ids = list(model_ids)
        self._list_exc = list_exc
        self._chat_handler = chat_handler or (lambda **kw: _resp("ok"))
        self.calls: list[dict] = []
        self.models = SimpleNamespace(list=self._list)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _list(self):
        if self._list_exc is not None:
            raise self._list_exc
        return SimpleNamespace(data=[SimpleNamespace(id=i) for i in self._model_ids])

    def _create(self, **kw):
        self.calls.append(kw)
        return self._chat_handler(**kw)


def _patch_module_openai(monkeypatch, module, client, inits: list):
    """Patch ``module.OpenAI`` with a recorder factory capturing construction kwargs."""

    def factory(**kw):
        inits.append(kw)
        return client

    monkeypatch.setattr(module, "OpenAI", factory)
    return factory


def _patch_judge_openai(monkeypatch, client, inits: list):
    """Patch the OpenAI binding in BOTH judge modules (core.judge + core.eval_judge)."""
    factory = lambda **kw: (inits.append(kw), client)[1]  # noqa: E731
    monkeypatch.setattr(cj, "OpenAI", factory)
    monkeypatch.setattr(ej, "OpenAI", factory)
    return factory


# --- A. Family detection & credential isolation ---------------------------------------------------

def test_family_detection_anthropic_label_and_urls(env_keys):
    assert runner.local_api_key_family(ANTHROPIC_URL) == "anthropic"
    assert runner.local_api_key_family("https://api.anthropic.com") == "anthropic"
    assert runner.local_api_key_family("", server_label="Anthropic (Claude)") == "anthropic"
    # Local families keep their exact behavior.
    assert runner.local_api_key_family("http://localhost:11434/v1") == "ollama"
    assert runner.local_api_key_family("http://localhost:1234/v1") == "lmstudio"
    assert runner.local_api_key_family("http://127.0.0.1:8888/v1") == "unsloth"
    # OpenAI cloud stays family-less (its key chain lives in fetch/batch).
    assert runner.local_api_key_family("https://api.openai.com/v1", server_label="OpenAI Cloud") == ""


def test_resolve_anthropic_key_from_env_isolated_from_openai(env_keys):
    env_keys.setenv("ANTHROPIC_API_KEY", "sk-ant-env")
    env_keys.setenv("OPENAI_API_KEY", "sk-openai-env")
    assert runner.resolve_local_api_key(ANTHROPIC_URL, server_label="Anthropic (Claude)") == "sk-ant-env"
    assert runner.resolve_local_api_key(ANTHROPIC_URL) == "sk-ant-env"  # URL-only detection


def test_resolve_anthropic_missing_key_is_empty_never_openai(env_keys):
    env_keys.setenv("OPENAI_API_KEY", "sk-openai-env")
    # Anthropic is a cloud provider: "" is the "key missing" signal — the OpenAI
    # key must NEVER stand in for it.
    assert runner.resolve_local_api_key(ANTHROPIC_URL, server_label="Anthropic (Claude)") == ""
    assert runner.resolve_local_api_key(ANTHROPIC_URL) == ""


def test_resolve_anthropic_explicit_ui_override_wins(env_keys):
    env_keys.setenv("ANTHROPIC_API_KEY", "sk-ant-env")
    assert runner.resolve_local_api_key(ANTHROPIC_URL, explicit="sk-ant-sidebar") == "sk-ant-sidebar"
    assert runner.resolve_local_api_key(ANTHROPIC_URL, explicit="  ") == "sk-ant-env"  # blank = unset


def test_resolve_openai_endpoint_never_returns_anthropic_key(env_keys):
    env_keys.setenv("ANTHROPIC_API_KEY", "sk-ant-env")
    val = runner.resolve_local_api_key("https://api.openai.com/v1", server_label="OpenAI Cloud")
    assert val == "not-needed"  # family-less default — the Anthropic key never leaks out


def test_family_env_map_documents_isolation(env_keys):
    assert "anthropic" in runner._LOCAL_API_KEY_ENV_VARS
    assert runner._LOCAL_API_KEY_ENV_VARS["anthropic"] == ("ANTHROPIC_API_KEY",)
    assert runner.ANTHROPIC_BASE_URL == "https://api.anthropic.com/v1"


# --- B. Externalized Claude catalog (convention #8) ------------------------------------------------

def test_anthropic_models_asset_is_wellformed():
    payload = json.loads(runner.ANTHROPIC_MODELS_FILE.read_text(encoding="utf-8"))
    assert isinstance(payload.get("models"), list) and payload["models"]
    ids = [str(m["id"]) for m in payload["models"] if isinstance(m, dict)]
    assert ids and all(i.startswith("claude-") for i in ids)
    assert len(ids) == len(set(ids))
    assert payload.get("base_url") == runner.ANTHROPIC_BASE_URL


def test_load_catalog_returns_ids(env_keys, catalog_cache):
    models = runner.load_anthropic_model_catalog(force=True)
    assert models and all(isinstance(m, str) and m.startswith("claude-") for m in models)


def test_load_catalog_missing_asset_uses_emergency_fallback(tmp_path, env_keys, catalog_cache):
    monkeypatch_file = tmp_path / "missing.json"
    runner._ANTHROPIC_CATALOG_CACHE.update({"mtime": None, "models": []})
    original = runner.ANTHROPIC_MODELS_FILE
    runner.ANTHROPIC_MODELS_FILE = monkeypatch_file
    try:
        models = runner.load_anthropic_model_catalog(force=True)
        assert models == list(runner._FALLBACK_ANTHROPIC_MODELS)
    finally:
        runner.ANTHROPIC_MODELS_FILE = original


def test_load_catalog_corrupt_asset_uses_emergency_fallback(tmp_path, env_keys, catalog_cache):
    bad = tmp_path / "anthropic_models.json"
    bad.write_text("{ this is not json", encoding="utf-8")
    runner._ANTHROPIC_CATALOG_CACHE.update({"mtime": None, "models": []})
    original = runner.ANTHROPIC_MODELS_FILE
    runner.ANTHROPIC_MODELS_FILE = bad
    try:
        models = runner.load_anthropic_model_catalog(force=True)
        assert models == list(runner._FALLBACK_ANTHROPIC_MODELS)
    finally:
        runner.ANTHROPIC_MODELS_FILE = original


def test_load_catalog_is_mtime_memoized(tmp_path, env_keys, catalog_cache):
    good = tmp_path / "claude_catalog.json"
    good.write_text(json.dumps({"models": [{"id": "claude-test-a"}]}), encoding="utf-8")
    runner._ANTHROPIC_CATALOG_CACHE.update({"mtime": None, "models": []})
    original = runner.ANTHROPIC_MODELS_FILE
    runner.ANTHROPIC_MODELS_FILE = good
    try:
        assert runner.load_anthropic_model_catalog(force=True) == ["claude-test-a"]
        assert runner.load_anthropic_model_catalog() == ["claude-test-a"]  # cache hit
        # Edit the asset + bump its mtime -> the next plain load picks it up.
        good.write_text(json.dumps({"models": [{"id": "claude-test-b"}]}), encoding="utf-8")
        st = good.stat()
        os.utime(good, (st.st_atime, st.st_mtime + 10))
        assert runner.load_anthropic_model_catalog() == ["claude-test-b"]
    finally:
        runner.ANTHROPIC_MODELS_FILE = original


# --- C. fetch_openai_models against api.anthropic.com/v1 -------------------------------------------

def test_fetch_anthropic_live_model_list(env_keys, catalog_cache, monkeypatch):
    env_keys.setenv("ANTHROPIC_API_KEY", "sk-ant-test-123")
    client = _FakeClient(model_ids=["claude-sonnet-5-5", "claude-opus-5-5"])
    inits: list = []
    _patch_module_openai(monkeypatch, runner, client, inits)
    models = runner.fetch_openai_models(ANTHROPIC_URL, api_key="", auto_start=False)
    assert models == ["claude-opus-5-5", "claude-sonnet-5-5"]  # sorted live list
    assert inits[0]["base_url"] == ANTHROPIC_URL
    assert inits[0]["api_key"] == "sk-ant-test-123"


def test_fetch_anthropic_probe_sends_version_header(env_keys, catalog_cache, monkeypatch):
    """Anthropic requires the ``anthropic-version`` header even on the
    OpenAI-compatible /v1/models listing (2026-12-24 fix): without it every
    probe died with "400 - anthropic-version: header is required" and silently
    degraded to the bundled catalog (the console's "Anthropic /v1/models probe
    failed (...)" line)."""
    env_keys.setenv("ANTHROPIC_API_KEY", "sk-ant-test-123")
    client = _FakeClient(model_ids=["claude-sonnet-5-5"])
    inits: list = []
    _patch_module_openai(monkeypatch, runner, client, inits)
    models = runner.fetch_openai_models(ANTHROPIC_URL, api_key="", auto_start=False)
    assert models == ["claude-sonnet-5-5"]
    assert inits[0]["default_headers"]["anthropic-version"] == "2023-06-01"


def test_fetch_openai_cloud_probe_sends_no_anthropic_header(env_keys, catalog_cache, monkeypatch):
    """The version header is Anthropic-only — the OpenAI-cloud probe sends
    none (isolation holds in the request-header direction too)."""
    env_keys.setenv("OPENAI_API_KEY", "sk-openai-xxx")
    client = _FakeClient(model_ids=["gpt-6-sol"])
    inits: list = []
    _patch_module_openai(monkeypatch, runner, client, inits)
    models = runner.fetch_openai_models("https://api.openai.com/v1", api_key="", auto_start=False)
    assert models == ["gpt-6-sol"]
    assert "anthropic-version" not in (inits[0].get("default_headers") or {})


def test_fetch_anthropic_appends_v1_suffix(env_keys, catalog_cache, monkeypatch):
    env_keys.setenv("ANTHROPIC_API_KEY", "sk-ant-x")
    client = _FakeClient(model_ids=["claude-haiku-5-5"])
    inits: list = []
    _patch_module_openai(monkeypatch, runner, client, inits)
    models = runner.fetch_openai_models("https://api.anthropic.com", api_key="", auto_start=False)
    assert inits[0]["base_url"] == "https://api.anthropic.com/v1"
    assert models == ["claude-haiku-5-5"]


def test_fetch_anthropic_401_falls_back_to_catalog(env_keys, catalog_cache, monkeypatch):
    env_keys.setenv("ANTHROPIC_API_KEY", "sk-ant-rejected")
    client = _FakeClient(list_exc=_APIError("Your API key is invalid", 401))
    inits: list = []
    _patch_module_openai(monkeypatch, runner, client, inits)
    models = runner.fetch_openai_models(ANTHROPIC_URL)  # default api_key="local" placeholder
    assert models == runner.load_anthropic_model_catalog()
    assert models and all(m.startswith("claude-") for m in models)


def test_fetch_anthropic_connection_error_falls_back_to_catalog(env_keys, catalog_cache, monkeypatch):
    env_keys.setenv("ANTHROPIC_API_KEY", "sk-ant-x")
    client = _FakeClient(list_exc=ConnectionError("connection refused"))
    inits: list = []
    _patch_module_openai(monkeypatch, runner, client, inits)
    models = runner.fetch_openai_models(ANTHROPIC_URL, api_key="sk-ant-x", auto_start=False)
    assert models == runner.load_anthropic_model_catalog()


def test_fetch_anthropic_empty_live_list_falls_back_to_catalog(env_keys, catalog_cache, monkeypatch):
    env_keys.setenv("ANTHROPIC_API_KEY", "sk-ant-x")
    client = _FakeClient(model_ids=[])
    inits: list = []
    _patch_module_openai(monkeypatch, runner, client, inits)
    models = runner.fetch_openai_models(ANTHROPIC_URL, api_key="sk-ant-x", auto_start=False)
    assert models == runner.load_anthropic_model_catalog()


def test_fetch_anthropic_no_key_serves_catalog_without_client(env_keys, catalog_cache, monkeypatch):
    """No ANTHROPIC_API_KEY -> the bundled catalog is served and NO client is built
    (the OpenAI SDK rejects empty credentials), even with OPENAI_API_KEY present —
    the OpenAI key is never sent to Anthropic."""
    env_keys.setenv("OPENAI_API_KEY", "sk-openai-should-not-leak")
    inits: list = []
    _patch_module_openai(monkeypatch, runner, _FakeClient(model_ids=["should-not-appear"]), inits)
    stages: list = []
    models = runner.fetch_openai_models(ANTHROPIC_URL, progress_cb=stages.append, auto_start=False)
    assert models == runner.load_anthropic_model_catalog()
    assert inits == []  # no doomed probe / no empty-credential SDK error
    assert any("ANTHROPIC_API_KEY" in s for s in stages)


def test_fetch_anthropic_never_sends_openai_key(env_keys, catalog_cache, monkeypatch):
    env_keys.setenv("OPENAI_API_KEY", "sk-openai-xxx")
    env_keys.setenv("ANTHROPIC_API_KEY", "sk-ant-yyy")
    client = _FakeClient(model_ids=["claude-opus-5-5"])
    inits: list = []
    _patch_module_openai(monkeypatch, runner, client, inits)
    runner.fetch_openai_models(ANTHROPIC_URL, api_key="", auto_start=False)
    assert inits[0]["api_key"] == "sk-ant-yyy"


def test_fetch_openai_cloud_still_uses_openai_key(env_keys, catalog_cache, monkeypatch):
    """Isolation holds in the other direction: the OpenAI cloud root keeps the
    OPENAI_API_KEY chain and never picks up ANTHROPIC_API_KEY."""
    env_keys.setenv("OPENAI_API_KEY", "sk-openai-zzz")
    env_keys.setenv("ANTHROPIC_API_KEY", "sk-ant-zzz")
    client = _FakeClient(model_ids=["gpt-6-sol"])
    inits: list = []
    _patch_module_openai(monkeypatch, runner, client, inits)
    models = runner.fetch_openai_models("https://api.openai.com/v1", api_key="", auto_start=False)
    assert models == ["gpt-6-sol"]
    assert inits[0]["api_key"] == "sk-openai-zzz"


# --- D. run_openai_compatible_batch (Claude as Model A/B) ------------------------------------------

def test_batch_anthropic_missing_key_raises_clear_error(env_keys, catalog_cache, monkeypatch):
    env_keys.setenv("OPENAI_API_KEY", "sk-openai-xxx")  # must NOT stand in
    inits: list = []
    _patch_module_openai(monkeypatch, runner, _FakeClient(), inits)
    items = [{"id": "1", "prompt": "hi"}]
    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
        runner.run_openai_compatible_batch(ANTHROPIC_URL, "claude-opus-5-5", items, api_key="")
    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
        runner.run_openai_compatible_batch(ANTHROPIC_URL, "claude-opus-5-5", items)  # default "local"
    assert inits == []  # failed fast, before any client construction


def test_batch_anthropic_uses_env_key_and_completes(env_keys, catalog_cache, monkeypatch):
    env_keys.setenv("ANTHROPIC_API_KEY", "sk-ant-batch")
    client = _FakeClient(chat_handler=lambda **kw: _resp("Bonjour"))
    inits: list = []
    _patch_module_openai(monkeypatch, runner, client, inits)
    results = runner.run_openai_compatible_batch(
        ANTHROPIC_URL, "claude-sonnet-5-5", [{"id": "1", "prompt": "salut"}], api_key=""
    )
    assert inits[0]["base_url"] == ANTHROPIC_URL
    assert inits[0]["api_key"] == "sk-ant-batch"
    assert results[0]["answer"] == "Bonjour"
    assert results[0]["error"] == ""
    assert results[0]["tokens"] == 5


# --- E. _create_completion compatibility (strict-gateway strip ladder) -------------------------------

def test_rejected_strippable_params_detection():
    e = _APIError("Unsupported parameter: 'frequency_penalty' is not supported with this model.", 400)
    assert runner._rejected_strippable_params(e) == {"frequency_penalty"}
    e = _APIError("rate limit exceeded", 429)
    assert runner._rejected_strippable_params(e) == set()
    # Ladder-owned params are never "strippable" here (renamed/dropped by their own fixes).
    e = _APIError("Unsupported parameter: 'max_tokens'; use 'max_completion_tokens' instead.", 400)
    assert runner._rejected_strippable_params(e) == set()
    e = _APIError("Unsupported parameter: 'temperature' does not support 0.0", 400)
    assert runner._rejected_strippable_params(e) == set()
    # 5xx never qualifies.
    e = _APIError("Unsupported parameter: 'stream_options'", 500)
    assert runner._rejected_strippable_params(e) == set()


def _stream_client(handler):
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=handler)))


def test_create_completion_strips_rejected_stream_options():
    """Anthropic-style 400 naming 'stream_options' -> stripped once, retried, success."""
    seen: list[dict] = []

    def handler(**kw):
        seen.append(kw)
        if "stream_options" in kw:
            raise _APIError("Unsupported parameter: 'stream_options' is not supported by this endpoint.", 400)
        return iter([_chunk("Hello"), _chunk(" world")])

    resp = runner._create_completion(
        _stream_client(handler), "claude-sonnet-5-5", [{"role": "user", "content": "hi"}],
        256, 0.0, False, on_chunk=lambda n: None,
    )
    assert resp.choices[0].message.content == "Hello world"
    assert "stream_options" in seen[0]           # the first attempt did send it
    assert all("stream_options" not in kw for kw in seen[1:])  # stripped + never resent
    assert len(seen) == 2


def test_create_completion_strips_rejected_chat_template_kwargs():
    """Non-streaming + thinking: a 400 naming 'chat_template_kwargs' strips the extra body."""
    seen: list[dict] = []

    def handler(**kw):
        seen.append(kw)
        eb = kw.get("extra_body")
        if isinstance(eb, dict) and "chat_template_kwargs" in eb:
            raise _APIError("Unexpected value(s): chat_template_kwargs is not supported.", 400)
        return _resp("Claude says hi")

    resp = runner._create_completion(
        _stream_client(handler), "claude-opus-5-5", [{"role": "user", "content": "hi"}],
        256, 0.0, True,
    )
    assert resp.choices[0].message.content == "Claude says hi"
    eb0 = seen[0].get("extra_body")
    assert isinstance(eb0, dict) and "chat_template_kwargs" in eb0  # first attempt had it
    assert all(
        not (isinstance(kw.get("extra_body"), dict) and "chat_template_kwargs" in kw["extra_body"])
        for kw in seen[1:]
    )
    assert len(seen) == 2  # inner strip fires first — the outer ladder stays a backstop


def test_create_completion_max_tokens_rename_ladder_intact():
    """The Anthropic-flavored 'max_tokens' 400 still rides the dedicated rename ladder."""
    seen: list[dict] = []

    def handler(**kw):
        seen.append(kw)
        if "max_tokens" in kw:
            raise _APIError("max_tokens is not supported with this model; use max_completion_tokens.", 400)
        return _resp("renamed ok")

    resp = runner._create_completion(
        _stream_client(handler), "claude-opus-5-5", [{"role": "user", "content": "hi"}],
        512, 0.0, False,
    )
    assert resp.choices[0].message.content == "renamed ok"
    assert "max_completion_tokens" in seen[-1] and "max_tokens" not in seen[-1]


def test_create_completion_unnamed_400_propagates_without_retry_loop():
    """A 4xx naming nothing strippable is re-raised (bounded calls — no infinite loop)."""
    calls: list[dict] = []

    def handler(**kw):
        calls.append(kw)
        raise _APIError("Unsupported parameter: 'response_format' is not supported here.", 400)

    with pytest.raises(_APIError):
        runner._create_completion(
            _stream_client(handler), "claude-sonnet-5-5", [{"role": "user", "content": "hi"}],
            256, 0.0, False,
        )
    # Outer non-streaming ladder: full + one no-think retry, then the error surfaces.
    assert len(calls) == 2


def test_create_completion_plain_anthropic_success():
    client = _FakeClient(chat_handler=lambda **kw: _resp("plain success"))
    resp = runner._create_completion(
        client, "claude-sonnet-5-5", [{"role": "user", "content": "hi"}], 256, 0.0, True
    )
    assert resp.choices[0].message.content == "plain success"
    assert len(client.calls) == 1  # no rejections -> no ladder steps


# --- F. Judge routing: core.judge + core.eval_judge ---------------------------------------------------

def test_call_judge_model_never_swaps_model_on_404(env_keys, catalog_cache, monkeypatch):
    """No OpenAI 404 fallback chain: a Claude model error propagates as-is."""
    calls: list[dict] = []

    def handler(**kw):
        calls.append(kw)
        raise _APIError("404 model_not_found: The model claude-opus-5-5 does not exist", 404)

    client = _FakeClient(chat_handler=handler)
    with pytest.raises(_APIError):
        cj.call_judge_model(client, "claude-opus-5-5", [{"role": "user", "content": "hi"}])
    assert len(calls) == 1  # exactly one attempt, same model
    assert calls[0]["model"] == "claude-opus-5-5"


def test_call_judge_model_degrades_response_format_rejection(env_keys, catalog_cache):
    calls: list[dict] = []

    def handler(**kw):
        calls.append(kw)
        if "response_format" in kw:
            raise _APIError("400 response_format is not supported", 400)
        return _resp('{"score": 8, "reason": "solid"}')

    client = _FakeClient(chat_handler=handler)
    resp, model, note = cj.call_judge_model(client, "claude-haiku-5-5", [{"role": "user", "content": "x"}])
    assert resp is not None and model == "claude-haiku-5-5" and note is None
    assert len(calls) == 2 and "response_format" not in calls[1]


def test_evaluate_single_pair_anthropic_success(env_keys, catalog_cache, monkeypatch):
    inits: list = []
    verdict_json = '{"score_a": 9, "score_b": 4, "winner": "B", "reason": "clearer answer"}'
    client = _FakeClient(chat_handler=lambda **kw: _resp(verdict_json))
    _patch_judge_openai(monkeypatch, client, inits)
    v = cj.evaluate_single_pair_anthropic(
        "sk-ant-j", "claude-opus-5-5", "p", "", "ansA", "ansB", seed=7, reason_lang="en"
    )
    assert inits[0]["base_url"] == runner.ANTHROPIC_BASE_URL
    assert inits[0]["api_key"] == "sk-ant-j"
    assert v["judge_model"] == "claude-opus-5-5"  # never rewritten (no deprecation routing)
    assert v["judge_kind"] == "cloud"
    assert v["judge_base_url"] == runner.ANTHROPIC_BASE_URL
    assert {"score_base", "score_gguf", "winner", "reason"} <= set(v)
    assert 1 <= v["score_base"] <= 10 and 1 <= v["score_gguf"] <= 10  # _coerce_score clamps
    assert client.calls[0]["model"] == "claude-opus-5-5"
    assert client.calls[0].get("response_format") == {"type": "json_object"}


def test_evaluate_single_pair_anthropic_env_key_fallback(env_keys, catalog_cache, monkeypatch):
    env_keys.setenv("ANTHROPIC_API_KEY", "sk-ant-env-judge")
    inits: list = []
    client = _FakeClient(chat_handler=lambda **kw: _resp('{"score_a": 5, "score_b": 5, "winner": "TIE", "reason": "r"}'))
    _patch_judge_openai(monkeypatch, client, inits)
    cj.evaluate_single_pair_anthropic("", "claude-sonnet-5-5", "p", "", "a", "b")
    assert inits[0]["api_key"] == "sk-ant-env-judge"


def test_evaluate_single_pair_anthropic_missing_key_raises(env_keys, catalog_cache, monkeypatch):
    _patch_judge_openai(monkeypatch, _FakeClient(), [])
    with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
        cj.evaluate_single_pair_anthropic("", "claude-opus-5-5", "p", "", "a", "b")


def test_evaluate_single_pair_anthropic_missing_model_raises(env_keys, catalog_cache, monkeypatch):
    _patch_judge_openai(monkeypatch, _FakeClient(), [])
    with pytest.raises(ValueError, match="Claude model"):
        cj.evaluate_single_pair_anthropic("sk-ant-x", "", "p", "", "a", "b")


def _anthropic_cfg(**kw) -> ej.JudgeConfig:
    defaults = dict(
        source=ej.JUDGE_SOURCE_CLOUD,
        model="claude-sonnet-5-5",
        api_key="sk-ant-loop",
        base_url=runner.ANTHROPIC_BASE_URL,
        lang="en",
    )
    defaults.update(kw)
    return ej.JudgeConfig(**defaults)


def test_cloud_judge_loop_anthropic_pairwise(env_keys, catalog_cache, monkeypatch):
    inits: list = []
    client = _FakeClient(chat_handler=lambda **kw: _resp('{"score_a": 7, "score_b": 8, "winner": "A", "reason": "ok"}'))
    _patch_judge_openai(monkeypatch, client, inits)
    work = [{"id": "1", "prompt": "p", "reference": "", "ans_a": "a", "ans_b": "b"}]
    verdicts, errors, _notes = ej._cloud_judge_loop(
        _anthropic_cfg(), ej.KIND_PAIRWISE, work, "claude-sonnet-5-5",
        label_a="Model A", label_b="Model B", stop_check=lambda: False, progress_cb=None,
    )
    assert not errors
    assert verdicts["1"]["judge_model"] == "claude-sonnet-5-5"
    assert verdicts["1"]["judge_kind"] == "cloud"
    assert verdicts["1"]["judge_base_url"] == runner.ANTHROPIC_BASE_URL
    assert inits and all(kw["base_url"] == runner.ANTHROPIC_BASE_URL for kw in inits)
    assert all(kw["api_key"] == "sk-ant-loop" for kw in inits)


def test_cloud_judge_loop_anthropic_pointwise(env_keys, catalog_cache, monkeypatch):
    inits: list = []
    client = _FakeClient(chat_handler=lambda **kw: _resp('{"score": 8, "reason": "solid"}'))
    _patch_judge_openai(monkeypatch, client, inits)
    work = [{"id": "1", "prompt": "p", "reference": "", "ans_a": "a", "ans_b": ""}]
    verdicts, errors, _notes = ej._cloud_judge_loop(
        _anthropic_cfg(), ej.KIND_POINTWISE, work, "claude-sonnet-5-5",
        label_a="Model A", label_b="", stop_check=lambda: False, progress_cb=None,
    )
    assert not errors
    assert verdicts["1"]["score"] == 8
    assert verdicts["1"]["judge_base_url"] == runner.ANTHROPIC_BASE_URL


def test_validate_judge_config_anthropic_key_isolation(env_keys, catalog_cache):
    """An anthropic-family cloud config validates against ANTHROPIC_API_KEY only."""
    env_keys.setenv("OPENAI_API_KEY", "sk-openai-only")
    cfg = _anthropic_cfg(api_key="")
    with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
        ej._validate_judge_config(cfg, ej.MODE_AB)
    # With the Anthropic key present, validation passes even WITHOUT any OpenAI key.
    env_keys.setenv("ANTHROPIC_API_KEY", "sk-ant-ok")
    ej._validate_judge_config(cfg, ej.MODE_AB)  # must not raise
    # A plain OpenAI cloud config keeps the OPENAI_API_KEY contract.
    openai_cfg = ej.JudgeConfig(source=ej.JUDGE_SOURCE_CLOUD, model="gpt-6-sol", api_key="", lang="en")
    ej._validate_judge_config(openai_cfg, ej.MODE_AB)  # OPENAI_API_KEY is set above
    env_keys.delenv("OPENAI_API_KEY")
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        ej._validate_judge_config(openai_cfg, ej.MODE_AB)


# --- G. Preset availability (static guards) -------------------------------------------------------------

def test_app_model_selector_has_anthropic_preset():
    src = APP_PY.read_text(encoding="utf-8")
    assert '"Anthropic (Claude)": ANTHROPIC_BASE_URL' in src  # preset_urls entry
    assert "from core.runner import" in src and "ANTHROPIC_BASE_URL" in src
    assert "anthropic_api_key" in src  # sidebar override field + init_session_state seed
    assert 'st.switch_page("pages/2_Eval_Lab.py")' in src  # renamed routing (cutover guard mirror)


def test_app_sidebar_offers_anthropic_key_management():
    src = APP_PY.read_text(encoding="utf-8")
    assert "Anthropic API Key" in src
    assert '_save_env_var("ANTHROPIC_API_KEY"' in src


def test_arena_judge_picker_offers_anthropic_provider():
    src = ARENA_PY.read_text(encoding="utf-8")
    assert '"openai", "anthropic"' in src  # the cloud provider selector options
    assert "Anthropic (Claude)" in src
    assert "cloud_provider" in src  # picker contract + _judge_entry routing
    assert "evaluate_single_pair_anthropic" in src
    assert "load_anthropic_model_catalog" in src  # offline Claude list in the picker
    assert "ANTHROPIC_BASE_URL" in src


def test_eval_lab_maps_anthropic_picker_and_tier2():
    src = EVAL_PY.read_text(encoding="utf-8")
    assert 'picker.get("cloud_provider")' in src  # judge panel mapping
    assert "eval2_tier2_provider_" in src  # Tier-2 model-card analyzer provider selector
    assert "ANTHROPIC_BASE_URL" in src
    assert "load_anthropic_model_catalog" in src


def test_sidebar_nav_css_enlarges_page_links():
    src = APP_PY.read_text(encoding="utf-8")
    assert "_SIDEBAR_NAV_CSS" in src
    assert '[data-testid="stSidebarNav"]' in src
    assert "font-size: 1.08rem" in src
    assert "font-weight: 600" in src
    assert "st.markdown(_SIDEBAR_NAV_CSS" in src  # injected at module top (first paint); ordering + idempotency pinned by tests/test_first_paint_css.py


def test_env_example_documents_anthropic_key():
    txt = (BASE_DIR / ".env.example").read_text(encoding="utf-8")
    assert "ANTHROPIC_API_KEY" in txt
