"""Phase-3 hardening regression tests (cross-audit fix package, items 7-9).

Offline unit coverage for the Phase-3 hardening wave (2026-12-22), fully
hermetic — no external network (the telemetry endpoint binds 127.0.0.1
loopback only), no model execution, no HF access, and the project ``.env`` /
``runs/`` / profile cache are never touched (everything is redirected to
``tmp_path``):

* ``app._save_env_var``      — atomic ``.env`` rewrite: update / remove, the
  temp-file + ``os.replace`` swap, and ``os.replace`` failure preserving the
  original ``.env`` + ``os.environ`` with NO temp file left behind.
* Anthropic credential isolation — the sidebar Custom API Key
  (``api_custom_key``) can never reach ``api.anthropic.com``: the Anthropic
  family reads ONLY ``ANTHROPIC_API_KEY`` (runtime) and neither ``app.py``'s
  preset branch nor Eval Lab's judge-config builder falls back to the custom
  key for the Anthropic provider (static guards).
* ``core.telemetry``         — direct port-0 bind (no probe-then-rebind
  TOCTOU), ``OSError`` bind failure degrades to ``""``, and the served
  endpoint carries NO CORS header (strictly local same-origin banner).
* ``core.eval_runs``         — ``_rmtree_with_retry`` exponential backoff,
  ``delete_run`` recording failures in ``failures_out`` instead of raising,
  and ``delete_all`` CONTINUING past a locked run (failure reported, count
  excludes it, unrelated folders untouched).
* ``core.judge``             — ``_sanitize_judge_catalog`` drops non-dict /
  model-less / duplicate entries and coerces corrupt scoring fields; a
  malformed catalog degrades ``recommend_judge_model`` gracefully.
* ``core.eval_judge``        — ``_cloud_judge_loop`` pre-validates the cloud
  credential and raises a localized TR/EN ``ValueError`` BEFORE any OpenAI
  client is constructed.
* ``core.analysis`` / ``core.eval_report`` — ``md_escape_cell`` idempotence
  and end-to-end Markdown table escaping (a ``|`` in run data can never
  break the exported table).
* ``core.hardware``          — every ``read_text()`` specifies UTF-8 and the
  winreg CPU-name probe closes its registry key on EVERY path (try/finally).
* ``core.model_profiler``    — ``cache_profile`` serializes its read-modify-
  write under ``_CACHE_LOCK``; concurrent threads lose no entries.
* ``core.eval_runner``       — ``_execute_model`` forwards ``hf_token`` into
  the transformers ``run_hf_batch`` path.
"""
from __future__ import annotations

import inspect
import json
import os
import re
import shutil
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("POLARS_SKIP_CPU_CHECK", "1")

import pytest

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import core.analysis as ana
import core.eval_judge as ej
import core.eval_report as erep
import core.eval_runs as erun
import core.eval_runner as evr
import core.hardware as hw
import core.judge as cj
import core.model_profiler as mp
import core.runner as runner
import core.telemetry as tel

APP_PY = BASE_DIR / "app.py"
EVAL_PY = BASE_DIR / "pages" / "2_Eval_Lab.py"


# --- Helpers ---------------------------------------------------------------------------

def _app_module():
    """``app.py`` as a module (same lazy bridge pattern as test_eval_lab_ui).

    ``main()`` is ``__name__``-guarded, so importing app.py only runs the light
    top level (constants + defs); it reuses ``sys.modules["app"]`` once any
    page/driver import has loaded it.
    """
    mod = sys.modules.get("app")
    if mod is not None:
        return mod
    import importlib.util

    spec = importlib.util.spec_from_file_location("app", APP_PY)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["app"] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception:
        sys.modules.pop("app", None)
        raise
    return mod


@pytest.fixture
def app_mod_env(monkeypatch, tmp_path):
    """app module + hermetic ``.env`` target; the project ``.env`` is never touched.

    ``load_dotenv`` is stubbed (no ambient env reload) and every credential
    variable the tests exercise is cleared first with monkeypatch tracking, so
    direct ``os.environ`` writes inside ``_save_env_var`` are reverted at
    teardown even though monkeypatch did not perform them.
    """
    app = _app_module()
    env_file = tmp_path / ".env"
    monkeypatch.setattr(app, "ENV_FILE", env_file)
    monkeypatch.setattr(app, "load_dotenv", lambda *a, **k: None)
    for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    return app, env_file


@pytest.fixture
def clean_credential_env(monkeypatch):
    """Deterministic credential env for the Anthropic isolation tests."""
    for name in (
        "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "UNSLOTH_API_KEY", "UNSLOTH_TOKEN",
        "OLLAMA_API_KEY", "LM_STUDIO_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


# --- 1. app._save_env_var: atomic .env rewrite ------------------------------------------

def test_save_env_var_updates_existing_key_via_temp_plus_replace(app_mod_env, monkeypatch):
    """Update path: the key line is replaced in place (others kept), the write
    goes through a SAME-DIR temp file swapped with ``os.replace``, and
    ``os.environ`` mirrors the cleaned value."""
    app, env_file = app_mod_env
    env_file.write_text("OPENAI_API_KEY=old-key\nFOO=bar\n", encoding="utf-8")

    replaced: dict = {}
    real_replace = os.replace

    def rec_replace(src, dst, *args, **kwargs):
        replaced["src"], replaced["dst"] = Path(src), Path(dst)
        return real_replace(src, dst, *args, **kwargs)

    monkeypatch.setattr(os, "replace", rec_replace)
    app._save_env_var("OPENAI_API_KEY", "  new-key  ")

    assert env_file.read_text(encoding="utf-8") == "FOO=bar\nOPENAI_API_KEY=new-key\n"
    assert os.environ["OPENAI_API_KEY"] == "new-key"
    # Atomic swap: a DIFFERENT temp path was replaced onto the .env, and the
    # temp file no longer exists after the successful swap.
    assert replaced["dst"] == env_file
    assert replaced["src"] != env_file
    assert not replaced["src"].exists()
    assert list(env_file.parent.glob(".env.*.tmp")) == []


def test_save_env_var_creates_file_when_missing(app_mod_env):
    """A key saved without a pre-existing .env creates the file atomically."""
    app, env_file = app_mod_env
    app._save_env_var("ANTHROPIC_API_KEY", "sk-ant-new")
    assert env_file.read_text(encoding="utf-8") == "ANTHROPIC_API_KEY=sk-ant-new\n"
    assert os.environ["ANTHROPIC_API_KEY"] == "sk-ant-new"


def test_save_env_var_removes_key_and_environ_entry(app_mod_env):
    """Remove path: an empty value deletes the line from .env AND pops it from
    ``os.environ`` (plus the HF_TOKEN mirror pair)."""
    app, env_file = app_mod_env
    os.environ["OPENAI_API_KEY"] = "stale-key"
    env_file.write_text("OPENAI_API_KEY=stale-key\nFOO=bar\n", encoding="utf-8")
    app._save_env_var("OPENAI_API_KEY", "   ")
    assert env_file.read_text(encoding="utf-8") == "FOO=bar\n"
    assert "OPENAI_API_KEY" not in os.environ


def test_save_env_var_hf_token_mirror_pair(app_mod_env):
    """HF_TOKEN saves keep HUGGING_FACE_HUB_TOKEN in sync (set AND cleared)."""
    app, env_file = app_mod_env
    app._save_env_var("HF_TOKEN", "hf-secret")
    assert os.environ["HF_TOKEN"] == "hf-secret"
    assert os.environ["HUGGING_FACE_HUB_TOKEN"] == "hf-secret"
    app._save_env_var("HF_TOKEN", "")
    assert "HF_TOKEN" not in os.environ
    assert "HUGGING_FACE_HUB_TOKEN" not in os.environ


def test_save_env_var_replace_failure_preserves_env_and_leaves_no_temp(app_mod_env, monkeypatch):
    """``os.replace`` failure: the original .env stays fully intact, the
    exception propagates, ``os.environ`` is untouched and NO temp file is left
    behind in the .env directory."""
    app, env_file = app_mod_env
    env_file.write_text("OPENAI_API_KEY=original\n", encoding="utf-8")

    def boom(src, dst, *args, **kwargs):
        raise OSError("replace failed")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        app._save_env_var("OPENAI_API_KEY", "would-be-new")

    assert env_file.read_text(encoding="utf-8") == "OPENAI_API_KEY=original\n"
    assert list(env_file.parent.glob(".env.*.tmp")) == []
    assert "OPENAI_API_KEY" not in os.environ


# --- 2. Anthropic preset credential isolation (api_custom_key never sent) ---------------

def test_anthropic_family_never_reads_openai_or_unsloth_keys(clean_credential_env):
    """Runtime isolation: with no ANTHROPIC_API_KEY configured, the Anthropic
    family resolves to "" — the OPENAI/UNSLOTH keys (the values a stale
    sidebar Custom API Key would carry) are NEVER read for it."""
    clean_credential_env.setenv("OPENAI_API_KEY", "sk-openai-DO-NOT-LEAK")
    clean_credential_env.setenv("UNSLOTH_API_KEY", "unsloth-DO-NOT-LEAK")
    key = runner.resolve_local_api_key(
        runner.ANTHROPIC_BASE_URL, server_label="Anthropic (Claude)", explicit=""
    )
    assert key == ""
    assert "DO-NOT-LEAK" not in key


def test_anthropic_family_uses_only_its_dedicated_env_key(clean_credential_env):
    """With ANTHROPIC_API_KEY set, that is the credential the Anthropic family
    resolves — even when OPENAI_API_KEY is also present."""
    clean_credential_env.setenv("ANTHROPIC_API_KEY", "sk-ant-TEST")
    clean_credential_env.setenv("OPENAI_API_KEY", "sk-openai-NO")
    key = runner.resolve_local_api_key(
        runner.ANTHROPIC_BASE_URL, server_label="Anthropic (Claude)", explicit=""
    )
    assert key == "sk-ant-TEST"


def test_app_anthropic_preset_branch_has_no_custom_key_fallback():
    """Static guard: app.py's "Anthropic (Claude)" preset branch resolves the
    key via the dedicated ``anthropic_api_key`` field + ANTHROPIC_API_KEY and
    contains NO ``api_custom_key`` fallback (that field belongs to the LOCAL
    endpoint family only)."""
    src = APP_PY.read_text(encoding="utf-8")
    start = src.index('elif preset == "Anthropic (Claude)":')
    end = src.index("\n        else:", start)
    branch = src[start:end]
    assert "api_custom_key" not in branch
    assert "anthropic_api_key" in branch
    assert "resolve_local_api_key" in branch


def test_eval_lab_anthropic_judge_config_has_no_custom_key_fallback():
    """Static guard: pages/2_Eval_Lab.py's judge-config builder maps the
    Anthropic provider onto ANTHROPIC_BASE_URL with the picker-resolved key.
    The 2026-12-24 unified-selector refactor REMOVED the legacy endpoint
    ``JUDGE_SOURCE_LOCAL`` branch (with its ``api_custom_key`` fallback) along
    with the whole external-server mechanism — the anchor is now the GGUF
    branch, and the segment between the Anthropic branch and it must stay
    free of ``api_custom_key``."""
    src = EVAL_PY.read_text(encoding="utf-8")
    start = src.index('if provider == "anthropic":')
    end = src.index("if kind == ej.JUDGE_SOURCE_LOCAL_GGUF:", start)
    segment = src[start:end]
    assert "api_custom_key" not in segment
    assert "ANTHROPIC_BASE_URL" in segment
    # The legacy endpoint judge source is gone from the builder entirely.
    assert "ej.JUDGE_SOURCE_LOCAL\n" not in src
    assert 'kind == ej.JUDGE_SOURCE_LOCAL:' not in src


# --- 3. core.telemetry: port-0 direct bind, OSError -> "", CORS + PNA grant ----------------------

def test_telemetry_binds_directly_on_port_zero_and_serves_with_cors_pna(monkeypatch, tmp_path):
    """The server binds DIRECTLY on ("127.0.0.1", 0) — no probe-then-rebind
    TOCTOU — the OS-assigned port is read back from ``server_address``, the
    URL is a singleton, and the /metrics response carries the FULL CORS +
    Private Network Access grant.

    2026-12-23 contract flip: this test used to assert "NO CORS header —
    strictly local same-origin banner", which was the ROOT CAUSE of the
    browser-side freeze — st.iframe renders the banner in a sandboxed srcdoc
    frame whose origin is "null"/the Streamlit page origin, so the fetch to
    127.0.0.1:<port> is CROSS-ORIGIN and Chromium/Edge discard responses
    without Access-Control-Allow-Origin (+ Access-Control-Allow-Private-Network
    for the loopback PNA preflight). The dedicated header/poller suite lives in
    tests/test_cross_platform_telemetry.py (test_telemetry_server_*)."""
    captured: dict = {}
    RealServer = tel.ThreadingHTTPServer

    class _RecordingServer(RealServer):
        def __init__(self, server_address, HandlerClass):
            captured["addr"] = tuple(server_address)
            super().__init__(server_address, HandlerClass)
            captured["srv"] = self

    monkeypatch.setattr(tel, "_TELEMETRY_URL", None)
    monkeypatch.setattr(tel, "_get_static_hw", lambda ws: None)
    monkeypatch.setattr(tel, "collect_live_metrics", lambda ws: {"stub": True})
    monkeypatch.setattr(tel, "ThreadingHTTPServer", _RecordingServer)

    url = tel.ensure_telemetry_server(str(tmp_path))
    try:
        # Direct port-0 bind: the constructor received port 0, NOT a pre-probed port.
        assert captured["addr"] == ("127.0.0.1", 0)
        m = re.fullmatch(r"http://127\.0\.0\.1:(\d+)/metrics", url or "")
        assert m is not None, f"unexpected telemetry URL: {url!r}"
        assert int(m.group(1)) > 0  # OS-assigned ephemeral port read back
        # Singleton: a second call returns the SAME url without rebinding.
        assert tel.ensure_telemetry_server(str(tmp_path)) == url

        with urllib.request.urlopen(url, timeout=15) as resp:
            assert resp.status == 200
            headers = {k.lower(): v for k, v in resp.headers.items()}
            assert headers.get("content-type") == "application/json"
            # The cross-origin sandboxed iframe NEEDS both grants (2026-12-23).
            assert headers.get("access-control-allow-origin") == "*"
            assert headers.get("access-control-allow-private-network") == "true"
            assert json.loads(resp.read()) == {"stub": True}

        # The CORS + Private Network Access PREFLIGHT (what Chromium sends from
        # the sandboxed banner frame before the real GET) -> 204 + full grant.
        preflight = urllib.request.Request(url, method="OPTIONS")
        with urllib.request.urlopen(preflight, timeout=15) as resp:
            assert resp.status == 204
            headers = {k.lower(): v for k, v in resp.headers.items()}
            assert headers.get("access-control-allow-origin") == "*"
            assert "GET" in headers.get("access-control-allow-methods", "")
            assert "OPTIONS" in headers.get("access-control-allow-methods", "")
            assert headers.get("access-control-allow-headers") == "*"
            assert headers.get("access-control-allow-private-network") == "true"

        # Unknown paths -> 404, still WITH the CORS grant so the iframe's fetch
        # can READ the error instead of dying opaquely in the CORS layer.
        try:
            urllib.request.urlopen(url.replace("/metrics", "/nope"), timeout=15)
            pytest.fail("expected HTTP 404 for an unknown path")
        except urllib.error.HTTPError as exc:
            assert exc.code == 404
            low = {k.lower() for k in exc.headers}
            assert "access-control-allow-origin" in low
    finally:
        srv = captured.get("srv")
        if srv is not None:
            srv.shutdown()
            srv.server_close()


def test_telemetry_bind_oserror_degrades_to_empty_string(monkeypatch, tmp_path):
    """A failed bind (OSError: port range exhausted / permission / ...) degrades
    to an EMPTY-STRING URL — the banner's refresh JS guards an empty URL —
    instead of crashing the page render, and no URL is cached."""

    class _Unbindable:
        def __init__(self, *args, **kwargs):
            raise OSError("port range exhausted")

    monkeypatch.setattr(tel, "_TELEMETRY_URL", None)
    monkeypatch.setattr(tel, "_get_static_hw", lambda ws: None)
    monkeypatch.setattr(tel, "ThreadingHTTPServer", _Unbindable)
    assert tel.ensure_telemetry_server(str(tmp_path)) == ""
    assert tel._TELEMETRY_URL is None


# --- 4. core.eval_runs: delete retry/backoff + failures_out continuation ----------------

def test_rmtree_with_retry_succeeds_after_transient_locks(monkeypatch, tmp_path):
    """Transient PermissionError (Windows lock) is retried with EXPONENTIAL
    backoff; the run disappears once an attempt succeeds."""
    target = tmp_path / "run_retry"
    target.mkdir()
    (target / "file.txt").write_text("x", encoding="utf-8")

    real_rmtree = shutil.rmtree
    calls = {"n": 0}

    def flaky(path, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] < 3:
            raise PermissionError(13, "locked by another process", str(path))
        return real_rmtree(path)

    sleeps: list[float] = []
    monkeypatch.setattr(erun.shutil, "rmtree", flaky)
    monkeypatch.setattr(erun, "time", SimpleNamespace(sleep=sleeps.append))

    erun._rmtree_with_retry(target)
    assert calls["n"] == 3
    assert not target.exists()
    # Exponential backoff: base * 2**attempt between attempts (2 sleeps for 3 tries).
    assert sleeps == [erun._DELETE_RETRY_BASE_DELAY_SEC, erun._DELETE_RETRY_BASE_DELAY_SEC * 2]


def test_rmtree_with_retry_exhaustion_raises_last_error(monkeypatch, tmp_path):
    """Every attempt failing raises the LAST OSError after the full attempt
    budget (attempts - 1 backoff sleeps)."""
    target = tmp_path / "run_locked"
    target.mkdir()
    calls = {"n": 0}

    def always_fail(path, *args, **kwargs):
        calls["n"] += 1
        raise PermissionError(13, "locked", str(path))

    sleeps: list[float] = []
    monkeypatch.setattr(erun.shutil, "rmtree", always_fail)
    monkeypatch.setattr(erun, "time", SimpleNamespace(sleep=sleeps.append))

    with pytest.raises(PermissionError):
        erun._rmtree_with_retry(target)
    assert calls["n"] == erun._DELETE_RETRY_ATTEMPTS
    assert len(sleeps) == erun._DELETE_RETRY_ATTEMPTS - 1
    assert target.exists()


def test_delete_run_records_failure_without_raising(monkeypatch, tmp_path):
    """A stubborn locked run is recorded in ``failures_out`` (string path) and
    NEVER crashes the caller; the directory survives."""
    d = tmp_path / "run_stubborn"
    d.mkdir()

    def always_fail(path, *args, **kwargs):
        raise OSError("device busy")

    monkeypatch.setattr(erun.shutil, "rmtree", always_fail)
    monkeypatch.setattr(erun, "_DELETE_RETRY_BASE_DELAY_SEC", 0.001)

    fails: list = []
    erun.delete_run(d, failures_out=fails)  # must NOT raise
    assert fails == [str(d)]
    assert d.exists()


def test_delete_run_missing_directory_is_noop(tmp_path):
    """A missing run directory is a silent no-op (nothing recorded)."""
    fails: list = []
    erun.delete_run(tmp_path / "run_ghost", failures_out=fails)
    assert fails == []


def test_delete_all_continues_past_locked_run(monkeypatch, tmp_path):
    """``delete_all`` keeps iterating across a stubborn locked run: the failed
    path lands in ``failures_out``, the returned count excludes it, the other
    runs are deleted and non-``run_`` folders are never touched."""
    runs = tmp_path / "runs"
    runs.mkdir()
    dirs = {}
    for name in ("run_a", "run_b", "run_c"):
        d = runs / name
        d.mkdir()
        (d / "meta.json").write_text("{}", encoding="utf-8")
        dirs[name] = d
    other = runs / "notes"
    other.mkdir()

    real_rmtree = shutil.rmtree

    def selective(path, *args, **kwargs):
        if Path(path) == dirs["run_b"]:
            raise PermissionError(13, "locked", str(path))
        return real_rmtree(path)

    monkeypatch.setattr(erun.shutil, "rmtree", selective)
    monkeypatch.setattr(erun, "_DELETE_RETRY_BASE_DELAY_SEC", 0.001)

    fails: list = []
    removed = erun.delete_all(runs, failures_out=fails)

    assert removed == 2  # run_a + run_c; the locked run is NOT counted
    assert fails == [str(dirs["run_b"])]
    assert not dirs["run_a"].exists()
    assert not dirs["run_c"].exists()
    assert dirs["run_b"].exists()
    assert other.exists()  # non-run_ prefix untouched


# --- 5. core.judge: _sanitize_judge_catalog + malformed-catalog survival -----------------

def test_sanitize_judge_catalog_drops_coerces_and_preserves_extras():
    """Non-dict / model-less / duplicate entries are DROPPED; corrupt scoring
    fields are COERCED to safe types; extra curation fields survive."""
    raw = [
        "not-a-dict",
        None,
        42,
        {},
        {"model": "   "},
        {"model": " gpt-judge "},
        {"model": "gpt-judge", "latency_rank": 99},  # duplicate id -> dropped
        {
            "model": "claude-judge",
            "reasoning_tier": " STRONG ",
            "cost_profile": "Budget",
            "latency_rank": "fast",       # corrupt -> 0
            "context_k": None,            # corrupt -> 0
            "json_rank": "7",             # coercible -> 7
            "curation": {"kept": True},   # extra field preserved as-is
        },
    ]
    out = cj._sanitize_judge_catalog(raw)
    assert [e["model"] for e in out] == ["gpt-judge", "claude-judge"]

    first = out[0]
    assert (first["reasoning_tier"], first["cost_profile"]) == ("", "")
    assert (first["latency_rank"], first["context_k"], first["json_rank"]) == (0, 0, 0)

    second = out[1]
    assert second["reasoning_tier"] == "strong"
    assert second["cost_profile"] == "budget"
    assert second["latency_rank"] == 0
    assert second["context_k"] == 0
    assert second["json_rank"] == 7
    assert second["curation"] == {"kept": True}


def test_sanitize_judge_catalog_non_list_inputs():
    """A non-list ``catalog`` (str / None / dict) degrades to []."""
    assert cj._sanitize_judge_catalog("garbage") == []
    assert cj._sanitize_judge_catalog(None) == []
    assert cj._sanitize_judge_catalog({"catalog": []}) == []


def test_recommend_judge_model_survives_malformed_catalog(monkeypatch):
    """A corrupt catalog never crashes the recommender: it degrades to the
    documented empty-catalog fallback (no exception, empty model id)."""
    monkeypatch.setattr(cj, "_load_judge_data", lambda: {"catalog": "not-a-list"})
    out = cj.recommend_judge_model()
    assert out["model"] == ""
    assert out["catalog_model"] == ""
    assert out["equivalents"] == []
    assert out["price_label"]

    monkeypatch.setattr(cj, "_load_judge_data", lambda: {"catalog": [1, 2, {"model": ""}]})
    out2 = cj.recommend_judge_model()
    assert out2["model"] == ""


# --- 6. core.eval_judge: _cloud_judge_loop missing-key ValueError (TR/EN) ----------------

def _boom_openai(*args, **kwargs):
    raise AssertionError("OpenAI client must NOT be constructed on the missing-key path")


@pytest.mark.parametrize("lang,expect_en", [("tr", False), ("en", True)])
def test_cloud_judge_loop_missing_anthropic_key_raises_localized_value_error(
    monkeypatch, lang, expect_en
):
    """Defense-in-depth: a direct ``_cloud_judge_loop`` caller without an
    ANTHROPIC_API_KEY gets a localized TR/EN ValueError BEFORE any OpenAI
    client is constructed (no opaque SDK error on the first judge call)."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(ej, "OpenAI", _boom_openai)
    cfg = ej.JudgeConfig(
        source=ej.JUDGE_SOURCE_CLOUD,
        model="claude-sonnet-4-5",
        api_key="",
        base_url=ej.ANTHROPIC_BASE_URL,
        lang=lang,
    )
    with pytest.raises(ValueError) as ei:
        ej._cloud_judge_loop(
            cfg, ej.KIND_PAIRWISE, [], "claude-sonnet-4-5",
            label_a="A", label_b="B", stop_check=lambda: False, progress_cb=None,
        )
    msg = str(ei.value)
    assert "ANTHROPIC_API_KEY" in msg
    if expect_en:
        assert "Missing API key" in msg
        assert "eksik" not in msg
    else:
        assert "eksik" in msg
        assert "Missing API key" not in msg


def test_cloud_judge_loop_missing_openai_key_mentions_openai_env(monkeypatch):
    """The OpenAI family validates against OPENAI_API_KEY (never the Anthropic
    env var) with the same pre-client localized error."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(ej, "OpenAI", _boom_openai)
    cfg = ej.JudgeConfig(
        source=ej.JUDGE_SOURCE_CLOUD,
        model="gpt-4o",
        api_key="",
        base_url="https://api.openai.com/v1",
        lang="en",
    )
    with pytest.raises(ValueError) as ei:
        ej._cloud_judge_loop(
            cfg, ej.KIND_POINTWISE, [], "gpt-4o",
            label_a="A", label_b="B", stop_check=lambda: False, progress_cb=None,
        )
    assert "OPENAI_API_KEY" in str(ei.value)


def test_cloud_judge_loop_with_key_proceeds_on_empty_work(monkeypatch):
    """With a credential present the loop runs to completion (empty work ->
    empty verdicts/errors/notes); the client constructor is stubbed (offline)."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(ej, "OpenAI", lambda *a, **k: SimpleNamespace())
    cfg = ej.JudgeConfig(
        source=ej.JUDGE_SOURCE_CLOUD, model="gpt-4o", api_key="sk-test", base_url="", lang="tr"
    )
    verdicts, errors, notes = ej._cloud_judge_loop(
        cfg, ej.KIND_PAIRWISE, [], "gpt-4o",
        label_a="A", label_b="B", stop_check=lambda: False, progress_cb=None,
    )
    assert verdicts == {} and errors == {} and notes == []


# --- 7. md_escape_cell: idempotence + Markdown table escaping -----------------------------

def test_md_escape_cell_escapes_pipes_idempotently():
    assert ana.md_escape_cell("a|b") == "a\\|b"
    assert ana.md_escape_cell("|") == "\\|"
    assert ana.md_escape_cell("a||b") == "a\\|\\|b"
    assert ana.md_escape_cell("") == ""
    assert ana.md_escape_cell(3) == "3"
    assert ana.md_escape_cell(None) == "None"
    for sample in [
        "a|b", "|", "a||b", r"already\|escaped", "no-pipes", "", 3, None,
        "x|y|z", "lead|", "|trail", "pipe|in|every|slot",
    ]:
        once = ana.md_escape_cell(sample)
        # Idempotence: escaping an already-escaped cell changes nothing.
        assert ana.md_escape_cell(once) == once, f"not idempotent for {sample!r}"
        # Every pipe in the output is backslash-escaped.
        assert once.count("|") == once.count("\\|")


def test_build_report_markdown_escapes_table_cells():
    """core.analysis renders table rows through md_escape_cell: pipes in the
    row data become ``\\|`` so the Markdown table structure survives."""
    md = ana.build_report_markdown(
        title="T", label_a="A", label_b="B", judge_model="jm", judge_lang="tr",
        summary={"state": "no_judge", "lines": ["nota"]},
        table_rows=[("Score|A", "x|y", "z"), ("plain", "1", "2")],
    )
    assert r"| Score\|A | x\|y | z |" in md
    assert "| plain | 1 | 2 |" in md
    assert "| | A | B |" in md  # header row intact


def test_eval_report_markdown_escapes_row_label_pipes(tmp_path):
    """End-to-end (eval_report): a question id containing a pipe is escaped in
    the exported row label and the row still has exactly 3 cells."""
    report = erep.RunReport(
        run_dir=tmp_path,
        run_id="run_pipe_test",
        mode="single",
        meta={"model_a": {"label": "alpha"}},
        rows=[
            {"id": "q|1", "test_type": "closed_qa", "score_model_a": 7},
            {"id": "q2", "test_type": "open_qa", "score_model_a": None},  # skipped
        ],
        judge_info={},
    )
    md = erep.build_report_markdown(report, judge_lang="tr")
    assert r"[q\|1] (closed_qa)" in md
    row = next(ln for ln in md.splitlines() if r"[q\|1]" in ln)
    parts = re.split(r"(?<!\\)\|", row)
    assert len(parts) == 5  # 4 UNESCAPED pipes -> 3 cells + edge empties
    assert parts[1].strip() == "[q\\|1] (closed_qa)"
    assert parts[2].strip() == "7"


# --- 8. core.hardware: read_text encoding + winreg CloseKey -------------------------------

def test_hardware_every_read_text_specifies_utf8():
    """Phase-3: no bare ``read_text()`` remains in core/hardware.py — every
    call pins ``encoding=\"utf-8\"`` (locale-independent decoding)."""
    src = (BASE_DIR / "core" / "hardware.py").read_text(encoding="utf-8")
    assert ".read_text()" not in src
    assert src.count(".read_text(") == src.count('.read_text(encoding="utf-8"')


def test_detect_cpu_name_source_guards_registry_key():
    """Static guard: the winreg probe closes the key in a ``finally`` block."""
    fn_src = inspect.getsource(hw._detect_cpu_name)
    assert "finally:" in fn_src
    assert "winreg.CloseKey(key)" in fn_src


@pytest.mark.skipif(sys.platform != "win32", reason="winreg is Windows-only")
def test_detect_cpu_name_closes_registry_key_when_query_raises(monkeypatch):
    """QueryValueEx failing must STILL close the registry handle (try/finally);
    the broad except then degrades to the platform fallback."""
    import winreg

    closed: list = []
    fake_key = object()
    monkeypatch.setattr(winreg, "OpenKey", lambda *a, **k: fake_key)

    def _boom(key, sub):
        raise OSError("query failed")

    monkeypatch.setattr(winreg, "QueryValueEx", _boom)
    monkeypatch.setattr(winreg, "CloseKey", lambda k: closed.append(k))

    name = hw._detect_cpu_name()  # must not propagate the OSError
    assert closed == [fake_key]
    assert isinstance(name, str) and name


@pytest.mark.skipif(sys.platform != "win32", reason="winreg is Windows-only")
def test_detect_cpu_name_closes_registry_key_on_success(monkeypatch):
    """The happy path also closes the handle and returns the cleaned name."""
    import winreg

    closed: list = []
    fake_key = object()
    monkeypatch.setattr(winreg, "OpenKey", lambda *a, **k: fake_key)
    monkeypatch.setattr(
        winreg, "QueryValueEx", lambda k, sub: ("  Intel(R) Core(TM) i7-9750H CPU @ 2.60GHz  ", 1)
    )
    monkeypatch.setattr(winreg, "CloseKey", lambda k: closed.append(k))

    name = hw._detect_cpu_name()
    assert name == "Intel(R) Core(TM) i7-9750H CPU @ 2.60GHz"
    assert closed == [fake_key]


# --- 9. core.model_profiler: cache_profile lock safety ------------------------------------

def test_cache_profile_lock_exists_and_wraps_the_cycle():
    """Static guard: ``_CACHE_LOCK`` is a real lock and ``cache_profile`` runs
    its load -> mutate -> save cycle under it."""
    assert isinstance(mp._CACHE_LOCK, type(threading.Lock()))
    fn_src = inspect.getsource(mp.cache_profile)
    assert "_CACHE_LOCK" in fn_src
    assert "with _CACHE_LOCK:" in fn_src


def test_cache_profile_concurrent_writes_lose_no_entries(tmp_path):
    """12 threads x 6 unique profiles racing on ONE cache file: with the lock
    serializing the read-modify-write, every entry survives (no lost updates)."""
    path = tmp_path / "profiles.json"
    n_threads, per_thread = 12, 6
    start = threading.Barrier(n_threads)
    errors: list[BaseException] = []

    def worker(tid: int) -> None:
        try:
            start.wait(timeout=30)
            for i in range(per_thread):
                mp.cache_profile({"model_id": f"m{tid}_{i}", "family": "test"}, path)
        except BaseException as exc:  # noqa: BLE001 - surfaced via assert below
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(t,), daemon=True) for t in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)

    assert not errors, f"worker threads raised: {errors!r}"
    assert all(not t.is_alive() for t in threads)
    cache = mp.load_profile_cache(path)
    assert len(cache) == n_threads * per_thread
    for tid in range(n_threads):
        for i in range(per_thread):
            assert f"m{tid}_{i}" in cache


# --- 10. core.eval_runner: hf_token forwarding into run_hf_batch ---------------------------

def test_execute_model_forwards_hf_token_to_run_hf_batch(monkeypatch, tmp_path):
    """The transformers (type == "hf") branch forwards the session ``hf_token``
    into ``run_hf_batch`` so gated/private repos download on this path too."""
    captured: dict = {}

    def fake_run_hf_batch(**kwargs):
        captured.update(kwargs)
        return [{"id": "q1", "answer": "ok"}]

    monkeypatch.setattr(evr, "run_hf_batch", fake_run_hf_batch)
    rows = evr._execute_model(
        {"type": "hf", "value": "org/gated-model"},
        [{"id": "q1", "prompt": "Hello", "reference": "", "rule": None}],
        role="model_a",
        gen=evr.GenerationConfig(),
        stop_check=lambda: False,
        server_bin=None,
        models_dir=tmp_path,
        hf_token="HF-TOKEN-SECRET",
        progress_cb=None,
        download_cb=None,
    )
    assert rows == [{"id": "q1", "answer": "ok"}]
    assert captured.get("hf_token") == "HF-TOKEN-SECRET"
    assert captured.get("model_id_or_path") == "org/gated-model"


def test_execute_model_hf_branch_source_forwards_token():
    """Static guard: ``_execute_model`` passes ``hf_token=hf_token`` through."""
    fn_src = inspect.getsource(evr._execute_model)
    assert "hf_token=hf_token" in fn_src
