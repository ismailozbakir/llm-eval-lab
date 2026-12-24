from __future__ import annotations

import gc
import json
import logging
import os
import re
import socket
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.request
import urllib.error
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable
from urllib.parse import urlsplit


# --- Lazy heavy-ML imports (cold-start tasks, 2026-12-23) ------------------------
# ``torch`` + ``transformers`` (plus the ``Auto*``/``Stopping*`` classes resolved
# from them) used to be imported at module top and accounted for ~12 s of the
# ~14 s cold ``import app`` — pure startup latency for libraries the first paint
# never touches. Pass 2 (same day) moved ``openai`` (~1.8 s) and the
# ``huggingface_hub`` classes (``HfApi`` / ``hf_hub_url``) onto the same
# pattern. They are now resolved lazily:
#
#   * the module attributes below STAY DEFINED (``None`` until first use) so the
#     test fixture's ``monkeypatch.setattr(runner, "torch", stub)``-style
#     patching (tests/test_runner.py::stub_ml_dependencies) and the
#     ``setattr(runner, "HfApi"/"OpenAI", fake)`` helpers keep working — and the
#     sys.modules stubs that fixture installs are picked up on first resolve;
#   * every call site goes through ``_use_torch()`` / ``_use_transformers()`` /
#     ``_use_hf_classes()`` / ``_use_hf_hub()`` / ``_use_openai()`` /
#     ``_cancel_stopping_criteria_cls()``, which import on demand, NEVER clobber
#     an already-patched global, and cache the result on the module global (one
#     import per process at most);
#   * ``snapshot_download`` / ``HF_HUB_CACHE`` stay function-local imports —
#     tests patch them on the ``huggingface_hub`` module itself, which a local
#     ``from huggingface_hub import ...`` picks up at call time.
torch = None  # lazy — _use_torch(); kept as a module attr for test patching
transformers = None  # lazy — _use_transformers()
AutoConfig = None  # lazy — _use_hf_classes()
AutoTokenizer = None  # lazy — _use_hf_classes()
AutoModelForCausalLM = None  # lazy — _use_hf_classes()
StoppingCriteria = None  # lazy — _use_hf_classes()
StoppingCriteriaList = None  # lazy — _use_hf_classes()
OpenAI = None  # lazy — _use_openai(); kept as a module attr for test patching
HfApi = None  # lazy — _use_hf_hub(); kept as a module attr for test patching
hf_hub_url = None  # lazy — _use_hf_hub(); kept as a module attr for test patching


def _use_torch():
    """Return the module-global ``torch``, importing the real module on first use.

    Honours monkeypatched globals (tests stub ``runner.torch``): a non-None
    value is returned as-is and never overwritten.

    On Windows the DLL search path is hardened first (``core.hardware``
    owns the single implementation): a LATE ``import torch`` resolves torch's
    native deps through the Windows DLL search path and can die with
    ``FileNotFoundError: Could not find module '...\\torch\\lib\\
    libtorch_global_deps.so'`` — an ``OSError``, not an ``ImportError`` — when
    ``torch/lib`` was never registered. ``_ensure_torch_dll_path`` no-ops when
    torch is already imported or stubbed, so the test fixtures that inject
    ``sys.modules["torch"]`` pay nothing.
    """
    global torch
    if torch is None:
        try:  # single source of truth lives in core.hardware (no import cycle)
            from core.hardware import _ensure_torch_dll_path

            _ensure_torch_dll_path()
        except Exception:
            pass  # the DLL hint is best-effort; a failed import must not hide torch
        import torch as _torch

        torch = _torch
    return torch


def _use_transformers():
    """Return the module-global ``transformers`` module, lazily imported."""
    global transformers
    if transformers is None:
        import transformers as _tf

        transformers = _tf
    return transformers


def _use_hf_classes():
    """Materialize the lazily-imported ``transformers`` class globals.

    Fills ONLY the attributes that are still ``None`` — a value installed via
    ``monkeypatch.setattr(runner, ...)`` in tests is never clobbered. Idempotent
    and cheap after the first call (five ``is None`` checks).
    """
    global AutoConfig, AutoTokenizer, AutoModelForCausalLM, StoppingCriteria, StoppingCriteriaList
    if (
        AutoConfig is None
        or AutoTokenizer is None
        or AutoModelForCausalLM is None
        or StoppingCriteria is None
        or StoppingCriteriaList is None
    ):
        tf = _use_transformers()
        if AutoConfig is None:
            AutoConfig = tf.AutoConfig
        if AutoTokenizer is None:
            AutoTokenizer = tf.AutoTokenizer
        if AutoModelForCausalLM is None:
            AutoModelForCausalLM = tf.AutoModelForCausalLM
        if StoppingCriteria is None:
            StoppingCriteria = tf.StoppingCriteria
        if StoppingCriteriaList is None:
            StoppingCriteriaList = tf.StoppingCriteriaList


def _use_openai():
    """Return the module-global ``OpenAI``, importing the real class on first use.

    Honours monkeypatched globals (tests patch ``runner.OpenAI`` — the
    ``_patch_module_openai`` helpers in tests/test_anthropic_integration.py and
    the stub_ml_dependencies fixture): a non-None value is returned as-is and
    never overwritten.
    """
    global OpenAI
    if OpenAI is None:
        from openai import OpenAI as _OpenAI

        OpenAI = _OpenAI
    return OpenAI


def _use_hf_hub():
    """Materialize the lazily-imported ``huggingface_hub`` class globals.

    Fills ONLY the attributes that are still ``None`` — ``monkeypatch.setattr(
    runner, "HfApi", fake)``-style patching (tests/test_runner.py) is never
    clobbered. Call sites read the bare module globals at CALL time, so a
    patched fake wins; idempotent and cheap after the first call.
    """
    global HfApi, hf_hub_url
    if HfApi is None or hf_hub_url is None:
        import huggingface_hub as _hub

        if HfApi is None:
            HfApi = _hub.HfApi
        if hf_hub_url is None:
            hf_hub_url = _hub.hf_hub_url


logger = logging.getLogger(__name__)

_THINK_CLOSED_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_THINK_OPEN_RE = re.compile(r"<think>.*$", re.DOTALL)

_IS_WINDOWS = sys.platform == "win32"
_NO_WINDOW_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0) if _IS_WINDOWS else 0
_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class _ServerDied(RuntimeError):
    """Raised when llama-server exits early during startup."""


from core.exceptions import DownloadCancelled, RunStopped  # N8: tek paylasilan tanim
from core.version import user_agent  # dynamic "llm-eval-lab/<version>" UA (v0.2.0 bump)


REQUIRED_ITEM_KEYS = ("id", "prompt")


def _format_bytes(num_bytes: int | float) -> str:
    """Format byte count into human-readable MB or GB."""
    val = max(0.0, float(num_bytes))
    gb = val / (1024 ** 3)
    if gb >= 1.0:
        return f"{gb:.2f} GB"
    mb = val / (1024 ** 2)
    return f"{mb:.1f} MB"


def _format_eta(seconds: float) -> str:
    """Format remaining seconds into human-readable units (h, m, s)."""
    if seconds < 0 or not seconds < float("inf"):
        return "unknown"
    total_seconds = max(0, int(round(seconds)))
    hours, rem = divmod(total_seconds, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}h {minutes:02d}m {secs:02d}s"
    if minutes > 0:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


_UNSUPPORTED_ARCH_HINTS = (
    "embedding", "bert", "roberta", "electra", "deberta", "xlm",
    "clip", "siglip", "whisper", "wav2vec", "vit", "swin", "detr",
    "sequenceclassification", "tokenclassification", "questionanswering",
)


def _format_hf_exception(model_id_or_path: str, exc: Exception) -> RuntimeError:
    """Convert raw Hugging Face Hub / Transformers errors into clear user-facing guidance."""
    msg = str(exc)
    low = msg.lower()
    if "404" in low or "repository not found" in low or "entry not found" in low:
        return RuntimeError(
            f"Model '{model_id_or_path}' was not found on Hugging Face Hub. "
            "Please check the repository ID or local folder path."
        )
    if "401" in low or "403" in low or "gated" in low or "restricted" in low or "authorized list" in low:
        return RuntimeError(
            f"Access Denied for '{model_id_or_path}' (Gated Model).\n\n"
            f"To use this model:\n"
            f"1. Visit https://huggingface.co/{model_id_or_path} and accept the license agreement.\n"
            f"2. Enter your Hugging Face token (`hf_...`) in the **left sidebar** and click **Save Token**.\n\n"
            f"Or try an open-access model that requires no approval, such as `Qwen/Qwen2.5-0.5B-Instruct`."
        )
    if "unrecognized configuration class" in low or "is not supported for this model" in low:
        return RuntimeError(
            f"Incompatible Model Architecture: '{model_id_or_path}' does not support text generation (Causal LM). "
            "Please choose a generative model such as `Qwen/Qwen3-8B` or `Qwen/Qwen2.5-0.5B-Instruct`."
        )
    return RuntimeError(f"Failed to load/download '{model_id_or_path}': {msg}")


def _validate_causal_lm_config(model_id_or_path: str, local_only: bool = False) -> None:
    """Fail fast before downloading weights if the repo is an embedding or non-generative model."""
    _use_hf_classes()  # lazy transformers (cold-start task): materialize AutoConfig
    cfg = None
    try:
        cfg = AutoConfig.from_pretrained(model_id_or_path, local_files_only=True)
    except Exception:
        if not local_only:
            try:
                cfg = AutoConfig.from_pretrained(model_id_or_path, local_files_only=False)
            except Exception:
                return
    if cfg is None:
        return

    archs = [a.lower() for a in (getattr(cfg, "architectures", None) or [])]
    model_type = str(getattr(cfg, "model_type", "")).lower()

    if archs and any(a.endswith("forcausallm") or "lmheadmodel" in a for a in archs):
        return

    if any(hint in model_type for hint in _UNSUPPORTED_ARCH_HINTS) or any(
        any(hint in a for hint in _UNSUPPORTED_ARCH_HINTS) for a in archs
    ):
        arch_label = ", ".join(getattr(cfg, "architectures", None) or [model_type or "unknown"])
        raise RuntimeError(
            f"Incompatible Model Architecture: '{model_id_or_path}' ({arch_label}) is an embedding or "
            "non-generative model and cannot generate text.\n\n"
            "Please select a text-generation (Causal LM) model such as `Qwen/Qwen3-8B` or `Qwen/Qwen2.5-0.5B-Instruct`."
        )


# One-time warning latch for _streamlit_has_pending_rerun (2026-12-22 audit):
# when the installed Streamlit exposes NEITHER queue attribute, Stop polling is
# silently dead — surface it once per process instead of on every poll.
_NO_SCRIPT_REQUESTS_WARNED = False


def _streamlit_has_pending_rerun() -> bool:
    """Return True if Streamlit queued a rerun (e.g., user clicked Stop).

    Streamlit 1.68 renamed the private ``ScriptRunContext._script_requests``
    queue to the public ``script_requests`` field; BOTH are polled so Stop
    keeps working across versions (polling only the private attribute silently
    disabled Stop polling on 1.68+). When neither attribute exists — a future
    rename or a non-Streamlit caller — a one-time ``logger.warning`` fires and
    polling degrades to "no pending rerun".
    """
    global _NO_SCRIPT_REQUESTS_WARNED
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        ctx = get_script_run_ctx()
        if ctx is None:
            return False
        req = getattr(ctx, "script_requests", None) or getattr(ctx, "_script_requests", None)
        if req is None:
            if not _NO_SCRIPT_REQUESTS_WARNED:
                _NO_SCRIPT_REQUESTS_WARNED = True
                logger.warning(
                    "Streamlit ScriptRunContext exposes neither 'script_requests' nor "
                    "'_script_requests'; Stop-rerun polling is disabled for this session."
                )
            return False
        state = getattr(req, "_state", None)
        return str(state).endswith("RERUN") if state is not None else False
    except Exception:
        return False


def make_stop_check(stop_event) -> Callable[[], bool]:
    """Public stop predicate for UI pages.

    Combines an explicit threading.Event with a queued Streamlit rerun check:
    when the user clicks Stop while the script thread is blocked inside a long
    run, Streamlit only queues a rerun; polling that queue makes Stop take
    effect immediately instead of waiting for the next script run.
    """
    def _check() -> bool:
        try:
            if stop_event is not None and stop_event.is_set():
                return True
        except Exception:
            pass
        return _streamlit_has_pending_rerun()
    return _check


def _size_sidecar_path(dest: Path) -> Path:
    """Sidecar file holding the verified byte count of a downloaded artifact."""
    return dest.with_name(dest.name + ".size")


def _write_size_sidecar(dest: Path, size: int) -> None:
    """Record the verified size of ``dest`` right after promoting its .part file."""
    try:
        _size_sidecar_path(dest).write_text(f"{int(size)}", encoding="utf-8")
    except OSError:
        logger.warning("Could not write size sidecar for %s", dest)


def _read_size_sidecar(dest: Path) -> int | None:
    """Return the sidecar-recorded size of ``dest``, or None when absent/unparsable."""
    try:
        return int(_size_sidecar_path(dest).read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None


def _downloaded_file_is_stale(dest: Path, expected_size: int) -> bool:
    """True when an existing download must be re-fetched instead of reused.

    Cache hits are validated against the ``<dest>.size`` sidecar written
    post-promotion (the verified byte count): a mismatch against the file's
    own size — or against the manifest ``expected_size`` when it reports one —
    means the cached artifact is stale/truncated and gets re-downloaded.
    Sidecar-less caches (written by older versions) keep the legacy rule: the
    on-disk size must equal the manifest size whenever the manifest reports
    one.
    """
    try:
        actual = dest.stat().st_size
    except OSError:
        return True
    recorded = _read_size_sidecar(dest)
    if recorded is not None:
        if recorded != actual:
            logger.warning(
                "Cached file '%s' (on-disk %d bytes) disagrees with its .size sidecar "
                "(%d); re-downloading.", dest.name, actual, recorded,
            )
            return True
        if expected_size > 0 and recorded != expected_size:
            logger.warning(
                "Cached file '%s' (%d bytes) disagrees with the manifest size (%d); "
                "re-downloading.", dest.name, actual, expected_size,
            )
            return True
        return False
    return expected_size > 0 and actual != expected_size


def _ensure_hf_model_cached(
    repo_id: str,
    hf_token: str | None = None,
    progress_cb: Callable[[str, float], None] | None = None,
    download_cb: Callable[[str, float], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> Path:
    """Download HF repo files with real-time progress + instant stop/cancel cleanup."""
    # huggingface_hub stays lazy (cold-start task): HfApi/hf_hub_url resolve via
    # the module-global placeholder pattern (so ``setattr(runner, "HfApi", fake)``
    # test patching works), while snapshot_download/HF_HUB_CACHE stay function-
    # local — tests patch them on the huggingface_hub module itself.
    _use_hf_hub()
    from huggingface_hub import snapshot_download
    from huggingface_hub.constants import HF_HUB_CACHE

    cb = progress_cb or download_cb
    tok = (hf_token or os.getenv("HF_TOKEN") or "").strip() or None

    def _aborted() -> bool:
        return bool(should_stop and should_stop()) or _streamlit_has_pending_rerun()

    if _aborted():
        raise DownloadCancelled("Model download cancelled by user.")

    if Path(repo_id).exists():
        return Path(repo_id)

    try:
        local_dir = snapshot_download(repo_id=repo_id, token=tok, local_files_only=True)
        return Path(local_dir)
    except Exception:
        pass

    if cb is not None:
        cb(f"Fetching file manifest for {repo_id}...", 0.02)

    api = HfApi(token=tok)
    try:
        info = api.model_info(repo_id=repo_id, files_metadata=True)
    except Exception as exc:
        raise _format_hf_exception(repo_id, exc) from exc

    siblings = getattr(info, "siblings", None) or []
    repo_files: list[tuple[str, int]] = []
    for sib in siblings:
        fname = getattr(sib, "rfilename", None)
        if fname:
            repo_files.append((fname, int(getattr(sib, "size", 0) or 0)))

    if not repo_files:
        raise RuntimeError(f"No downloadable files found in repository `{repo_id}`.")

    repo_files.sort(key=lambda x: x[1])
    commit_sha = getattr(info, "sha", None) or "main"
    repo_cache_dir = Path(HF_HUB_CACHE) / f"models--{repo_id.replace('/', '--')}"
    snapshot_dir = repo_cache_dir / "snapshots" / commit_sha
    refs_dir = repo_cache_dir / "refs"
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    refs_dir.mkdir(parents=True, exist_ok=True)

    headers = {"User-Agent": user_agent()}
    if tok:
        headers["Authorization"] = f"Bearer {tok}"

    total_files = len(repo_files)
    for idx, (filename, expected_size) in enumerate(repo_files, start=1):
        if _aborted():
            raise DownloadCancelled("Model download cancelled by user.")

        dest_path = snapshot_dir / filename
        if dest_path.exists() and not _downloaded_file_is_stale(dest_path, expected_size):
            continue

        dest_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_file = dest_path.with_name(dest_path.name + ".part")
        tmp_file.unlink(missing_ok=True)

        file_url = hf_hub_url(repo_id=repo_id, filename=filename, revision=commit_sha)
        file_prefix = f"[{idx}/{total_files}] " if total_files > 1 else ""
        if cb is not None:
            cb(
                f"{file_prefix}Downloading {repo_id} ({filename}) | 0.0 MB / {_format_bytes(expected_size)} | -- MB/s | ETA -- | 0.0%",
                (idx - 1) / total_files,
            )

        req = urllib.request.Request(file_url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=60) as resp, tmp_file.open("wb") as out:
                total_bytes = int(resp.headers.get("Content-Length", 0)) or expected_size
                downloaded = 0
                t_start = time.monotonic()
                last_ui = 0.0

                while True:
                    if _aborted():
                        raise DownloadCancelled("Model download cancelled by user.")
                    chunk = resp.read(512 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
                    downloaded += len(chunk)

                    now = time.monotonic()
                    if now - last_ui >= 0.35:
                        elapsed = max(now - t_start, 0.001)
                        speed = downloaded / elapsed
                        eta_str = _format_eta((total_bytes - downloaded) / speed) if total_bytes > 0 and speed > 0 else "--"

                        if total_bytes > 0:
                            pct = min(100.0, (downloaded / total_bytes) * 100.0)
                            msg = (
                                f"{file_prefix}Downloading {repo_id} ({filename}) | "
                                f"{_format_bytes(downloaded)} / {_format_bytes(total_bytes)} | "
                                f"{_format_bytes(speed)}/s | ETA {eta_str} | {pct:.1f}%"
                            )
                            frac = ((idx - 1) + downloaded / total_bytes) / total_files
                        else:
                            msg = f"{file_prefix}Downloading {repo_id} ({filename}) | {_format_bytes(downloaded)} | {_format_bytes(speed)}/s"
                            frac = 0.25
                        last_ui = now
                        if cb is not None:
                            cb(msg, frac)

                if _aborted():
                    raise DownloadCancelled("Model download cancelled by user.")

            # Size integrity (2026-12-22 audit): a short read must never be
            # promoted into the snapshot cache — delete the .part and fail
            # loudly instead of poisoning every later cache hit with a
            # truncated file.
            if expected_size > 0 and downloaded != expected_size:
                tmp_file.unlink(missing_ok=True)
                raise RuntimeError(
                    f"Truncated download: {repo_id}/{filename} is reported as "
                    f"{expected_size} bytes on the Hub but only {downloaded} arrived. "
                    "The partial .part file was removed; please retry the download."
                )

            tmp_file.replace(dest_path)
            _write_size_sidecar(dest_path, downloaded)
            if cb is not None:
                cb(f"{file_prefix}Completed {filename} | 100.0%", idx / total_files)
        except BaseException:
            tmp_file.unlink(missing_ok=True)
            raise

    (refs_dir / "main").write_text(commit_sha, encoding="utf-8")
    if cb is not None:
        cb(f"Model {repo_id} ready (100.0%).", 1.0)
    return snapshot_dir


def list_hf_gguf_files(repo_id: str, hf_token: str | None = None) -> list[tuple[str, int]]:
    """Return sorted list of (filename, size_bytes) for .gguf files in a Hugging Face repo."""
    clean_id = (repo_id or "").strip()
    if not clean_id or "/" not in clean_id or Path(clean_id).exists():
        return []
    _use_hf_hub()  # lazy huggingface_hub; test-patchable module global

    tok = (hf_token or os.getenv("HF_TOKEN") or "").strip() or None
    api = HfApi(token=tok)
    info = api.model_info(repo_id=clean_id, files_metadata=True)
    siblings = getattr(info, "siblings", None) or []
    ggufs: list[tuple[str, int]] = []
    for sib in siblings:
        fname = getattr(sib, "rfilename", None)
        if fname and fname.lower().endswith(".gguf"):
            ggufs.append((fname, int(getattr(sib, "size", 0) or 0)))
    ggufs.sort(key=lambda x: x[1])
    return ggufs


def ensure_hf_gguf_downloaded(
    repo_id: str,
    filename: str,
    models_dir: Path,
    hf_token: str | None = None,
    progress_cb: Callable[[str, float], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> Path:
    """Download a single .gguf file from Hugging Face Hub directly into local models_dir."""
    _use_hf_hub()  # lazy huggingface_hub; test-patchable module global

    tok = (hf_token or os.getenv("HF_TOKEN") or "").strip() or None

    def _aborted() -> bool:
        return bool(should_stop and should_stop()) or _streamlit_has_pending_rerun()

    if _aborted():
        raise DownloadCancelled("GGUF download cancelled by user.")

    models_dir.mkdir(parents=True, exist_ok=True)
    local_name = Path(filename).name
    dest_path = models_dir / local_name
    if dest_path.exists():
        try:
            actual_size = dest_path.stat().st_size
        except OSError:
            actual_size = -1
        recorded = _read_size_sidecar(dest_path)
        if recorded is not None and recorded != actual_size:
            # The sidecar says the verified size changed underneath us:
            # stale cache hit -> re-download (2026-12-22 audit).
            logger.warning(
                "Cached GGUF '%s' (on-disk %d bytes) disagrees with its .size "
                "sidecar (%d); re-downloading.", local_name, actual_size, recorded,
            )
        elif actual_size > 0:
            if progress_cb is not None:
                progress_cb(f"Using cached GGUF: {local_name}", 1.0)
            return dest_path

    tmp_file = dest_path.with_name(dest_path.name + ".part")
    tmp_file.unlink(missing_ok=True)

    file_url = hf_hub_url(repo_id=repo_id.strip(), filename=filename)
    headers = {"User-Agent": user_agent()}
    if tok:
        headers["Authorization"] = f"Bearer {tok}"

    if progress_cb is not None:
        progress_cb(f"Downloading {local_name} from {repo_id} | Starting... | 0.0%", 0.02)

    req = urllib.request.Request(file_url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=60) as resp, tmp_file.open("wb") as out:
            total_bytes = int(resp.headers.get("Content-Length", 0))
            downloaded = 0
            t_start = time.monotonic()
            last_ui = 0.0

            while True:
                if _aborted():
                    raise DownloadCancelled("GGUF download cancelled by user.")
                chunk = resp.read(512 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                downloaded += len(chunk)

                now = time.monotonic()
                if now - last_ui >= 0.35:
                    elapsed = max(now - t_start, 0.001)
                    speed = downloaded / elapsed
                    eta_str = _format_eta((total_bytes - downloaded) / speed) if total_bytes > 0 and speed > 0 else "--"

                    if total_bytes > 0:
                        pct = min(100.0, (downloaded / total_bytes) * 100.0)
                        msg = (
                            f"Downloading {local_name} | "
                            f"{_format_bytes(downloaded)} / {_format_bytes(total_bytes)} | "
                            f"{_format_bytes(speed)}/s | ETA {eta_str} | {pct:.1f}%"
                        )
                        frac = downloaded / total_bytes
                    else:
                        msg = f"Downloading {local_name} | {_format_bytes(downloaded)} | {_format_bytes(speed)}/s"
                        frac = 0.25
                    last_ui = now
                    if progress_cb is not None:
                        progress_cb(msg, frac)

            if _aborted():
                raise DownloadCancelled("GGUF download cancelled by user.")

        # Size integrity (2026-12-22 audit): Content-Length promised more than
        # arrived -> never promote the .part; delete it and fail loudly.
        if total_bytes > 0 and downloaded != total_bytes:
            tmp_file.unlink(missing_ok=True)
            raise RuntimeError(
                f"Truncated download: {repo_id}/{local_name} is reported as "
                f"{total_bytes} bytes but only {downloaded} arrived. The partial "
                ".part file was removed; please retry the download."
            )

        tmp_file.replace(dest_path)
        _write_size_sidecar(dest_path, downloaded)
        if progress_cb is not None:
            progress_cb(f"Downloaded {local_name} to models/ | 100.0%", 1.0)
        return dest_path
    except BaseException:
        tmp_file.unlink(missing_ok=True)
        raise


_SPLIT_GGUF_RE = re.compile(r"^(?P<base>.+)-(?P<part>\d{5})-of-(?P<total>\d{5})\.gguf$", re.IGNORECASE)
_AUX_GGUF_HINTS = ("mmproj", "dflash", "projector", "draft")


def _is_auxiliary_gguf(filename: str) -> bool:
    low = Path(filename).name.lower()
    return any(h in low for h in _AUX_GGUF_HINTS)


def _group_gguf_entries(items: list[tuple[str, int]]) -> list[dict]:
    """Filter out mmproj/draft files and merge multi-part (-00001-of-00002) GGUFs into single entries."""
    singles: list[dict] = []
    splits: dict[str, dict] = {}

    for fpath, sz in items:
        fname = Path(fpath).name
        if _is_auxiliary_gguf(fname):
            continue
        m = _SPLIT_GGUF_RE.match(fname)
        if m:
            base_key = f"{Path(fpath).parent.as_posix()}/{m.group('base')}".lstrip("./")
            part_no = int(m.group("part"))
            total_parts = int(m.group("total"))
            grp = splits.setdefault(
                base_key,
                {
                    "display_name": f"{m.group('base')}.gguf ({total_parts} parts)",
                    "parts": {},
                    "total_parts": total_parts,
                    "size_bytes": 0,
                },
            )
            grp["parts"][part_no] = fpath
            grp["size_bytes"] += max(0, int(sz))
        else:
            singles.append({
                "primary": fpath,
                "all_files": [fpath],
                "display_name": fname,
                "size_bytes": max(0, int(sz)),
            })

    merged: list[dict] = list(singles)
    for grp in splits.values():
        ordered_parts = [grp["parts"][k] for k in sorted(grp["parts"].keys())]
        if 1 in grp["parts"] and len(ordered_parts) == grp["total_parts"]:
            merged.append({
                "primary": grp["parts"][1],
                "all_files": ordered_parts,
                "display_name": grp["display_name"],
                "size_bytes": grp["size_bytes"],
            })
        else:
            # #13: eksik parcali gruplar sessizce kaybolmasin
            missing = [k for k in range(1, grp["total_parts"] + 1) if k not in grp["parts"]]
            logger.warning(
                "Skipping incomplete multi-part GGUF '%s': missing part(s) %s of %d.",
                grp["display_name"], missing, grp["total_parts"],
            )

    merged.sort(key=lambda x: x["size_bytes"])
    return merged


def discover_gguf_models(models_dir: str | Path = "models") -> list[Path]:
    p = Path(models_dir)
    if not p.exists():
        return []
    return sorted(p.glob("*.gguf"), key=lambda item: item.name.lower())


def gguf_file_info(gguf_path: str | Path) -> dict[str, Any]:
    """Public GGUF info: parameter_count (raw), size_gb, size_label.

    Used by the Arena local-judge model list (2026-12-20) for strength sorting
    and hardware-fit hints; header read is <1ms.
    """
    p = Path(gguf_path)
    if not p.exists():
        return {"parameter_count": 0, "size_gb": 0.0, "size_label": "—"}
    meta = _read_gguf_metadata(p)
    size_bytes = p.stat().st_size
    return {
        "parameter_count": int(meta.get("general.parameter_count") or 0),
        "size_gb": round(size_bytes / 1e9, 1),
        "size_label": _format_bytes(size_bytes),
    }


_DTYPE_DISPLAY_MAP: dict[str, str] = {
    "bfloat16": "BF16",
    "torch.bfloat16": "BF16",
    "float16": "FP16",
    "torch.float16": "FP16",
    "half": "FP16",
    "float32": "FP32",
    "torch.float32": "FP32",
    "float8_e4m3fn": "FP8",
    "float8_e5m2": "FP8",
    "int8": "INT8",
    "int4": "INT4",
}


def _read_safetensors_dtype(folder: Path) -> str:
    """Read tensor dtype directly from the first .safetensors header in folder (offline, instant)."""
    import struct

    st_files = sorted(folder.glob("*.safetensors"))
    if not st_files:
        return ""
    try:
        with st_files[0].open("rb") as f:
            hdr_len_bytes = f.read(8)
            if len(hdr_len_bytes) < 8:
                return ""
            hdr_len = struct.unpack("<Q", hdr_len_bytes)[0]
            if hdr_len <= 0 or hdr_len > 10_000_000:
                return ""
            hdr = json.loads(f.read(hdr_len).decode("utf-8", errors="ignore"))
        counts: dict[str, int] = {}
        for k, meta in hdr.items():
            if k == "__metadata__" or not isinstance(meta, dict):
                continue
            dt = str(meta.get("dtype") or "").upper()
            if dt:
                counts[dt] = counts.get(dt, 0) + 1
        if counts:
            top = max(counts.items(), key=lambda kv: kv[1])[0]
            return "FP16" if top == "F16" else ("FP32" if top == "F32" else top)
    except Exception:
        pass
    return ""


def _format_param_count(num_params: int | float) -> str:
    val = float(num_params)
    if val >= 1e9:
        b = val / 1e9
        return f"{b:.1f}B".replace(".0B", "B")
    if val >= 1e6:
        return f"{int(round(val / 1e6))}M"
    return ""


def _read_gguf_metadata(gguf_path: Path) -> dict[str, Any]:
    """Read key technical metadata (parameter_count, size_label, expert_count) from a GGUF header in <1ms."""
    import struct

    meta: dict[str, Any] = {}
    if not gguf_path.exists() or not gguf_path.is_file():
        return meta

    # GGUF value type sizes for scalar types
    _SCALAR_FMT: dict[int, tuple[str, int]] = {
        0: ("<B", 1),   # UINT8
        1: ("<b", 1),   # INT8
        2: ("<H", 2),   # UINT16
        3: ("<h", 2),   # INT16
        4: ("<I", 4),   # UINT32
        5: ("<i", 4),   # INT32
        6: ("<f", 4),   # FLOAT32
        7: ("<?", 1),   # BOOL
        10: ("<Q", 8),  # UINT64
        11: ("<q", 8),  # INT64
        12: ("<d", 8),  # FLOAT64
    }

    def _read_str(f) -> str:
        raw_len = f.read(8)
        if len(raw_len) < 8:
            raise EOFError
        slen = struct.unpack("<Q", raw_len)[0]
        if slen > 1_000_000:
            raise ValueError("Invalid GGUF string length")
        return f.read(slen).decode("utf-8", errors="replace")

    def _skip_or_read(f, vtype: int, keep: bool) -> Any:
        if vtype in _SCALAR_FMT:
            fmt, sz = _SCALAR_FMT[vtype]
            buf = f.read(sz)
            if len(buf) < sz:
                raise EOFError
            return struct.unpack(fmt, buf)[0] if keep else None
        if vtype == 8:  # STRING
            if keep:
                return _read_str(f)
            raw_len = f.read(8)
            if len(raw_len) < 8:
                raise EOFError
            slen = struct.unpack("<Q", raw_len)[0]
            if slen > 10_000_000:
                raise ValueError("Invalid GGUF string length")
            f.seek(slen, 1)
            return None
        if vtype == 9:  # ARRAY
            hdr = f.read(12)
            if len(hdr) < 12:
                raise EOFError
            elem_type, count = struct.unpack("<IQ", hdr)
            if elem_type in _SCALAR_FMT:
                _, sz = _SCALAR_FMT[elem_type]
                f.seek(sz * count, 1)
            else:
                for _ in range(min(count, 2_000_000)):
                    _skip_or_read(f, elem_type, False)
            return None
        raise ValueError(f"Unknown GGUF vtype {vtype}")


    wanted_suffixes = (
        "general.architecture",
        "general.parameter_count",
        "general.size_label",
        ".expert_count",
        ".expert_used_count",
    )

    try:
        with gguf_path.open("rb") as f:
            magic = f.read(4)
            if magic != b"GGUF":
                return meta
            hdr = f.read(20)
            if len(hdr) < 20:
                return meta
            version, tensor_count, kv_count = struct.unpack("<IQQ", hdr)
            if version < 2 or kv_count > 10_000:
                return meta

            for _ in range(kv_count):
                key = _read_str(f)
                vtype_buf = f.read(4)
                if len(vtype_buf) < 4:
                    break
                vtype = struct.unpack("<I", vtype_buf)[0]
                keep = any(key == s or key.endswith(s) for s in wanted_suffixes)
                val = _skip_or_read(f, vtype, keep)
                if keep and val is not None:
                    meta[key] = val

            # general.parameter_count yoksa tensör boyutlarını toplayarak hesapla
            if not meta.get("general.parameter_count") and 0 < tensor_count <= 20_000:
                total_params = 0
                for _ in range(tensor_count):
                    _read_str(f)  # tensor name
                    n_dims_buf = f.read(4)
                    if len(n_dims_buf) < 4:
                        break
                    n_dims = struct.unpack("<I", n_dims_buf)[0]
                    if n_dims > 8:
                        break
                    dims_buf = f.read(8 * n_dims)
                    if len(dims_buf) < 8 * n_dims:
                        break
                    dims = struct.unpack(f"<{n_dims}Q", dims_buf)
                    t_elems = 1
                    for d in dims:
                        t_elems *= int(d)
                    total_params += t_elems
                    f.seek(12, 1)  # ggml_type (4B) + offset (8B)
                if total_params > 0:
                    meta["general.parameter_count"] = total_params
    except Exception:
        pass

    return meta


def get_hf_model_dtype_label(repo_id_or_path: str, hf_token: str | None = None) -> str:
    """Detect tensor precision/quantization label (e.g., BF16, FP16, FP8, INT4) from local files or HF Hub."""
    raw = (repo_id_or_path or "").strip()
    if not raw:
        return ""

    cfg_data: dict[str, Any] | None = None
    snap_folder: Path | None = None
    p = Path(raw)
    if p.is_dir():
        snap_folder = p
    elif "/" in raw:
        from huggingface_hub.constants import HF_HUB_CACHE

        repo_cache = Path(HF_HUB_CACHE) / f"models--{raw.replace('/', '--')}" / "snapshots"
        if repo_cache.exists():
            snaps = [d for d in repo_cache.iterdir() if d.is_dir()]
            if snaps:
                snap_folder = max(snaps, key=lambda d: d.stat().st_mtime)

    if snap_folder is not None:
        cfg_file = snap_folder / "config.json"
        if cfg_file.exists():
            try:
                cfg_data = json.loads(cfg_file.read_text(encoding="utf-8"))
            except Exception:
                cfg_data = None

    if isinstance(cfg_data, dict):
        sub_cfgs = [
            cfg_data,
            cfg_data.get("text_config") if isinstance(cfg_data.get("text_config"), dict) else {},
            cfg_data.get("vision_config") if isinstance(cfg_data.get("vision_config"), dict) else {},
        ]
        for sub in sub_cfgs:
            q_cfg = sub.get("quantization_config")
            if isinstance(q_cfg, dict):
                q_method = str(q_cfg.get("quant_method") or "").upper()
                bits = q_cfg.get("bits")
                if q_method and bits:
                    return f"{q_method}-{bits}bit"
                if q_method:
                    return q_method
                if bits:
                    return f"INT{bits}"

        for sub in sub_cfgs:
            raw_dt = str(sub.get("torch_dtype") or sub.get("dtype") or "").strip().lower()
            if raw_dt:
                return _DTYPE_DISPLAY_MAP.get(raw_dt, raw_dt.upper())

    if snap_folder is not None:
        st_dt = _read_safetensors_dtype(snap_folder)
        if st_dt:
            return st_dt

    if "/" in raw and not p.exists():
        try:
            _use_hf_hub()  # lazy (cold-start task); test-patchable module global

            tok = (hf_token or os.getenv("HF_TOKEN") or "").strip() or None
            api = HfApi(token=tok)
            info = api.model_info(repo_id=raw)
            st_info = getattr(info, "safetensors", None)
            params = getattr(st_info, "parameters", None) if st_info else None
            if isinstance(params, dict) and params:
                top_dt = max(params.items(), key=lambda kv: int(kv[1] or 0))[0]
                up = str(top_dt).upper()
                return "FP16" if up == "F16" else ("FP32" if up == "F32" else up)
        except Exception:
            return ""

    return ""


def _dir_size_bytes(path: Path) -> int:
    total = 0
    try:
        for p in path.rglob("*"):
            if p.is_file():
                total += p.stat().st_size
    except OSError:
        pass
    return total


def _scan_ollama_models(query_low: str) -> list[dict]:
    """Scan local Ollama manifests + blobs and resolve GGUF blob paths."""
    ollama_root = Path(os.getenv("OLLAMA_MODELS") or (Path.home() / ".ollama" / "models"))
    manifests_dir = ollama_root / "manifests"
    blobs_dir = ollama_root / "blobs"
    if not manifests_dir.exists() or not blobs_dir.exists():
        return []

    found: list[dict] = []
    for mfile in manifests_dir.rglob("*"):
        if not mfile.is_file():
            continue
        try:
            rel_parts = mfile.relative_to(manifests_dir).parts
            # registry.ollama.ai / library / model_name / tag
            if len(rel_parts) >= 2:
                model_name = f"{rel_parts[-2]}:{rel_parts[-1]}"
                if rel_parts[-2] != "library" and len(rel_parts) >= 3:
                    model_name = f"{rel_parts[-3]}/{rel_parts[-2]}:{rel_parts[-1]}"
            else:
                model_name = mfile.name

            if query_low and query_low not in model_name.lower():
                continue  # bos sorgu (discover_local_models): filtre yok, hepsini ver

            manifest = json.loads(mfile.read_text(encoding="utf-8"))
            for layer in manifest.get("layers", []):
                if layer.get("mediaType") == "application/vnd.ollama.image.model":
                    digest = str(layer.get("digest", "")).replace(":", "-")
                    blob_path = blobs_dir / digest
                    if blob_path.exists() and blob_path.is_file():
                        sz = blob_path.stat().st_size
                        found.append({
                            "source_tag": "Ollama",
                            "type": "gguf",
                            "value": str(blob_path),
                            "label": f"{model_name} (Ollama)",
                            "display": f"[Ollama] {model_name} ({_format_bytes(sz)})",
                            "size_bytes": sz,
                        })
                        break
        except Exception:
            continue
    return found


def _scan_local_model_sources(project_models_dir: str | Path = "models") -> list[dict]:
    """Tum yerel model kaynaklarini SORGUSUZ tarar (oncelik: HF Cache -> models/ -> LM Studio -> Ollama).

    Her girdi: {source_tag, type ("gguf"|"hf"), value, label, display, size_bytes}.
    Cok parcali GGUF'lar _group_gguf_entries ile birlestirilir (primary = ilk parca, boyut = toplam).
    search_local_models (filtreli) ve discover_local_models (filtresiz) bunu kullanir.
    """
    results: list[dict] = []
    seen_values: set[str] = set()

    # 1A. Hugging Face Hub Cache (~/.cache/huggingface/hub)
    from huggingface_hub.constants import HF_HUB_CACHE

    hf_cache = Path(HF_HUB_CACHE)
    if hf_cache.exists():
        for repo_dir in sorted(hf_cache.glob("models--*")):
            body = repo_dir.name.removeprefix("models--")
            org, sep, repo = body.partition("--")  # #12: repo id tek "/" icerir; sonraki "--" harfi olabilir
            repo_id = f"{org}/{repo}" if sep else body
            snaps = repo_dir / "snapshots"
            if not snaps.exists():
                continue
            snap_dirs = [d for d in snaps.iterdir() if d.is_dir()]
            if not snap_dirs:
                continue
            latest_snap = max(snap_dirs, key=lambda d: d.stat().st_mtime)
            raw_ggufs = [(str(g), g.stat().st_size) for g in latest_snap.rglob("*.gguf")]
            grouped_ggufs = _group_gguf_entries(raw_ggufs)
            if grouped_ggufs:
                for grp in grouped_ggufs:
                    val = grp["primary"]
                    if val not in seen_values:
                        seen_values.add(val)
                        sz = grp["size_bytes"]
                        results.append({
                            "source_tag": "HF Cache",
                            "type": "gguf",
                            "value": val,
                            "label": grp["display_name"],
                            "display": f"[HF Cache] {repo_id} / {grp['display_name']} ({_format_bytes(sz)})",
                            "size_bytes": sz,
                        })

            elif any(latest_snap.glob("*.safetensors")) or any(latest_snap.glob("*.bin")):
                if repo_id not in seen_values:
                    seen_values.add(repo_id)
                    sz = _dir_size_bytes(latest_snap)
                    results.append({
                        "source_tag": "HF Cache",
                        "type": "hf",
                        "value": repo_id,
                        "label": repo_id,
                        "display": f"[HF Cache] {repo_id} ({_format_bytes(sz)})",
                        "size_bytes": sz,
                    })

    # 1B. Proje içi models/ dizini
    proj_dir = Path(project_models_dir)
    if proj_dir.exists():
        raw_proj = [(str(g), g.stat().st_size) for g in proj_dir.glob("*.gguf")]
        for grp in _group_gguf_entries(raw_proj):
            val = grp["primary"]
            if val not in seen_values:
                seen_values.add(val)
                sz = grp["size_bytes"]
                results.append({
                    "source_tag": "models/",
                    "type": "gguf",
                    "value": val,
                    "label": grp["display_name"],
                    "display": f"[Local models/] {grp['display_name']} ({_format_bytes(sz)})",
                    "size_bytes": sz,
                })

    # 2. LM Studio (~/.cache/lm-studio/models ve ~/.lmstudio/models)
    for lms_dir in (Path.home() / ".cache" / "lm-studio" / "models", Path.home() / ".lmstudio" / "models"):
        if not lms_dir.exists():
            continue
        raw_lms = [(str(g), g.stat().st_size) for g in lms_dir.rglob("*.gguf")]
        for grp in _group_gguf_entries(raw_lms):
            rel_str = str(Path(grp["primary"]).relative_to(lms_dir)).replace("\\", "/")
            val = grp["primary"]
            if val not in seen_values:
                seen_values.add(val)
                sz = grp["size_bytes"]
                results.append({
                    "source_tag": "LM Studio",
                    "type": "gguf",
                    "value": val,
                    "label": grp["display_name"],
                    "display": f"[LM Studio] {rel_str} ({_format_bytes(sz)})",
                    "size_bytes": sz,
                })

    # 3. Ollama (~/.ollama/models) — bos sorgu: filtre yok
    for item in _scan_ollama_models(""):
        if item["value"] not in seen_values:
            seen_values.add(item["value"])
            results.append(item)

    return results


def discover_local_models(project_models_dir: str | Path = "models") -> list[dict]:
    """Sistemde mevcut TUM modeller (sorgu filtresi yok).

    Kaynaklar: HF cache (~/.cache/huggingface/hub), proje models/, LM Studio, Ollama.
    Arena lokal-judge model listesi (2026-12-20) bu fonksiyonu kullanir;
    search_local_models ayni tarayicinin uzerine filtre ekler.
    """
    return _scan_local_model_sources(project_models_dir)


def search_local_models(query: str, project_models_dir: str | Path = "models") -> list[dict]:
    """Search local HF cache, project models/, LM Studio, and Ollama in priority order."""
    q = (query or "").strip().lower()
    if len(q) < 2:
        return []
    return [
        r for r in _scan_local_model_sources(project_models_dir)
        if q in f"{r.get('label', '')} {r.get('value', '')} {r.get('display', '')}".lower()
    ]


def free_vram() -> None:
    gc.collect()
    torch = _use_torch()  # lazy torch (cold-start task); resolves/caches the global
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def unload_local_api_model(base_url: str, model_name: str, api_key: str = "local") -> None:
    """Explicitly release GPU VRAM held by local Ollama or LM Studio after inference completes."""
    clean_url = (base_url or "").strip().rstrip("/")
    clean_model = (model_name or "").strip()
    if not clean_url or not clean_model:
        return

    # 1. Ollama: Önce keep_alive=0 dene; başarısız olursa CLI 'ollama stop' ile zorla boşalt
    if ":11434" in clean_url or "ollama" in clean_url.lower():
        root = clean_url.removesuffix("/v1")
        unloaded = False
        try:
            payload = json.dumps({"model": clean_model, "keep_alive": 0}).encode("utf-8")
            req = urllib.request.Request(
                f"{root}/api/generate",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with _NO_PROXY_OPENER.open(req, timeout=3.0) as resp:
                unloaded = resp.status == 200
        except Exception:
            unloaded = False

        if not unloaded:
            ollama_bin = shutil.which("ollama")
            if ollama_bin:
                try:
                    subprocess.run(
                        [ollama_bin, "stop", clean_model],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=5,
                        creationflags=_NO_WINDOW_FLAGS,
                    )
                except Exception:
                    pass
        return

    # 2. LM Studio: lms unload --all ile yüklü modeli GPU'dan boşalt
    if ":1234" in clean_url or "lmstudio" in clean_url.lower():
        lms_bin = _find_lms_binary()
        if lms_bin:
            try:
                subprocess.run(
                    [lms_bin, "unload", "--all"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=5,
                    creationflags=_NO_WINDOW_FLAGS,
                )
            except Exception:
                pass


def _find_lms_binary() -> str | None:
    """Locate LM Studio CLI (`lms`) on PATH or default user directory."""
    found = shutil.which("lms")
    if found:
        return found
    candidates = [
        Path.home() / ".lmstudio" / "bin" / ("lms.exe" if _IS_WINDOWS else "lms"),
        Path.home() / ".cache" / "lm-studio" / "bin" / ("lms.exe" if _IS_WINDOWS else "lms"),
    ]
    for c in candidates:
        if c.exists():
            return str(c)
    return None


# --- Unsloth / Unsloth Studio auto-start support (2026-12-21) -------------------------------
# Counterparts of the Ollama/LM Studio detection above for the third local server
# family: the `unsloth` CLI (Unsloth Studio). Official layout (unsloth.ai docs):
#   * install roots  : UNSLOTH_STUDIO_HOME > STUDIO_HOME > UNSLOTH_HOME/studio > ~/.unsloth/studio
#   * bundled server : llama.cpp checkout under ~/.unsloth (e.g. ~/.unsloth/llama.cpp/build/bin/llama-server.exe)
#   * API ports      : `unsloth run` defaults to :8000; Unsloth Studio/Desktop serves on
#                      :8888 by default and AUTO-SCANS its official range 8888–8908 when a
#                      port is busy (override via UNSLOTH_DESKTOP_PORT). The app-wide
#                      default Unsloth URL is http://127.0.0.1:8888/v1 (IPv4 loopback —
#                      2026-12-21 task: Studio's official Windows curl snippet binds
#                      http://127.0.0.1:8888/v1, while `localhost` may resolve to ::1 and
#                      get refused on Windows); :8000 stays a supported fallback.
#   * auth           : every request needs `Authorization: Bearer sk-unsloth-...`, so 401/403
#                      still count as "server alive" for probing purposes. Unauthenticated
#                      calls are BLOCKED until the user enables **Keyless API access →
#                      Chat and inference** inside Studio — hence the localized activation
#                      guide below (_UNSTHLO_STUDIO_KEYLESS_SETUP_*).

def _unsloth_studio_home() -> Path:
    """Unsloth Studio install root, mirroring the official installer priority order."""
    for env_key in ("UNSLOTH_STUDIO_HOME", "STUDIO_HOME"):
        val = os.getenv(env_key, "").strip()
        if val:
            return Path(val).expanduser()
    unsloth_home = os.getenv("UNSLOTH_HOME", "").strip()
    if unsloth_home:
        return Path(unsloth_home).expanduser() / "studio"
    return Path.home() / ".unsloth" / "studio"


def _find_unsloth_binary(home: Path | None = None) -> str | None:
    """Locate the `unsloth` CLI (Unsloth Studio) on PATH or default install dirs.

    ``home`` overrides the base directory (unit tests); the env-driven custom
    Studio root (``UNSLOTH_STUDIO_HOME`` & co.) is only consulted for the real
    home so tests stay hermetic.
    """
    found = shutil.which("unsloth")
    if found:
        return found
    base = Path(home) if home is not None else Path.home()
    exe = ".exe" if _IS_WINDOWS else ""
    venv_sub = Path("Scripts" if _IS_WINDOWS else "bin")
    candidates = [
        base / ".unsloth" / "bin" / f"unsloth{exe}",
        base / ".unsloth" / "studio" / ".venv" / venv_sub / f"unsloth{exe}",
        base / ".local" / "bin" / f"unsloth{exe}",
    ]
    if home is None:
        studio_root = _unsloth_studio_home()
        candidates += [
            studio_root / ".venv" / venv_sub / f"unsloth{exe}",
            studio_root / "bin" / f"unsloth{exe}",
        ]
    for c in candidates:
        if c.exists():
            return str(c)
    return None


def _find_unsloth_llama_server(home: Path | None = None) -> str | None:
    """Locate the llama.cpp `llama-server` binary bundled with Unsloth.

    Detection alone cannot auto-start it (``llama-server`` needs ``-m model.gguf``),
    so :func:`ensure_local_api_server` uses the result for a precise guidance
    message when the `unsloth` CLI is absent.
    """
    base = Path(home) if home is not None else Path.home()
    name = f"llama-server{'.exe' if _IS_WINDOWS else ''}"
    roots = [base / ".unsloth" / "llama.cpp", base / ".unsloth" / "studio" / "llama.cpp"]
    if home is None:
        roots.append(_unsloth_studio_home() / "llama.cpp")
    subdirs = [Path("build") / "bin", Path("build") / "bin" / "Release", Path("bin")]
    for root in roots:
        for sub in subdirs:
            p = root / sub / name
            if p.exists():
                return str(p)
    return None


def _unsloth_studio_port_candidates() -> list[int]:
    """Ports Unsloth Studio/Desktop may serve its OpenAI-compatible API on.

    Order (2026-12-21 task): ``UNSLOTH_DESKTOP_PORT`` first when set (the
    reliable signal for non-default/busy-port setups), then Studio's OFFICIAL
    auto-scan range **8888–8908** (Desktop shifts to the next port when one is
    busy), and finally ``:8000`` (``unsloth run`` default) as the last-resort
    fallback. Duplicates are dropped; the env port never appears twice.
    """
    ports: list[int] = []
    env_val = os.getenv("UNSLOTH_DESKTOP_PORT", "").strip()
    if env_val.isdigit() and 1 <= int(env_val) <= 65535:
        ports.append(int(env_val))
    for port in range(8888, 8909):  # official Studio auto-scan range, inclusive
        if port not in ports:
            ports.append(port)
    if 8000 not in ports:  # `unsloth run` default — last-resort fallback
        ports.append(8000)
    return ports


def _probe_unsloth_studio_url(exclude_url: str = "", timeout: float = 0.6) -> str | None:
    """First live Unsloth Studio OpenAI base URL (``http://<host>:PORT/v1``) or None.

    Diagnostics-only (2026-12-21): when the sidebar-configured Unsloth URL
    (e.g. the legacy ``:8000``) is dead but Studio is actually serving on its
    own active port (8888–8908 range), the user is told where the server really
    is instead of a bare "auto-start failed". 401/403 count as alive — Studio
    requires an ``sk-unsloth-…`` bearer key on every request. Hosts are probed
    IPv4-first (``127.0.0.1``): on Windows ``localhost`` may resolve to ``::1``
    while Studio binds the IPv4 loopback only.
    """
    exclude = (exclude_url or "").strip().rstrip("/")
    for port in _unsloth_studio_port_candidates():
        for host in ("127.0.0.1", "localhost"):  # IPv4 first — Windows ::1 fix
            url = f"http://{host}:{port}/v1"
            if url == exclude:
                continue
            if _unsloth_probe_alive(url, timeout=timeout):
                return url
    return None


def _unsloth_probe_alive(url: str, timeout: float = 0.6) -> bool:
    """True when ``url``/models answers 200/401/403 (Studio's auth gate counts as alive).

    Real urllib RAISES ``HTTPError`` on 4xx — the error's ``code`` is checked
    too, so an auth-gated Studio (Keyless API access OFF) still counts as a
    live endpoint even though the /models query itself will fail with 401.
    """
    probe = url if url.endswith("/models") else f"{url}/models"
    try:
        with _NO_PROXY_OPENER.open(probe, timeout=timeout) as resp:
            return resp.status in (200, 401, 403)
    except urllib.error.HTTPError as exc:
        return getattr(exc, "code", None) in (401, 403) or getattr(exc, "status", None) in (401, 403)
    except Exception:
        return False


def _is_unsloth_loopback_url(clean_url: str) -> bool:
    """Unsloth-family URL pinned to a loopback host (``localhost`` / ``127.0.0.1``)."""
    u = (clean_url or "").lower()
    return is_unsloth_family_url(u) and ("localhost" in u or "127.0.0.1" in u)


def _unsloth_endpoint_candidates(clean_url: str) -> list[str]:
    """Ordered candidate base URLs for an Unsloth-family loopback endpoint.

    Windows root cause (2026-12-21 task): Studio's official curl snippet binds
    ``http://127.0.0.1:8888/v1`` (IPv4 loopback), while ``localhost`` may
    resolve to ``::1`` first and get refused. So the IPv4-swapped configured
    URL comes FIRST, then Studio's official auto-scan range 8888–8908 (+ the
    ``:8000`` ``unsloth run`` fallback) on ``127.0.0.1``, and the configured
    URL itself is the last resort (e.g. an exotic ``::1``-bound listener).
    """
    u = (clean_url or "").strip().rstrip("/")
    cands: list[str] = []

    def _add(cand: str) -> None:
        if cand and cand not in cands:
            cands.append(cand)

    # 1) IPv4 first: `localhost` swapped to 127.0.0.1 (::1 refusal fix).
    _add(u.replace("://localhost", "://127.0.0.1", 1))
    # 2) Studio's official 8888–8908 range (+ :8000 fallback) on the IPv4 loopback.
    root = u[: -len("/v1")].rstrip("/") if u.endswith("/v1") else u
    scheme, _, _hostport = root.partition("://")
    scheme = scheme or "http"
    for port in _unsloth_studio_port_candidates():
        _add(f"{scheme}://127.0.0.1:{port}/v1")
    # 3) Last resort: the configured URL exactly as given.
    _add(u)
    return cands


def _resolve_unsloth_endpoint(
    clean_url: str,
    progress_cb: Callable[[str], None] | None = None,
    timeout: float = 0.5,
    stop_check: Callable[[], bool] | None = None,
) -> str | None:
    """First live candidate base URL for an Unsloth-family loopback endpoint.

    Probes ``/v1/models`` through :func:`_unsloth_probe_alive` (200/401/403 =
    alive — an auth-gated Studio still answers; the models query then produces
    the localized keyless guide). The IPv4 ``127.0.0.1``-swapped configured URL
    is tried FIRST (Windows ``::1`` fix), then Studio's 8888–8908 range +
    ``:8000`` fallback. Returns ``clean_url`` itself when it is the live
    endpoint, another candidate when the configured one is dead/misbound, or
    None when nothing responds.

    ``stop_check`` (2026-12-21 cancel task, convention #2 ``make_stop_check``):
    the 8888–8908 scan can take seconds when ports are filtered; between
    candidate iterations the predicate is polled and a triggered stop aborts
    the scan immediately with :class:`RunStopped` instead of probing the
    remaining ports.
    """
    for cand in _unsloth_endpoint_candidates(clean_url):
        if stop_check is not None and stop_check():
            raise RunStopped("Model listing cancelled by user.")
        if _unsloth_probe_alive(cand, timeout=timeout):
            if progress_cb is not None and cand != clean_url.rstrip("/"):
                progress_cb(f"Found the live Unsloth endpoint at {cand}")
            return cand
    return None


# --- Unsloth Studio keyless-API activation guidance (2026-12-21 UX task) --------------------
# Unsloth Studio blocks unauthenticated local API calls by default: until the user turns
# **Keyless API access → Chat and inference** ON inside the app, /v1/* refuses the request
# with 401/403 (and the port is simply dead when Studio is closed). For the whole Unsloth
# family (Studio/Desktop default :8888, `unsloth run` :8000, vLLM) the bare "could not
# connect" copy is therefore replaced by these step-by-step instructions, localized via the
# sidebar ``judge_lang`` ("tr" → Turkish, anything else → English). Pure strings →
# unit-testable; ``pages/1_Arena.py::_local_probe_error_text`` shares them (one source).

_UNSTHLO_STUDIO_KEYLESS_SETUP_TR = (
    "❌ Unsloth Studio sunucusuna bağlanılamadı ({base_url}). Yerel API erişimini açmak için Unsloth Studio içinde şu adımları izleyin:\n"
    "1. Sol menüden **Ayarlar → Uzak ve LAN (Remote & LAN)** bölümüne girin.\n"
    "2. **Keyless API access** altında **Chat and inference** seçeneğini **Açık (ON)** yapın (isteğe bağlı olarak üstteki **Start automatically** ayarını da açabilirsiniz).\n"
    "3. Ardından burada tekrar **List models** butonuna basın."
)
_UNSTHLO_STUDIO_KEYLESS_SETUP_EN = (
    "❌ Could not connect to Unsloth Studio ({base_url}). To enable local API access inside Unsloth Studio:\n"
    "1. Open **Settings → Remote & LAN** in Unsloth Studio's left sidebar.\n"
    "2. Under **Keyless API access**, turn **Chat and inference** **ON** (optionally enable **Start automatically** at the top).\n"
    "3. Return here and click **List models** again."
)

# 401/403 variant (2026-12-21 .env-key task): the endpoint IS reachable — Studio answered
# the request but REJECTED the (missing/invalid) credentials. This must be told apart from
# the dead-port copy above: the server is running, it just wants auth. Both fixes are
# offered — a real key in .env (``UNSLOTH_API_KEY``, read by resolve_local_api_key) OR the
# in-app **Keyless API access → Chat and inference** switch. Same TR/EN contract.
_UNSLOTH_STUDIO_AUTH_REJECTED_TR = (
    "❌ Unsloth Studio ({base_url}) çalışıyor ancak kimlik doğrulamayı reddetti (HTTP 401/403) — "
    "sunucu ayakta; yerel API erişimi bir anahtar istiyor. Şunlardan birini yapın:\n"
    "1. Proje kökündeki `.env` dosyasına gerçek anahtarınızı yazın: `UNSLOTH_API_KEY=...` (ardından uygulamayı yeniden başlatın), veya\n"
    "2. Unsloth Studio'da Sol Menü → **Ayarlar → Uzak ve LAN (Remote & LAN)** → **Keyless API access** altında **Chat and inference** seçeneğini **Açık (ON)** yapın.\n"
    "3. Ardından burada tekrar **List models** butonuna basın."
)
_UNSLOTH_STUDIO_AUTH_REJECTED_EN = (
    "❌ Unsloth Studio ({base_url}) is running but rejected authentication (HTTP 401/403) — "
    "the server is reachable; local API access just requires a key. Do one of the following:\n"
    "1. Put your real key in the project's `.env` file: `UNSLOTH_API_KEY=...` (then restart the app), or\n"
    "2. In Unsloth Studio open Sidebar → **Settings → Remote & LAN** and under **Keyless API access** turn **Chat and inference** **ON**.\n"
    "3. Return here and click **List models** again."
)


def unsloth_studio_setup_text(base_url: str, *, lang: str = "tr", auth_rejected: bool = False) -> str:
    """Localized step-by-step Unsloth Studio guidance for access failures (pure string).

    Two distinct failure modes (2026-12-21 .env-key task):

    * ``auth_rejected=False`` (default) — CONNECTION failure: Studio is closed or
      the port is dead, so the copy is the **Keyless API access** activation guide
      (Studio blocks unauthenticated local API calls until the user enables
      **Chat and inference** inside the app).
    * ``auth_rejected=True`` — HTTP 401/403: the server IS running at ``base_url``
      but rejected the tokenless/keyless request. The copy says so explicitly and
      offers BOTH fixes: put a real key in the project's ``.env``
      (``UNSLOTH_API_KEY``, read via :func:`resolve_local_api_key`) or enable
      **Keyless API access → Chat and inference** in Unsloth Studio.

    ``lang`` follows the sidebar ``judge_lang`` ("tr" → Turkish, anything else
    → English); an empty URL falls back to ``?`` so the copy stays readable.
    Unit-tested in ``tests/test_runner.py`` / ``tests/test_eval_lab_ui.py``.
    """
    url = str(base_url or "").strip() or "?"
    if auth_rejected:
        template = (
            _UNSLOTH_STUDIO_AUTH_REJECTED_TR
            if str(lang or "tr").strip().lower().startswith("tr")
            else _UNSLOTH_STUDIO_AUTH_REJECTED_EN
        )
    else:
        template = (
            _UNSTHLO_STUDIO_KEYLESS_SETUP_TR
            if str(lang or "tr").strip().lower().startswith("tr")
            else _UNSTHLO_STUDIO_KEYLESS_SETUP_EN
        )
    return template.format(base_url=url)


def is_unsloth_family_url(clean_url: str) -> bool:
    """True for the Unsloth family: Studio/Desktop (default :8888), `unsloth run` (:8000), vLLM.

    Shared family check (2026-12-21 UX task) so the auto-start detection in
    :func:`ensure_local_api_server`, the Unsloth error copy in
    :func:`fetch_openai_models` and the Arena ``_local_probe_error_text`` all
    agree on what counts as "Unsloth".
    """
    u = (clean_url or "").lower()
    return ":8000" in u or ":8888" in u or "unsloth" in u or "vllm" in u


# --- .env API-key resolution for local + cloud endpoints (2026-12-21 .env-key task) ------------
# The sidebar presets ("Unsloth / vLLM", "Ollama", "LM Studio", "Anthropic (Claude)") and the
# project's .env file each own a credential variable. ``resolve_local_api_key`` is the single
# source of truth: an explicit (sidebar) key wins, then the family-specific env var — app.py
# loads .env with ``load_dotenv(override=True)`` at startup, so ``os.getenv`` sees the user's
# stored keys — then the caller's ``default`` ("not-needed" for local endpoints: Ollama /
# LM Studio / Studio-with-keyless ignore the bearer token entirely). The family map is the
# ISOLATION boundary (2026-12-21 Anthropic task): each provider reads ONLY its own variable —
# ``OPENAI_API_KEY`` is never sent to api.anthropic.com and ``ANTHROPIC_API_KEY`` is never
# sent to OpenAI or a local server.

_LOCAL_API_KEY_ENV_VARS: dict[str, tuple[str, ...]] = {
    "unsloth": ("UNSLOTH_API_KEY", "UNSLOTH_TOKEN"),
    "ollama": ("OLLAMA_API_KEY",),
    "lmstudio": ("LM_STUDIO_API_KEY",),
    "anthropic": ("ANTHROPIC_API_KEY",),
}


# --- Anthropic (Claude) cloud family (2026-12-21 Anthropic task) --------------------------------
# Anthropic serves an OpenAI-compatible endpoint at https://api.anthropic.com/v1, so Claude
# models plug into the SAME machinery as the local OpenAI-compatible presets (model listing,
# ``run_openai_compatible_batch`` inference, ``_create_completion``) — with one credential
# (``ANTHROPIC_API_KEY``, resolved by the family map above; NEVER ``OPENAI_API_KEY``).

ANTHROPIC_BASE_URL = "https://api.anthropic.com/v1"

# Externalized Claude catalog (convention #8): the fallback model list lives in
# assets/anthropic_models.json (curated, editable, grounded on the official Claude model
# docs) — never hardcoded in .py. Loaded mtime-memoized with a minimal emergency fallback
# (convention #10), mirroring core/model_filter.py.
ANTHROPIC_MODELS_FILE = Path(__file__).resolve().parents[1] / "assets" / "anthropic_models.json"

# Emergency fallback ONLY (convention #10): used when the asset is missing/corrupt so the
# picker never dead-ends. The curated list above lives in the externalized asset.
_FALLBACK_ANTHROPIC_MODELS: tuple[str, ...] = (
    "claude-opus-5-5", "claude-fable-5-2", "claude-sonnet-5-5", "claude-haiku-5-5",
)

_ANTHROPIC_CATALOG_CACHE: dict[str, Any] = {"mtime": None, "models": []}


def load_anthropic_model_catalog(*, force: bool = False) -> list[str]:
    """Return the curated Claude model ids for the Anthropic OpenAI-compatible endpoint.

    Data lives OUTSIDE code per convention #8 (``assets/anthropic_models.json`` — a list of
    ``{"id": ...}`` entries or plain id strings), with an mtime-memoized cache so asset edits
    apply without a restart. Missing/corrupt assets degrade to ``_FALLBACK_ANTHROPIC_MODELS``
    with a warning log (convention #10 — never crash, never return an empty picker).

    Consumers: :func:`fetch_openai_models` (serves this catalog when ``/v1/models`` is
    unreachable or unauthenticated) and the UI judge pickers (offline Claude model list).
    """
    try:
        mtime: float | None = ANTHROPIC_MODELS_FILE.stat().st_mtime
    except OSError:
        mtime = None
    if (
        not force
        and mtime == _ANTHROPIC_CATALOG_CACHE["mtime"]
        and _ANTHROPIC_CATALOG_CACHE["models"]
    ):
        return list(_ANTHROPIC_CATALOG_CACHE["models"])

    models: list[str] = []
    try:
        payload = json.loads(ANTHROPIC_MODELS_FILE.read_text(encoding="utf-8"))
        raw = payload.get("models") if isinstance(payload, dict) else payload
        for entry in raw or []:
            mid = str((entry.get("id") if isinstance(entry, dict) else entry) or "").strip()
            if mid and mid not in models:
                models.append(mid)
    except Exception as exc:
        logger.warning(
            "assets/anthropic_models.json unavailable (%s); using the emergency Claude fallback list.",
            exc,
        )
    if not models:
        models = list(_FALLBACK_ANTHROPIC_MODELS)
    _ANTHROPIC_CATALOG_CACHE["mtime"] = mtime
    _ANTHROPIC_CATALOG_CACHE["models"] = models
    return list(models)


def local_api_key_family(base_url: str, *, server_label: str = "") -> str:
    """Return the .env credential family for an endpoint: ``anthropic`` / ``unsloth`` / ``ollama`` / ``lmstudio`` / ``""``.

    Detected from the sidebar preset ``server_label`` (e.g. "Unsloth / vLLM",
    "Ollama (Local)", "LM Studio (Local)", "Anthropic (Claude)") AND from the URL itself
    (``anthropic`` anywhere in label/URL → the Anthropic cloud family, covering
    ``api.anthropic.com``; ports :8888/:8000/``unsloth``/``vllm`` → the Unsloth family via
    :func:`is_unsloth_family_url`; :11434 → Ollama; :1234 → LM Studio), so both picker
    presets and bare/custom URLs resolve correctly. Family-less endpoints (e.g. the OpenAI
    cloud root, which ``fetch_openai_models`` wires to ``OPENAI_API_KEY`` directly) return
    ``""``. The returned family is the credential ISOLATION boundary: :func:`resolve_local_api_key`
    reads ONLY that family's env vars, so ``OPENAI_API_KEY`` can never leak to Anthropic and
    ``ANTHROPIC_API_KEY`` can never leak to OpenAI or a local server (2026-12-21 Anthropic task).
    """
    blob = f"{server_label} {base_url}".lower()
    if "anthropic" in blob:
        # Covers the "Anthropic (Claude)" preset label AND any api.anthropic.com URL
        # (checked before the local families; no substring can collide with them).
        return "anthropic"
    if "unsloth" in blob or "vllm" in blob or is_unsloth_family_url(base_url or ""):
        return "unsloth"
    if "ollama" in blob or ":11434" in blob:
        return "ollama"
    if "lm studio" in blob or "lmstudio" in blob or ":1234" in blob:
        return "lmstudio"
    return ""


def resolve_local_api_key(
    base_url: str,
    *,
    server_label: str = "",
    explicit: str = "",
    default: str = "not-needed",
) -> str:
    """Resolve the API key for an OpenAI-compatible endpoint (local families + Anthropic) from .env.

    Precedence: ``explicit`` (the sidebar's key field — Custom API Key for the local
    presets, the dedicated Anthropic key field for "Anthropic (Claude)") → the family-specific
    env var — ``UNSLOTH_API_KEY`` then ``UNSLOTH_TOKEN`` for the Unsloth family,
    ``OLLAMA_API_KEY`` for Ollama, ``LM_STUDIO_API_KEY`` for LM Studio, ``ANTHROPIC_API_KEY``
    for the Anthropic family → ``default`` (``"not-needed"``).

    Anthropic exception (2026-12-21 Anthropic task): when the family is ``anthropic`` and no
    key is configured, ``""`` is returned instead of ``default`` — Anthropic is a CLOUD
    provider where a missing key can never authenticate, so the empty string is the callers'
    "key absent" signal (warn in the UI / serve the bundled Claude catalog), never a bogus
    bearer. ``OPENAI_API_KEY`` is NEVER read for the Anthropic family and ``ANTHROPIC_API_KEY``
    is NEVER read for any other family — the family map above is the single isolation
    boundary. The picker/probe paths in ``app.py`` and ``pages/1_Arena.py`` call this so the
    ".env already has the key" case just works; :func:`fetch_openai_models` and
    :func:`run_openai_compatible_batch` apply the same resolution for empty explicit
    keys. Unit-tested in ``tests/test_runner.py`` / ``tests/test_eval_lab_ui.py`` /
    ``tests/test_anthropic_integration.py``.
    """
    explicit = (explicit or "").strip()
    if explicit:
        return explicit
    family = local_api_key_family(base_url, server_label=server_label)
    for name in _LOCAL_API_KEY_ENV_VARS.get(family, ()):
        val = (os.getenv(name) or "").strip()
        if val:
            return val
    if family == "anthropic":
        return ""  # cloud provider: "" means "no Anthropic key configured" (never a placeholder bearer)
    return default


#: Placeholder bearer for keyless LOCAL OpenAI-compatible bridges (Ollama /
#: LM Studio / Unsloth Studio keyless access / Custom endpoints ignore it).
#: The OpenAI SDK REFUSES empty credentials (``OpenAI(api_key="")`` raises
#: ``OpenAIError: Missing credentials...`` — verified on openai 3.67.0), so an
#: empty local key must never reach ``OpenAI(...)`` raw.
LOCAL_API_KEY_PLACEHOLDER = "not-needed"


def is_local_bridge_url(base_url: str) -> bool:
    """True when ``base_url`` is a LOCAL OpenAI-compatible bridge endpoint.

    The "OpenAI-Compatible API" source reaches local models through local
    bridges — the Ollama (``:11434``) / LM Studio (``:1234``) / Unsloth-vLLM
    (``:8888``/``:8000``/unsloth/vllm) credential families AND Custom URLs on
    loopback / ``.local`` LAN hosts (keyless by design). Cloud hosts (OpenAI /
    Anthropic) and generic third-party endpoints are NOT local bridges: an
    empty credential there means "not configured", never a placeholder.
    """
    url = (base_url or "").strip()
    if not url:
        return False
    family = local_api_key_family(url)
    if family:
        return family in ("ollama", "lmstudio", "unsloth")
    # Family-less endpoint: loopback / .local hosts are local bridges (the
    # Custom URL preset); cloud hosts and anything else are not.
    try:
        host = (urlsplit(url).hostname or "").lower()
    except ValueError:
        return False
    return (
        host in ("localhost", "::1")
        or host.startswith("127.")
        or host.endswith(".local")
    )


def resolve_bridge_api_key(base_url: str) -> str:
    """Credential for an "api"-spec endpoint that may be a LOCAL bridge.

    LOCAL bridge endpoints (see :func:`is_local_bridge_url`) resolve the .env
    family key (``OLLAMA_API_KEY`` / ``LM_STUDIO_API_KEY`` /
    ``UNSLOTH_API_KEY``→``UNSLOTH_TOKEN``) and fall back to
    :data:`LOCAL_API_KEY_PLACEHOLDER` — so ``OpenAI(...)`` never raises on an
    empty local key. Cloud hosts and family-less non-loopback endpoints keep
    ``""`` ("key missing" = not configured; the callers warn / degrade).
    """
    if not is_local_bridge_url(base_url):
        return ""
    return resolve_local_api_key(base_url) or LOCAL_API_KEY_PLACEHOLDER


class UnslothAuthRejectedError(RuntimeError):
    """Unsloth-family endpoint is reachable but answered HTTP 401/403 (auth rejected).

    Subclass of ``RuntimeError`` (every existing ``except`` clause keeps working) that
    additionally carries ``status_code`` + ``base_url`` so the UI (the Arena "List
    models" probe) can render the SAME 401/403 guidance the runner raises —
    :func:`unsloth_studio_setup_text` with ``auth_rejected=True`` — without duplicating
    it in the debug caption.
    """

    def __init__(self, message: str, *, status_code: int, base_url: str = ""):
        super().__init__(message)
        self.status_code = int(status_code)
        self.base_url = str(base_url or "")


def _is_unsloth_access_failure(exc: BaseException) -> bool:
    """True for the two failures the keyless guide answers: 401/403 (Studio's auth gate) or a connection-level failure.

    401/403 is exactly what Unsloth Studio returns while **Keyless API access**
    is OFF; connection-level failures (SDK ``APIConnectionError``, refused
    sockets, timeouts) mean Studio is closed/unreachable on that port. Other
    errors (5xx, malformed payloads, …) are NOT rewritten — they keep the
    generic probe message.
    """
    status = getattr(exc, "status_code", None)
    if isinstance(status, int) and status in (401, 403):
        return True
    if isinstance(exc, (ConnectionError, TimeoutError)):
        return True
    if "connect" in type(exc).__name__.lower():
        return True
    msg = str(exc).lower()
    return "connection refused" in msg or "could not connect" in msg or "failed to connect" in msg


def _purge_half_started(proc: subprocess.Popen | None) -> None:
    """Terminate an auto-started server process the user just cancelled.

    2026-12-21 cancel task: when ``ensure_local_api_server`` is aborted via
    its ``stop_check`` while the child it launched is still booting, the
    half-started orphan is purged here (convention #5 hygiene, targeted —
    the child is NOT registered in ``_ACTIVE_SERVER_PROCS``: that registry
    owns the RUN's llama-server processes, and a user's Ollama/Studio/LM
    Studio server must survive unrelated run stops).
    """
    if proc is None:
        return
    try:
        _terminate_proc(proc)
    except Exception:
        pass


def ensure_local_api_server(
    base_url: str,
    unsloth_start_cmd: str = "",
    wait_sec: float = 10.0,
    lang: str = "tr",
    stop_check: Callable[[], bool] | None = None,
) -> tuple[bool, str]:
    """Ensure local Ollama, LM Studio, or Unsloth (Studio)/vLLM server is reachable.

    Auto-start order for Unsloth (2026-12-21): user-configured command from
    **Sidebar → API Server Settings** first, then the detected `unsloth` CLI
    (``unsloth studio``); when neither can launch, the bundled llama.cpp
    server and any live Studio port (8888 / ``UNSLOTH_DESKTOP_PORT``) are
    reported so the message stays actionable.

    ``lang`` (2026-12-21 UX task) follows the sidebar ``judge_lang``: every
    Unsloth-family FAILURE additionally carries the localized step-by-step
    **Keyless API access** activation guide (:func:`unsloth_studio_setup_text`),
    because Studio blocks unauthenticated local API calls until it is enabled
    in-app. Ollama / LM Studio / custom-endpoint messages are unchanged.

    ``stop_check`` (2026-12-21 cancel task, convention #2 ``make_stop_check``):
    optional cooperative-stop predicate (backward-compatible ``None`` default).
    It is polled before the liveness HTTP probe, between the short auto-start
    wait-loop slices (0.1 s steps instead of one long sleep), and a triggered
    stop raises :class:`RunStopped` immediately — purging the half-started
    orphan server process (:func:`_purge_half_started`) when auto-start was
    initiated.
    """
    clean_url = (base_url or "").strip().rstrip("/")
    if not clean_url:
        return False, "Endpoint Base URL is empty."
    if stop_check is not None and stop_check():
        raise RunStopped("Local server auto-start cancelled by user.")

    def _is_alive() -> bool:
        probe = clean_url if clean_url.endswith("/models") else f"{clean_url}/models"
        try:
            with _NO_PROXY_OPENER.open(probe, timeout=1.5) as resp:
                return resp.status in (200, 401, 403)
        except urllib.error.HTTPError as exc:
            # Real urllib raises on 4xx: 401/403 = Studio's auth gate (Keyless
            # API access OFF) — the server IS up, so it counts as alive.
            if is_unsloth_family_url(clean_url) and (
                getattr(exc, "code", None) in (401, 403)
                or getattr(exc, "status", None) in (401, 403)
            ):
                return True
        except Exception:
            pass
        # IPv4 loopback retry (2026-12-21 task): on Windows `localhost` may
        # resolve to ::1 (refused) while the server binds 127.0.0.1 — Studio's
        # official curl snippet is literally http://127.0.0.1:8888/v1. Try the
        # other loopback form once before declaring the endpoint dead.
        if is_unsloth_family_url(clean_url):
            if "://localhost" in clean_url:
                alt = clean_url.replace("://localhost", "://127.0.0.1", 1)
            elif "://127.0.0.1" in clean_url:
                alt = clean_url.replace("://127.0.0.1", "://localhost", 1)
            else:
                alt = ""
            if alt and _unsloth_probe_alive(alt, timeout=1.5):
                return True
        if ":11434" in clean_url:
            try:
                root = clean_url.removesuffix("/v1")
                with _NO_PROXY_OPENER.open(f"{root}/api/tags", timeout=1.5) as resp:
                    return resp.status == 200
            except Exception:
                return False
        return False

    if _is_alive():
        return True, "Connected"

    cmd: list[str] | str | None = None
    use_shell = False
    friendly_name = "Local Server"
    fallback_hint = f"Please start your local server at `{clean_url}` and try again."
    # Unsloth-only diagnostic suffix (2026-12-21): when the configured URL is
    # dead but Studio is live on its own port, point the user at the real one.
    _port_hint: Callable[[], str] = lambda: ""

    if ":11434" in clean_url or "ollama" in clean_url.lower():
        friendly_name = "Ollama"
        ollama_bin = shutil.which("ollama")
        if not ollama_bin:
            return False, "Ollama is not running and `ollama` CLI was not found on PATH. Please start Ollama manually."
        cmd = [ollama_bin, "serve"]
        fallback_hint = "Could not auto-start Ollama. Please open the Ollama app or run `ollama serve`."

    elif ":1234" in clean_url or "lmstudio" in clean_url.lower():
        friendly_name = "LM Studio"
        lms_bin = _find_lms_binary()
        if not lms_bin:
            return False, (
                "LM Studio server is not running and `lms` CLI was not found. "
                "Please open LM Studio → Developer → Start Server."
            )
        cmd = [lms_bin, "server", "start", "--port", "1234"]
        fallback_hint = "Could not auto-start LM Studio server. Please start it from LM Studio → Developer → Start Server."

    elif is_unsloth_family_url(clean_url):
        friendly_name = "Unsloth / vLLM"

        def _studio_port_hint() -> str:
            studio_url = _probe_unsloth_studio_url(exclude_url=clean_url)
            live_note = (
                f" Detected a running Unsloth Studio at `{studio_url}` — update the "
                "Unsloth URL in **Sidebar → API Server Settings** to match (or keep an "
                "auto-start command defined there)."
                if studio_url else ""
            )
            # Keyless-API activation guide (2026-12-21 UX task): Studio refuses
            # unauthenticated local API calls until **Keyless API access → Chat
            # and inference** is enabled in-app, so every Unsloth failure —
            # dead port, failed auto-start, or timeout — carries the localized
            # step-by-step fix in the active sidebar language (judge_lang).
            return live_note + "\n" + unsloth_studio_setup_text(clean_url, lang=lang)

        _port_hint = _studio_port_hint

        if (unsloth_start_cmd or "").strip():
            # 1) The user-configured auto-start command (Sidebar → API Server
            #    Settings) always wins — it may carry custom flags/ports.
            cmd = unsloth_start_cmd.strip()
            use_shell = True
            fallback_hint = f"Auto-start command failed (`{cmd}`). Please start Unsloth / vLLM manually on `{clean_url}`."
        else:
            unsloth_bin = _find_unsloth_binary()
            if unsloth_bin:
                # 2) Auto-detect the `unsloth` CLI (PATH / ~/.unsloth) and launch
                #    the Unsloth Studio local server — same contract as the
                #    Ollama (`ollama serve`) / LM Studio (`lms server start`) paths.
                cmd = [unsloth_bin, "studio"]
                fallback_hint = (
                    f"Could not auto-start Unsloth Studio (`{unsloth_bin} studio`). "
                    "Please open Unsloth Studio (or run `unsloth studio`) manually."
                )
            else:
                # 3) No launcher available: report precisely — the bundled
                #    llama.cpp server (e.g. ~/.unsloth/llama.cpp) needs a model
                #    file, so it is detected but deliberately not started.
                llama_srv = _find_unsloth_llama_server()
                found_note = (
                    f" Found the Unsloth llama.cpp server binary at `{llama_srv}`, "
                    "but it needs a model file to start, so it was not launched."
                    if llama_srv else ""
                )
                return False, (
                    f"Unsloth / vLLM is not running at `{clean_url}`.{found_note}"
                    " Please start your Unsloth/vLLM server first (or set an auto-start command"
                    " in **Sidebar → API Server Settings**)." + _port_hint()
                )
    else:
        return False, fallback_hint

    proc: subprocess.Popen | None = None
    try:
        proc = subprocess.Popen(
            cmd,
            shell=use_shell,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=_NO_WINDOW_FLAGS,
        )
    except Exception as exc:
        return False, f"{fallback_hint} ({exc}){_port_hint()}"

    deadline = time.monotonic() + wait_sec
    while time.monotonic() < deadline:
        if stop_check is not None and stop_check():
            _purge_half_started(proc)
            raise RunStopped("Local server auto-start cancelled by user.")
        if _is_alive():
            return True, f"{friendly_name} started automatically."
        # Short poll slices (2026-12-21 cancel task): 5 × 0.1 s instead of one
        # 0.5 s sleep, so a stop request (convention #2) takes effect within
        # ~100 ms and the liveness probe keeps its cadence.
        for _ in range(5):
            if stop_check is not None and stop_check():
                _purge_half_started(proc)
                raise RunStopped("Local server auto-start cancelled by user.")
            time.sleep(0.1)

    if stop_check is not None and stop_check():
        _purge_half_started(proc)
        raise RunStopped("Local server auto-start cancelled by user.")
    return False, fallback_hint + _port_hint()


def fetch_openai_models(
    base_url: str,
    api_key: str = "local",
    timeout: float = 8.0,
    auto_start: bool = True,
    unsloth_start_cmd: str = "",
    lang: str = "tr",
    progress_cb: Callable[[str], None] | None = None,
    stop_check: Callable[[], bool] | None = None,
) -> list[str]:
    """Query an OpenAI-compatible /v1/models endpoint (auto-starting local servers when enabled).

    ``progress_cb`` (optional, 2026-12-21) receives one short stage string per
    probe phase — local-server auto-start, the primary ``/v1/models`` query and
    the Ollama ``/api/tags`` fallback — so the UI can render live loading
    feedback (spinner/progress bar) while this potentially slow probe runs.
    Existing callers are unaffected (the hook is keyword-optional).

    ``lang`` (2026-12-21 UX task) follows the sidebar ``judge_lang`` and is
    forwarded to :func:`ensure_local_api_server`; when the endpoint belongs to
    the Unsloth family and the probe fails with 401/403 (Studio's auth gate
    while **Keyless API access** is OFF) or a connection-level failure, the
    raised ``RuntimeError`` carries the localized step-by-step activation guide
    (:func:`unsloth_studio_setup_text`) instead of a bare probe error.

    ``stop_check`` (2026-12-21 cancel task, convention #2 ``make_stop_check``):
    optional cooperative-stop predicate (backward-compatible ``None`` default)
    wired for the "⏹️ İptal Et / ⏹️ Cancel" button next to **🔎 List models**.
    It is polled between 8888–8908 port-scan iterations, before the auto-start
    wait / every HTTP request (primary query, Ollama ``/api/tags`` fallback,
    IPv4 retry) and inside the primary-query error handler — so a stop request
    aborts the probe IMMEDIATELY with :class:`RunStopped` (never as a
    confusing connection/auth error) and is forwarded to
    :func:`ensure_local_api_server`, which purges a half-started orphan server.
    """
    clean_url = (base_url or "").strip().rstrip("/")
    if not clean_url:
        raise ValueError("Base URL cannot be empty.")
    if stop_check is not None and stop_check():
        raise RunStopped("Model listing cancelled by user.")
    if not clean_url.endswith("/v1"):
        # Reviewer-2 onerisi davranissal no-op'tu (ic port kontrolu dis guard'i
        # zaten olu kiliyordu). Asil dunzeltme: yerel portlarin yaninda OpenAI
        # Cloud kok adresi ("https://api.openai.com") icin de /v1 otomatik eklenir.
        # ":8888" added 2026-12-21: Unsloth Studio/Desktop default API port.
        # "api.anthropic.com" added 2026-12-21 (Anthropic task): the Claude cloud
        # root gets the same automatic /v1 suffix as the OpenAI cloud root.
        if any(p in clean_url for p in (":11434", ":1234", ":8000", ":8080", ":8888")) or clean_url.rstrip("/").endswith(("api.openai.com", "api.anthropic.com")):
            clean_url = f"{clean_url}/v1"

    # Unsloth-family loopback auto-discovery (2026-12-21 task): Studio's official
    # Windows build binds http://127.0.0.1:8888/v1 (IPv4) while `localhost` may
    # resolve to ::1 -> refusal, and Desktop shifts busy ports across its official
    # 8888–8908 range. For loopback Unsloth URLs, resolve the configured endpoint
    # to the first LIVE candidate (IPv4-swapped first) BEFORE auto-start/query, so
    # the liveness probe, the models query and every error message use the URL
    # that actually works. Non-loopback / non-Unsloth URLs are untouched.
    if _is_unsloth_loopback_url(clean_url):
        resolved = _resolve_unsloth_endpoint(
            clean_url, progress_cb=progress_cb, stop_check=stop_check
        )
        if resolved:
            clean_url = resolved

    if auto_start and ("localhost" in clean_url or "127.0.0.1" in clean_url):
        if stop_check is not None and stop_check():
            raise RunStopped("Model listing cancelled by user.")
        if progress_cb is not None:
            progress_cb("Auto-starting the local server (Ollama / LM Studio / Unsloth / vLLM)...")
        ok, status_msg = ensure_local_api_server(
            clean_url, unsloth_start_cmd=unsloth_start_cmd, lang=lang,
            stop_check=stop_check,
        )
        if not ok:
            raise RuntimeError(status_msg)

    # .env API-key resolution (2026-12-21 .env-key task): an explicit caller key wins;
    # for local endpoint families (Unsloth/Ollama/LM Studio) fall back to the family env
    # var (UNSLOTH_API_KEY/UNSLOTH_TOKEN, OLLAMA_API_KEY, LM_STUDIO_API_KEY — loaded from
    # .env by app.py) or "not-needed"; the OpenAI cloud key is never sent to a local
    # server. Cloud / family-less endpoints keep the OPENAI_API_KEY -> "local" chain.
    # UI callers (app.py / the Arena picker) may also pre-resolve via
    # :func:`resolve_local_api_key` and pass the key explicitly.
    # Anthropic (2026-12-21 Anthropic task): the family resolver reads ONLY
    # ANTHROPIC_API_KEY for api.anthropic.com — OPENAI_API_KEY is never forwarded there.
    # The "local"/"not-needed" placeholder defaults do not count as credentials for the
    # cloud family, and with NO key the doomed probe is skipped: the externalized Claude
    # catalog (assets/anthropic_models.json) is served instead so the picker keeps working.
    key = (api_key or "").strip()
    anthropic_family = local_api_key_family(clean_url) == "anthropic"
    if anthropic_family and key.lower() in ("", "local", "not-needed"):
        key = resolve_local_api_key(clean_url)
        if not key:
            if progress_cb is not None:
                progress_cb("No ANTHROPIC_API_KEY set — using the bundled Claude model list...")
            return load_anthropic_model_catalog()
    elif not key:
        if local_api_key_family(clean_url):
            key = resolve_local_api_key(clean_url)
        else:
            key = os.getenv("OPENAI_API_KEY", "").strip() or "local"
    _use_openai()  # lazy openai (cold-start pass 2); test-patchable module global
    try:
        if stop_check is not None and stop_check():
            raise RunStopped("Model listing cancelled by user.")
        if progress_cb is not None:
            progress_cb("Querying /v1/models...")
        # Anthropic probe header (2026-12-24 fix): the Anthropic API rejects
        # every request WITHOUT the versioned ``anthropic-version`` header —
        # including the OpenAI-compatible ``/v1/models`` listing — with
        # "400 - anthropic-version: header is required", which used to log the
        # console's "Anthropic /v1/models probe failed (...)" line and silently
        # degrade to the bundled catalog. Send it for the Anthropic family
        # ONLY — the OpenAI-cloud / local-endpoint probes are untouched.
        _probe_headers = (
            {"default_headers": {"anthropic-version": "2023-06-01"}}
            if anthropic_family else {}
        )
        client = OpenAI(
            base_url=clean_url, api_key=key, timeout=timeout, max_retries=0,
            **_probe_headers,
        )
        models = sorted({m.id for m in client.models.list().data if getattr(m, "id", None)})
        if models:
            return models
    except Exception as primary_exc:
        # 2026-12-21 cancel task: a stop request that lands while the query is
        # in flight (or a RunStopped raised by the pre-request check above)
        # must surface as a cancellation — never as a misleading
        # connection/auth error built from the in-flight request's failure.
        if stop_check is not None and stop_check():
            raise RunStopped("Model listing cancelled by user.") from primary_exc
        if ":11434" in clean_url:
            if stop_check is not None and stop_check():
                raise RunStopped("Model listing cancelled by user.") from primary_exc
            if progress_cb is not None:
                progress_cb("Primary query failed — trying the Ollama /api/tags fallback...")
            root = clean_url.removesuffix("/v1")
            try:
                with _NO_PROXY_OPENER.open(f"{root}/api/tags", timeout=timeout) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                    tags = sorted({m["name"] for m in payload.get("models", []) if m.get("name")})
                    if tags:
                        return tags
            except Exception:
                pass
        # Unsloth IPv4 loopback retry (2026-12-21 task): the configured
        # `localhost` form may be ::1-refused while Studio binds 127.0.0.1
        # (e.g. it came up on the IPv4 loopback during the auto-start above) —
        # one host-swapped retry before the guide/generic error. Auth-gated
        # (401/403) failures skip it: the same server would answer the same way.
        _auth_gated = getattr(primary_exc, "status_code", None) in (401, 403)
        if is_unsloth_family_url(clean_url) and not _auth_gated:
            alt = clean_url.replace("://localhost", "://127.0.0.1", 1)
            if alt != clean_url:
                # Check BEFORE the inner try: its `except Exception: pass`
                # would otherwise swallow the RunStopped (a RuntimeError).
                if stop_check is not None and stop_check():
                    raise RunStopped("Model listing cancelled by user.")
                try:
                    if progress_cb is not None:
                        progress_cb(f"Retrying via the IPv4 loopback ({alt})...")
                    client = OpenAI(base_url=alt, api_key=key, timeout=timeout, max_retries=0)
                    models = sorted({m.id for m in client.models.list().data if getattr(m, "id", None)})
                    if models:
                        return models
                except Exception:
                    pass
        # Unsloth family (2026-12-21 UX task + .env-key task): the two failures are
        # told apart — a 401/403 means the server IS running at clean_url but
        # rejected the (keyless) request, so the copy says so and offers BOTH fixes
        # (.env UNSLOTH_API_KEY or **Keyless API access → Chat and inference** in
        # Studio); a connection-level failure means the port is dead and gets the
        # keyless activation guide. Both are localized via the active judge_lang
        # instead of a bare "Could not fetch models" error. The 401/403 case also
        # raises UnslothAuthRejectedError (a RuntimeError subclass) carrying the
        # status so the Arena probe can render the same guidance without a dup caption.
        if is_unsloth_family_url(clean_url) and _is_unsloth_access_failure(primary_exc):
            _status = getattr(primary_exc, "status_code", None)
            _auth = isinstance(_status, int) and _status in (401, 403)
            _msg = unsloth_studio_setup_text(clean_url, lang=lang, auth_rejected=_auth)
            if _auth:
                raise UnslothAuthRejectedError(
                    _msg, status_code=_status, base_url=clean_url
                ) from primary_exc
            raise RuntimeError(_msg) from primary_exc
        # Anthropic fallback (2026-12-21 Anthropic task): /v1/models unreachable OR
        # unauthenticated (401/403 — e.g. a key without models access) must NOT dead-end
        # the picker: serve the externalized Claude catalog (assets/anthropic_models.json,
        # convention #8) so Model A/B selection keeps working offline. Inference still
        # requires a valid key — this only rescues the model LISTING.
        if anthropic_family:
            logger.warning(
                "Anthropic /v1/models probe failed (%s); serving the bundled Claude catalog.",
                primary_exc,
            )
            if progress_cb is not None:
                progress_cb("Live model list unavailable — using the bundled Claude catalog...")
            return load_anthropic_model_catalog()
        raise RuntimeError(f"Could not fetch models from '{clean_url}': {primary_exc}") from primary_exc

    if anthropic_family:
        # An EMPTY live list from the Anthropic endpoint gets the same catalog rescue.
        return load_anthropic_model_catalog()
    raise RuntimeError(f"Server at '{clean_url}' returned an empty model list.")


_LMS_META_CACHE: dict[str, dict[str, Any]] = {}


def fetch_openai_model_sizes(base_url: str, model_ids: list[str] | None = None, timeout: float = 4.0) -> dict[str, int]:
    """Return {model_id: size_bytes} across Ollama, LM Studio, local paths, and cached HF repos."""
    clean_url = (base_url or "").strip().rstrip("/")
    if not clean_url:
        return {}

    sizes: dict[str, int] = {}

    # 1. Ollama (/api/tags)
    if ":11434" in clean_url or "ollama" in clean_url.lower():
        root = clean_url.removesuffix("/v1")
        try:
            with _NO_PROXY_OPENER.open(f"{root}/api/tags", timeout=timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
                for m in payload.get("models", []):
                    if isinstance(m, dict) and m.get("name") and int(m.get("size", 0) or 0) > 0:
                        sizes[str(m["name"])] = int(m["size"])
        except Exception:
            pass

    # 2. LM Studio (/api/v0/models + lms ls --json)
    if ":1234" in clean_url or "lmstudio" in clean_url.lower():
        root = clean_url.removesuffix("/v1")
        try:
            with _NO_PROXY_OPENER.open(f"{root}/api/v0/models", timeout=timeout) as resp:
                for item in json.loads(resp.read().decode("utf-8")).get("data", []):
                    if isinstance(item, dict) and item.get("id"):
                        mid_k = str(item["id"])
                        _LMS_META_CACHE[mid_k] = item
                        sz = int(item.get("size_bytes") or item.get("size") or 0)
                        if sz > 0:
                            sizes[mid_k] = sz
        except Exception:
            pass


        if not sizes:
            lms_bin = _find_lms_binary()
            if lms_bin:
                try:
                    proc = subprocess.run(
                        [lms_bin, "ls", "--json"],
                        capture_output=True,
                        text=True,
                        timeout=4,
                        creationflags=_NO_WINDOW_FLAGS,
                    )
                    if proc.returncode == 0 and proc.stdout.strip():
                        entries = json.loads(proc.stdout)
                        if isinstance(entries, list):
                            for ent in entries:
                                if not isinstance(ent, dict):
                                    continue
                                sz = int(ent.get("sizeBytes") or ent.get("size") or 0)
                                for key_name in ("modelKey", "id", "identifier", "path"):
                                    val_k = str(ent.get(key_name) or "").strip()
                                    if val_k:
                                        _LMS_META_CACHE[val_k] = ent
                                        _LMS_META_CACHE[Path(val_k).stem] = ent
                                        if sz > 0:
                                            sizes[val_k] = sz
                                            sizes[Path(val_k).stem] = sz

                except Exception:
                    pass

    # 3. Unsloth / vLLM / Yerel dosya yolu veya HF Cache eşleşmesi
    for mid in model_ids or []:
        if mid in sizes:
            continue
        p = Path(mid)
        if p.exists() and p.is_file():
            sizes[mid] = p.stat().st_size
        elif "/" in mid:
            from huggingface_hub.constants import HF_HUB_CACHE

            snaps_dir = Path(HF_HUB_CACHE) / f"models--{mid.replace('/', '--')}" / "snapshots"
            if snaps_dir.exists():
                snaps = [d for d in snaps_dir.iterdir() if d.is_dir()]
                if snaps:
                    latest = max(snaps, key=lambda d: d.stat().st_mtime)
                    sz = _dir_size_bytes(latest)
                    if sz > 0:
                        sizes[mid] = sz

    return sizes


_API_QUANT_RE = re.compile(
    r"\b(IQ\d_[A-Z0-9_]+|Q\d_[A-Z0-9_]+|NVFP4|MXFP4|FP4|BF16|FP16|F16|FP32|F32|FP8|INT8|INT4|AWQ|GPTQ)\b",
    re.IGNORECASE,
)


def get_api_model_dtype_label(base_url: str, model_id: str, api_key: str = "") -> str:
    """Query local Ollama / LM Studio metadata or infer tensor/quantization type from model ID."""
    clean_url = (base_url or "").strip().rstrip("/")
    clean_model = (model_id or "").strip()
    if not clean_url or not clean_model:
        return ""

    # 1. Ollama (/api/show)
    if ":11434" in clean_url or "ollama" in clean_url.lower():
        root = clean_url.removesuffix("/v1")
        try:
            payload = json.dumps({"name": clean_model}).encode("utf-8")
            req = urllib.request.Request(
                f"{root}/api/show",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with _NO_PROXY_OPENER.open(req, timeout=2.5) as resp:
                info = json.loads(resp.read().decode("utf-8"))
                details = info.get("details") if isinstance(info.get("details"), dict) else {}
                quant = str(details.get("quantization_level") or "").strip()
                params = str(details.get("parameter_size") or "").strip()
                if quant and params:
                    return f"{quant} · {params}"
                if quant:
                    return quant
        except Exception:
            pass

    # 2. LM Studio (/api/v0/models + lms ls --json)
    if ":1234" in clean_url or "lmstudio" in clean_url.lower():
        root = clean_url.removesuffix("/v1")
        try:
            with _NO_PROXY_OPENER.open(f"{root}/api/v0/models", timeout=2.5) as resp:
                data = json.loads(resp.read().decode("utf-8")).get("data", [])
                for item in data:
                    if isinstance(item, dict) and item.get("id") == clean_model:
                        q_raw = item.get("quantization")
                        quant = str(q_raw.get("name") if isinstance(q_raw, dict) else (q_raw or "")).strip()
                        if quant:
                            return quant
        except Exception:
            pass

        lms_bin = _find_lms_binary()
        if lms_bin:
            try:
                proc = subprocess.run(
                    [lms_bin, "ls", "--json"],
                    capture_output=True,
                    text=True,
                    timeout=4,
                    creationflags=_NO_WINDOW_FLAGS,
                )
                if proc.returncode == 0 and proc.stdout.strip():
                    for ent in json.loads(proc.stdout):
                        if not isinstance(ent, dict):
                            continue
                        keys = {str(ent.get(k) or "").strip() for k in ("modelKey", "id", "identifier", "path")}
                        if clean_model in keys or any(Path(k).stem == clean_model for k in keys if k):
                            q_raw = ent.get("quantization")
                            quant = str(q_raw.get("name") if isinstance(q_raw, dict) else (q_raw or "")).strip()
                            params = str(ent.get("paramsString") or "").strip()
                            if quant and params:
                                return f"{quant} · {params}"
                            if quant:
                                return quant
            except Exception:
                pass

    # 3. Model adından çıkarım (Unsloth / vLLM / GGUF / Cloud)
    m = _API_QUANT_RE.search(clean_model)
    if m:
        up = m.group(1).upper()
        return "FP16" if up == "F16" else ("FP32" if up == "F32" else up)

    return ""


_PARAM_SIZE_RE = re.compile(r"(?<![A-Za-z0-9])(\d+(?:\.\d+)?[BM](?:-A\d+(?:\.\d+)?[BM])?)(?![A-Za-z0-9])", re.IGNORECASE)


def _extract_gguf_scale_and_moe(meta: dict[str, Any]) -> tuple[str, bool, int, int]:
    """Return (param_label, is_moe, expert_count, expert_used_count) from GGUF metadata dict."""
    if not isinstance(meta, dict) or not meta:
        return "", False, 0, 0

    size_lbl = str(meta.get("general.size_label") or "").strip()
    raw_params = meta.get("general.parameter_count")
    formatted_count = _format_param_count(raw_params) if raw_params else ""

    if size_lbl and "x" in size_lbl.lower() and formatted_count:
        param_lbl = formatted_count
    else:
        param_lbl = size_lbl or formatted_count

    exp_total = 0
    exp_used = 0
    for k, v in meta.items():
        if k.endswith(".expert_count") and isinstance(v, (int, float)):
            exp_total = max(exp_total, int(v))
        elif k.endswith(".expert_used_count") and isinstance(v, (int, float)):
            exp_used = max(exp_used, int(v))

    is_moe = exp_total > 1
    return param_lbl, is_moe, exp_total, exp_used


def get_model_badge_specs(spec: dict) -> list[dict[str, str]]:
    """Build up to 4 HuggingFace-style metadata badges with hover tooltips."""
    mtype = str(spec.get("type") or "")
    val = str(spec.get("value") or "").strip()
    label = str(spec.get("label") or val).strip()
    if not val:
        return []

    task_text = "Text Generation"
    task_icon = "text_gen"
    task_tip = "Task: Causal text generation (LLM)."

    fmt_text = ""
    fmt_icon = "gguf"
    fmt_tip = "Model weight format and quantization level."

    param_text = ""
    param_tip = "Parameter count and model architecture."

    runtime_text = "llama.cpp"
    runtime_icon = "engine"
    runtime_tip = "Inference engine used to run this model."

    # 1. OpenAI-Compatible API (Ollama / LM Studio / Unsloth / Cloud)
    if mtype == "api":
        base_url = str(spec.get("base_url") or "").strip().rstrip("/")
        server_name = label.rsplit("(", 1)[-1].rstrip(")").strip() if "(" in label and label.endswith(")") else "API"
        runtime_text = server_name
        runtime_tip = f"Served via OpenAI-compatible API ({base_url})."

        has_vision = False
        q = ""
        p = ""
        fam = ""
        is_moe = False
        exp_total = 0
        exp_used = 0

        if ":11434" in base_url or "ollama" in base_url.lower():
            root = base_url.removesuffix("/v1")
            try:
                payload = json.dumps({"name": val}).encode("utf-8")
                req = urllib.request.Request(
                    f"{root}/api/show",
                    data=payload,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with _NO_PROXY_OPENER.open(req, timeout=0.8) as resp:
                    info = json.loads(resp.read().decode("utf-8"))
                    details = info.get("details") if isinstance(info.get("details"), dict) else {}
                    model_info = info.get("model_info") if isinstance(info.get("model_info"), dict) else {}
                    caps = [str(c).lower() for c in (info.get("capabilities") or [])]
                    has_vision = ("vision" in caps) or bool(info.get("projector_info"))
                    q = str(details.get("quantization_level") or "").strip()
                    p = str(details.get("parameter_size") or "").strip()
                    fam = str(details.get("family") or "").strip()

                    g_param, g_moe, exp_total, exp_used = _extract_gguf_scale_and_moe(model_info)
                    if not p and g_param:
                        p = g_param
                    if g_moe or "moe" in fam.lower():
                        is_moe = True
            except Exception:
                pass

        elif ":1234" in base_url or "lmstudio" in base_url.lower():
            ent = _LMS_META_CACHE.get(val) or _LMS_META_CACHE.get(Path(val).stem)
            if isinstance(ent, dict):
                q_raw = ent.get("quantization")
                q = str(q_raw.get("name") if isinstance(q_raw, dict) else (q_raw or "")).strip()
                p = str(ent.get("paramsString") or "").strip()
                arch = str(ent.get("architecture") or ent.get("arch") or "").strip()
                fmt_kind = str(ent.get("format") or "").upper()
                has_vision = bool(ent.get("vision")) or str(ent.get("type") or "").lower() == "vlm"
                if arch:
                    fam = arch
                    if "moe" in arch.lower():
                        is_moe = True
                if fmt_kind == "MLX" and q:
                    q = f"MLX · {q}"
            else:
                root = base_url.removesuffix("/v1")
                try:
                    with _NO_PROXY_OPENER.open(f"{root}/api/v0/models", timeout=0.8) as resp:
                        for item in json.loads(resp.read().decode("utf-8")).get("data", []):
                            if isinstance(item, dict) and item.get("id") == val:
                                q_raw = item.get("quantization")
                                q = str(q_raw.get("name") if isinstance(q_raw, dict) else (q_raw or "")).strip()
                                arch = str(item.get("arch") or item.get("architecture") or "").strip()
                                has_vision = str(item.get("type") or "").lower() == "vlm"
                                if arch:
                                    fam = arch
                                    if "moe" in arch.lower():
                                        is_moe = True
                                break
                except Exception:
                    pass

            lms_dirs: list[Path] = [
                Path.home() / ".lmstudio" / "models",
                Path.home() / ".cache" / "lm-studio" / "models",
            ]
            lms_settings = Path.home() / ".lmstudio" / "settings.json"
            if lms_settings.exists():
                try:
                    s_data = json.loads(lms_settings.read_text(encoding="utf-8"))
                    custom_dir = str(s_data.get("downloadsFolder") or "").strip()
                    if custom_dir:
                        lms_dirs.insert(0, Path(custom_dir))
                except Exception:
                    pass

            target_sizes = fetch_openai_model_sizes(base_url, model_ids=[val])
            target_sz = target_sizes.get(val, 0)
            val_low = val.lower()

            for lms_dir in lms_dirs:
                if not lms_dir.exists():
                    continue
                raw_lms = [(str(g), g.stat().st_size) for g in lms_dir.rglob("*.gguf")]
                for grp in _group_gguf_entries(raw_lms):
                    gfile = Path(grp["primary"])
                    rel_low = str(gfile.relative_to(lms_dir)).lower()
                    name_match = (val_low in rel_low) or (gfile.stem.lower() in val_low)
                    size_match = (target_sz > 0) and (abs(grp["size_bytes"] - target_sz) <= 1024 * 1024)
                    if name_match or size_match:
                        if not q:
                            qm = _API_QUANT_RE.search(gfile.name)
                            q = qm.group(1).upper() if qm else ""
                        g_meta = _read_gguf_metadata(gfile)
                        g_param, g_moe, exp_total, exp_used = _extract_gguf_scale_and_moe(g_meta)
                        if not p:
                            pm_g = _PARAM_SIZE_RE.search(gfile.name) or _PARAM_SIZE_RE.search(rel_low)
                            p = g_param or (pm_g.group(1).upper() if pm_g else "")
                        if g_moe or "moe" in rel_low:
                            is_moe = True
                        if not fam and g_meta.get("general.architecture"):
                            fam = str(g_meta["general.architecture"])
                        if not has_vision and any("mmproj" in f.name.lower() for f in gfile.parent.glob("*.gguf")):
                            has_vision = True
                        break
                if q or p:
                    break

        if not q:
            q = get_api_model_dtype_label(base_url, val)
        is_local_gguf_srv = any(k in server_name.lower() for k in ("ollama", "lm studio"))
        if q:
            fmt_icon = "gguf" if is_local_gguf_srv else "safetensors"
            fmt_text = f"GGUF · {q}" if is_local_gguf_srv else q
            fmt_tip = f"Quantization / precision: {q}."
        elif is_local_gguf_srv:
            fmt_icon = "gguf"
            fmt_text = "GGUF"
            fmt_tip = "Quantized GGUF model served locally."

        if not p:
            pm = _PARAM_SIZE_RE.search(val)
            p = pm.group(1).upper() if pm else ""
        if "moe" in val.lower():
            is_moe = True

        if p:
            arch_tag = "MoE" if is_moe else "Dense"
            param_text = f"{p} · {arch_tag}" if arch_tag.upper() not in p.upper() else p
            if is_moe and exp_total > 1:
                active_note = f" ({exp_used}/{exp_total} experts active per token)" if exp_used > 0 else f" ({exp_total} experts)"
                param_tip = f"Scale: {p} · Mixture-of-Experts{active_note}."
            else:
                param_tip = f"Scale: {p} · {arch_tag} architecture ({fam or 'standard'})."
        elif fam:
            param_text = f"{fam} · MoE" if is_moe else fam
            param_tip = f"Model architecture: {fam}."

        if has_vision or any(k in val.lower() for k in ("vision", "-vl", "bonsai")):
            task_text = "Image-Text-to-Text"
            task_icon = "vlm"
            task_tip = "Multimodal VLM: accepts both images and text prompts."

    # 2. Hugging Face Transformers (Local Cache or Hub)
    elif mtype == "hf":
        if "/" not in val and not Path(val).exists():
            return []
        runtime_text = "Transformers"
        runtime_icon = "transformers"
        runtime_tip = "Executed via PyTorch + Hugging Face Transformers."
        dt = get_hf_model_dtype_label(val)
        fmt_icon = "safetensors"
        fmt_text = f"Safetensors · {dt}" if dt else "Safetensors"
        fmt_tip = f"Safetensors weights ({dt or 'native precision'})."

        snap_folder: Path | None = Path(val) if Path(val).is_dir() else None
        if snap_folder is None and "/" in val:
            from huggingface_hub.constants import HF_HUB_CACHE

            rc = Path(HF_HUB_CACHE) / f"models--{val.replace('/', '--')}" / "snapshots"
            if rc.exists():
                snaps = [d for d in rc.iterdir() if d.is_dir()]
                if snaps:
                    snap_folder = max(snaps, key=lambda d: d.stat().st_mtime)

        is_moe = "moe" in val.lower()
        has_vision = any(k in val.lower() for k in ("-vl", "vision", "multimodal"))
        if snap_folder and (snap_folder / "config.json").exists():
            try:
                cfg = json.loads((snap_folder / "config.json").read_text(encoding="utf-8"))
                archs = " ".join(cfg.get("architectures") or []).lower()
                mtype_str = str(cfg.get("model_type") or "").lower()
                text_cfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else {}
                num_exp = (
                    cfg.get("num_local_experts")
                    or cfg.get("num_experts")
                    or text_cfg.get("num_local_experts")
                    or 0
                )
                if int(num_exp or 0) > 1 or "moe" in archs or "moe" in mtype_str:
                    is_moe = True
                if "vision_config" in cfg or "conditionalgeneration" in archs or "imagetext" in archs:
                    has_vision = True
            except Exception:
                pass

        pm = _PARAM_SIZE_RE.search(val)
        if pm:
            p_up = pm.group(1).upper()
            arch_tag = "MoE" if is_moe else "Dense"
            param_text = f"{p_up} · {arch_tag}" if arch_tag.upper() not in p_up else p_up
            param_tip = (
                "Mixture-of-Experts (MoE): sparse active parameters per token."
                if is_moe
                else "Dense model parameter scale."
            )
        elif is_moe:
            param_text = "MoE"
            param_tip = "Mixture-of-Experts sparse architecture."

        if has_vision:
            task_text = "Image-Text-to-Text"
            task_icon = "vlm"
            task_tip = "Multimodal VLM: accepts both images and text prompts."

    # 3. Local GGUF or HF Hub GGUF
    else:
        runtime_text = "llama.cpp"
        runtime_icon = "engine"
        runtime_tip = "Executed via local llama.cpp server (`llama-server`)."
        target_name = str(spec.get("hf_gguf_file") or label or val)
        qm = _API_QUANT_RE.search(target_name)
        q = qm.group(1).upper() if qm else ""
        fmt_icon = "gguf"
        fmt_text = f"GGUF · {q}" if q else "GGUF"
        fmt_tip = f"Quantized GGUF model ({q or 'binary'})."

        p_path = Path(val)
        has_mmproj = False
        g_param = ""
        g_moe = False
        exp_total = 0
        exp_used = 0
        if p_path.exists() and p_path.is_file():
            has_mmproj = any("mmproj" in f.name.lower() for f in p_path.parent.glob("*.gguf"))
            g_meta = _read_gguf_metadata(p_path)
            g_param, g_moe, exp_total, exp_used = _extract_gguf_scale_and_moe(g_meta)

        if has_mmproj or any(k in target_name.lower() for k in ("-vl", "vision")):
            task_text = "Image-Text-to-Text"
            task_icon = "vlm"
            task_tip = "Multimodal VLM paired with a vision projector."

        is_moe = g_moe or ("moe" in target_name.lower())
        pm = _PARAM_SIZE_RE.search(target_name) or _PARAM_SIZE_RE.search(str(val))
        regex_p = pm.group(1).upper() if pm else ""
        p_up = regex_p if "-A" in regex_p else (g_param or regex_p)

        if p_up:
            arch_tag = "MoE" if is_moe else "Dense"
            param_text = f"{p_up} · {arch_tag}" if arch_tag.upper() not in p_up else p_up
            if is_moe and exp_total > 1:
                active_note = f" ({exp_used}/{exp_total} experts active per token)" if exp_used > 0 else f" ({exp_total} experts)"
                param_tip = f"Scale: {p_up} · Mixture-of-Experts{active_note}."
            else:
                param_tip = f"Scale: {p_up} · {arch_tag} architecture."
        elif is_moe:
            param_text = "MoE"

    badges: list[dict[str, str]] = [
        {"icon": task_icon, "text": task_text, "tooltip": task_tip},
    ]
    if fmt_text:
        badges.append({"icon": fmt_icon, "text": fmt_text, "tooltip": fmt_tip})
    if param_text:
        badges.append({"icon": "arch", "text": param_text, "tooltip": param_tip})
    badges.append({"icon": runtime_icon, "text": runtime_text, "tooltip": runtime_tip})
    return badges[:4]



# Sub-millisecond responses are real but unmeasurable at 3 decimals: a mock
# server answering over loopback (or any trivially short completion) can finish
# in ~0.4 ms, where ``round(elapsed, 3)`` reports 0.0 for a request that plainly
# succeeded. Floor the reported latency at 1 ms -- the same guard the download
# progress meters in this module and in core/installer.py already use -- so a
# successful row never advertises 0.0 latency / 0.0 tok/s.
MIN_REPORTED_LATENCY_SEC = 0.001


def _report_timing(elapsed: float, n_tok: int) -> tuple[float, float]:
    """Return ``(latency_sec, tok_per_sec)`` for one completed item.

    The 1 ms floor engages only below sub-millisecond wall times, so ordinary
    requests are reported exactly as measured. Speed keeps dividing by the RAW
    elapsed time rather than the rounded/floored latency: dividing by a value
    quantised to 1 ms would materially inflate tok/s on fast responses.
    """
    latency_sec = max(round(elapsed, 3), MIN_REPORTED_LATENCY_SEC)
    tok_per_sec = round(n_tok / max(elapsed, 1e-6), 2)
    return latency_sec, tok_per_sec


def run_openai_compatible_batch(
    base_url: str,
    model_name: str,
    items: list[dict],
    api_key: str = "local",
    system_prompt: str = "",
    temperature: float = 0.0,
    max_tokens: int = 256,
    enable_thinking: bool = False,
    progress_cb: Callable[[float, float, str], None] | None = None,
    request_timeout: float = 120.0,
    should_stop: Callable[[], bool] | None = None,
) -> list[dict]:
    """Run batch inference against any OpenAI-compatible HTTP endpoint with live token progress."""
    clean_url = (base_url or "").strip().rstrip("/")
    clean_model = (model_name or "").strip()
    if not clean_url:
        raise ValueError("Endpoint Base URL is required.")
    if not clean_model:
        raise ValueError("Model ID is required for the OpenAI-Compatible endpoint.")

    _validate_items(items)
    if not items:
        return []

    # Same .env key resolution as :func:`fetch_openai_models` (2026-12-21 .env-key
    # task): explicit key → family env var (UNSLOTH_API_KEY/UNSLOTH_TOKEN,
    # OLLAMA_API_KEY, LM_STUDIO_API_KEY, ANTHROPIC_API_KEY) or "not-needed" for local
    # families; cloud / family-less endpoints keep the OPENAI_API_KEY -> "local" chain.
    # Anthropic (2026-12-21 Anthropic task): inference can NOT be faked — with no
    # ANTHROPIC_API_KEY this raises a clear, actionable error instead of sending a
    # placeholder bearer (and the OPENAI_API_KEY chain is never reached for the
    # anthropic family: the provider isolation holds on the inference path too).
    key = (api_key or "").strip()
    if local_api_key_family(clean_url) == "anthropic" and key.lower() in ("", "local", "not-needed"):
        key = resolve_local_api_key(clean_url)
        if not key:
            raise RuntimeError(
                "Anthropic (Claude) endpoint selected but no API key is configured — put "
                "`ANTHROPIC_API_KEY=...` in the project's `.env` (or use the sidebar "
                "Anthropic key field). OPENAI_API_KEY is never sent to api.anthropic.com."
            )
    elif not key:
        if local_api_key_family(clean_url):
            key = resolve_local_api_key(clean_url)
        else:
            key = os.getenv("OPENAI_API_KEY", "").strip() or "local"
    _use_openai()  # lazy openai (cold-start pass 2); test-patchable module global
    client = OpenAI(base_url=clean_url, api_key=key, timeout=request_timeout, max_retries=1)

    results: list[dict] = []
    total = len(items)
    if progress_cb:
        progress_cb(0.05, 1.0, f"[{clean_model}] Connecting & loading model...")

    try:
        for idx, item in enumerate(items, start=1):
            if should_stop is not None and should_stop():
                break

            def _on_stream_chunk(n_chunks: int, _idx=idx) -> None:
                if progress_cb is not None:
                    fin = _smooth_gen_fraction(n_chunks, max_tokens)
                    progress_cb(
                        0.05 + 0.95 * ((_idx - 1 + fin) / max(total, 1)),
                        1.0,
                        f"[{clean_model}] Generating ({n_chunks}/{max_tokens} tokens)...",
                    )

            try:
                t0 = time.perf_counter()
                resp = _create_completion(
                    client,
                    clean_model,
                    _build_messages(item, system_prompt),
                    max_tokens,
                    temperature,
                    enable_thinking,
                    on_chunk=_on_stream_chunk if progress_cb else None,
                    should_stop=should_stop,
                )
                elapsed = time.perf_counter() - t0

                answer, has_think = _extract_answer(resp, enable_thinking=enable_thinking)
                n_tok = _extract_tokens(resp, answer)
                think_warn = ""
                if enable_thinking and not has_think:
                    think_warn = (
                        f"Thinking Mode (<think>) is enabled, but '{clean_model}' "
                        "did not emit reasoning tags (unsupported by server/model)."
                    )

                _retry_note = str(getattr(resp, "_retry_note", "") or "")
                if _retry_note and not think_warn:
                    think_warn = _retry_note
                latency_sec, tok_per_sec = _report_timing(elapsed, n_tok)
                results.append({
                    "id": item["id"],
                    "answer": answer,
                    "tokens": n_tok,
                    "latency_sec": latency_sec,
                    "tok_per_sec": tok_per_sec,
                    "error": "",
                    "thinking_warning": think_warn,
                })
            except RunStopped:
                # User stopped mid-item (2026-12-22 audit): surface the
                # cancellation instead of recording it as a per-item error.
                logger.info("run_openai_compatible_batch aborted by RunStopped at item %d/%d.", idx, total)
                raise
            except Exception as e:
                logger.exception("API item %d/%d failed: %s", idx, total, e)
                results.append({
                    "id": item.get("id") if isinstance(item, dict) else None,
                    "answer": "",
                    "tokens": 0,
                    "latency_sec": 0.0,
                    "tok_per_sec": 0.0,
                    "error": str(e),
                    "thinking_warning": "",
                })

            if progress_cb:
                status = "ERROR" if results[-1]["error"] else "OK"
                progress_cb(0.05 + 0.95 * (idx / max(total, 1)), 1.0, f"[{clean_model}] {idx}/{total} {status}")

        return results
    finally:
        if "localhost" in clean_url or "127.0.0.1" in clean_url:
            unload_local_api_model(clean_url, clean_model, api_key=key)
        free_vram()



def _port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(("127.0.0.1", port)) != 0


def _validate_items(items: list[dict]) -> None:
    problems: list[str] = []
    for i, item in enumerate(items):
        if not isinstance(item, dict):
            problems.append(f"{i}. item is not a dict ({type(item).__name__})")
            continue
        missing = [k for k in REQUIRED_ITEM_KEYS if k not in item]
        if missing:
            problems.append(f"{i}. item is missing key(s): {missing}")
    if problems:
        raise ValueError("Invalid items: " + "; ".join(problems))


# Lazy class (cold-start task, 2026-12-23): its base class lives in
# ``transformers``, which is no longer imported at module top — so the class is
# materialized on first use by ``_cancel_stopping_criteria_cls()`` and cached on
# this module global (``core.runner._CancelStoppingCriteria`` stays a valid
# attribute afterwards, and test stubs' ``StoppingCriteria = object`` base is
# picked up through sys.modules like every other lazy resolve).
_CancelStoppingCriteria = None


def _cancel_stopping_criteria_cls():
    """Return the ``_CancelStoppingCriteria`` class, building it on first call."""
    global _CancelStoppingCriteria
    if _CancelStoppingCriteria is None:
        from transformers import StoppingCriteria

        class _CancelStoppingCriteria(StoppingCriteria):
            """Stops HF token generation on cancel and emits live token progress."""

            def __init__(
                self,
                should_stop: Callable[[], bool] | None = None,
                on_token: Callable[[int], None] | None = None,
            ) -> None:
                self._should_stop = should_stop
                self._on_token = on_token
                self._prompt_len: int | None = None
                self._last_ui = 0.0

            def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> bool:
                if self._should_stop is not None and self._should_stop():
                    return True
                if self._on_token is not None:
                    if self._prompt_len is None:
                        self._prompt_len = int(input_ids.shape[1])

                    now = time.monotonic()
                    if now - self._last_ui >= 0.10:
                        self._last_ui = now
                        gen_so_far = max(1, int(input_ids.shape[1]) - self._prompt_len)
                        self._on_token(gen_so_far)

                return False

    return _CancelStoppingCriteria


def _strip_think_tags(text: str) -> str:
    text = _THINK_CLOSED_RE.sub("", text)
    text = _THINK_OPEN_RE.sub("", text)
    return text.strip()


def _terminate_proc(proc: subprocess.Popen | None) -> None:
    if proc is None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


_ACTIVE_SERVER_PROCS: list[subprocess.Popen] = []


def _track_server_proc(proc: subprocess.Popen) -> None:
    _ACTIVE_SERVER_PROCS.append(proc)


def _untrack_server_proc(proc: subprocess.Popen) -> None:
    try:
        _ACTIVE_SERVER_PROCS.remove(proc)
    except ValueError:
        pass


def purge_orphan_server_procs(tools_dir: str | Path) -> int:
    """Kill leftover llama-server processes launched from `tools_dir`.

    Clears orphans from crashed/stopped runs and from previous app sessions
    whose Python process died before its finally blocks could run; those idle
    processes keep VRAM pinned even at 0% GPU utilization and make the next
    server fail with CUDA initialization errors.

    Windows: ``Get-CimInstance Win32_Process`` + ``taskkill /F``. POSIX:
    ``ps -eo pid=,args=`` (the pgrep -f equivalent) with the SAME resolved
    ``tools/`` containment rule applied to each process's executable path,
    then ``SIGKILL`` (2026-12-22 audit).
    """
    killed = 0
    try:
        for proc in list(_ACTIVE_SERVER_PROCS):
            _terminate_proc(proc)
            _untrack_server_proc(proc)
            killed += 1
    except Exception:
        pass

    if not _IS_WINDOWS:
        # POSIX orphan sweep (2026-12-22 audit): the tracked-proc list only
        # covers THIS session; crashes and session kills leave llama-server
        # holding VRAM. `ps -eo pid=,args=` lists every process with its full
        # command line; the first token is the executable. Match it against
        # the RESOLVED tools/ directory with the same containment rule as the
        # Windows branch, so servers from any other tools directory are never
        # touched.
        tools_abs = str(Path(tools_dir).resolve())
        try:
            ps = subprocess.run(
                ["ps", "-eo", "pid=,args="],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=8,
            )
            if ps.returncode == 0:
                for line in ps.stdout.splitlines():
                    parts = line.split(None, 1)
                    if len(parts) != 2:
                        continue
                    pid_s, rest = parts
                    if "llama-server" not in rest:
                        continue
                    exe = rest.split(None, 1)[0]
                    if not (exe == tools_abs or exe.startswith(tools_abs + os.sep)):
                        continue
                    if not Path(exe).name.startswith("llama-server"):
                        continue
                    try:
                        pid = int(pid_s)
                    except ValueError:
                        continue
                    if pid == os.getpid():
                        continue
                    try:
                        os.kill(pid, signal.SIGKILL)
                        killed += 1
                        logger.info("Killed orphan llama-server pid=%d exe=%s", pid, exe)
                    except OSError:
                        pass
        except Exception:
            pass
        return killed

    try:
        tools_abs = str(Path(tools_dir).resolve()).lower()
        ps = subprocess.run(
            [
                "powershell", "-NoProfile", "-Command",
                "Get-CimInstance Win32_Process -Filter \"Name='llama-server.exe'\" "
                "| ForEach-Object { \"$($_.ProcessId)|$($_.ExecutablePath)\" }",
            ],
            capture_output=True,
            text=True,
            # Force UTF-8 decoding (2026-12-22 audit): the default locale code
            # page raises UnicodeDecodeError on non-ASCII executable paths and
            # would silently skip the whole sweep.
            encoding="utf-8",
            timeout=8,
            creationflags=_NO_WINDOW_FLAGS,
        )
        if ps.returncode == 0:
            for line in ps.stdout.splitlines():
                if "|" not in line:
                    continue
                pid_s, path_s = line.strip().split("|", 1)
                path_low = path_s.strip().lower()
                if path_low and (path_low == tools_abs or path_low.startswith(tools_abs + os.sep)):
                    subprocess.run(
                        ["taskkill", "/F", "/PID", pid_s.strip()],
                        capture_output=True,
                        timeout=5,
                        creationflags=_NO_WINDOW_FLAGS,
                    )
                    killed += 1
    except Exception:
        pass
    return killed


def _log_tail(path: Path | None, n: int = 15) -> str:
    if path is None:
        return "(no log file)"
    try:
        lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(lines[-n:]) if lines else "(log is empty)"
    except OSError:
        return "(log unreadable)"


def _wait_for_server(
    base_url: str,
    timeout_sec: int = 300,
    proc: subprocess.Popen | None = None,
    log_path: Path | None = None,
    progress_cb: Callable[[float, float, str], None] | None = None,
    model_label: str = "model",
    should_stop: Callable[[], bool] | None = None,
) -> None:
    deadline = time.monotonic() + timeout_sec
    last_real_pct = -1.0

    while time.monotonic() < deadline:
        if should_stop is not None and should_stop():
            raise DownloadCancelled("llama-server startup cancelled by user.")
        if proc is not None and proc.poll() is not None:
            raise _ServerDied(
                f"llama-server process died early (exit code {proc.returncode}).\n"
                f"Log tail:\n{_log_tail(log_path)}"
            )
        try:
            with _NO_PROXY_OPENER.open(f"{base_url}/health", timeout=2) as resp:
                if resp.status == 200:
                    return
        except urllib.error.HTTPError as http_err:
            real_prog: float | None = None
            try:
                data = json.loads(http_err.read().decode("utf-8", errors="ignore"))
                if isinstance(data, dict) and isinstance(data.get("progress"), (int, float)):
                    real_prog = float(data["progress"])
            except Exception:
                pass

            if real_prog is None and log_path is not None and log_path.exists():
                try:
                    txt = log_path.read_text(encoding="utf-8", errors="ignore")
                    m = re.search(r"load_tensors:[^\n]*?(\.{1,100})", txt)
                    if m:
                        real_prog = min(1.0, len(m.group(1)) / 100.0)
                except Exception:
                    pass

            if progress_cb is not None and real_prog is not None:
                pct_val = round(real_prog * 100.0, 1)
                if pct_val != last_real_pct:
                    last_real_pct = pct_val
                    bar_frac = 0.15 + 0.25 * max(0.0, min(1.0, real_prog))
                    progress_cb(bar_frac, 1.0, f"[{model_label}] Loading weights | {pct_val:.0f}%")
            time.sleep(0.35)
        except Exception:
            time.sleep(0.35)
    raise RuntimeError(f"llama-server {timeout_sec} seconds; it never became ready.")


def _start_verified_server(
    binary_file: Path,
    model_file: Path,
    temperature: float,
    start_port: int,
    context_size: int = 2048,
    timeout_sec: int = 60,
    max_attempts: int = 10,
    progress_cb: Callable[[float, float, str], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> tuple[subprocess.Popen, str, Path]:
    # Per-run log filename (2026-12-22 audit): the old fixed per-model name
    # truncated the previous run's log on every start, destroying crash
    # forensics for back-to-back runs of the same model.
    ts = time.strftime("%Y%m%d_%H%M%S")
    log_path = model_file.parent / f"llama-server-{model_file.stem}-{os.getpid()}-{ts}.log"
    errors: list[str] = []
    log_f = log_path.open("w", encoding="utf-8")
    try:
        for candidate in range(start_port, start_port + max_attempts):
            if should_stop is not None and should_stop():
                raise DownloadCancelled("llama-server startup cancelled by user.")
            if not _port_free(candidate):
                errors.append(f"port {candidate}: already in use")
                continue

            cmd = [
                str(binary_file),
                "-m", str(model_file),
                "--port", str(candidate),
                "-ngl", "99",
                "-c", str(context_size),
                "--temp", str(temperature),
                "--jinja",
            ]
            log_f.write(f"\n=== attempt: port {candidate}, cmd: {' '.join(cmd)} ===\n")
            log_f.flush()

            proc = subprocess.Popen(
                cmd,
                stdout=log_f,
                stderr=subprocess.STDOUT,
                creationflags=_NO_WINDOW_FLAGS,
            )
            _track_server_proc(proc)
            base_url = f"http://127.0.0.1:{candidate}"
            try:
                _wait_for_server(
                    base_url,
                    timeout_sec=timeout_sec,
                    proc=proc,
                    log_path=log_path,
                    progress_cb=progress_cb,
                    model_label=model_file.name,
                    should_stop=should_stop,
                )
                _use_openai()  # lazy openai (cold-start pass 2); test-patchable global
                client = OpenAI(base_url=f"{base_url}/v1", api_key="local", timeout=10, max_retries=0)
                served = [m.id for m in client.models.list().data]
                if not any(model_file.name in mid or model_file.stem in mid for mid in served):
                    raise RuntimeError(
                        f"port {candidate} is not serving the expected model "
                        f"(served: {served}, expected: {model_file.name})"
                    )
                logger.info("llama-server ready: port=%d model=%s", candidate, model_file.name)
                return proc, base_url, log_path
            except DownloadCancelled:
                _terminate_proc(proc)
                _untrack_server_proc(proc)
                raise
            except _ServerDied as e:
                errors.append(f"port {candidate}: {e}")
                _terminate_proc(proc)
                _untrack_server_proc(proc)
                break
            except Exception as e:
                errors.append(f"port {candidate}: {e}")
                _terminate_proc(proc)
                _untrack_server_proc(proc)
            except BaseException:
                # KeyboardInterrupt / SystemExit (or any non-Exception
                # BaseException) landing between Popen and readiness must not
                # orphan the half-started server: it would survive the run
                # holding VRAM pinned (convention #5 hygiene). Clean up, then
                # re-raise untouched (2026-12-22 audit).
                _terminate_proc(proc)
                _untrack_server_proc(proc)
                raise
    finally:
        log_f.close()

    raise RuntimeError(
        "Could not start a verified llama-server.\nDetails:\n- "
        + "\n- ".join(errors)
        + f"\n\nLast log lines:\n{_log_tail(log_path)}"
    )


# --- Retryable HTTP statuses (2026-12-22 cross-audit Phase 1) ----------------
# 408 Request Timeout, 429 Too Many Requests and every 5xx are TRANSIENT
# server-side conditions: they say nothing about the request payload, so they
# must never fall through a parameter-variant ladder — re-sending a "lighter"
# variant against a rate limit or a dying server only burns patience and can
# deepen the outage. Instead the ladders in _create_completion back off ONCE
# (stop-aware, so a user Stop during the wait still wins) and retry the SAME
# payload; a second failure re-raises untouched.
_RETRYABLE_HTTP_STATUSES = frozenset({408, 429})
_RETRYABLE_BACKOFF_SEC = 2.0


def _is_retryable_status(exc: BaseException) -> bool:
    """True for transient HTTP statuses worth one patient retry (408, 429, 5xx)."""
    status = getattr(exc, "status_code", None)
    if isinstance(status, bool) or not isinstance(status, int):
        return False
    return status in _RETRYABLE_HTTP_STATUSES or 500 <= status <= 599


def _stop_aware_backoff(seconds: float, should_stop: Callable[[], bool] | None = None) -> None:
    """Sleep up to ``seconds`` in 0.25 s slices, aborting early on user stop.

    A retry backoff must never outlast the user's Stop click: when
    ``should_stop`` flips during the wait, :class:`RunStopped` propagates so
    batch runners surface a cancellation instead of burning the retry.
    """
    deadline = time.monotonic() + max(0.0, float(seconds))
    while True:
        if should_stop is not None and should_stop():
            raise RunStopped("Retry backoff interrupted by user stop.")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        time.sleep(min(0.25, remaining))


_MAX_TOKENS_PARAM_HINT_RE = re.compile(
    r"max_completion_tokens|unsupported parameter|not supported", re.IGNORECASE
)


def _is_max_tokens_param_error(exc: BaseException) -> bool:
    """True when a 4xx response rejects the ``max_tokens`` request parameter.

    Newer OpenAI reasoning/chat endpoints (and some OpenAI-compatible gateways)
    answer ``max_tokens`` with HTTP 400 — e.g. ``Unsupported parameter:
    'max_tokens' is not supported with this model. Use 'max_completion_tokens'
    instead.`` (caught live 2026-12-21 on the Tier-2 model-card analysis of
    ``Qwen/Qwen3.5-9B``). Per project convention #3 ``_create_completion`` is
    the single completion path, so the ``max_tokens`` -> ``max_completion_tokens``
    translation lives here: such calls are retried once with the renamed
    parameter. Only 4xx errors that explicitly complain about ``max_tokens``
    qualify — unrelated validation/rate-limit errors are never rewritten.
    """
    status = getattr(exc, "status_code", None)
    if not isinstance(status, int) or not (400 <= status < 500):
        return False
    msg = str(exc)
    if "max_tokens" not in msg:
        return False
    return bool(_MAX_TOKENS_PARAM_HINT_RE.search(msg))


_TEMPERATURE_PARAM_HINT_RE = re.compile(
    r"temperature.{0,160}?(?:not support|unsupported)|"
    r"(?:unsupported|not support).{0,160}?temperature|"
    r"only the default \(1\) value",
    re.IGNORECASE | re.DOTALL,
)


def _is_temperature_param_error(exc: BaseException) -> bool:
    """True when a 4xx response rejects an explicit ``temperature`` value.

    OpenAI reasoning models (and OpenAI-compatible gateways serving them)
    only accept the default temperature: sending ``temperature=0.0`` is
    answered with HTTP 400 — e.g. ``Unsupported value: 'temperature' does not
    support 0.0 with this model. Only the default (1) value is supported.``
    (caught live 2026-12-21 on the Tier-2 model-card analysis, right after the
    ``max_tokens`` -> ``max_completion_tokens`` fix landed). Per project
    convention #3 ``_create_completion`` is the single completion path, so the
    fix lives in its retry ladder: such calls are retried once WITHOUT
    ``temperature`` so the server falls back to its default (1). Only 4xx
    errors that explicitly complain about ``temperature`` qualify — unrelated
    validation/rate-limit errors are never rewritten.
    """
    status = getattr(exc, "status_code", None)
    if not isinstance(status, int) or not (400 <= status < 500):
        return False
    msg = str(exc)
    if "temperature" not in msg.lower():
        return False
    return bool(_TEMPERATURE_PARAM_HINT_RE.search(msg))


# Anthropic / strict-gateway compatibility (2026-12-21 Anthropic task): optional
# sampling & transport kwargs that strict OpenAI-compatible gateways (Anthropic's
# /v1 chat-completions, some proxies) may reject with a 4xx "unsupported/unexpected
# parameter" error even though the OpenAI spec allows them. When the server NAMES one
# of these in its 4xx rejection, ``_laddered_create`` strips it from the payload,
# remembers the strip in ``param_state`` (later request variants never resend it) and
# retries. Parameters owned by the dedicated ladders (``max_tokens`` /
# ``max_completion_tokens``, ``temperature``) are never stripped here — they are
# renamed/dropped by their own one-shot fixes.
_STRIPPABLE_COMPLETION_KWARGS = frozenset({
    "frequency_penalty", "presence_penalty", "logit_bias", "seed", "top_p",
    "stop", "n", "stream_options", "chat_template_kwargs",
})


def _rejected_strippable_params(exc: BaseException) -> set[str]:
    """Return the strippable kwargs an HTTP 4xx rejection NAMES in its message.

    Detection is deliberately conservative: only 4xx errors qualify, and only
    identifiers that are BOTH mentioned in the message AND members of
    ``_STRIPPABLE_COMPLETION_KWARGS`` — random error text can never trigger a
    strip, and the ladder-owned params (``max_tokens`` /
    ``max_completion_tokens`` / ``temperature``) are not in the set.
    """
    status = getattr(exc, "status_code", None)
    if not isinstance(status, int) or not (400 <= status < 500):
        return set()
    mentioned = {m.group(0).lower() for m in re.finditer(r"[A-Za-z_][A-Za-z0-9_]*", str(exc))}
    return mentioned & _STRIPPABLE_COMPLETION_KWARGS


def _kw_without_dropped(kw: dict[str, Any], dropped: set[str]) -> dict[str, Any]:
    """Copy ``kw`` without the dropped kwargs (``chat_template_kwargs`` lives inside ``extra_body``)."""
    if not dropped:
        return dict(kw)
    out = {k: v for k, v in kw.items() if k not in dropped}
    if "chat_template_kwargs" in dropped and isinstance(out.get("extra_body"), dict):
        eb = {k: v for k, v in out["extra_body"].items() if k != "chat_template_kwargs"}
        if eb:
            out["extra_body"] = eb
        else:
            out.pop("extra_body", None)
    return out


# --- Per-endpoint parameter capability cache (2026-12-23 reasoning-endpoint noise task) ------------
# Reasoning-era OpenAI-compatible endpoints (gpt-6-luna & co.) answer the canonical
# chat-completions payload with a cascade of HTTP 400s and only accept it once
#   * ``max_tokens``           -> renamed to ``max_completion_tokens``;
#   * ``temperature``          -> dropped (the server default of 1 applies);
#   * ``chat_template_kwargs`` -> stripped from ``extra_body``.
# Which parameters an endpoint rejects is a STABLE property of the endpoint+model
# pair, yet the ladder re-learned it on every single call: three extra HTTP 400
# round-trips PER PROMPT (plus three noisy console lines). The cache below
# remembers those rejections for the lifetime of the process, so from the second
# call on, the accepted payload goes out on the FIRST attempt.
#
# The cache is deliberately conservative:
#   * key   = (normalized base URL, model name) — a rule learned from one
#     server/model is never applied to a different one;
#   * value = an immutable :class:`EndpointCapabilities`, merged (never
#     overwritten) under a module-level lock so concurrent batch threads are safe;
#   * clients exposing no usable ``base_url`` (bare stubs / unit tests) get NO key
#     and therefore NO caching — their ladder behaves exactly as before.


@dataclass(frozen=True)
class EndpointCapabilities:
    """Immutable snapshot of the request parameters one (base URL, model) rejects."""

    rejects_chat_template_kwargs: bool = False
    uses_max_completion_tokens: bool = False
    rejects_temperature: bool = False
    rejects_kwargs: frozenset[str] = frozenset()


_CAP_CACHE: dict[tuple[str, str], EndpointCapabilities] = {}
_CAP_CACHE_LOCK = threading.RLock()


def _normalize_base_url(client: Any) -> str:
    """Stable cache-key form of ``client.base_url`` (``""`` when it cannot be known).

    ``http://LocalHost:8080/v1/`` and ``http://localhost:8080/v1`` address the
    same endpoint, so scheme and host are lower-cased and any trailing slash is
    dropped; the path stays verbatim (``/v1`` vs. a reverse-proxy prefix is
    meaningful). A client with no base URL yields ``""``: an unidentified
    endpoint must never inherit another endpoint's learned rules, so callers
    switch the cache off for them.
    """
    raw = getattr(client, "base_url", None)
    if raw is None:
        return ""
    try:
        text = str(raw).strip()
    except Exception:  # pragma: no cover - exotic base_url objects only
        return ""
    text = text.rstrip("/")
    if not text:
        return ""
    parts = urlsplit(text)
    if not parts.scheme or not parts.netloc:
        return text.lower()
    return f"{parts.scheme.lower()}://{parts.netloc.lower()}{parts.path}".rstrip("/")


def _capability_key(client: Any, model_name: str) -> tuple[str, str] | None:
    """Cache key for ``client`` + ``model_name``, or ``None`` when unkeyable (no base URL)."""
    base = _normalize_base_url(client)
    if not base:
        return None
    return (base, str(model_name).strip())


def _get_capabilities(key: tuple[str, str] | None) -> EndpointCapabilities:
    """Snapshot of the parameters already learned for ``key`` (empty when unknown)."""
    if key is None:
        return EndpointCapabilities()
    with _CAP_CACHE_LOCK:
        return _CAP_CACHE.get(key, EndpointCapabilities())


def _remember_rejection(
    key: tuple[str, str] | None,
    *,
    chat_template_kwargs: bool = False,
    max_completion_tokens: bool = False,
    temperature: bool = False,
    kwargs: Iterable[str] = (),
) -> None:
    """Merge one learned HTTP 400 adaptation into the cache (thread-safe, monotonic).

    Flags are only ever ADDED — a later call can never un-learn a rejection, so
    the payload the ladder settles on stays stable for the whole session.
    """
    if key is None:
        return
    extra = frozenset(kwargs)
    if not (chat_template_kwargs or max_completion_tokens or temperature or extra):
        return
    with _CAP_CACHE_LOCK:
        cur = _CAP_CACHE.get(key, EndpointCapabilities())
        _CAP_CACHE[key] = EndpointCapabilities(
            rejects_chat_template_kwargs=cur.rejects_chat_template_kwargs or chat_template_kwargs,
            uses_max_completion_tokens=cur.uses_max_completion_tokens or max_completion_tokens,
            rejects_temperature=cur.rejects_temperature or temperature,
            rejects_kwargs=cur.rejects_kwargs | extra,
        )


def _new_param_state(caps: EndpointCapabilities) -> dict[str, Any]:
    """Per-call ladder state, pre-seeded from the capabilities learned so far."""
    state: dict[str, Any] = {
        "token_param": "max_completion_tokens" if caps.uses_max_completion_tokens else "max_tokens",
        "drop_temperature": bool(caps.rejects_temperature),
        "dropped_kwargs": set(caps.rejects_kwargs),
    }
    if caps.rejects_chat_template_kwargs:
        state["dropped_kwargs"].add("chat_template_kwargs")
    return state


def clear_capability_cache() -> int:
    """Forget every learned endpoint capability (tests / session reset); returns the count dropped."""
    with _CAP_CACHE_LOCK:
        dropped = len(_CAP_CACHE)
        _CAP_CACHE.clear()
    return dropped


def _create_completion(
    client: OpenAI,
    model_name: str,
    messages: list[dict],
    max_tokens: int,
    temperature: float,
    enable_thinking: bool,
    on_chunk: Callable[[int], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> Any:
    from types import SimpleNamespace

    kwargs: dict[str, Any] = dict(
        model=model_name,
        messages=messages,
        max_tokens=max_tokens,
        temperature=temperature,
    )

    # Reasoning-model parameter-fix state, shared by EVERY request variant of
    # this call: once the server has rejected 'max_tokens' or an explicit
    # 'temperature', later variants (and the empty-content retry) never resend
    # them. One retry ladder therefore covers models that reject BOTH.
    # ``dropped_kwargs`` (2026-12-21 Anthropic task) persists the strict-gateway
    # strips the same way across variants.
    #
    # 2026-12-23: the state is PRE-SEEDED from the per-endpoint capability cache,
    # so an endpoint+model pair that already answered 400 in an earlier call
    # sends its accepted payload on the FIRST attempt instead of re-running the
    # three-step ladder (three wasted round-trips) for every single prompt.
    cap_key = _capability_key(client, model_name)
    caps = _get_capabilities(cap_key)
    if cap_key is not None and (
        caps.rejects_chat_template_kwargs or caps.uses_max_completion_tokens
        or caps.rejects_temperature or caps.rejects_kwargs
    ):
        logger.debug(
            "Reusing learned parameter profile for '%s' @ %s (token_param=%s, "
            "drop_temperature=%s, dropped_kwargs=%s); the first attempt already carries "
            "the accepted payload.",
            model_name,
            cap_key[0],
            "max_completion_tokens" if caps.uses_max_completion_tokens else "max_tokens",
            bool(caps.rejects_temperature),
            sorted(
                caps.rejects_kwargs
                | ({"chat_template_kwargs"} if caps.rejects_chat_template_kwargs else set())
            ),
        )
    param_state = _new_param_state(caps)

    def _laddered_create(base_kw: dict[str, Any]) -> Any:
        """One completion call plus the one-shot parameter-fix ladders.

        Fixes, applied to a COPY of ``base_kw`` (each at most once; BOTH can
        fire on the same 400 when a gateway reports several offenders):

        * ``_is_max_tokens_param_error`` -> rename ``max_tokens`` to
          ``max_completion_tokens`` and retry;
        * ``_is_temperature_param_error`` -> drop ``temperature`` entirely and
          retry, so the server uses its default (1);
        * ``_rejected_strippable_params`` (2026-12-21 Anthropic task) -> a 4xx
          that NAMES an optional kwarg from ``_STRIPPABLE_COMPLETION_KWARGS``
          present in the payload (e.g. ``stream_options`` or the
          ``chat_template_kwargs`` extra body that Anthropic's OpenAI-compatible
          endpoint rejects) strips it and retries; the strip persists in
          ``param_state`` so later request variants never resend it.

        Anything else (unnamed 4xx, 5xx, auth, ...) is re-raised untouched for
        the OUTER ladder (request-variant / thinking-kwargs fallback) to handle.

        Every adaptation is logged at DEBUG — these are expected, self-healing
        steps of a normal run, not warnings a user should see on the console —
        and is recorded in the per-endpoint capability cache, so a later call to
        the same endpoint+model starts straight from the accepted payload.
        """
        kw = dict(base_kw)
        if param_state["drop_temperature"]:
            kw.pop("temperature", None)
        if param_state["token_param"] != "max_tokens":
            kw[param_state["token_param"]] = kw.pop("max_tokens", max_tokens)
        kw = _kw_without_dropped(kw, param_state["dropped_kwargs"])
        while True:
            try:
                return client.chat.completions.create(**kw)
            except Exception as e:
                max_bad = _is_max_tokens_param_error(e)
                temp_bad = _is_temperature_param_error(e)
                if max_bad or temp_bad:
                    fix_max = max_bad and param_state["token_param"] == "max_tokens"
                    fix_temp = temp_bad and not param_state["drop_temperature"]
                    if not (fix_max or fix_temp):
                        raise  # even the fixed payload is rejected; nothing left to try here
                    if fix_max:
                        param_state["token_param"] = "max_completion_tokens"
                        kw.pop("max_tokens", None)
                        kw["max_completion_tokens"] = max_tokens
                        logger.debug(
                            "Server rejects 'max_tokens' (HTTP %s); retrying with 'max_completion_tokens'.",
                            getattr(e, "status_code", None),
                        )
                        _remember_rejection(cap_key, max_completion_tokens=True)
                    if fix_temp:
                        param_state["drop_temperature"] = True
                        kw.pop("temperature", None)
                        logger.debug(
                            "Server rejects explicit 'temperature' (HTTP %s); retrying without it "
                            "so the server default (1) is used.",
                            getattr(e, "status_code", None),
                        )
                        _remember_rejection(cap_key, temperature=True)
                    continue
                # Generic strict-gateway strip (2026-12-21 Anthropic task): only
                # 4xx errors that NAME a strippable kwarg PRESENT in this payload
                # qualify; each kwarg is stripped at most once (param_state), so
                # the loop always terminates. Unnamed 4xx fall through to the
                # OUTER variant ladder untouched.
                drop = _rejected_strippable_params(e) - param_state["dropped_kwargs"]
                present = {
                    name for name in drop
                    if (
                        isinstance(kw.get("extra_body"), dict)
                        and "chat_template_kwargs" in kw["extra_body"]
                        if name == "chat_template_kwargs"
                        else name in kw
                    )
                }
                if not present:
                    raise
                param_state["dropped_kwargs"] |= present
                kw = _kw_without_dropped(kw, param_state["dropped_kwargs"])
                logger.debug(
                    "Server rejects %s (HTTP %s); retrying without it.",
                    ", ".join(f"'{p}'" for p in sorted(present)),
                    getattr(e, "status_code", None),
                )
                _remember_rejection(
                    cap_key,
                    chat_template_kwargs="chat_template_kwargs" in present,
                    kwargs=present - {"chat_template_kwargs"},
                )

    if on_chunk is not None:
        usage_kw = {"stream_options": {"include_usage": True}}
        think_kw = {"extra_body": {"chat_template_kwargs": {"enable_thinking": enable_thinking}}}
        # Deneme merdiveni: (1) tam payload, (2) chat_template_kwargs olmadan, (3) ciplak.
        # 4xx HTTP hatalari bir sonraki asamaya duser (mevcut davranis); EK OLARAK
        # 200-OK cevabin ICERIGI BOSA da bir sonraki asamaya gecilir (sunucu/sablon
        # chat_template_kwargs veya stream_options uyumsuzlugu vacialari icin).
        stream_kw = {"stream": True}
        attempts = [
            ("full", {**kwargs, **usage_kw, **think_kw, **stream_kw}),
            ("no-think-kwarg", {**kwargs, **usage_kw, **stream_kw}),
            ("bare", {**kwargs, **stream_kw}),
        ]

        last_detail = ""
        retryable_retried = False
        for i, (label, call_kw) in enumerate(attempts):
            try:
                # _laddered_create absorbs the reasoning-model parameter 400s
                # (max_tokens -> max_completion_tokens rename and/or dropping
                # temperature) INSIDE this variant (convention #3); anything
                # else 4xx falls through to the next request variant.
                stream = _laddered_create(call_kw)
            except Exception as e:
                if _is_retryable_status(e):
                    # 408/429/5xx are transient, NOT payload problems: never
                    # fall through to a lighter variant — one stop-aware
                    # backoff retry of the SAME variant, then re-raise
                    # (2026-12-22 audit).
                    if retryable_retried:
                        raise
                    retryable_retried = True
                    logger.warning(
                        "Stream attempt '%s' hit retryable HTTP %s; backing off once "
                        "and retrying the same variant.",
                        label, getattr(e, "status_code", None),
                    )
                    _stop_aware_backoff(_RETRYABLE_BACKOFF_SEC, should_stop)
                    stream = _laddered_create(call_kw)  # a second failure propagates
                else:
                    status = getattr(e, "status_code", None)
                    if status is not None and 400 <= status < 500 and i < len(attempts) - 1:
                        last_detail = f"{label}: HTTP {status}"
                        logger.warning("Stream attempt '%s' failed (%s); trying next variant.", label, e)
                        continue
                    raise

            content_parts: list[str] = []
            reasoning_parts: list[str] = []
            chunk_count = 0
            usage_tokens = 0
            finish_reason = ""
            last_ui = 0.0

            try:
                for chunk in stream:
                    if should_stop is not None and should_stop():
                        # Mid-stream Stop (2026-12-22 audit): propagate
                        # RunStopped so batch runners surface a cancellation
                        # instead of recording a partial answer or an
                        # empty-content diagnostic error.
                        raise RunStopped("Generation stopped by user mid-stream.")
                    u = getattr(chunk, "usage", None)
                    if u and getattr(u, "completion_tokens", None):
                        usage_tokens = int(u.completion_tokens)
                    choices = getattr(chunk, "choices", None) or []
                    if choices:
                        ch = choices[0]
                        fr = getattr(ch, "finish_reason", None)
                        if fr:
                            finish_reason = str(fr)
                        delta = getattr(ch, "delta", None)
                        if delta is None:
                            delta = getattr(ch, "message", None)  # bazi sunucular message bicimi gonderir
                        if delta is not None:
                            c_txt = getattr(delta, "content", None)
                            r_txt = getattr(delta, "reasoning_content", None)
                            if c_txt:
                                content_parts.append(c_txt)
                            if r_txt:
                                reasoning_parts.append(r_txt)
                            if c_txt or r_txt:
                                chunk_count += 1
                                now = time.monotonic()
                                if now - last_ui >= 0.10:
                                    last_ui = now
                                    on_chunk(chunk_count)
            finally:
                # close() must run on mid-stream exceptions too (broken pipe,
                # server disconnect, RunStopped): an unclosed SDK stream leaks
                # the underlying HTTP connection until garbage collection
                # (2026-12-22 audit).
                close_fn = getattr(stream, "close", None)
                if callable(close_fn):
                    try:
                        close_fn()
                    except Exception:
                        pass

            content_joined = "".join(content_parts)
            reasoning_joined = "".join(reasoning_parts)

            if content_joined.strip() or reasoning_joined.strip():
                msg = SimpleNamespace(content=content_joined, reasoning_content=reasoning_joined)
                usage = SimpleNamespace(completion_tokens=usage_tokens or chunk_count)
                resp = SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=usage)
                if i > 0:
                    resp._retry_note = (
                        "Server returned EMPTY content with the full payload "
                        "(chat_template_kwargs + stream_options); succeeded on request variant "
                        f"'{label}'. The server or its chat template may not support these options."
                    )
                return resp

            if should_stop is not None and should_stop():
                # Stream ended empty exactly as the user stopped: surface a
                # cancellation, not an empty-content diagnostic error.
                raise RunStopped("Generation stopped by user before any content arrived.")

            last_detail = (
                f"{label}: HTTP 200 but EMPTY content "
                f"(finish_reason={finish_reason or 'n/a'}, content_chunks={chunk_count})"
            )
            if i < len(attempts) - 1:
                continue
            raise RuntimeError(
                f"'{model_name}' returned EMPTY content on all {len(attempts)} request variants. "
                f"Last attempt -> {last_detail}. "
                "Likely causes: a custom/broken chat template inside the GGUF, the server "
                "mis-handling the enable_thinking chat_template_kwargs, or the model emitting "
                "nothing for this prompt. Check the llama-server log (models/*.log) and try "
                "toggling Thinking Mode."
            )

        msg = SimpleNamespace(content="", reasoning_content="")
        usage = SimpleNamespace(completion_tokens=0)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=usage)

    def _call(with_think: bool) -> Any:
        """One non-streaming completion call (optionally with thinking kwargs).

        Goes through ``_laddered_create`` so the reasoning-model parameter
        fixes (max_tokens -> max_completion_tokens rename and/or dropping
        temperature) apply here too — and persist via ``param_state`` for the
        empty-content retry below.
        """
        kw: dict[str, Any] = dict(
            model=model_name, messages=messages,
            max_tokens=max_tokens, temperature=temperature,
        )
        if with_think:
            kw["extra_body"] = {"chat_template_kwargs": {"enable_thinking": enable_thinking}}
        return _laddered_create(kw)

    # 4xx ladder: (1) thinking kwargs + max_tokens (+ temperature). The
    # parameter fixes live in _laddered_create (max_tokens ->
    # max_completion_tokens rename and/or dropping temperature on reasoning-
    # model 400s, each once, in one shared ladder); on OTHER 4xx
    # (chat_template_kwargs unsupported) -> retry without the thinking kwargs
    # (existing behavior).
    with_think = True
    retryable_retried = False
    while True:
        try:
            resp = _call(with_think)
            break
        except Exception as e:
            if _is_retryable_status(e):
                # 408/429/5xx: transient — one stop-aware backoff retry of the
                # SAME payload, then re-raise. Never a payload-variant
                # fall-through: the with_think retry below stays for 4xx
                # (2026-12-22 audit).
                if retryable_retried:
                    raise
                retryable_retried = True
                logger.warning(
                    "Retryable server status (HTTP %s); backing off once and "
                    "retrying the same request.",
                    getattr(e, "status_code", None),
                )
                _stop_aware_backoff(_RETRYABLE_BACKOFF_SEC, should_stop)
                resp = _call(with_think)  # a second failure propagates
                break
            status = getattr(e, "status_code", None)
            if status is not None and 400 <= status < 500 and with_think:
                logger.debug(
                    "Server seems not to support chat_template_kwargs (HTTP %s); retrying without it.",
                    status,
                )
                # Teach the cache ONLY when the 400 actually names the kwarg: this
                # branch also fires for unrelated 4xx errors, and a false rule
                # would silently strip thinking kwargs from every later prompt.
                if "chat_template_kwargs" in _rejected_strippable_params(e):
                    _remember_rejection(cap_key, chat_template_kwargs=True)
                with_think = False
                continue
            raise

    if resp is not None:
        _choices = getattr(resp, "choices", None) or []
        _msg = getattr(_choices[0], "message", None) if _choices else None
        _c = str(getattr(_msg, "content", "") or "").strip() if _msg is not None else ""
        _r = str(getattr(_msg, "reasoning_content", "") or "").strip() if _msg is not None else ""
        if not _c and not _r and not (should_stop is not None and should_stop()):
            try:
                resp2 = _call(False)
            except Exception:
                resp2 = None
            if resp2 is not None:
                ch2 = getattr(resp2, "choices", None) or []
                m2 = getattr(ch2[0], "message", None) if ch2 else None
                c2 = str(getattr(m2, "content", "") or "").strip() if m2 is not None else ""
                r2 = str(getattr(m2, "reasoning_content", "") or "").strip() if m2 is not None else ""
                if c2 or r2:
                    resp2._retry_note = (
                        "Server returned EMPTY content with chat_template_kwargs; "
                        "succeeded on the retry without it."
                    )
                    return resp2
            raise RuntimeError(
                f"'{model_name}' returned EMPTY content (non-streaming, both with and "
                "without chat_template_kwargs)."
            )
    return resp


def _build_messages(item: dict, system_prompt: str) -> list[dict]:
    messages: list[dict] = []
    if system_prompt.strip():
        messages.append({"role": "system", "content": system_prompt.strip()})
    messages.append({"role": "user", "content": item["prompt"]})
    return messages


def _extract_answer(resp: Any, enable_thinking: bool = False) -> tuple[str, bool]:
    """Return (formatted_answer, has_real_thinking_block)."""
    choices = getattr(resp, "choices", None)
    if not choices:
        raise RuntimeError("Server returned an empty choices list.")
    msg = choices[0].message
    content = (getattr(msg, "content", None) or "").strip()
    reasoning = (getattr(msg, "reasoning_content", None) or "").strip()

    if enable_thinking:
        if reasoning and content:
            return f"<think>\n{reasoning}\n</think>\n\n{content}", True
        if "<think>" in content and "</think>" in content:
            after_close = content.split("</think>", 1)[1].strip()
            if after_close:
                return content, True
            cleaned_only = _strip_think_tags(content) or content.replace("<think>", "").replace("</think>", "").strip()
            return cleaned_only, False
        if reasoning and not content:
            return reasoning, False
        return content, False

    if content:
        return _strip_think_tags(content), bool(reasoning) or ("<think>" in content)
    return reasoning, False


def _extract_tokens(resp: Any, answer: str) -> int:
    usage = getattr(resp, "usage", None)
    n_tok = getattr(usage, "completion_tokens", None) if usage else None
    if not n_tok:
        n_tok = max(1, len(answer.split()))
    return int(n_tok)


def _smooth_gen_fraction(tokens_generated: int, max_tokens: int) -> float:
    """Smoothly advance generation progress [0.0..0.98] without stalling on large max_tokens budgets."""
    n = max(0, int(tokens_generated))
    if n <= 0:
        return 0.0
    cap = max(1, int(max_tokens))
    linear_part = n / cap
    effective_horizon = min(cap, 96)
    smooth_part = n / (n + effective_horizon * 0.45)
    return min(0.98, max(linear_part, smooth_part))


def run_gguf_batch(
    gguf_path: str | Path,
    server_bin: str | Path,
    items: list[dict],
    system_prompt: str = "",
    temperature: float = 0.0,
    max_tokens: int = 256,
    enable_thinking: bool = False,
    port: int = 8089,
    progress_cb: Callable[[float, float, str], None] | None = None,
    context_size: int = 2048,
    request_timeout: float = 120.0,
    should_stop: Callable[[], bool] | None = None,
) -> list[dict]:
    model_file = Path(gguf_path)
    binary_file = Path(server_bin)
    if not model_file.exists():
        raise FileNotFoundError(f"GGUF file not found: {model_file}")
    if not binary_file.exists():
        raise FileNotFoundError(f"llama-server binary not found: {binary_file}")
    _validate_items(items)
    if not items:
        logger.warning("run_gguf_batch: items is empty; the server will not be started.")
        return []

    if progress_cb:
        progress_cb(0.15, 1.0, f"[{model_file.name}] Loading model into llama.cpp server...")

    proc, base_url, _log_path = _start_verified_server(
        binary_file,
        model_file,
        temperature,
        port,
        context_size=context_size,
        progress_cb=progress_cb,
        should_stop=should_stop,
    )

    if progress_cb:
        progress_cb(0.40, 1.0, f"[{model_file.name}] Server ready, generating response...")

    results: list[dict] = []
    try:
        _use_openai()  # lazy openai (cold-start pass 2); test-patchable module global
        client = OpenAI(
            base_url=f"{base_url}/v1", api_key="local",
            timeout=request_timeout, max_retries=1,
        )
        total = len(items)

        for idx, item in enumerate(items, start=1):
            if should_stop is not None and should_stop():
                logger.info("run_gguf_batch aborted by should_stop at item %d/%d.", idx, total)
                break

            def _on_stream_chunk(n_chunks: int, _idx=idx) -> None:
                if progress_cb is not None:
                    fin = _smooth_gen_fraction(n_chunks, max_tokens)
                    progress_cb(
                        0.40 + 0.60 * ((_idx - 1 + fin) / max(total, 1)),
                        1.0,
                        f"[{model_file.name}] Generating ({n_chunks}/{max_tokens} tokens)...",
                    )

            try:
                t0 = time.perf_counter()
                resp = _create_completion(
                    client,
                    model_file.name,
                    _build_messages(item, system_prompt),
                    max_tokens,
                    temperature,
                    enable_thinking,
                    on_chunk=_on_stream_chunk if progress_cb else None,
                    should_stop=should_stop,
                )
                elapsed = time.perf_counter() - t0

                answer, has_think = _extract_answer(resp, enable_thinking=enable_thinking)
                n_tok = _extract_tokens(resp, answer)
                think_warn = ""
                if enable_thinking and not has_think:
                    think_warn = (
                        f"Thinking Mode (<think>) is enabled, but '{model_file.name}' "
                        "did not emit reasoning tags (unsupported by model/template)."
                    )

                _retry_note = str(getattr(resp, "_retry_note", "") or "")
                if _retry_note and not think_warn:
                    think_warn = _retry_note
                latency_sec, tok_per_sec = _report_timing(elapsed, n_tok)
                results.append({
                    "id": item["id"],
                    "answer": answer,
                    "tokens": n_tok,
                    "latency_sec": latency_sec,
                    "tok_per_sec": tok_per_sec,
                    "error": "",
                    "thinking_warning": think_warn,
                })
            except RunStopped:
                # User stopped mid-item (2026-12-22 audit): surface the
                # cancellation instead of recording it as a per-item error.
                logger.info("run_gguf_batch aborted by RunStopped at item %d/%d.", idx, total)
                raise
            except Exception as e:
                logger.exception("Item %d/%d failed: %s", idx, total, e)
                results.append({
                    "id": item.get("id") if isinstance(item, dict) else None,
                    "answer": "",
                    "tokens": 0,
                    "latency_sec": 0.0,
                    "tok_per_sec": 0.0,
                    "error": str(e),
                    "thinking_warning": "",
                })

            if progress_cb:
                status = "ERROR" if results[-1]["error"] else "OK"
                progress_cb(0.40 + 0.60 * (idx / max(total, 1)), 1.0, f"[{model_file.name}] {idx}/{total} {status}")

        return results
    finally:
        _terminate_proc(proc)
        _untrack_server_proc(proc)
        free_vram()


def _transformers_version_tuple() -> tuple[int, int]:
    tf = _use_transformers()  # lazy transformers (cold-start task)
    parts: list[int] = []
    for chunk in str(tf.__version__).split(".")[:2]:
        m = re.match(r"\d+", chunk)
        parts.append(int(m.group()) if m else 0)
    while len(parts) < 2:
        parts.append(0)
    return (parts[0], parts[1])


class _HfWeightProgressBridge:
    """Forward transformers' internal tqdm shard/tensor loading progress to progress_cb (15% -> 40%)."""

    def __init__(self, progress_cb: Callable[[float, float, str], None] | None, label: str) -> None:
        self._cb = progress_cb
        self._label = label
        self._patches: list[tuple[Any, str, Any]] = []

    def __enter__(self):
        if self._cb is None:
            return self
        try:
            import tqdm as _tqdm_mod
            import tqdm.auto as _tqdm_auto
            import transformers.modeling_utils as _mu
            import transformers.utils.logging as _hf_log

            base_cls = getattr(_tqdm_auto, "tqdm", None) or getattr(_tqdm_mod, "tqdm", None)
            if base_cls is None:
                return self

            cb = self._cb
            label = self._label

            class _PatchedTqdm(base_cls):
                def __init__(self, *args, **kwargs):
                    super().__init__(*args, **kwargs)
                    self._last_emit = 0.0

                def update(self, n=1):
                    res = super().update(n)
                    total = getattr(self, "total", None) or 0
                    curr = getattr(self, "n", 0) or 0
                    desc = str(getattr(self, "desc", "") or "").lower()
                    if total > 0 and ("weight" in desc or "shard" in desc or "loading" in desc or total >= 2):
                        now = time.monotonic()
                        if curr >= total or (now - self._last_emit) >= 0.10:
                            self._last_emit = now
                            ratio = max(0.0, min(1.0, curr / total))
                            bar_frac = 0.15 + 0.25 * ratio
                            cb(bar_frac, 1.0, f"[{label}] Loading weights ({curr}/{total}) | {ratio * 100:.0f}%")
                    return res

            target_mods: list[Any] = [_hf_log, _mu, _tqdm_auto, _tqdm_mod]
            for mname, mod in list(sys.modules.items()):
                if mod is not None and (
                    mname.startswith("transformers.") or mname.startswith("huggingface_hub.")
                ):
                    if getattr(mod, "tqdm", None) is not None:
                        target_mods.append(mod)

            seen_ids: set[int] = set()
            for mod in target_mods:
                if id(mod) in seen_ids:
                    continue
                seen_ids.add(id(mod))
                orig = getattr(mod, "tqdm", None)
                if orig is not None and orig is not _PatchedTqdm:
                    self._patches.append((mod, "tqdm", orig))
                    setattr(mod, "tqdm", _PatchedTqdm)
        except Exception:
            pass
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        for mod, attr, orig in reversed(self._patches):
            try:
                setattr(mod, attr, orig)
            except Exception:
                pass
        self._patches.clear()
        return False


def _load_hf_model(
    model_id: str,
    dtype: Any,
    device: str,
    local_only: bool = False,
    progress_cb: Callable[[float, float, str], None] | None = None,
    model_label: str = "",
) -> AutoModelForCausalLM:
    # The return annotation stays a lazily-evaluated string (PEP 563 via
    # `from __future__ import annotations`); materialize the global here so the
    # from_pretrained call below resolves (lazy import, cold-start task).
    _use_hf_classes()
    tv = _transformers_version_tuple()
    dtype_kw = "dtype" if tv >= (4, 56) else "torch_dtype"
    base_kw: dict[str, Any] = {"local_files_only": True} if local_only else {}
    attempts = [
        {**base_kw, dtype_kw: dtype, "use_kernels": False, "attn_implementation": "sdpa"},
        {**base_kw, dtype_kw: dtype, "attn_implementation": "sdpa"},
        {**base_kw, dtype_kw: dtype},
        {**base_kw},
    ]
    last_err: Exception | None = None
    with _HfWeightProgressBridge(progress_cb, model_label or model_id):
        for kw in attempts:
            try:
                return AutoModelForCausalLM.from_pretrained(model_id, **kw).to(device)
            except (TypeError, ValueError) as e:  # #7: bazi surumler kwarg icin ValueError atiyor
                last_err = e
                logger.warning("from_pretrained rejected kwargs (%s); retrying with fewer.", e)
    raise last_err if last_err else RuntimeError("Model could not be loaded.")



def _apply_chat_template_safe(tokenizer: Any, messages: list[dict], enable_thinking: bool) -> tuple[str, bool]:
    """Return (formatted_prompt, thinking_supported)."""
    if getattr(tokenizer, "chat_template", None) is None and not hasattr(tokenizer, "apply_chat_template"):
        return "\n\n".join(m["content"] for m in messages if m.get("content")), False

    try:
        rendered = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
        return rendered, True
    except TypeError as e:
        logger.warning("Chat template does not support enable_thinking (%s); applying template without it.", e)
        try:
            rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            return rendered, False
        except Exception:
            return "\n\n".join(m["content"] for m in messages if m.get("content")), False
    except Exception as e:
        logger.warning("Tokenizer has no chat_template (%s); falling back to plain prompt text.", e)
        parts = [m["content"] for m in messages if m.get("content")]
        return "\n\n".join(parts), False

def run_hf_batch(
    model_id_or_path: str,
    items: list[dict],
    system_prompt: str = "",
    temperature: float = 0.0,
    max_tokens: int = 256,
    enable_thinking: bool = False,
    progress_cb: Callable[[float, float, str], None] | None = None,
    seed: int | None = None,
    should_stop: Callable[[], bool] | None = None,
    download_cb: Callable[[str, float], None] | None = None,
    hf_token: str | None = None,
) -> list[dict]:
    _validate_items(items)
    if not items:
        logger.warning("run_hf_batch: items is empty.")
        return []

    # Lazy heavy ML imports (cold-start task, 2026-12-23): resolve through the
    # module-global helpers so monkeypatched stubs (tests/test_runner.py) win
    # and the real torch/transformers load at most once per process.
    torch = _use_torch()
    _use_hf_classes()

    if torch.cuda.is_available():
        device = "cuda"
    elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    if seed is not None:
        torch.manual_seed(seed)

    results: list[dict] = []
    total = len(items)
    tokenizer = None
    model = None
    try:
        is_local_dir = Path(model_id_or_path).exists()

        try:
            _validate_causal_lm_config(model_id_or_path, local_only=is_local_dir)
            resolved_model_dir = _ensure_hf_model_cached(
                model_id_or_path,
                hf_token=hf_token,
                download_cb=download_cb,
                should_stop=should_stop,
            )
            if progress_cb:
                progress_cb(0.15, 1.0, f"[{model_id_or_path}] Loading weights into memory...")

            local_model_str = str(resolved_model_dir)
            tokenizer = AutoTokenizer.from_pretrained(local_model_str, local_files_only=True)
            model = _load_hf_model(
                local_model_str,
                dtype,
                device,
                local_only=True,
                progress_cb=progress_cb,
                model_label=model_id_or_path,
            )

        except (DownloadCancelled, RuntimeError):
            raise
        except Exception as exc:
            raise _format_hf_exception(model_id_or_path, exc) from exc

        model.eval()

        if progress_cb:
            progress_cb(0.40, 1.0, f"[{model_id_or_path}] Weights loaded, generating response...")

        ctx = getattr(getattr(model, "config", None), "model_max_length", None)
        if not isinstance(ctx, int) or ctx <= 0 or ctx > 1_000_000:
            ctx = 4096
        max_len = max(128, ctx - max_tokens)

        eos_id = getattr(tokenizer, "eos_token_id", None)
        pad_id = getattr(tokenizer, "pad_token_id", None)

        for idx, item in enumerate(items, start=1):
            if should_stop is not None and should_stop():
                logger.info("run_hf_batch aborted by should_stop at item %d/%d.", idx, total)
                break

            try:
                messages = _build_messages(item, system_prompt)
                text, thinking_supported = _apply_chat_template_safe(tokenizer, messages, enable_thinking)
                inputs = tokenizer(text, return_tensors="pt", truncation=True, truncation_side="left", max_length=max_len).to(device)
                if inputs["input_ids"].shape[1] >= max_len:
                    logger.warning("Item %d prompt hit the context limit (%d) and was truncated.", idx, max_len)

                do_sample = temperature > 0.0
                gen_kwargs: dict[str, Any] = {
                    "max_new_tokens": max_tokens,
                    "do_sample": do_sample,
                }
                if do_sample:
                    gen_kwargs["temperature"] = temperature
                if eos_id is not None:
                    gen_kwargs["eos_token_id"] = eos_id
                if pad_id is not None:
                    gen_kwargs["pad_token_id"] = pad_id

                if progress_cb is not None:
                    def _hf_tok_cb(gen_toks: int, _idx=idx) -> None:
                        fin = _smooth_gen_fraction(gen_toks, max_tokens)
                        progress_cb(
                            0.40 + 0.60 * ((_idx - 1 + fin) / max(total, 1)),
                            1.0,
                            f"[{model_id_or_path}] Generating ({gen_toks}/{max_tokens} tokens)...",
                        )

                    gen_kwargs["stopping_criteria"] = StoppingCriteriaList(
                        [_cancel_stopping_criteria_cls()(should_stop=should_stop, on_token=_hf_tok_cb)]
                    )
                elif should_stop is not None:
                    gen_kwargs["stopping_criteria"] = StoppingCriteriaList(
                        [_cancel_stopping_criteria_cls()(should_stop=should_stop)]
                    )

                if device == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.inference_mode():
                    out_ids = model.generate(**inputs, **gen_kwargs)
                if device == "cuda":
                    torch.cuda.synchronize()
                elapsed = time.perf_counter() - t0

                new_tokens = out_ids[0][inputs["input_ids"].shape[1]:]
                raw_answer = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
                has_think = "<think>" in raw_answer
                answer = raw_answer if enable_thinking else _strip_think_tags(raw_answer)
                n_tok = len(new_tokens)
                think_warn = ""
                if enable_thinking and (not thinking_supported or not has_think):
                    think_warn = (
                        f"Thinking Mode (<think>) is enabled, but '{model_id_or_path}' "
                        "does not support reasoning mode."
                    )

                latency_sec, tok_per_sec = _report_timing(elapsed, int(n_tok))
                results.append({
                    "id": item["id"],
                    "answer": answer,
                    "tokens": int(n_tok),
                    "latency_sec": latency_sec,
                    "tok_per_sec": tok_per_sec,
                    "error": "",
                    "thinking_warning": think_warn,
                })
            except RunStopped:
                # User stopped mid-item (2026-12-22 audit): surface the
                # cancellation instead of recording it as a per-item error.
                logger.info("run_hf_batch aborted by RunStopped at item %d/%d.", idx, total)
                raise
            except Exception as e:
                logger.exception("Item %d/%d failed: %s", idx, total, e)
                results.append({
                    "id": item.get("id") if isinstance(item, dict) else None,
                    "answer": "",
                    "tokens": 0,
                    "latency_sec": 0.0,
                    "tok_per_sec": 0.0,
                    "error": str(e),
                    "thinking_warning": "",
                })

            if progress_cb:
                status = "ERROR" if results[-1]["error"] else "OK"
                progress_cb(0.40 + 0.60 * (idx / max(total, 1)), 1.0, f"[{model_id_or_path}] {idx}/{total} {status}")

        return results
    finally:
        if model is not None:
            del model
        if tokenizer is not None:
            del tokenizer
        free_vram()


# --- Built-in local runner judge client (2026-12-24 unification task) --------------------
# The legacy Tier-2 / judge "local endpoint" mechanism required an EXTERNAL
# OpenAI-compatible server (Ollama / LM Studio / Unsloth / vLLM / custom URL) to
# be up and reachable — when none was running, every analysis died with
# ``APIConnectionError: Connection error.``. The unified mechanism picks models
# from the on-disk discovery (``[HF Cache]`` / ``[Local models/]`` — the shared
# ``search_local_models`` / ``discover_local_models`` scanner behind the rich UI
# selector) and executes them through THIS module's built-in runners:
# ``run_gguf_batch`` (llama.cpp) and ``run_hf_batch`` (Transformers). No
# external server is configured, started, or needed anywhere in the path.

#: Context window for built-in runner judge completions. Tier-2 model-card
#: analysis sends a smart-truncated card (<= 15K chars ~ <= 6K tokens, Turkish
#: inflates ~1.3x) PLUS a generous >= 2500-token structured output budget, so
#: the judge context is generous by design (the local SUITE judge uses 8192
#: for much shorter pairwise prompts — ``core.eval_judge.LOCAL_JUDGE_CONTEXT_SIZE``).
LOCAL_RUNNER_JUDGE_CONTEXT_SIZE = 16_384


class _LocalRunnerCompletionsShim:
    """``client.chat.completions`` surface — routes every completion to the built-in runner."""

    def __init__(self, owner: "LocalRunnerJudgeClient") -> None:
        self._owner = owner

    def create(self, **kwargs: Any) -> Any:
        return self._owner._run_completion(kwargs)


class _LocalRunnerChatShim:
    """``client.chat`` surface (OpenAI-SDK shape: ``chat.completions.create``)."""

    def __init__(self, owner: "LocalRunnerJudgeClient") -> None:
        self.completions = _LocalRunnerCompletionsShim(owner)


class LocalRunnerJudgeClient:
    """OpenAI-SDK-shaped completion client over the BUILT-IN local runner.

    Drop-in ``client`` for the project's single completion path
    (``_create_completion`` -> ``client.chat.completions.create``): the Tier-2
    model-card analysis (and any other judge call) can be routed to a model
    that is ALREADY ON DISK without configuring or starting an external
    server — the legacy Ollama / LM Studio / manual model-name mechanism is
    gone for good.

    ``spec`` — one entry of the on-disk discovery (``search_local_models`` /
    ``discover_local_models`` results, i.e. what the shared UI selector
    returns)::

        {"type": "gguf" | "hf", "value": <gguf path | HF repo id>, "label": ...}

    * ``gguf`` -> :func:`run_gguf_batch`: starts ``tools/llama-server`` for the
      call, verifies it serves the expected model, and shuts it down again —
      the exact path Model A / Model B GGUF runs use.
    * ``hf``   -> :func:`run_hf_batch`: Transformers + chat template — the
      exact path HF-cache safetensors runs use.

    Generous budgets by design: ``max_tokens`` comes from the caller (Tier-2
    passes ``TIER2_LOCAL_MAX_TOKENS`` >= 2500), ``context_size`` defaults to
    :data:`LOCAL_RUNNER_JUDGE_CONTEXT_SIZE` and ``request_timeout`` to 900 s so
    long CPU generations are never cut off. ``should_stop`` is forwarded
    (convention #2); an aborted/short batch raises :class:`RunStopped` so a ⏹️
    cancel is never mistaken for a model failure. Inference errors surface as
    plain exceptions carrying the runner's own message — the Tier-2 worker
    turns them into per-model notes (actionable warnings), never a silent skip.

    ``close()`` is a safety no-op: every ``create()`` call cleans up its own
    server process / weights (both batch runners free VRAM in ``finally``).
    """

    def __init__(
        self,
        spec: dict,
        *,
        server_bin: str | Path | None = None,
        hf_token: str | None = None,
        should_stop: Callable[[], bool] | None = None,
        context_size: int = LOCAL_RUNNER_JUDGE_CONTEXT_SIZE,
        request_timeout: float = 900.0,
        max_tokens: int | None = None,
    ) -> None:
        self._spec = dict(spec or {})
        self._type = str(self._spec.get("type") or "").strip().lower()
        self._value = str(self._spec.get("value") or "").strip()
        self._server_bin = server_bin
        self._hf_token = hf_token
        self._should_stop = should_stop
        self._context_size = int(context_size)
        self._request_timeout = float(request_timeout)
        # Caller-owned default output budget (Tier-2 passes
        # TIER2_LOCAL_MAX_TOKENS): used when a completion request carries no
        # ``max_tokens`` of its own.
        self._max_tokens = max(0, int(max_tokens or 0))
        if not self._value:
            raise ValueError(
                "LocalRunnerJudgeClient: the local model spec carries no value "
                "(expected {'type': 'gguf'|'hf', 'value': <path|repo id>})."
            )

    @property
    def chat(self) -> _LocalRunnerChatShim:
        """OpenAI-SDK-shaped ``chat`` namespace (``chat.completions.create``)."""
        return _LocalRunnerChatShim(self)

    def _run_completion(self, kw: dict) -> Any:
        """One judge completion — messages in, OpenAI-style response object out."""
        from types import SimpleNamespace

        messages = [m for m in (kw.get("messages") or []) if isinstance(m, dict)]
        system_parts = [
            str(m.get("content") or "")
            for m in messages
            if str(m.get("role") or "").strip().lower() == "system"
        ]
        other_parts = [
            str(m.get("content") or "")
            for m in messages
            if str(m.get("role") or "").strip().lower() != "system"
        ]
        system_prompt = "\n\n".join(p.strip() for p in system_parts if p.strip())
        prompt = "\n\n".join(p.strip() for p in other_parts if p.strip())
        if not prompt:
            raise ValueError(
                "LocalRunnerJudgeClient: the completion request carried no user "
                "message to analyze."
            )
        max_tokens = int(
            kw.get("max_tokens") or kw.get("max_completion_tokens") or self._max_tokens or 1024
        )
        temp = kw.get("temperature")
        temperature = 0.0 if temp is None else float(temp)
        items = [{"id": "local-judge", "prompt": prompt}]
        if self._type == "gguf":
            rows = run_gguf_batch(
                gguf_path=self._value,
                server_bin=self._server_bin,
                items=items,
                system_prompt=system_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                enable_thinking=False,
                context_size=self._context_size,
                request_timeout=self._request_timeout,
                should_stop=self._should_stop,
            )
        elif self._type == "hf":
            rows = run_hf_batch(
                model_id_or_path=self._value,
                items=items,
                system_prompt=system_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                enable_thinking=False,
                should_stop=self._should_stop,
                hf_token=self._hf_token,
            )
        else:
            raise ValueError(
                f"LocalRunnerJudgeClient: unsupported local spec type "
                f"{self._type!r} (expected 'gguf' or 'hf' from the on-disk "
                "discovery selector)."
            )
        rows = list(rows or [])
        if not rows:
            # Both batch runners ``break`` out (returning no rows) when
            # should_stop fires — a short batch IS a stop signal (the same
            # contract core.eval_judge._require_full_batch enforces).
            raise RunStopped("Built-in local runner aborted by user stop signal.")
        row = rows[0] if isinstance(rows[0], dict) else {}
        err = str(row.get("error") or "").strip()
        if err:
            raise RuntimeError(
                f"Built-in local runner failed on '{self._value}': {err}"
            )
        answer = str(row.get("answer") or "")
        n_tok = int(row.get("tokens") or 0) or max(1, len(answer.split()))
        return SimpleNamespace(
            choices=[SimpleNamespace(
                message=SimpleNamespace(
                    content=answer, reasoning_content=None, role="assistant"
                ),
                finish_reason="stop",
            )],
            usage=SimpleNamespace(
                completion_tokens=n_tok, prompt_tokens=0, total_tokens=n_tok
            ),
            model=self._value,
            _retry_note="",
        )

    def close(self) -> None:
        """Safety no-op — each create() call already frees its server / VRAM."""
        free_vram()
