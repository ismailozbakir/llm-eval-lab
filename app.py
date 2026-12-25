from __future__ import annotations

# Diagnostic: dump the Python traceback of all threads on a fatal crash (segfault).
# Enables the "monitoring" plan for the intermittent Polars segfault — see ROADMAP
# "Known Issues & Monitoring". Zero behavior/perf change; only fires on a fatal signal.
import faulthandler
faulthandler.enable()

import html
import os
os.environ["HF_HUB_DISABLE_XET"] = "1"

import re
import tempfile
import threading
import time
from pathlib import Path
from typing import Callable

import streamlit as st
from dotenv import load_dotenv

from core.hardware import HardwareProfile, detect_hardware
from core.installer import (
    DownloadCancelled,
    _cleanup_dir,
    check_llama_cpp_status,
    detect_platform,
    ensure_llama_cpp,
    get_installed_info,
)

from core.judge import (
    apply_pending_deprecation_update,
    check_deprecation_updates,
    get_default_judge_model,
    get_trending_judge_models,
    recommend_judge_model,
    sync_judge_catalog_status,
    sync_openai_pricing_cache,
)

# Unified chat-capable model filter (ROADMAP Priority-2 "Text-only modality
# guard", 2026-12-21): one classifier (core/model_filter.py) + one externalized
# rule set (assets/chat_model_filter.json) shared by model_selector, the Arena
# judge pickers and Eval Lab — hides non-chat models (embeddings/rerankers/
# audio/diffusion/vision/OCR/reward/aux sidecars) while VLM chat models stay.
from core.model_filter import (
    chat_only_enabled,
    classify_hf_repo,
    filter_api_models,
    filter_gguf_paths,
    filter_hf_gguf_files,
    filter_local_entries,
    format_all_hidden_note,
    format_count_caption,
    format_filter_caption,
    format_non_chat_typed_note,
    get_filter_ui_labels,
)

from core.runner import (
    _format_bytes,
    ANTHROPIC_BASE_URL,
    discover_gguf_models,
    discover_local_models,
    fetch_openai_model_sizes,
    fetch_openai_models,
    list_hf_gguf_files,
    make_stop_check,
    purge_orphan_server_procs,
    resolve_local_api_key,
    RunStopped,
    search_local_models,
    get_model_badge_specs,
)

from core.telemetry import (
    ensure_telemetry_server,
    load_live_monitor_pref,
    save_live_monitor_pref,
)

BASE_DIR = Path(__file__).resolve().parent
ENV_FILE = BASE_DIR / ".env"

load_dotenv(ENV_FILE, override=True)

# --- App version (v0.2.0 bump, 2026-12-22) ----------------------------------------
# Single source of truth: pyproject.toml's ``version``, read back through the
# installed distribution metadata (importlib.metadata). The project intentionally
# runs UN-installed (``[tool.uv] package = false``), so the lookup raises
# PackageNotFoundError in normal dev/CI runs — the fallback constant keeps the
# sidebar version caption honest without requiring an editable install. Bump
# APP_VERSION_FALLBACK together with pyproject.toml on every release.
APP_VERSION_FALLBACK = "0.5.1"


def get_app_version() -> str:
    """Return the app version: dist metadata first, ``APP_VERSION_FALLBACK`` otherwise."""
    try:
        from importlib.metadata import version as _metadata_version

        resolved = str(_metadata_version("llm-eval-lab")).strip()
    except Exception:
        resolved = ""  # uninstalled (PackageNotFoundError) or any metadata hiccup
    return resolved or APP_VERSION_FALLBACK


# Sidebar page-navigation enlargement (2026-12-21 UX task): Streamlit's classic
# multi-page mode renders every pages/*.py entry inside [data-testid="stSidebarNav"]
# with small, low-contrast default link styling — easy to miss and easy to
# mis-click. Every entry script (app · Arena · Eval Lab) injects this block at
# module top — immediately after st.set_page_config(...) — so the enlarged links
# are part of the FIRST paint instead of arriving late (2026-12-21 FOUC fix).
# Font sizes are rem-based, so they scale in lockstep with `baseFontSize = 18`
# in .streamlit/config.toml (the frontend root is `html{font-size:18px}`,
# painted pre-Python): the default nav label (`sm` = 0.875rem = 15.75px) and
# this override (1.08rem = 19.44px) share one root from the first frame — no
# reflow against a 16px default when the CSS lands.
# The links are noticeably LARGER (1.08rem), BOLDER (600) and HIGH-CONTRAST
# (#f8fafc on the theme's #131720 sidebar) with comfortable padding. Injected
# via st.markdown (not the theme file) so it stays a small, clearly-scoped
# override that survives theme swaps; Streamlit's own active-page highlight is
# untouched.
_SIDEBAR_NAV_CSS = """
<style>
[data-testid="stSidebarNav"] a,
[data-testid="stSidebarNav"] a:visited,
[data-testid="stSidebarNavLink"],
[data-testid="stSidebarNav"] a span,
[data-testid="stSidebarNavLink"] span,
[data-testid="stSidebarNav"] a p {
    font-size: 1.08rem !important;
    font-weight: 600 !important;
    color: #f8fafc !important;
    line-height: 1.45 !important;
}
[data-testid="stSidebarNav"] a {
    display: block !important;
    padding: 0.5rem 0.7rem !important;
    border-radius: 8px !important;
}
[data-testid="stSidebarNav"] a:hover {
    color: #7dd3fc !important;
    background-color: rgba(56, 189, 248, 0.10) !important;
}
[data-testid="stSidebarNav"] ul {
    display: flex !important;
    flex-direction: column !important;
    gap: 0.35rem !important;
}
[data-testid="stSidebarNav"] li {
    list-style: none !important;
    margin: 0 !important;
}
</style>
"""

st.set_page_config(
    page_title="LLM Eval Lab",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded",
)

# First-paint fix (2026-12-21 FOUC): emit the sidebar-nav CSS as the very first
# element of every run — immediately after set_page_config and before any heavy
# rendering below — so the enlarged nav links paint on first render instead of
# flashing Streamlit's small default sidebar nav while the imports above finish.
# The dark palette itself is painted even earlier by .streamlit/config.toml,
# before any Python executes. render_sidebar no longer re-injects this block (it
# stays idempotent — exactly one <style> block per run); pages/1_Arena.py and
# pages/2_Eval_Lab.py perform the same injection at their own module top.
st.markdown(_SIDEBAR_NAV_CSS, unsafe_allow_html=True)


def _load_css(css_path: Path) -> None:
    if css_path.exists():
        st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


_TRAILING_PCT_RE = re.compile(r"\s*\|\s*%?\d+(?:\.\d+)?%?\s*$")

def render_progress_bar(slot, fraction: float, text: str) -> None:
    """Render a thick progress bar with live centered percentage overlay."""
    clamped = max(0.0, min(1.0, float(fraction)))
    clean_text = _TRAILING_PCT_RE.sub("", str(text or "")).strip()
    pct_str = f"%{clamped * 100:.1f}"
    slot.markdown(
        f'<div class="run-prog-wrap">'
        f'<div class="run-prog-caption">{html.escape(clean_text)}</div>'
        f'<div class="run-prog-bg">'
        f'<div class="run-prog-fill" style="width: {clamped * 100:.1f}%;"></div>'
        f'<span class="run-prog-pct">{pct_str}</span>'
        f'</div></div>',
        unsafe_allow_html=True,
    )


def _attach_script_run_ctx(thread: threading.Thread) -> None:
    """Attach the CURRENT ScriptRunContext to ``thread`` — call it right BEFORE
    ``thread.start()`` for every daemon worker (2026-12-23 console-noise task).

    Streamlit's framework internals (delta bookkeeping, telemetry, the
    Arrow-bytes profiler, ...) call ``get_script_run_ctx()`` on WHATEVER thread
    happens to run the code; on a bare worker thread that logs
    ``Thread '<name>': missing ScriptRunContext! This warning can be ignored
    when running in bare mode.`` — the console noise this helper removes.
    ``add_script_run_ctx(thread, ctx)`` copies the script thread's live context
    onto the worker so those internal lookups resolve quietly.

    STRICT RULE (unchanged): attaching the context only silences framework
    noise — daemon workers KEEP writing exclusively into their plain state
    dicts and on-disk caches; they never touch ``st.session_state`` and never
    call a single ``st.*`` render/widget function.

    Defensive by design: the import falls back across Streamlit releases and
    the whole body is wrapped in ``try/except Exception``, so bare-mode callers
    (plain ``pytest`` runs, scripts outside ``streamlit run`` — where
    ``get_script_run_ctx(suppress_warning=True)`` returns ``None``) degrade to
    a silent no-op instead of raising.
    """
    try:
        try:
            # Canonical public re-export path (Streamlit >= 1.32).
            from streamlit.runtime.scriptrunner import (
                add_script_run_ctx,
                get_script_run_ctx,
            )
        except ImportError:  # pragma: no cover — legacy Streamlit module layout
            try:
                from streamlit.runtime.scriptrunner.script_run_context import (
                    add_script_run_ctx,
                    get_script_run_ctx,
                )
            except ImportError:  # pragma: no cover — current internal layout
                from streamlit.runtime.scriptrunner_utils.script_run_context import (
                    add_script_run_ctx,
                    get_script_run_ctx,
                )
        ctx = get_script_run_ctx(suppress_warning=True)
        if ctx is not None:
            add_script_run_ctx(thread, ctx)
    except Exception:
        # Bare mode / unexpected Streamlit build: silent no-op — never break
        # the caller (unit tests run without any script-run context).
        pass


@st.cache_resource
def get_hardware_profile() -> HardwareProfile:
    return detect_hardware(BASE_DIR)

def _save_env_var(var_name: str, value: str) -> None:
    """Write or update a single KEY=VALUE entry in .env and reload immediately.

    Atomic rewrite (2026-12-22 Phase-3 hardening): the new content is written
    to a temporary file in the SAME directory and swapped in with
    ``os.replace`` — a crash/power loss mid-save can never leave a
    half-written .env behind (the old file either stays fully intact or is
    fully replaced). On any failure the temp file is removed and the original
    .env (and ``os.environ``) stay untouched.
    """
    cleaned = value.strip()
    lines: list[str] = []
    pattern = re.compile(rf"^\s*{re.escape(var_name)}\s*=")
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
            if not pattern.match(line):
                lines.append(line)
    if cleaned:
        lines.append(f"{var_name}={cleaned}")
    payload = "\n".join(lines) + ("\n" if lines else "")
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{ENV_FILE.name}.", suffix=".tmp", dir=str(ENV_FILE.parent)
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(payload)
        os.replace(tmp_path, ENV_FILE)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    if cleaned:
        os.environ[var_name] = cleaned
    else:
        os.environ.pop(var_name, None)
    if var_name == "HF_TOKEN":
        if cleaned:
            os.environ["HUGGING_FACE_HUB_TOKEN"] = cleaned
        else:
            os.environ.pop("HUGGING_FACE_HUB_TOKEN", None)
    load_dotenv(ENV_FILE, override=True)

def init_session_state() -> None:
    hw = get_hardware_profile()
    defaults = {
        "data_engine": "polars",
        "platform_choice": "auto",
        "openai_api_key": os.getenv("OPENAI_API_KEY", ""),
        # Anthropic (Claude) cloud credential (2026-12-21 Anthropic task): seeded
        # from .env so the "Anthropic (Claude)" preset + judge picker work on a
        # fresh session; strictly separate from OPENAI_API_KEY.
        "anthropic_api_key": os.getenv("ANTHROPIC_API_KEY", ""),
        "hf_token": os.getenv("HF_TOKEN", ""),
        "judge_model": get_default_judge_model(),
        "judge_lang": "tr",
        "system_prompt": "",
        "temperature": 0.0,
        "max_tokens": hw.default_max_tokens,
        "enable_thinking": False,
        "prev_enable_thinking": False,
        # show_hw_monitor ("Live Monitor") is intentionally NOT a static default:
        # it is seeded from .cache/ui_prefs.json right below the defaults loop,
        # so the user's choice persists across app restarts (2026-12-23 UX).
        # 💬 Chat-only model filter is DEFAULT-ON (ROADMAP Priority-2 modality
        # guard): every model_selector / judge picker renders a toggle seeded
        # from this key via render_chat_filter_toggle().
        "chat_only_models": True,
        "deprecation_snoozed": False,
        "runtime_running": False,
        "runtime_job": None,
        "runtime_snoozed": False,
        "runtime_update_checked_plat": None,
        "runtime_pending_update": None,
        # NOTE (2026-12-24 unification task, amended by the local-bridge
        # restore): the legacy local-endpoint session keys (api_ollama_url /
        # api_lmstudio_url / api_unsloth_url / api_unsloth_cmd /
        # api_custom_url / api_custom_key) are no longer SEEDED here and the
        # sidebar "API Server & Custom Endpoints" expander stays removed —
        # model_selector's "OpenAI-Compatible API" branch reads them through
        # st.session_state.get(...) with the inline bridge defaults (Ollama
        # http://localhost:11434/v1, LM Studio http://localhost:1234/v1,
        # Unsloth/vLLM http://127.0.0.1:8888/v1, Custom URL ""), so the local
        # bridges work without the expander. Only the cloud credentials
        # (openai_api_key / anthropic_api_key / hf_token) remain seeded.
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val
    # Live Monitor visibility persists across app restarts (2026-12-23 UX):
    # seeded ONCE per session from .cache/ui_prefs.json via
    # core.telemetry.load_live_monitor_pref (defaults True when the store is
    # missing/corrupt). Every toggle change in render_sidebar() writes the new
    # state back via save_live_monitor_pref().
    if "show_hw_monitor" not in st.session_state:
        st.session_state["show_hw_monitor"] = load_live_monitor_pref()
    if "runtime_stop_event" not in st.session_state:
        st.session_state["runtime_stop_event"] = threading.Event()
    # Oturum başına 1 kez: tools/ altından başlatılmış yetim llama-server
    # süreçlerini öldür (çöken/durdurulan çalıştırmalardan kalanlar VRAM'i
    # GPU %0 kullanımda bile kilitler ve sonraki sunucu CUDA hatasıyla ölür).
    # NOT: Bu proje için tek bir Streamlit örneğinin tools/ dizinine sahip
    # olduğunu varsayar.
    if not st.session_state.get("orphan_server_sweep_done"):
        st.session_state["orphan_server_sweep_done"] = True
        purge_orphan_server_procs(BASE_DIR / "tools")


# Key for the in-flight/completed BACKGROUND llama.cpp update-check state dict
# (cold-start task, 2026-12-23). The daemon worker writes ONLY into this plain
# dict; render_sidebar() picks the outcome up on the script thread (same strict
# rule as the API-probe worker: never st.session_state from the worker, never a
# single st.* call there).
_RUNTIME_UPDATE_CHECK_KEY = "_runtime_update_check"


def _start_runtime_update_check(tools_dir: Path, resolved_plat: str) -> None:
    """Run the per-session silent llama.cpp update check in a daemon thread.

    Cold-start task (2026-12-23): ``check_llama_cpp_status`` hits the GitHub
    Releases API through ``urlopen(..., timeout=30)`` — inline it blocked the
    FIRST PAINT of ``render_sidebar()`` for up to half a minute whenever the
    API was slow or unreachable. The check now runs in the background and its
    outcome is applied by the pickup block in ``render_sidebar()`` on the next
    script rerun (the 🔔 banner may therefore appear a moment after first
    paint — acceptable for a passive notification; the explicit "Install /
    Check" button still probes synchronously with its own spinner).

    STRICT RULE (identical to the API-probe worker in ``model_selector``): the
    daemon writes ONLY into its plain state dict — never ``st.session_state``,
    never a single ``st.*`` render/widget call. ``_attach_script_run_ctx``
    copies the script thread's live context onto the worker so Streamlit's
    framework internals stay quiet ("missing ScriptRunContext" noise).
    """
    state: dict = {"done": False, "result": None, "error": None, "platform": resolved_plat}

    def _worker() -> None:
        try:
            state["result"] = check_llama_cpp_status(tools_dir, resolved_plat)
        except Exception as exc:  # offline / CI / API hiccup — silent, as before
            state["error"] = str(exc)
        finally:
            state["done"] = True

    th = threading.Thread(target=_worker, daemon=True, name="rt-update-check")
    state["thread"] = th
    st.session_state[_RUNTIME_UPDATE_CHECK_KEY] = state
    _attach_script_run_ctx(th)
    th.start()


def render_sidebar(header_fn: Callable[[], None] | None = None) -> None:
    init_session_state()

    hw = get_hardware_profile()
    with st.container():
        st.markdown('<span class="sticky-hw-anchor"></span>', unsafe_allow_html=True)
        banner_slot = st.empty()

        _, toggle_col = st.columns([4, 1])
        with toggle_col:
            show_hw = st.toggle(
                "Live Monitor",
                value=bool(st.session_state["show_hw_monitor"]),
                key="top_hw_monitor_toggle",
                help="Show or hide the real-time **GPU**, **RAM**, **CPU**, **Storage**, and **Network** telemetry bar.",
            )
        # Persist on change (2026-12-23 UX): the new state is written to
        # .cache/ui_prefs.json IMMEDIATELY (atomic mkstemp + os.replace — see
        # core.telemetry.save_live_monitor_pref), so the user's choice survives
        # app restarts; init_session_state() restores it on the next launch via
        # load_live_monitor_pref().
        show_hw = bool(show_hw)
        if show_hw != bool(st.session_state["show_hw_monitor"]):
            save_live_monitor_pref(show_hw)
        st.session_state["show_hw_monitor"] = show_hw

        if show_hw:
            with banner_slot.container():
                _render_hardware_banner()
        else:
            banner_slot.empty()

        if header_fn is not None:
            header_fn()

    with st.sidebar:
        _load_css(BASE_DIR / "assets" / "style_state_blue_sky_amber.css")
        # NOTE: _SIDEBAR_NAV_CSS is injected ONCE at module top (immediately
        # after st.set_page_config) so the enlarged links paint on first render
        # — this function deliberately does NOT re-inject it, keeping
        # render_sidebar idempotent (no duplicate <style> blocks per run).
        # 2026-12-21 FOUC fix.
        st.title("🧪 LLM Eval Lab")
        st.caption("Local Model A/B Arena & Evaluation Studio")
        st.divider()

        st.subheader(
            "1. Inference Runtime",
            help=(
                "Downloads and manages the local `llama.cpp` server binary required to run `.gguf` models.\n\n"
                "- **Target Platform:** Choose **Auto** to match your current OS, or select Windows, Linux, or macOS manually.\n"
                "- **Install / Check:** Installs the latest build with SHA-256 verification or checks for updates.\n"
                "- **Force Update:** Cleanly reinstalls the runtime binaries."
            ),
        )
        detected = detect_platform()
        plat_options = ["auto", "windows", "linux", "macos"]
        plat_labels = {
            "auto": f"Auto ({detected})",
            "windows": "Windows (CUDA)",
            "linux": "Linux (CUDA / x64)",
            "macos": "macOS (Apple Silicon)",
        }
        is_rt_running = bool(st.session_state["runtime_running"])
        selected_plat = st.selectbox(
            "Target Platform",
            options=plat_options,
            format_func=lambda x: plat_labels[x],
            index=plat_options.index(st.session_state["platform_choice"]),
            disabled=is_rt_running,
            help="Select your OS/GPU architecture for `llama.cpp` binaries, or leave on **Auto**.",
        )

        st.session_state["platform_choice"] = selected_plat
        resolved_plat = detected if selected_plat == "auto" else selected_plat

        tools_dir = BASE_DIR / "tools"
        if not is_rt_running and (tools_dir / "_staging_tmp").exists():
            _cleanup_dir(tools_dir / "_staging_tmp")

        info = get_installed_info(tools_dir, resolved_plat)
        if info:
            st.success(f"llama.cpp: `{info['tag']}` ({info['platform']})")
        else:
            st.warning(f"llama.cpp not installed for `{resolved_plat}`")

        # Background update-check pickup (cold-start task, 2026-12-23): the
        # daemon thread NEVER touches session_state — the SCRIPT thread applies
        # its outcome here, on the first rerun after completion. Stale-platform
        # guard mirrors the API-probe finalize: a result for a platform the user
        # has since switched away from is discarded.
        rt_check = st.session_state.get(_RUNTIME_UPDATE_CHECK_KEY)
        if isinstance(rt_check, dict) and rt_check.get("done"):
            st.session_state.pop(_RUNTIME_UPDATE_CHECK_KEY, None)
            res = rt_check.get("result")
            if (
                info
                and res is not None
                and rt_check.get("platform") == resolved_plat
            ):
                is_up_to_date, latest_tag, release = res
                if not is_up_to_date:
                    st.session_state["runtime_pending_update"] = {
                        "platform": resolved_plat,
                        "current_tag": info["tag"],
                        "latest_tag": latest_tag,
                        "release": release,
                    }
                    st.session_state["runtime_snoozed"] = False
                else:
                    st.session_state["runtime_pending_update"] = None

        # Açılışta (oturum başına 1 kez, kuruluysa) sessiz otomatik sürüm kontrolü
        # — BACKGROUND daemon thread since the cold-start task (2026-12-23): the
        # GitHub Releases probe (urlopen timeout=30) no longer blocks the first
        # paint; the pickup block above applies its outcome on a later rerun.
        if (
            info
            and not is_rt_running
            and st.session_state.get("runtime_update_checked_plat") != resolved_plat
        ):
            st.session_state["runtime_update_checked_plat"] = resolved_plat
            _start_runtime_update_check(tools_dir, resolved_plat)

        pending_rt = st.session_state.get("runtime_pending_update")
        has_pending_rt = bool(
            info
            and pending_rt
            and pending_rt.get("platform") == resolved_plat
            and pending_rt.get("latest_tag") != info.get("tag")
            and not is_rt_running
        )
        show_rt_prompt = has_pending_rt and not st.session_state.get("runtime_snoozed", False)

        install_clicked = False
        update_clicked = False
        stop_rt_clicked = False

        if show_rt_prompt:
            rel_data = pending_rt.get("release") or {}
            latest_tag = pending_rt["latest_tag"]
            release_url = (
                rel_data.get("html_url")
                or f"https://github.com/ggml-org/llama.cpp/releases/tag/{latest_tag}"
            )
            st.warning(
                f"🔔 **llama.cpp Update Available (`{info['tag']}` → `{latest_tag}`)**\n\n"
                f"A newer prebuilt runtime is available ([View Release Notes ↗]({release_url})). "
                "Approve to download and install:"
            )
            u_col1, u_col2 = st.columns(2)
            if u_col1.button("✅ Update", key="approve_rt_btn", type="primary", width="stretch"):
                st.session_state["runtime_stop_event"].clear()
                st.session_state["runtime_running"] = True
                st.session_state["runtime_snoozed"] = False
                st.session_state["runtime_job"] = {
                    "platform": resolved_plat,
                    "force": False,
                    "release": rel_data,
                }
                st.rerun()
            if u_col2.button("⏸ Snooze", key="snooze_rt_btn", width="stretch"):
                st.session_state["runtime_snoozed"] = True
                st.rerun()
        else:
            if has_pending_rt and st.session_state.get("runtime_snoozed", False):
                if st.button(
                    f"🔔 Review Update ({pending_rt['latest_tag']})",
                    key="resume_rt_btn",
                    width="stretch",
                ):
                    st.session_state["runtime_snoozed"] = False
                    st.rerun()

            col1, col2 = st.columns(2)
            install_clicked = col1.button(
                "Install / Check",
                key="sidebar_install_btn",
                width="stretch",
                disabled=is_rt_running,
            )
            if is_rt_running:
                stop_rt_clicked = col2.button(
                    "⏹ Stop",
                    key="sidebar_stop_rt_btn",
                    type="primary",
                    width="stretch",
                )
            else:
                update_clicked = col2.button(
                    "Force Update",
                    key="sidebar_update_btn",
                    width="stretch",
                )

        if st.session_state.get("runtime_flash_msg"):
            st.info(st.session_state.pop("runtime_flash_msg"))

        status_slot = st.empty()

        if stop_rt_clicked:
            st.session_state["runtime_stop_event"].set()
            st.session_state["runtime_running"] = False
            st.session_state["runtime_job"] = None
            _cleanup_dir(tools_dir / "_staging_tmp")
            st.session_state["runtime_flash_msg"] = "Download stopped by user. Partial files were deleted."
            st.rerun()


        if (install_clicked or update_clicked) and not is_rt_running:
            try:
                status_slot.info("Checking GitHub Releases...")
                is_up_to_date, latest_tag, release = check_llama_cpp_status(tools_dir, resolved_plat)
                st.session_state["runtime_update_checked_plat"] = resolved_plat

                if not update_clicked and is_up_to_date:
                    st.session_state["runtime_pending_update"] = None
                    st.session_state["runtime_flash_msg"] = (
                        f"llama.cpp ({resolved_plat}) is already up to date ({latest_tag})."
                    )
                    st.rerun()
                else:
                    st.session_state["runtime_stop_event"].clear()
                    st.session_state["runtime_running"] = True
                    st.session_state["runtime_snoozed"] = False
                    st.session_state["runtime_job"] = {
                        "platform": resolved_plat,
                        "force": bool(update_clicked),
                        "release": release,
                    }
                    st.rerun()
            except Exception as exc:
                status_slot.info(f"ℹ️ Could not reach a newer build right now ({exc}). Current runtime remains active.")


        if st.session_state["runtime_running"] and st.session_state["runtime_job"] is not None:
            rt_job = st.session_state["runtime_job"]
            stop_ev: threading.Event = st.session_state["runtime_stop_event"]
            render_progress_bar(status_slot, 0.0, "Starting download...")
            last_status = {"msg": ""}
            try:
                def _ui_cb(msg: str, p: float) -> None:
                    last_status["msg"] = msg
                    render_progress_bar(status_slot, max(0.0, min(1.0, p)), msg)

                exe = ensure_llama_cpp(
                    tools_dir=tools_dir,
                    target_platform=rt_job["platform"],
                    force_update=rt_job["force"],
                    progress_cb=_ui_cb,
                    should_stop=stop_ev.is_set,
                    preloaded_release=rt_job.get("release"),
                )
                st.session_state["runtime_pending_update"] = None
                st.session_state["runtime_flash_msg"] = last_status["msg"] or f"Ready: `{exe.name}`"
            except DownloadCancelled:
                _cleanup_dir(tools_dir / "_staging_tmp")
                st.session_state["runtime_flash_msg"] = "Download stopped by user. Partial files were deleted."
            except Exception as exc:
                _cleanup_dir(tools_dir / "_staging_tmp")
                st.session_state["runtime_flash_msg"] = f"Installation failed: {exc}"
            finally:
                st.session_state["runtime_running"] = False
                st.session_state["runtime_job"] = None
                st.rerun()

        st.divider()

        st.subheader(
            "2. Engine & Credentials",
            help=(
                "Configures the analytics backend, API credentials, and automated judge model.\n\n"
                "- **DataFrame Engine:** Choose **Polars** (high-speed Rust engine) or **Pandas** for report calculations.\n"
                "- **OpenAI API Key:** Required for **LLM-as-a-Judge** evaluations and OpenAI Cloud API endpoints. Saved locally to `.env`.\n"
                "- **Anthropic API Key:** Required for the **Anthropic (Claude)** API preset (Model A/B) and the Anthropic cloud judge. Saved locally to `.env` — kept strictly separate from the OpenAI key (neither is ever sent to the other provider).\n"
                "- **Hugging Face API Key:** Optional key (`hf_...`) for gated/private models (such as `google/gemma-3-270m`) and higher Hub download limits. Saved locally to `.env`.\n"
                "- **Judge Model ID:** Select a preset OpenAI judge model or choose **Custom Model ID...** to enter any model name.\n"
                "- **Judge Explanation Language:** Selects whether the Judge verdict explanation is generated in Turkish or English."
            ),
        )

        st.session_state["data_engine"] = st.radio(
            "DataFrame Engine",
            options=["polars", "pandas"],
            format_func=lambda x: "Polars (Fast)" if x == "polars" else "Pandas (Classic)",
            index=0 if st.session_state["data_engine"] == "polars" else 1,
            horizontal=True,
            help="Backend library used to compute benchmark tables, ROUGE aggregations, and bootstrap confidence intervals.",
        )

        st.session_state["openai_api_key"] = st.text_input(
            "OpenAI API Key (Optional — for LLM Judge & Cloud)",
            value=st.session_state["openai_api_key"],
            type="password",
            placeholder="sk-...",
            help="Required for automated **LLM-as-a-Judge** scoring and OpenAI Cloud endpoints.",
        )

        key_col1, key_col2 = st.columns(2)
        if key_col1.button("💾 Save Key", key="sidebar_save_env_btn", width="stretch"):
            _save_env_var("OPENAI_API_KEY", st.session_state["openai_api_key"])
            st.success("OpenAI API key saved to `.env`!")
        if key_col2.button("🗑️ Clear Key", key="sidebar_clear_env_btn", width="stretch"):
            st.session_state["openai_api_key"] = ""
            _save_env_var("OPENAI_API_KEY", "")
            st.info("OpenAI API key cleared.")
            st.rerun()

        # Anthropic (Claude) cloud credential (2026-12-21 Anthropic task): same
        # save/clear pattern as the OpenAI key; stored as ANTHROPIC_API_KEY in
        # .env and consumed by the "Anthropic (Claude)" preset + judge pickers.
        # The input deliberately carries NO widget key (mirrors the OpenAI field)
        # so Save/Clear always drive the visible value.
        st.session_state["anthropic_api_key"] = st.text_input(
            "Anthropic API Key (Optional — for Claude models & judge)",
            value=st.session_state["anthropic_api_key"],
            type="password",
            placeholder="sk-ant-...",
            help="Required for the **Anthropic (Claude)** API preset (Model A/B) and the "
                 "Anthropic cloud judge (Claude as Judge / Tier-2 model-card analyzer). "
                 "Saved locally to `.env` as `ANTHROPIC_API_KEY`. Kept strictly separate "
                 "from `OPENAI_API_KEY` — neither key is ever sent to the other provider.",
        )
        ant_col1, ant_col2 = st.columns(2)
        if ant_col1.button("💾 Save Key", key="sidebar_save_anthropic_btn", width="stretch"):
            _save_env_var("ANTHROPIC_API_KEY", st.session_state["anthropic_api_key"])
            st.success("Anthropic API key saved to `.env`!")
        if ant_col2.button("🗑️ Clear Key", key="sidebar_clear_anthropic_btn", width="stretch"):
            st.session_state["anthropic_api_key"] = ""
            _save_env_var("ANTHROPIC_API_KEY", "")
            st.info("Anthropic API key cleared.")
            st.rerun()

        st.session_state["hf_token"] = st.text_input(
            "Hugging Face API Key (Optional — for Gated Models)",
            value=st.session_state["hf_token"],
            type="password",
            placeholder="hf_...",
            help="Needed to download gated/private Hugging Face repositories and avoid Hub rate limits.",
        )

        hf_col1, hf_col2 = st.columns(2)
        if hf_col1.button("💾 Save Key", key="sidebar_save_hf_btn", width="stretch"):
            _save_env_var("HF_TOKEN", st.session_state["hf_token"])
            st.success("Hugging Face API key saved to `.env`!")
        if hf_col2.button("🗑️ Clear Key", key="sidebar_clear_hf_btn", width="stretch"):
            st.session_state["hf_token"] = ""
            _save_env_var("HF_TOKEN", "")
            st.info("Hugging Face API key cleared.")
            st.rerun()

        default_judge = get_default_judge_model()
        trending_models = get_trending_judge_models()
        # 24h-TTL catalog freshness check (offline-resilient; never stalls reruns).
        # Advice only: surfaced inside the recommender expander + the update button.
        cat_status = sync_judge_catalog_status(force=False)
        base_presets = trending_models if trending_models else [default_judge]
        judge_presets = list(dict.fromkeys(base_presets)) + ["Custom Model ID..."]
        current_judge = st.session_state.get("judge_model", default_judge)
        preset_index = (
            judge_presets.index(current_judge)
            if current_judge in judge_presets[:-1]
            else len(judge_presets) - 1
        )

        with st.expander("🧭 Smart Judge Recommender", expanded=False):
            if cat_status.get("missing"):
                st.warning(
                    "⚠️ **Judge catalog drift:** "
                    + ", ".join(f"`{m}`" for m in cat_status["missing"])
                    + " no longer appears in the official docs/pricing. Consider updating `assets/judge_data.json`."
                )
            if cat_status.get("candidates"):
                st.info(
                    f"🆕 {len(cat_status['candidates'])} documented model(s) are not in the curated catalog yet "
                    "(suggestions only — curation is your decision): "
                    + ", ".join(f"`{m}`" for m in cat_status["candidates"])
                )
            rec_tier = st.selectbox(
                "Reasoning Tier",
                options=["standard", "strong", "flagship"],
                index=1,
                format_func=lambda x: {
                    "standard": "Standard",
                    "strong": "Strong",
                    "flagship": "Flagship",
                }[x],
                key="sb_judge_rec_tier",
                help="Judging depth: Standard (fast), Strong (general A/B), or Flagship (complex reasoning).",
            )
            rec_cost = st.selectbox(
                "Cost Profile",
                options=["budget", "balanced", "premium"],
                index=1,
                format_func=lambda x: {
                    "budget": "Economic",
                    "balanced": "Balanced",
                    "premium": "Premium",
                }[x],
                key="sb_judge_rec_cost",
                help="API token cost tier: Economic, Balanced, or Premium.",
            )
            rec_prio = st.selectbox(
                "Priority",
                options=["balanced", "latency", "context", "json"],
                index=0,
                format_func=lambda x: {
                    "balanced": "Balanced",
                    "latency": "Lowest Latency",
                    "context": "Largest Context",
                    "json": "Strict JSON",
                }[x],
                key="sb_judge_rec_prio",
                help=(
                    "How the recommender trades off speed, context size, and JSON reliability once your "
                    "reasoning tier is met (the requested tier is never traded down):\n\n"
                    "- **Balanced:** Default. Combines JSON reliability, latency, and context into a single weighted score.\n"
                    "- **Lowest Latency:** Fastest models first; can accept a cheaper cost class to save time.\n"
                    "- **Largest Context:** Puts 1M-class context windows above speed and JSON rank.\n"
                    "- **Strict JSON:** Puts the most dependable structured-JSON output above speed and context.\n\n"
                    "In some tier/cost combinations one model dominates the rest on every axis, so the "
                    "recommendation legitimately stays the same for all four priorities."
                ),
            )






            rec = recommend_judge_model(
                reasoning_tier=rec_tier,
                cost_profile=rec_cost,
                priority=rec_prio,
            )

            tie_html = ""
            if rec.get("equivalents"):
                eq = ", ".join(html.escape(m) for m in rec["equivalents"])
                tie_html = (
                    "<div style='height:0.5rem;'></div>"
                    "<div style='color:#8b949e; font-size:0.85rem; line-height:1.45;'>"
                    f"ℹ️ {eq} has the exact same speed, cost, and capability in this tier. "
                    f"Since both are tied, <b style='color:#7dd3fc;'>{html.escape(rec['model'])}</b> "
                    "stays selected automatically even when you switch priority modes."
                    "</div>"
                )

            st.markdown(
                "<div style='line-height:1.55;'>"
                "<span style='color:#8b949e;'>Recommended:</span> "
                "<span style='color:#7dd3fc; font-weight:800; font-size:1.3em; letter-spacing:0.3px;'>"
                f"{html.escape(rec['model'])}</span>"
                f" <span style='color:#8b949e;'>({rec['context_k']}K ctx · 💵 "
                f"<b style='color:#fbbf24;'>{html.escape(rec['price_label'])}</b>)</span>"
                "</div>"
                + tie_html,
                unsafe_allow_html=True,
            )
            def _apply_recommended_judge() -> None:
                # fix: the 'Judge Model ID' dropdown is a keyed widget, so setting only
                # st.session_state['judge_model'] had no visible effect — the dropdown kept
                # its own widget state and then overwrote judge_model back to the old
                # preset on the next run. Sync the dropdown's widget key too; when the
                # recommended model is not one of the presets, route it through the
                # custom-model-ID input instead.
                model = rec["model"]
                st.session_state["judge_model"] = model
                if model in judge_presets:
                    st.session_state["sidebar_judge_preset"] = model
                else:
                    st.session_state["sidebar_judge_preset"] = "Custom Model ID..."
                    st.session_state["sidebar_custom_judge_input"] = model

            if rec.get("model"):
                st.button(
                    "✅ Use Recommended Judge",
                    key="sb_apply_rec_judge_btn",
                    width="stretch",
                    on_click=_apply_recommended_judge,
                )
            else:
                st.warning(
                    "Judge catalog unavailable — restore `assets/judge_data.json` "
                    "to use the recommender."
                )

        selected_judge_preset = st.selectbox(
            "Judge Model ID",
            options=judge_presets,
            index=preset_index,
            key="sidebar_judge_preset",
            help="OpenAI model used to blindly evaluate and score Model A vs. Model B responses.",
        )

        if selected_judge_preset == "Custom Model ID...":
            custom_default = "" if current_judge in judge_presets[:-1] else current_judge
            custom_judge = st.text_input(
                "Enter Custom Judge Model ID",
                value=custom_default,
                placeholder="e.g., gpt-6.3-astra, gpt-6.2-sol",
                key="sidebar_custom_judge_input",
            ).strip()
            st.session_state["judge_model"] = custom_judge or default_judge
        else:
            st.session_state["judge_model"] = selected_judge_preset

        st.session_state["judge_lang"] = st.radio(
            "Judge Explanation Language",
            options=["tr", "en"],
            format_func=lambda x: "Türkçe" if x == "tr" else "English",
            index=0 if st.session_state.get("judge_lang", "tr") == "tr" else 1,
            horizontal=True,
            key="sidebar_judge_lang",
            help="Language in which the LLM Judge writes its bullet-point verdict rationale.",
        )

        if st.session_state.get("dep_flash_msg"):
            st.success(st.session_state.pop("dep_flash_msg"))

        dep_status = check_deprecation_updates(force=False)
        if dep_status.get("has_pending") and not st.session_state.get("deprecation_snoozed", False):
            changes = dep_status.get("changes", [])
            st.warning(
                f"🔔 **OpenAI Model Deprecation Update Available ({len(changes)} changes)**\n\n"
                "New model replacement rules were fetched from the official OpenAI docs. Approve to apply these updates:"
            )
            with st.expander("📋 Current State → Proposed Changes", expanded=True):
                diff_rows = [
                    {
                        "Deprecated Model": c["model"],
                        "Current Rule": c["before"],
                        "New Rule": c["after"],
                    }
                    for c in changes
                ]
                st.dataframe(diff_rows, width="stretch", hide_index=True)

            d_col1, d_col2 = st.columns(2)
            if d_col1.button("✅ Apply", key="approve_dep_btn", type="primary", width="stretch"):
                applied_n = apply_pending_deprecation_update()
                st.session_state["deprecation_snoozed"] = False
                st.session_state["dep_flash_msg"] = f"Deprecation update applied ({applied_n} routing rules active)."
                st.rerun()
            if d_col2.button("⏸ Snooze", key="snooze_dep_btn", width="stretch"):
                st.session_state["deprecation_snoozed"] = True
                st.rerun()
        elif dep_status.get("has_pending") and st.session_state.get("deprecation_snoozed", False):
            if st.button("🔔 Review Pending Model Update", key="resume_dep_btn", width="stretch"):
                st.session_state["deprecation_snoozed"] = False
                st.rerun()

        if st.button("🔄 Check Model Updates", key="force_check_dep_btn", width="stretch"):
            try:
                latest_status = check_deprecation_updates(force=True)
                live_prices = sync_openai_pricing_cache(force=True)
                cat_status = sync_judge_catalog_status(force=True)
                st.session_state["deprecation_snoozed"] = False
                if latest_status.get("has_pending"):
                    st.rerun()
                else:
                    st.info(
                        f"Model routing table ({latest_status.get('active_count', 0)} active rules), "
                        f"pricing cache ({len(live_prices)} models) and judge catalog "
                        f"({cat_status.get('docs_model_count', 0)} documented models, checked {cat_status.get('checked_at') or '—'}) "
                        f"are up to date."
                    )
                    if cat_status.get("candidates"):
                        st.caption(
                            "🆕 Documented models not in the curated catalog (suggestions only): "
                            + ", ".join(f"`{m}`" for m in cat_status["candidates"])
                        )
                    if cat_status.get("missing"):
                        st.warning(
                            "⚠️ Catalog entries missing from official docs/pricing: "
                            + ", ".join(f"`{m}`" for m in cat_status["missing"])
                        )
            except Exception as exc:
                st.error(str(exc))

        # NOTE (2026-12-24 unification task): the legacy "⚙️ API Server & Custom
        # Endpoints" expander (Ollama URL / LM Studio URL / Unsloth / vLLM URL /
        # Custom Base URL / Custom API Key) is REMOVED — local inference runs
        # through the BUILT-IN runner (llama.cpp / Transformers) over the shared
        # on-disk discovery selector ([HF Cache] / [Local models/]), so there is
        # no external server to configure, start, or keep alive. Cloud
        # credentials (OpenAI / Anthropic keys) stay in "2. Engine & Credentials".

        st.divider()

        st.subheader(
            "3. Generation Parameters",
            help=(
                "Controls text generation settings applied identically to both Model A and Model B.\n\n"
                "- **Temperature:** Controls randomness (`0.0` = deterministic/reproducible; higher = more creative).\n"
                "- **Max New Tokens:** Hardware-adaptive limit (`512` default / `8192` max on High-End GPUs); toggling Thinking Mode always snaps the slider to the hardware-recommended value (`512` <-> `2048` on High-End GPUs), and it can be fine-tuned manually at any time.\n"
                "- **Enable Thinking Mode:** Keeps `<think>` reasoning blocks (Qwen3, DeepSeek-R1, QwQ) when ON, or strips them when OFF.\n"
                "- **System Prompt:** Optional global instruction prepended to every prompt."
            ),
        )

        st.session_state["temperature"] = st.slider(
            "Temperature",
            min_value=0.0,
            max_value=1.5,
            value=float(st.session_state["temperature"]),
            step=0.05,
            help="Sampling randomness (`0.0` = deterministic greedy output; higher = more varied responses).",
        )

        def _on_thinking_toggle() -> None:
            t_on = bool(st.session_state.get("thinking_toggle_widget", False))
            st.session_state["enable_thinking"] = t_on
            # v2.2: Mod degisiminde token limiti HER ZAMAN donanima-gore onarilan
            # degeri uygular (High-End: 512 <-> 2048; Mid: 384 <-> 1024; Entry: 256 <-> 512).
            # Onerilen-deger reset butonu kaldirildi (v2.2); kullanici degeri
            # istedigince slider'dan elle ayarlayabilir, bir sonraki mod
            # degisiminde onerilen deger yeniden uygulanir.
            auto_val = hw.thinking_max_tokens if t_on else hw.default_max_tokens
            st.session_state["max_tokens"] = auto_val
            st.session_state["max_tokens_slider"] = auto_val

        def _on_tokens_slider_change() -> None:
            st.session_state["max_tokens"] = int(
                st.session_state.get("max_tokens_slider", hw.default_max_tokens)
            )

        if "thinking_toggle_widget" not in st.session_state:
            st.session_state["thinking_toggle_widget"] = bool(st.session_state["enable_thinking"])

        st.toggle(
            "Enable Thinking Mode (<think>)",
            key="thinking_toggle_widget",
            on_change=_on_thinking_toggle,
            help="Preserves `<think>` reasoning traces for reasoning models and snaps Max New Tokens to the tier-recommended budget.",
        )

        if "max_tokens_slider" not in st.session_state:
            st.session_state["max_tokens_slider"] = min(int(st.session_state["max_tokens"]), hw.slider_max_tokens)

        st.slider(
            f"Max New Tokens ({hw.tier_label}: up to {hw.slider_max_tokens})",
            min_value=32,
            max_value=hw.slider_max_tokens,
            step=32,
            key="max_tokens_slider",
            on_change=_on_tokens_slider_change,
            help="Maximum number of tokens generated per response. Automatically adjusts when Thinking Mode is toggled.",
        )

        st.session_state["system_prompt"] = st.text_area(
            "System Prompt (Optional)",
            value=st.session_state["system_prompt"],
            height=80,
            placeholder="e.g., Answer concisely in 2 sentences.",
            help="Optional system-level instruction prepended to every prompt for both models.",
        )

        # v0.2.0 (2026-12-22): subtle build-version caption at the sidebar foot.
        st.caption(f"v{get_app_version()}")


@st.cache_data(ttl=15, show_spinner=False)
def _cached_discover_gguf(models_dir: Path) -> list[Path]:
    """Cached ``discover_gguf_models`` (cold-start task, 2026-12-23).

    The ``models/`` glob itself is cheap, but ``main()`` re-ran it on EVERY
    widget interaction; a 15 s TTL keeps reruns off the disk scan while freshly
    downloaded ``.gguf`` files still show up promptly. ``show_spinner=False`` —
    silent like the other selector caches in this block.
    """
    return discover_gguf_models(models_dir)


@st.cache_data(ttl=120, show_spinner=False)
def _cached_list_hf_ggufs(repo_id: str, hf_token: str) -> list[tuple[str, int]]:
    return list_hf_gguf_files(repo_id, hf_token=hf_token or None)


@st.cache_data(ttl=30, show_spinner=False)
def _cached_search_local_models(query: str) -> list[dict]:
    return search_local_models(query, project_models_dir=BASE_DIR / "models")


@st.cache_data(ttl=600, show_spinner=False)
def _cached_discover_local_models() -> list[dict]:
    """Full UNFILTERED on-disk scan (HF cache + models/ + local stores) — cached.

    Powers the shared local selector's "list everything on disk" default (empty
    keyword) and its actionable "no local models on disk" warning; the 10-minute
    TTL keeps widget reruns off the directory walk (freshly added models still
    show up promptly — same convention as ``_cached_discover_gguf``).
    """
    return discover_local_models(project_models_dir=BASE_DIR / "models")


def collect_local_matches(query: str = "", *, chat_only: bool | None = None) -> tuple[list[dict], list]:
    """``(matches, hidden)`` — the ONE discovery backend behind every local selector.

    ``search_local_models`` / ``discover_local_models`` (HF cache + ``models/``
    + LM Studio / Ollama on-disk copies, priority order) + the shared 💬
    chat-only modality filter (``filter_local_entries``). Query semantics:

    * ``len(query) >= 2`` -> keyword search over all local sources;
    * ``1`` char          -> no matches yet (the legacy Model A/B typing flow);
    * empty               -> EVERY model on disk (the judge selectors' default).

    ``hidden`` is ``filter_local_entries``'s ``[(entry, verdict), ...]`` list
    (feeds the localized hidden-count caption). Unit-tested WITHOUT Streamlit
    widgets in ``tests/test_model_filter.py``.
    """
    q = str(query or "").strip()
    _chat = chat_only_enabled(chat_only)
    if len(q) >= 2:
        matches = list(_cached_search_local_models(q))
    elif q:
        matches = []
    else:
        matches = list(_cached_discover_local_models())
    hidden: list = []
    if matches and _chat:
        matches, hidden = filter_local_entries(matches, chat_only=_chat)
    return matches, hidden


def render_local_matches_select(
    key_prefix: str,
    matches: list[dict],
    *,
    query: str = "",
    default_idx: int = 0,
    trailing_option: str | None = None,
    select_label: str | None = None,
) -> dict | None:
    """The shared ``[HF Cache]`` / ``[Local models/]`` selectbox + pill badges.

    Widget layer of the unified local-model selector — Model A / Model B, the
    Tier-2 judge and the Arena judge pickers all render THROUGH this function,
    so every local model selection shares the exact same discovery, the same
    stale-value guard, the same ``🔍 Found N Local Match(es)`` grammar and the
    same format/size/backend badge pills underneath. Returns the selected spec
    ``{"type", "value", "label", "source_tag", "size_bytes", "display"}`` — or
    ``None`` when the trailing option (e.g. the Hub search/download entry) was
    picked or the stored selection went stale.
    """
    options = [str(m.get("display") or "") for m in matches]
    if trailing_option:
        options = options + [str(trailing_option)]
    widget_key = f"{key_prefix}_local_match_select"
    _forget_stale_select_value(widget_key, options)
    pref_idx = 0
    if default_idx != 0:
        # Model B (default_idx != 0) prefers a Q8_0 quant when one matches —
        # the historical Model B pre-selection, now shared by every selector.
        pref_idx = next(
            (i for i, m in enumerate(matches) if "q8_0" in str(m.get("display") or "").lower()),
            0,
        )
    label = select_label or (
        f"🔍 Found {len(matches)} Local Match(es)"
        + (f" for '{query}'" if str(query or "").strip() else "")
    )
    chosen = st.selectbox(
        label,
        options=options,
        index=min(pref_idx, len(options) - 1),
        key=widget_key,
    )
    if trailing_option and chosen == trailing_option:
        return None
    selected = next((m for m in matches if str(m.get("display") or "") == chosen), None)
    if selected is None:
        return None
    spec = {
        "type": selected.get("type"),
        "value": selected.get("value"),
        "label": selected.get("label"),
        "source_tag": selected.get("source_tag"),
        "size_bytes": selected.get("size_bytes"),
        "display": selected.get("display"),
    }
    return _render_model_badges(spec)


@st.cache_data(ttl=600, show_spinner=False)
def _cached_model_badges(mtype: str, val: str, label: str, base_url: str, hf_gguf_file: str) -> list[dict[str, str]]:
    return get_model_badge_specs({
        "type": mtype,
        "value": val,
        "label": label,
        "base_url": base_url,
        "hf_gguf_file": hf_gguf_file,
    })


_BADGE_SVGS: dict[str, str] = {
    "vlm": '<svg viewBox="0 0 16 16" fill="none" stroke="#fb923c" stroke-width="1.5"><rect x="2" y="2" width="12" height="12" rx="2"/><circle cx="5.5" cy="5.5" r="1.1" fill="#fb923c" stroke="none"/><path d="M2.5 11.5l3-3 2.5 2.5 2-2 3.5 3.5"/></svg>',
    "text_gen": '<svg viewBox="0 0 16 16" fill="none" stroke="#f87171" stroke-width="1.5"><path d="M3 4h10M3 8h7M3 12h5"/><path d="M11.5 10.5l2 2-3.5 1 1-3.5 2 2z"/></svg>',
    "safetensors": '<svg viewBox="0 0 16 16" fill="none" stroke="#e2e8f0" stroke-width="1.5"><path d="M8 2L14 5.5 8 9 2 5.5 8 2z"/><path d="M2 10.5L8 14l6-3.5"/></svg>',
    "gguf": '<svg viewBox="0 0 16 16" fill="none"><rect x="1.5" y="1.5" width="13" height="13" rx="2.5" fill="#f8fafc"/><text x="8" y="10.8" text-anchor="middle" font-size="6.8" font-weight="800" font-family="Inter, sans-serif" fill="#0f172a">GG</text></svg>',
    "arch": '<svg viewBox="0 0 16 16" fill="none" stroke="#a78bfa" stroke-width="1.5"><circle cx="8" cy="3.5" r="1.6"/><circle cx="3.5" cy="12.5" r="1.6"/><circle cx="12.5" cy="12.5" r="1.6"/><path d="M7.1 4.9L4.4 11.1M8.9 4.9l2.7 6.2M5.1 12.5h5.8"/></svg>',
    "transformers": '<svg viewBox="0 0 16 16" fill="none"><circle cx="8" cy="8" r="6.5" fill="#facc15"/><circle cx="6" cy="6.8" r="0.9" fill="#0f172a"/><circle cx="10" cy="6.8" r="0.9" fill="#0f172a"/><path d="M5.5 9.6c.7 1.1 4.3 1.1 5 0" stroke="#0f172a" stroke-width="1.3" stroke-linecap="round"/></svg>',
    "engine": '<svg viewBox="0 0 16 16" fill="none" stroke="#38bdf8" stroke-width="1.5"><circle cx="8" cy="8" r="2.4"/><path d="M8 1.8v2M8 12.2v2M1.8 8h2M12.2 8h2M3.6 3.6l1.4 1.4M11 11l1.4 1.4M12.4 3.6L11 5M5 11l-1.4 1.4"/></svg>',
}

def _render_model_badges(spec: dict) -> dict:
    badges = _cached_model_badges(
        str(spec.get("type") or ""),
        str(spec.get("value") or ""),
        str(spec.get("label") or ""),
        str(spec.get("base_url") or ""),
        str(spec.get("hf_gguf_file") or ""),
    )
    if badges:
        pills = "".join(
            f'<span class="model-badge" title="{html.escape(b["tooltip"], quote=True)}">'
            f'{_BADGE_SVGS.get(b["icon"], "")}<span>{html.escape(b["text"])}</span></span>'
            for b in badges
        )
        st.markdown(f'<div class="model-badge-row">{pills}</div>', unsafe_allow_html=True)
    return spec


def render_chat_filter_toggle(key_prefix: str) -> bool:
    """💬 Shared chat-only filter toggle (default-ON) — one per picker instance.

    Label + help come from ``assets/chat_model_filter.json`` via
    ``get_filter_ui_labels`` and follow ``judge_lang`` (TR/EN). The initial
    state is seeded from ``session_state['chat_only_models']`` (set to True by
    ``init_session_state`` — the modality guard is ON by default); each picker
    gets its OWN widget key (``<key_prefix>_chat_filter``) so toggling one
    selector never disturbs another. Returns the current toggle state for the
    caller to feed into the ``core.model_filter`` list filters.
    """
    lang = str(st.session_state.get("judge_lang", "tr") or "tr")
    labels = get_filter_ui_labels(lang)
    return bool(st.toggle(
        labels["toggle_label"],
        value=chat_only_enabled(st.session_state.get("chat_only_models", True)),
        key=f"{key_prefix}_chat_filter",
        help=labels.get("toggle_help") or None,
    ))


# Wall-clock watchdog for the model-list probe poll loops (2026-12-22 audit,
# task 4): ``fetch_openai_models`` can auto-start a server and scan Studio's
# port range; if the worker ever wedges in a way that ignores ``stop_check``
# (e.g. an unresponsive process blocked in a native call), the poll-forever
# ``sleep(0.15) + st.rerun()`` loop would keep the UI hostage forever. Every
# probe stamps its start time (``t0``); the pollers compare against this
# budget, set the probe's ``stop_event`` on expiry and surface the localized
# timeout copy instead. Module-level so tests can monkeypatch it.
PROBE_WATCHDOG_SEC = 180.0


def probe_timeout_text(label: str, *, lang: str = "tr", budget: float | None = None) -> str:
    """Localized wall-clock timeout copy for a wedged model-list probe.

    Pure string helper (TR/EN via the sidebar ``judge_lang``) — unit-tested in
    ``tests/test_eval_lab_ui.py``. ``budget`` defaults to the CURRENT
    ``PROBE_WATCHDOG_SEC`` (read at call time so monkeypatched budgets and the
    threshold the poll loop used can never disagree).
    """
    if budget is None:
        budget = PROBE_WATCHDOG_SEC
    lbl = str(label or "").strip() or "?"
    if str(lang or "tr").strip().lower().startswith("tr"):
        return (
            f"⏱️ Zaman aşımı — {lbl} sunucusundan model listesi {budget:.0f} saniye içinde "
            "alınamadı. Sunucu yanıt vermiyor olabilir; lütfen uygulamayı kontrol edip "
            "🔄 ile yeniden deneyin."
        )
    return (
        f"⏱️ Timeout — could not fetch the model list from {lbl} within {budget:.0f}s. "
        "The server may be unresponsive; check the app and retry with 🔄."
    )


def _forget_stale_select_value(widget_key: str, options: list) -> None:
    """Drop a keyed selectbox's stored value when the chat filter removed its option.

    The widget KEYS stay intact (no key churn between filter states); this only
    clears a stale selection so the selectbox cannot keep returning a model the
    filter just hid (e.g. the user had ``nomic-embed-text`` selected, then the
    💬 toggle was switched ON between reruns).
    """
    current = st.session_state.get(widget_key)
    if current is not None and current not in options:
        st.session_state.pop(widget_key, None)


# The three model SOURCE families ``model_selector`` can offer — the ONE list
# its source radio is built from. There is exactly ONE model selector component
# in the whole codebase and it is NEVER restricted: Model A / Model B and every
# judge picker (Tier-2, Arena) embed this SAME widget with ALL three sources —
# no ``allowed_sources`` parameter, no filtering variant, no wrapper.
MODEL_SOURCE_OPTIONS: tuple[str, ...] = ("hf", "api", "gguf")
_MODEL_SOURCE_HELP_LINES: dict[str, str] = {
    "hf": "- **Hugging Face ID / Path:** Search local caches, download single-file GGUFs from HF Hub, or run safetensors via `transformers`.\n",
    "api": "- **OpenAI-Compatible API:** Connect to Ollama, LM Studio, Unsloth/vLLM, OpenAI Cloud, or a custom endpoint.\n",
    "gguf": "- **Local GGUF (models/):** Pick a quantized `.gguf` model stored in your local `models/` folder.\n",
}


def model_selector(
    label: str,
    key_prefix: str,
    gguf_files: list[Path],
    default_idx: int = 0,
) -> dict:
    """Render the ONE unified model selector used across the entire app.

    Supports Local GGUF, Hugging Face (Local Search, Transformers & GGUF), and
    OpenAI-Compatible APIs — the original, canonical THREE-option source radio
    (``Hugging Face ID / Path`` | ``OpenAI-Compatible API`` | ``Local GGUF
    (models/)``) with ZERO restrictions. Model A / Model B AND every judge
    picker (Tier-2 in ``pages/2_Eval_Lab.py``, Arena in ``pages/1_Arena.py``)
    embed this VERY widget unchanged: identical discovery, 💬 chat-only toggle,
    ``[HF Cache]`` / ``[Local models/]`` matching, HF Hub search/download and
    pill badges everywhere. There is NO separate local-only selector wrapper
    and NO filtered/restricted variant — this function is the ONE model
    selector component of the entire codebase, returning the standard
    ``{"type": "hf" | "gguf" | "hf_gguf" | "api", ...}`` spec.
    """
    mode_key = f"{key_prefix}_mode"

    mode = st.radio(
        f"{label} Source",
        options=list(MODEL_SOURCE_OPTIONS),
        format_func=lambda x: (
            "Hugging Face ID / Path"
            if x == "hf"
            else ("OpenAI-Compatible API" if x == "api" else "Local GGUF (models/)")
        ),
        key=mode_key,
        horizontal=True,
        help=(
            "Choose where to load this model from:\n\n"
            + "".join(_MODEL_SOURCE_HELP_LINES[s] for s in MODEL_SOURCE_OPTIONS)
        ),
    )

    # 💬 Chat-only modality guard (ROADMAP Priority-2, 2026-12-21): ONE toggle
    # per selector instance (default-ON), rendered for all three sources; the
    # state feeds the core.model_filter list filters below. Widget keys and the
    # returned spec shapes are unchanged — only the option lists get filtered.
    chat_only = render_chat_filter_toggle(key_prefix)
    judge_lang = str(st.session_state.get("judge_lang", "tr") or "tr")

    if mode == "gguf":
        if not gguf_files:
            st.warning("No `.gguf` models found in `models/`.")
            return {"type": "gguf", "value": "", "label": "None"}
        # filter_gguf_paths: aux sidecars (mmproj/...) + non-chat names/archs hidden;
        # VLM chat GGUFs (Qwen-VL, LLaVA, Gemma-3...) stay visible.
        visible_files, hidden_files = filter_gguf_paths(gguf_files, chat_only=chat_only)
        if hidden_files:
            st.caption(format_filter_caption(len(visible_files), len(hidden_files), lang=judge_lang))
        if not visible_files:
            st.info(format_all_hidden_note(len(gguf_files), lang=judge_lang))
            return {"type": "gguf", "value": "", "label": "None"}
        gguf_widget_key = f"{key_prefix}_gguf"
        _forget_stale_select_value(gguf_widget_key, visible_files)
        safe_idx = min(default_idx, len(visible_files) - 1)
        chosen = st.selectbox(
            f"Select {label}",
            options=visible_files,
            format_func=lambda p: f"{p.name} ({_format_bytes(p.stat().st_size)})",
            index=safe_idx,
            key=gguf_widget_key,
        )
        return _render_model_badges({"type": "gguf", "value": str(chosen), "label": chosen.name})

    if mode == "hf":
        default_hf = "Qwen/Qwen3.5-9B" if default_idx == 0 else "bilge"
        hf_id = st.text_input(
            f"{label} HF Repo ID, Local Path, or Search Keyword",
            value=default_hf,
            placeholder="e.g., Qwen/Qwen3.5-9B, bilge, or AlperKTS/KTS-Bilge-9B-Sohbet-GGUF",
            key=f"{key_prefix}_hf",
        ).strip()

        # Shared rich local discovery (2026-12-24 unification task): the SAME
        # collector + [HF Cache] / [Local models/] selectbox + pill-badge widget
        # every local model selection shares — the Tier-2 and Arena judge
        # pickers embed THIS selector in full (all three sources, no
        # restriction) exactly like Model A / Model B — one discovery backend
        # (collect_local_matches), one badge renderer, one stale-value guard.
        # A local match returns the spec immediately; the trailing "Search /
        # Download on Hub" option (or no match) falls through to the Hub GGUF /
        # repo-id flow below.
        local_matches, hidden_local = (
            collect_local_matches(hf_id, chat_only=chat_only)
            if hf_id and not Path(hf_id).exists()
            else ([], [])
        )
        if hidden_local:
            st.caption(format_filter_caption(len(local_matches), len(hidden_local), lang=judge_lang))
        if local_matches:
            local_spec = render_local_matches_select(
                key_prefix,
                local_matches,
                query=hf_id,
                default_idx=default_idx,
                trailing_option=f"🌐 Search / Download '{hf_id}' on Hugging Face Hub",
            )
            if local_spec is not None:
                return local_spec
        elif hidden_local:
            st.info(format_all_hidden_note(len(hidden_local), lang=judge_lang))

        gguf_candidates: list[tuple[str, int]] = []
        if hf_id and "/" in hf_id and not Path(hf_id).exists():
            try:
                gguf_candidates = _cached_list_hf_ggufs(hf_id, st.session_state.get("hf_token", ""))
            except Exception:
                gguf_candidates = []

        hidden_gguf: list = []
        if gguf_candidates and chat_only:
            # filter_hf_gguf_files: filename evidence only (header unreadable
            # before download); core.runner validation stays the runtime backstop.
            gguf_candidates, hidden_gguf = filter_hf_gguf_files(gguf_candidates, chat_only=chat_only)
            if hidden_gguf:
                st.caption(format_filter_caption(len(gguf_candidates), len(hidden_gguf), lang=judge_lang))

        if gguf_candidates:
            gguf_names = [f for f, _ in gguf_candidates]
            size_map = {f: _format_bytes(sz) if sz > 0 else "?" for f, sz in gguf_candidates}
            selected_gguf = st.selectbox(
                f"Select {label} GGUF Quantization ({len(gguf_names)} available)",
                options=gguf_names,
                format_func=lambda fn: f"{Path(fn).name} ({size_map[fn]})",
                key=f"{key_prefix}_hf_gguf_file",
            )
            local_name = Path(selected_gguf).name
            return _render_model_badges({
                "type": "hf_gguf",
                "value": hf_id,
                "hf_gguf_file": selected_gguf,
                "label": local_name,
            })

        is_valid_hf_target = bool(hf_id) and (Path(hf_id).exists() or "/" in hf_id)
        if not is_valid_hf_target:
            if hf_id:
                st.caption(
                    f"ℹ️ No local model matched `{hf_id}`. Enter a full Hugging Face repo ID (`org/model-name`) or a valid local path."
                )
            return {"type": "hf", "value": "", "label": "None"}

        # classify_hf_repo on the TYPED repo id / local path (offline: cached
        # config.json first, name patterns after): a clearly non-chat target is
        # blocked with the localized warning — the empty spec keeps the run
        # guards happy, and the note tells the user how to unblock (💬 off).
        if chat_only:
            verdict = classify_hf_repo(hf_id)
            if not verdict.is_chat:
                st.warning(format_non_chat_typed_note(hf_id, verdict.category, lang=judge_lang))
                return {"type": "hf", "value": "", "label": "None"}

        return _render_model_badges({"type": "hf", "value": hf_id, "label": hf_id})

    

    if mode == "api":
        preset_urls = {
            "Ollama (Local)": st.session_state.get("api_ollama_url", "http://localhost:11434/v1"),
            "LM Studio (Local)": st.session_state.get("api_lmstudio_url", "http://localhost:1234/v1"),
            "Unsloth / vLLM (Local)": st.session_state.get("api_unsloth_url", "http://127.0.0.1:8888/v1"),
            "OpenAI Cloud": "https://api.openai.com/v1",
            # Anthropic (Claude) — 2026-12-21 Anthropic task: the official
            # OpenAI-compatible endpoint, so Claude models run as Model A / Model B
            # through the exact same probe + batch machinery as the local presets.
            "Anthropic (Claude)": ANTHROPIC_BASE_URL,
            "Custom URL": st.session_state.get("api_custom_url", ""),
        }

        preset_key = f"{key_prefix}_api_preset"
        models_cache_key = f"{key_prefix}_api_models"
        sizes_cache_key = f"{key_prefix}_api_sizes"
        last_preset_key = f"{key_prefix}_api_last_preset"

        preset = st.selectbox(
            f"{label} Server",
            options=list(preset_urls.keys()),
            index=None,
            placeholder="Select a server...",
            key=preset_key,
        )

        if not preset:
            return {
                "type": "api",
                "value": "",
                "base_url": "",
                "api_key": "",
                "label": "API Model",
            }

        base_url = preset_urls[preset]
        if preset == "OpenAI Cloud":
            api_key = st.session_state.get("openai_api_key", "")
        elif preset == "Anthropic (Claude)":
            # Anthropic key isolation (2026-12-21 Anthropic task + 2026-12-22
            # Phase-3 hardening): the sidebar Anthropic key field wins, then
            # ANTHROPIC_API_KEY from .env. The Custom API Key fallback was
            # REMOVED — that field belongs to the LOCAL endpoint family
            # (Ollama / LM Studio / Unsloth), and a local key typed there must
            # NEVER reach api.anthropic.com. resolve_local_api_key's anthropic
            # family reads ONLY ANTHROPIC_API_KEY and returns "" when unset, so
            # neither OPENAI_API_KEY nor a stale local key can leak to Anthropic.
            api_key = resolve_local_api_key(
                base_url,
                server_label=preset,
                explicit=st.session_state.get("anthropic_api_key", ""),
            )
            if not api_key:
                st.warning(
                    "🔑 No Anthropic API key set — add it under **Sidebar → 2. Engine & "
                    "Credentials** (or `ANTHROPIC_API_KEY` in `.env`). The bundled Claude "
                    "model list is shown meanwhile; runs need a valid key."
                )
        else:
            # .env-driven local endpoint auth (2026-12-21 .env-key task): the
            # sidebar Custom API Key wins; otherwise the family env var from .env
            # (UNSLOTH_API_KEY, then UNSLOTH_TOKEN, for "Unsloth / vLLM"; OLLAMA_API_KEY;
            # LM_STUDIO_API_KEY) or "not-needed" when unset. The resolved key flows
            # into fetch_openai_models (below) AND the returned spec ->
            # run_openai_compatible_batch / unload_local_api_model.
            api_key = resolve_local_api_key(
                base_url,
                server_label=preset,
                explicit=st.session_state.get("api_custom_key", ""),
            )
        unsloth_cmd = st.session_state.get("api_unsloth_cmd", "")

        probe_key = f"{key_prefix}_api_probe"
        err_key = f"{key_prefix}_api_err"
        tr_ui = str(st.session_state.get("judge_lang", "tr") or "tr").strip().lower().startswith("tr")
        # judge_lang captured on the SCRIPT thread — the worker never touches session_state.
        judge_lang = str(st.session_state.get("judge_lang", "tr") or "tr")

        def _start_api_probe() -> None:
            """Start the endpoint probe in a daemon thread (2026-12-21 cancel task).

            The probe can auto-start the local server and scan Studio's
            8888–8908 port range — seconds with no way out — so it runs in a
            daemon ``threading.Thread``. ALL cross-thread state lives in a
            PLAIN dict at ``session_state[probe_key]``: the worker writes into
            it (``status``/``models``/``sizes``/``error``/``cancelled``/``done``)
            and never touches ``st.session_state``; the polling block below
            renders it + the ⏹️ Cancel button, and
            ``stop_check=make_stop_check(stop_event)`` (convention #2) turns a
            cancel click into an immediate ``RunStopped`` inside the runner.
            """
            stop_event = threading.Event()
            state: dict = {
                "active": True, "stop_event": stop_event, "thread": None,
                "status": "", "models": None, "sizes": None,
                "error": "", "cancelled": False, "done": False,
                # Stale-probe + watchdog stamps (2026-12-22 audit, task 4):
                # ``preset``/``base_url`` identify WHICH server this probe
                # queried (the finalize guard below discards results whose
                # preset no longer matches the selector); ``t0`` feeds the
                # wall-clock watchdog in the poll loop; ``timed_out`` is the
                # watchdog's expiry flag.
                "preset": preset, "base_url": base_url,
                "t0": time.monotonic(), "timed_out": False,
            }
            st.session_state[probe_key] = state

            def _worker() -> None:
                try:
                    fetched = fetch_openai_models(
                        base_url,
                        api_key=api_key,
                        auto_start=True,
                        unsloth_start_cmd=unsloth_cmd,
                        # judge_lang -> Unsloth failures carry the localized keyless-API
                        # activation guide (2026-12-21 UX task).
                        lang=judge_lang,
                        progress_cb=lambda msg: state.__setitem__("status", str(msg)),
                        stop_check=make_stop_check(stop_event),
                    )
                    if stop_event.is_set():
                        raise RunStopped("Model listing cancelled by user.")
                    state["models"] = fetched
                    state["sizes"] = fetch_openai_model_sizes(base_url, model_ids=fetched)
                except RunStopped:
                    state["cancelled"] = True
                except Exception as exc:
                    state["error"] = str(exc)
                finally:
                    state["done"] = True

            th = threading.Thread(target=_worker, daemon=True)
            state["thread"] = th
            # "missing ScriptRunContext!" noise fix (2026-12-23): attach the
            # script thread's context BEFORE start() — attach-only; the worker
            # still writes ONLY plain state dicts + disk caches (never st.*).
            _attach_script_run_ctx(th)
            th.start()

        probe = st.session_state.get(probe_key)
        probe_active = bool(isinstance(probe, dict) and probe.get("active"))

        # Auto-probe on preset change — NON-blocking since the 2026-12-21 cancel
        # task (was a blocking spinner; now a daemon thread + the poll block below).
        # Stale-probe cancellation (2026-12-22 audit, task 4): when the preset
        # changes WHILE a probe is in flight, that probe belongs to the OLD
        # endpoint — keep polling it would finalize the OLD server's model list
        # under the NEW preset's cache keys. Request its stop (the worker's
        # stop_check turns it into a RunStopped) and start the new preset's
        # probe; the finalize guard below is the second line of defense.
        if st.session_state.get(last_preset_key) != preset:
            st.session_state[last_preset_key] = preset
            if probe_active and isinstance(probe, dict):
                probe["stop_event"].set()
                probe = None
                probe_active = False
            if base_url:
                _start_api_probe()
                probe = st.session_state.get(probe_key)
                probe_active = True

        # Probe poll block (while active): convention-#1 progress + ⏹️ Cancel +
        # short sleep(0.15)+st.rerun polls until the worker finishes.
        if probe_active:
            p_slot = st.empty()
            connecting = "Yerel sunucuya bağlanıyor" if tr_ui else "Connecting to local server"
            cancel_label = "⏹️ İptal Et" if tr_ui else "⏹️ Cancel"
            if not probe.get("done") and st.button(
                cancel_label,
                key=f"{key_prefix}_api_cancel_btn",
                help=("Model sorgusunu durdur" if tr_ui else "Stop the model query"),
                width="stretch",
            ):
                # Its ONLY job: raise the stop event — the runner's stop_check
                # turns it into a RunStopped; the finalize below renders the banner.
                probe["stop_event"].set()
            # Wall-clock watchdog (2026-12-22 audit, task 4): ``t0`` was stamped
            # when the probe started; a worker wedged past the budget (e.g. an
            # unresponsive auto-started server that ignores stop_check) must not
            # keep this poll-forever loop alive — set its stop_event and break
            # out to the localized timeout finalize below.
            t0 = float(probe.get("t0") or time.monotonic())
            while True:
                if probe.get("done"):
                    break
                if not probe.get("timed_out") and (time.monotonic() - t0) > PROBE_WATCHDOG_SEC:
                    probe["stop_event"].set()
                    probe["timed_out"] = True
                    break
                status = str(probe.get("status") or "")
                render_progress_bar(
                    p_slot, 0.5,
                    f"🔍 {status}" if status else f"🔍 {connecting} — {preset}",
                )
                time.sleep(0.15)
                st.rerun()
            # Finalize on the script thread: write the outcome into the cache
            # keys the selector below reads, purge the probe state, and fall
            # through (no rerun — the selectbox picks up fresh values same-run).
            st.session_state.pop(probe_key, None)
            if str(probe.get("preset") or "") != str(preset):
                # Stale-probe guard (2026-12-22 audit, task 4): the preset
                # changed mid-poll — this probe's result belongs to the OLD
                # endpoint. Discard it (and clear the caches) instead of
                # poisoning the new preset's model list.
                st.session_state[models_cache_key] = []
                st.session_state[sizes_cache_key] = {}
                st.session_state[err_key] = ""
            elif probe.get("timed_out"):
                # Watchdog expiry: localized timeout error through the same
                # error channel the connection failures use (rendered below).
                st.session_state[models_cache_key] = []
                st.session_state[sizes_cache_key] = {}
                st.session_state[err_key] = probe_timeout_text(preset, lang=judge_lang)
            elif probe.get("cancelled"):
                st.session_state[models_cache_key] = []
                st.session_state[sizes_cache_key] = {}
                st.session_state[err_key] = ""
                st.info(
                    "ℹ️ Model listeleme kullanıcı tarafından iptal edildi."
                    if tr_ui
                    else "ℹ️ Model listing cancelled by user."
                )
            elif probe.get("error"):
                st.session_state[models_cache_key] = []
                st.session_state[sizes_cache_key] = {}
                st.session_state[err_key] = probe["error"]
            else:
                st.session_state[models_cache_key] = probe.get("models") or []
                st.session_state[sizes_cache_key] = probe.get("sizes") or {}
                st.session_state[err_key] = ""
            probe_active = False  # probe over — 🔄 re-enables below

        cached_models: list[str] = st.session_state.get(models_cache_key, [])
        cached_sizes: dict[str, int] = st.session_state.get(sizes_cache_key, {})
        err_msg: str = st.session_state.get(err_key, "")

        if err_msg:
            st.warning(err_msg)

        # 💬 filter_api_models: hide non-chat ids discovered on the endpoint
        # (embeddings/rerankers/audio/...). When the filter hides EVERYTHING,
        # the selector falls back cleanly to the manual text input below.
        visible_models, hidden_api = filter_api_models(cached_models, chat_only=chat_only)
        if cached_models and hidden_api:
            st.caption(format_filter_caption(len(visible_models), len(hidden_api), lang=judge_lang))
        elif cached_models:
            # ALWAYS render the discovered count (2026-12-24 consistency task):
            # the old `hidden_api` guard skipped the caption when the filter
            # hid NOTHING, so an all-chat endpoint (e.g. the Anthropic Claude
            # list — Model B) showed no count at all while OpenAI Cloud
            # (Model A) showed "83 sohbet modeli · 12 sohbet dışı gizlendi".
            # Now both selectors always display their live count:
            # "83 chat models" / "83 sohbet modeli" with 💬 ON, "83 model" OFF.
            st.caption(format_count_caption(len(visible_models), chat_only=chat_only, lang=judge_lang))

        sel_col, ref_col = st.columns([4, 1])
        with sel_col:
            if visible_models:
                api_model_key = f"{key_prefix}_api_model_select"
                _forget_stale_select_value(api_model_key, visible_models)
                model_id = st.selectbox(
                    f"Select {label} Model",
                    options=visible_models,
                    format_func=lambda mid: f"{mid} ({_format_bytes(cached_sizes[mid])})" if cached_sizes.get(mid) else mid,
                    key=api_model_key,
                )
            else:
                model_id = st.text_input(
                    f"{label} Model ID",
                    value="",
                    placeholder="e.g., qwen3:8b, gpt-4o-mini",
                    key=f"{key_prefix}_api_model_input",
                ).strip()

        with ref_col:
            st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
            if st.button("🔄", key=f"{key_prefix}_fetch_api_btn", help="Reconnect & refresh model list", width="stretch", disabled=probe_active):
                # Non-blocking since the 2026-12-21 cancel task: daemon thread +
                # the poll block above; the rerun lets the progress/⏹️ UI render.
                _start_api_probe()
                st.rerun()

        server_tag = preset.replace(" (Local)", "")
        return _render_model_badges({
            "type": "api",
            "value": model_id,
            "base_url": base_url,
            "api_key": api_key,
            "label": f"{model_id} ({server_tag})" if model_id else "API Model",
        })


def _fmt_storage(gb_val: float) -> str:
    if gb_val >= 1024.0:
        return f"{gb_val / 1024.0:.2f} TB"
    return f"{int(round(gb_val))} GB"

def _compact_hw_name(raw_name: str) -> str:
    """Shorten verbose CPU/GPU names to clean series + model identifiers."""
    text = raw_name.replace("(R)", "").replace("(TM)", "").strip()
    text = re.sub(r"^\d+(th|st|nd|rd)\s+Gen\s+", "", text, flags=re.IGNORECASE)
    for prefix in (
        "Intel Core ",
        "Intel ",
        "AMD Ryzen ",
        "AMD Radeon ",
        "AMD ",
        "NVIDIA GeForce ",
        "Apple ",
    ):
        if text.startswith(prefix):
            text = text[len(prefix):]
    text = re.sub(r"\s+\d+-Core\s+Processor$", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+Processor$", "", text, flags=re.IGNORECASE)
    text = text.replace(" Laptop GPU", " (M)")
    return " ".join(text.split())


def _render_hardware_banner() -> None:
    """Render a 5-card live hardware & network telemetry strip matching the blue theme."""
    hw = get_hardware_profile()
    telemetry_url = ensure_telemetry_server(BASE_DIR)
    css_path = BASE_DIR / "assets" / "style_state_blue_sky_amber.css"
    css_text = css_path.read_text(encoding="utf-8") if css_path.exists() else ""

    clean_cpu = _compact_hw_name(hw.cpu_name)
    clean_gpu = _compact_hw_name(hw.gpu_name)

    vram_tot_int = int(round(hw.vram_total_gb))
    vram_used = max(0.0, hw.vram_total_gb - hw.vram_free_gb)
    vram_pct = min(100.0, (vram_used / max(hw.vram_total_gb, 0.1)) * 100.0) if hw.vram_total_gb > 0 else 0.0

    ram_tot_int = int(round(hw.ram_total_gb))
    ram_used = max(0.0, hw.ram_total_gb - hw.ram_free_gb)
    ram_pct = min(100.0, (ram_used / max(hw.ram_total_gb, 0.1)) * 100.0)

    cpu_pct = min(100.0, max(0.0, hw.cpu_usage_pct))

    disk_used = max(0.0, hw.disk_total_gb - hw.disk_free_gb)
    disk_pct = min(100.0, (disk_used / max(hw.disk_total_gb, 0.1)) * 100.0)

    storage_tip = (
        hw.disk_friendly_name
        if hw.disk_mount and hw.disk_mount in hw.disk_friendly_name
        else f"{hw.disk_friendly_name} ({hw.disk_mount})"
    )


    gpu_svg = '<svg class="hw-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M2 5v14"/><path d="M2 7h17a2 2 0 0 1 2 2v6a2 2 0 0 1-2 2H2"/><circle cx="11.5" cy="12" r="2.6"/><path d="M6 17v2M10 17v2"/></svg>'
    ram_svg = '<svg class="hw-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="2" y="6" width="20" height="10" rx="2"/><path d="M6 10v2M10 10v2M14 10v2M18 10v2"/><path d="M5 16v3M9 16v3M15 16v3M19 16v3"/></svg>'
    cpu_svg = '<svg class="hw-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="5" y="5" width="14" height="14" rx="2"/><rect x="9" y="9" width="6" height="6"/><path d="M8 2v3M12 2v3M16 2v3M8 19v3M12 19v3M16 19v3M2 8h3M2 12h3M2 16h3M19 8h3M19 12h3M19 16h3"/></svg>'
    ssd_svg = '<svg class="hw-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5v14c0 1.66 4.03 3 9 3s9-1.34 9-3V5"/><path d="M3 12c0 1.66 4.03 3 9 3s9-1.34 9-3"/></svg>'
    net_svg = '<svg class="hw-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M7 4v16M7 20l-4-4M7 20l4-4"/><path d="M17 20V4M17 4l-4 4M17 4l4 4"/></svg>'

    banner_html = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <style>
    html, body {{ margin: 0; padding: 0; background: transparent; font-family: "Inter", "Segoe UI", sans-serif; overflow: hidden; }}
    {css_text}
    /* Subtle fetch-failure glyph on the Wi-Fi card (2026-12-23): empty span is
       invisible; the poller fills it with an amber ⚠ + tooltip when /metrics
       cannot be reached (CORS block, dead server, bind failure). */
    .hw-net-status {{ font-size: 0.72rem; font-weight: 700; color: #fbbf24; margin-left: auto; flex-shrink: 0; line-height: 1; cursor: help; }}
    </style>
    </head>
    <body>
        <div class="hw-strip">
            <div class="hw-card">
                <div class="hw-header-row">
                    <div class="hw-icon-badge">{gpu_svg}</div>
                    <div class="hw-value" title="{vram_tot_int} GB VRAM">{vram_tot_int} GB VRAM</div>
                </div>
                <div class="hw-bar-wrap">
                    <div class="hw-bar-bg">
                        <div class="hw-bar-fill" id="gpu-bar" style="width: {vram_pct:.1f}%;"></div>
                        <span class="hw-bar-label" id="gpu-pct">{int(round(vram_pct))}%</span>
                    </div>
                </div>
                <div class="hw-caption" title="{html.escape(hw.gpu_name, quote=True)}"><span class="hw-cat">GPU :</span> {clean_gpu}</div>
            </div>
            <div class="hw-card">
                <div class="hw-header-row">
                    <div class="hw-icon-badge">{ram_svg}</div>
                    <div class="hw-value" title="{ram_tot_int} GB RAM">{ram_tot_int} GB RAM</div>
                </div>
                <div class="hw-bar-wrap">
                    <div class="hw-bar-bg">
                        <div class="hw-bar-fill" id="ram-bar" style="width: {ram_pct:.1f}%;"></div>
                        <span class="hw-bar-label" id="ram-pct">{int(round(ram_pct))}%</span>
                    </div>
                </div>
                <div class="hw-caption"><span class="hw-cat">RAM :</span> {hw.ram_type}</div>
            </div>
            <div class="hw-card">
                <div class="hw-header-row">
                    <div class="hw-icon-badge">{cpu_svg}</div>
                    <div class="hw-value" title="{hw.cpu_cores} Cores">{hw.cpu_cores} Cores</div>
                </div>
                <div class="hw-bar-wrap">
                    <div class="hw-bar-bg">
                        <div class="hw-bar-fill" id="cpu-bar" style="width: {cpu_pct:.1f}%;"></div>
                        <span class="hw-bar-label" id="cpu-pct">{int(round(cpu_pct))}%</span>
                    </div>
                </div>
                <div class="hw-caption" title="{html.escape(hw.cpu_name, quote=True)}"><span class="hw-cat">CPU :</span> {clean_cpu}</div>
            </div>
            <div class="hw-card">
                <div class="hw-header-row">
                    <div class="hw-icon-badge">{ssd_svg}</div>
                    <div class="hw-value" id="disk-val">{_fmt_storage(hw.disk_free_gb)} Free</div>
                </div>
                <div class="hw-bar-wrap">
                    <div class="hw-bar-bg">
                        <div class="hw-bar-fill" id="disk-bar" style="width: {disk_pct:.1f}%;"></div>
                        <span class="hw-bar-label" id="disk-pct">{int(round(disk_pct))}%</span>
                    </div>
                </div>
                <div class="hw-caption" title="{html.escape(storage_tip, quote=True)}"><span class="hw-cat">Storage :</span> {hw.disk_model}</div>
            </div>
            <div class="hw-card" id="net-card">
                <div class="hw-header-row">
                    <div class="hw-icon-badge">{net_svg}</div>
                    <div class="hw-value" title="{hw.net_label}">{hw.net_label}</div>
                    <span class="hw-net-status" id="net-status" title=""></span>
                </div>
                <div class="hw-net-mid">
                    <div class="hw-net-col">
                        <span class="hw-net-line hw-net-out"><span class="hw-net-arrow">↑</span><span id="net-out">0 B/s</span></span>
                        <span class="hw-net-line hw-net-in"><span class="hw-net-arrow">↓</span><span id="net-in">0 B/s</span></span>
                    </div>
                    <div class="hw-spark-box" title="Network throughput — last 30 samples (~60 s), auto-scaled to the rolling peak">
                        <span class="hw-net-peak" id="net-peak">30s peak: 0 B/s</span>
                        <div class="hw-net-spark-wrap">
                            <svg id="net-sparkline" viewBox="0 0 150 40" preserveAspectRatio="none" role="img" aria-label="60-second network throughput sparkline">
                                <defs>
                                    <linearGradient id="net-rx-grad" x1="0" y1="0" x2="0" y2="1">
                                        <stop offset="0%" stop-color="#34d399" stop-opacity="0.35"/>
                                        <stop offset="100%" stop-color="#22d3ee" stop-opacity="0.03"/>
                                    </linearGradient>
                                </defs>
                                <line class="hw-spark-baseline" x1="0" y1="38" x2="150" y2="38" vector-effect="non-scaling-stroke"/>
                                <polygon id="net-rx-area" points="0,38 150,38" fill="url(#net-rx-grad)"/>
                                <polyline id="net-tx-line" points="0,38 150,38" fill="none" vector-effect="non-scaling-stroke"/>
                                <polyline id="net-rx-line" points="0,38 150,38" fill="none" vector-effect="non-scaling-stroke"/>
                            </svg>
                        </div>
                    </div>
                </div>
                <div class="hw-caption" title="{hw.net_tooltip}"><span class="hw-cat">Connected :</span> {hw.net_sub.replace("Connected:", "").strip()}</div>
            </div>
        </div>
        <script>
        const TELEMETRY_URL = "{telemetry_url}";
        // 2026-12-23 fix (browser-side freeze): st.iframe renders this banner in a
        // SANDBOXED srcdoc iframe, so the /metrics fetch is CROSS-ORIGIN (the
        // frame's origin is "null" or the Streamlit page origin — never
        // 127.0.0.1:<port>) and Chromium/Edge additionally run a Private Network
        // Access preflight against the loopback target. The server now answers
        // both with the full CORS + Access-Control-Allow-Private-Network grant
        // (core/telemetry.py::_CORS_PNA_HEADERS). If a fetch STILL fails (dead
        // server, proxy, CSP), the error is SURFACED on the Wi-Fi card — tooltip
        // plus a subtle amber glyph — instead of being swallowed into a silent,
        // frozen "0 B/s". Poll cadence: 2 s, with an in-flight guard so a stalled
        // fetch never stacks polls on top of each other.
        function setNetStatus(msg) {{
            const card = document.getElementById("net-card");
            const dot = document.getElementById("net-status");
            if (card) {{
                if (msg) {{ card.setAttribute("title", msg); }} else {{ card.removeAttribute("title"); }}
            }}
            if (dot) {{
                dot.textContent = msg ? "\u26a0" : "";
                dot.setAttribute("title", msg || "");
            }}
        }}
        function setText(id, value) {{
            if (value === undefined || value === null) return;
            const el = document.getElementById(id);
            if (el) el.textContent = value;
        }}
        function setBar(id, pct) {{
            if (pct === undefined || pct === null) return;
            const el = document.getElementById(id);
            if (el) el.style.width = pct + "%";
        }}
        // --- 60-second network sparkline (2026-12-23 UX) ---------------------------
        // Fixed-capacity 30-slot RING BUFFERS (~60 s at the existing 2 s poll
        // cadence below) — ZERO extra HTTP requests and ZERO extra Python CPU:
        // every sample piggybacks the /metrics poll that already feeds #net-in /
        // #net-out. Both buffers start zero-filled, so the first paint AND every
        // no-data state (Live Monitor just re-enabled, empty telemetry URL, feed
        // down) render the same clean flat idle baseline. Download (↓) is drawn
        // as an emerald polyline over a subtle gradient area; upload (↑) as an
        // amber polyline. Both auto-scale to the SHARED rolling peak, so the two
        // directions stay visually comparable; #net-peak carries the tiny
        // "60s peak: ..." readout as a compact header row ABOVE the SVG (it
        // never overlaps the graph — 2026-12-23 follow-up to the screenshot
        // that caught the old floating chip sitting on the upper peaks).
        const SPARK_N = 15;
        const rxHist = new Array(SPARK_N).fill(0);
        const txHist = new Array(SPARK_N).fill(0);
        const SPARK_W = 150;   // viewBox width  — keep in sync with the <svg> markup
        const SPARK_H = 40;    // viewBox height — keep in sync with the <svg> markup
        const SPARK_PAD_T = 3; // headroom so a peak never touches the top edge
        const SPARK_PAD_B = 2; // baseline offset — the flat idle line sits here
        function ringPush(hist, v) {{
            hist.push(v);
            if (hist.length > SPARK_N) hist.shift();
        }}
        // "6.9 KB/s" -> bytes/second. Units mirror core.telemetry._fmt_net_rate
        // (B/s, KB/s, MB/s — binary 1024 steps); unparseable text -> 0. Written
        // with endsWith/slice only — no regex escapes to fight the f-string.
        function parseNetRate(text) {{
            if (typeof text !== "string") return 0;
            let t = text.trim();
            let unit = "";
            for (const suffix of ["MB/s", "KB/s", "B/s"]) {{
                if (t.endsWith(suffix)) {{ unit = suffix.slice(0, -2); t = t.slice(0, t.length - suffix.length); break; }}
            }}
            if (unit !== "MB" && unit !== "KB" && unit !== "B") return 0;
            t = t.trim();
            // The numeric part must be pure digits/dots — rejects mismatches
            // like "6.9 GB/s" (ends with "B/s" but is NOT a B/s value) that
            // parseFloat alone would silently read as 6.9 bytes.
            if (!/^[0-9.]+$/.test(t)) return 0;
            const v = parseFloat(t);
            if (!isFinite(v) || v < 0) return 0;
            if (unit === "MB") return v * 1024 * 1024;
            if (unit === "KB") return v * 1024;
            return v;
        }}
        // Mirror of _fmt_net_rate for the peak readout (same thresholds/units).
        function fmtNetRate(bps) {{
            if (bps >= 1024 * 1024) return (bps / (1024 * 1024)).toFixed(1) + " MB/s";
            if (bps >= 1024) return (bps / 1024).toFixed(1) + " KB/s";
            return Math.round(Math.max(0, bps)) + " B/s";
        }}
        function renderSpark() {{
            let peak = 0;
            for (let i = 0; i < SPARK_N; i++) {{
                if (rxHist[i] > peak) peak = rxHist[i];
                if (txHist[i] > peak) peak = txHist[i];
            }}
            const scaleBase = SPARK_H - SPARK_PAD_T - SPARK_PAD_B;
            // peak === 0 -> scale stays 0 -> every point lands on the baseline:
            // the flat idle trace goes through the exact same code path.
            const scale = peak > 0 ? scaleBase / peak : 0;
            const step = SPARK_W / (SPARK_N - 1);
            const rxPts = [];
            const txPts = [];
            for (let i = 0; i < SPARK_N; i++) {{
                const x = (i * step).toFixed(1);
                rxPts.push(x + "," + (SPARK_H - SPARK_PAD_B - rxHist[i] * scale).toFixed(1));
                txPts.push(x + "," + (SPARK_H - SPARK_PAD_B - txHist[i] * scale).toFixed(1));
            }}
            const rxStr = rxPts.join(" ");
            const txLine = document.getElementById("net-tx-line");
            const rxLine = document.getElementById("net-rx-line");
            const rxArea = document.getElementById("net-rx-area");
            const peakEl = document.getElementById("net-peak");
            if (txLine) txLine.setAttribute("points", txPts.join(" "));
            if (rxLine) rxLine.setAttribute("points", rxStr);
            // Close the download area along the bottom edge -> gradient fill.
            if (rxArea) rxArea.setAttribute("points", rxStr + " " + SPARK_W + "," + SPARK_H + " 0," + SPARK_H);
            if (peakEl) peakEl.textContent = "30s peak: " + fmtNetRate(peak);
        }}
        renderSpark();  // paint the flat idle baseline before the first poll lands
        let pollInFlight = false;
        async function refreshHw() {{
            // Phase-3 hardening (2026-12-22): ensure_telemetry_server degrades to
            // "" when the port-0 bind fails (OSError) — fetching "" would hit the
            // page URL itself, so skip the round-trip and SAY SO on the card.
            if (!TELEMETRY_URL) {{ setNetStatus("Telemetry server unavailable (port bind failed)"); return; }}
            if (pollInFlight) return;
            pollInFlight = true;
            try {{
                const r = await fetch(TELEMETRY_URL, {{ cache: "no-store" }});
                if (!r.ok) throw new Error("HTTP " + r.status);
                const d = await r.json();
                setBar("gpu-bar", d.gpu_pct);
                setText("gpu-pct", d.vram_pct_str ?? Math.round(d.gpu_pct) + "%");
                setBar("ram-bar", d.ram_pct);
                setText("ram-pct", d.ram_pct_str);
                setBar("cpu-bar", d.cpu_pct);
                setText("cpu-pct", d.cpu_pct_str);
                setText("disk-val", d.disk_val);
                setBar("disk-bar", d.disk_pct);
                setText("disk-pct", d.disk_pct_str);
                setText("net-in", d.net_in);
                setText("net-out", d.net_out);
                // Feed the 60 s sparkline ring buffers from the SAME poll (no
                // extra request): d.net_in is download (↓ rx), d.net_out upload.
                ringPush(rxHist, parseNetRate(d.net_in));
                ringPush(txHist, parseNetRate(d.net_out));
                renderSpark();
                setNetStatus("");  // link is live again — clear any stale warning
            }} catch (e) {{
                // Surface, never swallow: a CORS-blocked or dead endpoint used to
                // freeze the Wi-Fi card at "0 B/s" with no clue anywhere on screen.
                setNetStatus("Live telemetry unreachable: " + (e && e.message ? e.message : String(e)));
            }} finally {{
                pollInFlight = false;
            }}
        }}
        setTimeout(refreshHw, 300);
        setInterval(refreshHw, 2000);
        </script>
    </body>
    </html>
    """
    # 160px (was 142): the banner CSS wraps .hw-value / .hw-caption instead of
    # clipping them (assets/style_state_blue_sky_amber.css), so a long hardware
    # name ("RTX 5090", "64 GB DDR5", "Ultra 9 275HX", "Wi-Fi 7") takes a second
    # line and grows the card — the iframe needs the extra 18px or that second
    # line is cut off at the bottom edge. The 2026-12-23 net-card sparkline row
    # (.hw-net-mid) is budgeted INSIDE this same 160px — #net-card tightens its
    # flex gap to 8px, and the spark column is a ~12px peak header + a 32px
    # canvas (~46px total), so even a 2-line caption never gets pushed past
    # the bottom edge (body overflow:hidden would clip it).
    st.iframe(banner_html, height=165)


def main() -> None:
    def _render_home_header() -> None:
        st.header("Welcome to LLM Eval Lab")
        st.markdown(
            "A local, VRAM-safe benchmarking and side-by-side comparison studio for **GGUF**, **Hugging Face**, and **cloud API** models."
        )

    render_sidebar(header_fn=_render_home_header)

    # Cached scan (cold-start task, 2026-12-23): widget reruns no longer rescan
    # models/ on every interaction; the 15 s TTL keeps fresh downloads prompt.
    gguf_models = _cached_discover_gguf(BASE_DIR / "models")
    detected = detect_platform()
    resolved_plat = detected if st.session_state["platform_choice"] == "auto" else st.session_state["platform_choice"]
    info = get_installed_info(BASE_DIR / "tools", resolved_plat)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Local GGUF Models", len(gguf_models))
    c2.metric("llama.cpp Build", info["tag"] if info else "Not Installed")
    c3.metric("Data Engine", st.session_state["data_engine"].capitalize())
    c4.metric("Judge Model", st.session_state["judge_model"])

    st.divider()

    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("⚔️ 1. Side-by-Side A/B Arena")
        st.markdown(
            "- Compare any two models (**Base HF vs. Fine-Tuned GGUF**, or **Q6_K vs. Q4_K_M**) on the same prompt.\n"
            "- Sequential execution ensures zero VRAM contention on single-GPU laptops.\n"
            "- Inspect latency, token count, throughput (`tok/s`), and optional instant LLM-as-a-Judge verdicts."
        )
        if st.button("Open A/B Arena →", type="primary"):
            st.switch_page("pages/1_Arena.py")

    with col_right:
        st.subheader("📊 2. Automated Eval & Stress Lab")
        st.markdown(
            "- Run multi-dimensional suites: **Dolly Validation**, **Constraint Stress**, and **Hallucination Resistance**.\n"
            "- Upload custom `.jsonl` or `.csv` test datasets.\n"
            "- Automatic **ROUGE-1 / ROUGE-L**, deterministic rule checks, and optional **LLM-as-a-Judge** scoring."
        )
        if st.button("Open Eval Lab →", type="primary"):
            # Step-7 cutover (2026-12-21) + rename (2026-12-21): the active Eval
            # Lab page ships as pages/2_Eval_Lab.py — the `_v2` development suffix
            # was dropped project-wide. The retired v1 batch runner stays archived
            # under pages/_archive/ — Streamlit auto-registers every .py directly
            # inside pages/ as a sidebar entry, so the backup must stay nested
            # (pages/_archive/README.md).
            st.switch_page("pages/2_Eval_Lab.py")

    st.divider()
    st.subheader("Discovered Local Models (`models/`)")
    if gguf_models:
        model_rows = [
            {
                "File Name": m.name,
                "Size (GB)": round(m.stat().st_size / (1024**3), 2),
                "Path": str(m),
            }
            for m in gguf_models
        ]
        st.dataframe(model_rows, width="stretch", hide_index=True)
    else:
        st.info("No `.gguf` files found in `models/`. Place quantized `.gguf` models inside the `models/` directory.")


if __name__ == "__main__":
    main()
