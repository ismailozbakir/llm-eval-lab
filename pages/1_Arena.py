from __future__ import annotations

# Native crash tracebacks (2026-12-22 audit, task 1): app.py enables
# faulthandler in ITS module body — but this page must not depend on that
# import chain succeeding for crash diagnostics. Direct page navigation /
# standalone runs get the same segfault traceback dump as the main app.
import faulthandler

faulthandler.enable()

import json
import math
import random
import re
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import zlib
import streamlit as st
import core.analysis as AN

# Cold-start pass 3 (2026-12-23): the ``openai`` SDK is NOT a first-paint
# dependency — only the manual/bulk cloud-judge path constructs a client, and
# even then ``core.judge`` resolves its own lazy binding. Module-level ``None``
# placeholder + ``_use_openai()`` resolver (defined below the first-paint CSS
# injection, next to the other page-level resolvers) keep this name a
# monkeypatchable module attribute (``setattr`` contract) while a bare
# ``import`` of the page never pulls the SDK into ``sys.modules``.
OpenAI = None

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from app import (
    _SIDEBAR_NAV_CSS,
    _attach_script_run_ctx,
    get_hardware_profile,
    model_selector,
    render_progress_bar,
    render_sidebar,
)

# Wide layout + expanded sidebar (2026-12-23 layout fix): app.py's
# ``st.set_page_config(...)`` runs when the ``from app import ...`` above
# imports that module — but that is a plain MODULE import, and Streamlit's
# multipage router executes ``pages/1_Arena.py`` as its OWN script. Re-using
# the main app's configuration here keeps this page pixel-identical to the
# entry script (full-width content area + sidebar open on load) instead of
# silently falling back to Streamlit's centered default layout.
# The call is GUARDED: current Streamlit accepts repeated ``set_page_config``
# calls (later calls only override the parameters they are given, so app.py's
# page title / icon survive), while older releases raised
# ``StreamlitAPIException`` when it was not the first command in the run — in
# either case app.py's configuration wins and this block stays a no-op.
try:
    st.set_page_config(
        page_title="LLM Eval Lab",
        page_icon="🧪",
        layout="wide",
        initial_sidebar_state="expanded",
    )
except st.errors.StreamlitAPIException:  # pragma: no cover — legacy Streamlit guard
    pass

# RerunException (2026-12-22 audit, task 2): a BaseException-derived
# control-flow signal — `except Exception` NEVER catches it. The synchronous
# batch-run block catches it explicitly to record the localized stopped flash
# before re-raising. Safe fallback import: the canonical module moved between
# Streamlit releases.
try:
    from streamlit.runtime.scriptrunner_utils.exceptions import RerunException
except ImportError:  # pragma: no cover — legacy Streamlit module layout
    from streamlit.runtime.scriptrunner.exceptions import RerunException  # type: ignore[import-not-found]
from core.hardware import recommended_context_size
from core.installer import detect_platform, server_binary_name
from core.judge import (
    build_judge_system_prompt,
    build_pair_messages,
    evaluate_single_pair,
    evaluate_single_pair_anthropic,
    evaluate_single_pair_local,
    get_judge_ui_labels,
    get_report_labels,
    judge_verdict_from_content,
)
from core.runner import (
    ANTHROPIC_BASE_URL,
    DownloadCancelled,
    discover_gguf_models,
    ensure_hf_gguf_downloaded,
    is_local_bridge_url,
    list_hf_gguf_files,
    load_anthropic_model_catalog,
    make_stop_check,
    purge_orphan_server_procs,
    resolve_bridge_api_key,
    resolve_local_api_key,
    RunStopped,
    run_gguf_batch,
    run_hf_batch,
    run_openai_compatible_batch,
    free_vram,
    unload_local_api_model,
)

# First-paint fix (2026-12-21 FOUC): `from app import ...` above executes
# app.py's module body — its st.set_page_config(...) is this page's page-config
# call — so the sidebar-nav enlargement CSS (_SIDEBAR_NAV_CSS) is injected
# IMMEDIATELY afterwards: the enlarged nav links paint on first render instead
# of flashing Streamlit's small default nav while the heavy imports/run work
# below finish. render_sidebar no longer re-injects the block (idempotent —
# exactly one <style> block per run); app.py performs the same injection for
# its own main-script runs.
st.markdown(_SIDEBAR_NAV_CSS, unsafe_allow_html=True)


# --- Lazy resolvers (cold-start pass 3, 2026-12-23) ---------------------------------
# Defined AFTER the first-paint CSS injection on purpose: tests/test_first_paint_css.py
# pins that the injection precedes the page's first ``def``. Each resolver is
# clobber-safe — a monkeypatched (non-None) module global is returned as-is and
# never overwritten by a real import (same contract as ``core.judge._use_openai``).
def _use_openai():
    """Materialize (once) and return the ``openai.OpenAI`` class.

    Lazy by design: ``import openai`` costs ~0.5-1 s and the Arena page only
    needs it inside ``_judge_entry``'s cloud-OpenAI branch. Keeps the cold page
    import free of the SDK (guarded by tests/test_lazy_startup.py).
    """
    global OpenAI
    if OpenAI is None:
        from openai import OpenAI as _OpenAI
        OpenAI = _OpenAI
    return OpenAI


ARENA_DIR = BASE_DIR / "runs" / "arena"
ARENA_DIR.mkdir(parents=True, exist_ok=True)
# Judge-run kayıt defteri: her "Judge (N)" koşusu için bir JSON satırı (2026-12-20).
# ARENA_DIR dışındaki append-only defter; oturumlar silinince yetim kayıtlar
# _prune_judge_runs ile temizlenir, "Delete All" defteri de sıfırlar (2026-12-20).
JUDGE_RUNS_FILE = BASE_DIR / "runs" / "judge_runs.jsonl"
def _save_arena_entry(entry: dict) -> Path:
    """Persist a single Arena comparison session to runs/arena/<id>.json."""
    out_path = ARENA_DIR / f"{entry['id']}.json"
    out_path.write_text(json.dumps(entry, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_path


def _list_arena_entries() -> list[dict]:
    """Load all saved Arena sessions from disk, newest first."""
    entries: list[dict] = []
    for p in sorted(ARENA_DIR.glob("*.json"), key=lambda f: f.stat().st_mtime, reverse=True):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict) and "id" in data:
                entries.append(data)
        except Exception:
            continue
    return entries


def _run_single_prompt(
    spec: dict,
    prompt: str,
    server_bin: Path,
    stop_event: threading.Event,
    progress_bar,
    stage_prefix: str,
    p_offset: float = 0.0,
    p_scale: float = 1.0,
) -> dict:
    item = [{"id": "arena_1", "prompt": prompt}]
    sys_prompt = st.session_state["system_prompt"]
    temp = float(st.session_state["temperature"])
    max_tok = int(st.session_state["max_tokens"])
    thinking = bool(st.session_state["enable_thinking"])
    ctx_size = recommended_context_size(max_tok, get_hardware_profile())
    stop_check = make_stop_check(stop_event)

    def _cb(idx: float, total: float, msg: str) -> None:
        frac = p_offset + p_scale * (idx / max(total, 1))
        render_progress_bar(progress_bar, frac, f"{stage_prefix} {msg}")


    def _dl_cb(msg: str, p: float) -> None:
        render_progress_bar(progress_bar, p, f"{stage_prefix} {msg}")


    if spec["type"] == "hf_gguf":
        local_gguf = ensure_hf_gguf_downloaded(
            repo_id=spec["value"],
            filename=spec["hf_gguf_file"],
            models_dir=BASE_DIR / "models",
            hf_token=st.session_state.get("hf_token", ""),
            progress_cb=_dl_cb,
            should_stop=stop_check,
        )
        res = run_gguf_batch(
            gguf_path=local_gguf,
            server_bin=server_bin,
            items=item,
            system_prompt=sys_prompt,
            temperature=temp,
            max_tokens=max_tok,
            enable_thinking=thinking,
            progress_cb=_cb,
            context_size=ctx_size,
            should_stop=stop_check,
        )
    elif spec["type"] == "gguf":
        res = run_gguf_batch(
            gguf_path=spec["value"],
            server_bin=server_bin,
            items=item,
            system_prompt=sys_prompt,
            temperature=temp,
            max_tokens=max_tok,
            enable_thinking=thinking,
            progress_cb=_cb,
            context_size=ctx_size,
            should_stop=stop_check,
        )
    elif spec["type"] == "api":
        res = run_openai_compatible_batch(
            base_url=spec.get("base_url", ""),
            model_name=spec["value"],
            items=item,
            api_key=spec.get("api_key", ""),
            system_prompt=sys_prompt,
            temperature=temp,
            max_tokens=max_tok,
            enable_thinking=thinking,
            progress_cb=_cb,
            should_stop=stop_check,
        )
    else:
        res = run_hf_batch(
            model_id_or_path=spec["value"],
            items=item,
            system_prompt=sys_prompt,
            temperature=temp,
            max_tokens=max_tok,
            enable_thinking=thinking,
            progress_cb=_cb,
            should_stop=stop_check,
            download_cb=_dl_cb,
        )

    return res[0] if res else {"id": "arena_1", "answer": "", "tokens": 0, "latency_sec": 0.0, "tok_per_sec": 0.0, "error": "Cancelled"}


def _batch_order(e: dict) -> tuple:
    """Batch plan sırası (eski → yeni); _pN soneki sayısal ayrıştırılır (_p10, _p2'den sonra gelir)."""
    _m = re.search(r"_p(\d+)$", str(e.get("id") or ""))
    return (str(e.get("id") or ""), int(_m.group(1)) if _m else 0)


def _batch_key(eid: str) -> str:
    """Oturum id'sinden batch anahtarı: _pN / _pN_k sonekini siler (arena_x_p2 → arena_x)."""
    return re.sub(r"_p\d+(_\d+)?$", "", str(eid or ""))


def _load_judge_runs() -> list[dict]:
    """Judge-run kayıt defteri (runs/judge_runs.jsonl) — her 'Judge (N)' koşusu bir kayıt,
    eskiden yeniye liste olarak doner. Bozuk satırlar sessizce atlanır.
    """
    if not JUDGE_RUNS_FILE.exists():
        return []
    out: list[dict] = []
    for _line in JUDGE_RUNS_FILE.read_text(encoding="utf-8").splitlines():
        _line = _line.strip()
        if not _line:
            continue
        try:
            _rec = json.loads(_line)
        except json.JSONDecodeError:
            continue
        if isinstance(_rec, dict):
            out.append(_rec)
    return out


# --- Lokal judge kataloğu + model listesi (2026-12-20) -----------------------------------

@st.cache_data(ttl=120, show_spinner=False)
def _internet_ok() -> bool:
    """Hafif bağlantı yoklaması (2 dk önbellek) — 'otomatik lokal judge' ipucu için."""
    import urllib.request
    for _url in ("https://huggingface.co", "https://www.gstatic.com/generate_204"):
        try:
            with urllib.request.urlopen(_url, timeout=2.5) as _r:
                return True
        except Exception:
            continue
    return False


# Quantization/varyant token'ları → aile anahtarı için temizlenir (2026-12-20)
_QUANT_TOKEN_RE = re.compile(
    r"^(ud|qat|kquant|imatrix|nvfp4|mxfp4|mtp|latest|f16|f32|bf16|fp16|fp32"
    r"|i[148]|xl|xxl|\d+gb|q\d+.*)$"
)


def _family_key(name: str) -> str:
    """Model adından quantization/varyant token'larını at → aile anahtarı.

    Aynı modelin farklı quant varyantlarını (HF cache + LM Studio + Ollama kopyaları)
    tekadayda birleştirmek için: 'Qwen3.8-27B-UD-Q5_K_S.gguf', 'qwen3.8:27b  [Ollama]'
    → 'qwen3.8-27b'.
    """
    low = str(name or "").lower()
    low = re.sub(r"\(\d+\s*parts?\)", "", low)  # "(2 parts)"
    low = re.sub(r"\[[^\]]*\]", " ", low)  # "[Ollama]" kaynak etiketi
    low = low.replace(".gguf", "").replace(":", "-").replace("/", "-")
    # Alt çizgiye BÖLME: "q5_k_s" tek token kalır → q\d+.* ile komple silinir
    toks = [t for t in re.split(r"[-\s]+", low) if t]
    kept = [t for t in toks if not _QUANT_TOKEN_RE.match(t)]
    return "-".join(kept) or low


# --- Model çifti history gruplama (2026-12-20) ------------------------------------------
# "Select Comparison Batch" dropdown'ı artık koşu (batch) değil MODEL ÇİFTİ bazında:
# (A,B) ile (B,A) TEK kayıt; başlık kısa ad + kuantizasyon + kümülatif soru + [Judged] + son tarih.

_QUANT_DISPLAY_RE = re.compile(
    r"^(?:(?:iq[0-9]+|q[0-9]+)(?:_[0-9])?(?:_k)?(?:_[msxl])?|bf16|fp16|fp32|f16|f32|int[0-9]|fp8|ud|qat)$",
    re.IGNORECASE,
)


def _is_judged(e: dict) -> bool:
    """Oturumda judge skoru var (iki taraf da) — verdict kontrolünün tek tanımı."""
    v = e.get("verdict")
    return isinstance(v, dict) and v.get("score_base") is not None and v.get("score_gguf") is not None


def _quant_from_name(label: str) -> str:
    """Model adından kuantizasyon/kesinlik token'ı çıkar: '...-Q8_0.gguf' → 'Q8_0'."""
    s = re.sub(r"[.]gguf$", "", str(label or ""), flags=re.IGNORECASE)
    for t in [x for x in re.split(r"[- ]+", s) if x]:
        if _QUANT_DISPLAY_RE.match(t.lower()):
            return t.upper()
    return ""


# Kalıcı dtype önbelleği (2026-12-20): HF hassasiyeti (BF16/FP16) değişmeyen sabit veridir —
# ilk öğrenildiğinde .cache/model_dtype_labels.json'a yazılır; uygulama yeniden başlatıldığında
# veya internet yokken HF Hub'a tekrar sorulmaz (st.cache_data RAM önbelleği bunun üstünde hız katmanı).
_DTYPE_CACHE_FILE = BASE_DIR / ".cache" / "model_dtype_labels.json"


def _load_dtype_cache() -> dict:
    """Kalıcı dtype önbelleğini oku (yok/bozuksa boş sözlük)."""
    try:
        data = json.loads(_DTYPE_CACHE_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_dtype_label(repo_id: str, label: str) -> None:
    """Öğrenilen dtype etiketini kalıcı dosyaya yaz (başarısızlık sessizce yutulur)."""
    if not repo_id or not label:
        return
    try:
        _DTYPE_CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        cache = _load_dtype_cache()
        cache[repo_id] = label
        _DTYPE_CACHE_FILE.write_text(
            json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass


@st.cache_data(ttl=600, show_spinner=False)
def _cached_hf_dtype_label(repo_id: str) -> str:
    """HF dtype/kuantizasyon etiketi — ÖNCE kalıcı yerel dosya (yeniden başlatma/çevrimdışı
    sonrası HF'ye tekrar sormaz), sonra runner mekanizması (cache → config.json → HF Hub).
    Öğrenilen değer kalıcı dosyaya yazılır (2026-12-20 kullanıcı kararı)."""
    cached = _load_dtype_cache().get(repo_id)
    if cached:
        return str(cached)
    try:
        from core.runner import get_hf_model_dtype_label
        label = str(get_hf_model_dtype_label(repo_id) or "")
    except Exception:
        label = ""
    if label:
        _save_dtype_label(repo_id, label)
    return label


def _model_quant_label(label: str) -> str:
    """Kuantizasyon/kesinlik: önce adından (GGUF); yoksa ve HF repo gibiyse → mekanizma (önbellekli)."""
    s = str(label or "").strip()
    q = _quant_from_name(s)
    if q:
        return q
    if "/" in s and not s.lower().endswith(".gguf"):
        return _cached_hf_dtype_label(s)
    return ""


def _short_model_name(label: str) -> str:
    """'Qwen/Qwen3.5-9B' → 'Qwen3.5-9B'; 'KTS-...-Q8_0.gguf' → kuantizasyon tokensuz kısa ad."""
    s = str(label or "").strip()
    s = re.sub(r"[.]gguf$", "", s, flags=re.IGNORECASE)
    if "/" in s:
        s = s.rsplit("/", 1)[-1]
    toks = [t for t in re.split(r"[- ]+", s) if t]
    kept = [t for t in toks if not _QUANT_TOKEN_RE.match(t.lower())]
    return "-".join(kept) or s


def _pair_key(label_a: str, label_b: str) -> tuple:
    """Sıra bağımsız çift anahtarı: (family_key + "|" + addan kuantizasyon) sıralı.

    Kuantizasyon KORUNUR → Q4_K_M ile Q8_0 AYRI kayıt (2026-12-20 kullanıcı kararı:
    'tamamen aynı' çiftler aynı yerde, quant varyantları ayrı). Anahtar yalnızca
    ETİKETTEN türetilir (sabit/kararlı); mekanizmadaki HF BF16/FP16 değeri yalnızca
    GÖRÜNÜMDE (_pair_display) kullanılır, anahtarı etkilemez.
    """
    def _ident(lab: str) -> str:
        return _family_key(lab) + "|" + _quant_from_name(lab)
    return tuple(sorted((_ident(label_a), _ident(label_b))))


def _latest_created(items: list[dict]) -> str:
    """En yeni created_at → 'YYYY-MM-DD HH:MM' (yoksa boş)."""
    best = ""
    for e in items:
        ca = str(e.get("created_at") or "")
        if ca > best:
            best = ca
    return best.replace("T", " ")[:16] if best else ""


def _pair_display(pair_items: list[dict]) -> str:
    """Çift başlığı: 'KısaA (quant) vs KısaB (quant) — N prompts · [Judged x/N] · tarih'."""
    _rep = pair_items[0] if pair_items else {}
    parts = []
    for lab in (_rep.get("label_a") or "A", _rep.get("label_b") or "B"):
        sn = _short_model_name(lab)
        q = _model_quant_label(lab)
        parts.append(f"{sn} ({q})" if q else sn)
    n = len(pair_items)
    n_j = sum(1 for e in pair_items if _is_judged(e))
    badge = f" · [Judged {n_j}/{n}]" if n_j else f" · [Pending {n}]"
    dt = _latest_created(pair_items)
    date_s = f" · {dt}" if dt else ""
    return f"{parts[0]} vs {parts[1]} — {n} prompt{'s' if n != 1 else ''}{badge}{date_s}"


def _judge_model_note(ident: str, backend: str) -> str:
    """Base/chat-template'siz judge modelleri için KISA uyari notu (2026-12-20).

    transformers: HF cache snapshot'indaki tokenizer_config.json'da chat_template
    yoksa judge prompt'u duz metne duser (dusuk kalite) → kesin kontrol.
    GGUF: ad sezgisi ('...-base...'). Not bilgilendiricidir — calısmayı engellemez.
    """
    name_low = str(ident or "").lower()
    if backend == "transformers":
        try:
            from huggingface_hub.constants import HF_HUB_CACHE

            snap_root = Path(HF_HUB_CACHE) / f"models--{str(ident).replace('/', '--')}" / "snapshots"
            if snap_root.exists():
                for tcc in sorted(snap_root.glob("*/tokenizer_config.json")):
                    try:
                        data = json.loads(tcc.read_text(encoding="utf-8", errors="ignore"))
                    except Exception:
                        continue
                    if isinstance(data, dict):
                        if data.get("chat_template"):
                            return ""  # instruct: template var, not gerekmez
                        return ("⚠️ Base model — chat template yok: judge prompt düz metne düşer "
                                "(düşük kalite). Hakemlik için instruct model önerilir.")
        except Exception:
            pass
        return ""
    if re.search(r"(^|[^a-z])base([^a-z]|$)", name_low):
        return "⚠️ Base model — judge kalitesi daha düşük olabilir (instruct önerilir)."
    return ""


def _resolve_gguf_filename(repo_id: str) -> str:
    """HF GGUF reposundan quantization seç: Q4_K_M tercih, sonra Q8_0, sonra ilk ana .gguf."""
    files = list_hf_gguf_files(repo_id)
    names = [str(n) for n, _sz in files if str(n).lower().endswith(".gguf")]
    if not names:
        raise RuntimeError(f"No .gguf file found in repo `{repo_id}`.")
    for pref in ("q4_k_m", "q8_0", "q5_k_m", "iq4_xs"):
        for n in names:
            low = n.lower()
            if pref in low and "mmproj" not in low and "assistant" not in low:
                return n
    for n in names:
        low = n.lower()
        if "mmproj" not in low and "assistant" not in low:
            return n
    return names[0]


def _render_io_block(e_j: dict) -> None:
    """Tam prompt + yan yana model cevapları (info/success + metrik satırı).

    Gerekçe bölümü ile judge-bekleyen bölümü paylaşır (2026-12-20).
    """
    _full_pr = str(e_j.get("prompt") or "")
    st.markdown(f"> 💬 {_full_pr}".replace("\n", "\n> "))
    _oj_a = e_j.get("out_a") or {}
    _oj_b = e_j.get("out_b") or {}
    _rc_a, _rc_b = st.columns(2)
    with _rc_a:
        st.markdown(f"🅰️ **{e_j.get('label_a', 'A')}**")
        if _oj_a.get("error"):
            st.error(_oj_a["error"])
        else:
            st.info(_oj_a.get("answer") or "(Empty response)")
            st.caption(
                f"Tokens: **{_oj_a.get('tokens', 0)}** | Latency: **{_oj_a.get('latency_sec', 0)}s** | "
                f"Speed: **{_oj_a.get('tok_per_sec', 0)} tok/s**")
    with _rc_b:
        st.markdown(f"🅱️ **{e_j.get('label_b', 'B')}**")
        if _oj_b.get("error"):
            st.error(_oj_b["error"])
        else:
            st.success(_oj_b.get("answer") or "(Empty response)")
            st.caption(
                f"Tokens: **{_oj_b.get('tokens', 0)}** | Latency: **{_oj_b.get('latency_sec', 0)}s** | "
                f"Speed: **{_oj_b.get('tok_per_sec', 0)} tok/s**")


def _judge_entry(
    entry: dict, kind: str, base_url: str, local_model: str | None, lang: str, seed: int,
    api_key: str = "", cloud_provider: str = "openai",
    openai_api_key: str | None = None, judge_model: str | None = None,
) -> dict:
    """Single manual judge call (cloud or local); returns verdict dict, raises on error.

    Shared by the single re-judge and bulk judge paths (2026-12-20).

    ``openai_api_key`` / ``judge_model`` (2026-12-22 audit, task 3) — the
    sidebar OpenAI credential + judge model captured ON THE SCRIPT THREAD.
    The bulk-judge worker runs off-thread and may NEVER touch
    ``st.session_state``; when these are given, the cloud-OpenAI path uses
    them instead of reading session state. ``None`` (the default) keeps the
    historical script-thread behavior for every other caller.

    ``api_key`` (2026-12-21 .env-key task) — the endpoint credential resolved by the
    judge picker (sidebar Custom API Key → .env family var via
    ``core.runner.resolve_local_api_key`` → "not-needed"); forwarded into the local
    OpenAI-compatible judge client so an Unsloth Studio with a real key judges fine.

    ``cloud_provider`` (2026-12-21 Anthropic task) — "openai" (default; the sidebar
    judge model + OpenAI key) or "anthropic": the shared picker resolved the
    ANTHROPIC_API_KEY credential and a Claude model id (``local_model``), and the
    call goes through ``core.judge.evaluate_single_pair_anthropic`` against
    ``https://api.anthropic.com/v1`` — no OpenAI key, deprecation routing or 404
    fallback chain is involved (provider isolation).

    ``local_model`` / ``api_key`` / ``base_url`` double as the picker-resolved
    CLOUD judge (2026-12-24: the pickers embed the ORIGINAL unrestricted
    ``app.model_selector`` — an "OpenAI-Compatible API" pick arrives as
    kind="cloud" with the selector-resolved endpoint + credential + model id):
    on the cloud-OpenAI branch those win over the sidebar judge when present.
    """
    if kind == "cloud" and str(cloud_provider or "openai") == "anthropic":
        return evaluate_single_pair_anthropic(
            api_key=api_key,
            judge_model=str(local_model or "").strip(),
            prompt=entry["prompt"],
            reference="",
            ans_model_a=(entry.get("out_a") or {}).get("answer", ""),
            ans_model_b=(entry.get("out_b") or {}).get("answer", ""),
            seed=seed,
            label_a=f"Model A ({entry.get('label_a', '')})",
            label_b=f"Model B ({entry.get('label_b', '')})",
            reason_lang=lang,
        )
    if kind == "cloud":
        # Worker-safe credential resolution (2026-12-22 audit, task 3): the
        # captured values win when provided; otherwise fall back to the
        # historical script-thread session_state reads.
        _api_key = (
            openai_api_key if openai_api_key is not None
            else str(st.session_state["openai_api_key"])
        )
        _judge_model = (
            judge_model if judge_model is not None
            else str(st.session_state["judge_model"])
        )
        # Picker-resolved cloud judge (the judge pickers embed the ORIGINAL,
        # unrestricted app.model_selector — an "OpenAI-Compatible API" pick
        # arrives as kind="cloud" carrying the selector-resolved base_url /
        # api_key / model id): those win over the sidebar judge when present,
        # and the client targets the resolved endpoint ("" → SDK default).
        _picked_model = str(local_model or "").strip()
        if _picked_model:
            _judge_model = _picked_model
        _picked_key = str(api_key or "").strip()
        if _picked_key:
            _api_key = _picked_key
        _use_openai()  # lazy: the SDK is only needed on this cloud-judge branch
        client = OpenAI(
            base_url=str(base_url or "").strip() or None,
            api_key=_api_key.strip(), timeout=120.0, max_retries=1,
        )
        return evaluate_single_pair(
            client=client,
            judge_model=_judge_model,
            prompt=entry["prompt"],
            reference="",
            ans_model_a=(entry.get("out_a") or {}).get("answer", ""),
            ans_model_b=(entry.get("out_b") or {}).get("answer", ""),
            seed=seed,
            label_a=f"Model A ({entry.get('label_a', '')})",
            label_b=f"Model B ({entry.get('label_b', '')})",
            reason_lang=lang,
        )
    return evaluate_single_pair_local(
        base_url=base_url,
        local_model=local_model or "",
        prompt=entry["prompt"],
        reference="",
        ans_model_a=(entry.get("out_a") or {}).get("answer", ""),
        ans_model_b=(entry.get("out_b") or {}).get("answer", ""),
        seed=seed,
        label_a=f"Model A ({entry.get('label_a', '')})",
        label_b=f"Model B ({entry.get('label_b', '')})",
        reason_lang=lang,
        timeout=600.0,
        # .env key forwarding (2026-12-21 .env-key task): the picker-resolved key wins;
        # otherwise the family env var (UNSLOTH_API_KEY/UNSLOTH_TOKEN, OLLAMA_API_KEY,
        # LM_STUDIO_API_KEY) or "not-needed".
        api_key=resolve_local_api_key(base_url, explicit=api_key),
    )


def _archive_and_save(entry: dict, verdict: dict) -> bool:
    """Eski verdict'i (varsa) 'judge_history'ye arşivler, yeni verdict'i diske yazar.

    Returns: oturumun daha önce judge'lanıp judge'lanmadığı (flash metni için).
    """
    old = entry.get("verdict")
    if isinstance(old, dict):
        hist = entry.get("judge_history")
        if not isinstance(hist, list):
            hist = []
        snap = dict(old)
        snap["replaced_at"] = datetime.now().isoformat(timespec="seconds")
        hist.append(snap)
        entry["judge_history"] = hist
    entry["verdict"] = verdict
    _save_arena_entry(entry)
    return isinstance(old, dict)


def _prune_judge_runs(deleted_ids: set[str] | None = None) -> int:
    """runs/judge_runs.jsonl'den artık diskte oturumu kalmayan kayıtları temizler (2026-12-20).

    deleted_ids=None  → "Delete All" / manuel temizlik: defter tamamen sıfırlanır.
    deleted_ids={...} → "Delete Batch": yalnızca hiçbir session_id'si diskte
    KALMAYAN kayıtlar silinir (önceki silinmelerden kalan yetimler de kendini onarır).
    Returns: silinen kayıt sayısı.
    """
    if not JUDGE_RUNS_FILE.exists():
        return 0
    if deleted_ids is None:
        n = sum(1 for ln in JUDGE_RUNS_FILE.read_text(encoding="utf-8").splitlines() if ln.strip())
        JUDGE_RUNS_FILE.unlink(missing_ok=True)
        return n
    kept: list[str] = []
    removed = 0
    for ln in JUDGE_RUNS_FILE.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        try:
            rec = json.loads(ln)
            sids = [str(r.get("session_id") or "") for r in (rec.get("results") or [])]
        except Exception:
            kept.append(ln)  # bozuk satır: dokunma
            continue
        if not sids:
            kept.append(ln)  # sonuçsuz (başarısız) koşu: denetim için kalsın
            continue
        alive = any(sid and sid not in deleted_ids and (ARENA_DIR / f"{sid}.json").exists()
                    for sid in sids)
        if alive:
            kept.append(ln)
        else:
            removed += 1
    if removed:
        JUDGE_RUNS_FILE.write_text("".join(x + "\n" for x in kept), encoding="utf-8")
    return removed


def _write_judge_run_record(
    run_id: str,
    judge_kind: str,
    judge_model_label: str,
    base_url: str,
    results: list[dict],
    failed: list[str],
    trigger: str = "manual",
    status: str = "completed",
) -> None:
    """Her judge koşusu için runs/judge_runs.jsonl'e bir kayıt ekle (denetim defteri).

    trigger: "run" (karşılaştırma sırasındaki judge aşaması) veya "manual" (History bulk paneli).

    status (2026-12-22 audit, task 3): "completed" | "stopped" | "error". The
    bulk-judge worker writes its record from a ``finally`` block, so even a
    cancelled/errored run lands in the ledger WITH its partial results — a
    partial run can never desync ``runs/judge_runs.jsonl``.
    """
    try:
        JUDGE_RUNS_FILE.parent.mkdir(parents=True, exist_ok=True)
        with JUDGE_RUNS_FILE.open("a", encoding="utf-8") as _fh:
            _fh.write(json.dumps({
                "run_id": run_id,
                "finished_at": datetime.now().isoformat(timespec="seconds"),
                "judge_model": judge_model_label,
                "judge_kind": judge_kind,
                "judge_base_url": base_url or "",
                "trigger": trigger,
                "status": status,
                "n_ok": len(results),
                "n_failed": len(failed),
                "results": results,
                "errors": failed[:5],
            }, ensure_ascii=False) + "\n")
    except OSError:
        pass  # denetim defteri yazılamasa bile judge sonuçları kaydedilmiş olur


def _judge_sessions_via_gguf(
    gguf_path: Path,
    server_bin: Path,
    sessions: list[dict],
    lang: str,
    stop_check=None,
    progress_cb=None,
) -> tuple[list[tuple[dict, dict]], list[str]]:
    """TÜM oturumları TEK lokal GGUF model yüklemesiyle judge eder (llama.cpp).

    Kör A/B sırası oturum başına seed'lenir; JSON parse edilemeyen oturum judge'suz
    kalır (sonradan yeniden judge edilebilir). Returns ([(entry, verdict), ...], [hata]).
    """
    system_prompt = build_judge_system_prompt(lang)
    items: list[dict] = []
    metas: list[tuple[dict, bool]] = []
    for e in sessions:
        seed = zlib.crc32(f"{e.get('id')}_{Path(gguf_path).name}".encode("utf-8")) % 100_000
        messages, b_first = build_pair_messages(
            e.get("prompt", ""), "",
            (e.get("out_a") or {}).get("answer", ""),
            (e.get("out_b") or {}).get("answer", ""),
            seed, lang,
        )
        items.append({"id": e.get("id"), "prompt": messages[1]["content"]})
        metas.append((e, b_first))
    raw = run_gguf_batch(
        gguf_path=gguf_path,
        server_bin=server_bin,
        items=items,
        system_prompt=system_prompt,
        temperature=0.0,
        max_tokens=900,
        enable_thinking=False,
        context_size=8192,
        progress_cb=progress_cb,
        should_stop=stop_check,
    )
    out_by_id = {str(r.get("id")): r for r in (raw or [])}
    saved: list[tuple[dict, dict]] = []
    failed: list[str] = []
    for e, b_first in metas:
        r = out_by_id.get(str(e.get("id")))
        if r is None:
            failed.append(f"{e.get('id')}: judge model returned no result")
            continue
        if r.get("error"):
            failed.append(f"{e.get('id')}: {r['error']}")
            continue
        try:
            verdict = judge_verdict_from_content(
                r.get("answer", ""), b_first,
                f"Model A ({e.get('label_a', '')})", f"Model B ({e.get('label_b', '')})",
            )
        except Exception as exc:
            failed.append(f"{e.get('id')}: {type(exc).__name__}: {str(exc)[:120]}")
            continue
        verdict["judge_kind"] = "local"
        verdict["judge_gguf"] = Path(gguf_path).name
        saved.append((e, verdict))
    return saved, failed


def _judge_sessions_via_transformers(
    model_id: str,
    sessions: list[dict],
    lang: str,
    stop_check=None,
    progress_cb=None,
) -> tuple[list[tuple[dict, dict]], list[str]]:
    """TÜM oturumları TEK transformers model yüklemesiyle judge eder (HF cache safetensors).

    _judge_sessions_via_gguf'un aynası: aynı kör A/B seed'lemesi, aynı JSON parse;
    üretim run_hf_batch ile (cuda'da bf16, greedy, token-level iptal, finally'de VRAM temizliği).
    Returns ([(entry, verdict), ...], [hata]).
    """
    system_prompt = build_judge_system_prompt(lang)
    items: list[dict] = []
    metas: list[tuple[dict, bool]] = []
    for e in sessions:
        seed = zlib.crc32(f"{e.get('id')}_{model_id}".encode("utf-8")) % 100_000
        messages, b_first = build_pair_messages(
            e.get("prompt", ""), "",
            (e.get("out_a") or {}).get("answer", ""),
            (e.get("out_b") or {}).get("answer", ""),
            seed, lang,
        )
        items.append({"id": e.get("id"), "prompt": messages[1]["content"]})
        metas.append((e, b_first))
    raw = run_hf_batch(
        model_id_or_path=model_id,
        items=items,
        system_prompt=system_prompt,
        temperature=0.0,
        max_tokens=900,
        enable_thinking=False,
        progress_cb=progress_cb,
        should_stop=stop_check,
    )
    out_by_id = {str(r.get("id")): r for r in (raw or [])}
    saved: list[tuple[dict, dict]] = []
    failed: list[str] = []
    for e, b_first in metas:
        r = out_by_id.get(str(e.get("id")))
        if r is None:
            failed.append(f"{e.get('id')}: judge model returned no result")
            continue
        if r.get("error"):
            failed.append(f"{e.get('id')}: {r['error']}")
            continue
        try:
            verdict = judge_verdict_from_content(
                r.get("answer", ""), b_first,
                f"Model A ({e.get('label_a', '')})", f"Model B ({e.get('label_b', '')})",
            )
        except Exception as exc:
            failed.append(f"{e.get('id')}: {type(exc).__name__}: {str(exc)[:120]}")
            continue
        verdict["judge_kind"] = "local"
        verdict["judge_gguf"] = str(model_id)  # geçmiş kartı için judge model etiketi (repo_id)
        saved.append((e, verdict))
    return saved, failed


def _bulk_judge_worker(state: dict, ctx: dict) -> None:
    """Bulk-judge body — runs inside the DAEMON thread (2026-12-22 audit, task 3).

    Writes ONLY into the plain ``state`` dict (single-key assignments; the
    script-thread poller reads them between reruns) and NEVER touches
    ``st.session_state`` or calls any Streamlit element function — every
    UI-facing value (reason language, the OpenAI credential + judge model,
    the server binary, the .env-resolved endpoint key, the entries and the
    stop event) was captured on the script thread in ``ctx`` by
    :func:`_judge_bulk_run`.

    Cancellation (convention #2): ``stop_check = make_stop_check(stop_event)``
    is passed to the local batch judges AND gates every cloud/local-endpoint
    item, so ⏹️ stops at the next boundary. The ledger record is written from
    the ``finally`` with ``status`` ("completed"/"stopped"/"error"), so a
    partial run never desyncs ``runs/judge_runs.jsonl``.
    """
    kind = str(ctx.get("kind") or "cloud")
    lang = str(ctx.get("lang") or "tr")
    entries_list: list[dict] = list(ctx.get("entries") or [])
    n = len(entries_list)
    run_id = str(ctx.get("run_id") or "")
    stop_event: threading.Event = ctx["stop_event"]
    stop_check = make_stop_check(stop_event)
    results: list[dict] = []
    failed: list[str] = []
    ok_n = 0
    used_model = ""
    status = "stopped" if stop_event.is_set() else "completed"

    def _set_status(msg: str, frac: float | None = None) -> None:
        state["status"] = str(msg)
        if frac is not None:
            state["progress"] = max(0.0, min(1.0, float(frac)))

    def _record(e: dict, verdict: dict, model_hint: str) -> None:
        nonlocal ok_n, used_model
        _archive_and_save(e, verdict)
        ok_n += 1
        used_model = str(verdict.get("judge_model") or model_hint)
        results.append({
            "session_id": e.get("id"),
            "prompt_name": str(e.get("prompt_name") or ""),
            "score_a": verdict.get("score_base"),
            "score_gguf": verdict.get("score_gguf"),
            "winner": verdict.get("winner"),
        })
        state["ok_n"] = ok_n  # live counter for the poller

    try:
        if kind == "local_gguf":
            gguf = ctx.get("gguf") or Path("")
            server_bin = ctx.get("server_bin") or (
                BASE_DIR / "tools" / server_binary_name(detect_platform())
            )

            def _jcb(_i: float, _t: float, _msg: str) -> None:
                _set_status(f"⚖️ [local judge] {_msg}", _i / max(_t, 1))

            _saved: list[tuple[dict, dict]] = []
            try:
                _saved, failed = _judge_sessions_via_gguf(
                    gguf, server_bin, entries_list, lang,
                    stop_check=stop_check, progress_cb=_jcb,
                )
            except RunStopped:
                raise  # user ⏹️ — the outer handler marks the run stopped
            except Exception as exc:
                failed.append(f"local judge: {type(exc).__name__}: {str(exc)[:160]}")
            for e, verdict in _saved:
                _record(e, verdict, str(verdict.get("judge_gguf") or gguf.name))
            if stop_event.is_set():
                status = "stopped"
        elif kind == "local_hf":
            repo_hf = str(ctx.get("hf_model") or "")

            def _jcb_hf(_i: float, _t: float, _msg: str) -> None:
                _set_status(f"⚖️ [local judge · transformers] {_msg}", _i / max(_t, 1))

            _saved_hf: list[tuple[dict, dict]] = []
            try:
                _saved_hf, failed = _judge_sessions_via_transformers(
                    repo_hf, entries_list, lang,
                    stop_check=stop_check, progress_cb=_jcb_hf,
                )
            except RunStopped:
                raise
            except Exception as exc:
                failed.append(f"local judge: {type(exc).__name__}: {str(exc)[:160]}")
            for e, verdict in _saved_hf:
                _record(e, verdict, str(verdict.get("judge_gguf") or repo_hf))
            if stop_event.is_set():
                status = "stopped"
        else:
            # cloud + local endpoint — PER-ITEM stop gate (2026-12-22 audit,
            # task 3): ⏹️ aborts BEFORE the next judge call instead of after
            # it, and the ledger (finally) records the partial results.
            for i, e in enumerate(entries_list, 1):
                if stop_check():
                    status = "stopped"
                    break
                seed = zlib.crc32(
                    f"{e.get('id')}_{kind}_{datetime.now().isoformat(timespec='seconds')}".encode("utf-8")
                ) % 100_000
                try:
                    _set_status(
                        f"Judging {i}/{n} — {str(e.get('prompt_name') or e.get('id'))[:40]}…",
                        i / max(n, 1),
                    )
                    verdict = _judge_entry(
                        e, kind, str(ctx.get("base_url") or ""),
                        ctx.get("local_model"), lang, seed,
                        str(ctx.get("api_key") or ""),
                        cloud_provider=str(ctx.get("cloud_provider") or "openai"),
                        openai_api_key=str(ctx.get("openai_api_key") or ""),
                        judge_model=str(ctx.get("judge_model") or ""),
                    )
                    _record(e, verdict, str(verdict.get("judge_model") or ""))
                except Exception as exc:
                    failed.append(f"{e.get('id')}: {type(exc).__name__}: {exc}")
    except RunStopped:
        # The user hit ⏹️ mid-batch: the local batch runners re-raise
        # RunStopped on mid-stream stops; the ledger (finally) still records
        # everything that was archived before the stop.
        status = "stopped"
    except Exception as exc:
        failed.append(f"bulk judge: {type(exc).__name__}: {str(exc)[:160]}")
        state["error"] = f"{type(exc).__name__}: {str(exc)[:160]}"
        status = "stopped" if stop_event.is_set() else "error"
    finally:
        state["failed"] = failed
        state["results"] = results
        state["ok_n"] = ok_n
        state["used_model"] = used_model
        state["stopped"] = status == "stopped"
        # Ledger: ALWAYS persisted (finally) — completed, stopped or errored,
        # a partial run never desyncs runs/judge_runs.jsonl (2026-12-22
        # audit, task 3). The old code only reached this write on a clean
        # synchronous completion; a cancelled run left NO trace at all.
        _write_judge_run_record(
            run_id, kind,
            used_model
            or (str(ctx.get("local_model") or "?") if kind == "local"
                else str(ctx.get("hf_model") or "?") if kind == "local_hf"
                else str(Path(str(ctx.get("gguf") or "?")).name) if kind == "local_gguf"
                else str(ctx.get("judge_model") or "?")),
            str(ctx.get("base_url") or ""), results, failed,
            trigger="manual", status=status,
        )
        state["done"] = True


def _judge_bulk_run(entries_list: list[dict], picker: dict) -> None:
    """Seçili tüm oturumları TEK tıkla judge eder (MANUEL — asla otomatik değil).

    picker = _render_judge_source_picker çıktısı: kind cloud / local (endpoint) /
    local_gguf (diskteki GGUF — tek yükleme, hepsini birden judge eder) /
    local_hf (HF cache safetensors). Her koşu runs/judge_runs.jsonl'e bir kayıt
    yazar.

    2026-12-22 audit (task 3): the judge NO LONGER blocks the script thread.
    Everything the UI state needs — reason language, the OpenAI credential +
    judge model, the platform/server binary, the .env-resolved endpoint key —
    is captured HERE on the script thread; the work runs in a daemon worker
    (:func:`_bulk_judge_worker`) writing ONLY into a plain thread-safe state
    dict (``st.session_state["arena_bulk_judge"]``), and
    :func:`_render_bulk_judge_feedback` polls it on every script run with a
    live progress bar + ⏹️ cancel wired to ``arena_judge_stop_event`` (the key
    that used to be initialized but never read — a dead key). The ledger
    record is written in the worker's ``finally`` with a status, so partial
    runs never desync ``runs/judge_runs.jsonl``.
    """
    if not entries_list:
        return
    existing = st.session_state.get("arena_bulk_judge")
    if isinstance(existing, dict) and existing.get("active") and not existing.get("done"):
        return  # already running (defensive — the buttons are disabled while busy)
    kind = str(picker.get("kind") or "cloud")
    run_id = f"judge_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    stop_event: threading.Event = st.session_state["arena_judge_stop_event"]
    stop_event.clear()
    # --- capture EVERYTHING on the script thread (the worker never touches st) ---
    ctx: dict = {
        "entries": list(entries_list),
        "kind": kind,
        "lang": str(st.session_state.get("judge_lang", "tr") or "tr"),
        "base_url": str(picker.get("base_url") or ""),
        "local_model": picker.get("local_model"),
        "gguf": Path(str(picker.get("gguf") or "")),
        "hf_model": str(picker.get("hf_model") or ""),
        "api_key": str(picker.get("api_key") or ""),
        "cloud_provider": str(picker.get("cloud_provider") or "openai"),
        "openai_api_key": str(st.session_state.get("openai_api_key", "") or ""),
        "judge_model": str(st.session_state.get("judge_model", "") or ""),
        "run_id": run_id,
        "stop_event": stop_event,
    }
    if kind == "local_gguf":
        detected = detect_platform()
        plat = (detected if st.session_state.get("platform_choice", "auto") == "auto"
                else st.session_state.get("platform_choice", detected))
        ctx["server_bin"] = BASE_DIR / "tools" / server_binary_name(plat)
    state: dict = {
        "active": True, "done": False, "thread": None,
        "stop_event": stop_event, "kind": kind, "run_id": run_id,
        "n": len(entries_list),
        "status": "", "progress": 0.0,
        "ok_n": 0, "failed": [], "results": [], "used_model": "",
        "stopped": False, "error": "",
    }
    st.session_state["arena_bulk_judge"] = state

    def _worker() -> None:
        _bulk_judge_worker(state, ctx)

    th = threading.Thread(target=_worker, daemon=True)
    state["thread"] = th
    # "missing ScriptRunContext!" noise fix (2026-12-23): attach the script
    # thread's context BEFORE start() — attach-only; the worker still writes
    # ONLY plain state dicts + disk caches (never st.session_state / st.*).
    _attach_script_run_ctx(th)
    th.start()
    st.rerun()


def _bulk_judge_active() -> bool:
    """True while the daemon-thread bulk judge is in flight (feeds the page ``busy`` gates)."""
    state = st.session_state.get("arena_bulk_judge")
    return bool(isinstance(state, dict) and state.get("active") and not state.get("done"))


def _render_bulk_judge_feedback() -> None:
    """Live progress + ⏹️ cancel for the daemon-thread bulk judge (2026-12-22 audit, task 3).

    Called UNCONDITIONALLY at the top of ``main()`` on every script run — the
    same poll-the-plain-dict contract the "List models" probe uses:

    * while the worker runs it renders a convention-#1 progress bar mirroring
      the worker's latest ``status`` plus a **⏹️ İptal Et / ⏹️ Cancel** button
      whose only job is setting ``arena_judge_stop_event``;
    * it polls with a short ``time.sleep(0.15)`` + ``st.rerun()`` until the
      worker finishes — each rerun re-reads widget state, so a cancel click
      lands within ~one poll;
    * on completion it finalizes ON THE SCRIPT THREAD: the flash/error
      messages go into ``st.session_state``, the state is purged and the page
      reruns (no other widget key changes).
    """
    state = st.session_state.get("arena_bulk_judge")
    if not isinstance(state, dict) or not state.get("active"):
        return
    tr = str(st.session_state.get("judge_lang", "tr") or "tr").strip().lower().startswith("tr")
    stop_event: threading.Event = state["stop_event"]
    n = int(state.get("n") or 0)
    p = st.empty()
    cancel_label = "⏹️ İptal Et" if tr else "⏹️ Cancel"
    # ⏹️ Cancel button — rendered OUTSIDE the progress bar so it stays a normal
    # clickable widget, and read BEFORE the polling loop so the click is
    # consumed on this very run. Setting the event is its ONLY job: the
    # worker's per-item gates + the local batch runners' should_stop turn it
    # into a clean abort at the next boundary.
    if not state.get("done") and st.button(
        cancel_label,
        key="arena_bulk_judge_cancel",
        width="stretch",
        help=("Toplu judge'ı durdur" if tr else "Stop the bulk judge"),
    ):
        stop_event.set()

    spinner_text = (
        "⚖️ Toplu judge çalışıyor — oturumlar sırayla değerlendiriliyor..."
        if tr else "⚖️ Bulk judge running — sessions are being evaluated..."
    )
    with st.spinner(spinner_text):
        while True:
            if state.get("done"):
                break
            status = str(state.get("status") or "")
            render_progress_bar(
                p, float(state.get("progress") or 0.0),
                status or ("⚖️ Hazırlanıyor..." if tr else "⚖️ Preparing..."),
            )
            time.sleep(0.15)
            st.rerun()

    # --- finalize (script thread; the worker is done) ------------------------
    st.session_state.pop("arena_bulk_judge", None)
    ok_n = int(state.get("ok_n") or 0)
    failed = list(state.get("failed") or [])
    used_model = str(state.get("used_model") or "")
    kind = str(state.get("kind") or "cloud")
    run_id = str(state.get("run_id") or "")
    badge = ("🧠" if kind == "local_hf" else "💾" if kind == "local_gguf"
             else "💻" if kind == "local" else "☁️")
    if state.get("stopped"):
        st.session_state["arena_flash_msg"] = (
            f"⏹ Bulk judge stopped — {ok_n}/{n} judged before the stop "
            f"(run `{run_id}`); partial results were saved."
        )
    elif ok_n:
        _extra = f" {len(failed)} session(s) failed." if failed else ""
        st.session_state["arena_flash_msg"] = (
            f"Bulk judge completed — {ok_n}/{n} judged with {badge} `{used_model}` "
            f"(run `{run_id}`).{_extra}"
        )
    else:
        st.session_state["arena_flash_msg"] = f"Bulk judge — 0/{n} judged (run `{run_id}` failed)."
    if failed:
        _tail = f" (+{len(failed) - 2} more)" if len(failed) > 2 else ""
        st.session_state["arena_error_msg"] = (
            "Bulk judge errors — " + " | ".join(failed[:2]) + _tail
        )
    st.rerun()


# Localized "stopped" flash for a RerunException interrupt (2026-12-22 audit,
# task 2) — exact TR/EN templates, unit-tested in tests/test_eval_lab_ui.py.
_STOPPED_FLASH_TR = (
    "⏹ Benchmark durduruldu — sayfa yeniden yükleniyor; koşu yarıda kaldı "
    "(kısmi oturumlar diskte, judge aşaması atlandı)."
)
_STOPPED_FLASH_EN = (
    "⏹ Benchmark stopped — the page reloaded; the run was interrupted "
    "(partial sessions stay on disk, the judge phase was skipped)."
)


def _stopped_flash_text(lang: str) -> str:
    """Localized stopped flash recorded when Streamlit interrupts a synchronous run.

    ``RerunException`` derives from ``BaseException`` — ``except Exception``
    blocks never see it — so the batch-run block's explicit handler records
    this flash in ``st.session_state`` BEFORE re-raising, and the next page
    render shows WHY the run ended (2026-12-22 audit, task 2).
    """
    return (
        _STOPPED_FLASH_TR
        if str(lang or "tr").strip().lower().startswith("tr")
        else _STOPPED_FLASH_EN
    )


def _render_judge_source_picker(pfx: str) -> dict:
    """☁️ cloud / 🖥️ local judge kaynak seçici — bulk paneller paylaşır.

    Returns {"kind", "base_url", "local_model", "gguf", "hf_model", "ok", ...};
    hiçbir şey otomatik başlamaz. The local branch embeds the ONE app-wide
    ``app.model_selector`` widget UNCHANGED — the original, unrestricted
    three-option selector (``Hugging Face ID / Path`` | ``OpenAI-Compatible
    API`` | ``Local GGUF (models/)``; no ``allowed_sources``, no wrapper). The
    selected spec maps onto ``kind``: "api" → "cloud" (carrying the
    selector-resolved ``base_url`` / ``api_key`` / model id — the standard
    OpenAI-compatible client), "hf" / "gguf" → "local_hf" / "local_gguf"
    (built-in runners), so :func:`_judge_bulk_run` and Eval Lab's
    ``_judge_config_from_picker`` work seamlessly.
    """
    kind = st.radio(
        "Judge source",
        options=["cloud", "local"],
        format_func=lambda k: (
            "☁️ Cloud — OpenAI sidebar judge or Anthropic (Claude)"
            if k == "cloud"
            else "🖥️ Local model — runs on your hardware (llama.cpp / transformers)"
        ),
        key=f"{pfx}_kind",
        label_visibility="collapsed",
    )

    base_url, local_model, gguf_path, hf_model, ok = "", None, "", "", True
    # Anthropic cloud credential (2026-12-21 Anthropic task) — returned with
    # the picker so the judge calls (``_judge_entry`` / ``JudgeConfig``) forward
    # the resolved ANTHROPIC_API_KEY; "" for the local kinds.
    resolved_api_key = ""
    cloud_provider = "openai"
    if kind == "cloud":
        # Cloud provider selector (2026-12-21 Anthropic task): OpenAI (the sidebar
        # judge model) or Anthropic (Claude) — one picker, shared verbatim with
        # pages/2_Eval_Lab.py's Judge/Re-Judge panel (importlib bridge), so Claude
        # can judge there with zero duplication. The default ("openai") keeps the
        # historical sidebar-judge behavior untouched.
        cloud_provider = st.radio(
            "Cloud provider",
            ["openai", "anthropic"],
            horizontal=True,
            key=f"{pfx}_cloud_provider",
            format_func=lambda p: (
                "OpenAI — sidebar judge" if p == "openai" else "Anthropic (Claude)"
            ),
            label_visibility="collapsed",
            help="Which cloud provider judges: the OpenAI sidebar judge model, or a "
                 "Claude model through Anthropic's OpenAI-compatible endpoint "
                 "(https://api.anthropic.com/v1 — ANTHROPIC_API_KEY only).",
        )
        _reason_lang = str(st.session_state.get("judge_lang", "tr")).upper()
        if cloud_provider == "anthropic":
            resolved_api_key = resolve_local_api_key(
                ANTHROPIC_BASE_URL,
                server_label="Anthropic (Claude)",
                explicit=str(st.session_state.get("anthropic_api_key", "") or ""),
            )
            # Offline Claude list from the externalized catalog (convention #8):
            # assets/anthropic_models.json — the same list fetch_openai_models falls
            # back to when /v1/models is unreachable; "Custom Model ID..." covers
            # dated/snapshot ids the catalog does not list yet.
            options = [*load_anthropic_model_catalog(), "Custom Model ID..."]
            sel = st.selectbox("Claude judge model", options=options, key=f"{pfx}_claude_model")
            if sel == "Custom Model ID...":
                claude_model = st.text_input(
                    "Enter Custom Claude Model ID",
                    value="",
                    placeholder="e.g. claude-sonnet-5-5",
                    key=f"{pfx}_claude_custom",
                ).strip()
            else:
                claude_model = str(sel)
            st.caption(f"Will use: `{claude_model or '?'}` via Anthropic · reason language: {_reason_lang}")
            if not resolved_api_key:
                st.warning(
                    "No Anthropic API Key set — add it in **Sidebar → 2. Engine & Credentials** "
                    "(or `ANTHROPIC_API_KEY` in `.env`), or switch to OpenAI / a Local option."
                )
            ok = bool(resolved_api_key and claude_model)
            base_url = ANTHROPIC_BASE_URL
            local_model = claude_model or None
        else:
            judge_id = str(st.session_state.get("judge_model", "") or "")
            api_key = st.session_state.get("openai_api_key", "").strip()
            st.caption(f"Will use: `{judge_id}` · reason language: {_reason_lang}")
            if not api_key:
                st.warning(
                    "No OpenAI API Key set in the sidebar — add it there, or switch to a Local option."
                )
            ok = bool(judge_id and api_key)
    else:
        # 🖥️ Local model — the ONE app-wide selector embedded UNCHANGED:
        # ``app.model_selector(...)`` with NO source restriction — the
        # original, canonical three-option widget (``Hugging Face ID / Path``
        # | ``OpenAI-Compatible API`` | ``Local GGUF (models/)``; 💬 chat-only
        # toggle, HF Repo ID / Local Path / Search Keyword input with [HF
        # Cache] / [Local models/] matching + HF Hub search/download, pill
        # badges) — the EXACT same component Model A / Model B use. Spec
        # routing: "api" → kind="cloud" with the selector-resolved
        # base_url / api_key / model id (the standard OpenAI-compatible
        # client); "hf" / "gguf" → kind="local_hf" / "local_gguf" so the
        # bulk-judge worker and ``_judge_config_from_picker`` consume them
        # unchanged; the local models then run through the BUILT-IN runners
        # (llama.cpp / Transformers) — no external server is configured or
        # started.
        _spec = model_selector(
            "Local model",
            f"{pfx}_judge_local",
            discover_gguf_models(BASE_DIR / "models"),
        )
        _stype = str((_spec or {}).get("type") or "").strip().lower()
        _svalue = str((_spec or {}).get("value") or "").strip()
        if _stype == "api" and _svalue:
            # "OpenAI-Compatible API" pick — kind="cloud" carrying the
            # selector-resolved endpoint + credential + model id (Anthropic
            # base_url → the Anthropic endpoint branch of _judge_entry).
            # LOCAL bridge endpoints (Ollama / LM Studio / Unsloth / Custom)
            # are keyless by design: an empty credential resolves to the .env
            # family key or the "not-needed" placeholder
            # (``resolve_bridge_api_key``) so ``OpenAI(...)`` never raises on
            # it; cloud hosts keep "" ("not configured" → the warning below).
            _abase = str((_spec or {}).get("base_url") or "").strip()
            _a_key = str((_spec or {}).get("api_key") or "").strip()
            if _abase and not _a_key:
                _a_key = resolve_bridge_api_key(_abase)
            if _abase and _a_key:
                kind = "cloud"
                base_url = _abase
                local_model = _svalue
                resolved_api_key = _a_key
                cloud_provider = "anthropic" if _abase == ANTHROPIC_BASE_URL else "openai"
                ok = True
                st.caption(
                    f"Will use: `{_svalue}` via "
                    + ("Anthropic" if cloud_provider == "anthropic" else "OpenAI-compatible API")
                )
            else:
                # No credential resolved (the selector already warned).
                st.warning(
                    "The selected cloud API model has no API key — add it in "
                    "**Sidebar → 2. Engine & Credentials** (or `.env`), or pick another judge source."
                )
                ok = False
        elif _stype == "hf" and _svalue:
            kind = "local_hf"
            hf_model = _svalue
            ok = True
            _nt = _judge_model_note(_svalue, "transformers")
            if _nt:
                st.caption(_nt)
        elif _stype == "gguf" and _svalue:
            kind = "local_gguf"
            gguf_path = _svalue
            ok = True
            _nt = _judge_model_note(str((_spec or {}).get("label") or _svalue), "gguf")
            if _nt:
                st.caption(_nt)
        else:
            # Nothing selectable (empty disk / filter hid everything — the
            # selector already rendered the actionable warning for both).
            ok = False
    return {"kind": kind, "base_url": base_url, "local_model": local_model,
            "gguf": gguf_path, "hf_model": hf_model, "ok": ok,
            "api_key": resolved_api_key, "cloud_provider": cloud_provider}


def main() -> None:
    if "arena_running" not in st.session_state:
        st.session_state["arena_running"] = False
    if "arena_job" not in st.session_state:
        st.session_state["arena_job"] = None
    if "arena_stop_event" not in st.session_state:
        st.session_state["arena_stop_event"] = threading.Event()
    if "arena_judging" not in st.session_state:
        st.session_state["arena_judging"] = False
    if "arena_judge_target" not in st.session_state:
        st.session_state["arena_judge_target"] = None
    if "arena_judge_stop_event" not in st.session_state:
        st.session_state["arena_judge_stop_event"] = threading.Event()
    if "arena_active_view" not in st.session_state:
        st.session_state["arena_active_view"] = "⚔️ New Comparison"
    if "arena_selected_batch" not in st.session_state:
        st.session_state["arena_selected_batch"] = None
    if "arena_flash_msg" not in st.session_state:
        st.session_state["arena_flash_msg"] = None
    if "arena_error_msg" not in st.session_state:
        st.session_state["arena_error_msg"] = None

    if st.session_state.get("arena_pending_view"):
        st.session_state["arena_active_view"] = st.session_state.pop("arena_pending_view")

    is_running = bool(st.session_state["arena_running"])
    # The daemon-thread bulk judge (2026-12-22 audit, task 3) counts as busy:
    # every widget gate keyed on ``busy`` (view switch, selectors, delete
    # buttons) stays locked while the background worker runs.
    busy = bool(is_running or st.session_state["arena_judging"] or _bulk_judge_active())
    view_options = ["⚔️ New Comparison", "📂 Arena History & Results"]

    def _render_arena_header() -> None:
        st.header("⚔️ Side-by-Side A/B Model Arena")
        st.caption("Models run sequentially to guarantee zero VRAM overlap, and every session is saved to disk.")
        st.segmented_control(
            "Arena Section",
            options=view_options,
            key="arena_active_view",
            label_visibility="collapsed",
            disabled=busy,
        )

    render_sidebar(header_fn=_render_arena_header)

    if st.session_state["arena_flash_msg"]:
        st.success(st.session_state["arena_flash_msg"])
        st.session_state["arena_flash_msg"] = None

    if st.session_state["arena_error_msg"]:
        st.error(st.session_state["arena_error_msg"])
        st.session_state["arena_error_msg"] = None

    # Daemon-thread bulk judge feedback (2026-12-22 audit, task 3): live
    # progress + ⏹️ Cancel, polled from the worker's plain state dict on every
    # script run; finalizes (flash/error + purge + rerun) on THIS thread once
    # the worker is done. No-op when no bulk judge is in flight.
    _render_bulk_judge_feedback()

    active_view = st.session_state.get("arena_active_view") or "⚔️ New Comparison"

    st.divider()

    if active_view == "⚔️ New Comparison":
        gguf_files = discover_gguf_models(BASE_DIR / "models")
        detected = detect_platform()
        resolved_plat = detected if st.session_state["platform_choice"] == "auto" else st.session_state["platform_choice"]
        server_bin = BASE_DIR / "tools" / server_binary_name(resolved_plat)

        col_a, col_b = st.columns(2)
        with col_a:
            st.subheader(
                "Model A",
                help="Baseline model evaluated first. VRAM is completely freed before Model B starts.",
            )
            spec_a = model_selector("Model A", "arena_a", gguf_files, default_idx=0)
        with col_b:
            st.subheader(
                "Model B",
                help="Candidate model evaluated second under identical temperature, token limit, and system prompt settings.",
            )
            spec_b = model_selector("Model B", "arena_b", gguf_files, default_idx=1)

        st.divider()

        preset_prompts = {
            # --- Standart degerlendirme kategorileri (sektor benchmark taksonomisi) ---
            "Summarization — exactly 3 bullets": "Summarize the key differences between RAM and SSD storage in exactly 3 bullet points.",
            "Structured JSON extraction": 'Extract person, city, and year from this sentence and return valid JSON only: "Marie Curie moved to Paris in 1891."',
            "Grounded Q&A — hallucination check": "Based ONLY on this text, what is the company's stock ticker? Text: 'Acme Robotics builds warehouse drones in Munich.'",
            "Factual Q&A — science": "Explain in exactly 2 sentences why the sky appears blue during the day.",
            "Math — step by step": "Solve for x: 3x + 7 = 22. Show each step of your work.",
            "Logical reasoning — trick question": "A farmer has 17 sheep. All but 9 run away. How many sheep does the farmer have left? Give the number and one sentence of reasoning.",
            "Coding — Python function": "Write a Python function that returns the second-largest number in a list. Include one example call and its output.",
            "Translation — English to French": "Translate into French: 'The weather is beautiful today — let's go for a walk in the park.'",
            "Strict formatting — negative constraint": "Explain what a database is in exactly 2 sentences, without using the word 'data'.",
            "Creative writing — short poem": "Write a short poem of 4-6 lines about a robot learning to smile.",
            "Role-play — explain to a child": "You are a patient physics teacher. Explain gravity to a 10-year-old in under 100 words.",
            "Planning — real-world itinerary": "Plan a one-day itinerary for a first-time visitor to Istanbul: morning, afternoon and evening, with one practical tip for each part.",
            "Comparison — with a verdict": "Compare Python and JavaScript for someone learning to program for the first time. End with a one-sentence recommendation.",
        }

        st.markdown("#### 🧪 Test Prompts")

        def _seed_manual_prompts() -> None:
            # Manual moduna geciste multiselect bos baslamasın: o an çekilişteki
            # küme (yoksa taze çekiliş) ile önceden doldurulur; kullanıcı yalnızca
            # ayarlar. Böylece "kendi prompt'umla birlikte en az 2 hazır prompt'u
            # seçebileyim" akışı tek dokunuşla çalışır.
            try:
                # Dropdown = PRESET sayisi; kendi prompt'u uste eklenir (2026-12-20)
                need = max(1, int(st.session_state.get("arena_batch_size", 3)))
            except (TypeError, ValueError):
                need = 3
            pool = list(preset_prompts.keys())
            draw = st.session_state.get("arena_preset_draw")
            if not draw or len(draw) < need or not all(x in preset_prompts for x in draw):
                draw = random.sample(pool, min(need, len(pool)))
                st.session_state["arena_preset_draw"] = draw
            st.session_state["arena_manual_prompts"] = list(draw)[:need]

        prompt_mode = st.radio(
            "Prompt Selection",
            ["🎲 Random", "✋ Manual"],
            horizontal=True,
            key="arena_prompt_mode",
            on_change=_seed_manual_prompts,
            help="🎲 Random: draws a preset set so you can start right away. ✋ Manual: you pick the presets — switching pre-fills the current draw so you can adjust it.",
        )

        custom_prompt = st.text_area(
            "Your Own Prompt (Optional)",
            height=90,
            key="arena_custom_prompt",
            placeholder="Enter your own prompt here (optional) — it will be added ON TOP of the preset prompts...",
            help="Your own prompt is added on top of the preset count below: e.g. 3 preset prompts + your prompt = 4 prompts in total.",
        ).strip()

        # Preset sayaci + Shuffle, kendi prompt blogunun HEMEN ALTINDA (kullanici kurali,
        # 2026-12-20): Run Plan'in hemen üstünde olsun, sayıya göre ne çalışacağı netleşsin.
        c_count, c_shuffle = st.columns([2, 1])
        with c_count:
            n_presets = st.selectbox(
                "Total Preset Prompts",
                options=[2, 3, 4, 5, 6, 7, 8, 9, 10],
                index=1,  # varsayilan 3 preset (index=0 → 2 olurdu)
                key="arena_batch_size",
                help="How many PRESET prompts to run — your own prompt (if any) is added ON TOP: e.g. 3 presets + your prompt = 4 prompts total. Preset count 2 is valid only together with your own prompt (2 + yours = 3, the minimum); without it the minimum is 3. In ✋ Manual mode you may select more; the Run Plan shows the actual batch.",
            )
        with c_shuffle:
            st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
            reshuffle = st.button(
                "🎲 Shuffle",
                key="arena_reshuffle_btn",
                width="stretch",
                disabled=(prompt_mode != "🎲 Random") or is_running,
                help="Draw a new random preset set.",
            )

        has_custom = bool(custom_prompt)
        # Kullanici kurali (guncellendi 2026-12-20): dropdown = PRESET sayisi; kendi
        # prompt'u ÜSTE eklenir (3 preset + kendi = toplam 4). Kendi prompt'u'suz asgari
        # 3 preset; kendi prompt'uyla asgari 2 preset (2 + kendi = toplam 3).
        needed_presets = n_presets

        manual_sel: list[str] = []
        if prompt_mode == "✋ Manual":
            manual_sel = st.multiselect(
                "Select Preset Prompts",
                options=list(preset_prompts.keys()),
                key="arena_manual_prompts",
                help=f"Select at least {needed_presets} preset prompt{'s' if needed_presets > 1 else ''}"
                     + (" — your own prompt is added on top." if has_custom else "."),
            )

        if reshuffle:
            st.session_state["arena_preset_draw"] = None
        chosen_presets: list[str] = []
        if prompt_mode == "🎲 Random":
            draw = st.session_state.get("arena_preset_draw")
            if not draw or len(draw) < needed_presets or not all(x in preset_prompts for x in draw):
                draw = random.sample(list(preset_prompts.keys()), min(needed_presets, len(preset_prompts)))
                st.session_state["arena_preset_draw"] = draw
            chosen_presets = list(draw)[:needed_presets]
        else:
            chosen_presets = [x for x in manual_sel if x in preset_prompts]

        enough_presets = len(chosen_presets) >= needed_presets
        # 2 preset + kendi prompt'u YOK: run kilitli (kendi prompt'u'suz asgari 3 preset)
        if n_presets < 3 and not has_custom:
            enough_presets = False
            st.warning(
                "ℹ️ 2 preset prompts is only valid together with your own prompt (2 presets + yours = 3 total, "
                "the minimum). Without a custom prompt pick 3+ presets — or write one in 'Your Own Prompt'."
            )
        if not enough_presets and prompt_mode == "✋ Manual":
            st.warning(
                f"Please select at least {needed_presets} preset prompt{'s' if needed_presets > 1 else ''}"
                + (" — your own prompt is added on top." if has_custom else ".")
            )

        # Calisma plani: once kullanici prompt'u, sonra hazir prompt'lar
        plan: list[tuple[str, str]] = []
        if has_custom:
            plan.append(("Your Prompt", custom_prompt))
        plan.extend((name, preset_prompts[name]) for name in chosen_presets)

        if plan:
            _n_pre = len(chosen_presets)
            _comp = (f"1 yours + {_n_pre} preset{'s' if _n_pre != 1 else ''}" if has_custom
                     else f"{_n_pre} preset prompt{'s' if _n_pre != 1 else ''}")
            plan_md = f"> **🧪 Run Plan — {len(plan)} prompt{'s' if len(plan) > 1 else ''} · {_comp}:**\n" + "\n".join(
                f"> {i}. **{nm}** — {tx}" for i, (nm, tx) in enumerate(plan, 1)
            )
            st.markdown(plan_md)

        judge_id_ui = str(st.session_state.get("judge_model", ""))
        judge_lang_ui = str(st.session_state.get("judge_lang", "tr"))
        lang_badge_ui = "TR" if judge_lang_ui == "tr" else "EN"
        # ⚖️ Judge seçimi run ÖNCESİ ZORUNLU (2026-12-20): judge skoru olmadan karşılaştırma
        # kartları sağlıklı bilgi vermiyor. API anahtarı yoksa veya internet kapalıysa
        # lokal judge varsayılan seçenek olur.
        _j_key = str(st.session_state.get("openai_api_key", "") or "").strip()
        _j_online = _internet_ok()
        _j_default_local = (not _j_key) or (not _j_online)
        st.markdown("#### ⚖️ Judge — required before run")
        _j_kind = st.radio(
            "Judge source",
            options=["cloud", "local"],
            index=1 if _j_default_local else 0,
            format_func=lambda k: (
                f"☁️ Cloud — sidebar judge (`{judge_id_ui}` · {lang_badge_ui})"
                if k == "cloud" else "💻 Local model — runs on your hardware (llama.cpp / transformers)"
            ),
            key="arena_judge_kind",
            label_visibility="collapsed",
        )
        _j_choice: dict | None = None
        _judge_ok = False
        if _j_kind == "cloud":
            if not _j_key:
                st.warning("No OpenAI API Key in the sidebar — cloud judge is unavailable. Add a key, or switch to Local.")
            elif not _j_online:
                st.warning("No internet connection detected — the cloud judge will likely fail. Local judge is recommended.")
            _j_choice = {"kind": "cloud"}
            _judge_ok = bool(_j_key)
        else:
            if _j_default_local:
                _why = "no OpenAI API key" if not _j_key else "no internet connection"
                st.info(f"💻 Local judge is the default right now ({_why}).")
            # The ONE app-wide selector embedded UNCHANGED:
            # ``app.model_selector(...)`` with NO source restriction — the
            # original, canonical three-option widget (``Hugging Face ID /
            # Path`` | ``OpenAI-Compatible API`` | ``Local GGUF (models/)``;
            # 💬 chat-only toggle, HF Repo ID / Local Path / Search Keyword
            # input with [HF Cache] / [Local models/] matching + HF Hub
            # search/download, pill badges) — the EXACT same component Model
            # A / Model B use. Spec routing: "api" → kind="cloud" with the
            # selector-resolved base_url / api_key / model id (the standard
            # OpenAI-compatible client); local picks map onto the historical
            # option contract (``path`` / ``repo_id`` + ``judge_backend``) so
            # the run block consumes them unchanged; HF cache safetensors →
            # transformers judge yolu, GGUF → llama.cpp yolu.
            _j_spec = model_selector(
                "Local judge model",
                "arena_judge",
                gguf_files,
            )
            _jtype = str((_j_spec or {}).get("type") or "").strip().lower()
            _jvalue = str((_j_spec or {}).get("value") or "").strip()
            if _jtype == "api" and _jvalue:
                # "OpenAI-Compatible API" pick — kind="cloud" carrying the
                # selector-resolved endpoint + credential + model id; the run
                # block's cloud branch forwards them to _judge_entry.
                _j_base = str((_j_spec or {}).get("base_url") or "").strip()
                _j_key = str((_j_spec or {}).get("api_key") or "").strip()
                if _j_base and not _j_key:
                    # LOCAL bridge endpoint (Ollama / LM Studio / Unsloth /
                    # Custom): keyless by design — the .env family key or the
                    # "not-needed" placeholder, so OpenAI(...) never raises on
                    # an empty local key; cloud hosts stay "not configured".
                    _j_key = resolve_bridge_api_key(_j_base)
                if _j_base and _j_key:
                    _j_choice = {
                        "kind": "cloud",
                        "base_url": _j_base,
                        "api_key": _j_key,
                        "model": _jvalue,
                    }
                    _judge_ok = True
                else:
                    # No credential resolved (the selector already warned).
                    st.warning(
                        "The selected cloud API model has no API key — add it in "
                        "**Sidebar → 2. Engine & Credentials** (or `.env`), or pick another judge source."
                    )
            elif _jvalue:
                _jopt_sel = {
                    "label": str((_j_spec or {}).get("label") or _jvalue),
                    "name": str((_j_spec or {}).get("label") or _jvalue),
                    "on_disk": True,
                    "path": _jvalue if _jtype == "gguf" else "",
                    # "hf_gguf" (a Hub GGUF quant picked in the selector) keeps
                    # its repo id so the run block downloads a quant and judges
                    # through llama.cpp — same contract as a repo-id judge.
                    "repo_id": _jvalue if _jtype in ("hf", "hf_gguf") else "",
                    "judge_backend": "transformers" if _jtype == "hf" else "gguf",
                    "source": str((_j_spec or {}).get("source_tag") or ""),
                }
                _j_choice = {
                    "kind": "local_hf" if _jtype == "hf" else "local_gguf",
                    "option": _jopt_sel,
                }
                _judge_ok = True
                _jnote = _judge_model_note(
                    str(_jopt_sel.get("repo_id") or _jopt_sel.get("name") or ""),
                    str(_jopt_sel.get("judge_backend") or "gguf"),
                )
                if _jnote:
                    st.caption(_jnote)
        if not _judge_ok:
            st.caption("⚠️ Judge selection is required: comparison cards don't give healthy information without judge scores.")

        session_label = st.text_input(
            "Batch Label (Optional)",
            value=datetime.now().strftime("arena_%Y%m%d_%H%M%S"),
            help="Sessions are saved as `<label>_p1.json`, `<label>_p2.json`, ... under `runs/arena/`.",
        ).strip()

        if is_running:
            stop_clicked = st.button("⏹ Stop Execution", key="arena_stop_btn", type="primary", width="stretch")
            run_clicked = False
        else:
            run_clicked = st.button(
                f"Run Comparison ({len(plan)} prompt{'s' if len(plan) > 1 else ''} · Model A → Model B)",
                key="arena_run_btn", type="primary", width="stretch",
                disabled=not enough_presets or not _judge_ok,
            )
            stop_clicked = False

        if stop_clicked:
            st.session_state["arena_stop_event"].set()
            active_job = st.session_state.get("arena_job") or {}
            for sp_key in ("spec_a", "spec_b"):
                sp = active_job.get(sp_key) or {}
                if sp.get("type") == "api" and sp.get("base_url") and sp.get("value"):
                    unload_local_api_model(sp["base_url"], sp["value"], api_key=sp.get("api_key", ""))
            purge_orphan_server_procs(BASE_DIR / "tools")
            free_vram()
            st.session_state["arena_running"] = False
            st.session_state["arena_job"] = None
            st.session_state["arena_flash_msg"] = "Execution stopped by user. VRAM has been cleared."
            st.rerun()

        if run_clicked and not is_running:
            if not plan:
                st.warning("Please add at least one prompt.")
            elif not spec_a["value"] or not spec_b["value"]:
                st.error("Both Model A and Model B must be selected.")
            elif (spec_a["type"] in ("gguf", "hf_gguf") or spec_b["type"] in ("gguf", "hf_gguf")) and not server_bin.exists():
                st.error(f"`{server_bin.name}` not found in `tools/`. Please click **Install / Check** in the sidebar first.")
            else:
                st.session_state["arena_stop_event"].clear()
                st.session_state["arena_running"] = True
                st.session_state["arena_job"] = {
                    "prompts": plan,
                    "spec_a": spec_a,
                    "spec_b": spec_b,
                    "session_label": session_label,
                    "judge": _j_choice,
                }
                st.rerun()

        if st.session_state["arena_running"] and st.session_state["arena_job"] is not None:
            job = st.session_state["arena_job"]
            stop_event: threading.Event = st.session_state["arena_stop_event"]
            prompts = list(job.get("prompts") or [])
            judge_cfg = job.get("judge") or {}
            judge_kind = str(judge_cfg.get("kind") or "")  # "cloud" | "local_gguf" | "local_hf"
            n_prompts = len(prompts)
            # Aşamalar: prompt başına A + B; cloud judge oturum başına +1 birim;
            # lokal GGUF: +1 çözümleme/indirme +1 toplu judge; lokal HF: +1 yükleme+toplu judge.
            stages = n_prompts * 2
            if judge_kind == "cloud":
                stages += n_prompts
            elif judge_kind == "local_gguf":
                stages += 2
            elif judge_kind == "local_hf":
                stages += 1
            completed_ids: list[str] = []
            saved_entries: list[dict] = []
            judge_lang_run = str(st.session_state.get("judge_lang", "tr"))
            # Cloud judge id: the picker-resolved model (a model_selector
            # "OpenAI-Compatible API" pick arrives via judge_cfg["model"]) wins;
            # otherwise the sidebar judge model (historical behavior).
            judge_id_run = str(judge_cfg.get("model") or st.session_state.get("judge_model", ""))
            j_run_id, j_n_ok = "", 0

            try:
                st.info(
                    f"Running batch comparison — {n_prompts} prompt"
                    + ("s" if n_prompts > 1 else "")
                    + f" × Model A → Model B + judge ({'cloud' if judge_kind == 'cloud' else 'local GGUF' if judge_kind == 'local_gguf' else 'local transformers'}). "
                    + "Click **⏹ Stop Execution** above to abort."
                )
                p_prog = st.empty()
                s_idx = 0

                # --- ⚖️ Lokal judge: dosya çöz / indir (1 birim; durdurulursa kısmi dosya silinir) ---
                judge_gguf_path: Path | None = None
                if judge_kind == "local_gguf":
                    _jopt = judge_cfg.get("option") or {}
                    if _jopt.get("path") and Path(_jopt["path"]).exists():
                        judge_gguf_path = Path(_jopt["path"])
                        render_progress_bar(p_prog, (s_idx + 0.5) / stages,
                                            f"⚖️ Judge: using `{judge_gguf_path.name}`")
                    else:
                        _repo = str(_jopt.get("repo_id") or "")
                        if not _repo:
                            raise RuntimeError("Local judge model could not be resolved (missing path/repo).")
                        try:
                            _fname = _resolve_gguf_filename(_repo)
                        except DownloadCancelled:
                            raise
                        except Exception as exc:
                            raise RuntimeError(
                                f"Judge model file list could not be fetched (`{_repo}`) — internet is required to download: {exc}"
                            ) from exc
                        _dest = BASE_DIR / "models" / _fname
                        if _dest.exists() and _dest.stat().st_size > 0:
                            judge_gguf_path = _dest
                            render_progress_bar(p_prog, (s_idx + 0.9) / stages,
                                                f"⚖️ Judge: `{_fname}` already on disk")
                        else:
                            def _dl_cb(_label: str, _frac: float) -> None:
                                render_progress_bar(p_prog, (s_idx + _frac) / stages, f"⬇️ {_label}")
                            judge_gguf_path = ensure_hf_gguf_downloaded(
                                _repo, _fname, BASE_DIR / "models",
                                progress_cb=_dl_cb,
                                should_stop=make_stop_check(stop_event),
                            )
                    s_idx += 1

                for pi, (pname, ptext) in enumerate(prompts, start=1):
                    if stop_event.is_set():
                        break
                    # --- Model A ---
                    out_a = _run_single_prompt(
                        job["spec_a"], ptext, server_bin, stop_event, p_prog,
                        f"[{pi}/{n_prompts} · A]",
                        p_offset=s_idx / stages, p_scale=1.0 / stages,
                    )
                    s_idx += 1
                    if stop_event.is_set():
                        break
                    # --- Model B ---
                    out_b = _run_single_prompt(
                        job["spec_b"], ptext, server_bin, stop_event, p_prog,
                        f"[{pi}/{n_prompts} · B]",
                        p_offset=s_idx / stages, p_scale=1.0 / stages,
                    )
                    s_idx += 1
                    if stop_event.is_set():
                        break

                    # --- Oturumu kaydet ---
                    safe_base = "".join(
                        c if c.isalnum() or c in ("-", "_") else "_"
                        for c in (job["session_label"] or datetime.now().strftime("arena_%Y%m%d_%H%M%S"))
                    ) or datetime.now().strftime("arena_%Y%m%d_%H%M%S")
                    safe_id = f"{safe_base}_p{pi}"
                    _k = 2
                    while (ARENA_DIR / f"{safe_id}.json").exists():
                        safe_id = f"{safe_base}_p{pi}_{_k}"
                        _k += 1

                    entry = {
                        "id": safe_id,
                        "created_at": datetime.now().isoformat(timespec="seconds"),
                        "prompt": ptext,
                        "prompt_name": pname,
                        "label_a": job["spec_a"]["label"],
                        "label_b": job["spec_b"]["label"],
                        "out_a": out_a,
                        "out_b": out_b,
                        "verdict": None,
                    }
                    _save_arena_entry(entry)
                    completed_ids.append(safe_id)
                    saved_entries.append(entry)

                # --- ⚖️ Judge aşaması: kaydedilen oturumları önceden seçilen judge değerlendirir ---
                # (2026-12-20: kullanıcı run ÖNCESİ seçtiği için bu aşama onun onayıyla çalışır;
                # başarısız oturumlar judge'suz kalır ve History'den sonra judge edilebilir.)
                if judge_kind in ("cloud", "local_gguf", "local_hf") and saved_entries and not stop_event.is_set():
                    j_run_id = f"judge_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
                    j_results: list[dict] = []
                    j_failed: list[str] = []
                    if judge_kind == "local_gguf" and judge_gguf_path is not None:
                        def _jcb(_i: float, _t: float, _msg: str) -> None:
                            render_progress_bar(p_prog, (s_idx + _i / max(_t, 1)) / stages,
                                                f"⚖️ [local judge] {_msg}")
                        _saved: list[tuple[dict, dict]] = []
                        try:
                            _saved, _jf = _judge_sessions_via_gguf(
                                judge_gguf_path, server_bin, saved_entries, judge_lang_run,
                                stop_check=make_stop_check(stop_event), progress_cb=_jcb,
                            )
                            j_failed.extend(_jf)
                        except DownloadCancelled:
                            raise
                        except Exception as jexc:
                            j_failed.append(f"local judge: {type(jexc).__name__}: {str(jexc)[:160]}")
                        for _e, _v in _saved:
                            _archive_and_save(_e, _v)
                            j_results.append({
                                "session_id": _e.get("id"),
                                "prompt_name": str(_e.get("prompt_name") or ""),
                                "score_a": _v.get("score_base"),
                                "score_gguf": _v.get("score_gguf"),
                                "winner": _v.get("winner"),
                            })
                        _write_judge_run_record(
                            j_run_id, "local_gguf", str(judge_gguf_path.name), "",
                            j_results, j_failed, trigger="run",
                        )
                        j_n_ok = len(j_results)
                    elif judge_kind == "local_hf":
                        _jopt_hf = judge_cfg.get("option") or {}
                        _repo_hf = str(_jopt_hf.get("repo_id") or "")
                        if not _repo_hf:
                            j_failed.append("local judge: transformers model could not be resolved (missing repo_id)")
                        else:
                            def _jcb_hf(_i: float, _t: float, _msg: str) -> None:
                                render_progress_bar(p_prog, (s_idx + _i / max(_t, 1)) / stages,
                                                    f"⚖️ [local judge · transformers] {_msg}")
                            _saved_hf: list[tuple[dict, dict]] = []
                            try:
                                _saved_hf, _jf_hf = _judge_sessions_via_transformers(
                                    _repo_hf, saved_entries, judge_lang_run,
                                    stop_check=make_stop_check(stop_event), progress_cb=_jcb_hf,
                                )
                                j_failed.extend(_jf_hf)
                            except DownloadCancelled:
                                raise
                            except Exception as jexc:
                                j_failed.append(f"local judge: {type(jexc).__name__}: {str(jexc)[:160]}")
                            for _e, _v in _saved_hf:
                                _archive_and_save(_e, _v)
                                j_results.append({
                                    "session_id": _e.get("id"),
                                    "prompt_name": str(_e.get("prompt_name") or ""),
                                    "score_a": _v.get("score_base"),
                                    "score_gguf": _v.get("score_gguf"),
                                    "winner": _v.get("winner"),
                                })
                            _write_judge_run_record(
                                j_run_id, "local_hf", _repo_hf, "",
                                j_results, j_failed, trigger="run",
                            )
                            j_n_ok = len(j_results)
                    elif judge_kind == "cloud":
                        # Cloud judge wiring: a model_selector "OpenAI-Compatible
                        # API" pick arrives in judge_cfg carrying the
                        # picker-resolved base_url / api_key / model — those
                        # route through the standard OpenAI-compatible client
                        # (Anthropic base_url → the Anthropic endpoint branch);
                        # the sidebar cloud path leaves them empty (the
                        # historical session_state reads inside _judge_entry).
                        _jc_base = str(judge_cfg.get("base_url") or "")
                        _jc_key = str(judge_cfg.get("api_key") or "")
                        _jc_model = str(judge_cfg.get("model") or "")
                        for _ji, _e in enumerate(saved_entries, 1):
                            if stop_event.is_set():
                                break
                            render_progress_bar(
                                p_prog, (s_idx + _ji) / stages,
                                f"⚖️ Judging {_ji}/{len(saved_entries)} with {judge_id_run}...",
                            )
                            try:
                                _v = _judge_entry(
                                    _e, "cloud", _jc_base, _jc_model or None, judge_lang_run,
                                    zlib.crc32(f"{_e.get('id')}_{judge_id_run}".encode("utf-8")) % 100_000,
                                    _jc_key,
                                    cloud_provider=("anthropic" if _jc_base == ANTHROPIC_BASE_URL else "openai"),
                                    openai_api_key=(_jc_key or None),
                                    judge_model=(_jc_model or None),
                                )
                                _archive_and_save(_e, _v)
                                j_results.append({
                                    "session_id": _e.get("id"),
                                    "prompt_name": str(_e.get("prompt_name") or ""),
                                    "score_a": _v.get("score_base"),
                                    "score_gguf": _v.get("score_gguf"),
                                    "winner": _v.get("winner"),
                                })
                            except Exception as jexc:
                                j_failed.append(f"{_e.get('id')}: {type(jexc).__name__}: {str(jexc)[:120]}")
                        _write_judge_run_record(
                            j_run_id, "cloud", judge_id_run, _jc_base,
                            j_results, j_failed, trigger="run",
                        )
                        j_n_ok = len(j_results)
                    if j_failed:
                        _jtail = f" (+{len(j_failed) - 2} more)" if len(j_failed) > 2 else ""
                        st.session_state["arena_error_msg"] = (
                            f"Judge phase — {len(j_failed)} session(s) unjudged: "
                            + " | ".join(j_failed[:2]) + _jtail
                            + " (re-judge later from Arena History)."
                        )

            except RerunException:
                # Streamlit interrupts the synchronous batch when the page
                # reloads / a widget triggers a rerun (2026-12-22 audit,
                # task 2): RerunException derives from BaseException — the
                # ``except Exception`` below NEVER catches it. Record the
                # localized stopped flash BEFORE re-raising so the next page
                # render shows WHY the run ended; ``finally`` still releases
                # the running flags + VRAM hygiene and must NOT overwrite this
                # flash with the completion copy (guard below).
                st.session_state["arena_flash_msg"] = _stopped_flash_text(judge_lang_run)
                raise
            except DownloadCancelled:
                st.session_state["arena_flash_msg"] = "Download stopped by user. Partial files were deleted."
            except Exception as exc:
                st.session_state["arena_error_msg"] = f"Execution error: {exc}"
            finally:
                if stop_event.is_set():
                    purge_orphan_server_procs(BASE_DIR / "tools")
                st.session_state["arena_running"] = False
                st.session_state["arena_job"] = None
                # Completion flash guard (2026-12-22 audit, task 2): never
                # overwrite a flash already recorded this run — the
                # RerunException stopped flash above (or the DownloadCancelled
                # copy). A clean/⏹-stopped run still reaches here with no flash
                # set and reports what was saved, exactly as before.
                if completed_ids and not st.session_state.get("arena_flash_msg"):
                    # Çift gruplama (2026-12-20): koşu sonrası en yeni çift listenin başına gelir
                    # (entries newest-first) → seçim varsayılana sıfırlanır (index 0 = en yeni çift).
                    st.session_state["arena_selected_batch"] = None
                    st.session_state["arena_pending_view"] = "📂 Arena History & Results"
                    _msg = f"Batch comparison completed — {len(completed_ids)} session(s) saved to `runs/arena/`."
                    if j_run_id:
                        _msg += (f" Judge: {j_n_ok}/{len(completed_ids)} scored (run `{j_run_id}`) "
                                 f"— re-judge later from History.")
                    st.session_state["arena_flash_msg"] = _msg
                st.rerun()

    else:
        entries = _list_arena_entries()
        if not entries:
            st.info("No saved Arena sessions yet. Run your first comparison in **⚔️ New Comparison**.")
        else:
            # Model çifti bazında seçim (2026-12-20): dropdown artık koşu (batch) değil
            # MODEL ÇİFTİ bazında — (A,B) ile (B,A) TEK kayıt (sıra bağımsız, _family_key).
            # Başlık: kısa ad + kuantizasyon + kümülatif soru sayısı + [Judged] + son test tarihi.
            pair_map: dict[tuple, list[dict]] = {}
            for e in entries:  # entries newest-first → grup sırası = en yeni çift önce
                pair_map.setdefault(
                    _pair_key(e.get("label_a") or "", e.get("label_b") or ""), []).append(e)
            pair_ids = list(pair_map.keys())
            default_idx = 0
            if st.session_state.get("arena_selected_batch") in pair_ids:
                default_idx = pair_ids.index(st.session_state["arena_selected_batch"])

            sel_col, del_one_col, del_all_col = st.columns([3, 1, 1])
            with sel_col:
                selected_pair = st.selectbox(
                    "Select Comparison Batch",
                    options=pair_ids,
                    index=default_idx,
                    format_func=lambda pk: _pair_display(pair_map.get(pk) or []),
                    key="arena_batch_selector",
                    disabled=busy,
                )
                st.session_state["arena_selected_batch"] = selected_pair

            with del_one_col:
                st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
                if st.button("🗑️ Delete Pair", key="arena_del_one_btn", width="stretch", disabled=busy):
                    _del_items = pair_map.get(selected_pair) or []
                    _del_ids = {str(_e_d.get("id") or "") for _e_d in _del_items}
                    _rep_d = _del_items[0] if _del_items else {}
                    _pair_name = (f"{_short_model_name(_rep_d.get('label_a') or 'A')}"
                                  f" vs {_short_model_name(_rep_d.get('label_b') or 'B')}")
                    for _e_d in _del_items:
                        (ARENA_DIR / f"{_e_d['id']}.json").unlink(missing_ok=True)
                    _jr_rm = _prune_judge_runs(_del_ids)  # yetim judge-run kayıtları da temizlensin
                    st.session_state["arena_selected_batch"] = None
                    _jr_msg = f" + {_jr_rm} orphaned judge-run record(s) pruned." if _jr_rm else ""
                    st.session_state["arena_flash_msg"] = (
                        f"Deleted pair `{_pair_name}` ({len(_del_items)} session(s)).{_jr_msg}"
                    )
                    st.rerun()

            with del_all_col:
                st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
                with st.popover("🧹 Delete All", width="stretch", disabled=busy):
                    st.warning("This will permanently delete all saved Arena sessions AND the judge-run ledger.")
                    if st.button("Confirm Delete All", key="arena_del_all_btn", type="primary", width="stretch"):
                        for p in ARENA_DIR.glob("*.json"):
                            p.unlink(missing_ok=True)
                        _jr_rm = _prune_judge_runs(None)  # tüm oturumlar gitti → defter sıfırlanır
                        st.session_state["arena_selected_batch"] = None
                        _jr_msg = f" Judge-run ledger cleared ({_jr_rm} record(s))." if _jr_rm else ""
                        st.session_state["arena_flash_msg"] = (
                            "All Arena sessions have been deleted." + _jr_msg
                        )
                        st.rerun()

            # --- 🏆 Oturum Kararı kartı (P-A/P-B/P-C/P-D — eklendi 2026-12-19) ---
            # Tüm judge'lanmış oturumların agregası; dil, judge_lang tercihini izler.
            # Kart görsel düzeni Eval Lab'deki karar kartıyla aynı deseni kullanır.
            from core.data_engine import bootstrap_diff_ci
            a_lang = st.session_state.get("judge_lang", "tr")
            a_labels = get_report_labels(a_lang)
            a_card = a_labels.get("card") or {}
            a_gloss = a_labels.get("glossary") or {}
            # Kart SEÇİLİ ÇİFTE kapsanır (2026-12-20): yalnız o çiftin oturumları toplanır
            # (önceki davranış tüm judge'lanmış oturumları global topluyordu — çift karışması da böyle önlenir).
            _sel_pair_key = st.session_state.get("arena_selected_batch")
            _pair_items = pair_map.get(_sel_pair_key) or entries
            judged = [e for e in _pair_items if _is_judged(e)]
            # en yeni girdinin etiketleri oturumu temsil eder (liste newest-first);
            # judge hiç yoksa en güncel oturumun etiketleri kullanılır (2026-12-20)
            _rep_entry = (judged or _pair_items)[0]
            a_label_a = _rep_entry.get("label_a") or "A"
            a_label_b = _rep_entry.get("label_b") or "B"
            a_ui = get_judge_ui_labels(a_lang)
            if judged:
                a_scores_a = [e["verdict"]["score_base"] for e in judged]
                a_scores_b = [e["verdict"]["score_gguf"] for e in judged]
                a_winners = [e["verdict"].get("winner") for e in judged]
                a_ci = bootstrap_diff_ci(a_scores_a, a_scores_b, seed=42)

                def _collect(side: str, key: str) -> list:
                    # hata satırlarının 0.0 latency/tok_per_sec değerlerini atla
                    vals = []
                    for e in judged:
                        v = (e.get(side) or {}).get(key)
                        if v:
                            vals.append(v)
                    return vals

                a_summary = AN.build_verdict_summary(
                    label_a=a_label_a, label_b=a_label_b,
                    scores_a=a_scores_a, scores_b=a_scores_b, winners=a_winners,
                    latency_a=_collect("out_a", "latency_sec"),
                    latency_b=_collect("out_b", "latency_sec"),
                    speed_a=_collect("out_a", "tok_per_sec"),
                    speed_b=_collect("out_b", "tok_per_sec"),
                    diff_ci=a_ci, judge_lang=a_lang)
                a_stats = a_summary.get("stats") or {}

                def _fv(x, spec=".1f"):
                    return format(x, spec) if x is not None else "—"

                with st.container(border=True):
                    # Birlesik karar karti (2026-12-19): baslik + banner + puan kutulari + tokmak/ozet + cubuklar
                    a_judge_model = next((e["verdict"].get("judge_model") for e in judged
                                          if e["verdict"].get("judge_model")), "")
                    a_body_lines = [
                        _ln for _ln, _lk in zip(a_summary.get("lines", []), a_summary.get("line_keys", []))
                        if _lk not in ("winner_b", "winner_a", "winner_tie", "score_line")
                    ]
                    # "Kaç soru gerekli?" tahmini (2026-12-20): anlamlılık YOKSA gözlenen
                    # fark/varyanstan gerekli örneklemi normal yaklaşımla söyle —
                    # "kanıtlanamadı" mesajına eyleme dönük bir hedef ekler.
                    if a_summary.get("significant") is False:
                        _pair_diffs = [float(_b) - float(_a)
                                       for _a, _b in zip(a_scores_a, a_scores_b)
                                       if _a is not None and _b is not None]
                        if len(_pair_diffs) > 1:
                            _md = sum(_pair_diffs) / len(_pair_diffs)
                            _sd = (sum((d - _md) ** 2 for d in _pair_diffs)
                                   / (len(_pair_diffs) - 1)) ** 0.5
                            if _sd > 0 and abs(_md) > 1e-9:
                                _n_req = math.ceil((1.96 * _sd / abs(_md)) ** 2)
                                if _n_req > len(_pair_diffs):
                                    if _n_req <= 500:
                                        a_body_lines.append(
                                            (f"📐 **Gerekli örneklem:** Gözlenen fark ({_md:+.1f}) ve yayılım (sd {_sd:.1f}) "
                                             f"bu kartın farkı 'kanıtlanabilir' demesi için yaklaşık **{_n_req} soru** gerektiriyor — "
                                             f"şu an {len(_pair_diffs)} soru var."
                                             if a_lang == "tr" else
                                             f"📐 **Required sample:** With the observed difference ({_md:+.1f}) and spread (sd {_sd:.1f}), "
                                             f"roughly **{_n_req} questions** are needed before this card can call the difference provable — "
                                             f"currently {len(_pair_diffs)}.")
                                        )
                                    else:
                                        a_body_lines.append(
                                            ("📐 **Gerekli örneklem:** Gözlenen fark çok küçük — anlamlı bir hüküm için "
                                             "yüzlerce soru gerekli.")
                                            if a_lang == "tr" else
                                            "📐 **Required sample:** The observed difference is very small — hundreds of "
                                            "questions would be needed for a significant verdict."
                                        )
                    a_pairs = []
                    if a_stats.get("mean_a") is not None or a_stats.get("mean_b") is not None:
                        a_pairs.append({"name": "Judge Score (/10)", "a": a_stats.get("mean_a"),
                                        "b": a_stats.get("mean_b"), "fmt": ".1f", "max": 10.0})
                    if a_stats.get("speed_a") is not None or a_stats.get("speed_b") is not None:
                        a_pairs.append({"name": "Speed (tok/s)", "a": a_stats.get("speed_a"),
                                        "b": a_stats.get("speed_b"), "fmt": ".1f"})
                    if a_stats.get("latency_a") is not None or a_stats.get("latency_b") is not None:
                        a_pairs.append({"name": "Latency (s)", "a": a_stats.get("latency_a"),
                                        "b": a_stats.get("latency_b"), "fmt": ".1f", "lower_better": True})
                    # Toplam judge token notu (tum judge'lanmis sorular)
                    a_tokens_note = ""
                    if a_ui.get("tokens"):
                        a_tok_p = sum(int(e["verdict"].get("judge_prompt_tokens") or 0) for e in judged)
                        a_tok_c = sum(int(e["verdict"].get("judge_completion_tokens") or 0) for e in judged)
                        a_tok_t = sum(int(e["verdict"].get("judge_total_tokens") or 0) for e in judged) or (a_tok_p + a_tok_c)
                        a_tokens_note = (f"🪙 {a_ui['tokens']} — {a_ui['prompt_tok']}: **{a_tok_p:,}** | "
                                         f"{a_ui['comp_tok']}: **{a_tok_c:,}** | {a_ui['total_tok']}: **{a_tok_t:,}**")
                    st.markdown(
                        AN.verdict_card_html(
                            title=a_card.get("title", ""), judge_model=a_judge_model,
                            heading=a_ui.get("eval_heading") or "Genel Değerlendirme",
                            body_markdown="\n".join(a_body_lines),
                            score_a=a_stats.get("mean_a"), score_b=a_stats.get("mean_b"),
                            score_label_a=a_ui.get("score_a", ""), score_label_b=a_ui.get("score_b", ""),
                            banner_markdown=AN.summary_banner_markdown(a_summary),
                            bars=(a_pairs, a_label_a, a_label_b),
                            tokens_note=a_tokens_note,
                            lang=a_lang),
                        unsafe_allow_html=True,
                    )
                    # Soru bazinda judge gerekceleri — tek kart ilkesi: detay kart icinde (2026-12-19)
                    rt_tpl = a_ui.get("reasons_title") or ""
                    if "{n}" in rt_tpl:
                        try:
                            rt_title = rt_tpl.format(n=len(judged))
                        except (KeyError, IndexError, ValueError):
                            rt_title = rt_tpl.replace("{n}", str(len(judged)))
                    else:
                        rt_title = rt_tpl or f"🔍 {len(judged)}"
                    with st.expander(rt_title):
                        # Toplu re-judge: judge'lanmış TÜM oturumlar tek tıkla yeniden
                        # değerlendirilir (MANUEL — asla otomatik değil; 2026-12-20).
                        # Eski verdict'ler oturum başına judge_history'ye arşivlenir.
                        if not busy:
                            with st.container(border=True):
                                st.markdown(f"**🔄 Re-judge — all {len(judged)} judged session(s)**")
                                _rp = _render_judge_source_picker("arena_rjall")
                                if st.button(
                                    f"⚖️ Judge ({len(judged)})",
                                    key="arena_rjall_go",
                                    type="primary",
                                    disabled=not _rp.get("ok"),
                                    help="Re-judges every judged session with the selected judge; previous verdicts are archived per session",
                                ):
                                    _judge_bulk_run(sorted(judged, key=_batch_order), _rp)
                            st.divider()
                        # Rapor akışı: eskiden yeniye (batch plan sırası: p1 → p2 → p3)
                        for _i, e_j in enumerate(sorted(judged, key=_batch_order)):
                            v_j = e_j.get("verdict") or {}
                            _sa_j = int(v_j.get("score_base") or 0)
                            _sb_j = int(v_j.get("score_gguf") or 0)
                            _pj_name = str(e_j.get("prompt_name") or "").strip()

                            # 1) Kategori adı + tam prompt + yan yana model cevapları
                            _hdr = f"**{_i + 1}. {_pj_name}**" if _pj_name else f"**{_i + 1}.**"
                            st.markdown(_hdr)
                            _render_io_block(e_j)

                            # 2) Skor + kazanan + judge gerekçesi (+ judge kim değerlendirdi)
                            st.markdown(
                                f"🅰️ **{_sa_j}/10** · 🅱️ **{_sb_j}/10** — "
                                + AN.winner_banner_markdown(
                                    v_j.get("winner"), label_a=e_j.get("label_a", ""),
                                    label_b=e_j.get("label_b", ""), ui_labels=a_ui)
                            )
                            _jk = str(v_j.get("judge_kind") or (
                                "local" if not re.search(r"(?i)gpt-|chatgpt-|o\d", str(v_j.get("judge_model") or ""))
                                else "cloud"))
                            st.caption(f"⚖️ Judge: {'💻' if _jk == 'local' else '☁️'} `{v_j.get('judge_model', '?')}`")
                            _r_j = v_j.get("reason", "")
                            if _r_j:
                                st.markdown(f'<div class="vcb-body">{AN.md_bullets_html(_r_j)}</div>',
                                            unsafe_allow_html=True)

                            # 3) Geçmiş judge sonuçları (re-judge eski kararı asla kaybetmez)
                            _hist_j = e_j.get("judge_history") or []
                            if isinstance(_hist_j, list) and _hist_j:
                                with st.expander(f"📜 Past judge results ({len(_hist_j)})", expanded=False):
                                    for _h in reversed(_hist_j):
                                        _h_kind = "💻" if str(_h.get("judge_kind") or "") == "local" else "☁️"
                                        st.markdown(
                                            f"{_h_kind} `{_h.get('judge_model', '?')}` — "
                                            f"🅰️ **{_h.get('score_base')}/10** · 🅱️ **{_h.get('score_gguf')}/10** — "
                                            + AN.winner_banner_markdown(
                                                _h.get("winner"), label_a=e_j.get("label_a", ""),
                                                label_b=e_j.get("label_b", ""), ui_labels=a_ui)
                                        )
                                        if _h.get("replaced_at"):
                                            st.caption(f"⏱ Replaced on: {_h.get('replaced_at')}")

                            if _i < len(judged) - 1:
                                st.divider()

                # P-D: mini-sözlük
                if a_gloss:
                    with st.expander(a_gloss.get("title", "ℹ️")):
                        for _gk, _gv in a_gloss.items():
                            if _gk != "title" and _gv:
                                st.markdown(_gv)

                # P-C: Markdown rapor disa aktarimi (oturum agregasi) — a_judge_model baslikta hesaplandi
                a_rows = []
                if a_stats.get("mean_a") is not None or a_stats.get("mean_b") is not None:
                    a_rows.append(("Judge Score (/10)", _fv(a_stats.get("mean_a")), _fv(a_stats.get("mean_b"))))
                if a_stats.get("speed_a") is not None or a_stats.get("speed_b") is not None:
                    a_rows.append(("Speed (tok/s)", _fv(a_stats.get("speed_a")), _fv(a_stats.get("speed_b"))))
                if a_stats.get("latency_a") is not None or a_stats.get("latency_b") is not None:
                    a_rows.append(("Latency (s)", _fv(a_stats.get("latency_a"), ".2f"),
                                   _fv(a_stats.get("latency_b"), ".2f")))
                a_md = AN.build_report_markdown(
                    title=f"Arena Session Aggregate ({len(judged)} judged / {len(entries)} total)",
                    label_a=a_label_a, label_b=a_label_b,
                    judge_model=a_judge_model, judge_lang=a_lang,
                    summary=a_summary, table_rows=a_rows)
                st.download_button("⬇️ Export Report (.md)", a_md,
                                   file_name="arena_session_verdict.md", mime="text/markdown",
                                   key="export_arena_session")
            else:
                # Judge'sız karşılaştırma kartı (2026-12-20): judge skoru şart değil —
                # Speed/Latency/Token çubukları ham model çıktılardan üretilir; skor,
                # kazanan ve gerekçeler manuel judge sonrası bu karta eklenir.
                def _uj_mean(side: str, key: str) -> float | None:
                    vals = [(e.get(side) or {}).get(key) for e in entries]
                    vals = [v for v in vals if v]
                    return sum(vals) / len(vals) if vals else None

                _uj_sp = (_uj_mean("out_a", "tok_per_sec"), _uj_mean("out_b", "tok_per_sec"))
                _uj_lt = (_uj_mean("out_a", "latency_sec"), _uj_mean("out_b", "latency_sec"))
                _uj_tk = (_uj_mean("out_a", "tokens"), _uj_mean("out_b", "tokens"))
                _uj_pairs = []
                if _uj_sp[0] is not None and _uj_sp[1] is not None:
                    _uj_pairs.append({"name": "Speed (tok/s)", "a": _uj_sp[0], "b": _uj_sp[1], "fmt": ".1f"})
                if _uj_lt[0] is not None and _uj_lt[1] is not None:
                    _uj_pairs.append({"name": "Latency (s)", "a": _uj_lt[0], "b": _uj_lt[1], "fmt": ".1f", "lower_better": True})
                if _uj_tk[0] is not None and _uj_tk[1] is not None:
                    _uj_pairs.append({"name": "Output Tokens (avg)", "a": _uj_tk[0], "b": _uj_tk[1], "fmt": ".0f"})

                _nj = a_card.get("no_judge", "")
                _uj_note = (
                    "Aşağıdaki **Speed / Latency / Token** çubukları ham model çıktılarından gelir — "
                    "judge skoru, kazanan ve gerekçeler manuel judge sonrası bu karta eklenir."
                    if a_lang == "tr" else
                    "The **Speed / Latency / Token** bars below come from raw model outputs — "
                    "judge scores, the winner and reasons are added to this card after a manual judge."
                )
                if _uj_pairs:
                    with st.container(border=True):
                        st.markdown(
                            AN.verdict_card_html(
                                title=a_card.get("title", ""), judge_model="",
                                heading=a_ui.get("eval_heading") or "Genel Değerlendirme",
                                body_markdown="\n".join(x for x in (_nj, _uj_note) if x),
                                score_a=None, score_b=None,
                                score_label_a=a_ui.get("score_a", ""),
                                score_label_b=a_ui.get("score_b", ""),
                                banner_markdown="",
                                bars=(_uj_pairs, a_label_a, a_label_b),
                                tokens_note="",
                                lang=a_lang),
                            unsafe_allow_html=True,
                        )
                elif _nj:
                    st.info(f"{_nj} ({len(entries)} session(s) in history)")

            # ⚖️ Manuel judge bölümü (2026-12-20): batch'te otomatik judge yok; judge'lanmamış
            # oturumlar BURADAN judge edilir — bulut (sidebar judge) veya lokal model,
            # ASLA otomatik başlamaz. Tekil butonlar kaldırıldı (2026-12-20): değerlendirme
            # yalnızca bulk panelden yapılır.
            pending = [e for e in entries if not (
                isinstance(e.get("verdict"), dict)
                and e["verdict"].get("score_base") is not None
                and e["verdict"].get("score_gguf") is not None
            )]
            if pending:
                with st.expander(f"⚖️ Judge pending — {len(pending)} session(s)"):
                    # Toplu judge: tüm bekleyenler tek tıkla (MANUEL — asla otomatik değil).
                    # Hatalı çıktılı oturumlar kapsam dışı: boş cevabı judge etmek anlamsız.
                    _bulk_targets = [
                        e for e in sorted(pending, key=_batch_order)
                        if not ((e.get("out_a") or {}).get("error") or (e.get("out_b") or {}).get("error"))
                    ]
                    if not busy:
                        with st.container(border=True):
                            st.markdown(f"**⚖️ Bulk judge — all {len(_bulk_targets)} pending session(s)**")
                            _bp = _render_judge_source_picker("arena_bulk")
                            if st.button(
                                f"⚖️ Judge ({len(_bulk_targets)})",
                                key="arena_bulk_go",
                                type="primary",
                                disabled=not _bp.get("ok") or not _bulk_targets,
                                help="Judges every pending session with the selected judge (cloud / local endpoint / local GGUF)",
                            ):
                                _judge_bulk_run(_bulk_targets, _bp)
                        st.divider()
                    for _i, e_p in enumerate(sorted(pending, key=_batch_order)):
                        _pn_name = str(e_p.get("prompt_name") or "").strip()
                        st.markdown(f"**{_i + 1}. {_pn_name}**" if _pn_name else f"**{_i + 1}.**")
                        _render_io_block(e_p)
                        if (e_p.get("out_a") or {}).get("error") or (e_p.get("out_b") or {}).get("error"):
                            st.caption("⚖️ Judge unavailable — one of the responses contains an error.")
                        if _i < len(pending) - 1:
                            st.divider()

            # 📜 Judge-run kayıtları (2026-12-20): her "Judge (N)” koşusu bir kayıt —
            # hangi judge, hangi oturumları, hangi skorlarla değerlendirdi.
            _jr_runs = _load_judge_runs()
            if _jr_runs:
                with st.expander(f"📜 Judge runs ({len(_jr_runs)})"):
                    for _rec in reversed(_jr_runs):
                        _r_kind = "💻" if str(_rec.get("judge_kind") or "") == "local" else "☁️"
                        _res = _rec.get("results") or []
                        _ra = [r.get("score_a") for r in _res if r.get("score_a") is not None]
                        _rb = [r.get("score_gguf") for r in _res if r.get("score_gguf") is not None]
                        _avg = (f" — avg A {sum(_ra) / len(_ra):.1f} · B {sum(_rb) / len(_rb):.1f}"
                                if _ra and _rb else "")
                        _n_tot = int(_rec.get("n_ok") or 0) + int(_rec.get("n_failed") or 0)
                        _fail = f" · {_rec.get('n_failed')} failed" if _rec.get("n_failed") else ""
                        st.markdown(
                            f"{_r_kind} `{_rec.get('judge_model', '?')}` — {_rec.get('finished_at', '')} "
                            f"— {_rec.get('n_ok', 0)}/{_n_tot} judged{_fail}{_avg}"
                        )
                        if _res:
                            with st.expander("🔍 Per-session", expanded=False):
                                for _r in _res:
                                    st.caption(
                                        f"`{_r.get('session_id', '')}` · {_r.get('prompt_name', '')} — "
                                        f"A {_r.get('score_a')}/10 · B {_r.get('score_gguf')}/10 · {_r.get('winner', '')}"
                                    )
                # Oturumlar kalsın ama defter sıfırlansın istenirse (2026-12-20):
                with st.popover("🧹 Clear judge-run ledger", width="content"):
                    st.warning("Deletes runs/judge_runs.jsonl — session files are NOT touched.")
                    if st.button("Confirm clear", key="arena_jr_clear_btn", type="primary", width="stretch"):
                        _jr_rm = _prune_judge_runs(None)
                        st.session_state["arena_flash_msg"] = (
                            f"Judge-run ledger cleared ({_jr_rm} record(s))."
                        )
                        st.rerun()


if __name__ == "__main__":
    main()
