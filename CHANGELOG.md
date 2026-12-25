# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
Versions are tagged `v<version>` and published automatically as GitHub Releases
(`.github/workflows/release.yml`) whenever `pyproject.toml` or this file changes
on `main`/`master`.

## [v0.5.1] - 2026-12-25

### Added

- feat(ui,filter): always display discovered chat model count in model_selector even when zero models are filtered
- feat(ui,profiler,runner): unify canonical model_selector, enrich all local models from HF Hub, and fix Windows Polars crash

## [v0.5.0] - 2026-12-24

### Added

- **One canonical `model_selector()` for the entire app — the Arena's private local-judge selector is gone** — `app.model_selector(label, key_prefix, gguf_files, default_idx=0)` is now the ONE model widget of the codebase, embedded UNCHANGED by Model A / Model B in both pages AND by every judge picker (the unified Tier-2 panel in Eval Lab, the Arena judge): the original three-option source radio (`Hugging Face ID / Path` | `OpenAI-Compatible API` | `Local GGUF (models/)`), the 💬 chat-only toggle, the shared `[HF Cache]` / `[Local models/]` matching selectbox, HF Hub search/download and the pill badges everywhere. The widget is backed by three new `app.py` helpers — `_cached_discover_local_models()` (a 10-minute `st.cache_data` memo of the on-disk scan), `collect_local_matches(query, chat_only=...)` (the `[HF Cache]` / `[Local models/]` match + badge resolution) and `render_local_matches_select(...)` (the selectbox + stale-value guard + badge row) — all returning the one spec grammar every consumer already routes on (`{"type": "hf" | "gguf" | "hf_gguf" | "api", "value", "base_url", "api_key", "label"}`). `pages/1_Arena.py` sheds NINE private duplicates of that machinery (`_load_local_judge_catalog`, `_params_from_name`, `_gguf_param_count_cached`, `_local_judge_options`, `_format_judge_option`, `_local_probe_error_text`, `_local_probe_active`, `_start_local_models_probe`, `_probe_local_models_with_feedback` — ~900 lines) and imports the canonical widget instead, so an "OpenAI-Compatible API" pick now behaves IDENTICALLY in the Arena and in Eval Lab (same routing, same local-bridge credential resolution, same badges) instead of through a second, drifting implementation.

- **Every local model reaches the Hugging Face Hub — `normalize_local_model_query()` is the ONE normalization point for every local identifier shape** — Tier-1 evidence discovery used to be GGUF-ONLY (a `.gguf` suffix test), so anything else profiled blind on its own name. The new pure helper turns ALL of those shapes into the same ordered Hub candidates: local GGUF files and paths, local HF paths, HF-cache directories (`.../models--org--repo/snapshots/<rev>` → `org/repo`) and OpenAI-compatible bridge ids. It peels the display noise first — the `[HF Cache]` / `[Ollama]` source tag, the trailing `(2 parts)` / `(40.23 GB)` labels and the source tag `model_selector` appends to a local label (`(Ollama)` / `(LM Studio)` / `(Unsloth)` / `(Unsloth / vLLM)` / `(Custom URL)`) — splits the Ollama / registry COLON TAG (a contentless `:latest` is dropped, a meaningful `:8b` yields BOTH `qwen3-8b` and `qwen3`), peels the quantization / packaging suffixes (`-Q8_0`, `-GGUF`, `-UD-Q5_K_XL`, `-BF16`, `-00001-of-00002`, `.safetensors`) through the SAME vocabulary the GGUF ladder already used, and reduces a local path to its file-name stem. Junk is junk: packaging-only tokens (`".gguf"` → `gguf`), display residue (`"()"`), pure-digit strings and `snapshots/<40-hex>` revision hashes yield NO candidate at all, so they spend ZERO Hub round-trips, and a Windows drive letter (`C:\models\…`) is never mistaken for a `C:` + tag pair.

- **Local OpenAI-compatible bridges (Ollama / LM Studio / Unsloth / vLLM / Custom URL) become Tier-1 enrichment targets — `qwen3:8b` no longer renders "General Chat — Confidence 0% / Evidence sources: 1"** — `resolve_hf_repo_for_gguf()` now resolves ANY local model through one ladder: the GGUF header's `general.repo_url` first (authoritative, zero network), then a DIRECT `GET /api/models/<org>/<repo>` for the first `org/repo` candidate (one exact call — a namespaced bridge id such as `SparkLLM/Spark-X2.6-4B:latest` resolves with no fuzzy search), then the scored Hub search over the remaining stems, asked in DOWNLOADS order (`sort=downloads&direction=-1`) for bridge/path targets that carry no exact-file signal while the GGUF ladder keeps its historical request contract. `profile_model(..., allow_network=True)` opens that discovery leg to EVERY non-repo-id target instead of `.gguf` names only, and `pages/2_Eval_Lab.py::_is_local_source_spec()` classifies the local sources for `_profile_spec` — `type == "gguf"`, an `hf` spec whose value is a local path / cache pick / registry-tagged id, and an `api` spec on `is_local_bridge_url()` — so all of them profile with Hub enrichment plus the session's HF token, while the `.cache/model_profiles.json` fast path (`_cached_hub_enriched_profile`) keeps the Hub to ONE round-trip per session per model instead of one per Streamlit rerun. CLOUD endpoints stay untouched: `api.openai.com`, `api.anthropic.com` and any third-party host are not local bridges and keep the offline-safe default, so no cloud model name is ever fed into a Hub search and no credential-less call is made to a paid API.

- **`core/runner.py` grows the local-source discovery and a local runner judge client** — `_scan_local_model_sources()` walks the on-disk model sources in priority order (HF Hub cache → project `models/` → LM Studio → Ollama blobs) and `_group_gguf_entries()` collapses split shards into ONE entry carrying a `(N parts)` display name and the TOTAL size, which is what feeds the `[HF Cache] org/repo / <base>.gguf (2 parts) (40.23 GB)` labels the profiler now normalizes away. On the API side, `is_local_bridge_url()` / `resolve_bridge_api_key()` are the single local-vs-cloud classification boundary (Ollama `:11434`, LM Studio `:1234`, Unsloth/vLLM `:8888`/`:8000`, loopback and `.local` Custom URLs) with `LOCAL_API_KEY_PLACEHOLDER = "not-needed"` so a keyless local bridge never trips the OpenAI SDK's empty-credential error, and `LocalRunnerJudgeClient` (plus its chat shim) lets a local GGUF / HF model serve as the Tier-2 judge through the BUILT-IN runners instead of an external server.

- **Split-GGUF display labels and upstream `base_model` cards (introduced in v0.4.5, now exercised by the unified local-source path)** — `strip_gguf_display_labels()` keeps multi-part ids (`…-00001-of-00002.gguf (2 parts)`) on their canonical shard file name for every cache key and path lookup, and `merge_base_model_evidence()` follows a quantization repo's `base_model` pointer (a `base_model:[quantized:]org/name` tag or `card_data.base_model`) to the UPSTREAM card whose metadata + `README.md` are merged into the evidence — so a local quant of `unsloth/Qwen4-35B-A3B-GGUF` scores the real `Qwen/Qwen4-35B-A3B` capabilities instead of the repo's llama.cpp usage notes, with the provenance recorded as `profile['base_model']` and the cache key staying the local identifier.

### Fixed

- **Windows `access violation`: Polars is out of the Tier-1 scoring core** — `_match_scores()` ran Polars' Rust `with_columns` kernels (a long-format keyword frame LEFT JOINed against the evidence frame, then `str.count_matches(literal=True)`) INSIDE Streamlit's script-worker thread on Python 3.12 / Windows and died with `Windows fatal exception: access violation`, taking the Eval-Lab page down mid-render. The scoring core is pure Python now — `str.count` non-overlapping literal counting, bit-identical to the old Polars computation (fuzz-verified against it, and covered by `test_match_scores_values_match_the_old_polars_computation`) — so `profile_model()` never touches native Polars C/Rust code on the page's startup path or on ANY thread, and `test_match_scores_never_imports_polars` guards the regression.

- **A colon-tagged bridge id was handed to the Hub raw and 404'd** — `is_hf_repo_id()` only looks for a `/`, so a namespaced Ollama id (`SparkLLM/Spark-X2.6-4B:latest`) classified as a Hub repo id: `profile_model` treated it as repo-native, skipped discovery entirely and asked huggingface.co for a repository that does not exist under that name, leaving the card blind exactly like the un-enriched case. Both `profile_model()` and `resolve_hf_repo_for_gguf()` now guard the passthrough with a colon check, so tagged ids always enter the discovery leg where the tag is stripped first.

### Changed

- **Tests** — the fully offline suite stands at **1074 passing tests** (1 skipped on Windows: the inverse-platform branch of the DLL-path guard). This cycle adds **+62** of them, all hermetic (the module's single network primitive `_hf_api_json` and the two un-memoized fetch legs are monkeypatched everywhere — no socket is ever opened and the real multi-GB quants under `models/` are never read): `tests/test_model_profiler.py` grows from 123 to **159**, pinning `normalize_local_model_query` across all local source shapes (Ollama `:latest` / `:8b`, LM Studio, Unsloth / vLLM, Custom URL, GGUF files and paths, HF-cache directories), the direct-lookup and downloads-sorted search legs, the zero-round-trip junk contract, the colon-tag target and the end-to-end `base_model` enrichment; `tests/test_eval_lab_ui.py` grows from 100 to **126**, covering `_is_local_source_spec` for every local bridge AND every cloud endpoint, the `allow_network=True` wiring per source, and one end-to-end case per bridge that drives `_profile_spec` → `profile_model` → the fake Hub → the upstream card and asserts a non-zero specialty `Confidence` plus the `.cache/model_profiles.json` fast path on rerun.

## [v0.4.5] - 2026-12-24

### Added

- feat(profiler): strip split-GGUF part labels and enrich quantization repos from upstream HF base_model card

### Fixed

- fix(profiler): retry fetch_hf_metadata on transient ConnectionResetError 10054 and avoid caching transient failures

## [v0.4.4] - 2026-12-24

### Changed

- perf(pages,filter): defer page-level heavy imports in Arena/Eval Lab and key model_filter cache by path

### Fixed

- fix(profiler): retry fetch_hf_metadata on transient ConnectionResetError 10054 and avoid caching transient failures

## [v0.4.3] - 2026-12-24

### Changed

- **Page-level lazy imports: a cold import of either page drops from ~2.1–3.3 s to ~1.3–1.5 s, and `openai`/`polars`/`pandas` no longer touch `sys.modules`** — `pages/1_Arena.py` and `pages/2_Eval_Lab.py` still loaded the OpenAI SDK at module top (and, through `core.eval_judge` / `core.eval_report` / `core.eval_runs` / `core.eval_runner` / `core.suites`, `polars` + `pandas` + `rouge_score`), even though the first paint never touches a judge client or an eval module — cold-start passes 1–2 had kept `app` and `core.runner`/`core.hardware` torch-free, but every fresh page navigation re-paid the whole heavy tail. Both pages now keep the deferred names as module-level `None` placeholders — Arena: `OpenAI` (one call site, `_judge_entry`'s cloud branch); Eval Lab: `OpenAI`, `ej`, `erep`, `erun`, `cs`, `NOT_JUDGED_REASON`, `GenerationConfig`, `build_model_meta`, `run_evaluation` — resolved through clobber-safe helpers (`_use_openai()`, `_use_ej()`, `_use_erep()`, `_use_erun()`, `_use_cs()`, `_use_eval_runner()`) that import on FIRST use, return a monkeypatched (non-`None`) global as-is instead of overwriting it (the exact contract `core.judge._use_openai()` and `core.runner._use_*()` already pin), and are invoked at the top of the sixteen Eval-Lab functions that consume them. The placeholders keep every name a `setattr(raising=True)`-patchable module attribute, and the resolver block sits AFTER the first-paint `_SIDEBAR_NAV_CSS` injection so `tests/test_first_paint_css.py`'s "injection precedes the first `def`" ordering survives; the static source guards are untouched too (`test_phase3_hardening.py`'s verbatim `if kind == ej.JUDGE_SOURCE_LOCAL:` slice and the `_attach_script_run_ctx(th)` → `th.start()` site counts). Measured in fresh `uv run python` subprocesses (3 runs each): Arena 3048/2614/2137 ms → 1505/1486/1469 ms, Eval Lab 2658/3187/3300 ms → 1383/1334/1445 ms, with the `sys.modules` leak list shrinking from `openai, rouge_score` (Arena) and `openai, pandas, polars, rouge_score` (Eval Lab) to `rouge_score` alone — which still rides in via `core.judge` → `core.metrics`'s top-level `from rouge_score import rouge_scorer`, a CORE-module deferral deliberately left as the next pass rather than smuggled into a page-level change. `torch`/`transformers` stay off both paths (passes 1–2's guards).

- **`core/model_filter.py`'s `_FILTER_CONFIG_CACHE` becomes path-aware — an alternate `config_path` no longer clobbers the default catalog's memo entry** — the cache used to be a single `{"stamp", "data"}` slot keyed by the file's float `st_mtime`, so loading ANY alternate rules file (tests, per-deployment overrides) evicted the default `assets/chat_model_filter.json` entry and every subsequent default load re-read (and re-warned) from disk — alternating two paths thrashed the memo forever, each miss paying a full parse + `_sanitize` (and, for missing/corrupt files, a deep-copied emergency fallback + warning). It is now a dict keyed by `(os.fspath(resolved_path), st_mtime_ns)` through a new `_filter_cache_key()` helper: `resolve()` collapses `..` segments and symlinks onto one canonical entry, the nanosecond mtime key invalidates a changed file without float-rounding surprises, and a missing/unstat-able file memoizes under `mtime=None` so the fallback path stays memoized too (convention #10). Each path keeps ONE live generation — a re-read after an mtime bump deletes the stale same-path sibling instead of leaving it for eviction to reclaim — and the memo stays bounded (`_FILTER_CONFIG_CACHE_MAX = 8`, FIFO) against pathological churn. `load_filter_config(path=FILTER_FILE)`'s signature, its same-object identity semantics on hits, and all warning/fallback behavior are unchanged.

- **Tests** — the fully offline suite stands at **977 passing tests** (1 skipped on Windows: the inverse-platform branch of the DLL-path guard), up from 972. `tests/test_lazy_startup.py` gains two fresh-subprocess page guards: `test_page_cold_import_does_not_eagerly_import_heavy_ml_libraries` (parametrized over both pages — imports the page file through `importlib.util.spec_from_file_location` in a clean interpreter and asserts `torch`/`transformers`/`openai` never enter `sys.modules`, with `HF_HUB_DISABLE_TELEMETRY`/`TRANSFORMERS_OFFLINE` set so no probe can phone home) and `test_pages_keep_lazy_placeholders_and_clobber_safe_resolvers` (every deferred name exists and starts `None`; a patched `OpenAI` sentinel is returned by `_use_openai()` WITHOUT the SDK loading). `tests/test_model_filter.py` gains `test_load_filter_config_caches_custom_and_default_paths_independently`: a custom `version: 99` config and the default catalog coexist under their `(path, mtime_ns)` keys, both reload as object-identity memo hits, and an mtime bump on the custom file invalidates ONLY that entry. Targeted run: `tests/test_lazy_startup.py + tests/test_model_filter.py + tests/test_eval_lab_ui.py` → 223 passed; full `uv run pytest -q` → 977 passed, 1 skipped.

### Fixed

- **The new path-aware memo could still evict the LIVE default entry under full-suite cache pressure** — verification caught it on the first full-module run: earlier tests legitimately churn `_FILTER_CONFIG_CACHE` (tmp-path rule files, missing/corrupt assets, and the stale generation left behind by `test_load_filter_config_memoizes_until_mtime_changes`'s mtime bump), and once the 8-slot cap filled, the FIFO insert that memoized the custom config popped the OLDEST entry — which was the default catalog's — so the final `load_filter_config() is default_cfg` identity assert saw a re-read object. The per-path stale-generation cleanup above is the fix (the entry count now tracks DISTINCT paths rather than reloads, so a stale mtime sibling can never age into evicting a useful one); the test additionally clears the module-global memo at start so its identity assertions are hermetic regardless of what earlier tests left behind.

## [v0.4.2] - 2026-12-23

### Changed

- **macOS hardware probes drop to the libc/Mach layer — a warm-cache hit now spawns ZERO subprocesses on every platform** — `core/hardware.py` gains a dedicated macOS probe section replacing the three process spawns a warm `detect_hardware()` used to pay on Darwin (`sysctl -n hw.memsize` ×2 + `top -l 2 -n 0`) with pure-libc ladders, each keeping the old subprocess call as a LAST-RESORT fallback so a host whose libc layer is dark degrades to pre-v0.4.2 behavior instead of breaking. Total RAM: `os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")` → `ctypes` `sysctlbyname("hw.memsize")` — read into a `uint64` with an 8-byte size, because a signed-32-bit read caps at the classic `2147483648` — → `sysctl` subprocess. Free RAM: Mach `host_statistics64(HOST_VM_INFO64)` → `os.sysconf("SC_AVPHYS_PAGES")` → `vm_stat`. CPU%: Mach `host_statistics(HOST_CPU_LOAD_INFO)` ticks two-shotted ~80 ms apart (the same discipline as the Windows sampler) → `top`. The `_VMStatistics64` ctypes struct mirrors XNU's `osfmk/mach/vm_statistics.h` field for field — verified at 160 bytes / 40 `natural_t`, exactly the kernel's `HOST_VM_INFO64_COUNT` — and sums the SAME free + speculative + inactive pages the `vm_stat` parser does, so the fast path and the fallback can never disagree. LibSystem loads lazily with explicit 64-bit Mach prototypes and caches a failed load (a `False` sentinel), so Windows/Linux hosts — and mocked-Darwin tests running on them — never retry the `dlopen` per call. Real-macOS bonus: the warm hit also sheds `top -l 2`'s ~1 s sample interval, keeping the `ELAPSED_MS < 250` warm-cache budget comfortable.

- **Tests** — the fully offline suite stands at **972 passing tests** (1 skipped on Windows: the inverse-platform branch of the DLL-path guard). `tests/test_hardware.py` gains three mocked-Darwin tests pinning the new contract on ANY host, Windows CI included: `test_warm_cache_hit_on_mocked_darwin_sysconf_spawns_zero_subprocesses` answers `os.sysconf` from a fake 16 GiB table and tripwires all four subprocess entry points on the warm hit (statics round-trip from the snapshot, live free RAM re-measured, CPU% clamped); `test_warm_cache_hit_on_mocked_darwin_sysctlbyname_spawns_zero_subprocesses` forces the sysconf leg dark (`ValueError` — what CPython raises for names missing from `sysconf_names`) so total/free RAM must resolve through the `sysctlbyname`/Mach seams (32.0 / 6.0 exact); and `test_darwin_ram_ladder_falls_back_to_subprocesses_when_libc_goes_dark` pins that the legacy `sysctl` + `vm_stat` subprocesses still parse correctly when EVERY libc seam is dark. `tests/test_lazy_startup.py`'s `_PROBE_WARM_SCRIPT` is audited and documented in place: `LIVE_RAM_REFRESHED` is now deterministic across all three OSes because the seeded `""` answer for `sysctl` no longer feeds the macOS RAM path, and `SUBPROC_CALLS: 0` holds on the probe's OWN OS instead of only on Windows.

### Fixed

- **macos-latest CI: both warm-cache tripwires failed with THREE recorded subprocess spawns** — `test_warm_cache_hit_skips_subprocesses_but_refreshes_live_stats` (`tests/test_hardware.py:475`) and `test_warm_hardware_cache_skips_every_subprocess_and_still_refreshes_live_stats` (`tests/test_lazy_startup.py:302`) caught macOS paying `sysctl -n hw.memsize` TWICE per warm hit — once in the cache-validation RAM self-check (`_validated_cache_entry`) and once in the live refresh (`_assemble_profile`) — plus `top -l 2 -n 0` once for CPU%, where the Windows (`GlobalMemoryStatusEx` / `GetSystemTimes`) and Linux (`/proc/*`) warm paths spawn none. `vm_stat` was a latent fourth spawn, masked only because the first `sysctl` boom aborted the darwin block before it could run — fixing the total RAM alone would have left one spawn standing. With the ladders above, both tripwires pass on a mocked Darwin AND on the real thing, and `python -W error::SyntaxWarning` / the full 972-test suite confirm no Windows or Linux regression.

- **`SyntaxWarning: invalid escape sequence '\s'` in `tests/test_eval_lab_ui.py:2729`** — the `_LEADING_EMOJI_RE` pattern's second string literal mixed `\uXXXX` character escapes with a bare `\s`, which Python 3.12+ flags at compile time (and `uv run python -W error::SyntaxWarning -m py_compile tests/test_eval_lab_ui.py` now refuses outright). The literal is a raw string — `r"\u2600-\u27bf\u2b00-\u2bff\ufe0f]+\s*"` — so `re` interprets the `\uXXXX` escapes itself and the compiled pattern is byte-for-byte the one that shipped in v0.4.1 (verified against nine sample labels: leading emoji runs, VS16 toggles, whitespace-only and plain-text inputs); a repo-wide compile scan of `core/`, `tests/` and `app.py` shows no other invalid escapes remain.

## [v0.4.1] - 2026-12-23

### Added

- **Persistent static-hardware cache (`.cache/hardware_profile.json`)** — `core/hardware.py` splits `detect_hardware()` into an expensive `_probe_static()` (every subprocess-bound probe) and a cheap `_assemble_profile()` (three primitives), and snapshots the STATIC half of the profile — GPU model + VRAM totals, RAM total/type, CPU model/cores, disk bus + friendly name, network label/sublabel/tooltip, `tier` and the three token budgets — to a JSON document keyed by `<hostname>|<workspace disk mount>`, so one file serves several machines and volumes without anyone ever reading a stranger's snapshot. Writes are ATOMIC (mkstemp in the same directory + `os.replace`) under `_CACHE_LOCK`, `HARDWARE_CACHE_SCHEMA` versions the entry shape, and a missing / corrupt / foreign-schema / partial entry degrades to a full re-probe instead of guessing. The live half (`ram_free_gb`, `disk_free_gb`, `disk_total_gb`, `cpu_usage_pct`) is NEVER read back from the file, so a cache hit can only make startup faster — it can never serve stale utilization: every warm call re-measures it through `GlobalMemoryStatusEx`, `shutil.disk_usage` and a sleep-free `GetSystemTimes` delta, and two subprocess-free self-checks (RAM total, core count) reject a snapshot that no longer describes the machine. New public surface — `hardware_cache_key()`, `load_hardware_cache()`, `save_hardware_cache()`, `get_cached_hardware_entry()`, `set_cached_hardware_entry()`, `invalidate_hardware_cache()`, `refresh_hardware_cache()` — plus keyword-only `use_cache` / `cache_file` on `detect_hardware()`; the positional API and every `HardwareProfile` field are unchanged, and the tier/token budgets are re-derived from the cached `vram_total_gb` through the pre-existing thresholds so a cached and a freshly probed profile can never disagree.

- **`nvidia-smi`-first GPU detection** — `_query_nvidia_smi_gpu()` runs `nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader,nounits` (~0.1 s, fields filtered server-side rather than by a full table dump, `shutil.which` pre-check, 1.5 s timeout so a wedged driver falls through instead of stalling boot, `stderr=DEVNULL`) and parses MiB → GiB defensively so a driver answering `[Not Supported]` / `N/A` degrades ONE column instead of discarding the probe. `import torch` — ~2.4 s, the single largest line item in a cold `detect_hardware()` — is demoted to a FALLBACK reached only when nvidia-smi is absent or fails, through the same function-local `import` that still resolves `torch` from `sys.modules`, so `patch("torch.cuda.…")` doubles and `patch.dict(sys.modules, …)` stubs keep working exactly as they did when the import sat at module top.

- **Windows DLL-path hardening for late `import torch`** — `_ensure_torch_dll_path()` locates `site-packages/torch/lib` with `importlib.util.find_spec("torch")` (which never executes `torch/__init__.py` and never populates `sys.modules`, so the lazy-import contract survives) and registers it with `os.add_dll_directory` BEFORE the import, keeping the returned cookie alive in `_TORCH_DLL_DIRS` because garbage-collecting one would REMOVE the directory from the search path again. It no-ops off Windows, when torch is already imported or stubbed by a test double, when the package is missing, and when the loader refuses — a broken or partially installed CUDA wheel must never crash hardware detection. `_detect_gpu()` correspondingly catches `(ImportError, OSError)` (a missing/mismatched CUDA library surfaces as `FileNotFoundError`, NOT an `ImportError`, so a naive `except ImportError` never saw it) and degrades to `"CPU Only (No CUDA / MPS GPU)"`; `core.runner._use_torch()` calls the same helper, imported locally from `core.hardware` so there is one implementation and no import cycle.

- **Sleep-free CPU sampling on the boot path** — `_read_system_times()` and `_fast_cpu_usage_pct()` measure the same CPU ratio over the window that ALREADY elapsed since the previous `GetSystemTimes` snapshot, baselined at import by `_seed_cpu_baseline()` (one ~1 µs call), so a warm `detect_hardware()` gets a real utilization figure in microseconds instead of the two-shot sampler's deliberate 80 ms. `_live_cpu_pct()` chains sampler → last reading (`_LAST_CPU_PCT`) → two-shot, so the 80 ms is paid at most once per process and the well-tested `_detect_cpu_usage_pct()` — and every test that pins it — is untouched; a window shorter than `_CPU_MIN_SAMPLE_WINDOW_S` declines rather than returning noise, `psutil.cpu_percent(interval=None)`-style.

### Changed

- **Warm `detect_hardware()` 3.72 s → 1.9–4.5 ms; cold 6.56 s → 3.92 s, paid ONCE per machine/workspace** — the headline win for a fresh Streamlit server start, where `app.get_hardware_profile()` used to re-probe the whole host on every restart. Beyond the cache and the nvidia-smi fast path, two boot-path costs were removed on their own merits: `_hostname()` memoizes the host half of the cache key from `COMPUTERNAME` / `os.uname().nodename` after measuring `platform.node()`'s FIRST call in a process at ~45 ms on Windows — by itself more than the entire warm cache read — and `_probe_static()` / `_assemble_profile()` guarantee the cached and freshly probed paths assemble a profile through one code path.

- **The cold Windows probe folds two WMI queries into one PowerShell invocation** — `_probe_windows_static()` returns RAM (`SMBIOSMemoryType`) and disk (`Get-Partition → Get-Disk → Get-PhysicalDisk`) from a single script, because PowerShell startup (~0.6 s) and WMI initialization (~0.8 s) were being paid twice; it runs only on a COLD cache, earns a generous 6.0 s timeout for that, and falls back per-field to the standalone detectors so a partial answer still saves a spawn. The NVMe/SATA/USB classification ladder moved verbatim into `_classify_disk()` (with the Gen5 model keywords hoisted to `_NVME_GEN5_KEYWORDS`) so the combined probe and `_detect_disk_info()` classify a disk through one source of truth.

- **Tests** — the fully offline suite stands at **969 passing tests** (1 skipped on Windows: the inverse-platform branch of the DLL-path guard). `tests/test_hardware.py` gains ~600 lines pinning both new contracts offline — the nvidia-smi ladder with `torch` deleted from `sys.modules` (including the exact `--query-gpu` / `--format` flags, `N/A`-field degradation, a `meta_path` finder raising `FileNotFoundError`, and a halted `sys.modules["torch"] = None` import), the cache round-trip through `load_`/`save_`/`set_`/`get_`/`invalidate_`, a warm hit with ALL FOUR subprocess entry points tripwired while live RAM/disk/CPU are still asserted fresh, live fields proven absent from the snapshot, a 1 s-simulated probe versus a <250 ms warm hit, and corrupt/partial/stale-RAM/foreign-schema/unwritable-store rejection; `tests/test_lazy_startup.py` adds three fresh-subprocess probes (nvidia-smi-without-torch, warm-cache-zero-subprocesses-still-refreshing-live-stats with an `ELAPSED_MS < 250` budget, and `find_spec` not executing torch) that stub `check_output`/`which` so they stay deterministic with and without an NVIDIA driver; `tests/test_cross_platform_telemetry.py` gains `_fake_torch_module()` and `test_simulated_platform_probes_never_import_real_torch` (see Fixed).

### Fixed

- **Simulated Linux/macOS telemetry tests crashed on the first `import torch`** — `tests/test_cross_platform_telemetry.py`'s platform simulators patch `platform.system` to `"Linux"`/`"Darwin"` and then `patch("torch.cuda.is_available", …)`, which triggers a REAL torch import; but `torch._load_global_deps()` early-returns **only** when `platform.system() == "Windows"`, so under the patch torch walks its POSIX branch and asks for `libtorch_global_deps.so` — a filename that does not exist on Windows, where the wheel ships `torch_global_deps.dll` — and `ctypes.CDLL` raises `FileNotFoundError: Could not find module … (or one of its dependencies)`. That is an `OSError`, not an `ImportError`, so torch's own loader fallback did not catch it either. The bug had been latent all along and was masked purely by accident: the session-scoped `real_hw` fixture imported torch early, while `platform.system` was still the real `"Windows"`, so the later `patch("torch.cuda.…")` hit a warm `sys.modules` — and making `detect_hardware()` skip torch (the nvidia-smi fast path) removed that accidental shield. Both simulators now inject a hermetic `types.SimpleNamespace` via `patch.dict(sys.modules, {"torch": fake})`, which also drops a ~2.4 s real import per simulated test; the contract is pinned by `test_simulated_platform_probes_never_import_real_torch`.

- **The hardware banner's storage card no longer reads "Workspace (C:)"** — the standalone `_detect_disk_info()` PowerShell probe exceeded its own 2.5 s timeout on an NVMe host (the `Get-PnpDeviceProperty` link-speed lookup is what pushes it over) and silently fell through to the generic `Workspace (<mount>)` fallback, so the storage card had been reporting neither a bus generation nor a drive model however long the probe had been running. The combined cold-cache probe answers well inside its budget and the card now reports `NVMe Gen5 / Crucial T710`, with the `CT…T710SSD8` → `Crucial T710` friendly-name mapping and the Gen5 keyword ladder unchanged.

## [v0.4.0] - 2026-12-23

### Added

- **30-sample network sparkline on the hardware banner's net card** — the Wi-Fi card gains a dual-line throughput sparkline (download ↓ / upload ↑) at ZERO extra HTTP cost: two zero-filled 15-slot FIFO ring buffers (`rxHist`/`txHist`, shift-on-overflow — 30 samples of capacity, ~60 s at the banner's existing 2 s cadence) fed by the SAME `/metrics` poll that was already running, with `net_in` → rx and `net_out` → tx. Both series auto-scale to a SHARED rolling peak (peak 0 → flat baseline through the same code path) with a compact "30s peak: …" readout as a header row ABOVE the SVG — replacing the old floating chip that sat on the upper peaks — and the 150×40 viewBox carries a baseline rule + headroom padding so a peak never touches the top edge. The layout pays for itself: `#net-card`'s flex gap tightens 10px → 8px to fit the spark row, and the banner iframe grows to 165px (from 160px) so a wrapped 2-line caption and the new row never clip against `body overflow:hidden`. The ring-buffer contract (capacity, zero-fill, FIFO shift, the piggybacked `ringPush`/`renderSpark` calls, peak scaling) is pinned by `test_render_hardware_banner_sparkline_uses_a_30_sample_ring_buffer`.
- **Live Monitor toggle persists across restarts** — `core/telemetry.py` gains `load_live_monitor_pref()` / `save_live_monitor_pref()` over `.cache/ui_prefs.json` under the project root: a missing store or corrupt JSON degrades to the historical default (monitor **ON**) instead of breaking the banner; writes are ATOMIC (mkstemp in the same directory + `os.replace`), create the directory on demand, and preserve foreign keys so future UI prefs can share the one object. The store path resolves at CALL time (module constant `_UI_PREFS_FILE`), so tests redirect it via monkeypatch. Wiring: `init_session_state()` seeds `show_hw_monitor` from disk and `render_sidebar()` persists every toggle change — seven dedicated tests cover the default, corrupt-store resilience, the false→true roundtrip, dir creation, foreign-key preservation and the wiring itself.

### Changed

- **Cold `import app` cut by 91% — 14.6 s → 1.24 s** — a two-pass lazy-import refactor moved every heavy ML library off the startup path: pass 1 deferred `torch` (~2.4 s), `transformers` (~4.9 s, plus another ~4.8 s spent resolving the `Auto*`/`Stopping*` classes inside `core.runner`'s import frame) and `huggingface_hub` out of `core/runner.py` + `core/hardware.py`; pass 2 did the same for `openai` (~1.8 s) out of `core/judge.py` + `core/runner.py` and for `pandas`+`polars` (~1.2 s combined) out of `core/data_engine.py`. The test-patching contract is preserved by design: the heavy names STAY module attributes (`None` until first use — `torch`, `transformers`, `Auto*`, `Stopping*`, `OpenAI`, `HfApi`, `hf_hub_url`), so `monkeypatch.setattr(runner, "torch", stub)`-style patching (the `stub_ml_dependencies` fixture, the `_patch_module_openai`/`_patch_judge_openai` helpers, `setattr(runner, "HfApi", fake)`) keeps working; the resolvers (`_use_torch` / `_use_transformers` / `_use_hf_classes` / `_use_hf_hub` / `_use_openai`) import on demand, NEVER clobber an already-patched global, cache on the module global, and pick up `sys.modules` stubs at resolve time. `_CancelStoppingCriteria` became a first-use factory (`_cancel_stopping_criteria_cls()`) because its `transformers.StoppingCriteria` base can no longer exist at import time; `data_engine`'s 15 pd/pl-referencing functions were AST-audited down to the **7** with real runtime refs, which got function-local imports (the other 8 touch the names only inside PEP 563 lazy annotations). `core.hardware._detect_gpu`, `core.model_profiler._match_scores` and Eval Lab's three dataframe render helpers follow the same function-local pattern. Measured: `import app` 14.57/13.80/14.62 s → 1.26/1.59/1.24 s, and fresh-process page loads land at Arena 2.6 s / Eval Lab 4.0 s. What remains on page startup is deliberate — the pages' own top-level `openai` import and the pandas/polars inside `core.eval_judge`/`eval_runs`/`suites`/`eval_report` (`eval_runs`' module-level schemas intentionally stay put) — a future-pass candidate that `tests/test_lazy_startup.py` keeps from silently regressing.
- **First paint no longer rescans `models/` or waits on GitHub** — two startup blockers moved off the render path: local GGUF discovery now runs through `_cached_discover_gguf`, an `@st.cache_data(ttl=15, show_spinner=False)` wrapper, so widget reruns stop re-globbing `models/` (the 15 s TTL keeps freshly downloaded files appearing promptly), and the per-session silent llama.cpp update check runs in a BACKGROUND daemon thread (`_start_runtime_update_check`, `_attach_script_run_ctx(th)` right before `start()`) instead of inline — the GitHub Releases probe used to block `render_sidebar()`'s first paint for up to its full 30 s urlopen timeout whenever the API was slow or unreachable. The worker writes ONLY into its plain state dict (same STRICT RULE as the API-probe worker: never `st.session_state`, never a single `st.*` call), and a pickup block in `render_sidebar()` — on the script thread, on the next rerun — applies the outcome behind a stale-platform guard mirroring the API-probe finalize (a result for a platform the user has since switched away from is discarded). The 🔔 update banner can therefore appear one rerun after first paint (acceptable for a passive notification); the explicit "Install / Check" button still probes synchronously with its own spinner.
- **Tests** — the fully offline suite stands at **945 passing tests**: `tests/test_lazy_startup.py` adds five cold-start guards (subprocess-isolated `sys.modules` probes assert `import app` and `core.hardware`/`core.runner` never eagerly pull `torch`/`transformers`/`openai`/`pandas`/`polars`/`huggingface_hub`, plus patchable-attribute contracts for `core.runner`/`core.judge` — including a resolver clobber-safety check against a patched sentinel); `tests/test_cross_platform_telemetry.py` gains ~750 lines pinning the new telemetry surface (GetIfTable2 row parsing/flags/oper-status/buffer-free/fallback ladder, wrap-aware AND width-aware deltas, the CORS+PNA grants, Live Monitor persistence, the sparkline ring-buffer contract); `tests/test_phase3_hardening.py` flips the v0.2.0-era "no CORS header" assertion to the 2026-12-23 grant contract (see Fixed); and two static guards were re-aligned — the daemon-thread ScriptRunContext guard's expected `app.py` sites went 1 → 2 (the background update-check worker is the second attach site) and the banner iframe height guard now matches the 165px sparkline budget.

### Fixed

- **Hardware banner no longer freezes at "0 B/s" in Chromium/Edge** — `st.iframe` renders the banner into a SANDBOXED srcdoc iframe whose origin is `"null"` (fully sandboxed) or the Streamlit page's `http://localhost:8501` — NEVER the telemetry server's `http://127.0.0.1:<ephemeral-port>` — so every `/metrics` fetch is CROSS-ORIGIN, and the loopback target additionally trips Chromium's **Private Network Access** check (a preflight OPTIONS carrying `Access-Control-Request-Private-Network: true`). Chromium/Edge discard any response lacking the grant, `fetch()` rejects, the banner's `catch()` swallowed it silently, and the net card froze at "0 B/s" even though `collect_live_metrics()` reported live rates in bare Python — the old "same-origin iframe, no CORS needed" assumption (Phase-3, 2026-12-22) was simply wrong for `st.iframe`, and its hardening test asserted the wrongness. The telemetry server now emits CORS + PNA grants (`_CORS_PNA_HEADERS`, `_Handler._send_cors_and_pna_headers`) on BOTH the OPTIONS preflight (→ 204) and every GET (404s included), pinned by the dedicated `test_telemetry_server_*` suite and the flipped Phase-3 test.
- **Network rates escape 32-bit counter wrap via native 64-bit `GetIfTable2`** — v0.3.8's wrap-aware `_net_delta_bytes` computed the true distance THROUGH legacy `GetIfTable` v1 `DWORD` counter wraps (they roll over every 4 GiB transferred — the observed wrapped remainder of 21,032,459 on a Wi-Fi 7 card had swallowed eight full laps of history); this release removes the dependence at its source on v2-capable Windows: a ctypes `MIB_IF_ROW2` walk (`_net_rows_windows_if_table2`) reads the **64-bit** `InOctets`/`OutOctets` (ULONG64 — cannot wrap). Counter WIDTH is now carried per sample and in the five-tuple `_PREV_NET`, so a 64-bit → 32-bit fallback re-baselines instead of differencing across widths (the width-aware `_net_delta_bytes(prev, cur, bits)` remains for the legacy path). The v2 path also declares explicit ctypes signatures, frees the OS-allocated `FreeMibTable` buffer, normalizes `IF_OPER_STATUS` + row flags (dormant/disconnected adapters are never selected), and degrades to legacy v1 on any error — with the wrap cost of that fallback documented at the call site.

## [v0.3.8] - 2026-12-23

### Changed

- perf(profiler): cache resolved GGUF Hugging Face repo IDs and fetched READMEs in memory

### Fixed

- fix(ui,profiler,telemetry): enforce wide layout, enrich Tier-1 GGUF profiles from HF Hub, and fix 32-bit network wraparound

## [v0.3.7] - 2026-12-23

### Added

- feat(eval-lab,runner): add merged Tier-2 HF dataset recommendations and cache endpoint parameter capabilities

### Changed

- perf(profiler): cache resolved GGUF Hugging Face repo IDs and fetched READMEs in memory

## [v0.3.6] - 2026-12-23

### Added

- feat(eval-lab,runner): add merged Tier-2 HF dataset recommendations and cache endpoint parameter capabilities

### Changed

- ci(release): update existing GitHub Releases on CHANGELOG edits and enrich v0.3.4 release notes

### Fixed

- fix(profiler,ui): retry Hugging Face API/README fetches on ConnectionResetError 10054 and silence Pylance fallback warnings

## [v0.3.5] - 2026-12-23

### Changed

- ci(release): update existing GitHub Releases on CHANGELOG edits and enrich v0.3.4 release notes

### Fixed

- fix(profiler,ui): retry Hugging Face API/README fetches on ConnectionResetError 10054 and silence Pylance fallback warnings

## [v0.3.4] - 2026-12-23

### Added

- **Automatic Hugging Face repo discovery for local GGUF files** — a locally downloaded quant (`models/KTS-Bilge-9B-Sohbet-Q8_0.gguf`) used to be blind to the Hub: with no `org/` prefix the whole README/tags/languages half of the evidence stayed unreachable even though its official repo (`AlperKTS/KTS-Bilge-9B-Sohbet-GGUF`) ships a rich model card. New `resolve_hf_repo_for_gguf` recovers it in three steps: an `org/repo` id passes straight through (idempotent); the GGUF header's `general.repo_url` / `general.url` is read FIRST (authoritative, zero network); failing that a Hub API search runs on the quant-stripped stem(s) from `gguf_search_stems` (`<stem>-GGUF`, then `<stem>` — every trailing quantization token peeled, model identity kept), scored so the repo that actually SHIPS the file wins and substring coincidences are rejected. Offline-safe by contract: a dead Hub, a timeout, an HTTP error or "no match" all return `None` and never raise.
- **Chunked interleaved GGUF header probe — 144K+ token arrays in under 100 ms** — `_gguf_header_string_meta` walks the GGUF v2/v3 KV block header-only (the multi-GB tensor data is seek-skipped, so probing a 9.6 GB quant stays a header read) with a chunked, INTERLEAVED walker: ~512 KiB bulk reads, string-array entries parsed across chunk boundaries — a flat length-prefix-plus-payload layout defeats the naive "read all prefixes, then seek past the total" walk (the 2026-12-23 smoke check caught exactly that on the 144k-token Qwen3 vocab) — and any buffered-but-unconsumed bytes are seeked back so the file position stays exact. A vocab + merge table costs a handful of reads (~70 ms end-to-end on a real quant).
- **Tier-1 + Tier-2 model-card ingestion from the discovered repo** — an `allow_network=True` profile of a local GGUF now ingests the very same README / tags / languages a profile of its Hub repo would, and the Eval Lab Tier-2 judge prompt gets the REAL `README.md` of the discovered repo (`_tier2_hub_repo_for`) instead of only the synthetic Tier-1 card — while the profile cache KEY always stays the canonical local GGUF file name (`_canonical_model_key`), so a result never migrates out of its column.

### Changed

- **Daemon worker threads carry the ScriptRunContext** — `_attach_script_run_ctx` (defined once in `app.py`, imported by both pages) attaches the script thread's live context to each background worker right before `start()`, silencing the `missing ScriptRunContext!` console noise Streamlit's framework internals log on bare worker threads. Wired into all FOUR workers: `_start_api_probe` (app.py), `_judge_bulk_run` + `_start_local_models_probe` (pages/1_Arena.py) and `_start_tier2_job` (pages/2_Eval_Lab.py). Attach-only by design — the strict rule stands: workers write exclusively to plain state dicts and on-disk caches, never `st.session_state`, never a `st.*` call.
- **Release automation refreshes published releases** — `.github/workflows/release.yml` no longer no-ops when the tag already exists on origin: it extracts the `## [v<VERSION>]` CHANGELOG.md section (leftover placeholder lines stripped) and runs `gh release edit "$TAG" --notes-file` so a post-tag changelog refinement (like this one) automatically updates the live GitHub Release page; brand-new tags still publish via `gh release create` with the curated section prepended to GitHub's auto-generated notes.
- **Tests** — the fully offline suite stands at **848 passing tests**: `tests/test_model_profiler.py` gains the discovery suite (stem peeling, the chunked header-probe walk, the Hub hit-scoring ladder, offline degradation) and `tests/test_eval_lab_ui.py` covers the Hub-README upgrade, the Tier-2 A/B layout, the canonical cache keys, the notes rendering and the ScriptRunContext attach contract.

### Fixed

- **Eval Lab Tier-2 A/B layout** — the unified Tier-2 control panel now sits BETWEEN the Tier-1 Model A/B cards (+ merged dataset recommendations) and a dedicated 2-column RESULT ROW of cached Tier-2 expanders: results only ever render BELOW the panel that produces them (the expanders used to sit INSIDE the Tier-1 columns, above the "Analyze" button — upside down), and while the poller blocks they stay off-screen instead of wiping the model cards off the screen. Local GGUF cache keys stay aligned through `_canonical_model_key` (file name for GGUFs, untouched for HF ids) whichever card text the judge saw, so Model B's analysis renders in its own column on rerun. Worker failure/skip notes in `eval2_tier2_notes` are no longer written-but-never-read: `_render_tier2_notes` surfaces one localized ⚠️ warning per note below the panel (consumed on render). Narrow two-column A/B metric text wrapping (`Instruction Following` / `Confidence` overlap) is fixed.

## [v0.3.2] - 2026-12-23

- Maintenance release — no notable changes since v0.3.1.

## [v0.3.1] - 2026-12-22

### Fixed
- Align canonical `.gguf` cache keys across `_profile_target`, `_tier2_targets`, and `_tier2_worker` so local GGUF Model B Tier-2 analyses render properly inside their A/B column (`pages/2_Eval_Lab.py`).
- Render `eval2_tier2_notes` warnings visibly below the Tier-2 panel and fix horizontal metric text overlap (`Instruction Following` / `Confidence`) in narrow two-column A/B layouts.

## [v0.3.0] - 2026-12-22

### Added

- **Unified single-button sequential A/B Tier-2 analysis** — the per-card Tier-2 buttons are replaced by ONE panel (ONE shared judge picker + ONE trigger) driving a single sequential daemon worker: Model A is analyzed first, then Model B; every completed model is cached immediately (`.cache/model_profiles.json`); while the job runs the panel becomes the live poller with a convention-#1 progress bar, ⏹️ cancel (finished models are kept, the rest are skipped) and a wall-clock watchdog. In A/B mode each column keeps its own cached Tier-2 expander with per-model "Target model:" attribution.

### Changed

- **Model attribution across the Eval Lab profiler** — `single` mode names the profiled model with a `Model: <label>` caption under the Tier-1 heading; `ab` mode renders both profiles side by side in per-model columns plus ONE merged dataset-recommendation list separating datasets recommended by **both** models vs. **either** model only; an `ab` run whose second model does not resolve degrades to a single attributed card instead of an empty half-column.
- **Tests** — `tests/test_eval_lab_v2_ui.py` renamed to **`tests/test_eval_lab_ui.py`** (every repo reference updated); the fully offline suite stands at **798 passing tests**.

### Fixed

- **Single-mode profiler card crash** — a leftover per-slot tuple tag from the unified-panel refactor raised `ValueError: too many values to unpack` on the attributed single-card render path; the card (stats, recommendations, unified Tier-2 panel, cached Tier-2 analysis) renders again.

## [v0.2.0] - 2026-12-22

### Added

- **Eval Lab v2** — automated evaluation laboratory with **single** & **A/B** benchmark modes: unified suites (closed/open QA + constraint stress), immutable `runs/eval/run_*` storage, NLP metrics (ROUGE-1/L, rule checks), LLM-as-a-Judge verdicts (pairwise + pointwise), verdict summary cards, a run-results browser and the cross-run personal leaderboard.
- **Polars Model-Aware Profiler** — Tier-1 offline model taxonomy + Tier-2 model-card analysis (HF metadata, GGUF signals, README evidence) on the Polars data engine, with an atomic, thread-safe profile cache (`.cache/model_profiles.json`) and **TDK-compliant natural Turkish** model-card analysis (English alongside).
- **Unsloth Studio & Anthropic Claude integration** — Unsloth family endpoint auto-discovery with `UNSLOTH_API_KEY`/`UNSLOTH_TOKEN` resolution, and Anthropic as a first-class cloud provider (dedicated key field, externalized Claude catalog, `api.anthropic.com/v1` OpenAI-compatible inference & judging) under strict per-family credential isolation.
- **3-source chat-only model filter** — unified modality guard (HF Hub API · local GGUF scan · static rule set `assets/chat_model_filter.json`) hiding non-chat models (embeddings, rerankers, audio, vision, reward) across Arena, Eval Lab and the judge pickers, with keep-by-default hot-reloaded rules and a "show hidden" toggle.
- **Cancellable probes & bulk judge** — model-list probes run in watchdogged worker threads with a cancel button and localized timeout copy; judging supports bulk multi-item runs with per-item stop gates and progress callbacks.
- **Dynamic version resolution & release automation** — `core/version.py` is the single source of truth (`importlib.metadata` + fallback): it powers the sidebar `v<version>` caption and every outbound `User-Agent` header, and `.github/workflows/release.yml` publishes tagged GitHub Releases from `pyproject.toml` + this changelog.

### Changed

- **Data engine** — Polars-first rewrite of run storage and report joins (strict ID joins, defensive artifact reads, legacy v1 column aliasing).
- **Cross-platform installer** — llama.cpp installer with CUDA/Metal/CPU asset selection, SHA-256 verification and a runtime-update banner; outbound requests now carry the dynamically resolved `llm-eval-lab/<version>` User-Agent.
- **Docs & hygiene** — README/ROADMAP refreshed; the standalone `verify_setup.py` sanity checker was retired (its checks live in the pytest suite).
- **Tests** — the offline suite grew to **788 passing tests** (cross-platform CI on windows / ubuntu / macos).

### Fixed

- **Cross-audit hardening (VRAM · cancellation · file locks)**:
  - explicit VRAM release + `free_vram()` on every run path (API, GGUF, HF, judge),
  - one shared stop signal across orchestrator, batch loops and the judge phase,
  - Windows lock-safe run deletion: retry with exponential backoff, `failures_out` reporting and sweep continuation past stubborn runs,
  - atomic `.env` and profile-cache writes (temp file + `os.replace` — never half-written, no temp litter on failure),
  - registry handles closed on every path (`winreg` try/finally) and locale-independent UTF-8 `read_text` across `core/hardware.py`,
  - Markdown table cells escaped (`md_escape_cell`, idempotent) so a `|` in run data can never corrupt exports,
  - `hf_token` forwarded into the transformers eval path (gated/private repos download),
  - telemetry server binds directly on port 0 (no TOCTOU rebind race), degrades to an empty URL on `OSError`, and serves **no CORS header**,
  - cloud-judge credentials pre-validated with localized TR/EN errors before any SDK client is constructed; malformed judge catalogs degrade gracefully (sanitized, never a crash).

[v0.5.1]: https://github.com/ismailozbakir/llm-eval-lab/releases/tag/v0.5.1

[v0.5.0]: https://github.com/ismailozbakir/llm-eval-lab/releases/tag/v0.5.0

[v0.4.5]: https://github.com/ismailozbakir/llm-eval-lab/releases/tag/v0.4.5

[v0.4.4]: https://github.com/ismailozbakir/llm-eval-lab/releases/tag/v0.4.4

[v0.4.3]: https://github.com/ismailozbakir/llm-eval-lab/releases/tag/v0.4.3

[v0.4.2]: https://github.com/ismailozbakir/llm-eval-lab/releases/tag/v0.4.2

[v0.4.1]: https://github.com/ismailozbakir/llm-eval-lab/releases/tag/v0.4.1

[v0.4.0]: https://github.com/ismailozbakir/llm-eval-lab/releases/tag/v0.4.0

[v0.3.8]: https://github.com/ismailozbakir/llm-eval-lab/releases/tag/v0.3.8

[v0.3.7]: https://github.com/ismailozbakir/llm-eval-lab/releases/tag/v0.3.7

[v0.3.6]: https://github.com/ismailozbakir/llm-eval-lab/releases/tag/v0.3.6

[v0.3.5]: https://github.com/ismailozbakir/llm-eval-lab/releases/tag/v0.3.5

[v0.3.4]: https://github.com/ismailozbakir/llm-eval-lab/releases/tag/v0.3.4

[v0.3.2]: https://github.com/ismailozbakir/llm-eval-lab/releases/tag/v0.3.2

[v0.3.1]: https://github.com/ismailozbakir/llm-eval-lab/releases/tag/v0.3.1

[v0.3.0]: https://github.com/ismailozbakir/llm-eval-lab/releases/tag/v0.3.0

[v0.2.0]: https://github.com/ismailozbakir/llm-eval-lab/releases/tag/v0.2.0
