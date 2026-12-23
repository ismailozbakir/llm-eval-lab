# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
Versions are tagged `v<version>` and published automatically as GitHub Releases
(`.github/workflows/release.yml`) whenever `pyproject.toml` or this file changes
on `main`/`master`.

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

[v0.3.8]: https://github.com/ismailozbakir/llm-eval-lab/releases/tag/v0.3.8

[v0.3.7]: https://github.com/ismailozbakir/llm-eval-lab/releases/tag/v0.3.7

[v0.3.6]: https://github.com/ismailozbakir/llm-eval-lab/releases/tag/v0.3.6

[v0.3.5]: https://github.com/ismailozbakir/llm-eval-lab/releases/tag/v0.3.5

[v0.3.4]: https://github.com/ismailozbakir/llm-eval-lab/releases/tag/v0.3.4

[v0.3.2]: https://github.com/ismailozbakir/llm-eval-lab/releases/tag/v0.3.2

[v0.3.1]: https://github.com/ismailozbakir/llm-eval-lab/releases/tag/v0.3.1

[v0.3.0]: https://github.com/ismailozbakir/llm-eval-lab/releases/tag/v0.3.0

[v0.2.0]: https://github.com/ismailozbakir/llm-eval-lab/releases/tag/v0.2.0
