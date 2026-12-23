# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
Versions are tagged `v<version>` and published automatically as GitHub Releases
(`.github/workflows/release.yml`) whenever `pyproject.toml` or this file changes
on `main`/`master`.

## [v0.3.4] - 2026-12-23

### Added

- feat(profiler,eval-lab): auto-discover HF repos for local GGUFs, fix Tier-2 A/B layout, and silence ScriptRunContext warnings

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

[v0.3.4]: https://github.com/ismailozbakir/llm-eval-lab/releases/tag/v0.3.4

[v0.3.2]: https://github.com/ismailozbakir/llm-eval-lab/releases/tag/v0.3.2

[v0.3.1]: https://github.com/ismailozbakir/llm-eval-lab/releases/tag/v0.3.1

[v0.3.0]: https://github.com/ismailozbakir/llm-eval-lab/releases/tag/v0.3.0

[v0.2.0]: https://github.com/ismailozbakir/llm-eval-lab/releases/tag/v0.2.0
