# 🧪 LLM Eval Lab

**Local LLM A/B Arena & Evaluation Studio** — benchmark GGUF, Hugging Face, and OpenAI-compatible API models side by side on your own hardware, with blind LLM-as-a-Judge scoring, deterministic rule checks, and ROUGE metrics.

**Stack:** Python 3.12 · [uv](https://docs.astral.sh/uv/) · Streamlit · Polars / Pandas · llama.cpp · Hugging Face `transformers` · OpenAI-compatible APIs (Ollama, LM Studio, Unsloth/vLLM, OpenAI Cloud, Anthropic Claude)

---

## ✨ Features

### ⚔️ Side-by-Side A/B Arena
- Compare any two models — Base HF vs fine-tuned GGUF, or Q6_K vs Q4_K_M — on the same prompt
- Sequential, VRAM-safe execution (zero contention on single-GPU laptops) · instant stop · orphan-server sweep
- Blind, position-swapped LLM-as-a-Judge verdicts · Re-Judge · live percentage bars · latency / tokens / tok-s stats

### 📊 Automated Eval Lab
- Built-in suites: **Dolly Validation**, **Constraint Stress**, **Hallucination Resistance** · upload custom `.jsonl` / `.csv` datasets
- Deterministic rule validators + ROUGE-1 / ROUGE-L · optional judge scoring · immutable saved runs

### 🧭 LLM-as-a-Judge
- **Anthropic (Claude) support** — Claude models run as Model A/B via the official OpenAI-compatible endpoint (`https://api.anthropic.com/v1`) and can also act as **judge** (Arena + Eval Lab pickers) and **Tier-2 model-card analyzer**; credentials are strictly isolated (`ANTHROPIC_API_KEY` is never sent to OpenAI, `OPENAI_API_KEY` never to Anthropic)
- Curated judge catalog lives **outside code** in `assets/judge_data.json` (mtime-hot-reloaded — edits apply without a restart)
- Smart weighted recommender: reasoning tier × cost profile × optimization priority
- Deprecation routing grounded in official OpenAI docs · dynamic 404 fallback chain · trending model presets
- 24h catalog freshness check against the official `models.md` + pricing cache — surfaced candidates are **suggestions only**, never auto-applied

### 🖥️ Hardware & Runtime
- Cross-platform `llama.cpp` installer (OS/CUDA/Metal assets, SHA-256 verification, update banner with Snooze)
- Multi-source model discovery: HF cache → `models/` → LM Studio → Ollama search · split-GGUF merging · single-file GGUF downloads
- Live telemetry strip (GPU / RAM / CPU / Storage / Network) · hardware-adaptive generation parameters

---

### 🏆 Verdict Cards & Comparison Insights

- **Verdict card** — a plain-language summary of any judged comparison: win counts, mean scores, the 95% paired-bootstrap confidence interval ("is the gap real or chance?") and a one-glance decision (quality-first vs speed-first pick).
- **A-vs-B comparison bars** — judge score, rule compliance, ROUGE-1, tokens/s and latency side by side.
- **Mini-glossary** — every metric explained in one short line, right where you need it.
- **One-click Markdown export** — share the full verdict (card + results table) as a single `.md` file.
- **Language follows the judge** — cards, glossary and exports render in the language (TR/EN) chosen for the judge run; all wording is curated in `assets/judge_data.json`.

---

## 📸 Screenshots

> 🚧 **Placeholder stage** — captures are pending fresh, clean benchmark/arena runs. Each block lists the
> expected file name, its caption and how to capture it; the ready image line sits in the comment above.
> Drop the PNG into `assets/readme/`, then swap the block for the image line.

<!-- ![Side-by-side A/B Arena](assets/readme/arena_comparison.png) -->
> 📸 **PLACEHOLDER — `arena_comparison.png`** — _Side-by-side A/B Arena: two local models answering the same prompt in real time._
> _Capture: Arena page → "⚔️ New Comparison" view with both outputs generated._

<!-- ![Judge verdict card](assets/readme/arena_judge_verdict.png) -->
> 📸 **PLACEHOLDER — `arena_judge_verdict.png`** — _Per-prompt judge verdict: blind, position-swapped LLM-as-a-Judge score with its reason._
> _Capture: any judged Arena entry card (⚖️ verdict block)._

<!-- ![Arena session verdict card](assets/readme/arena_session_verdict.png) -->
> 📸 **PLACEHOLDER — `arena_session_verdict.png`** — _Arena session verdict card: aggregate wins, mean scores, confidence interval and the plain-language decision, with comparison bars._
> _Capture: Arena → "📂 Arena History & Results" view (≥1 judged session) → 🏆 card above the entry card._

<!-- ![Eval Lab run report verdict card](assets/readme/eval_run_verdict.png) -->
> 📸 **PLACEHOLDER — `eval_run_verdict.png`** — _Eval Lab run report: verdict card on top of the full benchmark summary (score, rule pass, ROUGE, speed and latency bars)._
> _Capture: Eval Lab → "📊 Evaluation Run Results" view with a judged run selected._

<!-- ![Mini-glossary expander](assets/readme/glossary_expander.png) -->
> 📸 **PLACEHOLDER — `glossary_expander.png`** — _Mini-glossary: every metric explained in one plain-language line._
> _Capture: the "ℹ️ What do these numbers mean?" expander, expanded (EN judge language shown; TR version equally available)._

<!-- ![Markdown export button](assets/readme/export_report.png) -->
> 📸 **PLACEHOLDER — `export_report.png`** — _One-click Markdown export: verdict card + results table, ready to share._
> _Capture: the "⬇️ Export Report (.md)" button area (ideally with the exported file open next to it)._

<!-- ![Judge catalog and language](assets/readme/judge_recommender.png) -->
> 📸 **PLACEHOLDER — `judge_recommender.png`** — _LLM-as-a-Judge setup: curated judge catalog, cost profile and the TR/EN report-language switch._
> _Capture: the judge model selector / smart recommender panel._

---

## 🚀 Quickstart

**Prerequisites:** [uv](https://docs.astral.sh/uv/) · Python 3.12 · an NVIDIA driver supporting **CUDA 13.4+** on Windows/Linux (see [Notes](#-notes))

```powershell
cd llm-eval-lab
uv sync                          # deterministic install from uv.lock
uv run streamlit run app.py      # launch the studio
```

Optional secrets in `.env` (gitignored):

```dotenv
OPENAI_API_KEY=sk-...        # LLM-as-a-Judge scoring + OpenAI Cloud endpoints
ANTHROPIC_API_KEY=sk-ant-... # Anthropic (Claude) models as A/B + Claude judge (strictly isolated from the OpenAI key)
HF_TOKEN=hf_...              # gated/private Hugging Face models, higher Hub download limits
```

Environment sanity check (interpreter, packages, binary SHA-256 map, writability):

```powershell
uv run python verify_setup.py
```

---

## 🧪 Tests

**One command runs the entire suite** — 705 tests covering the core engine, the runner streaming/retry ladder, metrics, suites, installer, telemetry, the judge-catalog freshness mechanism, and the Anthropic (Claude) integration. Tests never require internet access (network paths are injected in tests):

```powershell
uv run pytest
```

The converted script suites keep standalone entry points (they delegate to `pytest.main`):

```powershell
uv run python tests/test_core_real.py       # 73 passed
uv run python tests/test_runner_stream.py   # 8 passed (mock OpenAI-compatible SSE server)
```

**CI:** GitHub Actions runs `uv run pytest -v -s` cross-platform — windows / ubuntu / macos (`.github/workflows/tests.yml`).

---

## 🎨 Themes

Six CSS themes ship in `assets/`:

| Theme | File |
|---|---|
| Blue Sky & Amber — **default (wired)** | `style_state_blue_sky_amber.css` |
| Midnight Cyan & Steel | `style_midnight_cyan_steel.css` |
| Emerald Matrix | `style_emerald_matrix.css` |
| Deep Obsidian Violet | `style_deep_obsidian_violet.css` |
| Crimson Rose & Graphite | `style_crimson_rose_graphite.css` |
| Warm Charcoal & Amber | `style_warm_charcoal_amber.css` |

A theme switcher is on the roadmap — for now only the default theme is wired in `app.py`.

---

## 📁 Project Layout

```text
app.py                  # Streamlit entry: telemetry strip, model_selector, sidebar, judge recommender
pages/1_Arena.py        # Side-by-side A/B arena
pages/2_Eval_Lab.py     # Batch benchmark runner — Eval Lab (live since the Step-7 cutover; `_v2` dev suffix dropped)
pages/_archive/         # retired v1 page backup — local-only (gitignored), not part of the running app
core/                   # judge · runner · data_engine · metrics · suites · installer · hardware · telemetry · analysis
assets/                 # judge_data.json (curated catalog) · anthropic_models.json (Claude fallback catalog) · pricing_seed.json · themes · gavel icon · readme/ (screenshots)
tests/                  # pytest suite — single command (see above)
models/ · tools/        # local GGUFs · llama.cpp binaries   (gitignored)
runs/ · .cache/         # saved arena/eval runs · runtime caches (gitignored)
```

Architecture, conventions, the development roadmap, and the applied patch history are maintained in **local-only planning documents** (gitignored — not published to GitHub).

---

## 📝 Notes

- **NVIDIA driver (cu134 builds):** the locked `torch` build for Windows/Linux comes from the PyTorch `cu134` index and requires a driver supporting **CUDA 13.4+**. If you are downloading this project on a machine with an older driver, update it first before using local GPU paths.
- **`torchvision` is intentionally NOT a dependency:** this project is text-only (no vision models in the engine yet). Keeping `[tool.uv.sources]` torch-only is correct — adding torchvision would only download an extra package.
- **Official-data grounding:** model facts (deprecations, pricing, catalog freshness) are fetched from official `developers.openai.com` docs; curated judgment fields (tier/cost/ranks) live in `assets/judge_data.json` and are maintained by hand — never auto-fabricated.
