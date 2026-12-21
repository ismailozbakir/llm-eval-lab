<div align="center">

# 🧪 LLM Eval Lab

**A local-first A/B arena & automated evaluation studio for LLMs.**
Battle any two models on your own hardware — with blind LLM-as-a-Judge verdicts, statistical confidence intervals, and deterministic rule checks. No cloud required.

[![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Polars](https://img.shields.io/badge/Polars-CD6600?logo=polars&logoColor=white)](https://pola.rs/)
[![Tests](https://img.shields.io/badge/Tests-714%20passed-brightgreen?logo=pytest&logoColor=white)](#-testing--ci)
[![Platform](https://img.shields.io/badge/Platform-Windows%20%7C%20macOS%20%7C%20Linux-lightgrey)](#-installation--quick-start)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

</div>

---

**LLM Eval Lab** is a Streamlit-based studio for benchmarking local and cloud LLMs side by side. Run GGUF, Hugging Face, Ollama, LM Studio, Unsloth, OpenAI, and Anthropic Claude models through a blind A/B arena and an automated evaluation lab — then get statistically grounded verdicts, not vibes. Everything runs on your own machine; cloud APIs are strictly opt-in and credentials never leak between providers.

---

## 📸 Visual Showcase

### 🏠 Home & Hardware Telemetry

![LLM Eval Lab home dashboard with live hardware telemetry strip](assets/readme/01_home_overview.png)

*The home dashboard: a live telemetry strip (GPU / RAM / CPU / storage / network), multi-source model discovery, and engine controls — visible before a single token is generated.*

### ⚔️ Side-by-Side A/B Arena Setup

![Side-by-side A/B Arena model setup with two models selected](assets/readme/02_arena_model_setup.png)

*Arena setup: pick Model A and Model B from any mix of local GGUF, Hugging Face, Ollama, LM Studio, Unsloth, or cloud endpoints — the chat-only filter keeps embeddings, rerankers, and TTS models out of the list.*

### 🏆 Statistical Verdict & Bootstrap CI Card

![Arena verdict card with win counts, mean scores, and 95% paired-bootstrap confidence interval](assets/readme/03_verdict_card.png)

*The verdict card: win counts, mean judge scores, a 95% paired-bootstrap confidence interval, and a plain-language answer to the only question that matters — “is the gap real or chance?”*

### 📊 Eval Lab Model-Aware Profiler

![Eval Lab model-aware profiler showing Tier-1 taxonomy analysis](assets/readme/04_eval_lab_profiler.png)

*The Eval Lab profiler: Polars-powered Tier-1 taxonomy analysis of the selected model (architecture, quantization, context window, capabilities) with an optional Tier-2 LLM model-card deep dive.*

---

## ✨ Key Features

### ⚔️ Side-by-Side A/B Arena

- **Blind pairwise comparison** — put any two models against the same prompt: base HF vs fine-tuned GGUF, Q6_K vs Q4_K_M, local vs cloud, or even two cloud giants.
- **Position-swapped LLM-as-a-Judge** — every prompt is judged twice with the A/B order flipped, cancelling position bias. Cloud judges (OpenAI, Anthropic Claude) and local judges (any OpenAI-compatible endpoint) are both supported, with live percentage bars and Re-Judge on demand.
- **Head-to-head statistics** — per-prompt judge scores with written reasoning, win/loss record, and latency / tokens / tokens-per-second for every answer.
- **95% paired bootstrap confidence intervals** — the verdict card quantifies the score gap (B − A) with a paired bootstrap CI, so a two-prompt fluke never masquerades as a real win.

### 📊 Eval Lab — Automated Evaluation & Stress Lab

- **Two execution modes** — `single` (single-model audit: deterministic rule checks, ROUGE/EM scoring, pointwise judging) and `ab` (head-to-head benchmark of a model pair in one run).
- **Model-aware profiling** — Polars-powered **Tier-1** taxonomy profiling (architecture, quantization, context window, capability keywords — offline and zero-cost) plus an optional **Tier-2** LLM model-card analysis for deep context.
- **Pre-run suite preview** — build and inspect the exact prompt set *before* spending any GPU time; the preview invalidates automatically when the config changes.
- **Deterministic programmatic rule checks** — format, keyword, and structure validators that need no judge at all, combined with ROUGE-1 / ROUGE-L reference scoring.
- **Built-in & custom suites** — stratified Dolly validation, strict formatting & negative-constraint stress, and hallucination-resistance / false-premise correction tests out of the box; Hugging Face datasets (GSM8K, MMLU, HumanEval, MBPP …) and custom `.jsonl` / `.csv` uploads on top.
- **Cross-run Personal Leaderboard** — every saved run feeds a ranked, one-row-per-model leaderboard, so your quantization and fine-tuning choices compound into a permanent track record. Runs are immutable once saved.

### 🌐 Broad Local & Cloud Ecosystem

- **Local GGUF** — `llama.cpp` with a cross-platform auto-installer and **runtime updater**: latest-release detection, SHA-256 verification, and a snoozable update banner.
- **Hugging Face Transformers** — run local weights directly; gated/private models via `HF_TOKEN`.
- **Unsloth Studio** — automatic server discovery across the official `127.0.0.1:8888–8908` port range, with `.env` key support (`UNSLOTH_API_KEY` / `UNSLOTH_TOKEN`) or keyless access.
- **Ollama & LM Studio** — OpenAI-compatible local endpoints, keyless by default, with automatic server start hints.
- **OpenAI & Anthropic Claude** — cloud models as competitors *and* judges, with **strictly isolated credentials**: `OPENAI_API_KEY` is never sent to Anthropic, and `ANTHROPIC_API_KEY` is never sent to OpenAI or any local endpoint.

### 💬 Smart Chat-Only Model Filter

- A **3-source modality guard** driven entirely by [`assets/chat_model_filter.json`](assets/chat_model_filter.json) — rules live outside the code and hot-reload without a restart:
  1. OpenAI-compatible `/v1/models` ids,
  2. Hugging Face repos (`config.json` architectures, `model_type`, `pipeline_tag` — offline from the local cache),
  3. local GGUF files (filename + GGUF header `general.architecture`).
- Hides embedding, reranker, speech/ASR/TTS, image/video diffusion, vision-only, OCR, and reward models — while **preserving multimodal chat VLMs** (Qwen-VL, LLaVA, Gemma-3, InternVL, MiniCPM-V, Pixtral …) that genuinely generate chat text.
- **Keep-by-default policy**: only models with positive non-chat evidence are hidden, so unknown new models are never silently dropped.

### 🧠 VRAM Hygiene & Cooperative Stop

- **Sequential execution with strict VRAM cleanup** — each local model is fully unloaded before the next one starts, GPU memory held by Ollama / LM Studio is explicitly released, and orphan-server sweeps keep single-GPU machines contention-free.
- **Cooperative stop** — instant cancellation that propagates across benchmark runs, streaming generation, and endpoint probes; one click frees the machine.

---

## 🖥️ Cross-Platform Support

| Platform | Support |
|---|---|
| **Windows** 10/11 | Full support — `llama.cpp` CPU & CUDA auto-install (x64 / ARM64 CPU). GPU paths need an NVIDIA driver supporting **CUDA 13.4+** (the locked `torch` build targets the `cu134` index); CPU works everywhere. |
| **macOS** | Apple Silicon (**Metal-accelerated** `llama.cpp`, arm64) and Intel (x64) — the installer picks the right build automatically. |
| **Linux** | Ubuntu x64 — the CUDA build is auto-selected when an NVIDIA GPU is detected, with an automatic CPU fallback. |

---

## 🚀 Installation & Quick Start

**Prerequisites:** [git](https://git-scm.com) and [uv](https://astral.sh) (`pip install uv` if not already installed) — `uv sync` provisions Python 3.12 automatically on all three platforms.

### macOS & Linux

```bash
# 1. Clone the repository
git clone https://github.com/ismailozbakir/llm-eval-lab.git
cd llm-eval-lab

# 2. Deterministic install (creates .venv from the committed uv.lock)
uv sync

# 3. Optional: configure cloud API keys
cp .env.example .env

# 4. Launch the studio
uv run streamlit run app.py
```

### Windows (PowerShell)

```powershell
# 1. Clone the repository
git clone https://github.com/ismailozbakir/llm-eval-lab.git
cd llm-eval-lab

# 2. Deterministic install (creates .venv from the committed uv.lock)
uv sync

# 3. Optional: configure cloud API keys
mv .env.example .env            # CMD
Rename-Item .env.example .env   # Windows (PowerShell)

# 4. Launch the studio
uv run streamlit run app.py
```

Then edit `.env` with only what you need — **the studio is fully usable without any key** (local GGUF, Ollama, LM Studio, and Unsloth Studio runs are keyless by default):

```dotenv
OPENAI_API_KEY=sk-...         # OpenAI cloud models + OpenAI judge
ANTHROPIC_API_KEY=sk-ant-...  # Anthropic Claude models + Claude judge (strictly isolated from the OpenAI key)
UNSLOTH_API_KEY=              # Unsloth Studio / vLLM endpoints (optional — keyless access also works)
HF_TOKEN=hf_...               # gated / private Hugging Face models (optional)
```

### Platform-specific runtime notes

- **Windows** — on the first local-GPU run, the built-in installer downloads the matching `llama.cpp` release (CPU or CUDA) into `tools/` and verifies it with SHA-256; a runtime-update banner appears when a newer release ships (snoozable). Update your NVIDIA driver before using GPU paths if it predates CUDA 13.4.
- **macOS** — nothing to install: the installer automatically selects the Metal-enabled `llama.cpp` build for Apple Silicon (arm64) or Intel (x64).
- **Linux** — the installer selects the Ubuntu CUDA build when an NVIDIA GPU is detected and falls back to the CPU build otherwise.
- **Model weights** — drop local GGUF files into `models/` (created on demand, gitignored), or let the studio download them from Hugging Face.

Environment sanity check (interpreter, packages, binary checksums, writability):

```bash
uv run python verify_setup.py
```

---

## 📁 Project Architecture

```text
llm-eval-lab/
├── app.py                          # Streamlit entry — telemetry strip, model discovery, judge setup
├── core/                           # UI-free engine package
│   ├── runner.py                   #   streaming runner, endpoint probes, Unsloth auto-discovery, cooperative stop
│   ├── judge.py                    #   LLM-as-a-Judge (OpenAI + Anthropic, credential isolation)
│   ├── eval_runner.py              #   single / ab benchmark execution
│   ├── eval_runs.py                #   immutable run storage + cross-run personal leaderboard
│   ├── eval_report.py              #   run reports & verdict assembly
│   ├── eval_judge.py               #   pointwise / pairwise judge integration for Eval Lab
│   ├── data_engine.py              #   paired bootstrap CIs, stats, data plumbing
│   ├── metrics.py                  #   ROUGE-1 / ROUGE-L, rule-check scoring
│   ├── suites.py                   #   built-in / HF / custom suite construction
│   ├── model_filter.py             #   chat-only modality guard (3 sources)
│   ├── model_profiler.py           #   Tier-1 taxonomy + Tier-2 model-card profiler
│   ├── installer.py                #   cross-platform llama.cpp installer & runtime updater
│   ├── hardware.py · telemetry.py  # hardware profile + live telemetry strip
│   └── analysis.py                 #   verdict cards & comparison insights
├── pages/
│   ├── 1_Arena.py                  # ⚔️ Side-by-side A/B arena
│   └── 2_Eval_Lab.py               # 📊 Automated evaluation & stress lab
├── assets/
│   ├── chat_model_filter.json      # modality-guard rules (keep-by-default, hot-reloaded)
│   ├── judge_data.json             # curated judge catalog (hot-reloaded)
│   ├── anthropic_models.json       # Claude fallback catalog
│   ├── model_taxonomy.json         # Tier-1 profiler taxonomy
│   ├── dataset_catalog.json        # HF dataset suite catalog
│   ├── local_judge_models.json     # local judge presets
│   ├── gavel_icon.svg
│   ├── style_*.css                 # six CSS themes
│   └── readme/                     # README screenshots
├── tests/                          # pytest suite — 714 tests, no network required
├── .github/workflows/tests.yml     # cross-platform CI (windows / ubuntu / macos)
├── verify_setup.py                 # environment sanity check
├── pyproject.toml · uv.lock        # deterministic dependency lock
├── .env.example                    # key template
├── models/                         # local GGUF weights   (created at runtime, gitignored)
├── tools/                          # llama.cpp binaries   (auto-installed, gitignored)
└── runs/                           # saved arena & eval runs (gitignored)
```

---

## 🧪 Testing & CI

The entire suite runs with one command — **714 tests** covering the core engine, the runner streaming/retry ladder, metrics, suites, the installer, telemetry, the judge-catalog freshness mechanism, the chat-only filter, and the Anthropic integration. Tests never require internet access (network paths are injected in tests):

```bash
uv run pytest -q
# 714 passed
```

GitHub Actions runs the same suite on **windows-latest, ubuntu-latest, and macos-latest** for every push and pull request (`.github/workflows/tests.yml`).

---

## 📄 License

Released under the **Apache License 2.0**. See [LICENSE](LICENSE) for the full text.

```text
Copyright 2026 Ismail Ozbakir

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
```
