# WebNovel Title Localization Lab

[简体中文](README.md) | English

A reproducible post-training, evaluation, and synchronous inference lab for **Chinese-to-English web-novel title localization** targeting overseas platforms such as WebNovel.

Rather than building a reader-facing full-text translation product, this repository focuses on two auditable, leakage-controlled engineering questions:
1. **Offline Reranking**: Can a lightweight 4B Pairwise Reward Model (RM) reliably shortlist editor-ready titles (Top-4 / Top-8 coverage) from multi-strategy candidates?
2. **Small-Generator Alignment**: Can **SFT warm-start + GRPO online alignment** raise the probability that a small generator (e.g., `Qwen3-1.7B`) outputs an editor-ready English title **on its first attempt**, reducing multi-candidate generation and reranking cost?

> **Evaluation Scope & Boundary**: Every report in this repo strictly separates **teacher weak labels (LLM distillation/scoring)**, **model-based preference review**, and **independent human blind evaluation**. Platform-published English titles are treated as **Platform Anchors (weak labels)**, not ground truth. Offline metrics do not directly claim online CTR or paid-conversion lift.

---

## Key Results (as of 2026-12-09)

| Stage | Setup & Evaluation Basis | Key Measured Outcome | Report |
| --- | --- | --- | --- |
| **Stage 1 · 4B RM Training** | `Skywork-Reward-V2-Qwen3-4B` LoRA; v3 leakage-isolated split (3,110 train / 389 dev / 389 test; 54,364 shared 6-dim pairs); **DeepSeek teacher weak labels** | Pairwise agreement: base 64.83% → Regression RM 74.88% → **Pairwise RM 79.26%** (+4.38 pp, 95% CI [+3.89, +4.87]); per-dim Top-1: **38.34% → 53.28% → 60.80%** (teacher re-score ceiling: 92.16% / 81.74%) | [Per-Dim Report](reports/skywork_v3_20261204/README.md) · [Teacher Repeat](reports/skywork_v3_20261204/extended.md) |
| **Stage 1 · RM Shortlist Coverage** | 42 full candidate pools (24 candidates/work, 1,008 total); **model preference review** (33/42 have ≥1 usable title; human blind eval pending) | Active RM config (F percentile gate 20 + F weight 20%): Top-4 **31/42**, Top-8 **32/42**; offline RRF: Top-4 **32/42**, Top-8 **33/42** (random expectation: 56.5% / 68.7%) | [Coverage Report](reports/rm_coverage_20261207/README.md) |
| **Stage 2 · SFT Warm-Start** | `Qwen3-1.7B` completion-only LoRA (`gpt-6.2-sol` 674-work distilled weak labels, zero-leakage split); greedy eval on 500 unseen works | Format validity **51.2% → 96.8% (+45.6 pp)**; CJK leakage errors `242 → 14` (-94.2%); `484/484` unique valid titles (no template collapse). RM re-scoring & human blind eval pending | [SFT Report](reports/sft_warmstart_qwen3_1.7b_sol_20261209.md) |
| **Stage 3 · GRPO & Blind Eval** | Frozen 4B Pairwise RM as group-wise multi-dimension rank reward to align single-shot `Qwen3-1.7B` generation | Reward function, GRPO trainer, and unit tests ready; GPU GRPO runs & 30-work independent human blind pilot next | [Status & GRPO Plan](docs/project_status_and_grpo.md) |

### Documented Failure Analyses & Rollbacks (Negative Results)

Negative experiments that changed project decisions are preserved in full:
- **Negative Contamination & Rollback**: Mixing `uncertain/invalid` screening pairs into 10-epoch RM training drove train agreement to `504/504`, while original style dev dropped from `35/43 (81.40%)` to `24/43 (55.81%)`. Reverting to valid-only data and retraining 5 epochs recovered dev to `36/43 (83.72%)`. [Failure Postmortem](reports/platform_rm_screen_negative_10ep_20261023.md) · [Recovery](reports/platform_rm_valid_only_5ep_20261023.md)
- **Rejecting V3 Scorer (Position Bias)**: Across 3 candidate permutations on 69 fixed dev pools, V3 kept the same winner on only `11/69 (15.94%)` works; V3 was rejected in favor of V2. [Calibration Report](reports/pilot_v0_scoring_calibration_full.md)
- **Length-Shortcut Diagnosis**: On an early WebNovel dev split, simply picking the longer title achieved `82.5%` weak-label agreement, motivating stricter leakage grouping and length-controlled evaluations. [Diagnosis](reports/tapread_rm_data_diagnosis_20261023.md)

---

## Research Pipeline & Architecture

```text
Stage 0: Contracts & Baselines
  Chinese title + synopsis + genre ──▶ Multi-strategy generation (12/6/6) ──▶ Validation & dedup ──▶ Pointwise baseline (V0/V1)

Stage 1: Reward Model & Serving (Done)
  Work-group leakage isolation ──▶ Skywork 4B Pairwise LoRA RM ──▶ GPU HTTP Service (POST /v1/rewards)
                                                                       └──▶ Top-4 / Top-8 reranking

Stage 2: Small-Model SFT Warm-Start (Done)
  Zero-leakage distilled demos ──▶ Qwen3-1.7B Completion-only LoRA ──▶ Stable single-line English output (96.8% valid)

Stage 3: GRPO Alignment & Human Blind Eval (In Progress)
  Sample G titles/work ──▶ Frozen 4B RM multi-dim group rank ──▶ GRPO policy update ──▶ 30-work blind eval + cost ledger
```

Core engineering principles:
- **Decoupled generation & ranking**: Adjacent stages exchange schema-validated versioned artifacts so rankers can be compared on identical candidate pools.
- **Leakage control & provenance**: Splits are isolated by work, alias, and series groups with SHA-256 manifests; frozen test sets are report-only.
- **Private data stays local**: Raw corpora, private annotations, and model weights are excluded via `.gitignore`; only code, schemas, synthetic examples, configs, and aggregate reports are published.

---

## Quick Start

### 1. Install (Python >= 3.10)

```powershell
# Recommended: uv
uv sync --extra dev

# Or pip
pip install -e ".[dev]"
```

> GPU training dependencies (PyTorch, Transformers, PEFT, TRL) are maintained separately in [training/requirements.txt](training/requirements.txt). Offline tests and API serving do not require a GPU.

### 2. Offline Deterministic CLI Smoke Test (No API Key / GPU)

```powershell
uv run title-localization `
  --input data/examples/sample_title_case.json `
  --config configs/title_selection.default.json `
  --output-dir runs/deterministic-smoke `
  --adapter deterministic
```

Outputs schema-valid `candidate_set.json`, `ranking_result.json`, and `report.md` under `runs/deterministic-smoke/`.

### 3. Run the FastAPI Service

```powershell
Copy-Item .env.example .env
# Edit .env as needed: defaults to local Ollama (LLM_ADAPTER=ollama),
# or switch to an OpenAI-compatible provider as shown in .env.example.
uv run uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Or with Docker Compose:

```powershell
docker compose up --build
```

Endpoints: `GET /healthz`, `GET /readyz`, `/docs`, and `POST /v1/title-localizations`. To enable the remote Skywork 4B Pairwise RM scoring service, see [deploy/README.md](deploy/README.md) and [configs/reward.skywork_v3.json](configs/reward.skywork_v3.json).

### 4. Run Core Offline Tests & Linter

```powershell
uv run ruff check app tests
uv run pytest tests/test_api.py tests/test_contracts_and_generation.py tests/test_integration.py tests/test_scoring_and_ranking.py tests/test_settings.py tests/test_sft_training.py tests/test_single_title.py tests/test_grpo_reward.py
```

---

## Repository Layout

```text
webnovel-title-localization-lab/
├── app/            # FastAPI service, CLI, generation/ranking pipelines, prompts, validators
├── training/       # RM (Regression / Pairwise), SFT warm-start, and GRPO training/eval scripts
├── deploy/         # Skywork 4B RM systemd service & remote serving instructions
├── configs/        # Reviewed experiment and reward-scoring profiles
├── data/
│   ├── examples/   # Redistributable synthetic inputs
│   └── schemas/    # Draft 2020-12 JSON Schema contracts
├── docs/           # Architecture, data card, evaluation protocol, error taxonomy, GRPO plan
├── experiments/    # Experiment manifests and dimension-scoring studies
├── reports/        # Report index, milestone reports, failure postmortems, plots
├── scripts/        # Batch evaluation, data preparation, pre-annotation, and diagnostic tools
└── tests/          # Contract, unit, integration, and training regression tests
```

---

## Documentation Map

- **Overview & Current Track**: [Project Status & GRPO Plan (ZH)](docs/project_status_and_grpo.md) · [Reports Index (ZH)](reports/README.md)
- **Training & Deployment**: [RM Training Guide (ZH)](training/README.md) · [v3 RM Training (ZH)](training/V3_RM.md) · [Skywork RM Deployment (ZH)](deploy/README.md)
- **Evaluation & Data**: [Evaluation Protocol](docs/evaluation_protocol.md) · [Data Card](docs/data_card.md) · [Error Taxonomy](docs/error_taxonomy.md) · [Manual Annotation Workbench](docs/manual_annotation_workbench.md)
- **System Design**: [Architecture](docs/architecture.md) · [Two-Stage Selection Guide (ZH)](docs/two_stage_title_selection.md) · [Early Experiment Plan V0–V4](docs/experiment_plan.md)

## License

[MIT](LICENSE)
