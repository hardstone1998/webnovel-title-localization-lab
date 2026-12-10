# WebNovel Title Localization Lab

简体中文 | [English](README.en.md)

面向**中文网文英文书名本地化（WebNovel 目标市场）**的可复现后训练、评测体系与同步推理服务实验仓库。

本项目的核心目标不是做面向读者的全文翻译产品，而是用可审计、防泄漏的实验流程回答两个工程问题：
1. **离线重排**：能否用轻量 4B Pairwise 奖励模型（RM）对多策略生成的候选标题进行可靠初筛（Top-4 / Top-8 覆盖）？
2. **小模型对齐**：能否通过 **SFT 热启动 + GRPO 在线对齐**，提高小型生成模型（如 `Qwen3-1.7B`）**单次直接输出**编辑可采用英文书名的概率，从而降低推理与重排成本？

> **指标口径声明**：本仓库所有实验报告均严格区分**教师弱标签（LLM 蒸馏/打分）**、**模型偏好评阅**与**独立人工盲评**。平台已发布英文标题仅作 **Platform Anchor（弱标签锚点）**，不代表唯一最优译名；离线指标不直接等价于线上点击率（CTR）或付费转化率。

---

## 核心实测进展（截至 2026-12-09）

| 实验阶段 | 核心配置与评测口径 | 关键结果 | 详细报告 |
| --- | --- | --- | --- |
| **Stage 1 · 4B RM 训练** | Skywork-Reward-V2-Qwen3-4B LoRA；v3 防泄漏划分（3,110 训练 / 389 验证 / 389 测试，54,364 共同六维对）；**DeepSeek 教师弱标签** | 成对一致率：原始底座 64.83% → 回归 RM 74.88% → **Pairwise RM 79.26%**（+4.38 pp，95% CI [+3.89, +4.87]）；逐维 Top-1：**38.34% → 53.28% → 60.80%**（教师复评上限 92.16% / 81.74%） | [逐维报告](reports/skywork_v3_20261204/README.md) · [教师复评](reports/skywork_v3_20261204/extended.md) |
| **Stage 1 · RM 覆盖率** | 42 部完整候选池（每部 24 条，共 1,008 条）；**模型偏好评阅**（33 部池内含可用标题；独立编辑盲评待补） | 当前 RM 配置（F 门槛 20 + F 权重 20%）Top-4 覆盖 **31/42**、Top-8 **32/42**；离线 RRF Top-4 **32/42**、Top-8 **33/42**（随机抽样期望 56.5% / 68.7%） | [RM 覆盖率报告](reports/rm_coverage_20261207/README.md) |
| **Stage 2 · SFT 热启动** | `Qwen3-1.7B` completion-only LoRA（`gpt-6.2-sol` 674 部蒸馏弱标签，零泄漏切分）；500 部未见作品贪心评测 | 格式有效率 **51.2% → 96.8%（+45.6 pp）**；中文混入错误 `242 → 14`（-94.2%）；唯一有效标题 `484/484`（无模板塌缩）。RM 复评与独立人工盲评待补 | [SFT 热启动报告](reports/sft_warmstart_qwen3_1.7b_sol_20261209.md) |
| **Stage 3 · GRPO 与盲评** | 冻结 4B Pairwise RM 作为组内多维名次奖励，训练 `Qwen3-1.7B` 单次生成 | 奖励函数、训练脚本与单测已就绪；待 GPU 跑通 GRPO 并在 30 部开发作品上开展独立人工盲评 | [现状与 GRPO 计划](docs/project_status_and_grpo.md) |

### 代表性排错与止损记录（Negative Results）

本项目保留所有影响决策的负向实验：
- **负例污染与过拟合回退**：将初筛 `uncertain/invalid` 样本并入偏好训练 10 轮后，训练集弱标签一致率达 `504/504`，但原风格 dev 从 `35/43 (81.40%)` 跌至 `24/43 (55.81%)`；清洗回退为纯有效样本重训 5 轮后恢复至 `36/43 (83.72%)`。[失败复盘](reports/platform_rm_screen_negative_10ep_20261023.md) · [恢复验证](reports/platform_rm_valid_only_5ep_20261023.md)
- **否决 V3 评分器（位置偏置）**：在 69 部开发作品固定候选池上切换三种排列，V3 评分器冠军始终一致的仅 `11/69 (15.94%)`，因此否决升级、保留 V2。[校准报告](reports/pilot_v0_scoring_calibration_full.md)
- **长度捷径诊断**：早期 WebNovel dev 仅按“选更长标题”即可达 `82.5%` 弱标签一致率，推动后续引入防泄漏分组与等长/同源对照设计。[诊断报告](reports/tapread_rm_data_diagnosis_20261023.md)

---

## 研究路线与系统架构

```text
Stage 0: 契约与基线
  中文书名 + 简介 + 题材 ──▶ 多策略生成（12/6/6）──▶ 规则校验与去重 ──▶ 点式评分基线（V0/V1）

Stage 1: 奖励模型与服务化（已完成）
  作品防泄漏分组 ──▶ Skywork 4B Pairwise LoRA RM ──▶ GPU HTTP 服务（POST /v1/rewards）
                                                         └──▶ 应用层 Top-4 / Top-8 重排

Stage 2: 小模型 SFT 热启动（已完成）
  零泄漏蒸馏示范 ──▶ Qwen3-1.7B Completion-only LoRA ──▶ 稳定单行英文输出（96.8% 格式有效）

Stage 3: GRPO 在线对齐与独立盲评（进行中）
  同一作品采样 G 次 ──▶ 冻结 4B RM 逐维组内排名 ──▶ GRPO 策略更新 ──▶ 30 部独立人工盲评 + 成本账
```

核心工程原则：
- **生成与排序解耦**：每阶段通过带 Schema 校验的版本化产物交接，可在完全相同的固定候选池上公平比较不同排序器。
- **数据防泄漏与可追溯**：按作品、别名和系列分组切分 `train / dev / test`，记录数据与配置 SHA-256；冻结测试集只报结果，不回流训练或调参。
- **私有数据不入库**：原始爬取语料、私有标注、模型权重均在 `.gitignore` 中隔离，仓库只公开代码、Schema、合成示例、配置与聚合报告。

---

## 快速开始

### 1. 环境安装（Python >= 3.10）

```powershell
# 推荐：使用 uv 安装核心依赖与开发/测试工具
uv sync --extra dev

# 或使用 pip
pip install -e ".[dev]"
```

> GPU 训练依赖（PyTorch、Transformers、PEFT、TRL 等）独立维护在 [training/requirements.txt](training/requirements.txt)，推理/API 与离线测试无需 GPU。

### 2. 离线确定性 CLI 冒烟（无需 API Key / GPU）

```powershell
uv run title-localization `
  --input data/examples/sample_title_case.json `
  --config configs/title_selection.default.json `
  --output-dir runs/deterministic-smoke `
  --adapter deterministic
```

运行后会在 `runs/deterministic-smoke/` 下生成符合 JSON Schema 的 `candidate_set.json`、`ranking_result.json` 与可读报告 `report.md`。

### 3. 启动本地 FastAPI 服务

```powershell
Copy-Item .env.example .env
# 按需编辑 .env：默认配置为本地 Ollama（LLM_ADAPTER=ollama），
# 也可按 .env.example 注释切换为 OpenAI-compatible 提供商
uv run uvicorn app.main:app --host 127.0.0.1 --port 8000
```

或使用 Docker Compose：

```powershell
docker compose up --build
```

服务提供 `GET /healthz`、`GET /readyz`、OpenAPI 文档 `/docs` 与 `POST /v1/title-localizations`：

```powershell
$body = @{
  source = @{
    sample_id = "api_example_001"
    source_title = "开局觉醒神级签到系统"
    source_language = "zh"
    target_language = "en"
    genre = "system_fantasy"
    genre_zh = "系统玄幻"
    synopsis = "A cultivator gains a check-in system after being expelled from his sect."
  }
} | ConvertTo-Json -Depth 4

Invoke-RestMethod `
  -Method Post `
  -Uri http://127.0.0.1:8000/v1/title-localizations `
  -ContentType "application/json" `
  -Body $body
```

如需接入 GPU 上部署的 Skywork 4B Pairwise RM 评分服务，见 [deploy/README.md](deploy/README.md) 与 [configs/reward.skywork_v3.json](configs/reward.skywork_v3.json)。

### 4. 运行核心离线测试与代码检查

```powershell
uv run ruff check app tests
uv run pytest tests/test_api.py tests/test_contracts_and_generation.py tests/test_integration.py tests/test_scoring_and_ranking.py tests/test_settings.py tests/test_sft_training.py tests/test_single_title.py tests/test_grpo_reward.py
```

---

## 仓库目录结构

```text
webnovel-title-localization-lab/
├── app/            # FastAPI 服务、CLI、生成/重排管线、Prompt 与契约校验
│   ├── api/        # HTTP 路由与结构化错误响应
│   ├── config/     # 环境配置与实验 Profile 加载
│   ├── domain/     # 数据模型、契约与异常定义
│   ├── llm/        # Deterministic / Ollama / OpenAI-compatible / RM Server 适配器
│   ├── pipeline/   # 候选生成、点式评分、RM 重排与报告输出
│   ├── prompts/    # 策略生成与单标题生成提示词模板
│   └── validators/ # 候选格式、配额、去重与 Schema 校验
├── training/       # RM（回归 / Pairwise）、SFT 热启动与 GRPO 训练/评测脚本
├── deploy/         # Skywork 4B RM systemd 服务配置与远程调用说明
├── configs/        # 经审核的实验与评分权重配置
├── data/
│   ├── examples/   # 可公开分发的合成示例输入
│   └── schemas/    # Draft 2020-12 JSON Schema 公开契约
├── docs/           # 架构设计、数据卡、评测协议、错误分类与 GRPO 计划
├── experiments/    # 实验定义清单与维度评分专项实验脚本
├── reports/        # 实验报告总索引、里程碑报告、故障复盘与图表
├── scripts/        # 批处理、数据整理、预标注与诊断工具脚本
└── tests/          # 契约、单元、集成与训练逻辑回归测试
```

---

## 文档导航

- **总览与当前主线**：[项目现状与 GRPO 训练计划](docs/project_status_and_grpo.md) · [实验报告总索引](reports/README.md)
- **训练与部署**：[RM 训练入口说明](training/README.md) · [v3 RM 逐维训练说明](training/V3_RM.md) · [Skywork RM 服务部署](deploy/README.md)
- **评测与标注规范**：[评测协议](docs/evaluation_protocol.md) · [数据卡与防泄漏说明](docs/data_card.md) · [错误分类与严重度](docs/error_taxonomy.md) · [本地人工标注工作台](docs/manual_annotation_workbench.md)
- **系统设计**：[架构与模块边界](docs/architecture.md) · [两阶段选优使用指南](docs/two_stage_title_selection.md) · [早期实验规划 V0–V4](docs/experiment_plan.md)

## License

[MIT](LICENSE)
