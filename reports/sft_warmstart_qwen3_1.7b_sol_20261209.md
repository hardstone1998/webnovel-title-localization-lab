# Qwen3-1.7B 单标题 SFT 热启动训练与评估报告（gpt-6.2-sol 674 部）

记录日期：2026-12-09。本实验旨在为后续 GRPO 在线对齐构建 `Qwen3-1.7B` 热启动起点，重点解决未微调小模型在单行英文标题生成中大量输出中文（格式失败率 48.8%）的问题。

> **解释边界说明**：本轮 SFT 训练目标全部来自旗舰模型 `gpt-6.2-sol` 生成的候选池（模型蒸馏弱标签 `gpt-6.2-sol_distillation`），而非独立人工黄金集。下文汇报的 500 部未见作品指标仅覆盖格式有效率、标题长度、去重率与 dev 交叉熵损失，**不包含**独立人工可采用率、严重事实错误率或线上采纳/点击转化指标；Skywork 4B RM 复评与人工盲评待后续补齐。

---

## 一、实验动机

在 500 部未见作品基线评测（`outputs/baseline_unseen_500_20261208/summary.json`）中，未微调 `Qwen3-1.7B`（贪心解码，`enable_thinking=False`，`max_new_tokens=32`）的表现如下：

- **格式有效率仅 51.2%（256 / 500）**；
- 失败样本中 **242 条（48.4%）为 `cjk`**（输出包含中文字符），2 条为 `too_long`。

若直接从未微调底座启动 GRPO，近半数采样会落入格式惩罚（`FORMAT_PENALTY = -1.0`），导致组内有效比较对稀疏、采样效率低下。因此先执行轻量 LoRA SFT 热启动，并合并保存独立权重目录，使后续 GRPO 的初始策略与 KL 参照策略均建立在稳定的英文单标题分布之上。

---

## 二、数据构造与防泄漏隔离

使用 [prepare_sft_sol.py](../training/prepare_sft_sol.py) 从本地三批 `gpt-6.2-sol` 产物构建单标题 SFT 数据集：

| 来源批次 | 原始作品数 | 排除评测重叠 | 保留作品数 |
| --- | ---: | ---: | ---: |
| `artifacts/openai-paired-generation-30-20261206` | 30 | 1 | 29 |
| `artifacts/openai-sol-generation-168-20261206` | 168 | 23 | 145 |
| `artifacts/openai-sol-generation-500-20261208` | 500 | 0 | 500 |
| **合计** | **698** | **24** | **674** |

### 关键对齐与防泄漏措施

1. **评测集零泄漏**：自动排除与 `outputs/baseline_unseen_500_20261208/prompts.jsonl` 重叠的 24 部作品；且这 698 部作品与 Skywork RM v3 数据集（`train`/`dev`/`test` 共 3,888 部）的 `work_id` 交集均为 0。
2. **题材字段对齐**：`gpt-6.2-sol` 原始请求中的 `genre` 为英文大类，而 `grpo/default` 与 `baseline_unseen_500_20261208` 均使用中文题材。构建脚本统一取 `genre_zh`（698 部零缺失）填入 `context["genre"]`，使训练与评测输入分布一致。
3. **槽位筛选与格式过滤**：先用 [grpo_reward.py](../training/grpo_reward.py) 的 `check_format` 过滤超长或带编号标题，再对每部作品选取 3 个核心去重槽位：
   - `short_canonical_translation`
   - `anchor_preserving_market_title`
   - `controlled_market_localization`
   保留每部 3 条优质示范既能提供稳定格式监督，又避免单目标过拟合导致后续 GRPO 组内方差塌缩。
4. **按作品隔离切分**：按 `work_id` 确定性 9:1 切分（`seed=20261209`），`train` 与 `dev` 作品与关联组零交叉：
   - **train**：607 部 / **1,821 条**（SHA-256：`221514304dae61dc84343c848c3d5a14d1c552a0a221051139356a7ad0189084`）
   - **dev**：67 部 / **201 条**（SHA-256：`485417a667289ee4bf691b2261bc22915e3239d09c03b0ae2cc22f88e7caf02a`）
   - 清单路径：`outputs/sft/sol_674_default/manifest.json`（已同步至服务器 `~/title-lab-deploy/sft/sol_674_default/`）。

同时项目还保留了基于 v3 教师六维评分的备用数据入口 [prepare_sft.py](../training/prepare_sft.py)（`outputs/sft/default/`，1,937 train / 232 dev），供后续消融对比。

---

## 三、训练配置与实现细节

训练入口：[train_sft.py](../training/train_sft.py)（单元测试见 [test_sft_training.py](../tests/test_sft_training.py)，本地运行 5 passed, 1 skipped）。

### 核心实现要点

- **与 GRPO 逐 token 对齐的 Completion-only Loss**：
  - 使用与 [train_grpo.py](../training/train_grpo.py) 完全一致的 [single_title.py](../app/prompts/single_title.py) 提示词模板和 `apply_chat_template(..., add_generation_prompt=True, tokenize=True, enable_thinking=False)` 生成 `prompt_ids`；
  - 将 `target_ids = tokenizer.encode(target, add_special_tokens=False) + [eos_token_id]` 拼接其后，仅对 `target_ids` 计算交叉熵，prompt 部分全部置 `-100`，避免错位处理 Qwen3 思考标签或浪费梯度拟合中文简介。
  - 超出 `--max-prompt-length 1024` 或 `--max-completion-length 32` 的样本直接丢弃并记录到 `run_manifest.json`，不截断聊天模板。
- **硬件与环境**：
  - GPU 服务器：NVIDIA GeForce RTX 4060 Ti 16GB（Ubuntu WSL2）；
  - 虚拟环境：`~/title-lab-deploy/rm-skywork4b-20261022/.venv/bin/python`（`torch 2.14.1`、`transformers 4.57.6`、`peft 0.17.1`、`accelerate 1.15.0`、`datasets 5.0.1`、`trl 0.23.1`）。
- **超参数**：
  - 底座：`~/title-lab-deploy/models/Qwen3-1.7B`（BF16 + SDPA + gradient checkpointing）
  - LoRA：`r=16`、`lora_alpha=32`、`lora_dropout=0.05`，目标层 `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`（可训练参数 `17,432,576 / 1,738,007,552`，占比 `1.0030%`）
  - 优化：`epochs=2`（228 steps）、`micro_batch=2`、`grad_accum=8`（有效 batch size = 16）、`lr=5e-5`、cosine 衰减、`warmup_ratio=0.05`、`weight_decay=0.01`、`max_grad_norm=1.0`
  - 评估与保存：每 50 步评估 dev `eval_loss` 并保存 checkpoint，`load_best_model_at_end=True`；训练结束后保存 LoRA adapter 并执行 `merge_and_unload()` 导出标准 HF 模型目录。

---

## 四、训练过程与收敛曲线

### 1. 冒烟验证（`runs/sft-smoke`）

正式训练前先在服务器运行 `--smoke`（8 train / 4 dev，2 steps）：
- `train_loss`：`4.847` → `3.6019`；`eval_loss`：`4.5057` → `3.9516`；
- 峰值显存：`peak_allocated = 5,276.0 MiB`、`peak_reserved = 6,862.0 MiB`；耗时 `5.87s`；
- 用 [eval_baseline.py](../training/eval_baseline.py) 加载 `runs/sft-smoke/merged` 完成 4 条生成推理，确认合并模型与下游评测/GRPO 接口兼容。

### 2. 正式训练（`runs/sft_qwen3_1.7b_sol_674`）

执行命令：

```bash
PY=~/title-lab-deploy/rm-skywork4b-20261022/.venv/bin/python
$PY -u -m training.train_sft \
  --train-data sft/sol_674_default/train.jsonl \
  --dev-data sft/sol_674_default/dev.jsonl \
  --model models/Qwen3-1.7B \
  --output runs/sft_qwen3_1.7b_sol_674 \
  --epochs 2 --learning-rate 5e-5 \
  --micro-batch 2 --grad-accum 8 \
  --save-steps 50 --eval-steps 50
```

关键节点训练与验证指标：

| Step | Epoch | Train Loss | Dev Eval Loss | Grad Norm | LR |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 0.09 | 5.1071 | — | 9.3258 | 3.75e-5 |
| 20 | 0.18 | 3.2598 | — | 5.3251 | 4.99e-5 |
| 50 | 0.44 | 2.2316 | 1.9989 | 4.0679 | 4.65e-5 |
| 100 | 0.88 | 1.9129 | 1.8865 | 2.8581 | 3.25e-5 |
| 150 | 1.32 | 1.7828 | 1.8498 | 3.6005 | 1.48e-5 |
| **200** | **1.76** | **1.6527** | **1.8447（最佳）** | **3.3303** | **2.19e-6** |
| 220 | 1.93 | 1.6653 | — | 3.5189 | 2.14e-7 |

- **总耗时**：`1,342.03s`（约 22.4 分钟），平均 `train_loss = 2.0583`；
- **最佳 checkpoint**：`runs/sft_qwen3_1.7b_sol_674/checkpoint-200`（`best_eval_loss = 1.8447`），曲线平滑收敛且无验证集反弹，保留了适度输出熵，利于后续 GRPO 组内采样探索；
- **显存观察**：`peak_allocated = 6,519.3 MiB`，`peak_reserved = 18,214.0 MiB`（WSL2 CUDA 统一内存分配器出现较高预留峰值，期间导致同卡常驻的 `skywork-rm` 服务不可用，后续需在启动 GRPO 或 RM 评测前确认并重启 `skywork-rm`）。

---

## 五、500 部未见作品对比评测（`baseline_unseen_500_20261208`）

固定完全相同的输入文件（`baseline_unseen_500_20261208/prompts.jsonl`，与本次 674 部 SFT 作品 0 重叠）、提示词模板与解码设置（贪心 `temperature=0.0`，`max_new_tokens=32`，`batch_size=8`）：

| 指标 | 未微调 `Qwen3-1.7B` | SFT 热启动 (`sol_674`) | 变化 |
| --- | ---: | ---: | ---: |
| **格式有效率 (`format_valid_rate`)** | 51.2% (256/500) | **96.8% (484/500)** | **+45.6 个百分点** |
| **中文混入错误 (`cjk`)** | 242 (48.4%) | **14 (2.8%)** | **-228 条 (-94.2%)** |
| 超长错误 (`too_long`) | 2 (0.4%) | 2 (0.4%) | 0 |
| **唯一有效标题数 / 重复率** | 256 / 0.0% | **484 / 0.0%** | 无模板塌缩 |
| 词数（均值 / 中位数 / p95） | 7.58 / 8.0 / 12.0 | **6.30 / 6.0 / 11.0** | 更简洁 |
| 字符数（均值 / 中位数 / p95） | 43.91 / 44.0 / 71.0 | **34.77 / 33.0 / 61.85** | 更贴近英文书名 |
| 生成耗时 / 吞吐 / 峰值显存 | 95.26s / 5.25 部/s / 3,933 MiB | **87.59s / 5.71 部/s / 3,943 MiB** | 吞吐 +8.8% |

SFT 合并模型输出的代表性标题样例（均为未见作品）：
- `The Imperial Purple Court`
- `Zero: Starting from Scratch`
- `The Dragon Slayer in the Online Game`
- `A Good Man in Tang China`
- `Reborn as a Demon`
- `The Imperial Physician of Tang`
- `A Serpent Born in Another World`

---

## 六、产物路径与后续步骤

### 服务器产物路径（GPU 服务器）
- SFT 数据：`~/title-lab-deploy/sft/sol_674_default/{train.jsonl,dev.jsonl,manifest.json}`
- LoRA 适配器：`~/title-lab-deploy/runs/sft_qwen3_1.7b_sol_674/final_adapter`
- 合并后完整模型（GRPO 起点）：`~/title-lab-deploy/runs/sft_qwen3_1.7b_sol_674/merged`
- 训练元数据与指标：`~/title-lab-deploy/runs/sft_qwen3_1.7b_sol_674/{run_manifest.json,metrics.json}`
- 500 部未见作品评测：`~/title-lab-deploy/runs/sft_qwen3_1.7b_sol_674_eval_500/{predictions.jsonl,summary.json}`

### 后续行动
1. 重启并验证服务器 `skywork-rm` 服务（`curl http://127.0.0.1:8765/readyz`），对 `runs/sft_qwen3_1.7b_sol_674/merged` 在 500 部未见作品上补跑 Skywork 4B RM 逐维打分，与未微调基线（`weighted_raw = 2.0559`）做受控对比。
2. 以 `runs/sft_qwen3_1.7b_sol_674/merged` 为起点运行 [train_grpo.py](../training/train_grpo.py) 冒烟与正式实验，监控组内奖励方差、KL 散度、格式有效率与显存共存情况。
3. 在 30 部开发作品盲评试点上开展未微调 vs SFT vs GRPO 的独立人工盲评，验证真实编辑可采用率与严重事实错误率。
