# 英文书名风格奖励模型训练

用 500 部作品的 DeepSeek 八维分数做 LoRA／QLoRA 回归对照，见 [评分蒸馏方案](DEEPSEEK_SCORE_PLAN.md)。本页说明人工偏好对的训练入口。

## DeepSeek 评分推导的逐维偏好实验（2026-11-17）

`python -m training.prepare_score_pairs` 将最新 500 部作品的固定评分发布转换为
`data/processed/reward/deepseek_pair_rm_followup_500_20261117/`。
保留原 400／50／50 部作品划分。同作品、同维度两个可评分候选构成偏好对；
训练要求分差至少 2 分，每作品每维度最多确定性抽取 6 对，共 13,481 对。
验证／测试保留全部非平分对（包括 1 分差），分别为 6,871／7,265 对。
每行保存候选 ID、维度、方向、原始分差及来源；同目录的 `*.candidates.jsonl`
保存完整语境和标题，`manifest.json` 记录来源及输出 SHA256。

这些是 `deepseek_score_derived_preference` 弱标签，不是直接 A/B 判断或人工偏好。
它们只表达指定维度上的排序，不表达整体平台偏好。为与原评分回归对照一致，
仍保留 invalid／uncertain 候选的可判断维度；没有把八维总分作为偏好。
100 部重标数据未用于修改标签、选训练样本或改变测试集。

独立训练入口 `training.train_pair_scores` 不改变下文人工偏好发布标准。
使用同一 Skywork 4B 底座、LoRA r=8／q_proj、v_proj／score 头、完整逐维细则，
按 Bradley–Terry 损失训练一个共享适配器。两轮训练，学习率 2e-5，
microbatch 1 对、累积 8 对，每 100 步与每轮末保存恢复点。
按 dev 的“先作品、再维度宏平均排序准确率”选最佳 checkpoint，预测相等计 0.5。
该轮同超参数／同作品来源的对照，训练步数和总 token 数并非严格相等；
过滤小分差及偏好对抽样也是实验变量，不能将差异全归因于损失函数。

```bash
python -m training.train_pair_scores --model-dir "$BASE" \
  --regression-run "$PREVIOUS_SCORE_LORA_RUN" --output-dir runs/pair-smoke --max-steps 5
python -m training.train_pair_scores --model-dir "$BASE" \
  --regression-run "$PREVIOUS_SCORE_LORA_RUN" --output-dir runs/pairwise
# 中断恢复：同一正式命令追加 --resume-from-checkpoint runs/pairwise/checkpoints/checkpoint-N
```

冒烟验证梯度更新、适配器保存与重新加载后预测一致。正式结束后，同一 dev/test
候选逐维预测一次，比较偏好适配器、原评分适配器和底座的排序准确率、分差分层准确率。
BT 原始奖励无固定 1–10 刻度；每种模型各自在 dev 上拟合逐维非负斜率的线性校准，
再截断至 1–10，报告 test MAE。该 MAE 应在这三组相同校准程序间比较，
不能直接当成此前固定 `5.5 + 2 * logit` 转换的 MAE。
逐候选 reward 保存在 `*.predictions.jsonl`，汇总为 `comparison.json`。
本实验只评估对教师分数所隐含偏好的复现，不能替代人类书名偏好评测。

训练入口使用 Skywork Reward V2 Qwen3 的标量奖励头。模型根据目标平台和作品语境给单个候选打分，训练时用 Bradley–Terry 损失提高人工偏好标题的相对分数。适配器适用于同一作品和目标平台内的候选排序。有效性审核由独立流程负责。[Skywork 模型说明](https://huggingface.co/Skywork/Skywork-Reward-V2-Qwen3-4B)

## 数据

发布目录须包含 `manifest.json`、`train.jsonl`、`dev.jsonl` 及对应的 `train.metadata.jsonl`、`dev.metadata.jsonl`。manifest 的 `output_hashes` 以这四个文件名为键，记录原始文件的 SHA256。各分区的训练行和元数据行按顺序一一对应。

- 模型输入只包含 `chosen` 和 `rejected`。两侧各有相同的 `user` 语境和一个 `assistant` 标题。语境沿用项目模板，含题材、简介及单独一行 `Target platform: webnovel` 或 `Target platform: tapread`。来源、标注者和生成器等审计字段放在元数据中。
- 每条元数据包含 `pair_id`、`work_id`、`group_id`、`split`、`platform` 和 `label_source`。可选的 `sample_weight` 取值为大于 0 且不超过 1 的数。先按作品实体、别名和系列确定作品组，再分区。入口会检查 train 和 dev 的作品、作品组及偏好对 ID 是否重合。
- 正式标签使用 `label_source: "human_preference"`、`human_reviewed: true`，两侧的 `chosen_validity` 和 `rejected_validity` 均为 `"valid"`。填写 `reviewer`、`evidence` 和与 manifest 一致的 `rubric_version`。只发布已确认方向的 A/B 偏好。人工工作台的逐候选评分、未裁决记录和待标注候选池需先经人工确认、形成偏好并发布。
- 现有 `platform_rm_weak_trial_20261023` 支持用 `--allow-weak-labels` 做技术试跑。其 dev 指标反映与“官方标题优于生成标题”规则的一致性。dev 只接受一种标签来源，独立 test 由训练外流程保留。

在仓库根目录校验现有数据。此命令只需要 Python 标准库。

```bash
python -m training.train_rm --validate-only --allow-weak-labels --data-dir data/processed/reward/platform_rm_weak_trial_20261023
```

## GPU 训练

使用支持 BF16 的 CUDA GPU、匹配驱动的 CUDA 版 PyTorch 和本地模型快照。项目此前验证过 Skywork 4B 的 revision `fd958fef475f323f4e6b195930e3dd918485c668`。在独立训练环境中安装以下依赖。

```bash
python -m pip install -r training/requirements.txt
HF_HUB_OFFLINE=1 python -m training.train_rm \
  --model-dir /path/to/skywork-reward-qwen3-4b \
  --data-dir data/processed/reward/platform_rm_weak_trial_20261023 \
  --allow-weak-labels \
  --output-dir runs/rm-weak-smoke \
  --epochs 1
```

正式训练时替换为已发布的人类偏好数据目录，去掉 `--allow-weak-labels`。默认每次前后向处理 1 对，每累计 8 对更新一次，按平台和作品组平衡样本权重。序列默认上限为 768 tokens。遇到超长样本会报告偏好对 ID，便于调整上限或在新版数据中缩短共同简介，保留完整候选标题。

每次运行使用一个新目录。输出包括每轮 PEFT 适配器、tokenizer、数据与代码哈希、运行参数和 dev 指标。检查点按 dev 作品组宏平均准确率选择，同分时比较成对对数损失。完成时用原始底座重新加载最佳适配器并复核一对 dev 的分数，`metrics.json` 中的 `best.adapter` 是相对运行目录的适配器路径。

可用以下方式重载并对一条符合训练格式的 `messages` 评分。运行环境及原始底座与训练一致。

```python
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoTokenizer

from training.trainer import pair_rewards, prepare_base

run = Path("runs/rm-weak-smoke")
base = Path("/path/to/skywork-reward-qwen3-4b")
data = Path("data/processed/reward/platform_rm_weak_trial_20261023")
tokenizer = AutoTokenizer.from_pretrained(run / "tokenizer", local_files_only=True)
tokenizer.padding_side = "right"
metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
adapter = run / metrics["best"]["adapter"]
model = PeftModel.from_pretrained(
    prepare_base(base, tokenizer.pad_token_id, training=False), adapter
).eval()
with (data / "dev.jsonl").open(encoding="utf-8-sig") as handle:
    pair = json.loads(next(line for line in handle if line.strip()))
encoded = [tokenizer.apply_chat_template(pair[key], tokenize=True, return_dict=False)
           for key in ("chosen", "rejected")]
with torch.no_grad():
    print(pair_rewards(model, tokenizer, [encoded])[0].tolist())
```
