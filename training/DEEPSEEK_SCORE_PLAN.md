# Skywork 4B 蒸馏 DeepSeek 八维书名评分

## 实验问题

在未参与训练的作品上，Skywork Reward V2 Qwen3 4B 能否复现 DeepSeek Flash 对候选英文书名的八维 1–10 分？第一版比较 BF16 LoRA 和 4-bit QLoRA。两组各训练一个共享适配器，评分维度由提示词指定。比较分数误差和显存成本，检验模型蒸馏的技术可行性。结果只反映与冻结教师评分的一致性，数据来自同一批 WebNovel 作品。独立人工评估、其他平台及线上效果需要另外验证。

## 数据与固定分区

教师数据来自 `data/processed/reward/deepseek_flash_preannotation_500_20261104/`。脚本以 `selection.private.json` 的匿名候选和固定语境关联 `annotations.model.jsonl`，校验作品目录 SHA256、输入指纹、候选 ID、标题、语境哈希和 rubric 版本。仅保留 DeepSeek Flash 的 `scored` 整数标签。作品有效性为 invalid 或 uncertain 时，其仍可判断的维度继续纳入。无法判断的维度不产生训练行。

| 分区 | 作品 | 候选 | 可用维度分数 | 用途 |
| --- | ---: | ---: | ---: | --- |
| train | 400 | 3,131 | 24,089 | 梯度更新及中位数基线 |
| dev | 50 | 392 | 3,064 | 按 epoch 评估，选择 checkpoint |
| test | 50 | 390 | 3,047 | 最佳 dev checkpoint 的最终报告 |
| 合计 | 500 | 3,913 | 30,200 | 原始 31,304 个维度项中有 1,104 项无法判断 |

先按 WebNovel ID、起点 ID、归一化中文原名、归一化完整简介及归一化英文候选名合并作品组，任一匹配即可连接。再按固定种子 `20261108` 对组做哈希排序，按作品数的 80% 和 90% 边界分配完整组。最终 489 个组分配为 390／49／50，三个分区之间的组 ID、作品 ID 和归一化英文候选名均无交集。同一候选的八个维度始终在同一分区。系列关系和近重复简介未做人工复核。抽样按组执行，未对题材或分数档位分层。

分区已经生成，目录为 `data/processed/reward/deepseek_score_rm_v1/`，包括 `train.jsonl`、`dev.jsonl`、`test.jsonl` 和 `manifest.json`。JSONL 每行保存一个候选及其可用分数。manifest 记录教师运行指纹、源文件和分区的 SHA256，以及每个分区的逐维样本数。重建时指定新目录，可逐文件校验结果。

```bash
python -m training.prepare_scores --output data/processed/reward/deepseek_score_rm_v1_rebuild
```

## 八种提示词与模型输入

训练直接读取 [score_prompts.py](score_prompts.py) 中的八条完整提示词。它们沿用[人工评分细则](../docs/manual_annotation_scoring_rubric_v1_draft.md)的维度和锚点；目标市场适配使用[本地 WebNovel 风格参照](../docs/platform_title_style_rubric_v0_1.md)中的题材条件。

| 维度 | 提示词聚焦 |
| --- | --- |
| `semantic_fidelity` | 核对标题对人物、关系、机制和主线的实际承诺 |
| `natural_english` | 英语语法、搭配、惯用表达和标题语域 |
| `genre_tone_fit` | 子类型、受众预期和作品基调 |
| `target_market_fit` | WebNovel 对应子题材的目录展示、命名形式和语域 |
| `reader_appeal` | 有依据的概念、冲突、好奇点或情绪承诺 |
| `memorability_distinctiveness` | 好记且能区别于同类作品的作品标识 |
| `clarity_concision` | 首读可理解、信息聚焦、必要长度与结构 |
| `integrity_safety` | 有证据的夸大、误导、剧透或冒犯风险 |

同一候选按可用维度展开。每条输入是 Skywork 原生聊天模板中的两条消息。user 消息包含一条维度提示、目标平台、原名、题材和简介，assistant 消息仅含待评英文标题。教师分数作为独立监督标签。生成器、官方身份、DeepSeek 理由、置信度、其他维度分数和有效性结论均不进入模型输入。默认长度上限 1,024 tokens，超长时报告对应作品、候选和维度并停止。两组实验应使用相同的上限。模型和聊天模板来自同一本地快照。[Skywork 模型说明](https://huggingface.co/Skywork/Skywork-Reward-V2-Qwen3-4B)

## 训练实现

复用 Skywork 的一维奖励头。对于教师分数 `s`，回归标签为 `(s - 5.5) / 2`。Qwen3 单输出头在 regression 模式下最小化均方误差。每个有分数的候选维度权重相同。推理和指标计算使用 `clip(5.5 + 2 × logit, 1, 10)`，保留小数。缺失标签的候选维度不会训练弃权能力。

| 参数 | LoRA | QLoRA |
| --- | --- | --- |
| 冻结底座 | BF16 | bitsandbytes NF4 4-bit，双重量化，BF16 计算 |
| 可训练模块 | `q_proj`、`v_proj` 的 LoRA，以及 `score` 头 | 同左，`score` 不做 4-bit 量化 |
| 适配器 | rank 8，alpha 16，dropout 0 | 同左 |
| 梯度检查点 | 非重入，关闭 KV cache | 同左 |
| 优化 | AdamW，学习率 2e-5，权重衰减 0.01，梯度裁剪 1.0 | 同左 |
| 调度 | 3% warmup 后线性衰减 | 同左 |
| 预算 | 2 epoch，单卡 microbatch 1，累积 16，评估 batch 1 | 同左 |
| 其他 | 右侧动态 padding，SDPA，seed 20261108 | 同左 |

冻结权重的存储方式是主要实验变量。QLoRA 额外走 PEFT 的低比特准备流程，部分未量化参数的运行精度也会随该流程变化。两组限定相同 LoRA 层，以便比较相近的可训练参数预算。[PEFT 量化文档](https://huggingface.co/docs/peft/v0.17.0/en/developer_guides/quantization)

## 运行

在仓库根目录运行。先在训练机的独立 Python 环境安装匹配驱动的 CUDA PyTorch 和 `training/requirements.txt`。两组都需要原生 BF16 支持。使用同一个完整本地快照，可沿用项目已验证的 Skywork revision `fd958fef475f323f4e6b195930e3dd918485c668`。

```bash
python -m pip install -r training/requirements.txt
BASE=/path/to/Skywork-Reward-V2-Qwen3-4B
export HF_HUB_OFFLINE=1
export CUDA_VISIBLE_DEVICES=0

# 先分别确认模型加载、反向传播和适配器保存。冒烟只做 5 次优化器更新。
python -m training.train_scores --model-dir "$BASE" --mode lora --output-dir runs/score-lora-smoke --max-steps 5
python -m training.train_scores --model-dir "$BASE" --mode qlora --output-dir runs/score-qlora-smoke --max-steps 5

# 正式对照。两组使用默认的同一数据发布、种子和训练预算。
python -m training.train_scores --model-dir "$BASE" --mode lora --output-dir runs/score-lora-v1
python -m training.train_scores --model-dir "$BASE" --mode qlora --output-dir runs/score-qlora-v1
```

`--max-steps` 大于零时跳过 dev、test 指标和 epoch checkpoint，只保存冒烟适配器。正式运行每轮在 dev 上计算指标，以八维宏平均 MAE 最小的 checkpoint 为最佳。Trainer 恢复最佳 checkpoint 后保存 `adapter/`，其中包括 PEFT 权重、配置和 tokenizer。之后读取 test 文件并用相同预测公式评估。运行完成后 `run.json` 记录数据清单、提示词及代码哈希、底座配置哈希、训练参数和变换常数。 `metrics.json` 记录训练耗时、训练/验证/测试指标、最佳 checkpoint 和训练及评估期间的 PyTorch 峰值预留显存。峰值统计在底座加载后开始。

正式训练还默认每 100 次优化器更新保存一次。若运行中断，用原命令和同一个输出目录，追加 `--resume-from-checkpoint <输出目录>/checkpoints/checkpoint-N`。选择最近一个包含适配器、优化器、调度器、随机数和 Trainer 状态文件的检查点。恢复时会检查训练配置、输入哈希和依赖版本。恢复运行的耗时与峰值显存只覆盖这次进程，跨进程比较时需结合各次日志。

## 结果解读

主要指标是 test 八维宏平均 MAE，先在每维内对所有可评分候选求平均绝对误差，再对八个维度等权平均。逐维记录样本数、MAE、RMSE 和误差不超过 1 分的比例。常数基线用 train 的逐维中位数预测 dev/test，使用同样的 MAE 计算。两组正式配置应在首次查看 test 指标前冻结；后续调参使用 dev。

第一版以 test 宏平均 MAE 低于常数基线作为可学习信号，同时检查逐维误差，区分普遍改善与少数维度拉动。记录两种方法的误差、耗时和峰值显存，再评估量化的精度代价。若 test 未优于基线，记录为本轮未验证可行性。GPU 运行结果需实际执行上述命令后填写。

## 新 500 部作品的逐维细则 LoRA

新批次包含 188 部 WebNovel–起点配对作品及 312 部 17K 原创作品，每部固定 8 个英文候选。DeepSeek Flash 按冻结的人工评分细则与 WebNovel 参照标注。分区仍以作品组为单位，按约 80%／10%／10% 分配。两种作品来源均以 WebNovel 为目标市场。

`--prompt-profile full-rubric` 为每条输入附上该维度的判断标准、1–10 分锚点及边界案例。目标市场适配另外附上项目中的 WebNovel 题材参照。训练、验证、测试共用同一套输入，实际细则写入 `run.json` 的 `dimension_prompts`。输入长度上限默认 2,048 tokens，超限会报告作品、候选和维度。LoRA 从原始 Skywork 快照开始，使用一个共享适配器学习八项评分。

```bash
BATCH=data/processed/reward/title_scoring_followup_500_20261111
LABELS=data/processed/reward/deepseek_flash_preannotation_followup_500_20261111
SPLIT=data/processed/reward/deepseek_score_rm_followup_500_20261111

python -m scripts.preannotate_titles_deepseek --frozen-batch "$BATCH" \
  --count 500 --out "$LABELS" --workers 12 --max-new 500
python -m training.prepare_scores --source "$LABELS" \
  --catalog "$BATCH/request_inputs.jsonl" --output "$SPLIT"

# 将分区目录及 training/、两份评分细则文档放到 GPU 训练环境。
# BASE 指向原始 Skywork 模型快照。首次运行先验证 5 个优化器步骤。
python -m training.train_scores --mode lora --model-dir "$BASE" --data-dir "$SPLIT" \
  --prompt-profile full-rubric --output-dir runs/score-lora-followup-smoke --max-steps 5
python -m training.train_scores --mode lora --model-dir "$BASE" --data-dir "$SPLIT" \
  --prompt-profile full-rubric --output-dir runs/score-lora-followup
```

标注脚本按作品保存响应。若有失败项，重跑同一条标注命令会处理尚未完成的作品。新批次的作品和提示词同时发生了变化。若要估计完整细则带来的变化，需要在新批次的同一分区上比较 `compact` 与 `full-rubric`。
