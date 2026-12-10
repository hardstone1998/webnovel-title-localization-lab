# Skywork-Reward-V2-Qwen3-8B：服务器与平台标题数据可行性评估

日期：2026-10-22。目标是 WebNovel 标题风格奖励模型；TapRead 是辅助域。本文是只读评估和初训方案，未下载 Skywork 权重、安装训练环境或启动训练。

## 结论

RTX 4060 Ti 16GB 适合尝试 **4-bit QLoRA 微调及量化推理** Skywork-Reward-V2-Qwen3-8B；不适合在单卡上做 8B BF16 全参数训练。实际训练峰值显存尚未测量，能否稳定跑通须以指定长度的前向、反向、保存和重载 smoke test 为准。数据目前不能用作目标平台的监督式风格训练：120 部作品、1,080 个标题有模型辅助有效性初判，但人工有效性与风格偏好均为空。

## 服务器实测与模型约束

- 2026-10-22 只读 SSH 核验：`<user>@<gpu-host>:2222` 是 WSL2 主机 `<wsl2-host>`；GPU 为 RTX 4060 Ti，显存 16,380 MiB，检查时使用 536 MiB；`ollama ps` 为空；用户目录所在文件系统可用约 903 GB。当前占用只代表检查瞬间。
- 默认 `python3` 为 3.14.4；未检出 `python3.11`、`python3.12`、conda 或系统 `python3 -m pip`。因此没有证据表明 PyTorch、Transformers、TRL、PEFT、bitsandbytes 已配置好。需创建经过兼容性验证的独立 Python 环境，锁定依赖版本，再做 CUDA 检查。
- 官方模型是 `Qwen3ForSequenceClassification`，已有标量 `score.weight`，不是生成式 Qwen/Ollama GGUF。官方权重文件索引合计 15,136,819,200 字节，约 14.10 GiB；BF16 权重几乎吃满单卡显存，训练还需激活、梯度、优化器和 CUDA 工作区。不能把目前 Ollama 的 Qwen 或 Llama 模型文件当作 Skywork 可训练权重。
- 单卡方案：HF Transformers 加载原版 Skywork 权重并以 bitsandbytes NF4 量化，PEFT LoRA/QLoRA 仅训练适配器；保留/按实验配置训练已有 `score` 头。首测 `max_length=512`，不足再试 768；每设备 1 对、梯度累积 8–16、梯度检查点、BF16 计算（以实际 CUDA/torch 支持检查为准）。若 OOM，先降长度/LoRA rank 或顺序计算 chosen/rejected；不要把 CPU offload 当作与单卡速度相同。
- 部署形式优先为离线批量评分器：输入同一作品的语境、目标平台和一个标题，返回标量，再在同作品有效候选内排序。量化模型和 LoRA 适配器一起通过 Transformers/PEFT 加载；推理也须测显存和延迟。Skywork 模型卡未提供 Ollama 部署路径，不能预设可直接 `ollama run`。与 Ollama 生成模型顺序占用 GPU。

## 数据盘点

| 数据 | 当前状态 | 可用于什么 |
| --- | --- | --- |
| 120 部试验作品 | WebNovel 60、TapRead 60；每部官方 1、Qwen 4、Llama 4，共 1,080 标题；作品 `training_ready=false`、`split=null` | 盲标候选池和零样本基线；尚不是训练集 |
| 标题有效性 | 模型辅助初判 valid 665、uncertain 403、invalid 12；两模型一致率 66.02%；1,080 个 `human_validity` 全空 | 人工优先复核队列，不作金标签；12 条共同“无效”经非盲复查没有确认的直接冲突 |
| 标题风格偏好 | 目前 0 对人工 chosen/rejected；未有 tie/不足信息裁决 | 不能训练目标风格 RM |
| 旧来源域 v2 | train 4,866 对/1,260 部，dev 568 对/142 部；TapRead/Wuxiaworld，官方固定为 chosen、同一 Qwen 设置固定为 rejected | 弱标签消融或来源域预训练；不能作 WebNovel 风格成绩 |

当前 120 部简介长度中位数约 716 字符、90 分位约 1,180、最长 2,065；标题条件输入通常远低于 Skywork 模型卡推荐的 16,384-token 上限，但应以 **实际 tokenizer** 统计分布。固定模板要让目标平台、题材、简介在两个候选侧完全相同，只在最后的标题处不同。源作品 URL、官方身份、生成器、label_source 均不进入模型输入。旧 v2 prompt 混合了忠实度、自然度和平台适配度，不适合原样用来训练“只比较风格”的阶段。

数据风险：官方标题并不自动更优；当前模型辅助判定的官方标题有效率异常低。旧弱标签的词汇 CPU 模型在旧 dev 可达 93.49%，表明识别“官方 vs 单一 Qwen”的捷径很强。试验集虽然已有两模型候选，但如果偏好对仍总让官方赢，也会复制同样问题。要加入 Qwen 对 Qwen、Llama 对 Llama、跨模型以及没有官方标题的有效标题对；按作品控制权重，并单独留出未见生成器评估。

## 初训顺序与门槛

1. **先锁数据和规则。** 对 20–30 部作品做双人盲标校准，修订有效性 rubric；接着人工处理 471 条优先队列并盲抽双模型“有效”条目。无效须有明确剧情冲突或严重语言错误证据；简介不足记 uncertain，不强制作为负例。实体/别名/系列、6 条题材混用及简介复核先解决，再按作品组划 train/dev。独立目标测试优先取后续新增、未参与开发的 WebNovel 作品。
2. **单独处理有效性。** 建立可复核的 valid/invalid/uncertain 标注，补充经人工验证的“硬负例”（例如人物关系、身份、能力设定被改错），也保留真实有效但风格较弱的标题。先做规则/现有验证器和小模型基线；Skywork 的单一标量奖励本身不是三分类有效性判断器。未确认的 uncertain 不进入二元有效性训练或风格对。
3. **构造风格偏好。** 只在同一作品、同一目标平台、双方均有效且语境充分时盲评 4–6 对有信息量的比较，允许 A/B/tie/不足信息。全 120 部的上限量级为约 480–720 对，其中 WebNovel 只有约 240–360 对；剔除无效、tie 和校准/开发分区后训练对会更少。第一轮只做可行性试验，不以此宣称训练成熟。记录来源身份供审计，不让模型看到。
4. **先测原模型。** 用相同的提示模板在人工 dev 上测未微调 Skywork-8B、可部署的 Skywork-4B 和现有词汇基线；检查标题长度偏好、官方偏好、Qwen/Llama 来源偏好、同模型配对和严重事实错误。原模型在通用偏好基准的分数不能替代本任务测量。
5. **环境与显存 smoke test。** 新建兼容 Python 环境，固定模型 revision、Transformers/TRL/PEFT/bitsandbytes/torch 版本；验证 `AutoModelForSequenceClassification` 加载的是现有 score 头。先对 2–4 条人工风格对运行前向、反向、保存/重载，记录 `torch.cuda.max_memory_reserved()`、耗时、loss 和重载分数。预处理后审计 tokenize 长度：当前 TRL `RewardConfig.max_length` 对超长样本会过滤，必须先截断公共简介并保证标题完整，不能悄悄丢样本。
6. **小规模训练。** 先只用 WebNovel 人工风格对做 LoRA（如 rank 8/16、学习率从 1e-5 至 5e-5 形成小网格、1–3 epoch、每设备 1 对、梯度累积 8–16）；dev 只选 checkpoint，不动独立测试。再以相同目标域预算比较 WebNovel+TapRead 联训、TapRead→WebNovel 适配，以及单独加入旧官方胜 Qwen 弱标签的消融。训练与评分分别记录模型/数据/代码哈希和随机种子。
7. **验收后才服务化。** 主要看未见 WebNovel 作品的人类偏好成对一致率、按作品 bootstrap 区间、有效候选 Top-1 可接受率；同时报告无官方锚点、同生成器、未见生成器、标题长度相近和译作/原创切片。若收益只出现在“官方 vs Qwen”，继续改数据，不部署为平台风格判断器。服务化需验证冷启动、单标题延迟、批评分吞吐及与生成模型切换的显存占用。

## 来源

- [Skywork 模型卡与推荐用法](https://huggingface.co/Skywork/Skywork-Reward-V2-Qwen3-8B)
- [Skywork 权重索引与标量头](https://huggingface.co/Skywork/Skywork-Reward-V2-Qwen3-8B/blob/main/model.safetensors.index.json)
- [TRL RewardTrainer 数据格式及 BT 损失](https://huggingface.co/docs/trl/reward_trainer)
- [PEFT 4-bit QLoRA 指南](https://huggingface.co/docs/peft/developer_guides/quantization)
- [bitsandbytes 硬件兼容性](https://huggingface.co/docs/transformers/quantization/bitsandbytes)
- 本项目：`reports/platform_rm_validity_review_20261022.md`、`reports/platform_reward_pretraining_20261017.md`、`docs/platform_reward_model_implementation_plan.md`。
