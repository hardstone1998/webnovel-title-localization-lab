# WebNovel 奖励模型：来源数据预训练试验

日期：2026-10-17。最终目标是 WebNovel；TapRead / Wuxiaworld 数据用于来源域预训练。

## 当前数据与实际完成的训练

采用 `data/processed/reward/catalog_rm_v2/training_release/training/` 中的
`train.jsonl` 和 `dev.jsonl`，不混入 all 版本、baseline_training、参考池或人工复核队列。
训练 4,866 对 / 1,260 部作品；开发 568 对 / 142 部作品。
训练对中 TapRead 占 83.37%，Wuxiaworld 占 16.63%。

校验通过：两个文件的 SHA256 与发布 manifest 一致，work_id、group_id、pair_id
跨集合无交集，规范化后的候选标题跨集合无交集，prompt 平台与 metadata 一致。
冻结标题仅由脚本读取用于精确重合排除，没有展示或分析冻结样本、没有用冻结测试选模型。来源域冻结排除继承原始发布流程；本次未重新验证
跨作品别名、系列关系或远程来源真实性。

已完成三个 CPU 稀疏线性奖励模型训练，而非 Transformer 微调。
模型输出单标题实数奖励，优化 `-log sigmoid(r(chosen)-r(rejected))`。
AdaGrad，学习率 0.08，8 epochs，seed 20261017；按训练集平台和作品逆频率加权，
使每个平台总权重相同、平台内每部作品总权重相同。以开发集 group-macro 一致率选 epoch，
平局选更早 epoch；三个模型均选到第 7 epoch。

输入特征只取候选标题，平台模型额外读取 prompt 的 Platform 字段。
metadata 仅用于审计、分组和训练权重；不进入打分特征。
本轮模型不理解简介，不具备情节忠实度判断能力，不作为线上最终排序器。

| 模型 | 开发集成对一致率 | TapRead | Wuxiaworld | 按作品组平均一致率及 95% 区间 |
|---|---:|---:|---:|---|
| 较短标题优先，无训练 | 44.89% | 41.07% | 64.67% | 44.48% [38.09%, 51.00%] |
| 长度、标点等结构特征 | 57.48% | 54.94% | 70.65% | 57.16% [51.51%, 63.69%] |
| 结构 + 单词 / 相邻词 | 93.49% | 94.75% | 86.96% | 93.25% [90.15%, 95.80%] |
| 上述特征 + 平台交互 | 92.43% | 93.28% | 88.04% | 92.15% [88.50%, 95.07%] |

平分计 0.5。区间来自开发集作品组 bootstrap 1,000 次，仅作探索性描述，
未校正开发集 checkpoint 选择偏差。两个平台开发对数分别为 476 和 92。
平台交互未改善总体一致率，不能据此证明平台条件学习有效或无效。

训练脚本：`scripts/train_platform_reward_baseline.py`。
本地模型、逐 epoch 指标及哈希：`artifacts/platform_reward_baseline_20261017/`。
三个模型分别保存为 `structure_model.json`、`lexical_model.json`、`platform_model.json`。

复现（每次使用新目录）：

```powershell
.venv/Scripts/python.exe scripts/train_platform_reward_baseline.py --output-dir artifacts/platform_reward_baseline_repeat
```

推理接口是脚本中的 `score(model, prompt, title)`，model 为加载的模型 JSON。
同一输入上下文中比较分数高低；分数不是 0–100 质量分，也不是校准后的成功概率。
平台交互仅训练过 tapread / wuxiaworld；不可将 WebNovel 输入结果解释为目标平台奖励。

新增及相关数据测试共 11 项通过，包括梯度方向、成对反对称性、重复训练一致性、
metadata 隔离、哈希损坏及跨集合泄漏拒绝。默认临时目录存在 Windows 权限问题，
测试改用 `--basetemp artifacts/reward_test_tmp_20261017` 后通过。

## 为什么现在不能把高分解释为学会 WebNovel

所有 chosen 是官方标题，所有 rejected 来自同一 Qwen 生成设置。
词汇模型已达 93.49%，说明无需理解故事也可以大量复现弱标签。
高正权重包含 my / luna / mated / alpha，高负权重包含 betrayal / secrets / heart。
这提示题材或生成器措辞可能提供捷径，并非因果证明，也不能将这些词变成通用禁用词。
下一轮应验证对新生成器、长度相近候选、相同题材以及候选对候选的泛化。

此外 1,208 部作品的 RM 简介经过修复而候选复用旧上下文；这一事实已有来源记录，
不能将复用理解为已复核语义正确。446 部无英文官方锚点作品和 92 部待复核作品
不自动补成偏好标签，41 部原排除作品继续排除。

## 接下来处理数据的顺序

1. 保留 v2 原始数据及 split，作为独立 source-domain 数据集。不要为提高分数重新随机拆分。
   对神经模型另生成派生输入：平台、题材、简介、候选标题；去掉“同时判断忠实度”等混合任务指令，
   明确为平台命名偏好。相同作品的 chosen / rejected 共用完全相同上下文。
2. 建立 WebNovel 来源集，保存作品 ID、官方 URL、采集时间、标题、完整简介、题材、语言及作者/系列线索。
   已核查 `data/external/official_novel_metadata/normalized/webnovel.jsonl`：120 条、120 个唯一
   source_id，全部有至少 40 字符的简介，规范化标题与冻结标题/别名的精确重合数为 0。
   这仅是结构和精确标题检查，不代表语义质量、系列独立性或偏好标签已经验证。
   优先复用这批官方缓存，核对原始哈希、简介完整性、别名和系列，再建立偏好对；
   不能把小说中英标题对直接当成风格偏好。可逐步扩至约 300 部作品的小规模可行性集，
   最终数量由学习曲线决定。
3. 在目标平台生成候选前，按作品 / 别名 / 系列 / 近重复简介分组，固定 train/dev/独立评估分区。
   已被观察和用于开发的数据只能进入 train/dev。另建未触碰的目标平台风格评估集；原 100 条冻结
   标题对应集缺少简介，不足以承担故事条件下的风格评估。
4. 每部作品用至少两个生成器或明显不同的生成策略，保留自然、忠实且长度分布接近官方标题的候选。
   先过滤情节错误，再标风格偏好；盲评允许 tie / both_bad / insufficient_context。
   官方标题优先只保留为 weak label，独立保存 confidence、label_source、generator。
   加入候选对候选的人工偏好，避免“官方来源识别”成为唯一任务。
5. 预先定义关键诊断切片：同长度、同题材、新生成器、官方锚点对候选、候选对候选。
   统计两侧标题长度、词汇、重复、来源平台和复用上下文占比；修复后需复核或重新生成的样本独立标记。

## 神经奖励模型训练方案（尚未执行）

本机 GPU 为 MX450 2GB；项目 `.venv` 没有神经训练依赖。系统 Anaconda 有 torch、
transformers，但这不等于已具备验证过的训练环境。文档记载另有 RTX 4060 Ti 16GB 服务器，
本轮没有连接或核实其状态。GGUF / Ollama 推理模型不能直接作为标准 Transformers 可训练权重。

建议先用可获得的、小型预训练 Transformer 编码器加 scalar reward head，或小型 decoder
加 scalar head / LoRA；在训练机核实权重、许可证、依赖版本及显存之后固定具体模型。
先做几十对数据的过拟合和保存/重载 smoke test，再跑正式试验。

- 阶段 A：v2 来源域弱偏好预训练，与本报告轻量模型在同 split 比较。
- 阶段 B：WebNovel train 上适配，WebNovel dev 选择 checkpoint；源域混合比例只在 dev 上决定。
- 对照：相同底座直接用 WebNovel 训练、来源域预训练后适配、仅来源域训练；保持目标训练预算一致。
- 损失：Bradley–Terry 成对损失。弱标签与人工标签分开记录；类别均衡仅从 train 计算。
- 输入长度处理：候选完整保留、只截断公共简介，并记录截断比例；不要截掉结尾标题。
- 评估：主要看独立人工偏好一致率及作品组区间；弱官方一致率仅作诊断。
  另报新生成器切片、Top-K 可接受率和忠实度错误率。确定模型后才打开独立测试集。

对应算法和神经训练接口参考 [TRL Reward Modeling](https://huggingface.co/docs/trl/reward_trainer)。
使用时锁定依赖版本，并核对该版本的 prompt/chosen/rejected 格式，避免不同版本数据接口混用。

当前结论：来源域轻量奖励训练已跑通；WebNovel 数据整理、目标平台适配及神经奖励模型微调仍待执行。
不得把本轮 93.49% 称为 WebNovel 风格准确率或读者偏好准确率。
