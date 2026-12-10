# 双平台标题风格 RM：待标注数据格式

本轮目标为同时学习 WebNovel、TapRead 的标题命名偏好。模型：`Skywork/Skywork-Reward-V2-Qwen3-4B`。rubric、人工标签和作品分区尚待确定。数据目录为 `data/processed/reward/dual_platform_rm_v1_20261022/`，所有偏好为空，不作为已发布训练集。

## 文件与用途

| 文件 | 数量 | 用途 |
| --- | ---: | --- |
| `scoring_inputs.jsonl` | 1,080 | 单标题评分输入；`messages` 只有 user 语境和 assistant 标题；`sample_id` 仅作关联 |
| `annotation/validity.jsonl` | 1,080 | 有效性盲标模板，validity/evidence/reviewer/rubric_version 全空 |
| `annotation/pair_pool.jsonl` | 4,316 | 同作品不重复标题的所有潜在比较，A/B 顺序及记录顺序已随机化；不是 4,316 对偏好标签 |
| `audit/candidate_sources.private.jsonl` | 1,080 | 官方/生成器来源，只用于事后审计 |
| `audit/works.jsonl` | 120 | 简介、题材、来源与原始作品状态 |
| `format_contract.json` | 1 | 训练格式和发布条件；rubric_version=null、training_pairs=0 |
| `manifest.json` | 1 | 数量及 SHA256，路径可跨 Windows/Linux 读取 |

每平台 60 部、540 个标题，每部官方 1 个、Qwen 4 个、Llama 4 个。旧“官方胜 Qwen”的弱标签没有并入。现有模型辅助有效性初判也没有填入人工标签栏。

## 模型输入与偏好发布

`user` 文本暂含 Target platform、Genre、Synopsis 和只返回标题的任务要求；`assistant` 只有标题。使用模型原有聊天模板，不加 system 消息。该任务模板是格式占位，rubric 冻结后须一并固定版本。原始题材标签保留作信息；作品实体、系列与题材仍需复核。候选来源、是否官方、URL、reviewer 和文件名不进入模型输入。

正式 RewardTrainer 文件只保留 `chosen` 和 `rejected` 两个对话列表。两侧 user 内容完全相同，assistant 分别为人工偏好标题和另一个同样有效的标题。trace ID、work/group/split、平台、标注来源另存关联元数据。只有人工确认双方有效、偏好 A/B、rubric/reviewer/evidence 完整且作品组分区通过检查，才可导出。tie、both_bad、insufficient_context 均不硬拆成二元偏好。

`audit/works.jsonl.platform` 表示作品来源平台。本版 `pair_pool.platform` 表示初始目标平台，暂与作品来源相同。后续若给同一作品标注两种目标风格，必须另存 `source_platform` 与 `target_platform`，并按 `(pair_id, target_platform, rubric_version)` 建立判断 ID。不能因作品来自某平台就把其官方标题当成偏好赢家。为验证模型是否使用平台条件，建议在相同语境和相同标题对下分别标两平台偏好；若双方没有可辨差异，应允许 tie。

4,316 是完整可选池。rubric 确定后从每部中选择约 4–6 对有信息量的比较，覆盖同模型、跨模型和无官方标题的比较。先按实体/别名/系列分组，再划 train/dev；独立评估另补新作品。当前不生成 train/dev 文件，避免未标注样本误入训练。

导出脚本：`scripts/prepare_dual_platform_rm.py`；配置草案：`configs/platform_rm.skywork4b.draft.json`。格式专项测试检查同名比较排除、来源隔离及空标签保留。服务器安装目录：`~/title-lab-deploy/rm-skywork4b-20261022/`；其中 `data/` 已与本地哈希一致。
