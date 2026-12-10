# Qwen3-1.7B 首轮 200 步受控 GRPO 实验与评测报告

记录日期：2026-12-10。本实验在完成 `Qwen3-1.7B` 单标题 SFT 热启动（`sol_674`）的基础上，使用冻结的 Skywork 4B Pairwise RM（`skywork-4b-pairwise-v3-20261204`）开展首轮受控 GRPO 在线对齐，并在 500 部未见作品上完成 **未微调 vs SFT vs GRPO (200 steps)** 三方同口径离线评测。

> **解释边界说明**：本报告中的 RM 加权原始分与逐维分数均来自冻结的 Skywork 4B Pairwise RM（**教师弱标签**），用于检验在线策略优化是否有效且无明显奖励黑客或塌缩；**不等同于**独立人工单次可采用率、严重事实错误率或线上采纳/点击转化指标。真实编辑可采用率与严重事实错误率待 30 部开发作品独立人工盲评验证。

---

## 一、实验前置补齐：SFT 热启动 500 部未见作品 RM 基线补评

在 2026-12-09 的 SFT 评测中，因同卡 `skywork-rm` 服务不可用跳过了 RM 打分。本轮重启并验证 `skywork-rm`（`/readyz`）后，直接对已生成的 484 条有效 SFT 预测补跑七维 RM 评分（0 失败，耗时 `274.78s`，产物路径：`~/title-lab-deploy/runs/sft_qwen3_1.7b_sol_674_eval_500/{predictions_rm.jsonl,summary_rm.json}`）：

- **有效池 `weighted_raw` 均值**：未微调 `2.0559`（256 有效）→ SFT **`2.6393`**（484 有效，**+0.5834**）；
- **逐维表现**：SFT 大幅修复了格式（`51.2% → 96.8%`）与忠实度（`F`: `0.1043 → 2.7759`）、易记度（`D1`: `3.8941 → 5.3499`）与无冗余度（`C2`: `1.2554 → 3.3066`），但吸引力 `A` 从 `1.0477` 略降至 `0.7095`，为 GRPO（`A` 权重 25%）留出了清晰的优化空间。

---

## 二、GRPO 训练配置与单卡 16GB 显存实测

训练入口：[train_grpo.py](../training/train_grpo.py)（含 `gradient_checkpointing_kwargs={"use_reentrant": False}` 与 `dtype=torch.bfloat16` 修复，提交 `dd421d0`）、奖励模块：[grpo_reward.py](../training/grpo_reward.py)。

### 硬件与环境
- **GPU 服务器**：NVIDIA GeForce RTX 4060 Ti 16GB（Ubuntu WSL2），同卡常驻 `skywork-rm`（约 8.0 GB）；
- **虚拟环境**：`torch 2.14.1+cu130`、`transformers 4.57.6`、`peft 0.17.1`、`trl 0.24.0`（由 `0.23.1` 升级对齐 `training/requirements.txt`）；
- **单卡共存验证**：冒烟（`--micro-batch 2 --smoke`，2 steps）测得 GRPO 进程峰值 `5,613 MiB` allocated / `5,930 MiB` reserved，确认在 `--micro-batch 2` 下可与 BF16 Skywork 4B RM 稳定共存。

### 首轮受控实验超参数
- **初始策略 & KL 参照策略**：`~/title-lab-deploy/runs/sft_qwen3_1.7b_sol_674/merged`
- **训练数据**：`~/title-lab-deploy/grpo/default/train.jsonl`（3,110 部 `train` 作品，单方向 `default`，关闭思考模式）
- **采样与优化**：`num_generations = 8`、`prompts_per_step = 4`、`micro_batch = 2`、`max_prompt_length = 1024`、`max_completion_length = 32`、`beta = 0.04`、`lr = 1e-5`（线性衰减）、LoRA `r = 16, alpha = 32`（7 个线性层）
- **步数与保存**：`max_steps = 200`（`0.26 epoch`，800 组 / 6,400 条在线采样），每 50 步保存 checkpoint（`checkpoint-50/100/150/200` + `final/`）
- **奖励权重**：首轮业务权重 `F:10, GM:25, A:25, N:15, C1:10, D1:10, C2:5`（`D2:0`），格式失败记 `-1.0`，有效样本按七维组内胜率加权

---

## 三、200 步训练过程与曲线健康度

- **总耗时**：`4,642.05s`（约 **1 小时 17 分钟**，均速 `23.21 秒/步`）；
- **稳定性**：`Total RM failed groups = 0`（800/800 组全部正常评分），GRPO 进程峰值显存 `6,664.1 MiB` allocated / `9,562.0 MiB` reserved。

### 训练健康指标（按 50 步均值分桶）

| 阶段 | KL | Entropy | 格式错误率 | 组内去重有效数 | 零方差组率 | 平均字符数 | Grad Norm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Steps 1–50 | 0.0011 | 1.944 | 3.62% | 6.22 / 8 | 1.50% | 32.6 | 1.090 |
| Steps 51–100 | 0.0037 | 1.981 | 3.38% | 6.55 / 8 | 1.50% | 35.1 | 1.113 |
| Steps 101–150 | 0.0141 | 2.037 | 3.69% | 6.68 / 8 | 0.50% | 34.1 | 1.224 |
| Steps 151–200 | 0.0266 | 1.996 | 4.19% | 6.54 / 8 | 1.00% | 35.3 | 1.262 |

### 训练集在线采样原始 RM 走势（每 200 组，仅供参考）

| 阶段（每 200 组） | `weighted_raw` | `F` | `GM` | `A` | `N` | `D1` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Groups 1–200 | 2.5415 | 2.51 | 1.39 | 0.73 | 3.92 | 5.54 |
| Groups 201–400 | 2.5749 | 2.54 | 1.45 | 0.97 | 3.83 | 5.30 |
| Groups 401–600 | 2.5080 | 2.19 | 1.33 | 0.89 | 3.92 | 5.34 |
| Groups 601–800 | **2.7431** | 2.48 | **1.54** | **1.31** | **4.00** | 5.39 |

全程 KL 平滑可控（终点 `0.0266`）、Entropy 稳定在 `~2.0`、零方差组率仅 `0.5%–1.5%`、平均标题长度维持在 `32.6–35.3` 字符，未观察到熵塌缩或长度作弊。

---

## 四、500 部未见作品三方受控评测（`baseline_unseen_500_20261208`）

将 `final/` LoRA 合并导出至 `~/title-lab-deploy/runs/grpo_qwen3_1.7b_sft_sol674_200steps/merged`，在完全相同的 500 部未见作品与贪心解码（`temperature=0.0, max_new_tokens=32, batch_size=8`）下评测：

### 1. 全有效池三方对比

| 指标 | 未微调 `Qwen3-1.7B` | SFT (`sol_674`) | GRPO (`200 steps`) | GRPO vs SFT |
| --- | ---: | ---: | ---: | ---: |
| **格式有效率** | 51.2% (256/500) | 96.8% (484/500) | **96.8% (484/500)** | 持平 |
| **失败分布** | `cjk`:242, `too_long`:2 | `cjk`:14, `too_long`:2 | `cjk`:13, `too_long`:3 | 基本持平 |
| **唯一有效标题数 / 重复率** | 256 / 0.0% | 484 / 0.0% | **484 / 0.0%** | 无模板塌缩 |
| **词数（均值 / 中位数 / p95）** | 7.58 / 8.0 / 12.0 | 6.30 / 6.0 / 11.0 | 6.69 / 6.0 / 11.85 | +0.39 词 |
| **字符数（均值 / 中位数 / p95）** | 43.91 / 44.0 / 71.0 | 34.77 / 33.0 / 61.85 | 36.61 / 34.0 / 63.0 | +1.84 字符 |
| **RM 加权原始分 (`weighted_raw`)** | 2.0559 (n=256) | 2.6393 (n=484) | **2.7560 (n=484)** | **+0.1167** |
| **生成耗时 / 吞吐** | 95.26s / 5.25 部/s | 87.59s / 5.71 部/s | **83.85s / 5.96 部/s** | 延迟持平 |

### 2. SFT vs GRPO 严格逐作品配对统计（共同有效 479 部）

在 SFT 与 GRPO 均输出有效标题的 **479 部** 作品上（另有 SFT 独有有效 5 部、GRPO 独有有效 5 部）：

- **配对加权分提升（GRPO − SFT）**：均值 **`+0.1089`**，作品级 bootstrap（2,000 次重采样）**95% 置信区间 `[+0.0514, +0.1713]`**；
- **标题改变与胜率**：479 部中有 **227 部（47.4%）** 标题发生变化；在这 227 部变化作品中，**GRPO 胜 141 部（62.1%）vs 负 86 部（37.9%）**，平均增益 **`+0.2298`**；
- **逐维配对变化（GRPO − SFT，n=479）**：

| 维度 | 权重 | SFT 均值 (全池) | GRPO 均值 (全池) | 严格配对差值 (n=479) | 变化解读 |
| --- | ---: | ---: | ---: | ---: | --- |
| `A` 吸引力 | 25% | 0.7095 | 1.0418 | **`+0.3148`** | 核心收益项，拉回 SFT 下降的吸引力 |
| `GM` 题材平台适配 | 25% | 1.7494 | 1.9040 | **`+0.1582`** | 显著提升，更贴近 WebNovel 表达 |
| `C1` 首读明确度 | 10% | 4.6096 | 4.7606 | **`+0.1425`** | 关系/动作更明确 |
| `F` 语义忠实 | 10% | 2.7759 | 2.8409 | **`+0.0760`** | 未因追求吸引力而牺牲忠实度 |
| `N` 英文自然度 | 15% | 3.9049 | 3.9053 | `-0.0133` | 基本持平 |
| `D1` 易记度 | 10% | 5.3499 | 5.2262 | `-0.1394` | 随句式变完整略有回落 |
| `C2` 无冗余度 | 5% | 3.3066 | 3.0187 | `-0.3045` | 与平均词数 +0.39 一致 |

---

## 五、定性抽检（Top 5 提升与 Top 5 退化）

### 提升最大样例（GRPO > SFT）
1. 《带着仓库到大明》（`+3.647`）：`A Warehouse to the Ming` → **`I Bring a Warehouse to the Ming Dynasty`**
2. 《从武王伐纣开始建立千年世家》（`+3.243`）：`The First Dynasty of a Thousand Years: Starting with the Warring States` → **`I Start My Dynasty with the Fall of the Shang`**（修正朝代史实错误）
3. 《开局中世纪，正在十字军东征》（`+2.982`）：`The Medieval Age Begins: Crusading` → **`I Start in the Middle Ages, and the Crusades Are Just Beginning`**
4. 《时停五百年》（`+2.809`）：`Fifty Years in a Game` → **`Time Stopped for Five Hundred Years`**
5. 《长生大秦》（`+2.569`）：`Longevity in Qin` → **`The Immortal Qin Dynasty`**

### 退化最大样例（GRPO < SFT，暴露待改进弱点）
1. 《我在大宋做台谏官》（`-2.299`）：`I Am a Censor in the Song Dynasty` → `I Am a Chancellor in the Song Dynasty`（官职漂移）
2. 《重生：开局逮到高冷校花超市偷窃》（`-1.913`）：`Reborn: I Catch the Cold-Cut Girl Stealing in the Supermarket` → `I Got the Cold Protagonist of the School Store Stealing`
3. 《人在吞噬，软饭硬吃证永恒》（`-1.887`）：`I Eat, I Live, I Win` → `I Eat, I Live, I Win: The Eternal Proof of Soft Food, Hard Eating`（冗长直译）
4. 《半小时漫画中国哲学史（套装全2册）》（`-1.836`）：`A Half-Hour Cartoon History of Chinese Philosophy` → `A Half-Hour Cartoon Chinese Philosophy History (Set of Two)`（带入出版括号）
5. 《半岛娱乐从请回答1988开始》（`-1.816`）：`The Peninsula Showbiz Starts with 1988` → `Korea’s Showbiz Starts with the 1988 Showbiz Showdown`

---

## 六、产物路径与后续行动

### GPU 服务器产物路径
- SFT 500 部 RM 补评：`~/title-lab-deploy/runs/sft_qwen3_1.7b_sol_674_eval_500/{predictions_rm.jsonl,summary_rm.json}`
- GRPO 冒烟：`~/title-lab-deploy/runs/grpo-smoke-sft/`
- GRPO 200 步训练产物：`~/title-lab-deploy/runs/grpo_qwen3_1.7b_sft_sol674_200steps/{checkpoint-50,checkpoint-100,checkpoint-150,checkpoint-200,final,merged,rewards.jsonl,run_manifest.json,train.log}`
- GRPO 200 步 500 部评测：`~/title-lab-deploy/runs/grpo_qwen3_1.7b_sft_sol674_200steps_eval_500/{predictions.jsonl,summary.json}`

### 后续行动
1. **30 部开发作品独立人工盲评**：隐藏模型来源与 RM 分数，比较未微调 vs SFT vs GRPO 的单次可采用率、胜/平/负与严重事实错误率，验证 RM 增益是否转化为真实编辑可采用率。
2. **训练规模与检查点消融（可选）**：当前 200 步仅覆盖 `0.26 epoch`、KL 仅 `0.0266`，后续可对比 `checkpoint-100 / 200 / 500` 的收益与过优化拐点。
