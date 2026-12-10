# Skywork 4B 双奖励模型

[回归与 Pairwise 对照报告](../reports/skywork_v3_20261204/README.md) · [原始底座与 DeepSeek 复评报告](../reports/skywork_v3_20261204/extended.md)

## 数据准备

在项目根目录运行 `python experiments/webnovel-dimension-scoring/merge_v3.py`，合并本地各批 DeepSeek 评分与 C2、D2 正反排序结果，生成 `data/processed/reward/dimension_v3_3888_20261203/`。随后运行 `python experiments/webnovel-dimension-scoring/split_v3.py`，按作品防泄漏组划分训练、验证和测试集，并生成 `data/processed/reward/dimension_v3_split_20261204.zip`。划分需要 NumPy、本地 E5 权重和 Skywork tokenizer，以及脚本列出的书目与历史曝光记录。训练启动脚本校验本次使用的压缩包 SHA256。

## 训练与预测

在独立运行目录放入 v3_rm.py、v3_report.py、v3_run.sh，将 dimension_v3_split_20261204.zip 复制为 data.zip 并解压至 data/。设置 SKYWORK 指向原始 Skywork 4B 权重目录，PYTHON 指向安装了运行依赖的解释器。执行 `bash v3_run.sh`。只在相同数据、代码、权重和配置下复用目录。每 100 步保存优化器和可训练权重，重跑时从最近断点继续。完成后 status 为 0，结果在 results.tgz。报告可用 `python v3_report.py` 从预测重新生成。

训练、验证、测试分别为 3110、389、389 部。两个模型分别加载原始奖励头。BF16 底座冻结，q_proj 和 v_proj 使用秩 8、alpha 16、无 dropout 的 LoRA，同时训练 score。随机种子 20261204，固定一轮，按作品与维度组成组，随机打乱后每 8 组更新一次，末批保留。每步对实际评分或偏好对取均值。AdamW 峰值学习率 2e-5，前 3% 线性预热，随后线性衰减，权重衰减 0.01，梯度范数上限 1。两套模型均冻结后才预测验证集和测试集。

回归使用 147863 条评分，以 (分数 − 5.5) / 2 为目标最小化均方误差。推理时乘 2 加 5.5。Pairwise 使用 483258 对偏好，最小化 softplus(负例奖励 − 正例奖励)。奖励用于同一提示下排序，未校准为绝对分。C2、D2 没有整数监督，只报告 Pairwise。两套训练覆盖的维度和有效更新次数不同。

模型只读用户提示和英文候选。相同提示下按候选编号排序，复用共同 token 前缀，每条分支仅能看前缀与自身历史，使用原位置编号，在各自末 token 取奖励。验证集检查独立输入与合并输入的数值差异，并扰动首个分支检查其他分支是否保持不变。预测文件每行为 [作品、维度、防泄漏组、候选编号到原始输出的映射]。部署时用相同底座、聊天模板和对应 adapter。跨作品、跨维度的 Pairwise 原始数值不可直接比较。

## 原始底座、独立复评与列表指标

在项目根目录运行 `python training/v3_rank_inputs.py`，将产物 rank_inputs/ 和新版 v3_rm.py 放到服务器原运行目录。对 dev 和 test 各执行 `python v3_rm.py base SPLIT`，再对 base、pair 各执行 `python v3_rm.py MODEL SPLIT rank_lists`。将预测按原相对目录复制回 artifacts/skywork_v3_20261204/。C2 和 D2 的成对指标沿用原有效对预测，列表指标使用完整八候选推理。两次推理的 BF16 分组可能导致细微差异。

`python training/v3_repeat.py` 离线核对测试集与第一轮请求。加 `--submit` 会调用 DeepSeek 并产生费用，默认在北京时间 18 点至次日 9 点提交，复用新一轮独立目录内的断点。D2 复用原证据卡。新响应和原响应以不同 ID 核对。

在项目根目录执行 `python training/v3_extended.py`，然后执行 `python training/v3_extended_report.py`，生成 extended/ 下的分维度报告、逐作品指标与教师复现统计。
