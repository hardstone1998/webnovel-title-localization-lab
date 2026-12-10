# 平台奖励模型 120 部作品试验执行记录

日期：2026-10-22。目标是先获得能区分“标题有效性”与“平台风格偏好”的盲评数据；本批标题均未分配 chosen/rejected 标签，也未训练奖励模型。

## 作品选择

基于修复后的 `data/processed/reward/platform_inventory_20261017/official/`，确定 WebNovel 60 部、TapRead 60 部。两个平台各抽取 Urban 18、Fantasy 18、Eastern/Xianxia 16、Games 4、Sci-fi 4。选择脚本与随机排序种子固定在 `scripts/prepare_platform_rm_pilot.py`，结果和输入哈希见 `data/processed/reward/platform_rm_pilot_20261022/selection_manifest.json`。当前合格候选池分别有 WebNovel 110 条、TapRead 424 条。

选择时排除了有简介复核信号、冻结标题精确重合、过短简介、乱码替换字符和重复规范化官方标题的记录。`works.jsonl` 保留官方 URL、标题、修复后简介、原题材、题材层、原始缓存哈希及当前简介哈希。作品实体/别名与题材可比性尚待人工复核，不设训练 split、不称为训练数据。`work_review.csv` 供人工检查；其中 6 条因 Games/Sci-fi/Xianxia 与其他类型标签混用而优先复核。尤其不能把 WebNovel 的 Eastern 与 TapRead 的 Xianxia 当作严格等价类型。

## 候选生成与服务器

使用相同的当前简介、原题材和 `platform-rm-pilot-two-strategies-v1` 提示词，每个模型按“核心卖点”与“中心冲突”两种策略各生成 2 个标题。完整官方标题自引用从生成输入中遮蔽；检查 120 条输入，没有完整官方标题泄漏。标题只是未标注候选；生成器身份不进入未来 RM 的输入。

Qwen `qwen3-title-candidates-v1` 已为 120 部作品全部成功生成 480 个候选。模型摘要为 `a819a431268bfae5a0ce426995f3391c982d7ea5fe6ac019da97a925c6f3f5d8`；详细文件哈希见 `qwen_generation_manifest.json`。所有请求一次成功，生成时间中位数约 1.59 秒，输入均未触发 6,500 字符上限。旧 TapRead Qwen 候选没有被并入这批新候选。Qwen 随后通过 Ollama `keep_alive=0` 卸载，`/api/ps` 返回空列表；服务仍保持运行。

第二个模型选择独立于 Qwen 家族的 `llama3.1:8b-instruct-q4_K_M`。该 Ollama 标签约 4.9 GB，适合先在已核实的 16 GB GPU 上顺序运行。选择目的在于增加候选来源，而不是假设它已学会 WebNovel 或 TapRead 风格。安装进度和实际运行结果须以 Ollama 的模型列表、摘要和推理测试为准。[Ollama 模型目录](https://ollama.com/library/llama3.1/tags)。

Llama 权重已下载完成，`ollama list` 显示 `llama3.1:8b-instruct-q4_K_M`、模型 ID `46e0c10c039e`；下载退出码为 0。服务器网络下载较慢，因此使用独立于 SSH 会话的后台 `ollama pull`。日志和退出码分别写入 `~/title-lab-deploy/pilot-20261022/llama-pull.log`、`llama-pull.exit`。

已将选择清单和生成脚本上传到同一服务器目录，并核对 SHA256 与本地一致。`remote_platform_rm_pilot_batch.sh` 在 `llama-pull.exit=0` 后先对两平台各试 2 部，再续跑全部 120 部。批次退出码为 0，`batch.log` 的完整性检查通过；服务器端和取回本地的 Llama JSON 文件均为 120 个，共 480 个 Llama 候选。当前 `ollama ps` 为空，模型没有继续占用推理会话。

## 当前结果与下一步

已运行 `scripts/assemble_platform_rm_pilot.py`，得到每部 1 个官方标题、4 个 Qwen、4 个 Llama，共 1,080 个未标注候选。`review_prep/validity_review.csv` 隐藏官方/生成器身份，`review_key.private.jsonl` 单独保存映射；`manifest.json` 记录输入与输出哈希。下一步先完成作品实体、题材可比性复核和标题有效性标注，再从双方有效的候选中每部选择 4–6 对有信息量的比较，标平台风格偏好。不能预设官方或任一模型标题必胜；当前仍无偏好标签，也未训练奖励模型。

后续已对全部 1,080 条标题进行两模型来源盲化的**辅助有效性初判**，并生成逐条查看页及优先人工复核队列；结果与明显的来源偏差见 `reports/platform_rm_validity_review_20261022.md`。原人工有效性栏仍为空，初判不能代替人工裁决或直接用作训练标签。
