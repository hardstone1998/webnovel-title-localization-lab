# 英文网文书名单维评分

本实验由主项目 Git 管理，代码和数据位于 `experiments/webnovel-dimension-scoring/`。运行需要 Python 3.10 以上版本，使用标准库、目录内的固定数据和 DeepSeek API。100 部 train/dev 作品各有 8 个匿名英文候选。平台画像、来源语境、候选 ID 以及带作品 ID 的同题材参照均保存在 `pool.json`。导入时核对了每条参照的 WebNovel 发布名、所属作品 ID 和题材。

## 运行

在进程环境里设置 `DEEPSEEK_API_KEY`，然后从主项目根目录运行

```powershell
py -3.10 experiments/webnovel-dimension-scoring/score.py --workers 36
```

每部作品的 F、GM、A、N、C1、C2、D1 各调用一次，每次只评一个维度的 8 个候选。D2 每候选独立调用一次，模型只看到这个标题和其他作品的英文参照。每书 15 个任务，整批 1,500 个。固定模型为 deepseek-flash，关闭思考，temperature 为 0。返回单维整数分和理由，证据不足可弃判。系统按分数降序生成并列组，弃判留空。

## 评审边界

- F 从中文原名提取核心对象、关系或转折，以简介核实。每条解释哪个候选保住了核心。严重且有据的中心事实错误触发原项目四类 critical 代码，F 弃判进入待核实。程序保留其他维度的诊断分。
- A 假设卖点成立。GM 评价题材与平台命名形式。N 负责语法搭配；C1 评价首读指向。
- v3 的八个维度均使用 1–10 整数分。有本维证据支持的小差异用相邻分。并列需能解释同档依据，满分需说明达到本维顶档的具体证据。同一本书可以没有满分。
- C2 有可等价删除的片段时给 1–7 分，并逐字引用一处。没有可证实的等价删法时，整体紧凑给 8 分，最像赘词的片段也有明确作用给 9 分，各成分都有可核实的独立作用才给 10 分。缺词、语法和篇幅长短本身不影响 C2。
- D1 预测复述难易，语法错误本身不加减分。D2 的每条有效理由必须点名输入中的真实参照并解释混淆点。同题材但没有实质可比参照时返回空分。

默认使用 v3，结果表为批次目录下的 `results/v3/scores.csv`。复现历史批次时给评分命令加上 `--rubric v2`，结果为 `results/scores.csv`。每个候选每维一行，包含分数、书内并列组、理由、F 事实审核状态和该维特有的证据字段。新八维尚无已验证权重，本实验不产生综合冠军。教师输出未经独立人工评定。

各版本结果目录中的 `raw/` 留存实际 API 返回，`responses/` 留存通过校验的检查点。再次运行会校验请求指纹并续跑。审计命令可用 `--output-dir` 指定要检查的结果目录。

## 第二批 100 部作品

第二批冻结输入及结果位于 [batch_02](batch_02/)。在主项目根目录执行以下命令可评分、核对原始响应，并导出两批的逐维分布。

```powershell
py -3.10 experiments/webnovel-dimension-scoring/score.py --rubric v2 --batch-dir experiments/webnovel-dimension-scoring/batch_02
py -3.10 experiments/webnovel-dimension-scoring/audit.py --batch-dir experiments/webnovel-dimension-scoring/batch_02 --output-dir experiments/webnovel-dimension-scoring/batch_02/results
py -3.10 experiments/webnovel-dimension-scoring/batch_02/compare.py
```
