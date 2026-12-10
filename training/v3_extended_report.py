"""Render the extended v3 evaluation from its measured tables."""
import csv
from statistics import mean
from v3_extended import OUT, SCALAR, RANK

NAMES = dict(base="原始 Skywork 4B",reg="回归 RM",pair="Pairwise RM",teacher_repeat="DeepSeek 复评")
def read(name):
    with (OUT/name).open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))

def pct(value):
    return f"{float(value)*100:.2f}%" if value!="" else "—"

def number(value):
    return f"{float(value):.4f}"

def table(header,rows):
    return ["|"+"|".join(header)+"|","|"+"|".join(["---"]*len(header))+"|",
            *["|"+"|".join(map(str,row))+"|" for row in rows],""]

def results(rows):
    return table(["维度","模型","作品","偏好对","成对准确率","分差≥2","Top-1","Hit@3","NDCG@3","NDCG@8","Regret ↓"],
        [[r["dimension"],NAMES[r["model"]],r["works"] or "逐维平均",r["pairs"],
          *[pct(r[k]) for k in ("pair_acc","gap2_acc","top1","hit3")],
          *[number(r[k]) for k in ("ndcg3","ndcg8","regret")]] for r in rows])

def render():
    test=read("test.csv")
    teacher={(r["dimension"],r["metric"]):r for r in read("teacher.csv")}
    def value(d,k):
        return float(teacher[d,k]["value"])
    def rate(d,k):
        return pct(value(d,k))
    def count(d,k):
        return teacher[d,k]["n"]
    def group(rows,dims):
        return results([r for r in rows if r["dimension"] in dims])
    report=["# Skywork 4B 与 DeepSeek v3 复评","",
        "冻结测试集含 389 部作品，每部 8 个候选。原始 Skywork 4B 使用预训练奖励头，三套模型使用相同的分维度提示、候选和推理流程。教师复评使用新的 API 响应，第一轮标签作为共同参照。所有结果衡量与 DeepSeek 弱标签的一致性。","",
        "## 六维宏平均","",*group(test,["macro6"]),
        "六维为 F 语义忠实、GM 题材与平台适配、A 吸引力、N 英文地道度、C1 首读明确度、D1 易记度。各维等权。成对准确率在维度内按偏好对平均，列表指标在维度内按作品平均。","",
        "## 测试集逐维结果","",*group(test,SCALAR),
        "## DeepSeek 自一致率","",
        "每部作品重新执行六个整数打分请求及 C2、D2 各两次排序，共 3,890 个有效响应。核对原始请求哈希和两轮响应 ID，沿用 deepseek-flash、温度 0、关闭思考和原候选顺序。格式校验失败时沿用项目重试规则。下表另列可确认两轮消息相同的样本。D2 固定原证据卡，测量排序环节。","",
        "成对复现沿用第一轮有效偏好对，复评平局计半，缺分跳过。三分类一致率在两轮均有分的全部候选对上比较胜、平、负。最高分集合完全一致要求两轮并列第一的全部候选相同。","",
        *table(["维度","有效复评分","整数完全相同","平均绝对分差","三分类一致","成对复现","复评变平","最高分集合完全一致","同消息对数","同消息成对复现"],
            [[d,count(d,"exact_score"),rate(d,"exact_score"),number(value(d,"absolute_error")),rate(d,"three_way"),
              rate(d,"pair"),rate(d,"new_tie"),rate(d,"same_best_set"),count(d,"unchanged_prompt_pair"),rate(d,"unchanged_prompt_pair")] for d in SCALAR]),
        f"六维整数完全一致率的宏平均为 {pct(mean(value(d,'exact_score') for d in SCALAR))}，胜平负三分类一致率的宏平均为 {pct(mean(value(d,'three_way') for d in SCALAR))}。","",
        f"仅保留两轮均可确认使用相同消息的 {sum(int(count(d,'unchanged_prompt_pair')) for d in SCALAR):,} 对，成对复现宏平均为 {pct(mean(value(d,'unchanged_prompt_pair') for d in SCALAR))}。该子集排除了格式重试或消息记录不完整的样本。","",
        "## C2 无冗余与 D2 同题材区分度","",
        "成对准确率只采用第一轮正反方向相同且两条比较链均有证据的偏好对。教师复评在同一批偏好对上对两次新排序各计一票，再取平均。下表的保留率表示复评仍通过双向证据筛选的比例，保留后一致率仅在这些对中计算。","",
        *table(["维度","原有效对","复评方向一致率","两次均复现原方向","复评保留率","保留对数","保留后一致率","同顺序重跑全部对一致率","同顺序首名一致率"],
            [[d,count(d,"pair"),rate(d,"pair"),rate(d,"both_repeat_win"),rate(d,"retained"),count(d,"retained_agree"),
              rate(d,"retained_agree"),rate(d,"same_order_pair"),rate(d,"same_first_order")] for d in RANK]),
        "第一轮正反顺序的一致性在筛选前计算。全胜首名要求该候选对其余七个候选均有双向一致的证据。","",
        *table(["维度","全部对","正反一致","首名一致","双向有证据对","其中方向一致","全胜首名作品数"],
            [[r["dimension"],r["all_pairs"],pct(int(r["agree"])/int(r["all_pairs"])),pct(int(r["same_first"])/int(r["works"])),
              r["supported_both"],r["supported_agree"],r["supported_winner"]] for r in read("test_order.csv")]),
        "这两维的列表指标是辅助诊断。用 8 减去两次平均名次作为相关度，包含为排满八名而强制决定的顺序。Regret 单位为平均名次。D2 的有效成对比较只覆盖 34 部作品，列表覆盖全部 389 部，解读时应结合证据覆盖率。","",
        *group(test,RANK),
        "仅保留有全胜首名的作品时，可以直接核对首选和前三命中。D2 满足条件的作品为零。","",
        *table(["维度","模型","作品","Top-1","Hit@3"],
            [[r["dimension"],NAMES[r["model"]],r["works"],pct(r["top1"]),pct(r["hit3"])]
             for r in read("test_supported_top.csv")]),
        "## 指标口径","",
        "- Top-1 为首选属于教师最高分集合的概率。Hit@3 为前三名至少包含一个教师最高分候选的概率。",
        "- NDCG 使用原始线性相关度，按 log₂(名次 + 1) 折损，并除以理想排序的 DCG。@8 覆盖完整候选列表。",
        "- Regret 为教师最高分减去模型首选的教师分，越低越好。六个整数维度使用原始 1–10 分。",
        "- 教师并列最佳均可命中。模型预测同分时，对所有等概率打破平局的排列取精确期望。成对同分计半。",
        "- 列表以第一轮有效候选为准，复评缺少其中任一候选时跳过该作品维度的教师列表。成对与列表的分母分别记录。验证集沿用原划分，只评三套模型。","",
        "## 验证集","",*group(read("dev.csv"),["macro6",*SCALAR,*RANK])]
    (OUT/"README.md").write_text("\n".join(report),encoding="utf8")

if __name__=="__main__":
    render()
