"""Paired work-cluster inference for the frozen November title scoring comparison."""
from itertools import combinations
from pathlib import Path
import json

import numpy as np
from scipy.stats import friedmanchisquare

from training.data import read_verified
from training.prepare_score_pairs import OUTPUT
from training.score_prompts import PROMPTS


ROOT = Path(__file__).resolve().parents[1]
SERVER = ROOT / "artifacts/server_rm_scores_20261120"
RM = ROOT / "artifacts/pair_rm_comparison_20261117/runs/pairwise"
DIMS = list(PROMPTS)
MODELS = ["pairwise", "regression", "base", "qwen", "deepseek"]
NAMES = ["成对4B", "回归4B", "原始4B", "Qwen", "DeepSeek"]
ZH = ["语义忠实", "英文自然", "类型基调", "目标市场", "读者吸引",
      "记忆辨识", "清晰简洁", "诚信风险", "宏平均"]
LABEL = {"score": "评分水平", "accuracy": "排序一致率", "mae": "MAE", "top1": "首选命中率"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def holm(records):
    best = 0.
    for i, row in enumerate(sorted(records, key=lambda r: r["p"])):
        best = min(1., max(best, (len(records) - i) * row["p"]))
        row["p_holm"] = best


def collect():
    manifest = read_json(OUTPUT/"manifest.json")
    rows = read_verified(OUTPUT, "test.candidates.jsonl", manifest)
    pairs = read_verified(OUTPUT, "test.jsonl", manifest)
    published = read_json(SERVER/"comparison.json")
    teacher = {(r["work_id"], r["candidate_id"], d): s for r in rows for d,s in r["scores"].items()}
    linked = lines(SERVER/"test_scores.jsonl")
    qwen = {(r["work_id"], r["candidate_id"], d): r["qwen_raw"][d] for r in linked for d in r["deepseek"]}
    assert len(linked) == len(rows) == len({(r["work_id"],r["candidate_id"]) for r in linked})
    assert {(r["work_id"], r["candidate_id"], d):v for r in linked for d,v in r["deepseek"].items()} == teacher
    raw = {"qwen": qwen, "deepseek": teacher}
    for m in MODELS[:3]:
        pred = [r for r in lines(RM/f"{m}.predictions.jsonl") if r["split"] == "test"]
        raw[m] = {(r["work_id"],r["candidate_id"],r["dimension"]):r["reward"] for r in pred}
        assert len(pred) == len(teacher)
    assert all(v.keys()==teacher.keys() and np.isfinite(list(v.values())).all() for v in raw.values())
    works = sorted({k[0] for k in teacher})
    shape = (len(works),len(DIMS))
    sums = {k: np.zeros((*shape,5 if k=="score" else 4)) for k in LABEL}
    counts = {k: np.zeros(shape) for k in LABEL}
    sd = {}
    score_squares = np.zeros((*shape,5))
    raw_bias = np.zeros(shape)
    for j,d in enumerate(DIMS):
        dim_scores = []
        for i,w in enumerate(works):
            keys = [k for k in teacher if k[0]==w and k[2]==d]
            if not keys:
                continue
            v = np.array([[raw[m][k] for m in MODELS] for k in keys])
            cal = v.copy()
            for s,m in enumerate(MODELS[:4]):
                a,b = published[m]["dev_fitted_calibration"][d]
                cal[:,s] = np.clip(a*v[:,s]+b,1,10)
            dim_scores.extend(cal)
            counts["score"][i,j] = counts["mae"][i,j] = len(keys)
            sums["score"][i,j] = cal.sum(axis=0)
            score_squares[i,j] = (cal**2).sum(axis=0)
            raw_bias[i,j] = (v[:,3]-v[:,4]).sum()
            sums["mae"][i,j] = np.abs(cal[:,:4]-cal[:,4:5]).sum(axis=0)
            if np.ptp(v[:,4]) > 0:
                best = v[:,:4] == v[:,:4].max(axis=0)
                counts["top1"][i,j] = 1
                sums["top1"][i,j] = (best*(v[:,4:5]==v[:,4].max())).sum(axis=0)/best.sum(axis=0)
        sd[d] = np.std(dim_scores,axis=0,ddof=1).tolist()
    for p in pairs:
        w,d = p["work_id"],p["dimension"]
        i,j = works.index(w),DIMS.index(d)
        counts["accuracy"][i,j] += 1
        for s,m in enumerate(MODELS[:4]):
            delta = raw[m][w,p["chosen_id"],d] - raw[m][w,p["rejected_id"],d]
            sums["accuracy"][i,j,s] += (1+np.sign(delta))/2
    sums["accuracy"] /= np.maximum(counts["accuracy"][:,:,None],1)
    counts["accuracy"] = (counts["accuracy"]>0).astype(float)
    for s,m in enumerate(MODELS[:4]):
        for k, expected in (("accuracy",[published[m]["test"][d+"_accuracy"] for d in DIMS]),
                            ("mae",[published[m]["calibrated_test"]["dimensions"][d] for d in DIMS])):
            np.testing.assert_allclose(sums[k][:,:,s].sum(0)/counts[k].sum(0),expected,atol=1e-10,rtol=0)
    return sums,counts,sd,score_squares,raw_bias


def analyze():
    sums,counts,sd,squares,raw_bias = collect()
    n = len(counts["score"])
    rng = np.random.default_rng(20261120)
    boot = rng.multinomial(n,np.full(n,1/n),size=20000)
    signs = rng.choice([-1.,1.],size=(99999,n))
    out = {"seed":20261120,"models":MODELS,"n_works":n,"candidate_score_sd":sd,"endpoints":{}}
    den_score = counts["score"]
    draws_n = boot @ den_score
    bias = raw_bias.sum(0)/den_score.sum(0)
    draws_bias = (boot @ raw_bias)/draws_n
    perm_bias = (signs @ raw_bias)/den_score.sum(0)
    out["qwen_raw_minus_teacher"] = []
    out["sd_ratio_to_teacher"] = {}
    for j,d in enumerate(DIMS):
        ci = np.quantile(draws_bias[:,j],[.025,.975]).tolist()
        p = (1+(np.abs(perm_bias[:,j])>=abs(bias[j])-1e-12).sum())/(1+len(signs))
        out["qwen_raw_minus_teacher"].append(dict(dimension=d,delta=float(bias[j]),ci=ci,p=float(p)))
        n_boot = draws_n[:,j,None]
        m_boot = (boot @ sums["score"][:,j,:])/n_boot
        var = np.maximum(0,(boot @ squares[:,j,:])/n_boot - m_boot**2)
        ratios = np.sqrt(var[:,:4]/var[:,4:5])
        out["sd_ratio_to_teacher"][d] = {m:{"ratio":sd[d][i]/sd[d][4],
                                            "ci":np.quantile(ratios[:,i],[.025,.975]).tolist()}
                                         for i,m in enumerate(MODELS[:4])}
    holm(out["qwen_raw_minus_teacher"])
    for metric,total in sums.items():
        den = counts[metric]
        mask = den>0
        means = total.sum(0)/den.sum(0)[:,None]
        per_work = total/np.maximum(den[:,:,None],1)
        overall, contrasts = [],[]
        for j,d in enumerate(DIMS):
            x = per_work[mask[:,j],j]
            f = friedmanchisquare(*x.T)
            overall.append(dict(dimension=d,n=len(x),chi2=float(f.statistic),p=float(f.pvalue),
                                kendall_W=float(f.statistic/(len(x)*(len(x.T)-1)))))
        holm(overall)
        for a,b in combinations(range(total.shape[-1]),2):
            delta = total[:,:,a]-total[:,:,b]
            point = means[:,a]-means[:,b]
            sims = (boot@delta)/(boot@den)
            # One sign shared by all titles and dimensions of a work.
            null = (signs@delta)/den.sum(0)
            for j,d in enumerate(DIMS+["macro"]):
                if j == len(DIMS):
                    sample = np.nanmean(np.where(mask,delta/np.maximum(1,den),np.nan),axis=1)
                    obs,draws,permuted = point.mean(),sims.mean(1),null.mean(1)
                else:
                    sample = delta[mask[:,j],j]/den[mask[:,j],j]
                    obs,draws,permuted = point[j],sims[:,j],null[:,j]
                stdev = sample.std(ddof=1)
                lo,hi = np.quantile(draws,[.025,.975])
                contrasts.append(dict(a=MODELS[a],b=MODELS[b],dimension=d,n=len(sample),
                                      delta=float(obs),lo=float(lo),hi=float(hi),sd_diff=float(stdev),
                                      dz=float(sample.mean()/stdev) if stdev else None,
                                      wins=int((sample>1e-12).sum()),losses=int((sample< -1e-12).sum()),
                                      p=float((1+(np.abs(permuted)>=abs(obs)-1e-12).sum())/(1+len(signs)))))
        for macro in (True,False):
            holm([r for r in contrasts if (r["dimension"]=="macro")==macro])
        out["endpoints"][metric] = dict(means=means.tolist(),omnibus=overall,contrasts=contrasts,
                                        coverage=den.sum(0).astype(int).tolist())
    return out


def report(data):
    text = ["# 五组书名评分的配对分析","",
            "50 部测试作品，400 个候选，3,055 条有效教师分数，7,265 个逐维弱偏好对。四个模型使用既有开发集拟合的逐维校准映射。DeepSeek 为弱标签参照。","",
            "评分水平均值和 MAE 按有标签的候选计算。排序一致率先在作品和维度内平均，预测同分计半。首选命中指每部作品在该维度有教师分数的候选中，模型最高分是否命中任一教师最高分；模型并列首位时均匀分摊，教师全同分的作品不计。排序和首选用模型原始输出。宏平均对八维等权。","",
            "每次整体重采样作品，20,000 次配对 bootstrap 给出逐项 95% 百分位区间。双侧配对随机化检验在两模型的作品级输出可交换的零假设下，对每部作品整体交换两组输出，99,999 次蒙特卡洛抽样，加一修正。各指标内对所有维度与模型对作 Holm 校正，宏平均比较另作校正。区间是逐项区间，显著性看校正 p<0.05。估计针对固定模型、固定开发集校准和本测试池，未纳入重新训练或教师重标的不确定性。","",
            "效应量 dz 等于作品内配对差的均值除以这些差的样本标准差。若各作品有效候选数不同，候选加权的分数或 MAE 差值与作品等权 dz 的分子略有不同。宏平均 dz 使用逐作品可评维度的均值。差值与 dz 均取表头 A 减 B，MAE 越小越好。全局 Friedman 检验使用作品内各组指标的秩，按端点校正八维；W 为 Kendall 协调系数。",""]
    text += ["## 分数分布与校准","",
             "表中四个模型列是校准后分数标准差与教师标准差之比，方括号为按作品重采样的逐项 95% 区间。0 表示校准后给了常数分，1 表示分数的离散程度与教师相同。末列为校准前 Qwen 直接输出的 1–10 分减教师分的平均差，单列八维作 Holm 校正。","",
             "|维度|教师标准差（分）|成对4B|回归4B|原始4B|Qwen|Qwen 原始偏差 [95% CI]，Holm p|",
             "|---|---:|---|---|---|---|---|"]
    for j,d in enumerate(DIMS):
        ratios = data["sd_ratio_to_teacher"][d]
        cells = [f"{r['ratio']:.2f} [{r['ci'][0]:.2f}, {r['ci'][1]:.2f}]" for r in ratios.values()]
        raw = data["qwen_raw_minus_teacher"][j]
        text.append(f"|{ZH[j]}|{data['candidate_score_sd'][d][-1]:.2f}|"+ "|".join(cells)
                    +f"|{raw['delta']:+.2f} [{raw['ci'][0]:+.2f}, {raw['ci'][1]:+.2f}]，{raw['p_holm']:.3g}|")
    text.append("")
    for metric,e in data["endpoints"].items():
        scale = 100 if metric in ("accuracy","top1") else 1
        title = LABEL[metric] + ("（%，差值单位为百分点）" if scale==100 else "（分）")
        groups = NAMES[:len(e["means"][0])]
        text += ["## "+title,"","|维度|"+"|".join(groups)+"|作品数|Friedman 校正 p|W|",
                 "|---|"+"---:|"*(len(groups)+3)]
        for j,row in enumerate(e["omnibus"]):
            vals = "|".join(f"{v*scale:.3f}" for v in e["means"][j])
            text.append(f"|{ZH[j]}|{vals}|{row['n']}|{row['p_holm']:.4g}|{row['kendall_W']:.3f}|")
        text += ["","|A − B|维度|差值|95% CI|配对差标准差|dz|A 数值更高/持平/更低的作品数|原始 p|Holm p|",
                 "|---|---|---:|---|---:|---:|---|---:|---:|"]
        for r in e["contrasts"]:
            a,b = [NAMES[MODELS.index(r[k])] for k in ("a","b")]
            d = ZH[(DIMS+["macro"]).index(r["dimension"])]
            lo,hi = r["lo"]*scale,r["hi"]*scale
            dz = "—" if r["dz"] is None else f"{r['dz']:.2f}"
            text.append(f"|{a} − {b}|{d}|{r['delta']*scale:+.3f}|[{lo:+.3f}, {hi:+.3f}]|{r['sd_diff']*scale:.3f}|{dz}|{r['wins']}/{r['n']-r['wins']-r['losses']}/{r['losses']}|{r['p']:.4g}|{r['p_holm']:.4g}|")
        text.append("")
    return "\n".join(text)


if __name__ == "__main__":
    result = analyze()
    (SERVER/"significance.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    (ROOT/"reports/rm_significance_20261120.md").write_text(report(result),encoding="utf-8")
