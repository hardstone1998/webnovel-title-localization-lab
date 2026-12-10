"""Exact and within-one integer score agreement with held-out DeepSeek annotations."""
from collections import Counter
import json

import numpy as np

from scripts.analyze_rm_significance import DIMS, RM, ROOT, SERVER, ZH, holm, lines, read_json
from training.data import read_verified
from training.prepare_score_pairs import OUTPUT

NAME = {"base":"原始4B","qwen":"校准Qwen","qwen_raw":"原始Qwen",
        "pairwise":"成对4B","regression":"回归4B","dev_mode":"开发集众数"}


def inputs():
    manifest = read_json(OUTPUT/"manifest.json")
    dev,test = [read_verified(OUTPUT, f"{s}.candidates.jsonl",manifest) for s in ("dev","test")]
    assert {r["work_id"] for r in dev}.isdisjoint({r["work_id"] for r in test})
    gold = {(r["work_id"],r["candidate_id"],d):s for r in test for d,s in r["scores"].items()}
    linked = lines(SERVER/"test_scores.jsonl")
    assert {(r["work_id"],r["candidate_id"],d):v for r in linked for d,v in r["deepseek"].items()} == gold
    keys = sorted(gold)
    raw = {"qwen":{(r["work_id"],r["candidate_id"],d):r["qwen_raw"][d] for r in linked for d in r["deepseek"]}}
    for model in ("regression","pairwise","base"):
        records = [r for r in lines(RM/f"{model}.predictions.jsonl") if r["split"]=="test"]
        raw[model] = {(r["work_id"],r["candidate_id"],r["dimension"]):r["reward"] for r in records}
        assert len(records)==len(keys)
    assert all(v.keys()==gold.keys() for v in raw.values())
    pub = read_json(SERVER/"comparison.json")
    labels = np.array([gold[k] for k in keys])
    assert np.all((labels>=1)&(labels<=10)&(labels==np.floor(labels)))
    pred = {}
    for model, values in raw.items():
        affine = pub[model]["dev_fitted_calibration"]
        values = np.array([values[k]*affine[k[2]][0]+affine[k[2]][1] for k in keys])
        assert np.isfinite(values).all()
        pred[model] = np.floor(np.clip(values,1,10)+.5).astype(int)
    pred["qwen_raw"] = np.array([raw["qwen"][k] for k in keys])
    modes = {}
    for d in DIMS:
        hist = Counter(r["scores"][d] for r in dev if d in r["scores"])
        modes[d] = min(s for s in hist if hist[s]==max(hist.values()))
    pred["dev_mode"] = np.array([modes[k[2]] for k in keys])
    return keys,labels,pred,modes


def analyze():
    keys,gold,pred,modes = inputs()
    works,work = np.unique([k[0] for k in keys],return_inverse=True)
    dims = np.array([k[2] for k in keys])
    n = len(works)
    rng = np.random.default_rng(20261120)
    boot = rng.multinomial(n,np.full(n,1/n),size=20000)
    signs = rng.choice([-1.,1.],size=(99999,n))
    scope = {"training":[(m,b) for m in ("pairwise","regression") for b in ("base","qwen")],
             "native_qwen":[(m,"qwen_raw") for m in ("pairwise","regression")],
             "objectives":[("pairwise","regression")]}
    rows, totals = [],{}
    for d in ["all",*DIMS]:
        mask = np.ones(len(keys),dtype=bool) if d=="all" else dims==d
        wi = work[mask]
        denom = np.bincount(wi,minlength=n)
        n_items = len(wi)
        boot_den = boot@denom
        totals[d] = {}
        for tol in (0,1):
            hit = {m:np.abs(v[mask]-gold[mask])<=tol for m,v in pred.items()}
            totals[d][tol] = {m:int(h.sum()) for m,h in hit.items()}
            for family, contrasts in scope.items():
                for m,b in contrasts:
                    corrected = hit[m]&~hit[b]
                    broken = hit[b]&~hit[m]
                    diff = np.bincount(wi,weights=corrected.astype(int)-broken.astype(int),minlength=n)
                    net = int(corrected.sum()-broken.sum())
                    assert net == int(hit[m].sum()-hit[b].sum())
                    boot_delta = (boot@diff)/boot_den
                    valid = denom>0
                    per_work = diff[valid]/denom[valid]
                    sd = per_work.std(ddof=1)
                    rows.append(dict(dimension=d,tolerance=tol,family=family,trained=m,baseline=b,
                                     n=n_items,corrected=int(corrected.sum()),broken=int(broken.sum()),
                                     base_hits=int(hit[b].sum()),trained_hits=int(hit[m].sum()),
                                     net=net,delta=net/n_items,ci95=np.quantile(boot_delta,[.025,.975]).tolist(),
                                     dz=float(per_work.mean()/sd) if sd else None,
                                     p=(1+int((abs(signs@diff)>=abs(net)).sum()))/(len(signs)+1)))
    for family in scope:
        for overall in (True,False):
            holm([r for r in rows if r["family"]==family and (r["dimension"]=="all")==overall])
    return {"works":n,"titles":len({k[:2] for k in keys}), "labels":len(keys),"dev_modes":modes,
            "n_by_dimension":dict(Counter(dims)),"hits":totals,"contrasts":rows}


def report(out):
    text = ["# 训练后有多少分数打对了","",
            "按作品隔离的 50 部测试作品、400 个候选、3,055 条可评分的标题×维度记录。DeepSeek 整数弱标签为标准。四个模型沿用各自在开发集拟合的逐维校准，截到 1–10，按半分向上取整。完全正确指整数同分，宽松命中指取整后相差至多 1 分。另列服务器 Qwen 直接输出和开发集各维度固定众数（并列取最小）。","",
            "整体按有效标签计数。纠正是旧错新对，改错是旧对新错；净增 = 纠正 − 改错。95% 区间为 20,000 次作品级配对 bootstrap，双侧 p 由 99,999 次整部作品交换模型的随机化检验加一得到。主分析总体 4 个对照 × 2 个阈值一起 Holm 校正，分维度 64 项另行校正。原始 Qwen 补充分析和两种训练方式之间的比较各为独立检验族。dz 按作品内命中率差值标准化。区间针对固定模型与既有校准。","",
            "|维度|有效标签|成对4B|回归4B|原始4B|校准Qwen|原始Qwen|众数|","|---|---:|---:|---:|---:|---:|---:|---:|"]
    for d,t in out["hits"].items():
        n = out["labels"] if d=="all" else out["n_by_dimension"][d]
        name = "整体" if d=="all" else ZH[DIMS.index(d)]
        cells = [f"{100*t[0][m]/n:.2f}% / {100*t[1][m]/n:.2f}%" for m in
                 ("pairwise","regression","base","qwen","qwen_raw","dev_mode")]
        text.append(f"|{name}|{n}|"+ "|".join(cells)+"|")
    text += ["","上表每格为完全正确率 / 相差至多 1 分命中率。","",
             "|维度|口径|训练模型 − 对照|纠正|改错|净增|提升百分点 [95% CI]|dz|Holm p|",
             "|---|---|---|---:|---:|---:|---|---:|---:|"]
    for r in out["contrasts"]:
        name = "整体" if r["dimension"]=="all" else ZH[DIMS.index(r["dimension"])]
        a,b = r["ci95"]
        dz = "—" if r["dz"] is None else f"{r['dz']:.2f}"
        text.append(f"|{name}|{['同分','±1分'][r['tolerance']]}|{NAME[r['trained']]} − {NAME[r['baseline']]}|"
                    f"{r['corrected']}|{r['broken']}|{r['net']:+d}|{100*r['delta']:+.2f} [{100*a:+.2f}, {100*b:+.2f}]|{dz}|{r['p_holm']:.4g}|")
    return "\n".join(text)+"\n"


if __name__ == "__main__":
    result = analyze()
    (SERVER/"score_hits.json").write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")
    (ROOT/"reports/rm_score_hits_20261120.md").write_text(report(result),encoding="utf-8")
