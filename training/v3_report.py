"""Paired evaluation. Run alongside data/, reg/ and pair/."""
import csv,json
from collections import defaultdict
from pathlib import Path
import numpy as np

dims="F GM A N C1 D1 C2 D2".split()
out=Path("report")
out.mkdir(exist_ok=True)
def read(p):
    with open(p,encoding="utf8") as f:
        for line in f: yield json.loads(line)
def save(name,rows):
    with (out/name).open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def pred(mode,split):
    p={}
    for w,d,g,z in read(f"{mode}/{split}.jsonl"):
        assert (w,d) not in p
        p[w,d]=(g,z)
    return p
def hit(z,x):
    a,b=z[x["chosen_id"]],z[x["rejected_id"]]
    return float(a>b)+.5*(a==b)
def evaluate(split):
    reg,pair=[pred(m,split) for m in ("reg","pair")]
    errors=defaultdict(list)
    for x in read(f"data/{split}.jsonl"):
        w,d=x["work_id"],x["dimension"]
        g,z=reg[w,d]
        assert g==x["group_id"]
        errors[d].append(5.5+2*z[x["candidate_id"]]-x["score"])
    assert sum(map(len,errors.values()))==dict(dev=18560,test=18672)[split]
    rows=[]
    for x in read(f"data/pairs/{split}.jsonl"):
        w,d,g=x["work_id"],x["dimension"],x["group_id"]
        assert pair[w,d][0]==g
        a=hit(pair[w,d][1],x)
        b=np.nan
        if d in dims[:6]:
            assert reg[w,d][0]==g
            b=hit(reg[w,d][1],x)
        rows.append((w,d,g,a,b,x["score_gap"] or 0))
    assert len(rows)==dict(dev=60737,test=61418)[split]
    groups=sorted({x[2] for x in rows})
    idx={g:i for i,g in enumerate(groups)}
    rng=np.random.default_rng(20261204)
    weights=rng.multinomial(len(groups),np.ones(len(groups))/len(groups),size=5000).astype(float)
    results=[]
    for subset,threshold in [("all",0),("gap2",2)]:
        macro=[]
        for d in dims:
            sample=[x for x in rows if x[1]==d and x[5]>=threshold]
            if not sample:continue
            v=np.zeros((len(groups),3))
            for w,_,g,a,b,_ in sample:v[idx[g]]+=[a,b,1]
            s=np.vstack((v.sum(0),weights@v))
            acc=s[:,:2]/np.where(s[:,2:]==0,np.nan,s[:,2:])
            if d in dims[:6]:macro.append(acc)
            e=np.array(errors[d]) if subset=="all" else np.array([])
            results.append(result(subset,d,len({x[0] for x in sample}),len(sample),acc,e,
                                  sum(x[3]==.5 for x in sample),sum(x[4]==.5 for x in sample) if d in dims[:6] else ""))
        assert len(macro)==6
        shared=[x for x in rows if x[1] in dims[:6] and x[5]>=threshold]
        results.append(result(subset,"macro6",len({x[0] for x in shared}),len(shared),np.mean(macro,axis=0),np.array([]),"",""))
    save(split+".csv",results)
    return results

def result(subset,d,works,n,acc,e,pt,rt):
    p,r=acc.T*100
    def fmt(x):return "" if not np.isfinite(x) else round(float(x),4)
    def ci(x):
        if not np.isfinite(x[0]):return ["",""]
        return list(map(fmt,np.nanpercentile(x[1:],[2.5,97.5])))
    lo,hi=ci(p-r)
    pl,ph=ci(p)
    rl,rh=ci(r)
    return dict(subset=subset,dimension=d,works=works,pairs=n,reg_pct=fmt(r[0]),pair_pct=fmt(p[0]),
        delta_pp=fmt(p[0]-r[0]),delta_low=lo,delta_high=hi,pair_low=pl,pair_high=ph,reg_low=rl,reg_high=rh,
        scores=len(e) or "",MAE=fmt(abs(e).mean()) if len(e) else "",RMSE=fmt(np.sqrt((e**2).mean())) if len(e) else "",
        reg_ties=rt,pair_ties=pt)

if __name__=="__main__":
    lines=["# Skywork 4B · v3 奖励模型对比","",
        "两模型分别从 Skywork 4B 初始化，使用同一作品划分，固定训练一轮。回归覆盖六维，Pairwise 覆盖八维。训练维度和监督信号均有差异，结果只能比较这两套训练方案。",
        "标签来自 DeepSeek v3 规则弱监督。准确率衡量与教师的一致性，尚无独立人工或线上验证。C2、D2 仅使用正反排序均支持的偏好对，没有整数分。",
        "按维度统计全部有效对，模型同分计半对。六维宏平均对维度等权。差值为 Pairwise 减回归，单位为百分点。95% 区间按防泄漏组配对重采样 5,000 次，未校正多重比较，也未计入训练随机性。MAE 和 RMSE 使用还原后未裁剪的分数。",
        "推理复用公共前缀，分支间注意力隔离，位置编号按单条输入重置。BF16 批量计算可能与逐条推理略有差异。各维度区间、平局数及分差至少 2 分的结果见同目录 CSV。",""]
    for split in ("dev","test"):
        lines.extend(["## "+split,"","|维度|作品|偏好对|回归 %|Pairwise %|差值|差值 95% 区间|MAE|RMSE|",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for x in evaluate(split):
            if x["subset"]!="all":continue
            interval=f'{x["delta_low"]} 至 {x["delta_high"]}' if x["delta_low"]!="" else ""
            lines.append("|{dimension}|{works}|{pairs}|{reg_pct}|{pair_pct}|{delta_pp}|".format(**x)+interval+"|{MAE}|{RMSE}|".format(**x))
        lines.append("")
    (out/"README.md").write_text("\n".join(lines),encoding="utf8")
