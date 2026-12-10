"""Evaluate frozen predictions and independently repeated judgments against round one."""
import argparse
import csv
import json
import math
from collections import defaultdict
from itertools import combinations, groupby
from pathlib import Path
from statistics import mean
from math import comb

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/reward/dimension_v3_split_20261204"
RUN = ROOT / "artifacts/skywork_v3_20261204"
OUT = RUN / "extended"
SCALAR = ("F","GM","A","N","C1","D1")
RANK = ("C2","D2")
ORDERS = ("forward","reverse")
METRICS = ("top1","hit3","ndcg3","ndcg8","regret")

def lines(path):
    with path.open(encoding="utf8") as stream:
        yield from map(json.loads,stream)

def save(name,rows):
    with (OUT/name).open("w",newline="",encoding="utf-8-sig") as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

def load_repeats():
    result={}
    ids=set()
    for path in (RUN/"repeat/verified").glob("*.json"):
        item=json.loads(path.read_text(encoding="utf8"))
        key=item["work_id"],item["dimension"],item["direction"]
        assert key not in result and item["repeat_id"] not in ids
        assert item["original_id"]!=item["repeat_id"]
        ids.add(item["repeat_id"])
        result[key]=item
    assert len(result)==3890
    return result

def scores(items):
    return {key:item["score"] for key,item in items.items() if item["score"] is not None}

def rank_gain(orders):
    return {key:mean(7-order["order"].index(key) for order in orders.values())
            for key in orders["forward"]["order"]}

def supported(order,a,b):
    i,j=sorted([order["order"].index(a),order["order"].index(b)])
    return all(edge["basis"]=="supported" for edge in order["edges"][i:j])

def direction(order,a,b):
    return 1 if order["order"].index(a)<order["order"].index(b) else -1

def consensus(orders,a,b):
    if not all(supported(order,a,b) for order in orders.values()):
        return 0
    first,second=[direction(orders[k],a,b) for k in ORDERS]
    return first if first==second else 0

def winners(values):
    return {key for key,v in values.items() if v==max(values.values())}

def list_metrics(gold,pred):
    # Average uniformly over permutations inside every tied prediction block.
    ideal=sorted(gold.values(),reverse=True)
    ranked=sorted(gold,key=pred.get,reverse=True)
    gains=[]
    optimum=winners(gold)
    miss3=1.
    for _,block in groupby(ranked,key=pred.get):
        ids=list(block)
        take=min(len(ids),max(0,3-len(gains)))
        best=len(optimum.intersection(ids))
        miss3*=comb(len(ids)-best,take)/comb(len(ids),take)
        if not gains:
            top1=best/len(ids)
        gains.extend([mean(gold[key] for key in ids)]*len(ids))
    def dcg(values,k):
        return sum(v/math.log2(i+2) for i,v in enumerate(values[:k]))
    return dict(top1=top1,hit3=1-miss3,ndcg3=dcg(gains,3)/dcg(ideal,3),
                ndcg8=dcg(gains,8)/dcg(ideal,8),regret=ideal[0]-gains[0])

def hit(pred,a,b):
    return 1. if pred[a]>pred[b] else .5 if pred[a]==pred[b] else 0.

def summarize(rows):
    return {metric:mean(row[metric] for row in rows) for metric in METRICS}

def evaluate(split,repeats):
    models={}
    lists={}
    for model in ("base","reg","pair"):
        models[model]={(w,d):z for w,d,_,z in lines(RUN/model/(split+".jsonl"))}
        if model!="reg":
            lists[model]={(w,d):z for w,d,_,z in lines(RUN/model/(split+"_lists.jsonl"))}
    pairs=defaultdict(list)
    for row in lines(DATA/"pairs"/(split+".jsonl")):
        pairs[row["work_id"],row["dimension"]].append((row["chosen_id"],row["rejected_id"],row["score_gap"]))
    detail=[]
    accuracy=defaultdict(list)
    teacher=defaultdict(lambda:defaultdict(list))
    support=defaultdict(lambda:defaultdict(int))
    supported_selections=defaultdict(list)
    for work in lines(DATA/"works"/(split+".jsonl")):
        wid=work["work_id"]
        for dim in SCALAR+RANK:
            key=wid,dim
            original=work["rankings"][dim] if dim in RANK else work["scores"][dim]
            gold=rank_gain(original) if dim in RANK else scores(original)
            if not gold:
                continue
            predictions={model:values[key] for model,values in models.items() if key in values}
            if dim in RANK:
                predictions={model:values[key] for model,values in lists.items()}
                counts=support[dim]
                counts["works"]+=1
                counts["same_first"]+=original["forward"]["order"][0]==original["reverse"]["order"][0]
                proven={a for a in gold if all(consensus(original,a,b)==1 for b in gold if b!=a)}
                counts["supported_winner"]+=bool(proven)
                for a,b in combinations(gold,2):
                    agree=direction(original["forward"],a,b)==direction(original["reverse"],a,b)
                    counts["all_pairs"]+=1
                    counts["agree"]+=agree
                    if all(supported(order,a,b) for order in original.values()):
                        counts["supported_both"]+=1
                        counts["supported_agree"]+=agree
            if repeats:
                stats=teacher[dim]
                records=[repeats[wid,dim,k] for k in (ORDERS if dim in RANK else ("",))]
                stats["same_messages"].extend(int(x["same_messages"]) for x in records)
                identical=all(x["same_messages"] for x in records)
                if dim in RANK:
                    second={x["direction"]:x["result"] for x in records}
                    rerated=rank_gain(second)
                    for k in ORDERS:
                        stats["same_first_order"].append(original[k]["order"][0]==second[k]["order"][0])
                        for a,b in combinations(gold,2):
                            stats["same_order_pair"].append(direction(original[k],a,b)==direction(second[k],a,b))
                else:
                    rerated=scores(records[0]["result"])
                    for cid in gold:
                        stats["valid"].append(cid in rerated)
                        if cid in rerated:
                            stats["exact_score"].append(gold[cid]==rerated[cid])
                            stats["absolute_error"].append(abs(gold[cid]-rerated[cid]))
                    for a,b in combinations(gold.keys() & rerated.keys(),2):
                        sign=lambda x:(x>0)-(x<0)
                        stats["three_way"].append(sign(gold[a]-gold[b])==sign(rerated[a]-rerated[b]))
                if gold.keys()<=rerated.keys():
                    predictions["teacher_repeat"]=rerated
                    stats["same_best_set"].append(winners(gold)==winners(rerated))
                for a,b,gap in pairs[key]:
                    if dim in RANK:
                        assert consensus(original,a,b)==1
                        vote=consensus(second,a,b)
                        stats["retained"].append(vote!=0)
                        if vote:
                            stats["retained_agree"].append(vote==1)
                        # Every original pair receives two fresh strict votes, including forced ones.
                        value=mean(direction(second[k],a,b)==1 for k in ORDERS)
                        stats["pair"].append(value)
                        if identical:
                            stats["unchanged_prompt_pair"].append(value)
                        stats["both_repeat_win"].append(all(direction(second[k],a,b)==1 for k in ORDERS))
                    elif a in rerated and b in rerated:
                        value=hit(rerated,a,b)
                        stats["pair"].append(value)
                        if identical:
                            stats["unchanged_prompt_pair"].append(value)
                        stats["new_tie"].append(value==.5)
                        stats["strict_win"].append(value==1)
                        stats["retained"].append(value!=.5)
                        if value!=.5:
                            stats["retained_agree"].append(value==1)
                        if gap>=2:
                            stats["gap2"].append(value)
            for model,pred in predictions.items():
                assert gold.keys()<=pred.keys()
                if dim in RANK and proven:
                    assert proven==winners(gold)
                    supported_selections[dim,model].append(list_metrics(gold,pred))
                detail.append(dict(work_id=wid,group_id=work["group_id"],dimension=dim,model=model,
                                   candidates=len(gold),best_count=len(winners(gold)),**list_metrics(gold,pred)))
                if model!="teacher_repeat":
                    for a,b,gap in pairs[key]:
                        accuracy[dim,model,"all"].append(hit(models[model][key],a,b))
                        if gap and gap>=2:
                            accuracy[dim,model,"gap2"].append(hit(pred,a,b))
    save(split+"_works.csv",detail)
    summary=[]
    for dim in SCALAR+RANK:
        for model in (*models,"teacher_repeat"):
            rows=[row for row in detail if row["dimension"]==dim and row["model"]==model]
            if not rows:
                continue
            values=teacher[dim]["pair"] if model=="teacher_repeat" else accuracy[dim,model,"all"]
            strong=teacher[dim]["gap2"] if model=="teacher_repeat" else accuracy[dim,model,"gap2"]
            summary.append(dict(dimension=dim,model=model,works=len(rows),pairs=len(values),
                                pair_acc=mean(values),gap2_acc=mean(strong) if strong else "",
                                **summarize(rows)))
    for model in (*models,"teacher_repeat"):
        rows=[row for row in summary if row["dimension"] in SCALAR and row["model"]==model]
        if rows:
            assert len(rows)==6
            summary.append(dict(dimension="macro6",model=model,works="",pairs=sum(row["pairs"] for row in rows),
                                pair_acc=mean(row["pair_acc"] for row in rows),
                                gap2_acc=mean(row["gap2_acc"] for row in rows),**summarize(rows)))
    save(split+".csv",summary)
    save(split+"_order.csv",[dict(dimension=d,**counts) for d,counts in support.items()])
    save(split+"_supported_top.csv",[
        dict(dimension=d,model=m,works=len(rows),top1=mean(v["top1"] for v in rows),
             hit3=mean(v["hit3"] for v in rows))
        for (d,m),rows in supported_selections.items()])
    if repeats:
        save("teacher.csv",[dict(dimension=d,metric=k,n=len(v),value=mean(v))
                            for d,metrics in teacher.items() for k,v in metrics.items() if v])
    for row in summary:
        if row["dimension"]=="macro6":
            print(split,row["model"],[round(row[k],5) for k in ("pair_acc","gap2_acc",*METRICS)])

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--models-only",action="store_true")
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    evaluate("dev",None)
    evaluate("test",None if args.models_only else load_repeats())
