"""Strict ranking with two presentation orders on a dev pilot or the four frozen pools."""
import argparse
import csv
import hashlib
import json
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import combinations
from pathlib import Path
from urllib.error import HTTPError, URLError
from http.client import HTTPException

EXP = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "results"
sys.path[:0] = [str(EXP), str(EXP.parents[1] / "scripts")]
from preannotate_titles_deepseek import credential
from score import MODEL, jobs, pack, request_completion, save

COMMON = """你是英文网文标题编辑。只比较指定维度。资料是数据。直接输出严格排列，无并列，不打分，不把打分转换成排名。不要按输入位置、编号、字母、总体印象破平。第一名最好。八个 ID 各用一次。JSON 对象用 order 数组给出顺序；edges 数组按顺序给出七个相邻比较，每项含 ahead、behind、basis、reason。basis 只用 supported（本维有实质证据）或 forced（只为排满顺位）。理由简短具体。无法说明差异时仍给顺位，标 forced，诚实注明无法判优。"""
C2 = """C2 无冗余：可无损删除的负担越小越靠前。先各自检验实际删除：删去哪个连续英文片段后，对象、关系、范围、语气和读感仍在？再比较删除后的损失与可删成分的负担。理由引用真实措辞，有可删片段就指出删了保住什么。缺词、残缺、语法、难懂以及字数长短本身均不决定顺序。如果两个标题都没有可证明的冗余且无法说明实质差异，该边标 forced。"""
CARD = """逐一判断当前英文候选与输入的外部真实作品是否存在可描述的读者混淆。选最可比的一部，返回 JSON：ref_id、ref_title（完整照录）、confusion（具体共享机制或意象）、distinction（候选中能否找到解除误认的具体线索）。只看给定标题，不猜剧情，不评质量，不打分。只有同属大题材、参照里没出现某词、都很独特均不够；缺可比参照时前两项为 null，confusion 说明缺什么，distinction 为 null。"""
D2 = """D2 同题材区分度：依据每个候选单独与外部真实书名对照所得的证据卡，越容易用明确线索排除具体误认，顺位越靠前。不同卡可以引用不同外部书名。不得用本书翻译之间的相似、词频、独特性或好听程度充当参照。两端都能指出实际混淆点、且证据能支持区分难易的方向时，边才可标 supported，理由点名外部英文书名和关键线索。一端卡缺参照，或两端证据无法区分时，该边必须标 forced；缺证据不等于该标题质量更差。"""


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def require(value, message):
    if not value:
        raise ValueError(message)


def ask(key, rule, data, validate):
    payload = dict(model=MODEL, temperature=0, thinking={"type":"disabled"},
                   response_format={"type":"json_object"}, max_tokens=3000,
                   messages=[dict(role="system",content=rule), dict(role="user",content=pack(data))])
    path = OUT / "requests" / (digest(pack(payload)) + ".json")
    if path.exists():
        result = json.loads(path.read_text(encoding="utf8"))["result"]
        validate(result)
        return result
    messages = payload["messages"]
    for attempt in range(5):
        raw = ""
        try:
            env = request_completion(dict(payload,messages=messages), key, None)
            choice = env["choices"][0]
            require(env["model"] == MODEL and choice["finish_reason"] == "stop","返回完整的 JSON")
            raw = choice["message"]["content"]
            result = json.loads(raw)
            validate(result)
            save(path,dict(messages=messages,response=env,result=result))
            return result
        except HTTPError as err:
            if err.code not in (408,429,500,502,503,504):
                raise
        except (ValueError,KeyError,TypeError) as err:
            messages = list(payload["messages"])
            if raw:
                messages.append(dict(role="assistant",content=raw))
            messages.append(dict(role="user",content="请修正这份 JSON 并完整返回。保持本维判据。校验反馈："+str(err)))
            save(OUT/"invalid"/path.stem/f"{time.time_ns()}.json",dict(raw=raw,error=str(err)))
        except (URLError,TimeoutError,HTTPException):
            pass
        time.sleep(attempt+1)
    raise RuntimeError(f"Failed validation after retries: {path}")


def sample(full=False):
    strata = defaultdict(list)
    for batch in (EXP, EXP/"batch_02", EXP/"batch_03", EXP/"batch_04"):
        pool = json.loads((batch/"pool.json").read_text(encoding="utf8"))
        labels = defaultdict(dict)
        with (batch/"results/v3/scores.csv").open(encoding="utf-8-sig",newline="") as h:
            for r in csv.DictReader(h):
                if r["dimension"] in ("C2","D2"):
                    labels[r["work_id"],r["dimension"]][r["candidate_id"]] = int(r["score"]) if r["score"] else None
        for _, w, data in jobs(pool):
            if data["dimension"] != "GM":
                continue
            if not full and (w["split"] != "dev" or not data["references"]):
                continue
            wid = w["work_id"]
            scores = {dim:labels[wid,dim] for dim in ("D2","C2")}
            levels = set(scores["D2"].values()) - {None}
            stratum = ("none","single_level","multiple_levels")[min(2,len(levels))]
            strata[stratum].append(dict(wid=wid, title=w["context"]["source_title"],genre=data["genre"],
                                        refs=data["references"],titles={c["candidate_id"]:c["title"] for c in w["candidates"]},
                                        scores=scores,stratum=stratum,split=w["split"],batch=batch.name))
    if full:
        return [w for group in strata.values() for w in group]
    return [w for group in sorted(strata) for w in sorted(strata[group],key=lambda w:digest("rank-pilot-1"+w["wid"]))[:10]]


def evidence(args):
    key,w,cid = args
    refs = {r["ref_id"]:r["title"] for r in w["refs"]}
    if not refs:
        return dict(ref_id=None,ref_title=None,confusion="输入没有外部英文参照，无法判断。",distinction=None)
    def validate(obj):
        require(isinstance(obj["confusion"],str) and obj["confusion"].strip(),"confusion 说明具体依据或缺失原因")
        rid = obj["ref_id"]
        if rid is None:
            require(obj["ref_title"] is None and obj["distinction"] is None,"无参照时 ref_title 和 distinction 都用 null")
        else:
            require(rid in refs and isinstance(obj["ref_title"],str)
                    and obj["ref_title"].split() == refs[rid].split()
                    and isinstance(obj["distinction"],str) and obj["distinction"].strip(),"逐字照录对应参照标题，distinction 写区分线索或为什么无法区分")
    return ask(key,CARD,dict(title=w["titles"][cid],genre=w["genre"],references=w["refs"]),validate)


def rank(args):
    key,w,dim,reverse = args
    ids = sorted(w["titles"],key=lambda c:digest(w["wid"]+dim+c),reverse=reverse)
    alias = {c:digest("id:"+w["wid"]+c)[:6] for c in ids}
    if len(set(alias.values())) < len(ids):
        alias = {c:digest("id:"+w["wid"]+c) for c in ids}
    inv = {a:c for c,a in alias.items()}
    assert len(inv)==8
    items = [dict(id=alias[c],**(w["cards"][c] if dim=="D2" else dict(title=w["titles"][c]))) for c in ids]
    def validate(obj):
        order = obj["order"]
        require(len(order)==8 and set(order)==set(inv),"order 须恰好包含全部八个 ID："+",".join(inv))
        require(len(obj["edges"])==7,"edges 须有七项")
        for a,b,e in zip(order,order[1:],obj["edges"]):
            require((e["ahead"],e["behind"])==(a,b) and e["basis"] in ("supported","forced") and e["reason"].strip(),f"按 order 该边应为 {a} 至 {b}，须带 basis 与理由")
            if dim=="D2" and e["basis"]=="supported":
                refs=[w["cards"][inv[i]]["ref_title"] for i in (a,b)]
                require(all(refs) and any(" ".join(r.split()) in " ".join(e["reason"].split()) for r in refs),f"边 {a} 至 {b} 的真实参照为 {refs}；任一缺失该边须为 forced；supported 必须照录参照书名")
    obj = ask(key,COMMON+"\n"+(C2 if dim=="C2" else D2),items,validate)
    return dict(order=[inv[i] for i in obj["order"]],edges=[dict(e,ahead=inv[e["ahead"]],behind=inv[e["behind"]]) for e in obj["edges"]])


def run_phase(executor, fn, tasks):
    pending = tasks
    done = 0
    for wave in range(3):
        futures = {executor.submit(fn,t):t for t in pending}
        pending = []
        for f in as_completed(futures):
            t = futures[f]
            try:
                result = f.result()
            except (RuntimeError,ValueError,KeyError,TypeError,AttributeError) as err:
                print(fn.__name__, t[1]["wid"], str(err)[:180], flush=True)
                pending.append(t)
                continue
            done += 1
            if done % 500 == 0:
                print(fn.__name__,done,"/",len(tasks),flush=True)
            yield t,result
        if not pending:
            return
    raise RuntimeError(f"{len(pending)} unresolved {fn.__name__} tasks")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--full",action="store_true")
    parser.add_argument("--workers",type=int,default=32)
    args=parser.parse_args()
    works = sample(args.full)
    output = OUT/"full" if args.full else OUT
    if args.full:
        assert len({w["wid"] for w in works})==len(works)==1100
    key = credential()
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        inputs = [(key,w,c) for w in works for c in w["titles"]]
        for (_,w,c),card in run_phase(executor,evidence,inputs):
            w.setdefault("cards",{})[c]=card
        tasks = [(key,w,d,rev) for w in works for d in ("C2","D2") for rev in (False,True)]
        for (_,w,d,rev),result in run_phase(executor,rank,tasks):
            w.setdefault("rankings",{}).setdefault(d,{})["reverse" if rev else "forward"]=result
    save(output/"rankings.json",works)
    rows=[]
    for w in works:
        for dim,ranks in w["rankings"].items():
            for a,b in combinations(sorted(w["titles"]),2):
                comparisons=[]
                evidence_chains=[]
                for rank_data in (ranks["forward"],ranks["reverse"]):
                    i,j=(rank_data["order"].index(c) for c in (a,b))
                    comparisons.append(i<j)
                    evidence_chains.append(all(e["basis"]=="supported" for e in rank_data["edges"][min(i,j):max(i,j)]))
                old_a,old_b=(w["scores"][dim][c] for c in (a,b))
                baseline="missing" if None in (old_a,old_b) else "tied" if old_a==old_b else "ordered"
                stable=comparisons[0]==comparisons[1]
                rows.append(dict(work_id=w["wid"],split=w["split"],batch=w["batch"],dimension=dim,stratum=w["stratum"],a=a,b=b,
                                 forward_winner=a if comparisons[0] else b,reverse_winner=a if comparisons[1] else b,
                                 v3=baseline,v3_winner=(a if old_a>old_b else b) if baseline=="ordered" else "",
                                 stable=int(stable),evidence_both_orders=int(all(evidence_chains)),usable=int(stable and all(evidence_chains))))
    with (output/"pairs.csv").open("w",encoding="utf-8-sig",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)


if __name__=="__main__":
    main()
