"""Freeze a grouped, work-disjoint v3 release and audit the actual training files."""
import csv
import hashlib
import json
import re
import sys
import zipfile
from collections import Counter, defaultdict
from contextlib import ExitStack
from itertools import combinations
from pathlib import Path

import numpy as np
from lora.prepare import norm, digest
from score import pack

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/processed"
REWARD = DATA / "reward"
SOURCE = REWARD / "dimension_v3_3888_20261203"
DEST = REWARD / "dimension_v3_split_20261204"
CACHE = ROOT / "outputs/v3_split_audit_20261204"
MODEL = ROOT / "data/cache/huggingface/models--intfloat--multilingual-e5-small/snapshots/614241f622f53c4eeff9890bdc4f31cfecc418b3"
SPLITS = ("train","dev","test")
DIMS = ("F","GM","A","N","C1","D1","C2","D2")
SEED = "v3-work-split-20261204"

def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def lines(path):
    with path.open(encoding="utf-8-sig") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)

def rows(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        yield from csv.DictReader(f)

def save(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n", encoding="utf-8")

def key(text):
    return hashlib.sha256((SEED+text).encode()).hexdigest()

def embeddings(works):
    texts=["query: "+w["context"]["source_title"]+" "+w["context"]["synopsis"] for w in works]
    cache=CACHE/("e5_"+key(pack(texts))+".npy")
    if cache.exists():
        return np.load(cache)
    import torch
    from transformers import AutoTokenizer,AutoModel
    torch.set_num_threads(5)
    tokenizer=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    model=AutoModel.from_pretrained(MODEL,local_files_only=True).eval()
    result=np.empty((len(texts),model.config.hidden_size),dtype=np.float32)
    order=sorted(range(len(texts)),key=lambda i:len(texts[i]))
    with torch.inference_mode():
        for start in range(0,len(order),24):
            idx=order[start:start+24]
            tokens=tokenizer([texts[i] for i in idx],padding=True,truncation=True,max_length=512,return_tensors="pt")
            hidden=model(**tokens).last_hidden_state
            mask=tokens["attention_mask"].unsqueeze(-1)
            vectors=(hidden*mask).sum(1)/mask.sum(1)
            result[idx]=torch.nn.functional.normalize(vectors,dim=1).cpu().numpy()
            if start%480==0: print("Encoded",start,flush=True)
    CACHE.mkdir(exist_ok=True)
    np.save(cache,result)
    return result

def metadata(works):
    authors = {"qidian:"+str(r["qidian_book_id"]):r["qidian_author"] for r in
               lines(DATA/"qidian_public_metadata_20261026/qidian_enriched_metadata.jsonl")}
    authors.update({r["work_id"]:r["author"] for r in lines(REWARD/"platform_inventory_20261017/official/17k.jsonl")})
    registry = DATA/"webnovel_qidian_expanded_lookup_round11_20261029/cumulative_known_chinese_titles.csv"
    canonical, official = {}, {}
    for r in rows(registry):
        wid="webnovel:"+str(r["webnovel_book_id"])
        if r["qidian_book_id"]:
            canonical[wid]="qidian:"+str(r["qidian_book_id"])
        official[wid]=r["webnovel_title"]
    for r in lines(REWARD/"matched_title_candidates_20261101/works.jsonl"):
        wid=r["work_id"]
        authors[wid]=r["qidian_author"]
        official[wid]=r["webnovel_title"]
        if r["qidian_book_id"]:
            canonical[wid]="qidian:"+str(r["qidian_book_id"])
    titles={w["work_id"]:norm(w["context"]["source_title"]) for w in works}
    assert all(norm(authors[k]) for k in titles)
    aliases={k:{t} for k,t in titles.items()}
    by_name={(t,norm(authors[k])):k for k,t in titles.items()}
    nu=next((ROOT/"data/external/bilingual_novel_pairs_10000/shaido987").glob("*.json"))
    for r in read(nu):
        if r["original_language"]!="chinese":
            continue
        names={norm(t) for t in r["assoc_names"] or [] if re.search(r"[\u3400-\u9fff]",t)}
        for a in r["authors"] or []:
            for t in names:
                if (t,norm(a)) in by_name:
                    aliases[by_name[t,norm(a)]].update(names)
    return authors,canonical,official,aliases

def screen(works,authors,canonical,official,aliases):
    from rapidfuzz import fuzz,process
    from sklearn.feature_extraction.text import TfidfVectorizer
    ids=[w["work_id"] for w in works]
    edges=defaultdict(set)
    first={}
    def join(a,b,why):
        if a!=b:
            edges[tuple(sorted((a,b)))].add(why)
    def share(tag,value,wid):
        if value:
            join(wid,first.setdefault((tag,value),wid),tag)
    # Only explicit franchise markers, not generic genre names.
    franchises = ("吞噬星空|罗峰","斗罗|史莱克七怪","遮天|荒天帝","诡秘之主|诡秘：",
                  "神秘复苏","斗破苍穹|斗破：","轮回乐园","火影|木叶","海贼王|海贼：",
                  "漫威","战锤|40k","权游|冰与火之歌","综网","哈利波特|霍格沃茨",
                  "奥特曼|奥特：","凡人修仙传|韩立","宝可梦|神奇宝贝","龙族：",
                  "完美世界：","柯南","仙逆：","一人之下","全职法师","超神学院")
    names=defaultdict(set)
    for w in works:
        wid=w["work_id"]
        share("author",norm(authors[wid]),wid)
        for marker in franchises:
            if re.search(marker,wtitle(w),re.I):
                share("franchise",marker,wid)
        share("platform_id",canonical.get(wid,wid),wid)
        for name in aliases[wid]:
            share("title_or_alias",name,wid)
            names[name].add(wid)
            base=re.sub(r"(?:第?[0-9一二三四五六七八九十]+[册部卷季]?|续集|后传|前传|外传|番外篇?|第二部|续)$","",name)
            if len(base)>=3:
                share("series_stem",base,wid)
        for c in w["candidates"]:
            share("english_title",norm(c["title"]),wid)
        if official.get(wid):
            share("english_title",norm(official[wid]),wid)
    for w in works:
        wid=w["work_id"]
        for name in re.findall("《([^《》]{1,65})》",w["context"]["synopsis"]):
            for other in names[norm(name)]:
                join(wid,other,"named_in_synopsis")
        title=norm(w["context"]["source_title"])
        for end in range(4,len(title)):
            if re.match(r"^(?:之|[0-9一二三四五六七八九十]|续|番外|外传|前传|后传)",title[end:]):
                for other in names[title[:end]]:
                    join(wid,other,"series_extension")
    import ahocorasick
    matcher=ahocorasick.Automaton()
    for name,owners in names.items():
        if len(name)>=6:
            matcher.add_word(name,owners)
    matcher.make_automaton()
    for w in works:
        for _,owners in matcher.iter(norm(w["context"]["synopsis"])):
            for other in owners:
                join(w["work_id"],other,"long_title_in_synopsis")
    synopsis=[norm(w["context"]["synopsis"]) for w in works]
    text=TfidfVectorizer(analyzer="char",ngram_range=(3,3),dtype=np.float32).fit_transform(synopsis)
    ratios=process.cdist(synopsis,synopsis,scorer=fuzz.ratio,score_cutoff=85,workers=5)
    vec=embeddings(works)
    neighbors=[]
    for lo in range(0,len(ids),128):
        lex=(text[lo:lo+128]@text.T).toarray()
        sem=vec[lo:lo+128]@vec.T
        for i,j in zip(*np.where((lex>=.30)|(sem>=.915)|(ratios[lo:lo+128]>=85))):
            a=lo+i
            if a>=j:
                continue
            left,right=ids[a],ids[j]
            values=(round(float(ratios[a,j]),3),round(float(lex[i,j]),5),round(float(sem[i,j]),5))
            if ratios[a,j]>=85 or lex[i,j]>=.40 or sem[i,j]>=.94:
                join(left,right,"similar_context")
            neighbors.append([left,right,*values,wtitle(works[a]),wtitle(works[j])])
    CACHE.mkdir(exist_ok=True)
    save(CACHE/"neighbors.json",sorted(neighbors,key=lambda x:-x[4]))
    return edges

def wtitle(w):
    return w["context"]["source_title"]

def exposure(works,canonical,official,aliases):
    def canon(wid):
        return canonical.get(wid,wid)
    refs={canon(r["work_id"]) for w in works for r in w["reference_titles"]}
    public={norm(r["title"]) for w in works for r in w["reference_titles"]}
    former_train=set()
    former_seen=set()
    held=set()
    held_names=set()
    held_syn=set()
    for path in sorted(REWARD.glob("deepseek_score_rm*/*.jsonl"))+sorted(REWARD.glob("deepseek_pair_rm*/train.jsonl"))+sorted(REWARD.glob("catalog_rm_v2/**/train.jsonl")):
        if path.stem not in ("train","dev","test"):
            continue
        for r in lines(path):
            wid=canon(r.get("work_id") or r["metadata"]["work_id"])
            former_seen.add(wid)
            if path.stem=="train":
                former_train.add(wid)
            if path.stem=="test":
                held.add(wid)
                held_names.add(norm(r["context"]["source_title"]))
                held_syn.add(norm(r["context"]["synopsis"]))
    frozen=read(ROOT/"data/manifests/frozen_title_alignment_v1.json")["artifact"]
    assert digest(ROOT/frozen["path"])==frozen["sha256"]
    frozen_en=set()
    for r in lines(ROOT/frozen["path"]):
        held_names.update(norm(t) for t in [r["zh_title"],*r["zh_title_candidates"].split("|")] if t)
        frozen_en.add(norm(r["en_title"]))
        for site in ("qidian","webnovel"):
            if r[site+"_book_id"]:
                held.add(canon(site+":"+str(r[site+"_book_id"])))
    assert not refs.intersection(held) and not public.intersection(frozen_en)
    seen_names={norm(t) for t in ("大国院士","混在剑与魔法的世界","武圣：功不负我","奥特曼任意键：启明","莽荒：极道杀仙")}
    for r in lines(DATA/"novel_pairs/pilot_v0/novel_pairs_100.jsonl"):
        seen_names.add(norm(r["zh_title"]))
        for site in ("qidian","webnovel"):
            former_seen.add(canon(site+":"+str(r[site+"_book_id"])))
    pins=defaultdict(set)
    for w in works:
        wid=w["work_id"]
        names={norm(c["title"]) for c in w["candidates"]}
        if official.get(wid):
            names.add(norm(official[wid]))
        assert canon(wid) not in held and not aliases[wid].intersection(held_names),wid
        assert norm(w["context"]["synopsis"]) not in held_syn and not names.intersection(frozen_en),wid
        if w["split"]=="train" or canon(wid) in former_train:
            pins[wid].add("prior_train")
        if canon(wid) in refs or names.intersection(public):
            pins[wid].add("public_reference")
        if w["split"]=="dev":
            pins[wid].add("prior_dev")
        if canon(wid) in former_seen or aliases[wid].intersection(seen_names):
            pins[wid].add("seen")
    return pins

def components(ids,edges):
    parent={i:i for i in ids}
    def root(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i
    for a,b in sorted(edges):
        x,y=sorted((root(a),root(b)))
        parent[y]=x
    groups=defaultdict(list)
    for i in ids:
        groups[root(i)].append(i)
    return dict(groups)

def pick(keys,groups,genre,size,label):
    # Allocate whole groups against proportional genre targets. Reserve singletons
    # to hit the exact size even when a large group straddles a quota.
    composition={g:Counter(genre[i] for i in groups[g]) for g in keys}
    pool=Counter()
    for counts in composition.values():
        pool.update(counts)
    total=sum(pool.values())
    targets={k:n*size/total for k,n in pool.items()}
    used=Counter()
    chosen=set()
    remaining=size
    shuffled=sorted(keys,key=lambda g:key(label+g))
    # Random priority avoids preferentially selecting large author groups.
    for g in shuffled:
        c=composition[g]
        if len(groups[g])<=remaining and all(used[k]+n<=round(targets[k]) for k,n in c.items()):
            chosen.add(g)
            remaining-=len(groups[g])
            used.update(c)
    while remaining:
        options=[g for g in shuffled if g not in chosen and len(groups[g])<=remaining]
        def cost(g):
            return sum(((used[k]+n-targets[k])**2-(used[k]-targets[k])**2)/max(targets[k],1)
                       for k,n in composition[g].items())/len(groups[g])
        g=min(options,key=cost)
        chosen.add(g)
        remaining-=len(groups[g])
        used.update(composition[g])
    return chosen

def assign(works,groups,pins):
    genre={w["work_id"]:w["context"]["genre"] for w in works}
    tags={g:set().union(*(pins[i] for i in members)) for g,members in groups.items()}
    train={g for g,v in tags.items() if v.intersection({"prior_train","public_reference"})}
    dev={g for g,v in tags.items() if "prior_dev" in v}-train
    test=pick({g for g,v in tags.items() if not v},groups,genre,389,"test")
    dev.update(pick(set(groups)-train-dev-test,groups,genre,389-sum(len(groups[g]) for g in dev),"dev"))
    result={}
    for g,members in groups.items():
        split="test" if g in test else "dev" if g in dev else "train"
        for wid in members:
            result[wid]=(split,g)
    assert Counter(s for s,g in result.values())=={"train":3110,"dev":389,"test":389}
    return result

TOKENIZER = ROOT/"artifacts/score_rm_gpu_20261108/followup_tokenizer"

def prompts(work,style):
    from score import jobs
    from lora.prepare import PROMPTS
    result={}
    for _,_,data in jobs({"platform_style":style,"works":[work]}):
        dim=data["dimension"]
        if dim in result:
            continue
        context={k:v for k,v in data.items() if k not in ("dimension","candidates")}
        if dim in ("C2","D2"):
            text="按以下维度比较英文书名，越好越优先。\n"+PROMPTS[dim]
        else:
            text="按以下维度评估一个英文书名，1 分最低，10 分最高。\n"+PROMPTS[dim]
        result[dim]=text+("\n"+pack(context) if context else "")
    return result

def messages(prompt,title):
    return [{"role":"user","content":prompt},{"role":"assistant","content":title}]

def token_lengths(works,styles):
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(TOKENIZER,local_files_only=True)
    lengths={}
    keys=[]
    chats=[]
    def flush():
        texts=tokenizer.apply_chat_template(chats,tokenize=False)
        tokens=tokenizer(texts,add_special_tokens=False,return_length=True,verbose=False)
        lengths.update(zip(keys,tokens["length"]))
        keys.clear()
        chats.clear()
    for w in works:
        for dim,prompt in prompts(w,styles[w["batch"]]).items():
            for c in w["candidates"]:
                keys.append((w["work_id"],dim,c["candidate_id"]))
                chats.append(messages(prompt,c["title"]))
        if len(keys)>=512:
            flush()
    if keys:
        flush()
    return lengths

def lengths_cached(works,styles):
    fp=key(digest(SOURCE/"works.jsonl")+digest(SOURCE/"platform_style.json")+digest(TOKENIZER/"tokenizer.json")+digest(TOKENIZER/"chat_template.jinja")+pack(prompts(works[0],styles[works[0]["batch"]])))
    cache=CACHE/("lengths_"+fp+".json")
    if not cache.exists():
        CACHE.mkdir(exist_ok=True)
        result=token_lengths(works,styles)
        save(cache,[[*k,n] for k,n in result.items()])
    return {(wid,d,c):n for wid,d,c,n in read(cache)}

def csv_file(path,header,records):
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(header)
        writer.writerows(records)

def audit_groups(works,plan,authors,canonical,aliases,pins,edges):
    ownership=defaultdict(dict)
    def claim(kind,value,s):
        assert value and ownership[kind].setdefault(value,s)==s,(kind,value)
    links=Counter()
    for w in works:
        wid=w["work_id"]
        s,g=plan[wid]
        assert w["split"]!="train" or s=="train"
        assert s!="test" or (not pins[wid] and w["split"]=="unassigned")
        claim("work_id",wid,s)
        claim("canonical_id",canonical.get(wid,wid),s)
        claim("author",norm(authors[wid]),s)
        claim("group",g,s)
        claim("synopsis",norm(w["context"]["synopsis"]),s)
        for t in aliases[wid]:
            claim("name_or_alias",t,s)
        for c in w["candidates"]:
            claim("candidate",norm(c["title"]),s)
    for w in works:
        s=plan[w["work_id"]][0]
        for r in w["reference_titles"]:
            rid=canonical.get(r["work_id"],r["work_id"])
            owner=ownership["canonical_id"].get(rid,"external")
            assert owner in ("train","external")
            assert ownership["candidate"].get(norm(r["title"]),"external") in ("train","external")
            links[s+" reads "+owner]+=1
    assert all(plan[a]==plan[b] for a,b in edges)
    return dict(unique={k:len(v) for k,v in ownership.items()},cross_split_overlap={k:0 for k in ownership},
                references=links,group_edges=Counter(t for reasons in edges.values() for t in reasons),
                cross_split_group_edges=0)

def export(out,works,plan,authors,pins,edges,styles,lengths):
    by_id={w["work_id"]:w for w in works}
    prompts_by_id={i:prompts(w,styles[w["batch"]]) for i,w in by_id.items()}
    titles={i:{c["candidate_id"]:c["title"] for c in w["candidates"]} for i,w in by_id.items()}
    assert len(lengths)==3888*8*8 and min(lengths.values())>0 and max(lengths.values())<=2048
    (out/"pairs").mkdir(exist_ok=True)
    (out/"works").mkdir(exist_ok=True)
    csv_file(out/"assignments.csv",["work_id","title_zh","author","genre","batch","previous_split","split","group_id","constraints"],
             ([i,wtitle(w),authors[i],w["context"]["genre"],w["batch"],w["split"],*plan[i],"|".join(sorted(pins[i]))] for i,w in by_id.items()))
    csv_file(out/"group_edges.csv",["work_a","work_b","reasons"],
             ([a,b,"|".join(sorted(v))] for (a,b),v in sorted(edges.items())))
    seen=set()
    with ExitStack() as stack:
        def streams(prefix):
            return {s:stack.enter_context((out/prefix/(s+".jsonl")).open("w",encoding="utf-8")) for s in SPLITS}
        scalar=streams("")
        pair=streams("pairs")
        full=streams("works")
        for i,w in by_id.items():
            s,g=plan[i]
            revised={**w,"split":s,"group_id":g,"previous_split":w["split"],"dev_reference":False}
            full[s].write(pack(revised)+"\n")
        for old in ("train","dev","unassigned"):
            for r in lines(SOURCE/(old+".jsonl")):
                i,d,c=r["work_id"],r["dimension"],r["candidate_id"]
                s,g=plan[i]
                assert r["split"]==old and (i,d,c) not in seen
                seen.add((i,d,c))
                assert r["messages"]==messages(prompts_by_id[i][d],titles[i][c])
                assert r["score"]==by_id[i]["scores"][d][c]["score"]
                r.update(split=s,group_id=g,dev_reference=False)
                scalar[s].write(pack(r)+"\n")
        assert len(seen)==185095
        seen.clear()
        for r in rows(SOURCE/"preferences.csv"):
            i,d,a,b=r["work_id"],r["dimension"],r["preferred_id"],r["other_id"]
            s,g=plan[i]
            ident=(i,d,min(a,b),max(a,b))
            assert a!=b and ident not in seen
            seen.add(ident)
            assert (titles[i][a],titles[i][b])==(r["preferred_title"],r["other_title"])
            if d in ("C2","D2"):
                assert r["basis"]=="supported_both_orders" and not r["score_gap"]
                for rank in by_id[i]["rankings"][d].values():
                    lo,hi=rank["order"].index(a),rank["order"].index(b)
                    assert lo<hi and all(e["basis"]=="supported" for e in rank["edges"][lo:hi])
            else:
                scores=by_id[i]["scores"][d]
                assert scores[a]["score"]-scores[b]["score"]==int(r["score_gap"])>0
            both=all(by_id[i]["F_gate"][c]=="passed_F_gate" for c in (a,b))
            assert both==bool(int(r["both_pass_F"]))
            record=dict(work_id=i,group_id=g,split=s,dimension=d,chosen_id=a,rejected_id=b,
                        prompt=prompts_by_id[i][d],chosen=titles[i][a],rejected=titles[i][b],
                        label_source=r["basis"],score_gap=int(r["score_gap"]) if r["score_gap"] else None,
                        both_pass_F=both,legacy_score_relation=r["legacy_score_relation"] or None)
            pair[s].write(pack(record)+"\n")
        assert len(seen)==605413

def recount(out,plan):
    all_stats={}
    splits={}
    table=[]
    for s in SPLITS:
        target={i for i,(split,_) in plan.items() if split==s}
        assert {w["work_id"] for w in lines(out/"works"/(s+".jsonl"))}==target
        stats={d:Counter() for d in DIMS}
        scalar_ids=defaultdict(set)
        pair_ids=defaultdict(set)
        path=out/(s+".jsonl")
        for r in lines(path):
            i,d=r["work_id"],r["dimension"]
            assert (r["split"],r["group_id"])==plan[i] and i in target and 1<=r["score"]<=10
            scalar_ids[d].add(i)
            stats[d]["scores"]+=1
            stats[d]["score_pass_F"]+=int(r["F_gate"]=="passed_F_gate")
        for r in lines(out/"pairs"/(s+".jsonl")):
            i,d=r["work_id"],r["dimension"]
            assert (r["split"],r["group_id"])==plan[i] and i in target
            pair_ids[d].add(i)
            stats[d]["pairs"]+=1
            stats[d]["both_pass_F"]+=int(r["both_pass_F"])
            stats[d]["gap2"]+=int((r["score_gap"] or 0)>=2)
            stats[d]["conflicts"]+=int(r["legacy_score_relation"]=="conflict")
        for d,t in stats.items():
            t["score_works"]=len(scalar_ids[d])
            t["pair_works"]=len(pair_ids[d])
            table.append([s,d,t["scores"],t["score_works"],t["score_pass_F"],t["pairs"],t["pair_works"],
                          t["both_pass_F"],t["gap2"] if d not in ("C2","D2") else "",t["conflicts"]])
        assert set.union(*scalar_ids.values())==target
        splits[s]=dict(works=len(target),candidates=8*len(target),rows=sum(t["scores"] for t in stats.values()),
                       dimensions={d:t["scores"] for d,t in stats.items() if t["scores"]},sha256=digest(path),
                       pairs=sum(t["pairs"] for t in stats.values()),groups=len({plan[i][1] for i in target}))
        all_stats[s]=stats
    assert sum(v["rows"] for v in splits.values())==185095
    assert sum(v["pairs"] for v in splits.values())==605413
    csv_file(out/"dimension_counts.csv",["划分","维度","有效评分","评分作品","通过F的评分","有效偏好对","偏好作品","双方通过F的偏好对","分差至少2的偏好对","强排与历史旧分冲突对"],table)
    return splits,all_stats

def report(out,manifest):
    splits=manifest["splits"]
    audit=manifest["audit"]
    movement=manifest["previous_to_current"]
    lines_out=["# 英文网文书名 v3 分区与训练量","",
        "按作品和关联组生成独立版本。每部的 8 个候选、全部维度、正反排名与偏好对只属于一个分区。量来自落盘文件回读。DeepSeek 给出教师弱标签，测试结果衡量与教师的一致性；人工可采用率需要独立评审。","",
        "| 分区 | 作品 | 关联组 | 候选 | 有效整数分 | 维度偏好对 |",
        "|---|---:|---:|---:|---:|---:|"]
    for s,t in splits.items():
        lines_out.append(f"| {s} | {t['works']:,} | {t['groups']:,} | {t['candidates']:,} | {t['rows']:,} | {t['pairs']:,} |")
    lines_out+=["","## 训练集实际可用量","",
        "| 维度 | 有效评分 | 偏好对 | 有偏好作品 | 双方通过 F | 分差 ≥ 2 |",
        "|---|---:|---:|---:|---:|---:|"]
    labels=dict(F="忠实",GM="题材与平台",A="吸引力",N="地道度",C1="首读明确",D1="易记",C2="无冗余",D2="同题材区分度")
    for d,t in manifest["dimensions"]["train"].items():
        n=f"{t['scores']:,}" if t["scores"] else "—"
        gap=f"{t['gap2']:,}" if d not in ("C2","D2") else "—"
        lines_out.append(f"| {d} {labels[d]} | {n} | {t['pairs']:,} | {t['pair_works']:,} | {t['both_pass_F']:,} | {gap} |")
    lines_out+=["","六维评分排除弃判，偏好要求双方有分且分数不同。含 1 分差及事实错误负例。表末两列分别是独立筛选条件。C2、D2 只用两次排序同向且两条比较链均有证据的偏好，历史旧分留作追溯。偏好按作品、维度、无序候选对去重，同一对在不同维度有不同监督目标。","",
        "## 分组与隔离","",
        f"- 目标比例 8∶1∶1，固定种子 {SEED}。用作者、跨站 ID、已知别名、系列标记、简介互引、英文同名和相似文本连成组。不同原名、重制和番外同组保留。归一化后 3,888 个目标作品 ID、中文名、简介及 31,104 个候选分别唯一。相似性检查使用全文字符相似度 ≥ 85%、三字片段 TF-IDF 余弦 ≥ 0.40 或本地 multilingual-e5-small 余弦 ≥ 0.94。向量编码取原名与简介前 512 token。相似阈值用于保守同组，不能穷尽未收录别名或改写。",
        f"- 旧训练作品全部留在训练侧。为隔离作者和公开参照，旧验证有 {movement.get('dev -> train',0)} 部随组转入新训练集。原划分文件保留。用新训练集拟合后，应使用本版验证集。测试仅从新增、未命中已核查历史暴露记录的组选择。先分测试，再补验证，按可选组的题材分布近似分层，分配不使用评分、胜负或模型优劣。",
        "- 已核对旧 100 部冻结集、两批评分模型测试集的目标 ID、可用名称或简介，以及本地历史训练、试点和已直接查看的部分样例。旧 100 部仍用于原有标题对应评测。新测试集此前已参与全量教师统计，不能当作独立人工盲测。请按本版冻结清单留作最终评估。",
        "- 归一化作者、目标作品、候选、已知别名和关联组跨区交集均为零。GM、D2 共享固定公开参照；验证和测试可以引用训练侧或库外真实书名。训练和验证参照中没有指向测试目标的已识别记录，训练参照也没有指向验证目标的已识别记录。公开参照本身可跨区复用。",
        f"- 评测集来源见 manifest.json。测试集中各来源的作品数为 {manifest['platforms']['test']}。来源、生成器和题材覆盖会影响泛化解释。","",
        "## 使用文件","",
        "- 根目录 train.jsonl、dev.jsonl、test.jsonl 为六维评分，模型输入取 messages，目标取 score。沿用项目 LoRA 数据格式和文件指纹。按项目本地 Qwen2 分词器与聊天模板检查全部候选和维度，最长 "+str(manifest["max_tokens"])+" token，均在 2,048 内。其他分词器需重新核算。",
        "- pairs/ 对应三份成对数据，用相同 prompt 分别搭配 chosen、rejected。both_pass_F、score_gap 可用于筛选。C2、D2 的 score_gap 为空。成对文件使用 v3 字段。",
        "- works/ 按区保留完整证据与来源，仅用于审计。训练输入限于指定的提示与候选文本，避免把教师理由、名次、生成器、标签或文件行序作为特征。",
        "- assignments.csv 为全部作品归属，group_edges.csv 给出连组依据，dimension_counts.csv 覆盖三份数据的逐维数量。manifest.json 含校验值，test_freeze.json 固定测试作品和文件指纹。"]
    (out/"README.md").write_text("\n".join(lines_out)+"\n",encoding="utf-8")

def main():
    if DEST.exists() or DEST.with_suffix(".zip").exists():
        raise FileExistsError("Choose a new version before rebuilding an existing release")
    out=DEST.with_suffix(".building")
    out.mkdir(exist_ok=True)
    source_manifest=read(SOURCE/"manifest.json")
    for name,expected in source_manifest["files"].items():
        assert digest(SOURCE/name)==expected,name
    works=list(lines(SOURCE/"works.jsonl"))
    styles=read(SOURCE/"platform_style.json")
    assert len(works)==len({w["work_id"] for w in works})==3888
    assert len({norm(wtitle(w)) for w in works})==len({norm(w["context"]["synopsis"]) for w in works})==3888
    assert len({norm(c["title"]) for w in works for c in w["candidates"]})==31104
    authors,canonical,official,aliases=metadata(works)
    pins=exposure(works,canonical,official,aliases)
    edges=screen(works,authors,canonical,official,aliases)
    groups=components([w["work_id"] for w in works],edges)
    plan=assign(works,groups,pins)
    audit=audit_groups(works,plan,authors,canonical,aliases,pins,edges)
    print("Groups checked",audit,flush=True)
    lengths=lengths_cached(works,styles)
    export(out,works,plan,authors,pins,edges,styles,lengths)
    splits,stats=recount(out,plan)
    movement=Counter(w["split"]+" -> "+plan[w["work_id"]][0] for w in works)
    platforms={s:Counter(i.split(":")[0] for i,(split,g) in plan.items() if split==s) for s in SPLITS}
    genres={s:Counter(w["context"]["genre"] for w in works if plan[w["work_id"]][0]==s) for s in SPLITS}
    manifest=dict(version=DEST.name,seed=SEED,source_manifest_sha256=digest(SOURCE/"manifest.json"),
                  teacher_policy=source_manifest["teacher_policy"],model=source_manifest["model"],
                  splits=splits,dimensions=stats,audit=audit,previous_to_current=movement,platforms=platforms,
                  genres=genres,max_tokens=max(lengths.values()),embedding_revision=MODEL.name,
                  tokenizer_sha256=digest(TOKENIZER/"tokenizer.json"),builder_sha256=digest(Path(__file__)))
    save(out/"test_freeze.json",dict(seed=SEED,work_ids=sorted(i for i,(s,g) in plan.items() if s=="test"),
        files={name:digest(out/name) for name in ("test.jsonl","works/test.jsonl","pairs/test.jsonl","assignments.csv")}))
    report(out,manifest)
    manifest["files"]={f.relative_to(out).as_posix():digest(f) for f in out.rglob("*") if f.is_file() and f.name!="manifest.json"}
    save(out/"manifest.json",manifest)
    tmp=DEST.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for name in [*manifest["files"],"manifest.json"]:
            z.write(out/name,name)
    with zipfile.ZipFile(tmp) as z:
        assert z.testzip() is None
        assert set(z.namelist())==set(manifest["files"])|{"manifest.json"}
    out.rename(DEST)
    tmp.rename(DEST.with_suffix(".zip"))
    print(splits,flush=True)

if __name__=="__main__":
    main()
