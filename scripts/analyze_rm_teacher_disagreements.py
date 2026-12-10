"""Audit whether adaptations correct original Skywork disagreements on held-out works."""
import csv
import json
import re
from collections import Counter

import numpy as np

from scripts.analyze_rm_score_hits import RM, ROOT, SERVER, inputs, lines, read_json
from training.data import read_verified
from training.prepare_score_pairs import OUTPUT

MODELS = ("base", "regression", "pairwise")
REPEAT = ROOT/"data/processed/reward/deepseek_flash_repeat_100_20261117/paired_scores.csv"


def uncertainty(works, improvements):
    _, idx = np.unique(works, return_inverse=True)
    n = idx.max()+1
    sums = np.bincount(idx, weights=improvements)
    sizes = np.bincount(idx)
    rng = np.random.default_rng(20261120)
    weights = rng.multinomial(n,np.full(n,1/n),size=20000)
    return {"n":len(idx),"works":int(n),"gain":float(sums.sum()/sizes.sum()),
            "ci95":np.quantile((weights@sums)/(weights@sizes),[.025,.975]).tolist()}


def audit_scores(keys, labels, scores):
    errors = {m:np.abs(np.array([scores[m][k] for k in keys])-labels) for m in MODELS}
    baseline = errors["base"]
    out = {"n":len(keys),"base_error_histogram":dict(sorted(Counter(baseline.tolist()).items()))}
    for m,v in errors.items():
        out[m] = {"exact":int((v==0).sum()),"within_one":int((v<=1).sum()),
                  "large_to_exact":int(((baseline>=2)&(v==0)).sum()),
                  "large_to_within_one":int(((baseline>=2)&(v<=1)).sum()),
                  "within_one_to_large":int(((baseline<=1)&(v>=2)).sum()),
                  "nearer":int((v<baseline).sum()),"farther":int((v>baseline).sum())}
        if m!="base":
            out[m]["exact_gain"] = uncertainty([k[0] for k in keys],(v==0)*1.-(baseline==0))
    return out


def audit_pairs(rows):
    output = {"n":len(rows),"works":len({r["work_id"] for r in rows})}
    b = np.array([r["base"] for r in rows])
    for m in MODELS:
        v = np.array([r[m] for r in rows])
        output[m] = {"correct":int((v==1).sum()),"wrong":int((v==-1).sum()),"ties":int((v==0).sum()),
                     "reversed_to_correct":int(((b==-1)&(v==1)).sum()),
                     "correct_to_reversed":int(((b==1)&(v==-1)).sum()),
                     "accuracy":float((.5+.5*v).mean())}
        if m!="base":
            output[m]["gain"] = uncertainty([r["work_id"] for r in rows],.5*(v-b))
    return output


def main():
    keys, y, preds, _ = inputs()
    gold = dict(zip(keys,y))
    scores = {m:dict(zip(keys,preds[m])) for m in MODELS}
    raw = {m:{(r["work_id"],r["candidate_id"],r["dimension"]):r["reward"]
              for r in lines(RM/f"{m}.predictions.jsonl") if r["split"]=="test"} for m in MODELS}
    with REPEAT.open(encoding="utf-8-sig",newline="") as f:
        repeat = {}
        for r in csv.DictReader(f):
            k = r["work_id"],r["candidate_id"],r["dimension"]
            if k in gold and r["repeat_score"]:
                assert int(r["original_score"])==gold[k] and k not in repeat
                repeat[k] = int(r["repeat_score"])
    overlap = sorted(repeat)
    second = np.array([repeat[k] for k in overlap])
    diff = np.array([gold[k] for k in overlap])-second
    out = {"scores_first":audit_scores(keys,y,scores),"scores_repeat":audit_scores(overlap,second,scores),
           "teacher_repeat_exact":int((diff==0).sum()),"teacher_repeat_within_one":int((abs(diff)<=1).sum())}
    manifest = read_json(OUTPUT/"manifest.json")
    pairs = read_verified(OUTPUT,"test.jsonl",manifest)
    titles = {(r["work_id"],r["candidate_id"]):r["title"] for r in read_verified(OUTPUT,"test.candidates.jsonl",manifest)}
    all_pairs,rep_pairs,stable,equal_length,examples = [],[],[],[],{}
    ties = 0
    for p in pairs:
        w,d = p["work_id"],p["dimension"]
        a,b = (w,p["chosen_id"],d),(w,p["rejected_id"],d)
        assert gold[a]-gold[b]==p["score_gap"]>0
        r = {"work_id":w,"dimension":d,"gap":p["score_gap"],
             **{m:int(np.sign(raw[m][a]-raw[m][b])) for m in MODELS}}
        all_pairs.append(r)
        word_counts = [len(re.findall(r"[A-Za-z0-9]+(?:['’][A-Za-z0-9]+)*",titles[k[:2]])) for k in (a,b)]
        if word_counts[0] == word_counts[1]:
            equal_length.append(r)
        if a not in repeat or b not in repeat:
            continue
        direction = int(np.sign(repeat[a]-repeat[b]))
        if not direction:
            ties += 1
            continue
        rep_pairs.append({**r,**{m:r[m]*direction for m in MODELS}})
        if min(p["score_gap"],repeat[a]-repeat[b])>=2:
            stable.append(r)
            if r["base"]==-1 and r["pairwise"]!=0:
                label = "corrected" if r["pairwise"]==1 else "persistent"
                if label not in examples:
                    examples[label] = {"work":w,"dimension":d,"titles":[titles[a[:2]],titles[b[:2]]],
                                       "teacher_1":[int(gold[a]),int(gold[b])],"teacher_2":[repeat[a],repeat[b]],
                                       "raw_rewards":{m:[raw[m][a],raw[m][b]] for m in MODELS}}
    out.update(pairs_first=audit_pairs(all_pairs),pairs_repeat=audit_pairs(rep_pairs),
               repeat_ties=ties,stable_gap2_pairs=audit_pairs(stable),
               equal_word_count_pairs=audit_pairs(equal_length),examples=examples)
    path = SERVER/"teacher_disagreements.json"
    path.write_text(json.dumps(out,indent=2,ensure_ascii=False),encoding="utf-8")
    print(path)


if __name__=="__main__":
    main()
