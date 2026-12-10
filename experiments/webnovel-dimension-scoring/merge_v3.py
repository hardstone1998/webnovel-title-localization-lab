"""Combine the four frozen DeepSeek v3 pools and the December backfill, offline."""
import csv
import hashlib
import json
import shutil
import zipfile
from collections import Counter, defaultdict
from contextlib import ExitStack
from itertools import combinations
from pathlib import Path

import score
from lora.prepare import PROMPTS, norm

EXP = Path(__file__).resolve().parent
ROOT = EXP.parents[1]
REWARD = ROOT / "data/processed/reward"
NEW = ROOT / "outputs/deepseek_v3_backfill_2788_20261203"
RANK = EXP / "forced_rank/results/full"
DEST = REWARD / "dimension_v3_3888_20261203"
DIMS = ("F", "GM", "A", "N", "C1", "D1")
RANKED = ("C2", "D2")
SPLITS = ("train", "dev", "unassigned")
FILES = {}


def sha(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
        return h.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def track(path):
    FILES[path.relative_to(ROOT).as_posix()] = sha(path)
    return path


def rows(path):
    with track(path).open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def lines(path):
    with track(path).open(encoding="utf-8-sig") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")


def history_models():
    sources = defaultdict(set)
    for r in rows(REWARD/"matched_title_candidates_20261101/candidates.csv"):
        sources[r["work_id"], r["title"]].add(r["model"])
    for r in lines(REWARD/"chinese_title_llama_supplement_20261101/annotation_candidates.private.jsonl"):
        sources[r["work_id"], r["title"]].update(r["generators"])
    return sources


def load_scores(directory):
    root = directory/"results/v3"
    manifest = read(track(root/"manifest.json"))
    audit = read(track(root/"audit.json"))
    assert manifest["model"] == score.MODEL and manifest["policy_sha256"] == score.policy_hash("v3")
    assert sha(directory/"pool.json") == manifest["dataset_sha256"]
    assert sha(root/"scores.csv") == audit["scores_sha256"]
    table = defaultdict(lambda: defaultdict(dict))
    for r in rows(root/"scores.csv"):
        items = table[r["work_id"]][r["dimension"]]
        cid = r["candidate_id"]
        assert cid not in items
        items[cid] = dict(score=int(r["score"]) if r["score"] else None,
                          reason=r["reason"], **json.loads(r["detail"]))
        items[cid]["original_title"] = r["title"]
    return table


def rank_winner(ranks, a, b):
    winners = set()
    for direction in ("forward", "reverse"):
        rd = ranks[direction]
        i, j = rd["order"].index(a), rd["order"].index(b)
        if any(e["basis"] != "supported" for e in rd["edges"][min(i,j):max(i,j)]):
            return None
        winners.add(a if i < j else b)
    return winners.pop() if len(winners) == 1 else None


def check_ranks(record, titles, refs):
    assert set(record["cards"]) == set(titles)
    for card in record["cards"].values():
        if card["ref_id"] is not None:
            assert card["ref_title"].split() == refs[card["ref_id"]].split()
    for dim in RANKED:
        ranks = record["rankings"][dim]
        assert set(ranks) == {"forward", "reverse"}
        for rd in ranks.values():
            order = rd["order"]
            assert len(order) == 8 and set(order) == set(titles) and len(rd["edges"]) == 7
            for a,b,e in zip(order,order[1:],rd["edges"]):
                assert (e["ahead"],e["behind"]) == (a,b) and e["reason"].strip()
                assert e["basis"] in ("supported","forced")
                if dim == "D2" and e["basis"] == "supported":
                    assert all(record["cards"][c]["ref_id"] is not None for c in (a,b))


def gate(item):
    if item["critical_code"]:
        return "excluded_critical"
    return "passed_F_gate" if item["score"] is not None else "needs_fact_review"


def main():
    if DEST.exists() or DEST.with_suffix(".zip").exists():
        raise FileExistsError("Version already exists. Choose a new release name before rebuilding.")
    out = DEST.with_suffix(".building")
    out.mkdir(exist_ok=True)
    batches = [(f"batch_{i:02}", EXP if i == 1 else EXP/f"batch_{i:02}") for i in range(1,5)]
    batches.append(("backfill_2788",NEW))
    pools = {name:read(track(d/"pool.json")) for name,d in batches}
    split_by_id = {}
    for pool in pools.values():
        for w in pool["works"]:
            assert w["work_id"] not in split_by_id
            split_by_id[w["work_id"]] = w.get("split","unassigned")
    assert Counter(split_by_id.values()) == {"train":968,"dev":132,"unassigned":2788}
    for field in ("source_title","synopsis"):
        values = {norm(w["context"][field]) for p in pools.values() for w in p["works"]}
        assert len(values) == 3888 and "" not in values
    test_ids = {r["work_id"] for f in REWARD.glob("deepseek_score_rm*/test.jsonl") for r in lines(f)}
    assert not test_ids.intersection(split_by_id)
    audit = read(track(NEW/"results/audit.json"))
    assert audit["full_batch_complete"] and audit["rubric_sha256"] == score.policy_hash("v3")
    assert sha(NEW/"pool.json") == audit["input_manifest"]["pool_sha256"]
    assert sha(NEW/"sources.private.json") == audit["input_manifest"]["sources_sha256"]
    history = {w["wid"]:w for w in read(track(RANK/"rankings.json"))}
    archive = history_models()
    fourth = read(track(EXP/"batch_04/candidate_sources.private.json"))
    newest = read(track(NEW/"sources.private.json"))
    expected_rank = set()
    for path in [RANK/"supported_preferences.csv", NEW/"results/supported_preferences.csv"]:
        for r in rows(path):
            key = (r["work_id"],r["dimension"],r["preferred_id"],r["other_id"])
            assert key not in expected_rank
            expected_rank.add(key)
    seen = set()
    totals = defaultdict(Counter)
    per_split = {s:defaultdict(Counter) for s in SPLITS}
    batches_count = defaultdict(Counter)
    flags = Counter()
    provenance = Counter()
    reference_links = []
    with ExitStack() as stack:
        def output(name,encoding="utf-8"):
            return stack.enter_context((out/name).open("w",encoding=encoding,newline=""))
        def table(name,fields):
            writer = csv.writer(output(name,"utf-8-sig"))
            writer.writerow(fields)
            return writer
        detail = output("works.jsonl")
        scalar = {s:output(s+".jsonl") for s in SPLITS}
        prefix = ["batch","split","work_id","title_zh"]
        candidates = table("candidates.csv",prefix+["genre","candidate_id","title_en","generator","strategy","F_gate","dev_reference",*DIMS,
                           "C2_forward","C2_reverse","D2_forward","D2_reverse","legacy_C2_score","legacy_D2_score"])
        pairs = table("preferences.csv",prefix+["dimension","basis","preferred_id","preferred_title","other_id","other_title",
                      "score_gap","preferred_F_gate","other_F_gate","both_pass_F","dev_reference","legacy_score_relation"])
        for name,directory in batches:
            pool = pools[name]
            historical = directory != NEW
            labels = load_scores(directory) if historical else None
            for i,w in enumerate(pool["works"],1):
                wid = w["work_id"]
                split = split_by_id[wid]
                ctx = w["context"]
                base = [name,split,wid,ctx["source_title"]]
                titles = {c["candidate_id"]:c["title"] for c in w["candidates"]}
                assert len(titles) == 8
                refs = {r["ref_id"]:r["title"] for r in w["reference_titles"]}
                dev_ref = False
                for r in w["reference_titles"]:
                    ref_split = split_by_id.get(r["work_id"])
                    if ref_split and ref_split != split:
                        reference_links.append([wid,split,r["work_id"],ref_split,r["title"]])
                        dev_ref |= ref_split == "dev"
                if historical:
                    old = history.pop(wid)
                    assert old["titles"] == titles and old["split"] == split
                    record = dict(scores=labels.pop(wid),cards=old["cards"],rankings=old["rankings"])
                    for dim,items in record["scores"].items():
                        assert set(items) == set(titles)
                        for cid,item in items.items():
                            assert item.pop("original_title") == titles[cid]
                            if dim in RANKED:
                                assert item["score"] == old["scores"][dim][cid]
                else:
                    record = read(NEW/"validated"/f"w{i:04}.json")
                    assert record["work_id"] == wid
                scores = record["scores"]
                assert set(scores) == (set(DIMS+RANKED) if historical else set(DIMS))
                check_ranks(record,titles,refs)
                gates = {c:gate(scores["F"][c]) for c in titles}
                flags.update(gates.values())
                generators = {}
                for cid,t in titles.items():
                    assert norm(t) and norm(t) not in seen
                    seen.add(norm(t))
                    strategy = ""
                    if not historical:
                        meta = newest[wid][cid]
                        assert meta["title"] == t
                        models = [meta["model"]]
                        strategy = meta["strategy"]
                    elif directory.name == "batch_04":
                        models = fourth[wid][t].split("+")
                    else:
                        models = sorted(archive[wid,t])
                    assert models
                    generators[cid] = dict(models=models,strategy=strategy or None)
                    provenance["+".join(models)] += 1
                    order = [record["rankings"][dim][direction]["order"].index(cid)+1
                             for dim in RANKED for direction in ("forward","reverse")]
                    legacy = [scores[dim][cid]["score"] if historical else None for dim in RANKED]
                    candidates.writerow(base+[ctx["genre"],cid,t,"+".join(models),strategy,gates[cid],int(dev_ref),
                                             *(scores[dim][cid]["score"] for dim in DIMS),*order,*legacy])
                detail.write(score.pack(dict(batch=name,**w,**{k:v for k,v in record.items() if k!="work_id"},
                                             generators=generators,F_gate=gates,dev_reference=dev_ref,
                                             **({} if historical else {"split":split})))+"\n")
                batch = batches_count[name]
                batch[split] += 1
                for _,_,data in score.jobs(dict(platform_style=pool["platform_style"],works=[w])):
                    dim = data["dimension"]
                    if dim not in DIMS:
                        continue
                    score.check(scores[dim],data,"v3")
                    context = {k:v for k,v in data.items() if k not in ("dimension","candidates")}
                    prompt = "按以下维度评估一个英文书名，1 分最低，10 分最高。\n"+PROMPTS[dim]
                    if context:
                        prompt += "\n"+score.pack(context)
                    for cid,t in titles.items():
                        value = scores[dim][cid]["score"]
                        if value is None:
                            totals[dim]["abstained"] += 1
                            continue
                        totals[dim]["scores"] += 1
                        per_split[split][dim]["scores"] += 1
                        batch["scores"] += 1
                        scalar[split].write(score.pack(dict(work_id=wid,dimension=dim,candidate_id=cid,score=value,
                            batch=name,split=split,F_gate=gates[cid],dev_reference=dev_ref and dim=="GM",
                            messages=[dict(role="user",content=prompt),dict(role="assistant",content=t)]))+"\n")
                for dim in DIMS+RANKED:
                    count = 0
                    for a,b in combinations(sorted(titles),2):
                        relation = ""
                        gap = None
                        if dim in RANKED:
                            win = rank_winner(record["rankings"][dim],a,b)
                            if not win:
                                continue
                            other = b if win==a else a
                            expected_rank.remove((wid,dim,win,other))
                            basis = "supported_both_orders"
                            if historical:
                                x,y = (scores[dim][c]["score"] for c in (win,other))
                                if None in (x,y):
                                    relation = "missing"
                                elif x==y:
                                    relation = "tie"
                                else:
                                    relation = "agree" if x>y else "conflict"
                                totals[dim]["legacy_"+relation] += 1
                        else:
                            x,y = (scores[dim][c]["score"] for c in (a,b))
                            if None in (x,y) or x==y:
                                continue
                            win,other = (a,b) if x>y else (b,a)
                            gap = abs(x-y)
                            basis = "score"
                            totals[dim]["gap_at_least_2"] += int(gap>=2)
                        passed = gates[win]==gates[other]=="passed_F_gate"
                        pairs.writerow(base+[dim,basis,win,titles[win],other,titles[other],gap,gates[win],gates[other],
                                             int(passed),int(dev_ref and dim in ("GM","D2")),relation])
                        count += 1
                        totals[dim]["both_pass_F"] += int(passed)
                    for counter in (totals[dim],per_split[split][dim]):
                        counter["pairs"] += count
                        counter["works_with_pairs"] += int(count>0)
                    batch["pairs"] += count
            assert not labels
        links = table("cross_split_references.csv",["work_id","split","reference_work_id","reference_split","reference_title"])
        links.writerows(reference_links)
    assert not history and not expected_rank and len(seen)==31104
    write_json(out/"platform_style.json",{k:v["platform_style"] for k,v in pools.items()})
    splits = {}
    for split in SPLITS:
        path = out/(split+".jsonl")
        counts = Counter()
        ids = set()
        with path.open(encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                assert split_by_id[r["work_id"]] == split and 1<=r["score"]<=10
                counts[r["dimension"]] += 1
                ids.add(r["work_id"])
        assert counts == {d:per_split[split][d]["scores"] for d in DIMS}
        splits[split] = dict(works=len(ids),rows=sum(counts.values()),dimensions=counts,sha256=sha(path))
    n_scores = sum(s["rows"] for s in splits.values())
    n_pairs = sum(t["pairs"] for t in totals.values())
    assert n_scores+sum(t["abstained"] for t in totals.values())==31104*6
    assert totals["C2"]["pairs"]==19787+49817 and totals["D2"]["pairs"]==285+789
    with (out/"preferences.csv").open(encoding="utf-8-sig",newline="") as f:
        observed = Counter((r["split"],r["dimension"]) for r in csv.DictReader(f))
    assert all(observed[s,d]==per_split[s][d]["pairs"] for s in SPLITS for d in DIMS+RANKED)
    with (out/"candidates.csv").open(encoding="utf-8-sig",newline="") as f:
        assert len({(r["work_id"],r["candidate_id"]) for r in csv.DictReader(f)})==31104
    with (out/"works.jsonl").open(encoding="utf-8") as f:
        assert {json.loads(line)["work_id"] for line in f}==set(split_by_id)
    legacy = Counter()
    for d in batches[:-1]:
        with (d[1]/"results/v3/scores.csv").open(encoding="utf-8-sig",newline="") as f:
            legacy.update(r["dimension"] for r in csv.DictReader(f) if r["dimension"] in RANKED and r["score"])
    report = [
        "# DeepSeek v3 英文书名数据集","",
        f"合并 5 批、3,888 部作品、31,104 个英文候选。教师为 deepseek-flash。六维有效整数分 {n_scores:,} 条，八维书内偏好共 {n_pairs:,} 对。这些标签来自模型评审，人工采纳率及线上表现待验证。","",
        "## 数据划分","",
        "| 来源 | train | dev | 未划分 | 六维有效分 | 八维偏好对 |",
        "|---|---:|---:|---:|---:|---:|"]
    for name,c in batches_count.items():
        report.append(f"| {name} | {c['train']:,} | {c['dev']:,} | {c['unassigned']:,} | {c['scores']:,} | {c['pairs']:,} |")
    report += ["", "沿用历史 968 部 train、132 部 dev。新增 2,788 部保留为 unassigned。按作品 ID、归一化中文名及简介全文检查均无重复，英文候选按项目规则归一化后也无重复。与项目已有两份评分模型测试集按目标作品 ID 比对，交集为零。别名、系列、语义近重复仍需在新划分前核对。","",
        "## 各维可用量","",
        "| 维度 | 有效分 | train 对 | dev 对 | 未划分对 | 合计对 | 覆盖作品 | 双方通过 F 的对 |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for dim in DIMS+RANKED:
        t=totals[dim]
        value=f"{t['scores']:,}" if dim in DIMS else "强排"
        cells=[per_split[s][dim]["pairs"] for s in SPLITS]+[t["pairs"],t["works_with_pairs"],t["both_pass_F"]]
        report.append(f"| {dim} | {value} | "+" | ".join(f"{n:,}" for n in cells)+" |")
    report += ["","每对仅比较同一作品的两个候选，每维只计一次。F、GM、A、N、C1、D1 使用双方有分且不同分的比较，包含 1 分差，可通过 score_gap 提高门槛。C2、D2 使用两次排序方向一致、两次相邻比较链均有证据的偏好对。两种来源用 basis 区分。","",
        f"前四批还保留 C2 的 {legacy['C2']:,} 个有效旧分和 D2 的 {legacy['D2']:,} 个有效旧分。强排方向与旧分冲突的对分别有 {totals['C2']['legacy_conflict']:,} 和 {totals['D2']['legacy_conflict']:,} 对。主表沿用强排方向，legacy_score_relation 可筛选冲突。新批次这两维只做了强排。","",
        f"F 审核通过 {flags['passed_F_gate']:,} 个候选，严重错误 {flags['excluded_critical']:,} 个，待核实 {flags['needs_fact_review']:,} 个。诊断数据保留所有状态。需要双方都通过 F 的偏好时筛选 both_pass_F=1。","",
        "## 文件","",
        "- [候选总表](candidates.csv) 每候选一行。用 work_id 与 candidate_id 联合定位。空分表示弃判，历史 C2/D2 两列在新增批次为空。生成来源可多值。前三批按作品 ID 与原始候选文本回查生成档案，多个匹配来源均保留。",
        "- [偏好对](preferences.csv) 含胜负候选、维度、划分、来源和审核状态。可按 split 筛选。该表含候选对间共享的作品和标题，评测时按作品分组。",
        "- [作品完整记录](works.jsonl) 每部一行，含简介、题材、真实参照、匿名候选、生成来源、逐维理由、弃判、D2 证据卡和正反排序。平台画像按批次保存在 platform_style.json。",
        "- [训练](train.jsonl)、[开发](dev.jsonl)、[未划分](unassigned.jsonl) 沿用项目 LoRA 消息格式，仅导出六维有分样本，维度与来源保留在元数据中。构造模型输入时只使用 messages。",
        "- [跨划分参照](cross_split_references.csv) 记录参与别组评审的参照作品。历史训练集中有一部引用了开发作品的真实书名，GM 和 D2 会使用参照。严格隔离时可排除相应 dev_reference=1 的样本。",
        "- [清单与校验值](manifest.json) 记录来源路径、文件指纹、分组数量和筛选统计。历史 v2、Skywork、试点副本和本次阶段导出均已排除。",""]
    (out/"README.md").write_text("\n".join(report),encoding="utf-8")
    manifest=dict(model=score.MODEL,teacher_policy=score.policy_hash("v3"),works=len(split_by_id),candidates=len(seen),
                  scalar_scores=n_scores,pairs=n_pairs,splits=splits,by_batch=batches_count,dimensions=totals,
                  by_split=per_split,legacy_valid_scores=legacy,F_gate=flags,generators=provenance,
                  cross_split_reference_links=len(reference_links),sources=FILES,
                  files={f.name:sha(f) for f in out.iterdir() if f.is_file() and f.name!="manifest.json"})
    write_json(out/"manifest.json",manifest)
    zip_tmp=DEST.with_suffix(".zip.tmp")
    with zipfile.ZipFile(zip_tmp,"w",zipfile.ZIP_DEFLATED,compresslevel=4) as archive:
        for path in sorted(out.iterdir()):
            archive.write(path,path.name)
    with zipfile.ZipFile(zip_tmp) as archive:
        assert archive.testzip() is None
        assert set(archive.namelist())==set(manifest["files"])|{"manifest.json"}
    out.rename(DEST)
    zip_tmp.rename(DEST.with_suffix(".zip"))
    print(DEST,n_scores,n_pairs,flush=True)


if __name__=="__main__":
    main()
