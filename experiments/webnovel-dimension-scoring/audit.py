"""Verify exported scores against accepted replies and produce a compact run audit."""
import csv
import argparse
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
import hashlib
import json

from score import POLICIES, ROOT, RULES, check, decode, jobs, pack, policy_hash, save


def rubric_version(manifest):
    for version in POLICIES:
        if policy_hash(version) == manifest["policy_sha256"]:
            return version
    raise ValueError("Unknown scoring rubric fingerprint")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def report_checkpoints(pool, out, teacher_scores):
    """Measure usable output and agreement when some of the model's jobs failed validation."""
    manifest = read(out / "manifest.json")
    inputs = list(jobs(pool))
    version = rubric_version(manifest)
    job_hash = hashlib.sha256(pack([(name, data) for name, _, data in inputs]).encode()).hexdigest()
    if manifest["job_inputs_sha256"] != job_hash:
        raise ValueError("The checkpoint manifest does not match this prompt and candidate pool")
    with teacher_scores.open(encoding="utf-8-sig", newline="") as handle:
        teacher = {
            (row["work_id"], row["dimension"], row["candidate_id"]): row
            for row in csv.DictReader(handle)
        }
    totals = {dimension: Counter() for dimension in RULES}
    books = defaultdict(list)
    scored = []
    for name, work, data in inputs:
        dimension = data["dimension"]
        count = totals[dimension]
        count["expected_requests"] += 1
        count["expected_candidates"] += len(data["candidates"])
        path = out / "responses" / (name + ".json")
        raw = list((out / "raw" / name).glob("*.json"))
        count["api_responses"] += len(raw)
        if not path.exists():
            count["requests_without_valid_reply" if raw else "requests_without_reply"] += 1
            continue
        rec = read(path)
        assert rec["work_id"] == work["work_id"] and rec["dimension"] == dimension
        check(rec["result"], data, version)
        for raw_path in raw:
            envelope = read(raw_path)
            if envelope["id"] == rec["response_id"]:
                assert envelope["model"] == manifest["model"]
                assert envelope["choices"][0]["finish_reason"] == "stop"
                assert decode(envelope["choices"][0]["message"]["content"]) == rec["result"]
                break
        else:
            raise ValueError(f"Missing original reply for accepted request {name}")
        count["accepted_requests"] += 1
        for candidate in data["candidates"]:
            cid = candidate["candidate_id"]
            result = rec["result"][cid]
            reference = teacher[work["work_id"], dimension, cid]
            assert reference["title"] == candidate["title"]
            original = int(reference["score"]) if reference["score"] else None
            model_score = result["score"]
            count["accepted_abstentions" if model_score is None else "scored_candidates"] += 1
            count["paired_scores"] += original is not None and model_score is not None
            books[dimension, work["work_id"]].append((original, model_score))
            scored.append({
                "work_id": work["work_id"], "source_title": reference["source_title"],
                **candidate, "dimension": dimension, "model_score": model_score,
                "reason": result["reason"], "deepseek_score": original,
            })
    for (dimension, _), pairs in books.items():
        for (teacher_a, model_a), (teacher_b, model_b) in combinations(pairs, 2):
            if None in (teacher_a, teacher_b, model_a, model_b) or teacher_a == teacher_b:
                continue
            outcome = (
                "model_ties" if model_a == model_b
                else "agree" if (teacher_a > teacher_b) == (model_a > model_b)
                else "opposite"
            )
            totals[dimension][outcome] += 1
    names = (
        "expected_requests", "accepted_requests", "requests_without_valid_reply",
        "requests_without_reply", "api_responses", "expected_candidates",
        "scored_candidates", "accepted_abstentions", "paired_scores",
        "agree", "opposite", "model_ties",
    )
    with (out / "checkpoint_comparison.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["dimension", *names])
        writer.writeheader()
        for dimension, count in totals.items():
            writer.writerow({"dimension": dimension, **{key: count[key] for key in names}})
    if scored:
        with (out / "accepted_checkpoint_scores.csv").open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(scored[0]))
            writer.writeheader()
            writer.writerows(scored)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--batch-dir",type=Path,default=ROOT)
    parser.add_argument("--output-dir",type=Path)
    parser.add_argument("--checkpoint-report",type=Path,metavar="DEEPSEEK_CSV")
    args=parser.parse_args()
    result_dir=args.batch_dir/"results"
    OUT=args.output_dir or (result_dir/"v3" if (result_dir/"v3"/"manifest.json").exists() else result_dir)
    manifest=read(OUT/"manifest.json")
    model=manifest["model"]
    version=rubric_version(manifest)
    pool=read(args.batch_dir/"pool.json")
    if args.checkpoint_report:
        report_checkpoints(pool, OUT, args.checkpoint_report)
        return
    with (OUT/"scores.csv").open(encoding="utf-8-sig",newline="") as f:
        rows=list(csv.DictReader(f))
    index={(r["work_id"],r["candidate_id"],r["dimension"]):r for r in rows}
    assert len(index)==len(rows)==len(pool["works"])*8*len(RULES)
    ledger=[]
    tokens=count=0
    for name,w,data in jobs(pool):
        dim=data["dimension"]
        rec=read(OUT/"responses"/(name+".json"))
        check(rec["result"],data,version)
        if dim=="D2":
            assert len(data["candidates"])==1 and "context" not in data
        for c in data["candidates"]:
            k=(w["work_id"],c["candidate_id"],dim)
            r=rec["result"][c["candidate_id"]]
            out=index[k]
            assert out["score"]==("" if r["score"] is None else str(r["score"]))
            assert out["reason"]==r["reason"] and out["title"]==c["title"]
        found=False
        for f in sorted((OUT/"raw"/name).glob("*.json")):
            envelope=read(f)
            assert envelope["model"]==model
            count+=1
            tokens+=envelope["usage"]["total_tokens"]
            if envelope["id"]==rec["response_id"]:
                assert decode(envelope["choices"][0]["message"]["content"])==rec["result"]
                found=True
        assert found
        ledger.append({"job":name,"work_id":w["work_id"],"input_hash":rec["input_hash"],"response_id":rec["response_id"]})
    assert len({item["response_id"] for item in ledger})==len(ledger)
    with (OUT/"F_first_group.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["work_id","source_title","candidate_id","title","score","source_anchor","teacher_reason"])
        for row in rows:
            if row["dimension"]=="F" and row["rank_group"]=="1":
                writer.writerow([row[k] for k in ("work_id","source_title","candidate_id","title","score")]
                                +[json.loads(row["detail"])["anchor"],row["reason"]])
    with (OUT/"request_index.jsonl").open("w",encoding="utf8") as f:
        for item in ledger:
            f.write(json.dumps(item)+"\n")
    save(OUT/"audit.json",{"accepted":len(ledger),"api_responses_including_retries":count,
                          "reported_tokens_including_retries":tokens,"validated_rows":len(rows),
                          "scores_sha256":hashlib.sha256((OUT/"scores.csv").read_bytes()).hexdigest()})


if __name__=="__main__":
    main()
