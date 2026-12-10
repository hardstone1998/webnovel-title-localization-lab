"""Freeze the three v2 teacher batches into one scalar-reward training release."""
import csv
import hashlib
import json
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from score import jobs, pack, policy_hash

DATA = Path(__file__).resolve().parent / "results" / "data"
PROMPTS = {
    "F": "语义忠实：核对原书名最重要的对象、关系或转折，简介用于核验。只在本维扣事实错误。",
    "GM": "题材与平台适配：结合给定参照判断类型、基调及平台命名形式。",
    "A": "读者吸引：假设标题的卖点成立，评价目标读者想点开的动机。",
    "N": "英文地道度：评价语法、搭配、词序、语域及读感。",
    "C1": "首读明确度：一遍阅读能否看清对象、动作及修饰指向。",
    "C2": "无冗余程度：只有能够删除且不改变对象、关系、限定、语气或读感的片段才扣分；残缺不扣分。",
    "D1": "易记度：看过一次后复述标题的难易；语法错误本身不加减分。",
    "D2": "同题材区分度：与给定的真实同题材书名比较，判断具体混淆点及可区分的线索。",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def norm(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())


def main():
    records = defaultdict(list)
    sources = {}
    partitions = defaultdict(set)
    all_keys = set()
    expected_policy = policy_hash("v2")
    for batch in (ROOT, ROOT / "batch_02", ROOT / "batch_03"):
        pool_path = batch / "pool.json"
        raw = batch / "results/scores.csv"
        manifest = json.loads((batch / "results/manifest.json").read_text("utf8"))
        audit = json.loads((batch / "results/audit.json").read_text("utf8"))
        assert manifest["policy_sha256"] == expected_policy and digest(pool_path) == manifest["dataset_sha256"]
        assert digest(raw) == audit["scores_sha256"]
        pool = json.loads(pool_path.read_text("utf8"))
        sources[batch.name] = {"pool": digest(pool_path), "scores": digest(raw)}
        with raw.open(encoding="utf-8-sig", newline="") as handle:
            labels = {(r["work_id"], r["dimension"], r["candidate_id"]): r for r in csv.DictReader(handle)}
        for _, work, data in jobs(pool):
            dim = data["dimension"]
            split = work["split"]
            assert split in ("train", "dev")
            ctx = work["context"]
            partitions[split].update((work["work_id"], norm(ctx["source_title"]), norm(ctx["synopsis"])))
            evidence = {k: v for k, v in data.items() if k not in ("candidates", "dimension")}
            prompt = "按以下维度评估一个英文书名，1 分最低，10 分最高。\n" + PROMPTS[dim]
            if evidence:
                prompt += "\n" + pack(evidence)
            for candidate in data["candidates"]:
                key = work["work_id"], dim, candidate["candidate_id"]
                assert key not in all_keys
                all_keys.add(key)
                label = labels.pop(key)
                assert label["title"] == candidate["title"]
                if not label["score"] or (dim in ("GM", "D2") and not data["references"]):
                    continue
                records[split].append({
                    "work_id": key[0], "dimension": dim, "candidate_id": key[2],
                    "score": int(label["score"]), "messages": [
                        {"role": "user", "content": prompt}, {"role": "assistant", "content": candidate["title"]},
                    ],
                })
        assert not labels
    assert not partitions["train"] & partitions["dev"]
    assert len(all_keys) == 38400 and sum(map(len, records.values())) == 32631
    DATA.mkdir(parents=True, exist_ok=True)
    inventory = {"sources": sources, "teacher_policy": expected_policy, "splits": {}}
    for split, rows in records.items():
        path = DATA / (split + ".jsonl")
        payload = "".join(pack(row) + "\n" for row in rows).encode()
        if path.exists() and path.read_bytes() != payload:
            raise RuntimeError(f"Release contents changed: {path}")
        path.write_bytes(payload)
        inventory["splits"][split] = dict(works=len({r["work_id"] for r in rows}), rows=len(rows),
                                          dimensions=Counter(r["dimension"] for r in rows), sha256=digest(path))
    (DATA / "manifest.json").write_text(json.dumps(inventory, indent=2), encoding="utf8")
    print(json.dumps(inventory["splits"], indent=2))


if __name__ == "__main__":
    main()
