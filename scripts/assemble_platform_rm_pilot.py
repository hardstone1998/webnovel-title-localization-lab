"""Assemble unlabelled candidates and a source-blind validity review sheet."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "data/processed/reward/platform_rm_pilot_20261022"


def sha(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def model_dir(base: Path, model: str) -> Path:
    return base / "generated" / re.sub(r"[^A-Za-z0-9_.-]", "_", model)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-dir", type=Path, default=PILOT)
    parser.add_argument("--models", nargs=2, default=["qwen3-title-candidates-v1", "llama3.1:8b-instruct-q4_K_M"])
    args = parser.parse_args()
    output = args.pilot_dir / "review_prep"
    if output.exists():
        raise SystemExit(f"Refusing to overwrite existing review preparation: {output}")
    works_path = args.pilot_dir / "works.jsonl"
    works = read_jsonl(works_path)
    candidates = []
    review_key = []
    review_rows = []
    errors = []
    for work in works:
        work_id = work["work_id"]
        official = {
            "candidate_id": sha((work_id + "|official|" + work["official_title"]).encode())[:24],
            "work_id": work_id, "platform": work["platform"],
            "title": work["official_title"], "source_type": "official",
            "generator": None, "strategy": None, "label_status": "unreviewed",
        }
        pool = [official]
        for model in args.models:
            path = model_dir(args.pilot_dir, model) / (work_id.replace(":", "_") + ".json")
            if not path.is_file():
                errors.append(f"missing {model} {work_id}")
                continue
            generated = json.loads(path.read_text(encoding="utf-8"))
            if generated.get("status") != "success" or generated.get("source_synopsis_sha256") != work["synopsis_sha256"]:
                errors.append(f"failed or stale {model} {work_id}")
                continue
            for item in generated["candidates"]:
                pool.append({
                    "candidate_id": item["candidate_id"], "work_id": work_id,
                    "platform": work["platform"], "title": item["title"],
                    "source_type": "model", "generator": model,
                    "strategy": item["strategy"], "generation_prompt_version": generated["prompt_version"],
                    "generation_context_sha256": generated["context_sha256"],
                    "generation_prompt_sha256": generated["prompt_sha256"],
                    "label_status": "unreviewed",
                })
        if len(pool) != 9:
            errors.append(f"expected 9 raw candidates, got {len(pool)} for {work_id}")
        candidates.extend(pool)
        # Sort by a stable hash so reviewers cannot infer source from position.
        for item in sorted(pool, key=lambda c: sha(("blind-v1|" + c["candidate_id"]).encode())):
            review_id = sha(("validity-review-v1|" + item["candidate_id"]).encode())[:24]
            review_rows.append({
                "review_id": review_id, "work_id": work_id, "platform": work["platform"],
                "genre": work["genre_original"], "synopsis": work["synopsis"],
                "candidate_title": item["title"], "validity": "", "error_type": "", "evidence": "",
                "confidence": "", "reviewer_id": "",
            })
            review_key.append({"review_id": review_id, "candidate_id": item["candidate_id"],
                               "work_id": work_id, "source_type": item["source_type"],
                               "generator": item["generator"]})
    if errors:
        raise SystemExit("Incomplete candidate pool:\n" + "\n".join(errors[:25]) +
                         (f"\n... {len(errors)} errors total" if len(errors) > 25 else ""))
    if len({item["candidate_id"] for item in candidates}) != len(candidates):
        raise SystemExit("Duplicate candidate IDs")
    output.mkdir(parents=True)
    for name, rows in (("candidates.jsonl", candidates), ("review_key.private.jsonl", review_key)):
        data = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)
        (output / name).write_text(data, encoding="utf-8")
    with (output / "validity_review.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(review_rows[0]))
        writer.writeheader()
        writer.writerows(review_rows)
    summary = {
        "version": "platform-rm-pilot-review-prep-v1",
        "works": len(works), "raw_candidates": len(candidates),
        "candidate_sources": dict(Counter(item["generator"] or "official" for item in candidates)),
        "models": args.models, "works_sha256": sha(works_path.read_bytes()),
        "file_sha256": {path.name: sha(path.read_bytes()) for path in output.iterdir()},
        "status": "unreviewed; no validity or preference labels; entity and genre review pending",
        "next": "complete title-level validity review, then select 4-6 informative valid pairs per work",
    }
    (output / "manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
