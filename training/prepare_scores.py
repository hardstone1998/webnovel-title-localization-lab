"""Publish a deterministic work-group split of the frozen DeepSeek score export."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from .data import normalized_title, read_verified, sha256
from .score_prompts import PROMPTS

SOURCE = Path("data/processed/reward/deepseek_flash_preannotation_500_20261104")
CATALOG = Path("data/processed/reward/matched_title_candidates_20261101/works.jsonl")
RELEASE = Path("data/processed/reward/deepseek_score_rm_v1")
SPLITS = ("train", "dev", "test")
SEED = 20261108
LABEL_SOURCE = "deepseek_flash_model_preannotation"
RUBRIC = "manual-title-rubric-v1-draft"


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def read_jsonl(path):
    with path.open(encoding="utf-8-sig") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def assign_splits(tasks, catalog):
    parent = {work_id: work_id for work_id in tasks}

    def root(work_id):
        while parent[work_id] != work_id:
            work_id = parent[work_id]
        return work_id

    seen = {}
    for work_id, task in sorted(tasks.items()):
        public = task["input"]
        context = public["context"]
        work = catalog[work_id]
        signatures = list({
            "webnovel_book_id": work.get("webnovel_book_id"),
            "qidian_book_id": work.get("qidian_book_id"),
            "source_title": normalized_title(context["source_title"]),
            "synopsis": normalized_title(context["synopsis"]),
        }.items())
        signatures.extend(
            ("candidate_title", normalized_title(candidate["title"]))
            for candidate in public["candidates"]
        )
        for key, value in signatures:
            if value:
                earlier = seen.setdefault((key, value), work_id)
                a, b = sorted((root(work_id), root(earlier)))
                parent[b] = a

    groups = defaultdict(list)
    for work_id in tasks:
        groups[root(work_id)].append(work_id)
    assignment = {}
    train_end, dev_end = round(len(tasks) * 0.8), round(len(tasks) * 0.9)
    for group in sorted(groups, key=lambda g: fingerprint([SEED, g])):
        count = len(assignment)
        split = "train" if count < train_end else "dev" if count < dev_end else "test"
        assignment.update({work_id: (split, group) for work_id in groups[group]})
    return assignment


def prepare(source, catalog_path, output):
    manifest_path = source / "manifest.json"
    selection_path = source / "selection.private.json"
    labels_path = source / "annotations.model.jsonl"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["label_source"] != LABEL_SOURCE or manifest["model"] != "deepseek-flash":
        raise ValueError("Expected the DeepSeek Flash model preannotation export")
    source_hashes = manifest["source_hashes"]
    catalog_key = "request_inputs.jsonl" if "request_inputs.jsonl" in source_hashes else "works.jsonl"
    if sha256(catalog_path) != source_hashes[catalog_key]:
        raise ValueError("Work catalog differs from the original annotation batch")
    id_key = "pair_id" if catalog_key == "request_inputs.jsonl" else "work_id"
    catalog = {row[id_key]: row for row in read_jsonl(catalog_path)}
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    tasks = {task["work_id"]: task for task in selection}
    if len(selection) != len(tasks) or set(tasks) != set(manifest["selected_work_ids"]):
        raise ValueError("Selection differs from the annotated work inventory")

    candidates, context_hashes = {}, {}
    for work_id, task in tasks.items():
        public = task["input"]
        if fingerprint(public) != task["input_sha256"] or public["target_platform"] != "webnovel":
            raise ValueError(f"Unexpected annotation input for {work_id}")
        context_hashes[work_id] = fingerprint(public["context"])
        for candidate in public["candidates"]:
            key = (work_id, candidate["candidate_id"])
            if key in candidates:
                raise ValueError(f"Duplicate candidate in selection: {key}")
            candidates[key] = candidate["title"]

    assignment = assign_splits(tasks, catalog)
    rows = {split: [] for split in SPLITS}
    seen = set()
    for row in read_jsonl(labels_path):
        work_id = row["work_id"]
        key = (work_id, row["candidate_id"])
        if (
            key in seen or candidates.get(key) != row["title"]
            or context_hashes.get(work_id) != row["context_sha256"]
            or row["model"] != "deepseek-flash" or row["label_source"] != LABEL_SOURCE
            or row["human_reviewed"] is not False or row["rubric_version"] != RUBRIC
            or set(row["dimensions"]) != set(PROMPTS)
        ):
            raise ValueError(f"Unexpected annotation for {key}")
        seen.add(key)
        scores = {}
        for name, item in row["dimensions"].items():
            value = item["score"]
            if item["status"] == "scored" and type(value) is int and 1 <= value <= 10:
                scores[name] = value
            elif item["status"] != "unjudgeable" or value is not None:
                raise ValueError(f"Invalid score for {key} / {name}")
        split, group = assignment[work_id]
        public = tasks[work_id]["input"]
        rows[split].append({
            "work_id": work_id, "group_id": group, "candidate_id": key[1],
            "target_platform": public["target_platform"], "context": public["context"],
            "title": row["title"], "scores": scores,
        })
    if seen != set(candidates) or not all(rows.values()):
        raise ValueError("Expected all selected candidates and three nonempty splits")

    output.mkdir(parents=True)
    inventory = {
        "seed": SEED, "label_source": LABEL_SOURCE, "rubric_version": RUBRIC,
        "source_run_fingerprint": manifest["run_fingerprint"],
        "input_hashes": {p.name: sha256(p) for p in
                         (manifest_path, selection_path, labels_path, catalog_path)},
        "output_hashes": {}, "splits": {},
    }
    if catalog_key == "request_inputs.jsonl":
        inventory["teacher_prompt_hashes"] = {
            key: manifest[key] for key in ("rubric_sha256", "style_reference_sha256")
        }
    for split, items in rows.items():
        path = output / f"{split}.jsonl"
        items.sort(key=lambda row: (row["work_id"], row["candidate_id"]))
        with path.open("w", encoding="utf-8", newline="\n") as handle:
            for row in items:
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        counts = Counter(d for row in items for d in row["scores"])
        inventory["output_hashes"][path.name] = sha256(path)
        inventory["splits"][split] = {
            "works": len({r["work_id"] for r in items}),
            "groups": len({r["group_id"] for r in items}),
            "candidates": len(items), "scores": counts.total(), "by_dimension": dict(counts),
        }
    (output / "manifest.json").write_text(json.dumps(inventory, indent=2) + "\n", encoding="utf-8")
    return inventory


def load_scores(folder, split, manifest):
    return read_verified(folder, f"{split}.jsonl", manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--catalog", type=Path, default=CATALOG)
    parser.add_argument("--output", type=Path, default=RELEASE)
    args = parser.parse_args()
    print(json.dumps(prepare(args.source, args.catalog, args.output), indent=2))


if __name__ == "__main__":
    main()
