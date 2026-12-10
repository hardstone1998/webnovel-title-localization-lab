"""Probe whether the platform RM transfers beyond its weak-label train/dev works.

The probe uses generated-vs-generated titles only. It has no preference labels,
so its output is a diagnostic and must not be reported as style accuracy.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "data/processed/reward/platform_rm_pilot_20261022"
WEAK = ROOT / "data/processed/reward/platform_rm_weak_trial_20261023"
STYLE = ROOT / "data/processed/reward/platform_style_trial_20261023"
MAX_TOKENS = 768


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(output_dir: Path, works_per_platform: int) -> None:
    works_path = PILOT / "works.jsonl"
    candidates_path = PILOT / "review_prep/candidates.jsonl"
    key_path = PILOT / "review_prep/review_key.private.jsonl"
    validity_path = PILOT / "validity_assist/results/model_validity_review.csv"
    excluded = {
        row["work_id"]
        for split in ("train", "dev")
        for row in read_jsonl(WEAK / f"{split}.metadata.jsonl")
    }
    excluded.update(case["work_id"] for case in json.loads((STYLE / "cases.json").read_text(encoding="utf-8"))["cases"])
    works = {row["work_id"]: row for row in read_jsonl(works_path)}
    review_id = {row["candidate_id"]: row["review_id"] for row in read_jsonl(key_path)}
    with validity_path.open(encoding="utf-8-sig", newline="") as stream:
        validity = {row["review_id"]: row for row in csv.DictReader(stream)}

    by_work_generator: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for candidate in read_jsonl(candidates_path):
        work_id = candidate["work_id"]
        if work_id in excluded or candidate["source_type"] != "model":
            continue
        if validity[review_id[candidate["candidate_id"]]]["provisional_validity"] != "valid":
            continue
        by_work_generator[(work_id, candidate["generator"])].append(candidate)

    pairs_by_work: dict[str, list[dict]] = defaultdict(list)
    for (work_id, generator), candidates in sorted(by_work_generator.items()):
        by_strategy: dict[str, list[dict]] = defaultdict(list)
        for candidate in candidates:
            by_strategy[candidate["strategy"]].append(candidate)
        if len(by_strategy) < 2:
            continue
        left, right = [sorted(rows, key=lambda row: row["candidate_id"])[0] for _, rows in sorted(by_strategy.items())[:2]]
        if left["title"].casefold().strip() == right["title"].casefold().strip():
            continue
        token = hashlib.sha256(f"{work_id}|{generator}".encode()).hexdigest()
        if int(token[0], 16) % 2:
            left, right = right, left
        work = works[work_id]
        pairs_by_work[work_id].append({
            "pair_id": token[:24],
            "work_id": work_id,
            "target_platform": work["platform"],
            "genre_stratum": work["genre_stratum"],
            "genre": work["genre_original"],
            "synopsis": work["synopsis"],
            "title_a": left["title"],
            "title_b": right["title"],
            "candidate_a": left["candidate_id"],
            "candidate_b": right["candidate_id"],
            "generator": generator,
        })

    selected: list[dict] = []
    for platform in ("webnovel", "tapread"):
        available = [work_id for work_id, rows in pairs_by_work.items() if works[work_id]["platform"] == platform and len(rows) == 2]
        available.sort(key=lambda work_id: hashlib.sha256(work_id.encode()).hexdigest())
        strata = sorted({works[work_id]["genre_stratum"] for work_id in available})
        chosen: list[str] = []
        for stratum in strata:
            match = next((work_id for work_id in available if works[work_id]["genre_stratum"] == stratum), None)
            if match is not None and len(chosen) < works_per_platform:
                chosen.append(match)
        chosen.extend(work_id for work_id in available if work_id not in chosen)
        chosen = chosen[:works_per_platform]
        if len(chosen) != works_per_platform:
            raise ValueError(f"Only {len(chosen)} eligible {platform} works; requested {works_per_platform}")
        for work_id in chosen:
            selected.extend(sorted(pairs_by_work[work_id], key=lambda row: row["generator"]))
    assert not {row["work_id"] for row in selected} & excluded
    assert all(row["title_a"] != row["title_b"] for row in selected)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "probe_pairs.jsonl"
    output_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in selected), encoding="utf-8")
    manifest = {
        "purpose": "generated-vs-generated transfer diagnostic for target_market_fit; no gold preference labels",
        "works": len({row["work_id"] for row in selected}),
        "pairs": len(selected),
        "by_platform": {platform: sum(row["target_platform"] == platform for row in selected) for platform in ("webnovel", "tapread")},
        "excluded_train_dev_and_style_trial_works": len(excluded),
        "provisional_validity": "both titles model-screened valid, not human-confirmed",
        "input_sha256": {str(path.relative_to(ROOT)): digest(path) for path in (works_path, candidates_path, key_path, validity_path)},
        "probe_sha256": digest(output_path),
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


def score(model_dir: Path, adapter_dir: Path, input_path: Path, output_path: Path) -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, BitsAndBytesConfig

    rows = read_jsonl(input_path)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    tokenizer.padding_side = "right"
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        llm_int8_skip_modules=["score"],
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        model_dir,
        num_labels=1,
        quantization_config=quantization,
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
        local_files_only=True,
    ).eval()

    def reward(row: dict, platform: str, title: str) -> float:
        prompt = (
            "Suggest an English novel title suited to the naming style of the target platform.\n"
            f"Target platform: {platform}\nGenre: {row['genre']}\n"
            f"Synopsis: {row['synopsis']}\nReturn only the title."
        )
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}, {"role": "assistant", "content": title}],
            tokenize=True,
        )
        if len(ids) > MAX_TOKENS:
            raise ValueError(f"Overlong probe {row['pair_id']}: {len(ids)} tokens")
        inputs = tokenizer.pad({"input_ids": [ids]}, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            return float(model(**inputs).logits.float().item())

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output: dict[str, dict] = {row["pair_id"]: dict(row) for row in rows}
    for model_name in ("base", "tuned"):
        if model_name == "tuned":
            model = PeftModel.from_pretrained(model, adapter_dir, is_trainable=False).eval()
        for row in rows:
            platform = row["target_platform"]
            other = "tapread" if platform == "webnovel" else "webnovel"
            for name, target in (("target", platform), ("swapped", other)):
                a = reward(row, target, row["title_a"])
                b = reward(row, target, row["title_b"])
                output[row["pair_id"]][f"{model_name}_{name}"] = {"a": a, "b": b, "margin_a_minus_b": a - b}
            print(json.dumps({"model": model_name, "pair_id": row["pair_id"]}), flush=True)
    output_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in output.values()), encoding="utf-8")
    print(f"Saved {len(output)} pairs to {output_path}")


def summarize(scores_path: Path, judgments_path: Path, output_path: Path) -> None:
    rows = read_jsonl(scores_path)
    judgments_data = json.loads(judgments_path.read_text(encoding="utf-8"))
    judgments = {
        (item["work_id"], item["generator"]): item
        for item in judgments_data["judgments"]
    }
    if len(judgments) != len(judgments_data["judgments"]):
        raise ValueError("Duplicate exploratory judgment")
    detail = []
    for row in rows:
        judgment = judgments.get((row["work_id"], row["generator"]))
        preferred = judgment["preference"] if judgment else None
        item = {
            "pair_id": row["pair_id"],
            "work_id": row["work_id"],
            "platform": row["target_platform"],
            "title_a": row["title_a"],
            "title_b": row["title_b"],
            "exploratory_preference": preferred,
        }
        for model_name in ("base", "tuned"):
            for target in ("target", "swapped"):
                margin = row[f"{model_name}_{target}"]["margin_a_minus_b"]
                item[f"{model_name}_{target}_margin"] = margin
                item[f"{model_name}_{target}_choice"] = "A" if margin > 1e-6 else "B" if margin < -1e-6 else "tie"
            item[f"{model_name}_agrees_exploratory"] = (
                item[f"{model_name}_target_choice"] == preferred if preferred else None
            )
            item[f"{model_name}_platform_flip"] = (
                item[f"{model_name}_target_choice"] != item[f"{model_name}_swapped_choice"]
            )
        detail.append(item)

    def stats(subset: list[dict]) -> dict:
        labeled = [item for item in subset if item["exploratory_preference"]]
        return {
            "pairs": len(subset),
            "labeled_pairs": len(labeled),
            "base_exploratory_agreement": sum(item["base_agrees_exploratory"] for item in labeled),
            "tuned_exploratory_agreement": sum(item["tuned_agrees_exploratory"] for item in labeled),
            "base_platform_choice_flips": sum(item["base_platform_flip"] for item in subset),
            "tuned_platform_choice_flips": sum(item["tuned_platform_flip"] for item in subset),
        }

    report = {
        "status": "exploratory_only",
        "limitation": "Codex development judgments are not independent human platform-style labels; platform flips do not establish correctness.",
        "label_source": judgments_data["label_source"],
        "scores_sha256": digest(scores_path),
        "judgments_sha256": digest(judgments_path),
        "overall": stats(detail),
        "by_platform": {platform: stats([item for item in detail if item["platform"] == platform]) for platform in ("webnovel", "tapread")},
        "detail": detail,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("status", "overall", "by_platform")}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--output-dir", type=Path, required=True)
    prep.add_argument("--works-per-platform", type=int, default=6)
    run = sub.add_parser("score")
    run.add_argument("--model-dir", type=Path, required=True)
    run.add_argument("--adapter-dir", type=Path, required=True)
    run.add_argument("--input", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    report = sub.add_parser("summarize")
    report.add_argument("--scores", type=Path, required=True)
    report.add_argument("--judgments", type=Path, required=True)
    report.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.output_dir, args.works_per_platform)
    elif args.command == "score":
        score(args.model_dir, args.adapter_dir, args.input, args.output)
    else:
        summarize(args.scores, args.judgments, args.output)


if __name__ == "__main__":
    main()
