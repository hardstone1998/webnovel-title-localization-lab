"""Prepare single-title SFT datasets from gpt-6.2-sol generated candidate pools.

Reads the three gpt-6.2-sol generation batches (30 + 168 + 500 = 698 works),
aligns ``context["genre"]`` to ``genre_zh`` (matching ``grpo/default`` and
``baseline_unseen_500_20261208``), filters out format-invalid titles via
``training.grpo_reward.check_format``, optionally excludes held-out evaluation
works to prevent leakage, and splits deterministically by work into train/dev.

Example:
    python -m training.prepare_sft_sol --output outputs/sft/sol_default
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from app.prompts.single_title import single_title_prompt
from training.grpo_reward import check_format

DEFAULT_BATCHES = [
    Path("artifacts/openai-paired-generation-30-20261206"),
    Path("artifacts/openai-sol-generation-168-20261206"),
    Path("artifacts/openai-sol-generation-500-20261208"),
]
DEFAULT_EXCLUDE = Path("outputs/baseline_unseen_500_20261208/prompts.jsonl")
DEFAULT_SLOTS = [
    "short_canonical_translation",
    "anchor_preserving_market_title",
    "controlled_market_localization",
]
MODEL_SUBDIR = "gpt-6.2-sol"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_exclude_ids(paths: list[Path]) -> set[str]:
    excluded: set[str] = set()
    for path in paths:
        if not path.exists():
            continue
        with path.open(encoding="utf8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                wid = row.get("work_id") or row.get("sample_id") or row.get("source", {}).get("sample_id")
                if wid:
                    excluded.add(wid)
    return excluded


def load_batch_works(batch_dir: Path, model_subdir: str = MODEL_SUBDIR) -> list[dict]:
    req_files = sorted(batch_dir.glob("requests-*.jsonl"))
    if not req_files:
        raise FileNotFoundError(f"No requests-*.jsonl found in {batch_dir}")
    sources: dict[str, dict] = {}
    with req_files[0].open(encoding="utf8") as stream:
        for line in stream:
            if not line.strip():
                continue
            src = json.loads(line)["source"]
            sources[src["sample_id"]] = src

    works_dir = batch_dir / model_subdir / "works"
    if not works_dir.exists():
        raise FileNotFoundError(f"Missing {works_dir}")

    works: list[dict] = []
    for cset_path in sorted(works_dir.glob("*/candidate_set.json")):
        cset = json.loads(cset_path.read_text(encoding="utf8"))
        wid = cset["sample_id"]
        src = sources.get(wid)
        if src is None:
            raise KeyError(f"{wid} from {cset_path} not found in {req_files[0]}")
        context = {
            "source_title": src["source_title"],
            "source_language": src.get("source_language", "zh-CN"),
            "target_language": src.get("target_language", "en-US"),
            "genre": src.get("genre_zh") or src["genre"],
            "synopsis": src["synopsis"],
        }
        works.append(
            {
                "work_id": wid,
                "group_id": wid,
                "batch": batch_dir.name,
                "context": context,
                "candidates": cset.get("candidates", []),
            }
        )
    return works


def select_sol_candidates(
    candidates: list[dict],
    *,
    slots: list[str] | None = None,
    strategies: list[str] | None = None,
    per_work: int | None = None,
) -> list[dict]:
    """Select format-valid, deduplicated candidates from a gpt-6.2-sol candidate pool."""
    valid_pool: list[dict] = []
    seen_norm: set[str] = set()
    for cand in candidates:
        strat = cand.get("strategy")
        if strategies and strat not in strategies:
            continue
        clean, err = check_format(cand.get("title", ""))
        if err is not None or clean is None:
            continue
        norm_key = clean.lower()
        if norm_key in seen_norm:
            continue
        seen_norm.add(norm_key)
        valid_pool.append(
            {
                "candidate_id": cand["candidate_id"],
                "title": clean,
                "strategy": strat,
                "coverage_slot": cand.get("provenance", {}).get("coverage_slot"),
                "ordinal": cand.get("ordinal"),
            }
        )

    if not slots or slots == ["all"]:
        return valid_pool[:per_work] if per_work else valid_pool

    by_slot = {c["coverage_slot"]: c for c in valid_pool if c.get("coverage_slot")}
    picked: list[dict] = []
    picked_ids: set[str] = set()
    for slot in slots:
        item = by_slot.get(slot)
        if item and item["candidate_id"] not in picked_ids:
            picked.append(item)
            picked_ids.add(item["candidate_id"])

    target_n = per_work if per_work is not None else len(slots)
    if len(picked) < target_n:
        for item in valid_pool:
            if item["candidate_id"] not in picked_ids:
                picked.append(item)
                picked_ids.add(item["candidate_id"])
                if len(picked) >= target_n:
                    break
    return picked[:target_n]


def export_sol_sft(
    batches: list[Path],
    output: Path,
    *,
    mode: str = "default",
    slots: list[str] | None = None,
    strategies: list[str] | None = None,
    per_work: int | None = None,
    exclude_paths: list[Path] | None = None,
    dev_ratio: float = 0.1,
    seed: int = 20261209,
) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    excluded_ids = load_exclude_ids(exclude_paths or [])

    all_works: list[dict] = []
    seen_works: set[str] = set()
    skipped_excluded: list[str] = []
    skipped_duplicate: list[str] = []
    batch_counts = Counter()

    for batch_dir in batches:
        for work in load_batch_works(batch_dir):
            wid = work["work_id"]
            if wid in seen_works:
                skipped_duplicate.append(wid)
                continue
            seen_works.add(wid)
            if wid in excluded_ids:
                skipped_excluded.append(wid)
                continue
            all_works.append(work)
            batch_counts[batch_dir.name] += 1

    if not all_works:
        raise SystemExit("No works remaining after filtering")

    rng = random.Random(seed)
    order = list(range(len(all_works)))
    rng.shuffle(order)
    n_dev = max(1, int(round(len(all_works) * dev_ratio))) if dev_ratio > 0 and len(all_works) > 1 else 0
    dev_idx = set(order[:n_dev])

    splits_works = {
        "train": [all_works[i] for i in range(len(all_works)) if i not in dev_idx],
        "dev": [all_works[i] for i in range(len(all_works)) if i in dev_idx],
    }

    split_stats: dict[str, dict] = {}
    output_hashes: dict[str, str] = {}
    for split, works in splits_works.items():
        dst_path = output / f"{split}.jsonl"
        tmp_path = dst_path.with_suffix(".tmp")
        kept_works = 0
        written_rows = 0
        with tmp_path.open("w", encoding="utf8") as dst:
            for work in works:
                selected = select_sol_candidates(
                    work["candidates"],
                    slots=slots,
                    strategies=strategies,
                    per_work=per_work,
                )
                if not selected:
                    continue
                kept_works += 1
                for rank_idx, cand in enumerate(selected, start=1):
                    direction = cand["strategy"] if mode == "directed" else "default"
                    prompt = single_title_prompt(
                        work["context"],
                        None if direction == "default" else direction,
                    )
                    row = {
                        "work_id": work["work_id"],
                        "group_id": work["group_id"],
                        "split": split,
                        "direction": direction,
                        "batch": work["batch"],
                        "candidate_id": cand["candidate_id"],
                        "candidate_rank": rank_idx,
                        "strategy": cand["strategy"],
                        "coverage_slot": cand["coverage_slot"],
                        "prompt": prompt,
                        "target": cand["title"],
                        "rm_context": work["context"],
                        "chat_template_kwargs": {"enable_thinking": False},
                        "label_source": "gpt-6.2-sol_distillation",
                    }
                    dst.write(json.dumps(row, ensure_ascii=False) + "\n")
                    written_rows += 1
        tmp_path.replace(dst_path)
        output_hashes[dst_path.name] = sha256_file(dst_path)
        split_stats[split] = {
            "total_works": len(works),
            "kept_works": kept_works,
            "rows": written_rows,
        }
        print(f"{dst_path}: kept_works={kept_works}/{len(works)}, rows={written_rows}")

    manifest = {
        "label_source": "gpt-6.2-sol_distillation",
        "batches": [str(b) for b in batches],
        "batch_kept_works": dict(batch_counts),
        "excluded_sources": [str(p) for p in (exclude_paths or [])],
        "excluded_work_count": len(skipped_excluded),
        "duplicate_work_count": len(skipped_duplicate),
        "mode": mode,
        "slots": slots,
        "strategies": strategies,
        "per_work": per_work,
        "dev_ratio": dev_ratio,
        "seed": seed,
        "splits": split_stats,
        "output_hashes": output_hashes,
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    return manifest


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--batches", type=Path, nargs="+", default=DEFAULT_BATCHES)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--mode", choices=["default", "directed"], default="default",
                   help="'default' uses un-directed prompt; 'directed' matches each candidate's strategy")
    p.add_argument("--slots", nargs="+", default=DEFAULT_SLOTS,
                   help="coverage slots to pick per work, or 'all'")
    p.add_argument("--strategies", nargs="+", choices=["source_title", "synopsis", "market_localized"], default=None)
    p.add_argument("--per-work", type=int, default=None, help="max titles per work")
    p.add_argument("--exclude-jsonl", type=Path, nargs="*", default=[DEFAULT_EXCLUDE],
                   help="JSONL files whose work_ids must be excluded to avoid eval leakage")
    p.add_argument("--no-exclude", action="store_true", help="include all works without excluding eval overlap")
    p.add_argument("--dev-ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=20261209)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    exclude = [] if args.no_exclude else (args.exclude_jsonl or [])
    export_sol_sft(
        batches=args.batches,
        output=args.output,
        mode=args.mode,
        slots=args.slots,
        strategies=args.strategies,
        per_work=args.per_work,
        exclude_paths=exclude,
        dev_ratio=args.dev_ratio,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
