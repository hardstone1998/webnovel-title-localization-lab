"""Prepare single-title SFT datasets from v3 works for GRPO warm-start.

Reads ``data/processed/reward/dimension_v3_split_20261204/works/{train,dev}.jsonl``
and selects high-scoring, format-valid, F-gate-passing English titles per work
using the six integer teacher dimensions (F, GM, A, N, C1, D1). Preserves the
exact v3 leak-free ``group_id`` split and uses ``app.prompts.single_title`` with
``enable_thinking=False`` so SFT and GRPO prompts match token-for-token.

Note: v3 scores are DeepSeek teacher weak labels (not independent human labels).
This dataset is intended for warm-starting a small generator before GRPO.

Example:
    python -m training.prepare_sft --output outputs/sft/default
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from app.prompts.single_title import DIRECTIONS, single_title_prompt
from training.grpo_reward import check_format

SOURCE = Path("data/processed/reward/dimension_v3_split_20261204/works")
RM_FIELDS = ("source_title", "source_language", "target_language", "genre", "synopsis")
# First-round business weights restricted to the 6 integer-scored v3 dimensions.
SFT_WEIGHTS = {"F": 10.0, "GM": 25.0, "A": 25.0, "N": 15.0, "C1": 10.0, "D1": 10.0}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def select_candidates(
    work: dict,
    *,
    min_weighted: float = 6.5,
    min_f: float = 6.0,
    min_n: float = 6.0,
    min_gm: float = 5.0,
    top_k: int = 1,
    require_f_gate: bool = True,
) -> list[dict]:
    """Rank candidates of one work by 6-dim weighted score and return top-k passing filters."""
    gates = work.get("F_gate", {})
    scores = work.get("scores", {})
    weight_total = sum(SFT_WEIGHTS.values())
    ranked: list[tuple[tuple[float, float, float, float, str], dict]] = []
    seen_titles: set[str] = set()

    for cand in work.get("candidates", []):
        cid = cand["candidate_id"]
        if require_f_gate and gates.get(cid) != "passed_F_gate":
            continue
        clean, err = check_format(cand["title"])
        if err is not None or clean is None:
            continue
        norm_key = clean.lower()
        if norm_key in seen_titles:
            continue

        dim_scores: dict[str, float] = {}
        missing = False
        for dim in SFT_WEIGHTS:
            val = scores.get(dim, {}).get(cid, {}).get("score")
            if val is None:
                missing = True
                break
            dim_scores[dim] = float(val)
        if missing:
            continue

        weighted = sum(SFT_WEIGHTS[d] * dim_scores[d] for d in SFT_WEIGHTS) / weight_total
        if (
            weighted < min_weighted
            or dim_scores["F"] < min_f
            or dim_scores["N"] < min_n
            or dim_scores["GM"] < min_gm
        ):
            continue

        seen_titles.add(norm_key)
        # Tie-break deterministically: weighted -> F -> GM -> N -> candidate_id
        sort_key = (weighted, dim_scores["F"], dim_scores["GM"], dim_scores["N"], cid)
        ranked.append(
            (
                sort_key,
                {
                    "candidate_id": cid,
                    "title": clean,
                    "weighted_6d": round(weighted, 4),
                    "scores_6d": dim_scores,
                },
            )
        )

    ranked.sort(key=lambda item: (item[0][0], item[0][1], item[0][2], item[0][3]), reverse=True)
    return [item[1] for item in ranked[:top_k]]


def build_records(
    work: dict,
    selected: list[dict],
    directions: list[str],
) -> list[dict]:
    context = {k: work["context"][k] for k in RM_FIELDS}
    rows: list[dict] = []
    for direction in directions:
        prompt = single_title_prompt(context, None if direction == "default" else direction)
        for rank_idx, cand in enumerate(selected, start=1):
            rows.append(
                {
                    "work_id": work["work_id"],
                    "group_id": work["group_id"],
                    "split": work["split"],
                    "direction": direction,
                    "candidate_id": cand["candidate_id"],
                    "candidate_rank": rank_idx,
                    "prompt": prompt,
                    "target": cand["title"],
                    "rm_context": context,
                    "chat_template_kwargs": {"enable_thinking": False},
                    "label_source": "deepseek_v3_teacher_6d",
                    "weighted_6d": cand["weighted_6d"],
                    "scores_6d": cand["scores_6d"],
                }
            )
    return rows


def export_sft(
    source: Path,
    output: Path,
    directions: list[str],
    *,
    min_weighted: float = 6.5,
    min_f: float = 6.0,
    min_n: float = 6.0,
    min_gm: float = 5.0,
    top_k: int = 1,
    require_f_gate: bool = True,
) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    groups: dict[str, str] = {}
    works_seen: set[str] = set()
    split_stats: dict[str, dict] = {}
    output_hashes: dict[str, str] = {}

    # Never export test split for SFT training.
    for split in ("train", "dev"):
        src_path = source / f"{split}.jsonl"
        dst_path = output / f"{split}.jsonl"
        tmp_path = dst_path.with_suffix(".tmp")
        counts = Counter()
        written_rows = 0

        with src_path.open(encoding="utf8") as src, tmp_path.open("w", encoding="utf8") as dst:
            for line in src:
                if not line.strip():
                    continue
                work = json.loads(line)
                uid, group = work["work_id"], work["group_id"]
                if (
                    work["split"] != split
                    or uid in works_seen
                    or groups.setdefault(group, split) != split
                ):
                    raise ValueError(f"Duplicate work or split leakage detected for {uid} (group={group})")
                works_seen.add(uid)
                counts["total_works"] += 1

                selected = select_candidates(
                    work,
                    min_weighted=min_weighted,
                    min_f=min_f,
                    min_n=min_n,
                    min_gm=min_gm,
                    top_k=top_k,
                    require_f_gate=require_f_gate,
                )
                if not selected:
                    counts["skipped_works"] += 1
                    continue
                counts["kept_works"] += 1
                rows = build_records(work, selected, directions)
                for row in rows:
                    dst.write(json.dumps(row, ensure_ascii=False) + "\n")
                    written_rows += 1

        tmp_path.replace(dst_path)
        output_hashes[dst_path.name] = sha256_file(dst_path)
        split_stats[split] = {
            "total_works": counts["total_works"],
            "kept_works": counts["kept_works"],
            "skipped_works": counts["skipped_works"],
            "rows": written_rows,
        }
        print(f"{dst_path}: kept_works={counts['kept_works']}/{counts['total_works']}, rows={written_rows}")

    manifest = {
        "source": str(source),
        "label_source": "deepseek_v3_teacher_6d",
        "directions": directions,
        "filters": {
            "min_weighted": min_weighted,
            "min_f": min_f,
            "min_n": min_n,
            "min_gm": min_gm,
            "top_k": top_k,
            "require_f_gate": require_f_gate,
            "weights": SFT_WEIGHTS,
        },
        "splits": split_stats,
        "output_hashes": output_hashes,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    return manifest


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", type=Path, default=SOURCE)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--directions", nargs="+", choices=["default", *DIRECTIONS], default=["default"])
    p.add_argument("--min-weighted", type=float, default=6.5, help="Minimum 6-dim weighted teacher score")
    p.add_argument("--min-f", type=float, default=6.0, help="Minimum F (faithfulness) teacher score")
    p.add_argument("--min-n", type=float, default=6.0, help="Minimum N (naturalness) teacher score")
    p.add_argument("--min-gm", type=float, default=5.0, help="Minimum GM (genre/market fit) teacher score")
    p.add_argument("--top-k", type=int, default=1, help="Max top passing candidates per work")
    p.add_argument("--allow-failed-f-gate", action="store_true", help="Do not require passed_F_gate")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.top_k < 1:
        raise SystemExit("--top-k must be >= 1")
    export_sft(
        source=args.source,
        output=args.output,
        directions=list(dict.fromkeys(args.directions)),
        min_weighted=args.min_weighted,
        min_f=args.min_f,
        min_n=args.min_n,
        min_gm=args.min_gm,
        top_k=args.top_k,
        require_f_gate=not args.allow_failed_f_gate,
    )


if __name__ == "__main__":
    main()
