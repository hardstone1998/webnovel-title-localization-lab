"""Select 500 strictly unseen Qidian novels and export single-title prompts for baseline evaluation."""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import random
import unicodedata
from collections import Counter
from pathlib import Path

from app.prompts.single_title import single_title_prompt

DEFAULT_SOURCE = Path("data/processed/qidian_public_metadata_20261026/qidian_enriched_metadata.jsonl")
DEFAULT_OUTPUT = Path("outputs/baseline_unseen_500_20261208")
V3_ASSIGNMENTS = Path("data/processed/reward/dimension_v3_split_20261204/assignments.csv")
RM_COVERAGE = Path("reports/rm_coverage_20261207/results.json")


def norm(text: str | None) -> str:
    return " ".join(unicodedata.normalize("NFKC", str(text or "")).strip().lower().split())


def collect_used_entities() -> tuple[set[str], set[str], set[str], set[str]]:
    used_ids: set[str] = set()
    used_titles: set[str] = set()
    used_authors: set[str] = set()
    used_syns: set[str] = set()

    if V3_ASSIGNMENTS.exists():
        with V3_ASSIGNMENTS.open(encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                wid = str(row.get("work_id") or "")
                if wid:
                    used_ids.add(wid)
                    if ":" in wid:
                        used_ids.add(wid.split(":", 1)[1])
                if row.get("title_zh"):
                    used_titles.add(norm(row["title_zh"]))
                if row.get("author"):
                    used_authors.add(norm(row["author"]))

    patterns = [
        "data/processed/reward/**/works/*.jsonl",
        "data/processed/reward/**/request_inputs.jsonl",
        "data/processed/novel_pairs/*.jsonl",
    ]
    for pattern in patterns:
        for path_str in glob.glob(pattern, recursive=True):
            with open(path_str, encoding="utf8") as f:
                for line in f:
                    try:
                        d = json.loads(line)
                    except Exception:
                        continue
                    wid = str(d.get("work_id") or d.get("book_id") or "")
                    if wid:
                        used_ids.add(wid)
                        if ":" in wid:
                            used_ids.add(wid.split(":", 1)[1])
                    ctx = d.get("context") or d
                    for k in ("source_title", "chinese_title", "qidian_title", "title"):
                        if ctx.get(k):
                            used_titles.add(norm(ctx[k]))
                    for k in ("author", "qidian_author"):
                        if ctx.get(k):
                            used_authors.add(norm(ctx[k]))
                    if ctx.get("synopsis"):
                        used_syns.add(norm(ctx["synopsis"])[:80])

    if RM_COVERAGE.exists():
        with RM_COVERAGE.open(encoding="utf8") as f:
            cov = json.load(f)
            items = cov if isinstance(cov, list) else cov.get("works", [])
            for item in items:
                if isinstance(item, dict):
                    if item.get("source_title"):
                        used_titles.add(norm(item["source_title"]))
                    if item.get("work_id"):
                        used_ids.add(str(item["work_id"]))

    return used_ids, used_titles, used_authors, used_syns


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--count", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument("--max-synopsis-chars", type=int, default=1500)
    args = parser.parse_args()

    used_ids, used_titles, used_authors, used_syns = collect_used_entities()

    pool: list[dict] = []
    seen_titles: set[str] = set()
    seen_authors: set[str] = set()
    seen_syns: set[str] = set()
    total_scanned = 0

    with args.source.open(encoding="utf8") as f:
        for line in f:
            total_scanned += 1
            d = json.loads(line)
            bid = str(d.get("qidian_book_id") or "").strip()
            title_raw = (d.get("qidian_title") or "").strip()
            author_raw = (d.get("qidian_author") or "").strip()
            genre = (d.get("genre") or "").strip()
            synopsis = (d.get("synopsis") or "").strip()

            if not bid or not title_raw or not genre or genre.lower() == "unspecified":
                continue
            if len(synopsis) < 30 or len(synopsis) > args.max_synopsis_chars:
                continue

            ntitle = norm(title_raw)
            nauthor = norm(author_raw)
            nsyn = norm(synopsis)[:80]

            if (
                bid in used_ids
                or ntitle in used_titles
                or (nauthor and nauthor in used_authors)
                or nsyn in used_syns
            ):
                continue
            if ntitle in seen_titles or (nauthor and nauthor in seen_authors) or nsyn in seen_syns:
                continue

            seen_titles.add(ntitle)
            if nauthor:
                seen_authors.add(nauthor)
            seen_syns.add(nsyn)
            pool.append(d)

    if len(pool) < args.count:
        raise SystemExit(f"Only {len(pool)} clean unseen works found, need {args.count}")

    rng = random.Random(args.seed)
    selected = rng.sample(pool, args.count)
    selected.sort(key=lambda x: int(x["qidian_book_id"]) if str(x["qidian_book_id"]).isdigit() else str(x["qidian_book_id"]))

    args.output.mkdir(parents=True, exist_ok=True)
    prompts_path = args.output / "prompts.jsonl"
    genre_counts: Counter[str] = Counter()

    with prompts_path.open("w", encoding="utf8") as dst:
        for d in selected:
            bid = str(d["qidian_book_id"]).strip()
            author = (d.get("qidian_author") or "").strip()
            genre = (d.get("genre") or "").strip()
            context = {
                "source_title": (d.get("qidian_title") or "").strip(),
                "source_language": "zh-CN",
                "target_language": "en-US",
                "genre": genre,
                "synopsis": (d.get("synopsis") or "").strip(),
            }
            row = {
                "work_id": f"qidian:{bid}",
                "group_id": f"qidian_author:{author}" if author else f"qidian:{bid}",
                "split": "baseline_unseen_500",
                "direction": "default",
                "prompt": single_title_prompt(context, None),
                "rm_context": context,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            dst.write(json.dumps(row, ensure_ascii=False) + "\n")
            genre_counts[genre] += 1

    manifest = {
        "source": str(args.source),
        "total_scanned": total_scanned,
        "clean_unseen_pool": len(pool),
        "selected_count": len(selected),
        "seed": args.seed,
        "max_synopsis_chars": args.max_synopsis_chars,
        "excluded_sets": {
            "used_ids": len(used_ids),
            "used_titles": len(used_titles),
            "used_authors": len(used_authors),
            "used_synopsis_prefixes": len(used_syns),
        },
        "prompts_sha256": sha256(prompts_path),
        "top_genres": genre_counts.most_common(15),
    }
    manifest_path = args.output / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(f"Wrote {len(selected)} prompts to {prompts_path} (pool={len(pool)}, sha256={manifest['prompts_sha256'][:12]})")


if __name__ == "__main__":
    main()
