"""Select a reproducible, unlabelled WebNovel/TapRead reward-model pilot."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/processed/reward/platform_inventory_20261017/official"
OUTPUT = ROOT / "data/processed/reward/platform_rm_pilot_20261022"
QUOTAS = {"Urban": 18, "Fantasy": 18, "Eastern/Xianxia": 16, "Games": 4, "Sci-fi": 4}
ORDER = ("Games", "Sci-fi", "Eastern/Xianxia", "Fantasy", "Urban")


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def normalized_title(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", unicodedata.normalize("NFKC", title).casefold())


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def category(row: dict) -> str | None:
    genre = row["genre"]
    if row["source"] == "webnovel":
        return {"Eastern": "Eastern/Xianxia"}.get(genre, genre) if genre in {
            "Urban", "Fantasy", "Eastern", "Games", "Sci-fi"
        } else None
    tags = {tag.strip().casefold() for tag in genre.split("|")}
    if tags & {"game", "games", "gaming", "virtual reality"}:
        return "Games"
    if tags & {"sci-fi", "science fiction"}:
        return "Sci-fi"
    if tags & {"xianxia", "xuanhuan", "cultivation", "eastern fantasy"}:
        return "Eastern/Xianxia"
    if "fantasy" in tags:
        return "Fantasy"
    if "urban" in tags:
        return "Urban"
    return None


def eligible(row: dict, duplicate_titles: set[str]) -> bool:
    return bool(
        row.get("title")
        and len(row.get("synopsis", "")) >= 100
        and "\ufffd" not in row["title"]
        and "\ufffd" not in row["synopsis"]
        and not row["synopsis_audit"]["review_reasons"]
        and not row["frozen_title_overlap"]
        and normalized_title(row["title"]) not in duplicate_titles
        and category(row) in QUOTAS
    )


def select(rows: list[dict], duplicate_titles: set[str], platform: str) -> tuple[list[dict], dict]:
    pool = [row for row in rows if eligible(row, duplicate_titles)]
    selected: list[dict] = []
    counts = Counter()
    for genre in ORDER:
        candidates = sorted(
            (row for row in pool if category(row) == genre),
            key=lambda row: digest(("platform-rm-pilot-v1:" + row["work_id"]).encode()),
        )
        if len(candidates) < QUOTAS[genre]:
            raise ValueError(f"{platform} {genre}: only {len(candidates)} eligible, need {QUOTAS[genre]}")
        chosen = candidates[: QUOTAS[genre]]
        selected.extend(chosen)
        counts[genre] = len(chosen)
    if len({row["work_id"] for row in selected}) != 60:
        raise ValueError(f"{platform}: selection is not 60 unique works")
    return selected, {"eligible": len(pool), "selected": dict(counts)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise SystemExit(f"Refusing to overwrite existing pilot: {args.output_dir}")

    paths = {platform: SOURCE / f"{platform}.jsonl" for platform in ("webnovel", "tapread")}
    records = {platform: read_jsonl(path) for platform, path in paths.items()}
    title_counts = Counter(normalized_title(row["title"]) for rows in records.values() for row in rows)
    duplicate_titles = {title for title, count in title_counts.items() if count > 1}
    selected: list[dict] = []
    stats: dict = {}
    for platform, rows in records.items():
        sample, stats[platform] = select(rows, duplicate_titles, platform)
        for row in sample:
            selected.append({
                "work_id": row["work_id"],
                "platform": platform,
                "genre_stratum": category(row),
                "genre_original": row["genre"],
                "official_title": row["title"],
                "synopsis": row["synopsis"],
                "synopsis_sha256": row["synopsis_audit"]["current_synopsis_sha256"],
                "source_url": row["source_url"],
                "source_raw_sha256": row["raw_sha256"],
                "work_type_signal": "translation" if row.get("translators") else "unknown",
                "entity_review_status": "pending",
                "genre_comparability_status": "pending",
                "split": None,
                "training_ready": False,
            })
    selected.sort(key=lambda row: (row["platform"], row["genre_stratum"], row["work_id"]))
    data = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in selected).encode("utf-8")
    manifest = {
        "version": "platform-rm-pilot-selection-v1",
        "purpose": "unlabelled candidate-generation and blind-annotation pilot",
        "seed": "platform-rm-pilot-v1",
        "quotas_per_platform": QUOTAS,
        "works": len(selected),
        "selection_stats": stats,
        "exclusions": "review flags, frozen exact overlap, title/synopsis replacement characters, synopsis under 100 characters, duplicate normalized official titles",
        "genre_mapping_note": "Eastern and Xianxia are exploratory strata, not equivalent genre labels; manually review before analysis",
        "source_sha256": {platform: digest(path.read_bytes()) for platform, path in paths.items()},
        "selection_sha256": digest(data),
        "status": "selection only; entity review and split assignment pending; no preference labels",
    }
    args.output_dir.mkdir(parents=True)
    (args.output_dir / "works.jsonl").write_bytes(data)
    (args.output_dir / "selection_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"output": str(args.output_dir), **stats}, ensure_ascii=False))


if __name__ == "__main__":
    main()
