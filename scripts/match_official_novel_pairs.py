"""Merge independently fetched Qidian and WebNovel metadata into verified pairs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SEED = ROOT / "data/external/bilingual_novel_pairs_10000/golem/bookList.csv"
DEFAULT_CACHE = ROOT / "data/external/official_novel_metadata"
DEFAULT_OUTPUT = ROOT / "artifacts/official_bilingual_novel_pairs.csv"
DEFAULT_HIGH_OUTPUT = ROOT / "artifacts/official_bilingual_novel_pairs_high_confidence.csv"
DEFAULT_REPORT = ROOT / "artifacts/official_bilingual_novel_pairs_report.json"
MATCHER_VERSION = "official-pair-matcher-v1.0"

OUTPUT_FIELDS = [
    "pair_id",
    "qidian_book_id",
    "webnovel_book_id",
    "zh_title",
    "en_title",
    "author_zh",
    "author_en",
    "genre_zh",
    "genre_en",
    "zh_synopsis",
    "en_synopsis",
    "zh_url",
    "en_url",
    "translator_en",
    "qidian_status",
    "webnovel_status",
    "qidian_chapter_count",
    "webnovel_chapter_count",
    "pair_confidence",
    "confidence_tier",
    "pairing_basis",
    "metadata_completeness",
    "validation_notes",
    "mapping_source_url",
    "raw_qidian_path",
    "raw_webnovel_path",
    "collected_at",
    "matcher_version",
]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_jsonl(path: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return records
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            records[str(record["source_id"])] = record
    return records


def status_compatible(qidian_status: str, webnovel_status: str) -> bool | None:
    if not qidian_status or not webnovel_status:
        return None
    qidian_completed = qidian_status in {"完本", "已完结", "completed"}
    webnovel_completed = webnovel_status == "completed"
    return qidian_completed == webnovel_completed


def chapter_ratio(left: Any, right: Any) -> float | None:
    try:
        left_number, right_number = int(left), int(right)
    except (TypeError, ValueError):
        return None
    if max(left_number, right_number) == 0:
        return None
    return min(left_number, right_number) / max(left_number, right_number)


def score_pair(qidian: dict[str, Any] | None, webnovel: dict[str, Any] | None) -> tuple[float, list[str]]:
    notes: list[str] = []
    if not qidian or not webnovel:
        notes.append("one official source failed to produce valid metadata")
        return 0.55, notes

    score = 0.86  # pinned curated ID mapping is the candidate edge, not scraped metadata
    score += 0.06  # both independently fetched official records exist
    if qidian.get("title") and webnovel.get("title"):
        score += 0.015
    if qidian.get("author") and webnovel.get("author"):
        score += 0.015
    if qidian.get("synopsis") and webnovel.get("synopsis"):
        score += 0.015
    if qidian.get("genre") and webnovel.get("genre"):
        score += 0.005

    compatible = status_compatible(str(qidian.get("status", "")), str(webnovel.get("status", "")))
    if compatible is True:
        score += 0.01
    elif compatible is False:
        notes.append("completion status differs between official sources")
        score -= 0.06

    ratio = chapter_ratio(qidian.get("chapter_count"), webnovel.get("chapter_count"))
    if ratio is not None and ratio >= 0.85:
        score += 0.02
    elif ratio is not None and ratio < 0.60:
        notes.append(f"chapter counts differ substantially (ratio={ratio:.2f})")
        score -= 0.10

    has_translators = bool(webnovel.get("translators"))
    if not has_translators:
        notes.append("WebNovel record has no translator metadata; it may be an original English work")
        score -= 0.02
    if ratio is not None and ratio < 0.60 and not has_translators:
        notes.append("strong mismatch rule: chapter conflict plus missing translator metadata")
        score -= 0.09
    if webnovel.get("is_mtl"):
        notes.append("WebNovel marks this record as machine translated")
    return min(score, 0.99), notes


def confidence_tier(score: float, completeness: float) -> str:
    if score >= 0.94 and completeness >= 0.80:
        return "high"
    if score >= 0.78:
        return "medium"
    return "needs_review"


def completeness_for(qidian: dict[str, Any] | None, webnovel: dict[str, Any] | None) -> float:
    values = [
        qidian.get("title") if qidian else "",
        webnovel.get("title") if webnovel else "",
        qidian.get("author") if qidian else "",
        webnovel.get("author") if webnovel else "",
        qidian.get("genre") if qidian else "",
        webnovel.get("genre") if webnovel else "",
        qidian.get("synopsis") if qidian else "",
        webnovel.get("synopsis") if webnovel else "",
        qidian.get("source_url") if qidian else "",
        webnovel.get("source_url") if webnovel else "",
    ]
    return sum(bool(value) for value in values) / len(values)


def make_pair_id(qidian_id: str, webnovel_id: str) -> str:
    return hashlib.sha1(f"qidian:{qidian_id}|webnovel:{webnovel_id}".encode()).hexdigest()


def build_row(
    seed: dict[str, str],
    qidian: dict[str, Any] | None,
    webnovel: dict[str, Any] | None,
    collected_at: str,
) -> dict[str, Any]:
    qidian_id = seed["qidianBookId"].strip()
    webnovel_id = seed["webnovelBookId"].strip()
    completeness = completeness_for(qidian, webnovel)
    score, notes = score_pair(qidian, webnovel)
    return {
        "pair_id": make_pair_id(qidian_id, webnovel_id),
        "qidian_book_id": qidian_id,
        "webnovel_book_id": webnovel_id,
        "zh_title": qidian.get("title", "") if qidian else "",
        "en_title": webnovel.get("title", "") if webnovel else "",
        "author_zh": qidian.get("author", "") if qidian else "",
        "author_en": webnovel.get("author", "") if webnovel else "",
        "genre_zh": qidian.get("genre", "") if qidian else "",
        "genre_en": webnovel.get("genre", "") if webnovel else "",
        "zh_synopsis": qidian.get("synopsis", "") if qidian else "",
        "en_synopsis": webnovel.get("synopsis", "") if webnovel else "",
        "zh_url": qidian.get("canonical_url", "") if qidian else seed.get("qidianUrl", ""),
        "en_url": webnovel.get("source_url", "") if webnovel else seed.get("webnovelUrl", ""),
        "translator_en": " | ".join(webnovel.get("translators", [])) if webnovel else "",
        "qidian_status": qidian.get("status", "") if qidian else "",
        "webnovel_status": webnovel.get("status", "") if webnovel else "",
        "qidian_chapter_count": qidian.get("chapter_count", "") if qidian else "",
        "webnovel_chapter_count": webnovel.get("chapter_count", "") if webnovel else "",
        "pair_confidence": f"{score:.3f}",
        "confidence_tier": confidence_tier(score, completeness),
        "pairing_basis": "pinned curated Qidian/WebNovel ID edge; metadata independently refreshed from both official sources",
        "metadata_completeness": f"{completeness:.2%}",
        "validation_notes": "; ".join(notes),
        "mapping_source_url": "https://github.com/GOLEM-lab/Qidian_Webnovel_DataCollection/blob/464fb9faf10be0b4f5952c1fe54161ca77912311/data/bookList.csv",
        "raw_qidian_path": qidian.get("raw_path", "") if qidian else "",
        "raw_webnovel_path": webnovel.get("raw_path", "") if webnovel else "",
        "collected_at": collected_at,
        "matcher_version": MATCHER_VERSION,
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=Path, default=DEFAULT_SEED)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--high-output", type=Path, default=DEFAULT_HIGH_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    qidian_records = load_jsonl(args.cache_dir / "normalized/qidian.jsonl")
    webnovel_records = load_jsonl(args.cache_dir / "normalized/webnovel.jsonl")
    with args.seed.open(encoding="utf-8-sig", newline="") as handle:
        seeds = list(csv.DictReader(handle))
    collected_at = utc_now()
    rows = [
        build_row(
            seed,
            qidian_records.get(seed["qidianBookId"].strip()),
            webnovel_records.get(seed["webnovelBookId"].strip()),
            collected_at,
        )
        for seed in seeds
    ]
    write_csv(args.output, rows)
    high_rows = [row for row in rows if row["confidence_tier"] == "high"]
    write_csv(args.high_output, high_rows)
    missing_fields = {
        field: sum(not row[field] for row in rows)
        for field in (
            "zh_title",
            "en_title",
            "author_zh",
            "author_en",
            "genre_zh",
            "genre_en",
            "zh_synopsis",
            "en_synopsis",
            "zh_url",
            "en_url",
        )
    }
    report = {
        "records": len(rows),
        "high_confidence_records": len(high_rows),
        "confidence_tiers": dict(Counter(row["confidence_tier"] for row in rows)),
        "metadata_completeness": dict(Counter(row["metadata_completeness"] for row in rows)),
        "missing_fields": missing_fields,
        "qidian_normalized_records": len(qidian_records),
        "webnovel_normalized_records": len(webnovel_records),
        "output": str(args.output.resolve()),
        "high_output": str(args.high_output.resolve()),
        "generated_at": collected_at,
        "matcher_version": MATCHER_VERSION,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.report.with_suffix(args.report.suffix + ".tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(args.report)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
