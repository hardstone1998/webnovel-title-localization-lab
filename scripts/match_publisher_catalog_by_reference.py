"""Match official Chinese and English publisher records through bilingual aliases."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import crawl_official_novel_metadata as metadata
import match_official_catalog_by_reference as reference_matcher

DEFAULT_QIDIAN = ROOT / "data/external/official_novel_metadata/normalized/qidian.jsonl"
DEFAULT_ENGLISH_DIR = ROOT / "data/external/official_publisher_catalogs/normalized"
DEFAULT_REFERENCE = reference_matcher.DEFAULT_REFERENCE
DEFAULT_OUTPUT = ROOT / "artifacts/official_publisher_bilingual_pairs.csv"
DEFAULT_HIGH = ROOT / "artifacts/official_publisher_bilingual_pairs_high_confidence.csv"
DEFAULT_REPORT = ROOT / "artifacts/official_publisher_bilingual_pairs_report.json"
VERSION = "official-publisher-reference-pivot-v1.0"
FIELDS = (
    "pair_id",
    "zh_source",
    "zh_source_id",
    "en_source",
    "en_source_id",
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
    "reference_id",
    "reference_title",
    "mapping_method",
    "mapping_evidence",
    "pair_confidence",
    "confidence_tier",
    "metadata_completeness",
    "validation_notes",
    "raw_zh_path",
    "raw_en_path",
    "matcher_version",
)


def author_matches(value: Any, aliases: set[str]) -> bool:
    official = reference_matcher.normalize_title(value)
    return any(
        alias == official
        or (min(len(alias), len(official)) >= 4 and (alias in official or official in alias))
        for alias in aliases
    )


def core_completeness(chinese: dict[str, Any], english: dict[str, Any]) -> float:
    values = (
        chinese.get("title"),
        english.get("title"),
        chinese.get("author"),
        english.get("author"),
        chinese.get("genre"),
        english.get("genre"),
        chinese.get("synopsis"),
        english.get("synopsis"),
        chinese.get("source_url"),
        english.get("source_url"),
    )
    return sum(bool(value) for value in values) / len(values)


def score_edge(
    chinese: dict[str, Any],
    english: dict[str, Any],
    reference: dict[str, Any],
) -> tuple[float, list[str], list[str]]:
    score = 0.75
    evidence = ["official Chinese and English titles uniquely hit the same reference record"]
    notes: list[str] = []
    zh_source = str(chinese.get("source", "qidian"))
    if reference_matcher.publisher_contains(reference, "original_publisher", zh_source):
        score += 0.07
        evidence.append(f"reference original publisher is {zh_source}")
    else:
        notes.append(f"reference does not confirm {zh_source} as original publisher")
    en_source = str(english.get("source", ""))
    if reference_matcher.publisher_contains(reference, "english_publisher", en_source):
        score += 0.07
        evidence.append(f"reference English publisher is {en_source}")
    else:
        notes.append(f"reference does not confirm {en_source} as English publisher")
    if author_matches(
        chinese.get("author"), reference_matcher.author_names(reference, chinese=True)
    ):
        score += 0.03
        evidence.append("Chinese author exactly matches a reference alias")
    if author_matches(
        english.get("author"), reference_matcher.author_names(reference, chinese=False)
    ):
        score += 0.03
        evidence.append("English author exactly matches a reference alias")
    return min(score, 0.99), evidence, notes


def make_row(
    chinese: dict[str, Any], english: dict[str, Any], reference_id: str, reference: dict[str, Any]
) -> dict[str, Any]:
    score, evidence, notes = score_edge(chinese, english, reference)
    complete = core_completeness(chinese, english)
    identity = (
        f"{chinese['source']}:{chinese['source_id']}|"
        f"{english['source']}:{english['source_id']}"
    )
    return {
        "pair_id": hashlib.sha1(identity.encode()).hexdigest(),
        "zh_source": chinese["source"],
        "zh_source_id": chinese["source_id"],
        "en_source": english["source"],
        "en_source_id": english["source_id"],
        "zh_title": chinese.get("title", ""),
        "en_title": english.get("title", ""),
        "author_zh": chinese.get("author", ""),
        "author_en": english.get("author", ""),
        "genre_zh": chinese.get("genre", ""),
        "genre_en": english.get("genre", ""),
        "zh_synopsis": chinese.get("synopsis", ""),
        "en_synopsis": english.get("synopsis", ""),
        "zh_url": chinese.get("canonical_url") or chinese.get("source_url", ""),
        "en_url": english.get("canonical_url") or english.get("source_url", ""),
        "reference_id": reference_id,
        "reference_title": reference.get("name", ""),
        "mapping_method": "unique_reference_title_pivot",
        "mapping_evidence": "; ".join(evidence),
        "pair_confidence": f"{score:.3f}",
        "confidence_tier": reference_matcher.tier(score, complete),
        "metadata_completeness": f"{complete:.2%}",
        "validation_notes": "; ".join(notes),
        "raw_zh_path": chinese.get("raw_path", ""),
        "raw_en_path": english.get("raw_path", ""),
        "matcher_version": VERSION,
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qidian", type=Path, default=DEFAULT_QIDIAN)
    parser.add_argument("--english-dir", type=Path, default=DEFAULT_ENGLISH_DIR)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--high-output", type=Path, default=DEFAULT_HIGH)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    references, zh_index, en_index = reference_matcher.load_reference(args.reference)
    chinese = {
        f"qidian:{key}": row
        for key, row in reference_matcher.load_jsonl(args.qidian).items()
    }
    for path in sorted(args.english_dir.glob("*.jsonl")):
        for key, row in reference_matcher.load_jsonl(path).items():
            if str(row.get("language", "")).casefold().startswith("zh"):
                chinese[f"{row['source']}:{key}"] = row
    chinese_refs, ambiguous_chinese = reference_matcher.unique_reference_map(chinese, zh_index)
    by_reference: dict[str, list[str]] = defaultdict(list)
    for source_id, reference_id in chinese_refs.items():
        by_reference[reference_id].append(source_id)

    rows: list[dict[str, Any]] = []
    source_stats: dict[str, dict[str, int]] = {}
    for path in sorted(args.english_dir.glob("*.jsonl")):
        english = reference_matcher.load_jsonl(path)
        if not english or all(str(row.get("language", "")).casefold().startswith("zh") for row in english.values()):
            continue
        english_refs, ambiguous = reference_matcher.unique_reference_map(english, en_index)
        matched = 0
        for english_id, reference_id in english_refs.items():
            chinese_ids = by_reference.get(reference_id, [])
            if len(chinese_ids) != 1:
                continue
            rows.append(
                make_row(
                    chinese[chinese_ids[0]],
                    english[english_id],
                    reference_id,
                    references[reference_id],
                )
            )
            matched += 1
        source_stats[path.stem] = {
            "records": len(english),
            "unique_reference_matches": len(english_refs),
            "ambiguous_title_matches": len(ambiguous),
            "paired_to_qidian": matched,
        }

    rows.sort(key=lambda row: (row["en_source"], row["en_source_id"]))
    high_rows = [
        row for row in rows
        if row["confidence_tier"] == "high" and row["metadata_completeness"] == "100.00%"
    ]
    write_csv(args.output, rows)
    write_csv(args.high_output, high_rows)
    report = {
        "records": len(rows),
        "high_confidence_records": len(high_rows),
        "confidence_tiers": dict(Counter(row["confidence_tier"] for row in rows)),
        "chinese_records": len(chinese),
        "chinese_sources": dict(Counter(row["source"] for row in chinese.values())),
        "ambiguous_qidian_title_matches": len(ambiguous_chinese),
        "source_stats": source_stats,
        "output": str(args.output.resolve()),
        "high_output": str(args.high_output.resolve()),
        "matcher_version": VERSION,
    }
    metadata.atomic_write_text(args.report, json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
