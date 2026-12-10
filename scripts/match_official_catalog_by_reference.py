"""Match independently crawled Qidian and WebNovel catalogs through title aliases.

The local NovelUpdates snapshot is used only as a bilingual alias bridge.  A
new automatic edge is emitted only when the official Chinese title and the
official English title each uniquely identify the same Chinese-origin reference
record.  Curated Qidian/WebNovel ID edges are retained and scored separately.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import crawl_official_novel_metadata as metadata
import match_official_novel_pairs as curated_matcher

DEFAULT_CACHE = ROOT / "data/external/official_novel_metadata"
DEFAULT_REFERENCE = ROOT / "data/external/bilingual_novel_pairs_10000/shaido987/novels_0.1.5.json"
DEFAULT_CURATED = ROOT / "data/external/bilingual_novel_pairs_10000/golem/bookList.csv"
DEFAULT_OUTPUT = ROOT / "artifacts/official_catalog_bilingual_pairs.csv"
DEFAULT_HIGH = ROOT / "artifacts/official_catalog_bilingual_pairs_high_confidence.csv"
DEFAULT_REPORT = ROOT / "artifacts/official_catalog_bilingual_pairs_report.json"
CJK_RE = re.compile(r"[\u3400-\u9fff]")
VERSION = "official-reference-pivot-matcher-v1.0"

FIELDS = (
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
    "reference_id",
    "reference_title",
    "mapping_method",
    "mapping_evidence",
    "pair_confidence",
    "confidence_tier",
    "metadata_completeness",
    "validation_notes",
    "raw_qidian_path",
    "raw_webnovel_path",
    "collected_at",
    "matcher_version",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def normalize_title(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value or "")).casefold()
    return "".join(character for character in text if character.isalnum())


def names_for(record: dict[str, Any]) -> tuple[set[str], set[str]]:
    values = [record.get("name", ""), *(record.get("assoc_names") or [])]
    zh_names = {normalize_title(value) for value in values if CJK_RE.search(str(value or ""))}
    en_names = {
        normalize_title(value) for value in values if value and not CJK_RE.search(str(value))
    }
    return zh_names - {""}, en_names - {""}


def author_names(record: dict[str, Any], *, chinese: bool) -> set[str]:
    values = record.get("authors") or []
    return {
        normalize_title(value)
        for value in values
        if value and bool(CJK_RE.search(str(value))) == chinese
    } - {""}


def publisher_contains(record: dict[str, Any], field: str, name: str) -> bool:
    value = record.get(field)
    if isinstance(value, list):
        text = " ".join(map(str, value))
    else:
        text = str(value or "")
    return name.casefold() in text.casefold()


def load_reference(
    path: Path,
) -> tuple[dict[str, dict[str, Any]], dict[str, set[str]], dict[str, set[str]]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    references: dict[str, dict[str, Any]] = {}
    zh_index: dict[str, set[str]] = defaultdict(set)
    en_index: dict[str, set[str]] = defaultdict(set)
    for item in payload:
        if (
            not isinstance(item, dict)
            or str(item.get("original_language", "")).casefold() != "chinese"
        ):
            continue
        reference_id = str(item.get("id", "")).strip()
        if not reference_id:
            continue
        zh_names, en_names = names_for(item)
        if not zh_names or not en_names:
            continue
        references[reference_id] = item
        for name in zh_names:
            zh_index[name].add(reference_id)
        for name in en_names:
            en_index[name].add(reference_id)
    return references, zh_index, en_index


def load_jsonl(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    records: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                record = json.loads(line)
                records[str(record["source_id"])] = record
    return records


def unique_reference_map(
    records: dict[str, dict[str, Any]],
    index: dict[str, set[str]],
) -> tuple[dict[str, str], dict[str, list[str]]]:
    result: dict[str, str] = {}
    ambiguous: dict[str, list[str]] = {}
    for source_id, record in records.items():
        candidates = index.get(normalize_title(record.get("title")), set())
        if len(candidates) == 1:
            result[source_id] = next(iter(candidates))
        elif len(candidates) > 1:
            ambiguous[source_id] = sorted(candidates, key=int)
    return result, ambiguous


def curated_edges(path: Path) -> dict[tuple[str, str], dict[str, str]]:
    edges: dict[tuple[str, str], dict[str, str]] = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            qidian_id = row.get("qidianBookId", "").strip()
            webnovel_id = row.get("webnovelBookId", "").strip()
            if qidian_id and webnovel_id:
                edges[(qidian_id, webnovel_id)] = row
    return edges


def completeness(qidian: dict[str, Any], webnovel: dict[str, Any]) -> float:
    values = (
        qidian.get("title"),
        webnovel.get("title"),
        qidian.get("author"),
        webnovel.get("author"),
        qidian.get("genre"),
        webnovel.get("genre"),
        qidian.get("synopsis"),
        webnovel.get("synopsis"),
        qidian.get("source_url"),
        webnovel.get("source_url"),
    )
    return sum(bool(value) for value in values) / len(values)


def score_reference_edge(
    qidian: dict[str, Any],
    webnovel: dict[str, Any],
    reference: dict[str, Any],
) -> tuple[float, list[str], list[str]]:
    score = 0.75
    evidence = ["official titles uniquely hit the same bilingual reference record"]
    notes: list[str] = []
    qidian_publisher = publisher_contains(reference, "original_publisher", "qidian")
    webnovel_publisher = publisher_contains(reference, "english_publisher", "webnovel")
    if qidian_publisher:
        score += 0.07
        evidence.append("reference original publisher is Qidian")
    if webnovel_publisher:
        score += 0.07
        evidence.append("reference English publisher is WebNovel")
    zh_authors = author_names(reference, chinese=True)
    en_authors = author_names(reference, chinese=False)
    if normalize_title(qidian.get("author")) in zh_authors:
        score += 0.03
        evidence.append("Qidian author exactly matches a Chinese reference alias")
    if normalize_title(webnovel.get("author")) in en_authors:
        score += 0.03
        evidence.append("WebNovel author exactly matches an English reference alias")
    ratio = curated_matcher.chapter_ratio(
        qidian.get("chapter_count"), webnovel.get("chapter_count")
    )
    if ratio is not None and ratio >= 0.80:
        score += 0.03
        evidence.append(f"chapter counts are compatible (ratio={ratio:.2f})")
    elif ratio is not None and ratio < 0.60:
        score -= 0.20
        notes.append(f"chapter counts conflict (ratio={ratio:.2f})")
    status = curated_matcher.status_compatible(
        str(qidian.get("status", "")), str(webnovel.get("status", ""))
    )
    if status is True:
        score += 0.01
    elif status is False:
        score -= 0.05
        notes.append("completion status differs")
    if webnovel.get("translators"):
        score += 0.01
        evidence.append("WebNovel exposes translator metadata")
    if not (qidian_publisher and webnovel_publisher):
        notes.append("reference publisher evidence is incomplete")
    return min(score, 0.99), evidence, notes


def tier(score: float, completeness_value: float) -> str:
    if score >= 0.94 and completeness_value >= 0.80:
        return "high"
    if score >= 0.82:
        return "medium"
    return "needs_review"


def make_row(
    qidian: dict[str, Any],
    webnovel: dict[str, Any],
    *,
    reference_id: str,
    reference: dict[str, Any] | None,
    mapping_method: str,
    collected_at: str,
) -> dict[str, Any]:
    if mapping_method == "curated_id_edge":
        score, notes = curated_matcher.score_pair(qidian, webnovel)
        evidence = ["curated Qidian/WebNovel ID edge"]
    else:
        assert reference is not None
        score, evidence, notes = score_reference_edge(qidian, webnovel, reference)
    complete = completeness(qidian, webnovel)
    qidian_id = str(qidian["source_id"])
    webnovel_id = str(webnovel["source_id"])
    return {
        "pair_id": hashlib.sha1(f"qidian:{qidian_id}|webnovel:{webnovel_id}".encode()).hexdigest(),
        "qidian_book_id": qidian_id,
        "webnovel_book_id": webnovel_id,
        "zh_title": qidian.get("title", ""),
        "en_title": webnovel.get("title", ""),
        "author_zh": qidian.get("author", ""),
        "author_en": webnovel.get("author", ""),
        "genre_zh": qidian.get("genre", ""),
        "genre_en": webnovel.get("genre", ""),
        "zh_synopsis": qidian.get("synopsis", ""),
        "en_synopsis": webnovel.get("synopsis", ""),
        "zh_url": qidian.get("canonical_url") or qidian.get("source_url", ""),
        "en_url": webnovel.get("source_url", ""),
        "translator_en": " | ".join(webnovel.get("translators") or []),
        "qidian_status": qidian.get("status", ""),
        "webnovel_status": webnovel.get("status", ""),
        "qidian_chapter_count": qidian.get("chapter_count", ""),
        "webnovel_chapter_count": webnovel.get("chapter_count", ""),
        "reference_id": reference_id,
        "reference_title": reference.get("name", "") if reference else "",
        "mapping_method": mapping_method,
        "mapping_evidence": "; ".join(evidence),
        "pair_confidence": f"{score:.3f}",
        "confidence_tier": tier(score, complete),
        "metadata_completeness": f"{complete:.2%}",
        "validation_notes": "; ".join(notes),
        "raw_qidian_path": qidian.get("raw_path", ""),
        "raw_webnovel_path": webnovel.get("raw_path", ""),
        "collected_at": collected_at,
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
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--curated-seed", type=Path, default=DEFAULT_CURATED)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--high-output", type=Path, default=DEFAULT_HIGH)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    qidian = load_jsonl(args.cache_dir / "normalized/qidian.jsonl")
    webnovel = load_jsonl(args.cache_dir / "normalized/webnovel.jsonl")
    references, zh_index, en_index = load_reference(args.reference)
    qidian_refs, ambiguous_qidian = unique_reference_map(qidian, zh_index)
    webnovel_refs, ambiguous_webnovel = unique_reference_map(webnovel, en_index)
    reference_qidian: dict[str, list[str]] = defaultdict(list)
    reference_webnovel: dict[str, list[str]] = defaultdict(list)
    for source_id, reference_id in qidian_refs.items():
        reference_qidian[reference_id].append(source_id)
    for source_id, reference_id in webnovel_refs.items():
        reference_webnovel[reference_id].append(source_id)

    edge_info: dict[tuple[str, str], tuple[str, str]] = {}
    for edge in curated_edges(args.curated_seed):
        if edge[0] in qidian and edge[1] in webnovel:
            edge_info[edge] = ("curated_id_edge", "")
    for reference_id in references:
        qidian_ids = reference_qidian.get(reference_id, [])
        webnovel_ids = reference_webnovel.get(reference_id, [])
        if len(qidian_ids) == len(webnovel_ids) == 1:
            edge_info.setdefault(
                (qidian_ids[0], webnovel_ids[0]), ("unique_reference_title_pivot", reference_id)
            )

    collected_at = utc_now()
    rows = [
        make_row(
            qidian[qidian_id],
            webnovel[webnovel_id],
            reference_id=reference_id,
            reference=references.get(reference_id),
            mapping_method=method,
            collected_at=collected_at,
        )
        for (qidian_id, webnovel_id), (method, reference_id) in sorted(
            edge_info.items(), key=lambda item: (int(item[0][0]), int(item[0][1]))
        )
    ]
    write_csv(args.output, rows)
    high_rows = [row for row in rows if row["confidence_tier"] == "high"]
    write_csv(args.high_output, high_rows)
    report = {
        "records": len(rows),
        "high_confidence_records": len(high_rows),
        "confidence_tiers": dict(Counter(row["confidence_tier"] for row in rows)),
        "mapping_methods": dict(Counter(row["mapping_method"] for row in rows)),
        "qidian_records": len(qidian),
        "webnovel_records": len(webnovel),
        "reference_records": len(references),
        "ambiguous_qidian_title_matches": len(ambiguous_qidian),
        "ambiguous_webnovel_title_matches": len(ambiguous_webnovel),
        "high_confidence_missing_core_fields": sum(
            any(
                not row[field]
                for field in (
                    "zh_title",
                    "en_title",
                    "author_zh",
                    "author_en",
                    "zh_synopsis",
                    "en_synopsis",
                )
            )
            for row in high_rows
        ),
        "output": str(args.output.resolve()),
        "high_output": str(args.high_output.resolve()),
        "generated_at": collected_at,
        "matcher_version": VERSION,
    }
    metadata.atomic_write_text(args.report, json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
