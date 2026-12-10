"""Export high-precision Chinese/English novel pairs from a metadata corpus.

The source labels are useful evidence, but they are not themselves a semantic
identity check.  This filter therefore accepts a pair only when the bilingual
titles and author aliases are tied to the same entity across snapshots, and
when no recorded identity ambiguity remains.  It intentionally prioritizes
precision over coverage.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

ALLOWED_MAPPING_TYPES = frozenset(
    {"same_entity_bilingual_alias_cross_snapshot", "curated_cross_site_mapping"}
)
REQUIRED_FIELDS = frozenset(
    {
        "pair_id",
        "source_record_id",
        "zh_title",
        "en_title",
        "author_zh",
        "author_en",
        "mapping_source_url",
        "title_evidence",
        "author_evidence",
    }
)
IDENTITY_AMBIGUITY_ISSUES = frozenset(
    {
        "author_alias_not_cross_validated",
        "missing_zh_author_alias",
        "missing_latin_author_alias",
        "multiple_zh_author_aliases_or_coauthors",
        "multiple_cross_snapshot_zh_title_aliases",
        "multiple_zh_title_aliases_primary_is_source_order",
    }
)
MIN_SOURCE_ENTITY_SCORE = 0.55
MIN_TITLE_EVIDENCE_SCORE = 0.20
MIN_AUTHOR_EVIDENCE_SCORE = 0.15


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export high-precision Chinese/English same-novel pairs from a CSV corpus."
    )
    parser.add_argument("--input", type=Path, required=True, help="source CSV")
    parser.add_argument("--output", type=Path, required=True, help="filtered CSV output")
    parser.add_argument("--report", type=Path, required=True, help="selection report JSON output")
    return parser


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_quality_issues(value: str) -> frozenset[str]:
    return frozenset(issue.strip() for issue in value.split("|") if issue.strip())


def numeric_value(row: Mapping[str, str], field: str) -> float | None:
    try:
        return float(row.get(field, ""))
    except ValueError:
        return None


def rejection_reason(row: Mapping[str, str]) -> str | None:
    """Return the first failed high-precision identity requirement, if any."""

    missing = sorted(field for field in REQUIRED_FIELDS if not row.get(field, "").strip())
    if missing:
        return f"missing_required_fields:{','.join(missing)}"
    if row.get("mapping_type") not in ALLOWED_MAPPING_TYPES:
        return "mapping_type_not_cross_snapshot_entity"
    if row.get("cross_snapshot_validated") != "True":
        return "cross_snapshot_not_validated"
    if row.get("review_status") != "formal":
        return "not_formally_reviewed"
    if row.get("confidence_tier") != "high_confidence":
        return "not_high_confidence"
    if numeric_value(row, "source_entity_score") is None or numeric_value(
        row, "source_entity_score"
    ) < MIN_SOURCE_ENTITY_SCORE:
        return "insufficient_source_entity_evidence"
    if numeric_value(row, "title_evidence_score") is None or numeric_value(
        row, "title_evidence_score"
    ) < MIN_TITLE_EVIDENCE_SCORE:
        return "insufficient_title_evidence"
    if numeric_value(row, "author_evidence_score") is None or numeric_value(
        row, "author_evidence_score"
    ) < MIN_AUTHOR_EVIDENCE_SCORE:
        return "insufficient_author_alias_evidence"
    ambiguities = sorted(parse_quality_issues(row.get("quality_issues", "")) & IDENTITY_AMBIGUITY_ISSUES)
    if ambiguities:
        return f"identity_ambiguity:{','.join(ambiguities)}"
    return None


def select_rows(rows: Iterable[dict[str, str]]) -> tuple[list[dict[str, str]], Counter[str]]:
    selected: list[dict[str, str]] = []
    rejected: Counter[str] = Counter()
    for row in rows:
        reason = rejection_reason(row)
        if reason:
            rejected[reason] += 1
        else:
            selected.append(dict(row))
    return selected, rejected


def load_rows(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        fieldnames = list(reader.fieldnames or ())
        missing_columns = REQUIRED_FIELDS - set(fieldnames)
        required_scores = {
            "mapping_type",
            "cross_snapshot_validated",
            "review_status",
            "confidence_tier",
            "source_entity_score",
            "title_evidence_score",
            "author_evidence_score",
            "quality_issues",
        }
        missing_columns |= required_scores - set(fieldnames)
        if missing_columns:
            raise ValueError(f"input is missing required columns: {sorted(missing_columns)}")
        return list(reader), fieldnames


def output_rows(rows: Iterable[dict[str, str]], fieldnames: list[str]) -> list[dict[str, str]]:
    evidence_summary = (
        "cross_snapshot_entity + formal_review + bilingual_author_alias + no_identity_ambiguity"
    )
    return [
        {
            **row,
            "identity_confidence_tier": "high_precision_same_novel",
            "identity_evidence_summary": evidence_summary,
        }
        for row in rows
    ]


def write_csv(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    output_fields = [*fieldnames, "identity_confidence_tier", "identity_evidence_summary"]
    with path.open("w", encoding="utf-8-sig", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=output_fields, extrasaction="raise")
        writer.writeheader()
        writer.writerows(output_rows(rows, fieldnames))


def report_payload(
    input_path: Path,
    output_path: Path,
    total: int,
    selected: list[dict[str, str]],
    rejected: Counter[str],
) -> dict[str, Any]:
    selected_source_ids = [row["source_record_id"] for row in selected]
    if len(set(selected_source_ids)) != len(selected_source_ids):
        raise ValueError("selected output contains duplicate source_record_id values")
    return {
        "selection_name": "high_precision_same_novel_v1",
        "purpose": "High-precision bilingual same-novel pairs; precision is prioritized over coverage.",
        "input": {"path": str(input_path), "sha256": sha256_file(input_path), "records": total},
        "output": {
            "path": str(output_path),
            "records": len(selected),
            "retention_rate": round(len(selected) / total, 6) if total else 0.0,
            "unique_source_record_ids": len(set(selected_source_ids)),
        },
        "criteria": {
            "mapping_type": sorted(ALLOWED_MAPPING_TYPES),
            "cross_snapshot_validated": True,
            "review_status": "formal",
            "confidence_tier": "high_confidence",
            "required_nonempty_fields": sorted(REQUIRED_FIELDS),
            "minimum_scores": {
                "source_entity_score": MIN_SOURCE_ENTITY_SCORE,
                "title_evidence_score": MIN_TITLE_EVIDENCE_SCORE,
                "author_evidence_score": MIN_AUTHOR_EVIDENCE_SCORE,
            },
            "excluded_identity_ambiguities": sorted(IDENTITY_AMBIGUITY_ISSUES),
        },
        "rejected_by_first_failed_rule": dict(sorted(rejected.items())),
        "limitations": [
            "The filter validates recorded evidence and cannot prove semantic identity beyond the source corpus.",
            "A measured precision/recall requires independently adjudicated positive and negative examples.",
        ],
    }


def main() -> int:
    args = build_parser().parse_args()
    rows, fieldnames = load_rows(args.input)
    selected, rejected = select_rows(rows)
    write_csv(args.output, selected, fieldnames)
    payload = report_payload(args.input, args.output, len(rows), selected, rejected)
    payload["output"]["sha256"] = sha256_file(args.output)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload["output"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
