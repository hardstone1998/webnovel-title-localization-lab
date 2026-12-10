"""Compare baseline and coverage-matrix batch exports without freezing candidate IDs.

Unlike a scoring calibration comparison, a candidate-pool experiment deliberately
changes candidates and their IDs. This script compares record-level coverage,
quality diagnostics, and final selected titles on the same development set.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_platform_title_coverage import evaluate


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def _unique_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    """Remove identical repeated candidate rows caused by interrupted batch resumes."""

    seen: set[tuple[str, str, str]] = set()
    unique: list[dict[str, str]] = []
    for row in rows:
        key = (row.get("pair_id", ""), row.get("candidate_id", ""), row.get("rank", ""))
        if key in seen:
            continue
        seen.add(key)
        unique.append(row)
    return unique


def _selected(rows: list[dict[str, str]]) -> dict[str, str]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        if row.get("status") == "success":
            grouped[row["pair_id"]].append(row)
    return {
        pair_id: (group[0].get("selected_title") or min(group, key=lambda row: int(row["rank"]))["candidate_title"])
        for pair_id, group in grouped.items()
    }


def compare(
    baseline_path: Path,
    coverage_matrix_path: Path,
    expected_candidates: int = 12,
) -> dict[str, Any]:
    baseline_rows = _unique_rows(_load(baseline_path))
    matrix_rows = _unique_rows(_load(coverage_matrix_path))
    baseline = evaluate(baseline_rows, expected_candidates)
    matrix = evaluate(matrix_rows, expected_candidates)
    baseline_selected = _selected(baseline_rows)
    matrix_selected = _selected(matrix_rows)
    if set(baseline_selected) != set(matrix_selected):
        raise ValueError("the two batch exports do not contain the same successful pair_id set")

    return {
        "metric_definition": {
            "comparison_scope": "same development-set records, fixed 12-candidate pool, fixed stage-2 scoring configuration",
            "platform_title_interpretation": "Platform Anchor / weak positive, not title-quality ground truth",
            "candidate_identity": "candidate IDs are intentionally allowed to differ because stage-1 generation changed",
        },
        "inputs": {
            "baseline": str(baseline_path),
            "baseline_sha256": _sha256(baseline_path),
            "coverage_matrix": str(coverage_matrix_path),
            "coverage_matrix_sha256": _sha256(coverage_matrix_path),
        },
        "coverage": {"baseline": baseline, "coverage_matrix": matrix},
        "selection_change": {
            "records_with_changed_selected_title": sum(
                baseline_selected[pair_id] != matrix_selected[pair_id]
                for pair_id in baseline_selected
            ),
            "record_rate": round(
                sum(
                    baseline_selected[pair_id] != matrix_selected[pair_id]
                    for pair_id in baseline_selected
                )
                / len(baseline_selected),
                6,
            ),
        },
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compare two candidate-pool batch exports.")
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--coverage-matrix", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--expected-candidates", type=int, default=12)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        report = compare(args.baseline, args.coverage_matrix, args.expected_candidates)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"comparison stopped: {exc}")
        return 2
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
