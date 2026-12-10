"""Generate resumable title-candidate exports from a source CSV.

Each successful source row produces 24 rows (one per candidate). Every output
row retains every original input column under a ``raw_`` prefix and a JSON
snapshot, so downstream analysis can trace a candidate back to the complete
source/video record without a separate join.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config.pipeline_config import load_config
from app.domain.contracts import SourceRecord
from app.domain.errors import LabError
from app.llm.adapters import create_adapter, validate_provider_availability
from app.pipeline.generation import CandidateGenerator

CANDIDATE_FIELDS = (
    "input_row_number",
    "status",
    "error",
    "sample_id",
    "candidate_set_id",
    "candidate_set_created_at",
    "candidate_id",
    "candidate_title",
    "candidate_normalized_title",
    "candidate_strategy",
    "candidate_ordinal",
    "candidate_prompt_version",
    "candidate_coverage_slot",
    "candidate_attempt",
    "model_id",
    "source_snapshot_json",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate and persist all title candidates for every CSV source row."
    )
    parser.add_argument("--input-csv", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "title_selection.default.json")
    parser.add_argument("--adapter", choices=("ollama", "openai-compatible", "deterministic"), default="ollama")
    parser.add_argument("--limit", type=int, default=0, help="process at most this many source rows; 0 means all")
    parser.add_argument("--skip", type=int, default=0, help="skip this many source rows before processing")
    parser.add_argument("--append", action="store_true", help="resume an existing output without duplicating complete rows")
    return parser


def required(row: dict[str, str], field: str) -> str:
    value = row.get(field, "").strip()
    if not value:
        raise ValueError(f"missing required CSV field: {field}")
    return value


def source_from_row(row: dict[str, str]) -> SourceRecord:
    metadata = {
        key: value
        for key, value in row.items()
        if value and key not in {"zh_title", "zh_synopsis", "genre_en", "genre_zh", "en_title"}
    }
    return SourceRecord.from_dict(
        {
            "sample_id": required(row, "pair_id"),
            "source_title": required(row, "zh_title"),
            "source_language": "zh-CN",
            "target_language": "en-US",
            "genre": required(row, "genre_en"),
            "genre_zh": required(row, "genre_zh"),
            "synopsis": required(row, "zh_synopsis"),
            "published_target_title": row.get("en_title", "").strip() or None,
            "metadata": metadata,
        }
    )


def raw_fields(input_fields: list[str]) -> tuple[str, ...]:
    return tuple(f"raw_{field}" for field in input_fields)


def output_fields(input_fields: list[str]) -> tuple[str, ...]:
    return (*CANDIDATE_FIELDS, *raw_fields(input_fields))


def raw_values(row: dict[str, str]) -> dict[str, str]:
    return {f"raw_{key}": value for key, value in row.items()}


def completed_rows(path: Path) -> set[int]:
    if not path.is_file() or path.stat().st_size == 0:
        return set()
    counts: Counter[int] = Counter()
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            if row.get("status") != "success":
                continue
            try:
                counts[int(row["input_row_number"])] += 1
            except (KeyError, ValueError):
                continue
    return {row_number for row_number, count in counts.items() if count == 24}


def iter_rows(path: Path) -> Iterator[tuple[int, dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        for row_number, row in enumerate(csv.DictReader(source), start=2):
            yield row_number, {key: value or "" for key, value in row.items()}


def candidate_rows(
    row_number: int,
    raw_row: dict[str, str],
    generator: CandidateGenerator,
) -> list[dict[str, Any]]:
    source = source_from_row(raw_row)
    candidate_set = generator.generate(source)
    snapshot = json.dumps(raw_row, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    base = {
        "input_row_number": row_number,
        "status": "success",
        "error": "",
        "sample_id": source.sample_id,
        "candidate_set_id": candidate_set.candidate_set_id,
        "candidate_set_created_at": candidate_set.created_at,
        "source_snapshot_json": snapshot,
        **raw_values(raw_row),
    }
    return [
        base
        | {
            "candidate_id": candidate.candidate_id,
            "candidate_title": candidate.title,
            "candidate_normalized_title": candidate.normalized_title,
            "candidate_strategy": candidate.strategy,
            "candidate_ordinal": candidate.ordinal,
            "candidate_prompt_version": candidate.provenance.prompt_version,
            "candidate_coverage_slot": candidate.provenance.coverage_slot,
            "candidate_attempt": candidate.provenance.attempt,
            "model_id": candidate.provenance.model_id,
        }
        for candidate in candidate_set.candidates
    ]


def failure_row(row_number: int, raw_row: dict[str, str], error: Exception) -> dict[str, Any]:
    return {
        "input_row_number": row_number,
        "status": "failed",
        "error": str(error),
        "sample_id": raw_row.get("pair_id", ""),
        "candidate_set_id": "",
        "candidate_set_created_at": "",
        "candidate_id": "",
        "candidate_title": "",
        "candidate_normalized_title": "",
        "candidate_strategy": "",
        "candidate_ordinal": "",
        "candidate_prompt_version": "",
        "candidate_coverage_slot": "",
        "candidate_attempt": "",
        "model_id": "",
        "source_snapshot_json": json.dumps(raw_row, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
        **raw_values(raw_row),
    }


def source_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    args = build_parser().parse_args()
    if args.limit < 0 or args.skip < 0:
        print("--limit and --skip must be non-negative", file=sys.stderr)
        return 2
    if not args.input_csv.is_file():
        print(f"input CSV not found: {args.input_csv}", file=sys.stderr)
        return 2

    with args.input_csv.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.reader(source)
        input_fields = next(reader, None)
    if not input_fields:
        print("input CSV is empty", file=sys.stderr)
        return 2

    config = load_config(args.config)
    validate_provider_availability(config.provider)
    adapter = create_adapter(args.adapter, config)
    generator = CandidateGenerator(adapter, config.generation)

    completed = completed_rows(args.output_csv) if args.append else set()
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    append = args.append and args.output_csv.is_file() and args.output_csv.stat().st_size > 0
    mode = "a" if append else "w"
    encoding = "utf-8" if append else "utf-8-sig"
    processed = succeeded = failed = skipped = 0

    with args.output_csv.open(mode, encoding=encoding, newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=output_fields(input_fields), extrasaction="raise")
        if not append:
            writer.writeheader()
        for source_index, (row_number, raw_row) in enumerate(iter_rows(args.input_csv)):
            if source_index < args.skip:
                skipped += 1
                continue
            if args.limit and processed >= args.limit:
                break
            if row_number in completed:
                skipped += 1
                continue
            processed += 1
            try:
                rows = candidate_rows(row_number, raw_row, generator)
                writer.writerows(rows)
                succeeded += 1
                print(f"[{processed}] CSV row {row_number}: 24 candidates", flush=True)
            except (LabError, ValueError, TypeError) as exc:
                writer.writerow(failure_row(row_number, raw_row, exc))
                failed += 1
                print(f"[{processed}] CSV row {row_number}: failed ({exc})", file=sys.stderr, flush=True)
            destination.flush()

    print(
        json.dumps(
            {
                "input_csv": str(args.input_csv),
                "input_sha256": source_sha256(args.input_csv),
                "output_csv": str(args.output_csv),
                "processed": processed,
                "succeeded": succeeded,
                "failed": failed,
                "skipped": skipped,
                "adapter": args.adapter,
            },
            ensure_ascii=False,
        )
    )
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())