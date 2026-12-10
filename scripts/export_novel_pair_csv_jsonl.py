"""Export a CSV novel-pair corpus as UTF-8 JSONL for the batch API runner."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Export novel-pair CSV records to JSONL.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, help="optional positive record limit")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.limit is not None and args.limit < 1:
        parser = build_parser()
        parser.error("--limit must be positive")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with (
        args.input.open(encoding="utf-8-sig", newline="") as source,
        args.output.open("w", encoding="utf-8", newline="\n") as destination,
    ):
        reader = csv.DictReader(source)
        for index, row in enumerate(reader, start=1):
            destination.write(json.dumps(row, ensure_ascii=False) + "\n")
            if args.limit is not None and index >= args.limit:
                break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
