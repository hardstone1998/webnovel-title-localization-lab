"""Export one policy prompt per work and selected direction from v3 works."""

import argparse
import json
from pathlib import Path

from app.prompts.single_title import DIRECTIONS, single_title_prompt

SOURCE = Path("data/processed/reward/dimension_v3_split_20261204/works")
RM_FIELDS = ("source_title", "source_language", "target_language", "genre", "synopsis")


def records(work, directions):
    context = {k: work["context"][k] for k in RM_FIELDS}
    for direction in directions:
        yield {
            "work_id": work["work_id"],
            "group_id": work["group_id"],
            "split": work["split"],
            "direction": direction,
            "prompt": single_title_prompt(context, None if direction == "default" else direction),
            "rm_context": context,
            "chat_template_kwargs": {"enable_thinking": False},
        }


def export(source, output, directions):
    groups, works = {}, set()
    output.mkdir(parents=True, exist_ok=True)
    for split in ("train", "dev", "test"):
        path = output / f"{split}.jsonl"
        temp = path.with_suffix(".tmp")
        count = 0
        with (
            (source / path.name).open(encoding="utf8") as src,
            temp.open("w", encoding="utf8") as dst,
        ):
            for line in src:
                work = json.loads(line)
                uid, group = work["work_id"], work["group_id"]
                if (
                    work["split"] != split
                    or uid in works
                    or groups.setdefault(group, split) != split
                ):
                    raise ValueError(f"Duplicate work or inconsistent split for {uid}")
                works.add(uid)
                for row in records(work, directions):
                    dst.write(json.dumps(row, ensure_ascii=False) + "\n")
                    count += 1
        temp.replace(path)
        print(path, count)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--directions", nargs="+", choices=["default", *DIRECTIONS], default=["default"]
    )
    args = parser.parse_args()
    export(args.source, args.output, list(dict.fromkeys(args.directions)))
