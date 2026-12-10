"""Generate resumable, anchor-blind candidates using the project's Ollama adapter.

Published English titles are weak anchors; generated titles remain unreviewed
negative candidates. Chinese-only records never acquire an invented English anchor.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.llm.adapters import OllamaAdapter
from app.pipeline.generation import GenerationRequest, is_english_title, normalize_title
from app.prompts.templates import build_generation_prompt

VERSION = "catalog-synopsis-candidates-v1"


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def title_key(value):
    return re.sub(r"[\W_]+", "", normalize_title(str(value)).casefold())


def frozen_keys(path):
    """Read titles only into an exclusion index; never pass them to the model."""
    keys = set()
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        row = json.loads(line)
        for field in ("en_title", "zh_title"):
            if row.get(field):
                keys.add(title_key(row[field]))
        aliases = row.get("zh_title_candidates", [])
        if isinstance(aliases, list):
            keys.update(title_key(v) for v in aliases if isinstance(v, str))
    return keys


def prepare(row, excluded):
    anchor = row["title"] if row.get("language", "").startswith("en") else None
    if title_key(row["title"]) in excluded:
        return None, anchor, ["frozen_title_overlap"]
    synopsis = row.get("synopsis", "").strip()
    flags = []
    if len(synopsis) < 40:
        flags.append("very_short_synopsis")
    if synopsis.endswith(("...", "…")) or len(synopsis) == 1000:
        flags.append("possibly_truncated_synopsis")
    # Remove direct self-references to the anchor from the visible synopsis.
    if anchor:
        cleaned = re.sub(re.escape(anchor), "[this novel]", synopsis, flags=re.I)
        if cleaned != synopsis:
            flags.append("anchor_self_reference_redacted")
        synopsis = cleaned
    context = {"synopsis": synopsis, "genre": row.get("genre", ""),
               "target_locale": "en-US", "target_market": "English-language web fiction"}
    # Synopsis-only prompts make the English and Chinese catalog runs comparable.
    return context, anchor, flags


def atomic_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def generate(row, adapter, excluded, count):
    context, anchor, flags = prepare(row, excluded)
    base = {"source": row["source"], "source_id": row["source_id"],
            "source_url": row["source_url"], "source_sha256": digest(row),
            "published_title": row["title"], "positive_title": anchor,
            "positive_label": "platform_anchor_weak" if anchor else None,
            "quality_flags": flags, "prompt_version": VERSION,
            "model_id": adapter.model_id, "candidates": [],
            "created_at": datetime.now(timezone.utc).isoformat()}
    if context is None:
        return base | {"status": "excluded_frozen_overlap"}
    if "very_short_synopsis" in flags:
        return base | {"status": "excluded_insufficient_context"}
    accepted, seen, prompts = [], set(), []
    for attempt in range(3):
        prompt = build_generation_prompt("synopsis", count - len(accepted), context,
                                         tuple(accepted), "synopsis-v2")
        prompts.append(prompt)
        try:
            response = adapter.generate(GenerationRequest(
                "synopsis", count - len(accepted), prompt, context, tuple(accepted)))
        except Exception:
            if attempt == 2:
                raise
            continue
        for title in response.titles:
            title = normalize_title(title)
            key = title_key(title)
            if (not is_english_title(title) or not 2 <= len(title.split()) <= 24
                    or key in seen or (anchor and key == title_key(anchor))):
                continue
            seen.add(key)
            accepted.append(title)
            if len(accepted) == count:
                break
        if len(accepted) == count:
            break
    base.update(context=context, prompts=prompts,
                candidates=[{"candidate_id": digest([row["source"], row["source_id"], t])[:20],
                             "title": t, "label": "unreviewed_negative_candidate"}
                            for t in accepted],
                status="success" if len(accepted) == count else "partial")
    return base


def export(output, manifest):
    counts, source_counts = Counter(), Counter()
    records = [json.loads(p.read_text(encoding="utf-8"))
               for p in sorted((output / "records").glob("*.json"))]
    fields = ["source", "source_id", "source_url", "positive_title", "candidate_id",
              "candidate_title", "label", "quality_flags", "model_id"]
    with (output / "candidates.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in records:
            counts[row["status"]] += 1
            source_counts[row["source"]] += 1
            for candidate in row["candidates"]:
                counts["candidates"] += 1
                counts["weak_pairs"] += bool(row.get("positive_title"))
                writer.writerow({"source": row["source"], "source_id": row["source_id"],
                                 "source_url": row["source_url"],
                                 "positive_title": row.get("positive_title"),
                                 "candidate_id": candidate["candidate_id"],
                                 "candidate_title": candidate["title"], "label": candidate["label"],
                                 "quality_flags": "|".join(row["quality_flags"]),
                                 "model_id": row["model_id"]})
    with (output / "results.jsonl").open("w", encoding="utf-8") as f:
        for row in records:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    report = manifest | {"counts": dict(counts), "sources": dict(source_counts),
                         "updated_at": datetime.now(timezone.utc).isoformat()}
    atomic_json(output / "progress.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--frozen-file", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:11434")
    parser.add_argument("--model", default="qwen3:8b")
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--per-source-limit", type=int, default=0)
    args = parser.parse_args()
    if args.count < 1 or args.limit < 0 or args.per_source_limit < 0:
        parser.error("count must be positive; limit cannot be negative")
    files = sorted(args.input_dir.glob("*.jsonl"))
    rows = [json.loads(line) for p in files
            for line in p.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if not rows:
        parser.error("no input records")
    excluded = frozen_keys(args.frozen_file)
    provider = {"model": args.model, "base_url": args.base_url, "thinking": False,
                "context_window": 4096, "max_tokens": 1024, "timeout_seconds": 180}
    manifest = {"version": VERSION, "total_inputs": len(rows), "candidate_count": args.count,
                "input_hashes": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
                "frozen_hash": hashlib.sha256(args.frozen_file.read_bytes()).hexdigest(),
                "provider": provider,
                "split_status": "collection_only_not_training_ready",
                "label_policy": "weak platform anchor vs unreviewed generated candidate",
                "limitations": ["frozen exclusion uses normalized titles, not full entity matching",
                                "no semantic quality judgment; truncated synopses are flagged"]}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    record_dir = args.output_dir / "records"
    record_dir.mkdir(exist_ok=True)
    manifest_path = args.output_dir / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
        raise ValueError("output manifest differs; use a new output directory")
    atomic_json(manifest_path, manifest)
    adapter = OllamaAdapter(provider)
    processed = 0
    selected = Counter()
    for row in rows:
        selected[row["source"]] += 1
        if args.per_source_limit and selected[row["source"]] > args.per_source_limit:
            continue
        key = digest([row["source"], row["source_id"]])[:24]
        path = record_dir / f"{key}.json"
        if path.exists():
            prior = json.loads(path.read_text(encoding="utf-8"))
            if prior["source_sha256"] != digest(row):
                raise ValueError("source changed")
            if prior["status"] != "failed":
                continue
        if args.limit and processed >= args.limit:
            break
        started = time.monotonic()
        try:
            result = generate(row, adapter, excluded, args.count)
        except Exception as error:
            result = {"source": row["source"], "source_id": row["source_id"],
                      "source_sha256": digest(row), "status": "failed", "candidates": [],
                      "error": str(error)}
        result["elapsed_seconds"] = round(time.monotonic() - started, 2)
        atomic_json(path, result)
        processed += 1
        print(json.dumps({k: result[k] for k in ("source", "source_id", "status", "elapsed_seconds")}), flush=True)
        if processed % 10 == 0:
            export(args.output_dir, manifest)
    report = export(args.output_dir, manifest)
    print(json.dumps(report, ensure_ascii=False), flush=True)
    return int(bool(report["counts"].get("failed")))


if __name__ == "__main__":
    raise SystemExit(main())
