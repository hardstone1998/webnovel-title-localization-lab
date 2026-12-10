"""Evaluate a causal LM single-title baseline on a JSONL prompt file (and optionally score via RM API)."""
from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import Counter
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

from training.grpo_reward import (
    DEFAULT_WEIGHTS,
    RMClient,
    RewardServiceError,
    check_format,
    normalize_title,
)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True, help="JSONL file with prompt, rm_context, chat_template_kwargs")
    p.add_argument("--model", required=True, help="Local HF model directory, e.g. models/Qwen3-1.7B")
    p.add_argument("--output", type=Path, required=True, help="Output directory for predictions.jsonl and summary.json")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-new-tokens", type=int, default=32)
    p.add_argument("--temperature", type=float, default=0.0, help="0.0 for greedy decoding; >0 for sampling")
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=20261208)
    p.add_argument("--limit", type=int, help="Evaluate only the first N rows")
    p.add_argument("--rm-url", default="http://127.0.0.1:8765")
    p.add_argument("--skip-rm", action="store_true", help="Skip RM API scoring")
    return p.parse_args(argv)


def rm_is_ready(base_url: str) -> bool:
    try:
        with urlopen(f"{base_url.rstrip('/')}/readyz", timeout=3.0) as resp:
            return resp.status == 200
    except (OSError, URLError):
        return False


def percentile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = (len(sorted_vals) - 1) * q
    lo = int(idx)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = idx - lo
    return sorted_vals[lo] * (1 - frac) + sorted_vals[hi] * frac


def summarize(records: list[dict], elapsed_gen_s: float, elapsed_rm_s: float, peak_mem_mib: float | None, args) -> dict:
    n = len(records)
    valid = [r for r in records if r["format_error"] is None]
    err_counts = Counter(r["format_error"] for r in records if r["format_error"] is not None)
    norm_titles = [normalize_title(r["title"]).lower() for r in valid]
    title_counts = Counter(norm_titles)
    word_counts = sorted(r["word_count"] for r in valid)
    char_counts = sorted(r["char_count"] for r in valid)

    summary: dict = {
        "model": str(args.model),
        "data": str(args.data),
        "total_works": n,
        "format_valid_count": len(valid),
        "format_valid_rate": round(len(valid) / n, 4) if n else 0.0,
        "format_error_breakdown": dict(err_counts.most_common()),
        "unique_valid_titles": len(title_counts),
        "duplicate_valid_rate": round(1.0 - len(title_counts) / len(valid), 4) if valid else 0.0,
        "top_repeated_titles": title_counts.most_common(10),
        "word_count": {
            "mean": round(statistics.mean(word_counts), 2) if word_counts else 0.0,
            "median": round(statistics.median(word_counts), 2) if word_counts else 0.0,
            "p95": round(percentile(word_counts, 0.95), 2) if word_counts else 0.0,
        },
        "char_count": {
            "mean": round(statistics.mean(char_counts), 2) if char_counts else 0.0,
            "median": round(statistics.median(char_counts), 2) if char_counts else 0.0,
            "p95": round(percentile(char_counts, 0.95), 2) if char_counts else 0.0,
        },
        "generation": {
            "temperature": args.temperature,
            "max_new_tokens": args.max_new_tokens,
            "batch_size": args.batch_size,
            "elapsed_s": round(elapsed_gen_s, 2),
            "works_per_s": round(n / elapsed_gen_s, 2) if elapsed_gen_s > 0 else 0.0,
            "peak_gpu_mem_mib": round(peak_mem_mib, 1) if peak_mem_mib is not None else None,
        },
    }

    scored = [r for r in valid if r.get("rm_scores") is not None]
    if scored:
        dims = list(DEFAULT_WEIGHTS.keys())
        dim_stats = {}
        for d in dims:
            vals = sorted(r["rm_scores"][d] for r in scored)
            dim_stats[d] = {
                "mean": round(statistics.mean(vals), 4),
                "std": round(statistics.pstdev(vals), 4),
                "p10": round(percentile(vals, 0.10), 4),
                "median": round(statistics.median(vals), 4),
                "p90": round(percentile(vals, 0.90), 4),
            }
        weighted_vals = sorted(r["rm_weighted_raw"] for r in scored)
        by_weighted = sorted(scored, key=lambda r: r["rm_weighted_raw"])
        summary["rm_scoring"] = {
            "scored_count": len(scored),
            "rm_failed_count": len(valid) - len(scored),
            "elapsed_s": round(elapsed_rm_s, 2),
            "weights": DEFAULT_WEIGHTS,
            "weighted_raw": {
                "mean": round(statistics.mean(weighted_vals), 4),
                "std": round(statistics.pstdev(weighted_vals), 4),
                "p10": round(percentile(weighted_vals, 0.10), 4),
                "median": round(statistics.median(weighted_vals), 4),
                "p90": round(percentile(weighted_vals, 0.90), 4),
            },
            "dimensions": dim_stats,
            "bottom_5": [
                {"work_id": r["work_id"], "source_title": r["source_title"], "title": r["title"], "weighted": r["rm_weighted_raw"], "F": r["rm_scores"]["F"]}
                for r in by_weighted[:5]
            ],
            "top_5": [
                {"work_id": r["work_id"], "source_title": r["source_title"], "title": r["title"], "weighted": r["rm_weighted_raw"], "F": r["rm_scores"]["F"]}
                for r in by_weighted[-5:][::-1]
            ],
        }
    return summary


def main(argv=None) -> None:
    args = parse_args(argv)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    set_seed(args.seed)
    rows = [json.loads(line) for line in args.data.read_text(encoding="utf8").splitlines() if line.strip()]
    if args.limit:
        rows = rows[: args.limit]
    if not rows:
        raise SystemExit(f"No rows in {args.data}")

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    ).eval()

    rendered = [
        tokenizer.apply_chat_template(
            row["prompt"],
            add_generation_prompt=True,
            tokenize=False,
            **row.get("chat_template_kwargs", {"enable_thinking": False}),
        )
        for row in rows
    ]

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    records: list[dict] = []
    gen_kwargs = {
        "max_new_tokens": args.max_new_tokens,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "do_sample": args.temperature > 0,
    }
    if args.temperature > 0:
        gen_kwargs["temperature"] = args.temperature
        gen_kwargs["top_p"] = args.top_p

    with torch.inference_mode():
        for start in range(0, len(rows), args.batch_size):
            batch_rows = rows[start : start + args.batch_size]
            batch_prompts = rendered[start : start + args.batch_size]
            inputs = tokenizer(batch_prompts, return_tensors="pt", padding=True).to(model.device)
            prompt_len = inputs["input_ids"].shape[1]
            outputs = model.generate(**inputs, **gen_kwargs)
            for row, seq in zip(batch_rows, outputs, strict=True):
                gen_ids = seq[prompt_len:]
                # Strip trailing pad tokens before checking truncation
                non_pad = [int(t) for t in gen_ids if int(t) != tokenizer.pad_token_id]
                truncated = len(non_pad) >= args.max_new_tokens and (not non_pad or non_pad[-1] != tokenizer.eos_token_id)
                raw_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
                title, err = check_format(raw_text, truncated=truncated)
                ctx = row["rm_context"]
                records.append({
                    "work_id": row["work_id"],
                    "source_title": ctx["source_title"],
                    "genre": ctx["genre"],
                    "direction": row.get("direction", "default"),
                    "raw_output": raw_text,
                    "title": title,
                    "format_error": err,
                    "truncated": truncated,
                    "word_count": len(title.split()) if title else 0,
                    "char_count": len(title) if title else 0,
                    "rm_context": ctx,
                    "rm_scores": None,
                    "rm_weighted_raw": None,
                })
    elapsed_gen_s = time.perf_counter() - t0
    peak_mem_mib = (torch.cuda.max_memory_allocated() / (1024 ** 2)) if torch.cuda.is_available() else None

    elapsed_rm_s = 0.0
    if not args.skip_rm and rm_is_ready(args.rm_url):
        client = RMClient(base_url=args.rm_url)
        dims = list(DEFAULT_WEIGHTS.keys())
        weight_total = sum(DEFAULT_WEIGHTS.values())
        t_rm = time.perf_counter()
        for r in records:
            if r["format_error"] is not None:
                continue
            try:
                res = client.score(r["rm_context"], [r["title"]], dims)
                scores = res["0"]
                r["rm_scores"] = {d: round(scores[d], 6) for d in dims}
                r["rm_weighted_raw"] = round(sum(DEFAULT_WEIGHTS[d] * scores[d] for d in dims) / weight_total, 6)
            except RewardServiceError as exc:
                r["rm_error"] = str(exc)
        elapsed_rm_s = time.perf_counter() - t_rm
    elif not args.skip_rm:
        print(f"Warning: RM service at {args.rm_url} is not ready; skipping RM scoring.")

    args.output.mkdir(parents=True, exist_ok=True)
    pred_path = args.output / "predictions.jsonl"
    with pred_path.open("w", encoding="utf8") as f:
        for r in records:
            out_row = {k: v for k, v in r.items() if k != "rm_context"}
            f.write(json.dumps(out_row, ensure_ascii=False) + "\n")

    summary = summarize(records, elapsed_gen_s, elapsed_rm_s, peak_mem_mib, args)
    summary_path = args.output / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
