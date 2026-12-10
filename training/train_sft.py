"""LoRA SFT warm-start for Qwen3-1.7B single-title generation before GRPO.

Trains on JSONL files exported by ``training.prepare_sft`` using completion-only
cross-entropy loss (prompt tokens masked to -100) and the exact same
``enable_thinking=False`` chat template used by ``training.train_grpo`` and
``training.eval_baseline``.

After training, saves the LoRA adapter to ``<output>/final_adapter`` and merges
it into a standalone HuggingFace model directory at ``<output>/merged`` (unless
``--no-merge`` is passed) so ``training.train_grpo --model <output>/merged`` and
``training.eval_baseline --model <output>/merged`` can load it directly.

Example:
    python -m training.train_sft --train-data sft/default/train.jsonl \
        --dev-data sft/default/dev.jsonl --model models/Qwen3-1.7B \
        --output runs/sft-smoke --smoke
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train-data", type=Path, required=True, help="train.jsonl from training.prepare_sft")
    p.add_argument("--dev-data", type=Path, default=None, help="optional dev.jsonl for eval_loss & best ckpt")
    p.add_argument("--model", required=True, help="local base model directory, e.g. models/Qwen3-1.7B")
    p.add_argument("--output", type=Path, required=True, help="run output directory")
    p.add_argument("--merge-output", type=Path, default=None, help="merged HF model dir (default: <output>/merged)")
    p.add_argument("--no-merge", action="store_true", help="skip merging LoRA adapter into base weights")
    p.add_argument("--directions", nargs="+", help="keep only these directions")
    p.add_argument("--limit", type=int, help="cap training rows after shuffling")
    p.add_argument("--dev-limit", type=int, help="cap dev rows")
    p.add_argument("--max-prompt-length", type=int, default=1024)
    p.add_argument("--max-completion-length", type=int, default=32)
    p.add_argument("--micro-batch", type=int, default=2, help="per-device train batch size")
    p.add_argument("--eval-batch", type=int, default=4, help="per-device eval batch size")
    p.add_argument("--grad-accum", type=int, default=8, help="gradient accumulation steps")
    p.add_argument("--learning-rate", type=float, default=5e-5)
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--max-steps", type=int, default=-1)
    p.add_argument("--warmup-ratio", type=float, default=0.05)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--save-steps", type=int, default=50)
    p.add_argument("--eval-steps", type=int, default=50)
    p.add_argument("--logging-steps", type=int, default=10)
    p.add_argument("--save-total-limit", type=int, default=3)
    p.add_argument("--seed", type=int, default=20261209)
    p.add_argument("--resume", nargs="?", const="latest",
                   help="resume from latest checkpoint in --output, or from a given path")
    p.add_argument("--smoke", action="store_true", help="8 train / 4 dev rows, 2 steps: verify full loop")
    args = p.parse_args(argv)
    if args.smoke:
        args.limit = args.limit or 8
        args.dev_limit = args.dev_limit or 4
        args.max_steps = 2
        args.save_steps = 1
        args.eval_steps = 1
        args.logging_steps = 1
        args.grad_accum = 2
    if args.micro_batch < 1 or args.grad_accum < 1:
        p.error("--micro-batch and --grad-accum must be >= 1")
    if args.max_prompt_length < 32 or args.max_completion_length < 4:
        p.error("--max-prompt-length must be >= 32 and --max-completion-length >= 4")
    return args


def load_sft_rows(path: Path, expected_split: str, directions: list[str] | None = None) -> list[dict]:
    rows: list[dict] = []
    with path.open(encoding="utf8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("split") != expected_split:
                raise SystemExit(
                    f"{path} contains split={row.get('split')!r}; expected {expected_split!r}"
                )
            if directions and row.get("direction") not in directions:
                continue
            if not row.get("prompt") or not row.get("target"):
                raise SystemExit(f"{path} row {row.get('work_id')!r} missing prompt or target")
            rows.append(row)
    if not rows:
        raise SystemExit(f"No rows left in {path} after filtering")
    return rows


def check_no_leakage(train_rows: list[dict], dev_rows: list[dict]) -> None:
    train_works = {r["work_id"] for r in train_rows}
    dev_works = {r["work_id"] for r in dev_rows}
    overlap_works = train_works & dev_works
    if overlap_works:
        raise SystemExit(f"Train/dev work_id overlap detected: {sorted(overlap_works)[:5]}")
    train_groups = {r["group_id"] for r in train_rows if r.get("group_id")}
    dev_groups = {r["group_id"] for r in dev_rows if r.get("group_id")}
    overlap_groups = train_groups & dev_groups
    if overlap_groups:
        raise SystemExit(f"Train/dev group_id overlap detected: {sorted(overlap_groups)[:5]}")


def encode_sft_example(
    row: dict,
    tokenizer,
    *,
    max_prompt_length: int,
    max_completion_length: int,
) -> tuple[dict | None, str | None, int]:
    """Build completion-only SFT tensors matching ``train_grpo.py`` chat template."""
    template_kwargs = row.get("chat_template_kwargs") or {"enable_thinking": False}
    prompt_out = tokenizer.apply_chat_template(
        row["prompt"],
        add_generation_prompt=True,
        tokenize=True,
        **template_kwargs,
    )
    prompt_ids = list(prompt_out["input_ids"] if isinstance(prompt_out, dict) else prompt_out)
    prompt_len = len(prompt_ids)
    if prompt_len > max_prompt_length:
        return None, "prompt_too_long", prompt_len

    eos_id = tokenizer.eos_token_id
    if eos_id is None:
        raise ValueError("Tokenizer has no eos_token_id")
    target_ids = list(tokenizer.encode(row["target"], add_special_tokens=False))
    if not target_ids:
        return None, "empty_target", prompt_len
    if target_ids[-1] != eos_id:
        target_ids.append(eos_id)
    if len(target_ids) > max_completion_length:
        return None, "target_too_long", prompt_len

    input_ids = prompt_ids + target_ids
    attention_mask = [1] * len(input_ids)
    labels = [-100] * prompt_len + target_ids
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }, None, prompt_len


def build_encoded_dataset(rows: list[dict], tokenizer, max_prompt_length: int, max_completion_length: int):
    encoded: list[dict] = []
    dropped_long_prompt: list[str] = []
    dropped_long_target: list[str] = []
    max_prompt_seen = 0
    for row in rows:
        item, reason, prompt_len = encode_sft_example(
            row,
            tokenizer,
            max_prompt_length=max_prompt_length,
            max_completion_length=max_completion_length,
        )
        max_prompt_seen = max(max_prompt_seen, prompt_len)
        if item is None:
            if reason == "prompt_too_long":
                dropped_long_prompt.append(row["work_id"])
            else:
                dropped_long_target.append(row["work_id"])
            continue
        encoded.append(item)
    return encoded, {
        "kept": len(encoded),
        "max_prompt_tokens": max_prompt_seen,
        "dropped_long_prompts": dropped_long_prompt,
        "dropped_long_targets": dropped_long_target,
    }


class CompletionCollator:
    """Right-pad variable-length completion-only SFT sequences."""

    def __init__(self, pad_token_id: int) -> None:
        self.pad_token_id = int(pad_token_id)

    def __call__(self, features: list[dict]) -> dict:
        import torch

        max_len = max(len(f["input_ids"]) for f in features)
        input_ids = []
        attention_mask = []
        labels = []
        for f in features:
            pad = max_len - len(f["input_ids"])
            input_ids.append(f["input_ids"] + [self.pad_token_id] * pad)
            attention_mask.append(f["attention_mask"] + [0] * pad)
            labels.append(f["labels"] + [-100] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def git_commit() -> dict:
    root = Path(__file__).resolve().parents[1]
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True, check=False
            ).stdout.strip()
        )
        return {"commit": commit, "dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def main(argv=None):
    args = parse_args(argv)
    import datasets
    import peft
    import random
    import torch
    import transformers
    from peft import LoraConfig, get_peft_model
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        Trainer,
        TrainerCallback,
        TrainingArguments,
        set_seed,
    )

    set_seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)

    train_rows = load_sft_rows(args.train_data, expected_split="train", directions=args.directions)
    dev_rows = (
        load_sft_rows(args.dev_data, expected_split="dev", directions=args.directions)
        if args.dev_data is not None
        else []
    )
    if dev_rows:
        check_no_leakage(train_rows, dev_rows)

    rng = random.Random(args.seed)
    rng.shuffle(train_rows)
    if args.limit:
        train_rows = train_rows[: min(args.limit, len(train_rows))]
    if dev_rows and args.dev_limit:
        dev_rows = dev_rows[: min(args.dev_limit, len(dev_rows))]

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    train_encoded, train_stats = build_encoded_dataset(
        train_rows, tokenizer, args.max_prompt_length, args.max_completion_length
    )
    if not train_encoded:
        raise SystemExit("No training examples left after length filtering")
    if train_stats["dropped_long_prompts"]:
        print(
            f"warning: dropped {len(train_stats['dropped_long_prompts'])} train prompts > {args.max_prompt_length}",
            file=sys.stderr,
        )

    dev_encoded, dev_stats = ([], None)
    if dev_rows:
        dev_encoded, dev_stats = build_encoded_dataset(
            dev_rows, tokenizer, args.max_prompt_length, args.max_completion_length
        )

    train_ds = datasets.Dataset.from_list(train_encoded)
    dev_ds = datasets.Dataset.from_list(dev_encoded) if dev_encoded else None

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    model.config.use_cache = False
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=LORA_TARGETS,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    has_dev = dev_ds is not None and len(dev_ds) > 0
    training_args = TrainingArguments(
        output_dir=str(args.output),
        seed=args.seed,
        data_seed=args.seed,
        learning_rate=args.learning_rate,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.micro_batch,
        per_device_eval_batch_size=args.eval_batch,
        gradient_accumulation_steps=args.grad_accum,
        lr_scheduler_type="cosine",
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        max_grad_norm=args.max_grad_norm,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=args.logging_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        eval_strategy="steps" if has_dev else "no",
        eval_steps=args.eval_steps if has_dev else None,
        load_best_model_at_end=has_dev,
        metric_for_best_model="eval_loss" if has_dev else None,
        greater_is_better=False if has_dev else None,
        remove_unused_columns=False,
        report_to="none",
        dataloader_num_workers=0,
    )

    class MemoryLogger(TrainerCallback):
        def on_log(self, _args, state, control, logs=None, **kwargs):
            if logs is None or not torch.cuda.is_available():
                return
            logs["gpu/peak_reserved_mib"] = round(torch.cuda.max_memory_reserved() / 2**20, 1)
            logs["gpu/peak_allocated_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)

    manifest = {
        "argv": sys.argv if argv is None else argv,
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "train_data": {"path": str(args.train_data), "sha256": sha256(args.train_data), **train_stats},
        "dev_data": (
            {"path": str(args.dev_data), "sha256": sha256(args.dev_data), **dev_stats}
            if args.dev_data is not None and dev_stats is not None
            else None
        ),
        "code": git_commit(),
        "versions": {m.__name__: m.__version__ for m in (torch, transformers, peft, datasets)},
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    (args.output / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=dev_ds,
        data_collator=CompletionCollator(tokenizer.pad_token_id),
        callbacks=[MemoryLogger()],
    )

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    resume = True if args.resume == "latest" else args.resume
    train_result = trainer.train(resume_from_checkpoint=resume)
    elapsed_s = time.perf_counter() - t0

    eval_metrics = trainer.evaluate() if has_dev else None

    adapter_dir = args.output / "final_adapter"
    trainer.save_model(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    merged_dir = None
    if not args.no_merge:
        merged_dir = args.merge_output or (args.output / "merged")
        merged_dir.mkdir(parents=True, exist_ok=True)
        merged_model = trainer.model.merge_and_unload()
        merged_model.config.use_cache = True
        merged_model.save_pretrained(str(merged_dir), safe_serialization=True)
        tokenizer.save_pretrained(str(merged_dir))

    metrics = {
        "elapsed_s": round(elapsed_s, 2),
        "global_step": trainer.state.global_step,
        "train_loss": round(float(train_result.training_loss), 6),
        "best_model_checkpoint": trainer.state.best_model_checkpoint,
        "best_eval_loss": round(float(trainer.state.best_metric), 6)
        if trainer.state.best_metric is not None
        else None,
        "final_eval": eval_metrics,
        "peak_gpu_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20, 1)
        if torch.cuda.is_available()
        else None,
        "peak_gpu_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1)
        if torch.cuda.is_available()
        else None,
        "adapter_dir": str(adapter_dir),
        "merged_dir": str(merged_dir) if merged_dir is not None else None,
    }
    (args.output / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
