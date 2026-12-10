"""GRPO for the single-title generator with the frozen Skywork Pairwise RM.

Runs on the GPU host next to the RM service (``POST /v1/rewards``). Single
process only: the reward function scores whole groups, which TRL guarantees
inside one process. Input is a file from ``training.prepare_grpo``; only the
``train`` split may update parameters.

    python -m training.train_grpo --data grpo/default/train.jsonl \
        --model models/Qwen3-1.7B --output runs/grpo-smoke --smoke

Outputs in ``--output``: LoRA checkpoints, ``run_manifest.json`` (arguments,
data hash, versions, RM identity), ``rewards.jsonl`` (every sample with raw
per-dimension RM rewards, within-group ranks, final reward and format errors)
and the trainer log with KL, reward std and peak GPU memory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from training.grpo_reward import DEFAULT_WEIGHTS, MODEL_ID, RMClient, TitleReward

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True, help="train.jsonl from training.prepare_grpo")
    p.add_argument("--model", required=True, help="local base model directory, e.g. Qwen3-1.7B")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--directions", nargs="+", help="keep only these directions")
    p.add_argument("--limit", type=int, help="use the first N prompts after shuffling")
    p.add_argument("--rm-url", default="http://127.0.0.1:8765")
    p.add_argument("--weights", type=json.loads, default=DEFAULT_WEIGHTS,
                   help='JSON, e.g. \'{"F": 10, "GM": 25, ...}\'; zero drops the dimension')
    p.add_argument("--num-generations", type=int, default=8)
    p.add_argument("--prompts-per-step", type=int, default=4)
    p.add_argument("--micro-batch", type=int, default=8, help="completions per forward/backward")
    p.add_argument("--max-prompt-length", type=int, default=1024)
    p.add_argument("--max-completion-length", type=int, default=32)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--beta", type=float, default=0.04, help="KL coefficient against the frozen base")
    p.add_argument("--learning-rate", type=float, default=1e-5)
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--max-steps", type=int, default=-1)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--save-steps", type=int, default=50)
    p.add_argument("--logging-steps", type=int, default=1)
    p.add_argument("--seed", type=int, default=20261207)
    p.add_argument("--resume", nargs="?", const="latest",
                   help="resume from the latest checkpoint in --output, or from a given path")
    p.add_argument("--smoke", action="store_true", help="8 prompts, 2 steps: check the whole loop")
    args = p.parse_args(argv)
    if args.smoke:
        args.limit, args.max_steps, args.save_steps = args.limit or 8, 2, 1
    if (args.prompts_per_step * args.num_generations) % args.micro_batch:
        p.error("prompts-per-step * num-generations must be divisible by micro-batch")
    if not 2 <= args.num_generations <= 24:
        p.error("num-generations must be 2..24 (RM accepts at most 24 candidates)")
    return args


def load_rows(path: Path, directions):
    rows = []
    with path.open(encoding="utf8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["split"] != "train":
                raise SystemExit(f"{path} contains split={row['split']!r}; GRPO trains on train only")
            if directions and row["direction"] not in directions:
                continue
            rows.append(row)
    if not rows:
        raise SystemExit("No prompts left after filtering")
    return rows


def render(rows, tokenizer):
    """Apply the chat template here so thinking stays off regardless of TRL version."""
    out = []
    for row in rows:
        text = tokenizer.apply_chat_template(
            row["prompt"], add_generation_prompt=True, tokenize=False, **row["chat_template_kwargs"])
        out.append({"prompt": text, "work_id": row["work_id"], "direction": row["direction"],
                    "rm_context": json.dumps(row["rm_context"], ensure_ascii=False)})
    return out


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def git_commit() -> dict:
    root = Path(__file__).resolve().parents[1]
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True,
                                text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=root,
                                    capture_output=True, text=True, check=False).stdout.strip())
        return {"commit": commit, "dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def main(argv=None):
    args = parse_args(argv)
    import datasets
    import peft
    import torch
    import transformers
    import trl
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
    from trl import GRPOConfig, GRPOTrainer

    args.output.mkdir(parents=True, exist_ok=True)
    client = RMClient(base_url=args.rm_url, model_id=MODEL_ID)
    rm_info = client.ready()

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    rows = load_rows(args.data, args.directions)
    dataset = datasets.Dataset.from_list(render(rows, tokenizer)).shuffle(seed=args.seed)
    if args.limit:
        dataset = dataset.select(range(min(args.limit, len(dataset))))
    # TRL would truncate long prompts and cut the template; drop them instead and record which.
    prompt_lengths = [len(tokenizer(p, add_special_tokens=False).input_ids) for p in dataset["prompt"]]
    keep = [i for i, n in enumerate(prompt_lengths) if n <= args.max_prompt_length]
    dropped = [dataset[i]["work_id"] for i in range(len(dataset)) if prompt_lengths[i] > args.max_prompt_length]
    if dropped:
        print(f"warning: dropped {len(dropped)} prompts longer than --max-prompt-length", file=sys.stderr)
        dataset = dataset.select(keep)

    reward = TitleReward(client=client, num_generations=args.num_generations, weights=args.weights,
                         max_completion_length=args.max_completion_length,
                         log_path=str(args.output / "rewards.jsonl"))
    completions = args.prompts_per_step * args.num_generations
    config = GRPOConfig(
        output_dir=str(args.output),
        seed=args.seed,
        learning_rate=args.learning_rate,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.micro_batch,
        gradient_accumulation_steps=completions // args.micro_batch,
        num_generations=args.num_generations,
        max_prompt_length=args.max_prompt_length,
        max_completion_length=args.max_completion_length,
        temperature=args.temperature,
        top_p=args.top_p,
        beta=args.beta,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        remove_unused_columns=False,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_strategy="steps",
        report_to="none",
    )

    class TitleMetrics(TrainerCallback):
        def on_log(self, _args, state, control, logs=None, **kwargs):
            if logs is None:
                return
            logs.update(reward.pop_counters())
            if torch.cuda.is_available():
                logs["gpu/peak_reserved_mib"] = torch.cuda.max_memory_reserved() / 2**20
                logs["gpu/peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20

    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa")
    trainer = GRPOTrainer(
        model=model,
        reward_funcs=[reward],
        args=config,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.0,
                               target_modules=LORA_TARGETS, task_type="CAUSAL_LM"),
        callbacks=[TitleMetrics()],
    )

    manifest = {
        "argv": sys.argv if argv is None else argv,
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "data": {"path": str(args.data), "sha256": sha256(args.data), "prompts": len(dataset),
                 "max_prompt_tokens": max(prompt_lengths), "dropped_long_prompts": dropped},
        "rm": rm_info,
        "weights": reward.weights,
        "code": git_commit(),
        "versions": {m.__name__: m.__version__ for m in (torch, transformers, trl, peft, datasets)},
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    (args.output / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                                                   encoding="utf8")
    resume = True if args.resume == "latest" else args.resume
    trainer.train(resume_from_checkpoint=resume)
    trainer.save_model(str(args.output / "final"))
    tokenizer.save_pretrained(str(args.output / "final"))


if __name__ == "__main__":
    main()
