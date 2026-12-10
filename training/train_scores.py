"""Distill eight DeepSeek title scores into one prompt-conditioned reward adapter."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path
from statistics import median

from .data import sha256
from .prepare_scores import LABEL_SOURCE, RELEASE, load_scores
from .score_prompts import PROMPTS, load_full_rubric, score_messages

CENTER, SCALE = 5.5, 2.0


def encode(rows, tokenizer, max_length, selected_dimensions=tuple(PROMPTS), prompts=PROMPTS):
    dataset, dimensions = [], []
    for row in rows:
        for dimension in selected_dimensions:
            if dimension not in row["scores"]:
                continue
            ids = tokenizer.apply_chat_template(
                score_messages(row, dimension, prompts), tokenize=True, return_dict=False,
            )
            if len(ids) > max_length:
                key = f"{row['work_id']}/{row['candidate_id']}/{dimension}"
                raise ValueError(f"{key}: {len(ids)} tokens exceed --max-length {max_length}")
            dataset.append({"input_ids": ids, "labels": (row["scores"][dimension] - CENTER) / SCALE})
            dimensions.append(dimension)
    return dataset, dimensions


def score_metrics(predictions, labels, dimensions, baselines):
    import numpy as np

    logits = np.asarray(predictions).reshape(-1)
    target = np.asarray(labels).reshape(-1) * SCALE + CENTER
    if len(logits) != len(target) or len(target) != len(dimensions) or not np.isfinite(logits).all():
        raise ValueError("Expected one finite reward per score label")
    scores = np.clip(logits * SCALE + CENTER, 1, 10)
    result = {}
    dimensions = np.asarray(dimensions)
    errors = []
    for name in baselines:
        mask = dimensions == name
        if not mask.any():
            raise ValueError(f"Missing evaluation labels for {name}")
        error = np.abs(scores[mask] - target[mask])
        errors.append(error.mean())
        result.update({
            f"{name}_n": int(mask.sum()),
            f"{name}_mae": float(error.mean()),
            f"{name}_rmse": float(np.sqrt(np.mean(error ** 2))),
            f"{name}_within_one": float(np.mean(error <= 1)),
            f"{name}_median_baseline_mae": float(np.abs(baselines[name] - target[mask]).mean()),
        })
    result["macro_mae"] = float(np.mean(errors))
    result["median_baseline_macro_mae"] = float(np.mean([
        result[f"{name}_median_baseline_mae"] for name in baselines
    ]))
    return result


def run(args):
    import torch
    from transformers import (
        AutoTokenizer,
        DataCollatorWithPadding,
        Trainer,
        TrainerCallback,
        TrainingArguments,
        set_seed,
    )

    from .trainer import make_adapter, prepare_base, write_json

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("Both modes require a CUDA GPU with native BF16 support")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one GPU with CUDA_VISIBLE_DEVICES")
    model_dir = args.model_dir.resolve()
    config_path = model_dir / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if "Qwen3ForSequenceClassification" not in (config.get("architectures") or []):
        raise ValueError("Expected a local Skywork Qwen3 sequence classification reward snapshot")
    manifest = json.loads((args.data_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("label_source") != LABEL_SOURCE:
        raise ValueError("Expected the DeepSeek score release")
    train_rows = load_scores(args.data_dir, "train", manifest)
    dev_rows = load_scores(args.data_dir, "dev", manifest)
    if {r["group_id"] for r in train_rows} & {r["group_id"] for r in dev_rows}:
        raise ValueError("Train and dev work groups overlap")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        raise ValueError("The reward tokenizer must define a pad token")
    selected = (args.dimension,) if args.dimension else tuple(PROMPTS)
    prompts = (load_full_rubric(manifest.get("teacher_prompt_hashes"))
               if args.prompt_profile == "full-rubric" else PROMPTS)
    train_set, train_dimensions = encode(train_rows, tokenizer, args.max_length, selected, prompts)
    dev_set, dev_dimensions = encode(dev_rows, tokenizer, args.max_length, selected, prompts)
    baselines = {name: median([r["scores"][name] for r in train_rows if name in r["scores"]])
                 for name in selected}
    smoke = args.max_steps > 0
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=args.resume_from_checkpoint is not None)
    saved_config = (
        json.loads((output / "run.json").read_text(encoding="utf-8"))
        if args.resume_from_checkpoint else None
    )
    set_seed(args.seed)
    base = prepare_base(model_dir, tokenizer.pad_token_id, training=True, mode=args.mode)
    base.config.problem_type = "regression"
    model = make_adapter(base)
    settings = TrainingArguments(
        output_dir=str(output / "checkpoints"),
        logging_dir=(saved_config["training_arguments"]["logging_dir"]
                     if saved_config else str(output / "logs")),
        per_device_train_batch_size=1, per_device_eval_batch_size=1,
        gradient_accumulation_steps=16, num_train_epochs=args.epochs, max_steps=args.max_steps,
        learning_rate=2e-5, lr_scheduler_type="linear", warmup_ratio=0.03,
        optim="adamw_torch", weight_decay=0.01, max_grad_norm=1.0, bf16=True,
        eval_strategy="no" if smoke else "epoch", save_strategy="no" if smoke else "epoch",
        save_total_limit=2, load_best_model_at_end=not smoke,
        metric_for_best_model="macro_mae", greater_is_better=False,
        logging_steps=25, report_to="none", seed=args.seed, label_names=["labels"],
    )
    class SaveProgress(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            if not smoke and state.global_step % checkpoint_steps == 0:
                control.should_save = True
            return control

    checkpoint_steps = args.checkpoint_steps
    trainer = Trainer(
        model=model, args=settings, train_dataset=train_set, eval_dataset=dev_set,
        processing_class=tokenizer, data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=lambda p: score_metrics(p.predictions, p.label_ids, dev_dimensions, baselines),
        callbacks=[SaveProgress()],
    )
    run_config = {
        "mode": args.mode, "model_dir": str(model_dir), "base_config_sha256": sha256(config_path),
        "data": manifest, "prompts_sha256": sha256(Path(__file__).with_name("score_prompts.py")),
        "trainer_sha256": sha256(Path(__file__)), "max_length": args.max_length,
        "dimensions": list(selected),
        "checkpoint_steps": checkpoint_steps, "train_medians": baselines,
        "training_arguments": settings.to_dict(), "score_center": CENTER, "score_scale": SCALE,
        "versions": {name: version(name) for name in
                     ("torch", "transformers", "peft", "accelerate", "bitsandbytes")},
    }
    if args.prompt_profile == "full-rubric":
        run_config["prompt_profile"] = args.prompt_profile
        run_config["dimension_prompts"] = {name: prompts[name] for name in selected}
    # Compare JSON-compatible values so serializing arguments does not change tuple types.
    run_config = json.loads(json.dumps(run_config))
    if saved_config is not None:
        if run_config != saved_config:
            raise ValueError("The saved run configuration does not match the resume arguments")
    else:
        write_json(output / "run.json", run_config)
    # Qwen's regression loss is a microbatch mean. Let Trainer scale it for accumulation.
    trainer.model_accepts_loss_kwargs = False
    torch.cuda.reset_peak_memory_stats()
    checkpoint = args.resume_from_checkpoint
    metrics = {
        "train": trainer.train(resume_from_checkpoint=str(checkpoint) if checkpoint else None).metrics,
        "smoke": smoke,
        "resumed_from_checkpoint": str(checkpoint) if checkpoint else None,
    }
    trainer.save_model(str(output / "adapter"))
    if not smoke:
        metrics["dev"] = trainer.evaluate()
        metrics["best_checkpoint"] = trainer.state.best_model_checkpoint
        test_rows = load_scores(args.data_dir, "test", manifest)
        if {r["group_id"] for r in train_rows + dev_rows} & {r["group_id"] for r in test_rows}:
            raise ValueError("Test work groups overlap with train or dev")
        test_set, test_dimensions = encode(test_rows, tokenizer, args.max_length, selected, prompts)
        trainer.compute_metrics = lambda p: score_metrics(p.predictions, p.label_ids, test_dimensions, baselines)
        metrics["test"] = trainer.evaluate(test_set, metric_key_prefix="test")
        if args.dimension:
            trainer.compute_metrics = lambda p: score_metrics(
                p.predictions, p.label_ids, train_dimensions, baselines,
            )
            metrics["fit"] = trainer.evaluate(train_set, metric_key_prefix="fit")
    metrics["peak_reserved_mib"] = torch.cuda.max_memory_reserved() / 1024 ** 2
    write_json(output / "metrics.json", metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("lora", "qlora"))
    parser.add_argument("--dimension", choices=tuple(PROMPTS), help="Train a single scoring dimension")
    parser.add_argument("--prompt-profile", choices=("compact", "full-rubric"), default="compact")
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--data-dir", type=Path, default=RELEASE)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--max-length", type=int)
    parser.add_argument("--max-steps", type=int, default=-1, help="Positive value enables a smoke run")
    parser.add_argument("--seed", type=int, default=20261108)
    parser.add_argument("--checkpoint-steps", type=int, default=100)
    parser.add_argument("--resume-from-checkpoint", type=Path)
    args = parser.parse_args()
    if args.max_length is None:
        args.max_length = 2048 if args.prompt_profile == "full-rubric" else 1024
    if min(args.epochs, args.max_length, args.checkpoint_steps) < 1 or args.max_steps < -1 or args.max_steps == 0:
        parser.error("Epochs, length and checkpoint interval must be positive. Use -1 or positive smoke steps.")
    if args.resume_from_checkpoint:
        checkpoint = args.resume_from_checkpoint.resolve()
        output = args.output_dir.resolve()
        required = ("trainer_state.json", "optimizer.pt", "scheduler.pt", "rng_state.pth",
                    "adapter_config.json", "adapter_model.safetensors")
        if (args.max_steps > 0 or checkpoint.parent != output / "checkpoints"
                or not checkpoint.name.startswith("checkpoint-")
                or (output / "metrics.json").exists()
                or not all((checkpoint / name).is_file() for name in required)):
            parser.error("Resume requires a complete checkpoint from this unfinished formal run")
        args.resume_from_checkpoint = checkpoint
    elif args.output_dir.exists():
        parser.error("--output-dir must be new")
    run(args)


if __name__ == "__main__":
    main()
