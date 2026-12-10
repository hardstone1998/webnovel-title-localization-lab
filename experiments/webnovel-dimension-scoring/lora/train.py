"""Fit the original Skywork reward head and q/v LoRA to v2 DeepSeek scores."""
import argparse
import csv
import hashlib
import itertools
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from transformers import AutoTokenizer, DataCollatorWithPadding, Trainer, TrainingArguments, set_seed
from transformers.trainer_utils import get_last_checkpoint

from training.trainer import make_adapter, prepare_base, write_json


def encode(path, tokenizer, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected["sha256"]:
        raise ValueError(f"Release fingerprint mismatch: {path}")
    inputs, metadata = [], []
    with path.open(encoding="utf8") as handle:
        for line in handle:
            row = json.loads(line)
            ids = tokenizer.apply_chat_template(row.pop("messages"), tokenize=True, return_dict=False)
            if not 0 < len(ids) <= 2048:
                raise ValueError(f"Unsupported input length {len(ids)}: {row}")
            inputs.append({"input_ids": ids, "labels": (row["score"] - 5.5) / 2})
            metadata.append(row)
    assert len(inputs) == expected["rows"]
    return inputs, metadata


def evaluate(name, trainer, data, rows, calibration_data, calibration_rows, output):
    raw = trainer.predict(data).predictions.reshape(-1).astype(float)
    if not np.isfinite(raw).all():
        raise ValueError("Nonfinite dev rewards")
    calibration = {}
    if name == "base":
        rewards = trainer.predict(calibration_data).predictions.reshape(-1).astype(float)
        assert np.isfinite(rewards).all()
        for dim in sorted({r["dimension"] for r in rows}):
            idx = [i for i, r in enumerate(calibration_rows) if r["dimension"] == dim]
            x = rewards[idx]
            y = np.array([calibration_rows[i]["score"] for i in idx])
            slope = max(0., float(np.mean((x-x.mean())*(y-y.mean())) / x.var())) if x.var() else 0.
            calibration[dim] = slope, float(y.mean() - slope * x.mean())
    errors, grouped = defaultdict(list), defaultdict(list)
    with (output / f"{name}.dev.csv").open("w", encoding="utf8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["work_id", "dimension", "candidate_id", "teacher", "raw_reward", "predicted_score"])
        for r, value in zip(rows, raw, strict=True):
            dim = r["dimension"]
            slope, intercept = calibration.get(dim, (2., 5.5))
            predicted = float(np.clip(slope * value + intercept, 1, 10))
            errors[dim].append(abs(predicted - r["score"]))
            grouped[dim, r["work_id"]].append((r["score"], value))
            writer.writerow([r["work_id"], dim, r["candidate_id"], r["score"], value, predicted])
    metrics = {dim: {"mae": mean(err), "n": len(err), "correct": 0, "pairs": 0} for dim, err in errors.items()}
    for (dim, _), book in grouped.items():
        for (a, x), (b, y) in itertools.combinations(book, 2):
            if a != b:
                metrics[dim]["pairs"] += 1
                metrics[dim]["correct"] += int((a-b)*(x-y) > 0)
    write_json(output / f"{name}.metrics.json", {
        "dimensions": metrics, "macro_mae": mean(m["mae"] for m in metrics.values()),
        "macro_pair_accuracy": mean(m["correct"]/m["pairs"] for m in metrics.values() if m["pairs"]),
        "micro_pair_accuracy": sum(m["correct"] for m in metrics.values())/sum(m["pairs"] for m in metrics.values()),
        "calibration": calibration,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((args.data_dir/"manifest.json").read_text("utf8"))
    config_hash = hashlib.sha256((args.model_dir/"config.json").read_bytes()).hexdigest()
    if config_hash != "e017d6f50c3ed8e455883af28361d3ca3166e0f42c26af770b75511cd6297703":
        raise ValueError("Unexpected Skywork model config")
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    tokenizer.padding_side = "right"
    train, train_rows = encode(args.data_dir/"train.jsonl", tokenizer, manifest["splits"]["train"])
    dev, dev_rows = encode(args.data_dir/"dev.jsonl", tokenizer, manifest["splits"]["dev"])
    train_ids = {r["work_id"] for r in train_rows}
    assert train_ids.isdisjoint(r["work_id"] for r in dev_rows)
    config = {"dataset": manifest, "base_config_sha256": config_hash, "epochs": 1, "seed": 20261122,
              "training_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "max_observed_tokens": max(len(r["input_ids"]) for r in train+dev)}
    path = output/"run.json"
    if path.exists() and json.loads(path.read_text("utf8")) != config:
        raise ValueError("Experiment configuration changed")
    write_json(path, config)
    print("Tokenization verified", len(train), len(dev), config["max_observed_tokens"], flush=True)
    if args.preflight or (output/"lora.metrics.json").exists():
        return
    set_seed(config["seed"])
    common = dict(output_dir=str(output/"checkpoints"), bf16=True, report_to="none",
                  per_device_eval_batch_size=2, label_names=["labels"], disable_tqdm=True, seed=config["seed"])
    collator = DataCollatorWithPadding(tokenizer)
    cal_ids = set(sorted(train_ids, key=lambda w: hashlib.sha256(w.encode()).digest())[:64])
    idx = [i for i, r in enumerate(train_rows) if r["work_id"] in cal_ids]
    cal, cal_rows = [train[i] for i in idx], [train_rows[i] for i in idx]
    if not (output/"base.metrics.json").exists():
        model = prepare_base(args.model_dir, tokenizer.pad_token_id, False, mode="lora")
        model.config.problem_type = "regression"
        baseline = Trainer(model=model, args=TrainingArguments(**common), data_collator=collator)
        evaluate("base", baseline, dev, dev_rows, cal, cal_rows, output)
        del baseline, model
        import gc
        gc.collect()
        torch.cuda.empty_cache()
    set_seed(config["seed"])
    model = prepare_base(args.model_dir, tokenizer.pad_token_id, True, mode="lora")
    model.config.problem_type = "regression"
    adapter = make_adapter(model)
    adapter.print_trainable_parameters()
    settings = TrainingArguments(**common, per_device_train_batch_size=2, gradient_accumulation_steps=8,
                                 num_train_epochs=config["epochs"], learning_rate=2e-5, warmup_ratio=0.03,
                                 optim="adamw_torch", weight_decay=0.01, logging_steps=25,
                                 save_strategy="steps", save_steps=100, save_total_limit=2)
    trainer = Trainer(model=adapter, args=settings, train_dataset=train, data_collator=collator,
                      processing_class=tokenizer)
    trainer.model_accepts_loss_kwargs = False
    checkpoint = get_last_checkpoint(common["output_dir"])
    trainer.train(resume_from_checkpoint=checkpoint)
    trainer.save_model(str(output/"adapter"))
    evaluate("lora", trainer, dev, dev_rows, cal, cal_rows, output)


if __name__ == "__main__":
    main()
