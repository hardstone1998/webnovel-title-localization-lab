"""Single-GPU QLoRA training with the same reward head as the Skywork pilot."""

import gc
import json
import random
from importlib.metadata import version
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from torch.nn.functional import softplus
from transformers import AutoModelForSequenceClassification, AutoTokenizer, BitsAndBytesConfig

from .data import preference_metrics, sha256, training_weights


def encode_pairs(tokenizer, splits, max_length):
    encoded = {}
    for split, pairs in splits.items():
        encoded[split] = []
        for pair in pairs:
            ids = [
                tokenizer.apply_chat_template(messages, tokenize=True, return_dict=False)
                for messages in (pair.chosen, pair.rejected)
            ]
            length = max(map(len, ids))
            if length > max_length:
                raise ValueError(
                    f"{split} pair {pair.metadata['pair_id']} has {length} tokens "
                    f"and exceeds --max-length {max_length}. Increase the limit or "
                    "shorten the shared synopsis in a new dataset release."
                )
            encoded[split].append(ids)
    return encoded


def pair_rewards(model, tokenizer, encoded_pairs):
    ids = [sequence for pair in encoded_pairs for sequence in pair]
    batch = tokenizer.pad({"input_ids": ids}, padding=True, return_tensors="pt")
    logits = model(**batch.to(model.device)).logits.float()
    return logits.reshape(len(encoded_pairs), 2)


@torch.no_grad()
def evaluate(model, tokenizer, pairs, encoded, batch_size):
    model.eval()
    scores = []
    for start in range(0, len(encoded), batch_size):
        rewards = pair_rewards(model, tokenizer, encoded[start:start + batch_size])
        if not torch.isfinite(rewards).all():
            raise RuntimeError("Non-finite dev rewards")
        scores.extend(rewards.tolist())
    return preference_metrics(pairs, [chosen - rejected for chosen, rejected in scores])


def train_epoch(model, tokenizer, encoded, weights, optimizer, order, args, step):
    model.train()
    loss_sum = 0.0
    for offset in range(0, len(order), args.accumulation_pairs):
        chunk = order[offset:offset + args.accumulation_pairs]
        optimizer.zero_grad(set_to_none=True)
        for start in range(0, len(chunk), args.microbatch_pairs):
            indices = chunk[start:start + args.microbatch_pairs]
            rewards = pair_rewards(model, tokenizer, [encoded[i] for i in indices])
            margin = rewards[:, 0] - rewards[:, 1]
            bt = softplus(-margin)
            center = 0.01 * rewards.sum(dim=1).square()
            pair_weight = rewards.new_tensor([weights[i] for i in indices])
            loss = ((bt + center) * pair_weight).sum() / len(chunk)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss before optimizer step {step + 1}")
            loss.backward()
            loss_sum += bt.detach().sum().item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        for group in optimizer.param_groups:
            group["lr"] = args.learning_rate * min(1, (step + 1) / 3)
        optimizer.step()
        step += 1
    optimizer.zero_grad(set_to_none=True)
    return step, loss_sum / len(order)


def prepare_base(model_dir, pad_token_id, training, mode="qlora"):
    options = {}
    if mode == "qlora":
        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            llm_int8_skip_modules=["score"],
        )
    model, loading = AutoModelForSequenceClassification.from_pretrained(
        model_dir, num_labels=1, torch_dtype=torch.bfloat16,
        device_map={"": 0}, attn_implementation="sdpa", local_files_only=True,
        output_loading_info=True, **options,
    )
    if "score.weight" in loading["missing_keys"]:
        raise ValueError("The base snapshot must contain a pretrained reward score head")
    model.config.pad_token_id = pad_token_id
    model.config.use_cache = False
    if mode == "qlora":
        return prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=training,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
    if training:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model


def make_adapter(model):
    return get_peft_model(model, LoraConfig(
        task_type="SEQ_CLS", r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"],
        modules_to_save=["score"], lora_dropout=0.0,
    ))


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def train(args, splits, inventory):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Training requires a CUDA GPU with BF16 support")
    model_dir = args.model_dir.resolve()
    config_path = model_dir / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if "Qwen3ForSequenceClassification" not in (config.get("architectures") or []):
        raise ValueError("Expected a Qwen3 sequence classification reward snapshot")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        raise ValueError("The reward model tokenizer must define a padding token")
    encoded = encode_pairs(tokenizer, splits, args.max_length)
    weights = training_weights(splits["train"])
    output = args.output_dir.resolve()
    output.mkdir(parents=True)
    write_json(output / "run.json", {
        "arguments": {key: str(value) if isinstance(value, Path) else value
                      for key, value in vars(args).items()},
        "base_model_dir": str(model_dir),
        "base_config_sha256": sha256(config_path),
        "data": inventory,
        "objective": "Platform/group-weighted Bradley–Terry with 0.01 reward centering",
        "checkpoint_selection": "Highest dev group macro accuracy, then lowest pair log loss",
        "versions": {package: version(package) for package in
                     ("torch", "transformers", "peft", "bitsandbytes", "accelerate")},
        "code_sha256": {name: sha256(Path(__file__).with_name(name)) for name in
                        ("data.py", "train_rm.py", "trainer.py")},
    })
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    model = make_adapter(prepare_base(model_dir, tokenizer.pad_token_id, training=True))
    baseline = evaluate(model, tokenizer, splits["dev"], encoded["dev"], args.microbatch_pairs)
    print(json.dumps({"dev_before": baseline}), flush=True)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.learning_rate)
    step, best_key = 0, (-1.0, float("-inf"))
    for epoch in range(1, args.epochs + 1):
        order = list(range(len(encoded["train"])))
        rng.shuffle(order)
        step, loss = train_epoch(model, tokenizer, encoded["train"], weights, optimizer, order, args, step)
        dev = evaluate(model, tokenizer, splits["dev"], encoded["dev"], args.microbatch_pairs)
        checkpoint = Path("checkpoints") / f"epoch-{epoch:02d}"
        model.save_pretrained(output / checkpoint)
        result = {
            "epoch": epoch, "optimizer_steps": step, "train_pair_log_loss": loss,
            "dev": dev, "adapter": checkpoint.as_posix(),
        }
        with (output / "history.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(result) + "\n")
        print(json.dumps(result), flush=True)
        key = (dev["group_macro_accuracy"], -dev["pair_log_loss"])
        if key > best_key:
            best_key, best = key, result
            with torch.no_grad():
                reference = pair_rewards(model, tokenizer, encoded["dev"][:1]).cpu()

    tokenizer.save_pretrained(output / "tokenizer")
    del optimizer, model
    gc.collect()
    torch.cuda.empty_cache()
    restored = PeftModel.from_pretrained(
        prepare_base(model_dir, tokenizer.pad_token_id, training=False), output / best["adapter"],
    ).eval()
    with torch.no_grad():
        reloaded = pair_rewards(restored, tokenizer, encoded["dev"][:1]).cpu()
    torch.testing.assert_close(reloaded, reference, atol=1e-3, rtol=0)
    write_json(output / "metrics.json", {
        "status": "completed", "optimizer_steps": step, "dev_before": baseline, "best": best,
        "reload_max_abs_error": (reloaded - reference).abs().max().item(),
    })
