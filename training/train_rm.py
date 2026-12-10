"""Train a platform-conditioned Skywork/Qwen3 title reward adapter."""

import argparse
import json
import math
from pathlib import Path

from .data import load_release


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--allow-weak-labels", action="store_true")
    parser.add_argument("--validate-only", action="store_true", help="Audit data without loading a model")
    parser.add_argument("--model-dir", type=Path, help="Local Skywork/Qwen3 reward model snapshot")
    parser.add_argument("--output-dir", type=Path, help="New run directory")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-length", type=int, default=768)
    parser.add_argument("--microbatch-pairs", type=int, default=1)
    parser.add_argument("--accumulation-pairs", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=20261023)
    args = parser.parse_args(argv)
    if not args.validate_only:
        if args.model_dir is None or not (args.model_dir / "config.json").is_file():
            parser.error("--model-dir must point to a local reward model snapshot")
        if args.output_dir is None or args.output_dir.exists():
            parser.error("--output-dir must be a new directory")
        if min(args.epochs, args.max_length, args.microbatch_pairs, args.accumulation_pairs) < 1:
            parser.error("epochs, token limit and pair batch sizes must be positive")
        if args.microbatch_pairs > args.accumulation_pairs:
            parser.error("--microbatch-pairs cannot exceed --accumulation-pairs")
        if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
            parser.error("--learning-rate must be finite and positive")

    try:
        splits, inventory = load_release(args.data_dir, args.allow_weak_labels)
    except (OSError, TypeError, ValueError) as error:
        parser.error(str(error))
    if args.validate_only:
        print(json.dumps(inventory, indent=2, ensure_ascii=False))
        return

    try:
        from .trainer import train
    except ImportError as error:
        parser.error(f"{error}. Install the dependencies from training/requirements.txt.")

    train(args, splits, inventory)


if __name__ == "__main__":
    main()
