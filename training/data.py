"""Validate the released pairwise RM format before loading any model."""

import hashlib
import json
import math
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

SPLITS = ("train", "dev")
IDENTIFIERS = ("pair_id", "work_id", "group_id")
PLATFORMS = ("webnovel", "tapread")


@dataclass
class Pair:
    chosen: list[dict[str, str]]
    rejected: list[dict[str, str]]
    metadata: dict


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def read_verified(folder, name, manifest):
    path = folder / name
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != manifest.get("output_hashes", {}).get(name):
        raise ValueError(f"{path}: missing or mismatched SHA256 in manifest.json")
    rows = []
    for number, line in enumerate(content.decode("utf-8-sig").splitlines(), 1):
        if line.strip():
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{number}: invalid JSON") from error
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{number}: expected a JSON object")
            rows.append(row)
    return rows


def check_dialogue(messages, where):
    if not isinstance(messages, list) or len(messages) != 2:
        raise ValueError(f"{where}: expected a user prompt and an assistant title")
    for message, role in zip(messages, ("user", "assistant")):
        if (
            not isinstance(message, dict)
            or set(message) != {"role", "content"}
            or message["role"] != role
            or not nonempty(message["content"])
        ):
            raise ValueError(f"{where}: invalid {role} message")


def normalized_title(title):
    return "".join(
        c for c in unicodedata.normalize("NFKC", title).casefold() if c.isalnum()
    )


def check_pair(row, meta, split, rubric, allow_weak, where):
    if set(row) != {"chosen", "rejected"}:
        raise ValueError(f"{where}: keep only chosen and rejected in model input")
    chosen, rejected = row["chosen"], row["rejected"]
    check_dialogue(chosen, where)
    check_dialogue(rejected, where)
    if chosen[0] != rejected[0]:
        raise ValueError(f"{where}: chosen and rejected must share the same prompt")
    if normalized_title(chosen[1]["content"]) == normalized_title(rejected[1]["content"]):
        raise ValueError(f"{where}: identical alternatives")
    platform = meta.get("platform")
    platform_lines = [
        line.removeprefix("Target platform: ").strip()
        for line in chosen[0]["content"].splitlines()
        if line.startswith("Target platform: ")
    ]
    if platform not in PLATFORMS or platform_lines != [platform]:
        raise ValueError(f"{where}: target platform in prompt and metadata must agree")
    if meta.get("split") != split or not all(nonempty(meta.get(key)) for key in IDENTIFIERS):
        raise ValueError(f"{where}: expected {split} and nonempty pair, work and group IDs")
    weight = meta.get("sample_weight", 1.0)
    if type(weight) not in (int, float) or not 0 < weight <= 1:
        raise ValueError(f"{where}: sample_weight must be in (0, 1]")

    source = meta.get("label_source")
    if source == "human_preference":
        if not (
            nonempty(rubric)
            and meta.get("rubric_version") == rubric
            and meta.get("human_reviewed") is True
            and meta.get("chosen_validity") == meta.get("rejected_validity") == "valid"
            and nonempty(meta.get("reviewer"))
            and nonempty(meta.get("evidence"))
        ):
            raise ValueError(f"{where}: incomplete human preference or validity metadata")
    elif source == "weak_official_over_generated":
        if not allow_weak:
            raise ValueError(f"{where}: weak labels require --allow-weak-labels")
        if meta.get("task", "style_weak") != "style_weak":
            raise ValueError(f"{where}: validity comparisons belong in a separate dataset")
    else:
        raise ValueError(f"{where}: unsupported label_source {source!r}")


def load_release(folder: Path, allow_weak: bool = False):
    manifest_bytes = (folder / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes.decode("utf-8-sig"))
    if not isinstance(manifest, dict) or not isinstance(manifest.get("output_hashes"), dict):
        raise TypeError("Expected a released pairwise dataset with output_hashes in manifest.json")
    splits = {}
    ids = {key: {} for key in IDENTIFIERS}
    for split in SPLITS:
        rows = read_verified(folder, f"{split}.jsonl", manifest)
        metadata = read_verified(folder, f"{split}.metadata.jsonl", manifest)
        if not rows or len(rows) != len(metadata):
            raise ValueError(f"{split}: need nonempty pairs and one metadata row per pair")
        splits[split] = []
        for index, (row, meta) in enumerate(zip(rows, metadata), 1):
            where = f"{split} pair {index}"
            check_pair(row, meta, split, manifest.get("rubric_version"), allow_weak, where)
            for key in IDENTIFIERS:
                value = meta[key]
                previous = ids[key].setdefault(value, (split, meta["group_id"], index))
                if previous[0] != split:
                    raise ValueError(f"{where}: cross-split {key} overlap: {value}")
                if previous[1] != meta["group_id"]:
                    raise ValueError(f"{where}: inconsistent group for {key} {value}")
                if key == "pair_id" and previous[2] != index:
                    raise ValueError(f"{where}: duplicate pair_id {value}")
            splits[split].append(Pair(row["chosen"], row["rejected"], meta))

    if len({p.metadata["label_source"] for p in splits["dev"]}) != 1:
        raise ValueError("Use a single label source in dev so checkpoint metrics have one meaning")
    return splits, {
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "rubric_version": manifest.get("rubric_version"),
        "splits": {
            split: {
                "pairs": len(pairs),
                "work_groups": len({pair.metadata["group_id"] for pair in pairs}),
                "platform_pairs": dict(Counter(pair.metadata["platform"] for pair in pairs)),
                "label_sources": dict(Counter(pair.metadata["label_source"] for pair in pairs)),
                "sha256": {
                    name: manifest["output_hashes"][name]
                    for name in (f"{split}.jsonl", f"{split}.metadata.jsonl")
                },
            }
            for split, pairs in splits.items()
        },
    }


def training_weights(pairs):
    counts = Counter((p.metadata["platform"], p.metadata["group_id"]) for p in pairs)
    groups_per_platform = Counter(platform for platform, _ in counts)
    weights = []
    for pair in pairs:
        platform, group = pair.metadata["platform"], pair.metadata["group_id"]
        group_size = counts[platform, group]
        balance = len(pairs) / (len(groups_per_platform) * groups_per_platform[platform] * group_size)
        weights.append(balance * pair.metadata.get("sample_weight", 1.0))
    return weights


def preference_metrics(pairs, margins):
    groups = defaultdict(list)
    platforms = defaultdict(list)
    wins, losses = [], []
    for pair, margin in zip(pairs, margins, strict=True):
        win = 1.0 if margin > 0 else 0.0 if margin < 0 else 0.5
        wins.append(win)
        losses.append(max(0, -margin) + math.log1p(math.exp(-abs(margin))))
        groups[pair.metadata["group_id"]].append(win)
        platforms[pair.metadata["platform"]].append(win)
    group_means = [sum(values) / len(values) for values in groups.values()]
    return {
        "pair_accuracy_ties_half": sum(wins) / len(wins),
        "group_macro_accuracy": sum(group_means) / len(group_means),
        "pair_log_loss": sum(losses) / len(losses),
        "platform_pair_accuracy": {
            platform: sum(values) / len(values) for platform, values in platforms.items()
        },
    }
