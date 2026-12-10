"""CPU Bradley-Terry style baseline; no semantic or WebNovel quality claims.

Only prompt and candidate text enter features. Metadata controls grouping/weights.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import re
import sys
import unicodedata


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()]


def normalized(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold()
                   if c.isalnum())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(folder):
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    splits = {}
    for split in ("train", "dev"):
        path = folder / f"{split}.jsonl"
        if sha(path) != manifest["output_hashes"][path.name]:
            raise ValueError(f"Manifest hash mismatch: {path}")
        rows = read(path)
        if not rows:
            raise ValueError("Empty split")
        ids = set()
        for row in rows:
            if any(not isinstance(row.get(k), str) or not row[k].strip()
                   for k in ("prompt", "chosen", "rejected")):
                raise ValueError("Missing model input")
            meta = row["metadata"]
            if meta["split"] != split or meta["pair_id"] in ids:
                raise ValueError("Wrong split or duplicate pair")
            ids.add(meta["pair_id"])
            if normalized(row["chosen"]) == normalized(row["rejected"]):
                raise ValueError("Identical alternatives")
            if platform(row["prompt"]) != meta["platform"]:
                raise ValueError("Platform prompt/metadata mismatch")
        splits[split] = rows
    for field in ("work_id", "group_id", "pair_id"):
        a, b = ({r["metadata"][field] for r in splits[s]} for s in ("train", "dev"))
        if a & b:
            raise ValueError(f"Cross-split {field} overlap")
    titles = [{normalized(r[k]) for r in splits[s] for k in ("chosen", "rejected")}
              for s in ("train", "dev")]
    if titles[0] & titles[1]:
        raise ValueError("Cross-split title overlap")
    return splits, {s: {"sha256": sha(folder / f"{s}.jsonl"), "pairs": len(rows),
                       "works": len({r["metadata"]["work_id"] for r in rows}),
                       "platform_pairs": dict(Counter(r["metadata"]["platform"] for r in rows))}
                    for s, rows in splits.items()}


def platform(prompt):
    match = re.search(r"^Platform: (.+)$", prompt, re.MULTILINE)
    if not match:
        raise ValueError("Missing platform")
    return match[1].strip()


def features(prompt, title, mode):
    words = re.findall(r"\w+", unicodedata.normalize("NFKC", title).casefold())
    n = len(words)
    f = {"length_log": math.log1p(n), "chars_log": math.log1p(len(title)),
         "colon": float(":" in title), "question": float("?" in title),
         "possessive": float("'s" in title or "’s" in title),
         "digit": float(any(c.isdigit() for c in title))}
    if mode != "structure":
        for word in set(words):
            f["word:" + word] = 1 / math.sqrt(max(1, n))
        for a, b in set(zip(words, words[1:])):
            f[f"bigram:{a} {b}"] = 1 / math.sqrt(max(1, n))
    if mode == "platform":
        p = platform(prompt)
        f.update({f"platform:{p}:{k}": v for k, v in list(f.items())})
    return f


def difference(row, mode):
    a = features(row["prompt"], row["chosen"], mode)
    b = features(row["prompt"], row["rejected"], mode)
    return {k: a.get(k, 0) - b.get(k, 0) for k in sorted(a.keys() | b.keys())
            if a.get(k, 0) != b.get(k, 0)}


def dot(weights, feature):
    return sum(weights.get(k, 0) * v for k, v in feature.items())


def score(model, prompt, title):
    return dot(model["weights"], features(prompt, title, model["mode"]))


def metrics(rows, margins, bootstrap=False):
    groups = defaultdict(list)
    platforms = defaultdict(list)
    wins = []
    for row, margin in zip(rows, margins):
        win = 1.0 if margin > 1e-12 else 0.0 if margin < -1e-12 else 0.5
        wins.append(win)
        groups[row["metadata"]["group_id"]].append(win)
        platforms[row["metadata"]["platform"]].append(win)
    means = [sum(v) / len(v) for v in groups.values()]
    result = {"pair_accuracy_ties_half": sum(wins) / len(wins),
              "group_macro_accuracy": sum(means) / len(means),
              "platform_pair_accuracy": {p: sum(v) / len(v) for p, v in platforms.items()},
              "pair_log_loss": sum(max(0, -m) + math.log1p(math.exp(-abs(m)))
                                   for m in margins) / len(margins)}
    if bootstrap:
        rng = random.Random(20261017)
        samples = sorted(sum(rng.choice(means) for _ in means) / len(means)
                         for _ in range(1000))
        result["group_macro_bootstrap_95_interval"] = [samples[25], samples[974]]
    return result


def fit(train, dev, mode, epochs=8, seed=20261017):
    xs = [difference(r, mode) for r in train]
    ds = [difference(r, mode) for r in dev]
    counts = Counter(r["metadata"]["work_id"] for r in train)
    works = defaultdict(set)
    for r in train:
        works[r["metadata"]["platform"]].add(r["metadata"]["work_id"])
    weights, accum = {}, defaultdict(float)
    rng = random.Random(seed)
    history, best, best_value = [], None, -1.0
    for epoch in range(1, epochs + 1):
        order = list(range(len(train)))
        rng.shuffle(order)
        for i in order:
            x, meta = xs[i], train[i]["metadata"]
            balance = len(train) / (len(works) * len(works[meta["platform"]]) * counts[meta["work_id"]])
            margin = dot(weights, x)
            factor = -balance / (1 + math.exp(max(-40, min(40, margin))))
            for k, v in x.items():
                gradient = factor * v
                accum[k] += gradient * gradient
                weights[k] = weights.get(k, 0) - 0.08 * gradient / math.sqrt(accum[k] + 1e-8)
        current = metrics(dev, [dot(weights, x) for x in ds])
        history.append({"epoch": epoch, **current})
        if current["group_macro_accuracy"] > best_value:
            best_value = current["group_macro_accuracy"]
            best = {"mode": mode, "epoch": epoch, "weights": dict(weights)}
    return best, history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path,
                        default=Path("data/processed/reward/catalog_rm_v2/training_release/training"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise ValueError("Use a new output directory")
    splits, inventory = audit(args.data_dir)
    train, dev = splits["train"], splits["dev"]
    args.output_dir.mkdir(parents=True)
    report = {"inventory": inventory, "python": sys.version,
              "script_sha256": sha(Path(__file__)), "seed": 20261017,
              "objective": "Bradley-Terry pairwise logistic; AdaGrad; equal platform/work weighting",
              "selection": "8 epochs; best dev group-macro agreement; earlier epoch on ties",
              "limitations": ["Exploratory weak-label dev, not independent evaluation",
                              "No WebNovel data or semantic validity modeling",
                              "Single generator; official versus generated discrimination may dominate",
                              "Raw rewards are relative, uncalibrated, and not cross-platform comparable"],
              "results": {}}
    for mode in ("structure", "lexical", "platform"):
        model, history = fit(train, dev, mode)
        margins = [score(model, r["prompt"], r["chosen"]) - score(model, r["prompt"], r["rejected"])
                   for r in dev]
        result = metrics(dev, margins, bootstrap=True)
        result["selected_epoch"] = model["epoch"]
        result["history"] = history
        report["results"][mode] = result
        model["supported_platforms"] = sorted(inventory["train"]["platform_pairs"])
        (args.output_dir / f"{mode}_model.json").write_text(json.dumps(model, ensure_ascii=False), encoding="utf-8")
    lengths = [len(re.findall(r"\w+", r["rejected"])) - len(re.findall(r"\w+", r["chosen"])) for r in dev]
    report["shorter_title_baseline"] = metrics(dev, lengths, bootstrap=True)
    (args.output_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: {m: v for m, v in r.items() if m != "history"}
                      for k, r in report["results"].items()}, indent=2))


if __name__ == "__main__":
    main()
