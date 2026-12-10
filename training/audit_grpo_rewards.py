"""Replay current rank weights on historical dev predictions (GM references differ from API)."""

import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median, pstdev

ROOT = Path(__file__).resolve().parents[1]


def rows(path):
    with path.open(encoding="utf8") as stream:
        for line in stream:
            yield json.loads(line)


def replay():
    config = json.loads((ROOT / "configs/reward.skywork_v3.json").read_text(encoding="utf8"))
    weights = {d: w for d, w in config["weights"].items() if w}
    predictions = defaultdict(dict)
    for file in ("dev.jsonl", "dev_lists.jsonl"):
        for work, dim, _, scores in rows(ROOT / "artifacts/skywork_v3_20261204/pair" / file):
            predictions[work][dim] = scores

    counts = Counter()
    spreads = []
    for work in rows(ROOT / "data/processed/reward/dimension_v3_split_20261204/works/dev.jsonl"):
        scores = predictions[work["work_id"]]
        gates = work["F_gate"]
        ids = sorted(gates)
        if any(set(scores.get(d, {})) != set(ids) for d in weights):
            counts["incomplete"] += 1
            continue
        points = {
            i: {
                d: sum(
                    2 * (scores[d][i] > scores[d][j]) + (scores[d][i] == scores[d][j])
                    for j in ids
                    if i != j
                )
                for d in weights
            }
            for i in ids
        }
        totals = {i: sum(weights[d] * points[i][d] for d in weights) for i in ids}
        best = min(ids, key=lambda i: (-totals[i], -points[i]["F"], -points[i]["GM"], i))
        spread = pstdev(totals.values()) / (2 * (len(ids) - 1) * sum(weights.values()))
        spreads.append(spread)
        counts["works"] += 1
        counts["zero_variance"] += spread == 0
        counts["titles"] += len(ids)
        counts["critical_pool"] += sum(v == "excluded_critical" for v in gates.values())
        counts["critical_winner"] += gates[best] == "excluded_critical"
        counts["avoidable_critical_winner"] += (
            gates[best] == "excluded_critical" and "passed_F_gate" in gates.values()
        )
    return dict(counts, median_group_std=median(spreads))


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2))
