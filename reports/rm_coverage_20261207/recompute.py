"""Rebuild the 2026-12-07 coverage tables offline with Python 3.10+."""

import json
from fractions import Fraction
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ORIGINAL = dict(F=10, GM=25, A=25, N=15, C1=10, D1=10, C2=5)
CURRENT = dict(F=45, GM=50, A=50, N=30, C1=20, D1=20, C2=10)


def points(pool):
    """Twice the number of wins plus ties, excluding self."""
    return {
        item["id"]: {
            dim: sum(
                2 * (value > other["rewards"][dim]) + (value == other["rewards"][dim])
                for other in pool
            ) - 1
            for dim, value in item["rewards"].items()
        }
        for item in pool
    }


def weighted_order(scores, weights):
    def key(cid):
        row = scores[cid]
        total = sum(row[d] * weight for d, weight in weights.items())
        return -total, -row["F"], -row["GM"], cid

    return sorted(scores, key=key)


def measure(work):
    pool = work["candidates"]
    assert len(pool) == len({item["id"] for item in pool}) == 24
    ready = {item["id"] for item in pool if item["ready"]}
    full = points(pool)
    original = weighted_order(full, ORIGINAL)
    assert original == [item["id"] for item in pool]
    kept = [c for c in pool if full[c["id"]]["F"] * 100 >= 20 * 2 * (len(pool) - 1)]

    def fusion(cid):
        ranks = [len(pool) - Fraction(p, 2) for p in full[cid].values()]
        return sum(1 / (9 + rank) for rank in ranks)

    orders = {
        "original": original,
        "current": weighted_order(points(kept), CURRENT),
        "equal": sorted(original, key=lambda cid: -sum(full[cid].values())),
        "RRF": sorted(original, key=fusion, reverse=True),
    }
    counts = {}
    for size in (4, 8):
        counts[str(size)] = {
            name: len(ready.intersection(order[:size])) for name, order in orders.items()
        }
    return {k: work[k] for k in ("work_id", "title_zh", "split", "model")} | {
        "available": len(ready), "counts": counts,
    }


def summarize(rows):
    result = {"n": len(rows), "available": sum(r["available"] > 0 for r in rows)}
    for size in (4, 8):
        block = {}
        for name in ("current", "RRF", "original", "equal"):
            values = [r["counts"][str(size)][name] for r in rows]
            block[name] = {
                "hit": sum(v >= 1 for v in values),
                "two": sum(v >= 2 for v in values),
                "titles": sum(values),
            }
        block["random_expected_works"] = sum(
            1 - comb(24 - r["available"], size) / comb(24, size) for r in rows
        )
        result[str(size)] = block
    return result


def main():
    rows = [measure(json.loads(line)) for line in (ROOT / "works.jsonl").read_text("utf8").splitlines()]
    assert len(rows) == len({row["work_id"] for row in rows}) == 42
    groups = {"all": rows}
    for field in ("split", "model"):
        for value in sorted({row[field] for row in rows}):
            groups[value] = [row for row in rows if row[field] == value]
    output = {"summary": {k: summarize(v) for k, v in groups.items()}, "works": rows}
    (ROOT / "results.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf8", newline="\n"
    )


if __name__ == "__main__":
    main()
