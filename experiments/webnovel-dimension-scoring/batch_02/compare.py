"""Summarize the two frozen batches using accepted teacher scores only."""
import argparse
import csv
import statistics
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

HERE = Path(__file__).resolve().parent


def midranks(values):
    ordered = sorted(values)
    positions = defaultdict(list)
    for i, value in enumerate(ordered, 1):
        positions[value].append(i)
    return [statistics.mean(positions[value]) for value in values]


def correlations(directory):
    works = defaultdict(lambda: defaultdict(dict))
    with (directory / "results/scores.csv").open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["score"]:
                works[row["work_id"]][row["dimension"]][row["candidate_id"]] = int(row["score"])
    dimensions = ("F", "GM", "A", "N", "C1", "C2", "D1", "D2")
    for left, right in combinations(dimensions, 2):
        coefficients = []
        for work in works.values():
            x, y = work[left], work[right]
            common = sorted(x.keys() & y.keys())
            if len(common) < 4:
                continue
            a, b = [x[k] for k in common], [y[k] for k in common]
            if len(set(a)) > 1 and len(set(b)) > 1:
                coefficients.append(statistics.correlation(midranks(a), midranks(b)))
        yield {"left": left, "right": right, "eligible_books": len(coefficients),
               "mean_within_book_spearman": round(statistics.mean(coefficients), 3) if coefficients else ""}


def describe(batch, directory):
    grouped = defaultdict(lambda: defaultdict(list))
    with (directory / "results/scores.csv").open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            score = int(row["score"]) if row["score"] else None
            grouped[row["dimension"]][row["work_id"]].append(score)
    assert len(grouped) == 8
    for dimension, works in grouped.items():
        assert len(works) == 100 and all(len(values) == 8 for values in works.values())
        valid = [[value for value in values if value is not None] for values in works.values()]
        scores = [value for book in valid for value in book]
        freq = Counter(scores)
        yield {
            "batch": batch, "dimension": dimension, "scored_titles": len(scores),
            "abstentions": 800-len(scores), "mean_when_scored": round(statistics.mean(scores), 2) if scores else "",
            "works_with_two_scored": sum(len(book) >= 2 for book in valid),
            "works_with_distinct_scores": sum(len(set(book)) >= 2 for book in valid),
            **{f"score_{i}": freq[i] for i in range(1, 11)}
        }


def read_scores(path):
    scores = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            key = row["dimension"], row["work_id"], row["candidate_id"]
            if key in scores:
                raise ValueError(f"Duplicate score for {key}")
            scores[key] = int(row["score"]) if row["score"] else None
    return scores


def agreement(deepseek_path, other_path):
    deepseek, other = read_scores(deepseek_path), read_scores(other_path)
    if deepseek.keys() != other.keys():
        raise ValueError("Expected both runs to score the same candidate IDs and dimensions")
    books = defaultdict(lambda: defaultdict(list))
    for (dimension, work_id, candidate_id), reference in deepseek.items():
        books[dimension][work_id].append((reference, other[dimension, work_id, candidate_id]))
    for dimension, works in books.items():
        scores = [row for book in works.values() for row in book]
        shared = [(a, b) for a, b in scores if a is not None and b is not None]
        pairs = Counter()
        for book in works.values():
            for (a1, b1), (a2, b2) in combinations(book, 2):
                if None not in (a1, a2, b1, b2):
                    sign_a, sign_b = (a1 > a2) - (a1 < a2), (b1 > b2) - (b1 < b2)
                    pairs["comparable"] += 1
                    pairs["same_order_including_ties"] += sign_a == sign_b
                    pairs["strict_in_both"] += bool(sign_a and sign_b)
                    pairs["opposite"] += sign_a * sign_b == -1
        yield {
            "dimension": dimension,
            "deepseek_scored": sum(a is not None for a, _ in scores),
            "other_scored": sum(b is not None for _, b in scores),
            "both_scored": len(shared),
            "both_abstained": sum(a is None and b is None for a, b in scores),
            "exact_score_matches_when_both_scored": sum(a == b for a, b in shared),
            "mae_when_both_scored": round(statistics.mean(abs(a - b) for a, b in shared), 3) if shared else "",
            **{name: pairs[name] for name in ("comparable", "same_order_including_ties", "strict_in_both", "opposite")},
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare-run", type=Path, help="Full second-batch score CSV from another model")
    args = parser.parse_args()
    if args.compare_run:
        rows = list(agreement(HERE / "results/scores.csv", args.compare_run))
        with (args.compare_run.parent / "deepseek_agreement.csv").open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        raise SystemExit(0)
    rows = [*describe("01", HERE.parent), *describe("02", HERE)]
    with (HERE/"results/distribution.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    rows = list(correlations(HERE))
    with (HERE / "results/correlations.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
