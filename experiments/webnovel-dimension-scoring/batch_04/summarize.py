"""Summarize v3 teacher scores by candidate generator, comparing only within a book."""
import csv
import json
from collections import Counter, defaultdict
from math import comb
from pathlib import Path

BATCH = Path(__file__).resolve().parent
RESULT = BATCH / "results/v3"
DIMS = ("F", "GM", "A", "N", "C1", "C2", "D1", "D2")


def pct(n, d):
    return round(100 * n / d, 3) if d else None


def main():
    sources = json.loads((BATCH / "candidate_sources.private.json").read_text(encoding="utf8"))
    groups = {}
    for wid, titles in sources.items():
        models = set(titles.values())
        if "deepseek-flash" in models and len(models) > 1:
            raise ValueError(f"Mixed candidate sources for {wid}")
        groups[wid] = "deepseek_generated" if "deepseek-flash" in models else "existing"
    assert Counter(groups.values()) == {"existing": 50, "deepseek_generated": 450}
    books = defaultdict(dict)
    with (RESULT / "scores.csv").open(encoding="utf-8-sig", newline="") as handle:
        for r in csv.DictReader(handle):
            wid, dim, title = r["work_id"], r["dimension"], r["title"]
            scores = books[wid, dim]
            assert title in sources[wid] and title not in scores and dim in DIMS
            scores[title] = int(r["score"]) if r["score"] else None
    rows = []
    for group in ("existing", "deepseek_generated"):
        works = [wid for wid, label in groups.items() if label == group]
        for dim in DIMS:
            hist = Counter()
            scored_pairs = ties = books_with_order = 0
            for wid in works:
                scores = books[wid, dim]
                assert len(scores) == 8 and scores.keys() == sources[wid].keys()
                counts = Counter(s for s in scores.values() if s is not None)
                hist.update(counts)
                scored_pairs += comb(counts.total(), 2)
                ties += sum(comb(n, 2) for n in counts.values())
                books_with_order += len(counts) >= 2
            n = hist.total()
            total = len(works) * 8
            row = dict(group=group, dimension=dim, works=len(works), candidates=total, scored=n,
                       abstained=total-n, abstention_pct=pct(total-n,total),
                       mean=round(sum(s*k for s,k in hist.items()) / n, 3) if n else None,
                       full_scores=hist[10], full_pct=pct(hist[10],n),
                       all_within_book_pairs=len(works)*28, scored_pairs=scored_pairs, tied_pairs=ties,
                       tie_pct=pct(ties,scored_pairs), strictly_ordered_pairs=scored_pairs-ties,
                       works_with_strict_order=books_with_order)
            rows.append(row | {f"score_{i}":hist[i] for i in range(1,11)})
    with (RESULT / "by_candidate_source.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
