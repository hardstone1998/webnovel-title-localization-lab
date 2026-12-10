"""Explore DeepSeek's eight title scores on train/dev. Run from the repository root.

Requires numpy, scipy, pandas, matplotlib, scikit-learn and factor-analyzer==0.5.1.
"""

import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from factor_analyzer import FactorAnalyzer
from matplotlib import pyplot as plt


ROOT = Path("data/processed/reward")
BATCHES = {
    "followup": "deepseek_score_rm_followup_500_20261111",
    "first": "deepseek_score_rm_v1",
}
DIMS = [
    "semantic_fidelity", "natural_english", "genre_tone_fit", "target_market_fit",
    "reader_appeal", "memorability_distinctiveness", "clarity_concision", "integrity_safety",
]
OUTPUT = Path("artifacts/deepseek_dimensions_20261120/results.json")


def read_batch(directory):
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["label_source"] == "deepseek_flash_model_preannotation"
    rows = []
    for split in ("train", "dev"):
        file = directory / f"{split}.jsonl"
        assert hashlib.sha256(file.read_bytes()).hexdigest() == manifest["output_hashes"][file.name]
        for line in file.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            rows.append({"work": row["work_id"], "candidate": row["candidate_id"], **row["scores"]})
    frame = pd.DataFrame(rows).set_index(["work", "candidate"])[DIMS].sort_index()
    assert frame.index.is_unique
    return frame


def ranked_blocks(frame):
    available = frame.dropna()
    counts = available.groupby(level="work").transform("size")
    available = available[counts >= 2]
    ranks = available.groupby(level="work").rank(pct=True)
    centered = ranks - ranks.groupby(level="work").transform("mean")
    return [group.to_numpy() for _, group in centered.groupby(level="work")]


def correlation(moment):
    scale = np.sqrt(np.diagonal(moment, axis1=-2, axis2=-1))
    return moment / (scale[..., :, None] * scale[..., None, :])


def null_eigenvalues(blocks, rng, repetitions=500):
    # Shuffle each dimension separately among the same book's complete candidates.
    by_size = [np.stack([b for b in blocks if len(b) == n]) for n in sorted({len(b) for b in blocks})]
    simulated = []
    for _ in range(repetitions):
        moment = np.zeros((len(DIMS), len(DIMS)))
        for stack in by_size:
            order = rng.random(stack.shape).argsort(axis=1)
            shuffled = np.take_along_axis(stack, order, axis=1).reshape(-1, len(DIMS))
            moment += shuffled.T @ shuffled
        simulated.append(np.linalg.eigvalsh(correlation(moment))[::-1])
    return np.quantile(simulated, 0.95, axis=0)


def fit_factors(corr, count):
    model = FactorAnalyzer(n_factors=count, method="minres", rotation="promax" if count > 1 else None,
                           is_corr_matrix=True)
    model.fit(corr)
    # Derive Phi from pattern and structure so it always matches the final column order.
    pattern = model.loadings_
    phi = np.linalg.lstsq(pattern, model.structure_, rcond=None)[0] if count > 1 else np.eye(1)
    fitted = pattern @ phi @ pattern.T
    residuals = (corr - fitted)[np.triu_indices(len(DIMS), 1)]
    return {"loadings": pattern, "phi": phi, "common_variance_fraction": fitted.trace() / len(DIMS),
            "rms_residual": np.sqrt(np.mean(residuals**2))}


def analyze(frame, seed):
    rng = np.random.default_rng(seed)
    blocks = ranked_blocks(frame)
    moments = np.stack([b.T @ b for b in blocks])
    corr = correlation(moments.sum(axis=0))
    eigen = np.linalg.eigvalsh(corr)[::-1]
    thresholds = null_eigenvalues(blocks, rng)
    bootstrap = [correlation(moments[rng.integers(len(blocks), size=len(blocks))].sum(axis=0))
                 for _ in range(2000)]
    ci = np.quantile(bootstrap, [0.025, 0.975], axis=0)
    pairs = []
    for i, j in combinations(range(len(DIMS)), 2):
        dims = [DIMS[i], DIMS[j]]
        pair_data = frame[dims].dropna()
        pair_blocks = ranked_blocks(pair_data)
        opposite = jointly_decisive = one_tie = compared = 0
        for _, group in pair_data.groupby(level="work"):
            a, b = np.triu_indices(len(group), k=1)
            diff = group.to_numpy()[a] - group.to_numpy()[b]
            product = diff[:, 0] * diff[:, 1]
            opposite += np.count_nonzero(product < 0)
            jointly_decisive += np.count_nonzero(product)
            one_tie += np.count_nonzero((diff[:, 0] == 0) != (diff[:, 1] == 0))
            compared += len(product)
        pairs.append({"dimensions": dims, "complete_within": corr[i, j], "ci": ci[:, i, j],
                      "pairwise_within": correlation(sum(b.T @ b for b in pair_blocks))[0, 1],
                      "pooled_spearman": pair_data.iloc[:, 0].corr(pair_data.iloc[:, 1], method="spearman"),
                      "available_candidates": len(pair_data), "opposite": opposite,
                      "jointly_decisive": jointly_decisive, "one_tie": one_tie, "all_comparisons": compared})
    return {"works": frame.index.get_level_values("work").nunique(), "candidates": len(frame),
            "missing": frame.isna().sum().to_dict(), "complete": len(frame.dropna()),
            "ranked_works": len(blocks), "ranked_candidates": sum(map(len, blocks)),
            "correlation": corr, "pairs": pairs, "eigenvalues": eigen, "null_p95": thresholds,
            "retained": int(np.cumprod(eigen > thresholds).sum()),
            "factors": {k: fit_factors(corr, k) for k in (1, 2, 3)}}


def plot_correlations(corr):
    order = [2, 3, 4, 5, 0, 7, 1, 6]
    labels = ["Genre / tone", "Market fit", "Reader appeal", "Memorability",
              "Fidelity", "Integrity", "Natural English", "Clarity"]
    values = corr[np.ix_(order, order)]
    fig, ax = plt.subplots(figsize=(8.6, 6.6), constrained_layout=True)
    ax.imshow(values, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(8), labels=labels, rotation=35, ha="right")
    ax.set_yticks(range(8), labels=labels)
    for i, j in np.ndindex(values.shape):
        ax.text(j, i, f"{values[i, j]:.2f}", ha="center", va="center",
                color="white" if values[i, j] > .60 else "#142434")
    ax.set_title("DeepSeek Flash  |  Within-book rank correlations\n"
                 "Follow-up batch, train and dev", loc="left", pad=16)
    fig.savefig(OUTPUT.with_name("within_work_correlations.png"), dpi=170)
    plt.close(fig)


def main():
    frames = {name: read_batch(ROOT / directory) for name, directory in BATCHES.items()}
    results = {name: analyze(frame, 20261120 + i) for i, (name, frame) in enumerate(frames.items())}
    results["dimensions"] = DIMS
    results["overlap_work_ids"] = len(set(frames["first"].index.get_level_values("work"))
                                      & set(frames["followup"].index.get_level_values("work")))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(results, indent=2, default=lambda value: value.tolist(),
                                 allow_nan=False) + "\n", encoding="utf-8")
    plot_correlations(results["followup"]["correlation"])


if __name__ == "__main__":
    main()
