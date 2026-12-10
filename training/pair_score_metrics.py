"""Ranking metrics shared by score regression and derived-preference experiments."""

from collections import defaultdict
from statistics import mean

from .score_prompts import PROMPTS


def prediction_keys(rows):
    return [(r['work_id'], r['candidate_id'], d) for r in rows for d in PROMPTS if d in r['scores']]


def ranking_metrics(values, keys, pairs):
    if len(values) != len(keys) or len(keys) != len(set(keys)):
        raise ValueError('Prediction coverage mismatch')
    predictions = dict(zip(keys, values))
    grouped = defaultdict(list)
    gaps = defaultdict(list)
    for pair in pairs:
        work, dim = pair['work_id'], pair['dimension']
        delta = predictions[work, pair['chosen_id'], dim] - predictions[work, pair['rejected_id'], dim]
        correct = 1.0 if delta > 0 else 0.0 if delta < 0 else 0.5
        grouped[dim, work].append(correct)
        gaps['gap1' if pair['score_gap'] == 1 else 'gap2' if pair['score_gap'] == 2 else 'gap3plus'].append(correct)
    dimensions = {d: mean(mean(v) for (dim, _), v in grouped.items() if dim == d) for d in PROMPTS}
    return {'macro_accuracy': mean(dimensions.values()),
            **{d + '_accuracy': v for d, v in dimensions.items()},
            **{g + '_accuracy': mean(v) for g, v in gaps.items()}, 'pairs': len(pairs)}


def calibrate(values, keys, rows):
    """Fit a monotonic affine score map on dev only, separately per dimension."""
    gold = {(r['work_id'], r['candidate_id'], d): v for r in rows for d, v in r['scores'].items()}
    result = {}
    for dim in PROMPTS:
        xy = [(float(v), gold[k]) for k, v in zip(keys, values) if k[2] == dim]
        mx, my = mean(x for x, _ in xy), mean(y for _, y in xy)
        variance = sum((x-mx)**2 for x, _ in xy)
        slope = max(0, sum((x-mx)*(y-my) for x, y in xy) / variance) if variance else 0
        result[dim] = [slope, my - slope * mx]
    return result


def calibrated_mae(values, keys, rows, calibration):
    gold = {(r['work_id'], r['candidate_id'], d): v for r in rows for d, v in r['scores'].items()}
    errors = defaultdict(list)
    for key, value in zip(keys, values):
        slope, intercept = calibration[key[2]]
        score = max(1, min(10, slope * float(value) + intercept))
        errors[key[2]].append(abs(score - gold[key]))
    return {'macro_mae': mean(mean(v) for v in errors.values()),
            'dimensions': {k: mean(v) for k, v in errors.items()}}
