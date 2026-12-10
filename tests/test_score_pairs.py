from copy import deepcopy

import pytest
from training.pair_score_metrics import calibrate, calibrated_mae, prediction_keys, ranking_metrics
from training.prepare_score_pairs import build_pairs
from training.score_prompts import PROMPTS


def candidates():
    return [{'work_id': 'w', 'group_id': 'g', 'candidate_id': str(i), 'context': {'x': 'y'},
             'scores': {d: score for d in PROMPTS}} for i, score in enumerate((8, 7, 5, 5))]


def test_pair_direction_threshold_and_ties():
    rows = candidates()
    pairs = build_pairs(rows, min_gap=2, cap=0)
    assert len(pairs) == 4 * len(PROMPTS)
    assert all(p['chosen_score'] - p['rejected_score'] == p['score_gap'] >= 2 for p in pairs)
    assert all(p['label_source'] == 'deepseek_score_derived_preference' and not p['human_reviewed'] for p in pairs)
    assert build_pairs(list(reversed(rows)), 2, 2) == build_pairs(rows, 2, 2)
    assert len(build_pairs(rows, 2, 2)) == 2 * len(PROMPTS)


def test_missing_scores_and_context():
    rows = candidates()
    del rows[0]['scores']['semantic_fidelity']
    assert not any(p['dimension'] == 'semantic_fidelity' and p['chosen_id'] == '0' for p in build_pairs(rows))
    bad = deepcopy(rows)
    bad[0]['context'] = {'different': True}
    with pytest.raises(ValueError, match='context'):
        build_pairs(bad)


def test_rank_metric_and_monotonic_calibration():
    rows = candidates()
    keys = prediction_keys(rows)
    scores = [rows[int(c)]['scores'][d] for _, c, d in keys]
    pairs = build_pairs(rows, 1, 0)
    assert ranking_metrics(scores, keys, pairs)['macro_accuracy'] == 1
    assert ranking_metrics([-v for v in scores], keys, pairs)['macro_accuracy'] == 0
    assert ranking_metrics([0]*len(keys), keys, pairs)['macro_accuracy'] == 0.5
    shifted = [v*3+20 for v in scores]
    fit = calibrate(shifted, keys, rows)
    assert calibrated_mae(shifted, keys, rows, fit)['macro_mae'] == pytest.approx(0)
    assert all(v[0] == 0 for v in calibrate([-v for v in scores], keys, rows).values())
