"""Derive dimension-specific weak preferences without changing work splits."""

import argparse
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from .data import sha256
from .prepare_scores import LABEL_SOURCE, SPLITS, fingerprint, load_scores
from .score_prompts import PROMPTS

SOURCE = Path('data/processed/reward/deepseek_score_rm_followup_500_20261111')
OUTPUT = Path('data/processed/reward/deepseek_pair_rm_followup_500_20261117')


def build_pairs(rows, min_gap=2, cap=6):
    groups = defaultdict(list)
    for row in rows:
        groups[row['work_id']].append(row)
    result = []
    for work, candidates in sorted(groups.items()):
        for dim in PROMPTS:
            pairs = []
            for a, b in combinations(sorted(candidates, key=lambda r: r['candidate_id']), 2):
                if dim not in a['scores'] or dim not in b['scores']:
                    continue
                if a['context'] != b['context'] or a['group_id'] != b['group_id']:
                    raise ValueError('Inconsistent work context/group')
                gap = a['scores'][dim] - b['scores'][dim]
                if abs(gap) < min_gap or gap == 0:
                    continue
                chosen, rejected = (a, b) if gap > 0 else (b, a)
                pair_id = fingerprint([work, dim, chosen['candidate_id'], rejected['candidate_id']])
                pairs.append({'pair_id': pair_id, 'work_id': work, 'group_id': a['group_id'],
                              'dimension': dim, 'chosen_id': chosen['candidate_id'],
                              'rejected_id': rejected['candidate_id'], 'score_gap': abs(gap),
                              'chosen_score': chosen['scores'][dim],
                              'rejected_score': rejected['scores'][dim],
                              'label_source': 'deepseek_score_derived_preference',
                              'human_reviewed': False})
            pairs.sort(key=lambda p: fingerprint(['pair-sample-20261117', p['pair_id']]))
            result.extend(pairs[:cap] if cap else pairs)
    return result


def prepare(source, output):
    manifest = json.loads((source / 'manifest.json').read_text(encoding='utf-8'))
    if manifest['label_source'] != LABEL_SOURCE:
        raise ValueError('Expected model score labels')
    rows = {s: load_scores(source, s, manifest) for s in SPLITS}
    for a, b in combinations(SPLITS, 2):
        for key in ('work_id', 'group_id'):
            if {r[key] for r in rows[a]} & {r[key] for r in rows[b]}:
                raise ValueError('Work/group leakage')
    for split_rows in rows.values():
        keys = [(r['work_id'], r['candidate_id']) for r in split_rows]
        if len(keys) != len(set(keys)):
            raise ValueError('Duplicate candidates')
        for r in split_rows:
            if any(d not in PROMPTS or type(v) is not int or not 1 <= v <= 10
                   for d, v in r['scores'].items()):
                raise ValueError('Invalid dimension score')
    output.mkdir(parents=True, exist_ok=False)
    inventory = {'version': 'dimension-score-pairs-v1', 'source_manifest': manifest,
                 'label_source': 'deepseek_score_derived_preference', 'human_reviewed': False,
                 'training_min_gap': 2, 'max_pairs_per_work_dimension': 6,
                 'evaluation_min_gap': 1, 'evaluation_cap': None,
                 'validity_policy': 'Same as score regression: retain independently judgeable dimensions',
                 'purpose': 'Per-dimension ranking; not holistic platform preference',
                 'output_hashes': {}, 'splits': {}}
    for split in SPLITS:
        pairs = build_pairs(rows[split], 2 if split == 'train' else 1, 6 if split == 'train' else 0)
        if {p['dimension'] for p in pairs} != set(PROMPTS):
            raise ValueError('Every split must cover all dimensions')
        for filename, values in ((f'{split}.jsonl', pairs), (f'{split}.candidates.jsonl', rows[split])):
            path = output / filename
            path.write_text(''.join(json.dumps(r, ensure_ascii=False, sort_keys=True) + '\n' for r in values), encoding='utf-8')
            inventory['output_hashes'][filename] = sha256(path)
        inventory['splits'][split] = {
            'works': len({p['work_id'] for p in pairs}), 'pairs': len(pairs),
            'by_dimension': dict(Counter(p['dimension'] for p in pairs)),
            'by_gap': dict(Counter(p['score_gap'] for p in pairs)),
            'original_candidates': len(rows[split]),
        }
    (output / 'manifest.json').write_text(json.dumps(inventory, indent=2) + '\n', encoding='utf-8')
    return inventory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    print(json.dumps(prepare(args.source, args.output), indent=2))


if __name__ == '__main__':
    main()
