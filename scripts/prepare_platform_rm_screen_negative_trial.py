"""Add every nonvalid preliminary title as a weak negative, preserving old work splits."""
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

from prepare_platform_rm_weak_trial import norm

BASE = Path('data/processed/reward/platform_rm_pilot_20261022')
OLD = Path('data/processed/reward/platform_rm_weak_trial_20261023')
OUT = Path('data/processed/reward/platform_rm_screen_negative_20261023')


def read(path):
    return [json.loads(x) for x in path.read_text(encoding='utf-8-sig').splitlines() if x.strip()]


def write(path, rows):
    path.write_text(''.join(json.dumps(x, ensure_ascii=False)+'\n' for x in rows), encoding='utf-8')


def main():
    if OUT.exists():
        raise ValueError('Fresh output directory required')
    works = {w['work_id']: w for w in read(BASE/'works.jsonl')}
    candidates = read(BASE/'review_prep/candidates.jsonl')
    with (BASE/'validity_assist/results/model_validity_review.csv').open(encoding='utf-8-sig', newline='') as stream:
        gate = {(r['work_id'], r['candidate_title']): r for r in csv.DictReader(stream)}
    by_work = defaultdict(list)
    for c in candidates:
        by_work[c['work_id']].append(c)
    records = []
    old_work_split = {}
    for split in ['train', 'dev']:
        for data, meta in zip(read(OLD/f'{split}.jsonl'), read(OLD/f'{split}.metadata.jsonl')):
            records.append({'data': data, 'meta': {**meta, 'task': 'style_weak', 'sample_weight': 1.0,
                            'chosen_validity': 'valid', 'rejected_validity': 'valid', 'old_split': split}})
            old_work_split[meta['work_id']] = split
    coverage = []
    for wid, cs in sorted(by_work.items()):
        w = works[wid]
        valid = [c for c in cs if gate[(wid, c['title'])]['provisional_validity'] == 'valid']
        assert valid, wid
        official = next((c for c in valid if c['source_type'] == 'official'), None)
        negatives = [c for c in cs if gate[(wid, c['title'])]['provisional_validity'] != 'valid']
        for i, negative in enumerate(negatives):
            positive = official or valid[i % len(valid)]
            status = gate[(wid, negative['title'])]['provisional_validity']
            prompt = ('Suggest an English novel title suited to the naming style of the target platform.\n'
                      f"Target platform: {w['platform']}\nGenre: {w['genre_original']}\nSynopsis: {w['synopsis']}\nReturn only the title.")
            pid = hashlib.sha256(('screen-negative-v1|'+positive['candidate_id']+'|'+negative['candidate_id']).encode()).hexdigest()[:24]
            data = {side: [{'role': 'user', 'content': prompt}, {'role': 'assistant', 'content': c['title']}]
                    for side, c in [('chosen', positive), ('rejected', negative)]}
            meta = {'pair_id': pid, 'work_id': wid, 'platform': w['platform'],
                    'chosen_candidate_id': positive['candidate_id'], 'rejected_candidate_id': negative['candidate_id'],
                    'chosen_generator': positive['generator'] or 'official', 'rejected_generator': negative['generator'] or 'official',
                    'chosen_source': positive['source_type'], 'rejected_source': negative['source_type'],
                    'task': 'validity_weak', 'label_source': 'preliminary_valid_over_'+status,
                    'sample_weight': 0.25 if status == 'uncertain' else 1.0,
                    'chosen_validity': 'valid', 'rejected_validity': status,
                    'validity_source': 'two_model_provisional_not_human', 'human_reviewed': False, 'rubric_version': None}
            assert norm(positive['title']) != norm(negative['title'])
            records.append({'data': data, 'meta': meta})
            coverage.append({'candidate_id': negative['candidate_id'], 'work_id': wid, 'pair_id': pid,
                             'provisional_validity': status, 'source_type': negative['source_type']})
    assert len(coverage) == 415 and len({r['candidate_id'] for r in coverage}) == 415
    # Extend entity groups to all 120 works; retain all previous train/dev assignments.
    parent = {wid: wid for wid in works}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    ids = sorted(works)
    normalized = {wid: norm(works[wid]['synopsis']) for wid in ids}
    for i, a in enumerate(ids):
        for b in ids[i+1:]:
            if norm(works[a]['official_title']) == norm(works[b]['official_title']) or SequenceMatcher(None, normalized[a], normalized[b]).ratio() >= .9:
                parent[find(b)] = find(a)
    # Also isolate any exact candidate-title overlaps across works.
    title_owner = {}
    for record in records:
        wid = record['meta']['work_id']
        for side in ['chosen', 'rejected']:
            title = norm(record['data'][side][-1]['content'])
            if title in title_owner:
                parent[find(wid)] = find(title_owner[title])
            title_owner[title] = wid
    groups = defaultdict(list)
    for wid in ids:
        groups[find(wid)].append(wid)
    split_by_group = {}
    for group, members in groups.items():
        assigned = {old_work_split[w] for w in members if w in old_work_split}
        assert len(assigned) <= 1, ('New grouping bridges old train/dev', members)
        if assigned:
            split_by_group[group] = assigned.pop()
    pools = defaultdict(list)
    for group, members in groups.items():
        if group not in split_by_group:
            w = works[members[0]]
            pools[(w['platform'], w['genre_stratum'])].append(group)
    rng = random.Random(20261023)
    for key, pool in sorted(pools.items()):
        rng.shuffle(pool)
        ndev = max(1, round(len(pool)*.2)) if len(pool) > 1 else 0
        for i, group in enumerate(pool):
            split_by_group[group] = 'dev' if i < ndev else 'train'
    output = {'train': [], 'dev': []}
    for record in records:
        m = record['meta']; m['group_id'] = find(m['work_id']); m['split'] = split_by_group[m['group_id']]
        if 'old_split' in m:
            assert m['old_split'] == m['split']
        output[m['split']].append(record)
    for key in ['work_id', 'group_id', 'pair_id']:
        assert not {r['meta'][key] for r in output['train']} & {r['meta'][key] for r in output['dev']}
    titles = {s: {norm(r['data'][k][-1]['content']) for r in rs for k in ['chosen', 'rejected']} for s, rs in output.items()}
    assert not titles['train'] & titles['dev']
    OUT.mkdir(parents=True)
    for split, rs in output.items():
        write(OUT/f'{split}.jsonl', [r['data'] for r in rs])
        write(OUT/f'{split}.metadata.jsonl', [r['meta'] for r in rs])
    write(OUT/'negative_coverage.jsonl', coverage)
    summary = {'experiment': 'platform_rm_screen_negative_20261023', 'seed': 20261023,
               'label_rule': 'original style weak pairs plus preliminary valid > uncertain/invalid',
               'uncertain_weight': .25, 'invalid_weight': 1.0, 'rubric_version': None,
               'negative_candidates_covered': len(coverage), 'old_work_splits_preserved': True,
               'splits': {s: {'pairs': len(rs), 'works': len({r['meta']['work_id'] for r in rs}),
                         'platform_pairs': dict(Counter(r['meta']['platform'] for r in rs)),
                         'task_pairs': dict(Counter(r['meta']['task'] for r in rs)),
                         'rejected_validity': dict(Counter(r['meta']['rejected_validity'] for r in rs))} for s, rs in output.items()},
               'limitation': 'Preliminary nonvalid titles include false negatives; uncertainty is not factual invalidity. No human platform-style test.',
               'input_hashes': {p.as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in [BASE/'works.jsonl', BASE/'review_prep/candidates.jsonl', BASE/'validity_assist/results/model_validity_review.csv', OLD/'manifest.json']},
               'output_hashes': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in OUT.iterdir() if p.is_file()}}
    (OUT/'manifest.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
