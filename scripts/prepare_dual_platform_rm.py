"""Prepare unlabeled, source-blind dual-platform RM inputs; never invent preferences."""
import argparse
import hashlib
import itertools
import json
import random
from collections import Counter
from pathlib import Path


def read(path):
    return [json.loads(s) for s in path.read_text(encoding='utf-8-sig').splitlines() if s.strip()]


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')


def prompt(work):
    return ('Suggest an English novel title suited to the naming style of the target platform.\n'
            f"Target platform: {work['platform']}\nGenre: {work['genre_original']}\n"
            f"Synopsis: {work['synopsis']}\nReturn only the title.")


def prepare(source, output):
    if output.exists():
        raise ValueError('Use a new output directory to preserve annotation versions')
    works = read(source / 'works.jsonl')
    candidates = read(source / 'review_prep/candidates.jsonl')
    by_work = {w['work_id']: w for w in works}
    assert len(by_work) == len(works)
    assert len({c['candidate_id'] for c in candidates}) == len(candidates)
    scoring, validity, private, pairs = [], [], [], []
    rng = random.Random(20261022)
    for c in candidates:
        w = by_work[c['work_id']]
        assert c['platform'] == w['platform'] and w['platform'] in ('webnovel', 'tapread')
        scoring.append({'sample_id': c['candidate_id'], 'messages': [
            {'role': 'user', 'content': prompt(w)},
            {'role': 'assistant', 'content': c['title']}]})
        validity.append({'candidate_id': c['candidate_id'], 'work_id': w['work_id'],
                         'platform': w['platform'], 'synopsis': w['synopsis'],
                         'title': c['title'], 'validity': None, 'evidence': None,
                         'reviewer': None, 'rubric_version': None, 'status': 'pending'})
        private.append(c)
    for w in works:
        cs = [c for c in candidates if c['work_id'] == w['work_id']]
        rng.shuffle(cs)
        for a, b in itertools.combinations(cs, 2):
            if a['title'].strip().casefold() == b['title'].strip().casefold():
                continue
            pid = hashlib.sha256((a['candidate_id'] + '|' + b['candidate_id']).encode()).hexdigest()[:24]
            pairs.append({'pair_id': pid, 'work_id': w['work_id'], 'platform': w['platform'],
                          'candidate_a': a['candidate_id'], 'candidate_b': b['candidate_id'],
                          'title_a': a['title'], 'title_b': b['title'],
                          'validity_a': None, 'validity_b': None, 'preference': None,
                          'reason': None, 'reviewer': None, 'rubric_version': None,
                          'group_id': None, 'split': None, 'status': 'pending'})
    rng.shuffle(scoring)
    rng.shuffle(validity)
    rng.shuffle(pairs)
    write(output / 'scoring_inputs.jsonl', scoring)
    write(output / 'annotation/validity.jsonl', validity)
    write(output / 'annotation/pair_pool.jsonl', pairs)
    write(output / 'audit/candidate_sources.private.jsonl', private)
    write(output / 'audit/works.jsonl', works)
    contract = {'task': 'conditional_platform_title_style_reward',
                'platforms': ['webnovel', 'tapread'], 'rubric_version': None,
                'status': 'pending_rubric_and_labels',
                'training_format': {'chosen': [{'role': 'user', 'content': '<identical context>'},
                                              {'role': 'assistant', 'content': '<preferred title>'}],
                                    'rejected': [{'role': 'user', 'content': '<identical context>'},
                                                 {'role': 'assistant', 'content': '<other valid title>'}]},
                'release_requirements': ['rubric_version is set', 'both candidates human-confirmed valid',
                                         'preference is A or B; exclude tie/both_bad/insufficient_context',
                                         'reviewer and evidence recorded',
                                         'entity/series group_id and split reviewed; no cross-split group overlap',
                                         'metadata stored separately from trainer inputs'],
                'training_pairs': 0}
    (output / 'format_contract.json').write_text(json.dumps(contract, ensure_ascii=False, indent=2), encoding='utf-8')
    manifest = {'works': len(works), 'candidates': len(candidates), 'potential_pairs': len(pairs),
                'platform_works': dict(Counter(w['platform'] for w in works)),
                'platform_candidates': dict(Counter(c['platform'] for c in candidates)),
                'training_pairs': 0, 'rubric_version': None,
                'files': {p.relative_to(output).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in output.rglob('*') if p.is_file()},
                'source_hashes': {p.as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in (source/'works.jsonl', source/'review_prep/candidates.jsonl')}}
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('data/processed/reward/platform_rm_pilot_20261022'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    prepare(args.source, args.output)
