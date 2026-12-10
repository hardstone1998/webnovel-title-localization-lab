"""Export explicitly authorized official-anchor weak preferences for RM pilots."""
from __future__ import annotations
import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

try:
    from scripts.clean_catalog_reward_data import clean, key, digest, write_jsonl
except ModuleNotFoundError:
    from clean_catalog_reward_data import clean, key, digest, write_jsonl

VERSION = 'official-anchor-rm-v1'
SEED = 'catalog-rm-pilot-v1'
HOSTS = {'tapread': 'tapread.com', 'wuxiaworld': 'wuxiaworld.com', '17k': '17k.com'}


def read_rows(path):
    return [json.loads(x) for x in path.read_text(encoding='utf-8-sig').splitlines() if x.strip()]


def source_digest(row):
    return hashlib.sha256(json.dumps(row, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def exclusion_keys(rows):
    titles = set()
    for r in rows:
        for field in ('en_title', 'zh_title'):
            if r.get(field):
                titles.add(key(r[field]))
        aliases = r.get('zh_title_candidates', [])
        if isinstance(aliases, str):
            aliases = aliases.split('|')
        titles.update(key(x) for x in aliases if isinstance(x, str) and key(x))
    return titles


def tokens(title):
    return set(re.findall(r'\w+', title.casefold()))


def diverse(candidates, limit, work_id):
    remaining = sorted(candidates, key=lambda c: digest(SEED + work_id + c['candidate_id']))
    chosen = []
    while remaining and len(chosen) < limit:
        def score(c):
            t = tokens(c['title'])
            overlap = max((len(t & tokens(x['title'])) / max(1, len(t | tokens(x['title']))) for x in chosen), default=0)
            return overlap, c.get('global_title_frequency', 1), digest(SEED + work_id + c['candidate_id'])
        winner = min(remaining, key=score)
        chosen.append(winner)
        remaining.remove(winner)
    return chosen


def group_and_split(rows, source_index):
    parent = {r['work_id']: r['work_id'] for r in rows}
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    def union(a, b):
        a, b = root(a), root(b)
        parent[max(a, b)] = min(a, b)
    groups = {}
    signatures = []
    for r in rows:
        wid = r['work_id']
        for field, value in [('existing_group', r['leakage_group']), ('title', key(r['positive_title']))]:
            token = (field, value)
            if token in groups:
                union(wid, groups[token])
            groups[token] = wid
        words = re.findall(r'\w+', clean(source_index[wid]['synopsis']).casefold())
        signatures.append((wid, {tuple(words[i:i+5]) for i in range(max(0, len(words)-4))}))
    near_edges = []
    for i, (a, sa) in enumerate(signatures):
        for b, sb in signatures[:i]:
            if sa and sb and len(sa & sb) / len(sa | sb) >= 0.8:
                union(a, b)
                near_edges.append({'left': a, 'right': b, 'reason': 'synopsis_5gram_jaccard_ge_0.8'})
    components = defaultdict(list)
    for r in rows:
        components[root(r['work_id'])].append(r)
    strata = defaultdict(list)
    for members in components.values():
        gid = digest('|'.join(sorted(r['work_id'] for r in members)))[:20]
        strata['|'.join(sorted({r['platform'] for r in members}))].append((gid, members))
    assignments = {}
    for components in strata.values():
        components.sort(key=lambda g: digest(SEED + g[0]))
        ndev = max(1, round(len(components) * 0.1)) if len(components) > 1 else 0
        for i, (gid, members) in enumerate(components):
            for r in members:
                assignments[r['work_id']] = (gid, 'dev' if i < ndev else 'train')
    return assignments, near_edges


def export(rows, source_index, frozen, limit=4):
    eligible, quarantine, rejected_candidates = [], [], []
    for row in rows:
        r = json.loads(json.dumps(row))
        wid = r['work_id']
        src = source_index.get(wid)
        reasons = list(r.get('review_blockers', []))
        if src is None or source_digest(src) != r.get('source_sha256'):
            raise ValueError(f'Source provenance mismatch: {wid}')
        host = (urlparse(src.get('source_url', '')).hostname or '').lower()
        expected = HOSTS.get(r['platform'], '')
        if not expected or not (host == expected or host.endswith('.' + expected)):
            reasons.append('unverified_official_domain')
        if not src.get('language', '').startswith('en') or not r.get('positive_title'):
            reasons.append('missing_english_anchor')
        elif clean(src['title']) != r['positive_title']:
            raise ValueError(f'Anchor differs from official source: {wid}')
        if key(src['title']) in frozen:
            reasons.append('frozen_title_overlap')
        synopsis = r.get('context', {}).get('synopsis', '')
        if len(synopsis) < 40 or '\ufffd' in synopsis:
            reasons.append('invalid_context')
        if reasons:
            quarantine.append({'work_id': wid, 'source_url': src['source_url'], 'reasons': sorted(set(reasons))})
            continue
        valid, seen = [], set()
        for c in r['candidates']:
            k = key(c['title'])
            reason = ('frozen_title_overlap' if k in frozen else
                      'same_as_anchor' if k == key(r['positive_title']) else
                      'empty_or_duplicate' if not k or k in seen else None)
            if reason:
                rejected_candidates.append({'work_id': wid, 'candidate_id': c['candidate_id'], 'reason': reason})
            else:
                seen.add(k)
                valid.append(c)
        r['candidates'] = valid
        if valid:
            eligible.append(r)
        else:
            quarantine.append({'work_id': wid, 'source_url': src['source_url'], 'reasons': ['no_valid_candidates']})
    assignments, edges = group_and_split(eligible, source_index)
    pairs = []
    for r in eligible:
        wid = r['work_id']
        gid, split = assignments[wid]
        src = source_index[wid]
        selected = {c['candidate_id'] for c in diverse(r['candidates'], limit, wid)}
        prompt = ('Evaluate the English novel title for story faithfulness, natural English, '
                  'genre fit, and suitability for the specified platform.\n'
                  f"Platform: {r['platform']}\nGenre: {r['context']['genre']}\n"
                  f"Synopsis: {r['context']['synopsis']}\nTitle:")
        for c in r['candidates']:
            pairs.append({'prompt': prompt, 'chosen': r['positive_title'], 'rejected': c['title'],
                          'metadata': {'pair_id': digest(VERSION + wid + c['candidate_id'])[:24],
                                       'work_id': wid, 'group_id': gid, 'split': split,
                                       'platform': r['platform'], 'label_source': 'official_anchor_weak',
                                       'label_rule': 'official_published_title_preferred_to_same_work_generated_title',
                                       'human_reviewed': False, 'translation_mapping_verified': False,
                                       'task': 'english_platform_title_preference',
                                       'official_url': src['source_url'], 'source_sha256': r['source_sha256'],
                                       'source_fetched_at': src.get('fetched_at'), 'raw_sha256': src.get('raw_sha256'),
                                       'candidate_id': c['candidate_id'], 'generator': r['model_id'],
                                       'generation_prompt_version': r['prompt_version'],
                                       'generation_created_at': r.get('created_at'),
                                       'generation_source_sha256': r.get('generation_source_sha256', r['source_sha256']),
                                       'generation_context_sha256': r.get('generation_context_sha256'),
                                       'candidate_context_status': r.get('candidate_context_status', 'original_context_normalized'),
                                       'rm_context_sha256': source_digest(r['context']),
                                       'selected': c['candidate_id'] in selected}})
    # Remove shared response strings from train, including anchor-vs-candidate overlap.
    dev_titles = {key(p[k]) for p in pairs if p['metadata']['split'] == 'dev' for k in ('chosen', 'rejected')}
    removed = []
    for p in pairs:
        if p['metadata']['split'] == 'train' and any(key(p[k]) in dev_titles for k in ('chosen', 'rejected')):
            p['metadata']['selected'] = False
            p['metadata']['export_blocker'] = 'response_title_overlap_with_dev'
            removed.append(p['metadata']['pair_id'])
    selected = [p for p in pairs if p['metadata']['selected']]
    return pairs, selected, quarantine, rejected_candidates, edges, removed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--source-dir', type=Path, required=True)
    p.add_argument('--frozen-file', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--per-work', type=int, default=4)
    a = p.parse_args()
    if a.per_work < 1:
        p.error('--per-work must be positive')
    if a.output_dir.exists():
        p.error('Use a new output directory; existing artifacts will not be overwritten')
    source_files = sorted(a.source_dir.glob('*.jsonl'))
    sources = [r for f in source_files for r in read_rows(f)]
    source_index = {f"{r['source']}:{r['source_id']}": r for r in sources}
    if len(source_index) != len(sources):
        raise ValueError('Duplicate official source IDs')
    all_pairs, selected, quarantine, rejected, edges, overlap = export(
        read_rows(a.input), source_index, exclusion_keys(read_rows(a.frozen_file)), a.per_work)
    train = [r for r in selected if r['metadata']['split'] == 'train']
    dev = [r for r in selected if r['metadata']['split'] == 'dev']
    assert not ({r['metadata']['group_id'] for r in train} & {r['metadata']['group_id'] for r in dev})
    assert not ({key(r[k]) for r in train for k in ('chosen','rejected')} & {key(r[k]) for r in dev for k in ('chosen','rejected')})
    a.output_dir.mkdir(parents=True)
    for name, values in [('train', train), ('dev', dev), ('all_pairs_reference_only', all_pairs),
                         ('quarantine', quarantine), ('filtered_candidates', rejected), ('near_duplicate_edges', edges),
                         ('train_all', [r for r in all_pairs if r['metadata']['split'] == 'train' and not r['metadata'].get('export_blocker')]),
                         ('dev_all', [r for r in all_pairs if r['metadata']['split'] == 'dev'])]:
        write_jsonl(a.output_dir / f'{name}.jsonl', values)
    def stats(values):
        return {'pairs': len(values), 'works': len({r['metadata']['work_id'] for r in values}),
                'platform_pairs': dict(Counter(r['metadata']['platform'] for r in values))}
    report = {'version': VERSION, 'created_at': datetime.now(timezone.utc).isoformat(),
              'label_policy': 'user_authorized_official_anchor_weak', 'seed': SEED,
              'split_policy': 'post_generation_exploratory_90_10_platform_group_split_no_frozen_test',
              'per_work_max': a.per_work, 'train': stats(train), 'dev': stats(dev),
              'all_pairs_reference_only': stats(all_pairs), 'quarantined_works': len(quarantine),
              'quarantine_reasons': dict(Counter(x for r in quarantine for x in r['reasons'])),
              'cross_split_response_pairs_blocked': len(overlap), 'near_duplicate_edges': len(edges),
              'input_hashes': {str(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in [a.input, a.frozen_file, *source_files]},
              'limitations': ['Official published title provenance verified against local official crawl snapshot; not re-fetched live.',
                             'Chinese-English translation mapping is not established by these catalog records.',
                             'No semantic review of context completeness or pair preference; labels are weak.',
                             'Known exact-title groups and 5-gram near duplicates grouped; undetected aliases or series may remain.',
                             'Single-generator bias and platform imbalance remain; dev measures weak-anchor agreement only.']}
    report['output_hashes'] = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(a.output_dir.glob('*.jsonl'))}
    (a.output_dir / 'manifest.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k not in ('input_hashes','output_hashes')}, indent=2))

if __name__ == '__main__':
    main()
