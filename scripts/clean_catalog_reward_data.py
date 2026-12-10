"""Normalize catalog candidates and prepare blinded review; never invent preferences."""
from __future__ import annotations
import argparse
import csv
import hashlib
import html
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

VERSION = 'catalog-review-v1'

def clean(value):
    text = str(value or '')
    for _ in range(3):
        decoded = html.unescape(text)
        if decoded == text:
            break
        text = decoded
    text = re.sub(r'<(?:br\s*/?|/p|/div)>', ' ', text, flags=re.I)
    text = re.sub(r'</?[A-Za-z][^>]*>', '', text)
    return ' '.join(unicodedata.normalize('NFKC', text).split())

def key(value):
    return re.sub(r'[\W_]+', '', clean(value).casefold())

def digest(value):
    return hashlib.sha256(value.encode('utf-8')).hexdigest()

def build(rows):
    normalized, excluded = [], []
    for original in rows:
        if original.get('status') != 'success':
            excluded.append({k: original.get(k) for k in ('source', 'source_id', 'status')})
            continue
        row = json.loads(json.dumps(original))
        row.pop('prompts', None)
        row['work_id'] = f"{row['source']}:{row['source_id']}"
        row['platform'] = row['source']
        row['dataset_role'] = 'development_collection'
        row['positive_title'] = clean(row.get('positive_title')) or None
        row['published_title'] = clean(row.get('published_title'))
        context = row['context']
        context['synopsis'] = clean(context.get('synopsis'))
        context['genre'] = clean(context.get('genre'))
        # Decode first, then redact again: HTML entities can hide title self-references.
        if row['positive_title']:
            context['synopsis'] = re.sub(re.escape(row['positive_title']), '[this novel]', context['synopsis'], flags=re.I)
        reasons = []
        if 'possibly_truncated_synopsis' in row.get('quality_flags', []):
            reasons.append('suspected_truncation')
        if context['synopsis'].endswith(('...', '…')):
            reasons.append('suspected_truncation')
        if len(context['synopsis']) < 40:
            reasons.append('insufficient_context')
        if '\ufffd' in context['synopsis']:
            reasons.append('replacement_character')
        if not row['positive_title']:
            reasons.append('missing_english_anchor')
        seen, candidates, removed = set(), [], []
        for c in row['candidates']:
            c['title'] = clean(c['title'])
            k = key(c['title'])
            reason = ('empty_title' if not k else
                      'same_as_anchor' if row['positive_title'] and k == key(row['positive_title']) else
                      'duplicate_within_work' if k in seen else None)
            if reason:
                removed.append({'candidate_id': c['candidate_id'], 'reason': reason})
                continue
            seen.add(k)
            c['label'] = 'unreviewed_candidate'
            candidates.append(c)
        row['candidates'] = candidates
        row['removed_candidates'] = removed
        row['review_blockers'] = sorted(set(reasons))
        row['review_status'] = 'repair_required' if reasons else 'eligible_for_context_review'
        normalized.append(row)
    ids = [r['work_id'] for r in normalized]
    if len(ids) != len(set(ids)):
        raise ValueError('duplicate work IDs; reconcile input records first')
    # Conservative connected components: shared normalized synopsis or title.
    # Title collisions are grouping hints, never grounds for deleting a work.
    parent = {i: i for i in ids}
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    indexes = {}
    edges = []
    for r in normalized:
        for kind, value in [('synopsis', r['context']['synopsis']), ('published_title', r['published_title'])]:
            k = key(value)
            if not k:
                continue
            token = (kind, k)
            if token in indexes:
                other = indexes[token]
                parent[root(r['work_id'])] = root(other)
                edges.append({'left': other, 'right': r['work_id'], 'reason': kind})
            else:
                indexes[token] = r['work_id']
    groups = defaultdict(list)
    for i in ids:
        groups[root(i)].append(i)
    group_id = {i: digest('|'.join(sorted(members)))[:20] for members in groups.values() for i in members}
    frequency = Counter(key(c['title']) for r in normalized for c in r['candidates'])
    review, private = [], []
    for r in normalized:
        r['leakage_group'] = group_id[r['work_id']]
        for c in r['candidates']:
            c['global_title_frequency'] = frequency[key(c['title'])]
        if r['review_blockers']:
            continue
        for c in r['candidates']:
            pair_id = digest(VERSION + r['work_id'] + c['candidate_id'])[:24]
            anchor_a = int(digest(pair_id)[0], 16) % 2 == 0
            anchor, candidate = r['positive_title'], c['title']
            review.append({'pair_id': pair_id, 'platform': r['platform'],
                           'genre': r['context']['genre'], 'synopsis': r['context']['synopsis'],
                           'option_a': anchor if anchor_a else candidate,
                           'option_b': candidate if anchor_a else anchor,
                           'context_sufficient': '', 'a_faithful': '', 'b_faithful': '',
                           'preference': '', 'confidence': '', 'reviewer_id': '',
                           'reviewed_at': '', 'notes': ''})
            private.append({'pair_id': pair_id, 'work_id': r['work_id'],
                            'leakage_group': r['leakage_group'], 'candidate_id': c['candidate_id'],
                            'anchor_option': 'A' if anchor_a else 'B'})
    return normalized, excluded, edges, review, private

def write_jsonl(path, rows):
    path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    a = p.parse_args()
    # Refuse overwrites so rerunning cannot erase completed annotations.
    a.output_dir.mkdir(parents=True, exist_ok=False)
    rows = [json.loads(x) for x in a.input.read_text(encoding='utf-8-sig').splitlines() if x.strip()]
    cleaned, excluded, edges, review, private = build(rows)
    write_jsonl(a.output_dir / 'cleaned_records.jsonl', cleaned)
    write_jsonl(a.output_dir / 'excluded_records.jsonl', excluded)
    write_jsonl(a.output_dir / 'grouping_edges.jsonl', edges)
    write_jsonl(a.output_dir / 'review_key.private.jsonl', private)
    repair = [{'work_id': r['work_id'], 'source_url': r.get('source_url'),
               'reasons': r['review_blockers'], 'old_source_sha256': r['source_sha256'],
               'requires_candidate_reassessment_after_context_update': True}
              for r in cleaned if r['review_blockers']]
    write_jsonl(a.output_dir / 'repair_queue.jsonl', repair)
    if review:
        with (a.output_dir / 'blind_review.csv').open('w', encoding='utf-8-sig', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(review[0]))
            w.writeheader()
            w.writerows(review)
    report = {'version': VERSION, 'input_sha256': hashlib.sha256(a.input.read_bytes()).hexdigest(),
              'input_records': len(rows), 'cleaned_records': len(cleaned),
              'excluded_records': len(excluded), 'repair_records': len(repair),
              'review_eligible_works': sum(not r['review_blockers'] for r in cleaned),
              'blind_review_pairs': len(review), 'training_pairs_exported': 0,
              'blockers': dict(Counter(b for r in cleaned for b in r['review_blockers'])),
              'removed_candidates': sum(len(r['removed_candidates']) for r in cleaned),
              'grouping_edges': len(edges), 'platforms': dict(Counter(r['platform'] for r in cleaned)),
              'limitations': ['Eligibility is not semantic approval.',
                             'No frozen test split: this collection has already influenced development.',
                             'Exact grouping only; aliases, series and near duplicates need further review.',
                             'Single-generator and title-length bias remain; no training labels invented.']}
    (a.output_dir / 'audit.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=True, indent=2))

if __name__ == '__main__':
    main()
