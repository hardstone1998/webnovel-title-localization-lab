"""Recover official synopsis sections from hash-verified cached book pages."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse
from bs4 import BeautifulSoup
try:
    from scripts.clean_catalog_reward_data import clean, key, write_jsonl
except ModuleNotFoundError:
    from clean_catalog_reward_data import clean, key, write_jsonl


def extract(page, source):
    soup = BeautifulSoup(page, 'html.parser')
    heading = 'Introduction' if source == 'tapread' else 'Synopsis'
    nodes = soup.find_all(string=lambda s: s and s.strip() == heading)
    values = []
    for node in nodes:
        if source == 'tapread':
            block = node.parent.find_next('div', class_='txt')
        else:
            if node.parent.name not in ('h2', 'h3', 'h4'):
                continue
            block = node.parent.find_next_sibling('div')
        if block:
            text = clean(block.get_text(' ', strip=True))
            if text:
                values.append(text)
    canonical = soup.find('link', rel='canonical')
    og = soup.find('meta', property='og:url')
    url = canonical.get('href', '') if canonical else og.get('content', '') if og else ''
    return list(dict.fromkeys(values)), url


def recover(row):
    path = Path(row['raw_path'])
    if not path.is_file():
        return None, 'missing_cache'
    content = path.read_bytes()
    sha = hashlib.sha256(content).hexdigest()
    if sha != row.get('raw_sha256'):
        return None, 'cache_hash_mismatch'
    values, canonical = extract(content.decode('utf-8-sig'), row['source'])
    if not canonical or urlparse(canonical).path.rstrip('/') != urlparse(row['source_url']).path.rstrip('/'):
        return None, 'canonical_mismatch_or_missing'
    if len(values) != 1:
        return None, 'missing_or_ambiguous_synopsis_section'
    full = values[0]
    old = clean(row['synopsis'])
    # Match 80 normalized characters: HTML paragraph spacing may differ.
    prefix = key(old.rstrip('.…'))[:80]
    if not prefix or not key(full).startswith(prefix):
        return None, 'synopsis_prefix_mismatch'
    if len(full) < 40 or '\ufffd' in full:
        return None, 'invalid_full_section'
    updated = dict(row)
    updated['synopsis'] = full
    updated['parser_version'] = 'official-body-synopsis-recovery-v1'
    updated['synopsis_recovery'] = {
        'method': 'official_cached_visible_synopsis_section', 'source_url': row['source_url'],
        'raw_sha256': sha, 'original_fetched_at': row.get('fetched_at'),
        'old_synopsis': row['synopsis'], 'old_length': len(old), 'new_length': len(full),
        'expanded': len(key(full)) > len(key(old.rstrip('.…'))),
        'ends_with_ellipsis': full.endswith(('...', '…')),
        'semantic_completeness_reviewed': False,
        'requires_candidate_regeneration_or_reassessment': True}
    return updated, 'recovered_full_section'


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output-dir', type=Path, required=True)
    a=p.parse_args()
    if a.output_dir.exists():
        p.error('output already exists')
    rows=[json.loads(x) for x in Path('artifacts/catalog_reward_clean_v1/cleaned_records.jsonl').read_text(encoding='utf-8').splitlines()]
    sources={}
    for f in Path('data/external/official_publisher_catalogs/complete').glob('*.jsonl'):
        for line in f.read_text(encoding='utf-8').splitlines():
            r=json.loads(line); sources[f"{r['source']}:{r['source_id']}"]=r
    targets=[r for r in rows if r['positive_title'] and 'suspected_truncation' in r['review_blockers']]
    recovered=[]; unresolved=[]
    for i,r in enumerate(targets):
        result,reason=recover(sources[r['work_id']])
        if result:
            recovered.append(result)
        else:
            unresolved.append({'work_id':r['work_id'],'source_url':r['source_url'],'reason':reason})
        if (i+1)%200==0:
            print(f'Checked {i+1}/{len(targets)}; recovered {len(recovered)}',flush=True)
    a.output_dir.mkdir(parents=True)
    write_jsonl(a.output_dir/'recovered_sources.jsonl',recovered)
    write_jsonl(a.output_dir/'unresolved.jsonl',unresolved)
    regen=a.output_dir/'regeneration_inputs';regen.mkdir()
    for source in sorted({r['source'] for r in recovered}):
        write_jsonl(regen/f'{source}.jsonl',[r for r in recovered if r['source']==source])
    report={'targets':len(targets),'recovered':len(recovered),'unresolved':len(unresolved),
            'platforms':dict(Counter(r['source'] for r in recovered)),
            'expanded':sum(r['synopsis_recovery']['expanded'] for r in recovered),
            'full_section_ends_with_ellipsis':sum(r['synopsis_recovery']['ends_with_ellipsis'] for r in recovered),
            'unresolved_reasons':dict(Counter(r['reason'] for r in unresolved)),
            'old_total_characters':sum(r['synopsis_recovery']['old_length'] for r in recovered),
            'new_total_characters':sum(len(r['synopsis']) for r in recovered),
            'training_data_updated':False,'candidates_regenerated':False}
    (a.output_dir/'manifest.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))

if __name__=='__main__': main()
