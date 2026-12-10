"""Package all catalog records, with explicit pending generation and review lanes."""
from __future__ import annotations
import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.clean_catalog_reward_data import clean, write_jsonl
from scripts.export_catalog_reward_pairs import source_digest

BASE = ROOT / 'artifacts'
RECOVERY = BASE / 'catalog_synopsis_recovery_v1'
FROZEN = ROOT / 'data/processed/novel_pairs/100/novel_pairs_100.jsonl'


def read(path):
    return [json.loads(x) for x in path.read_text(encoding='utf-8-sig').splitlines() if x.strip()]


def wid(r):
    return f"{r['source']}:{r['source_id']}"


def plan_records(original, cleaned, recovered):
    clean_index = {wid(r): r for r in cleaned}
    repairs = {wid(r): r for r in recovered}
    plan = []
    for r in original:
        identifier = wid(r)
        c = clean_index.get(identifier)
        updated = repairs.get(identifier)
        if r['status'] != 'success':
            lane = 'excluded_original'
        elif r['source'] == '17k':
            lane = 'unlabeled_candidate_review'
        elif updated:
            lane = ('synopsis_review' if updated['synopsis_recovery']['ends_with_ellipsis']
                    else 'pending_regeneration')
        elif c and not c['review_blockers']:
            lane = 'existing_weak_pairs'
        else:
            lane = 'unresolved'
        plan.append({'work_id': identifier, 'source': r['source'], 'source_id': r['source_id'],
                     'lane': lane, 'original_status': r['status'],
                     'source_url': r.get('source_url'),
                     'original_source_sha256': r['source_sha256'],
                     'recovered_source_sha256': source_digest(updated) if updated else None})
    if len({r['work_id'] for r in plan}) != len(plan):
        raise ValueError('Duplicate works in source collection')
    return plan


def validate_generated(plan, inputs, generated):
    expected = {r['work_id'] for r in plan if r['lane'] == 'pending_regeneration'}
    actual = {wid(r): r for r in generated}
    if len(actual) != len(generated) or set(actual) != expected:
        raise ValueError('Regeneration incomplete or unexpected/duplicate works')
    source_index = {wid(r): r for r in inputs}
    for identifier, r in actual.items():
        if r.get('status') != 'success' or len(r.get('candidates', [])) != 8:
            raise ValueError(f'Incomplete candidate set: {identifier}')
        if r['source_sha256'] != source_digest(source_index[identifier]):
            raise ValueError(f'Candidates came from stale/different context: {identifier}')
    return actual


def inventory(out):
    return {str(f.relative_to(out)): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in sorted(out.rglob('*')) if f.is_file() and f.name != 'manifest.json'}


def prepare(out):
    if out.exists():
        raise ValueError('Use a new output directory; package already exists')
    original = read(BASE / 'catalog_qwen3_20260919_remote/results.jsonl')
    cleaned = read(BASE / 'catalog_reward_clean_v1/cleaned_records.jsonl')
    recovered = read(RECOVERY / 'recovered_sources.jsonl')
    plan = plan_records(original, cleaned, recovered)
    out.mkdir(parents=True)
    for directory in ('sources', 'generation_inputs', 'review', 'baseline_training', 'provenance'):
        (out / directory).mkdir()
    write_jsonl(out / 'work_registry.jsonl', plan)
    write_jsonl(out / 'sources/original_generation.jsonl', original)
    write_jsonl(out / 'sources/recovered_official_sources.jsonl', recovered)
    pending = {r['work_id'] for r in plan if r['lane'] == 'pending_regeneration'}
    for source in ('tapread', 'wuxiaworld'):
        write_jsonl(out / f'generation_inputs/{source}.jsonl',
                    [r for r in recovered if wid(r) in pending and r['source'] == source])
    source_dir = ROOT / 'data/external/official_publisher_catalogs/complete'
    for f in source_dir.glob('*.jsonl'):
        shutil.copyfile(f, out / 'sources' / f.name)
    for filename in ('train.jsonl', 'dev.jsonl', 'manifest.json'):
        shutil.copyfile(BASE / 'catalog_reward_pairs_v1' / filename, out / 'baseline_training' / filename)
    for filename in ('17k_candidate_pair_review.csv', '17k_review_key.private.jsonl',
                     '17k_local_mapping_leads.jsonl', '17k_mapping_audit.jsonl',
                     'synopsis_manual_review.jsonl', 'excluded_records_unchanged.jsonl'):
        shutil.copyfile(RECOVERY / filename, out / 'review' / filename)
    manifest = {'version': 'catalog-rm-bundle-v2', 'status': 'awaiting_regeneration',
                'total_works': len(plan), 'lanes': dict(Counter(r['lane'] for r in plan)),
                'training_policy': 'official_anchor_chosen_generated_rejected_weak_labels',
                'current_train_pairs': 699, 'current_dev_pairs': 76,
                'pending_candidate_count': len(pending) * 8,
                'frozen_file_sha256': hashlib.sha256(FROZEN.read_bytes()).hexdigest(),
                'limitations': ['Not a fully generated training release until pending regeneration completes.',
                               'No independently verified human preference labels or frozen platform-preference test.',
                               '17K comparisons have no official positive or assigned winner.',
                               'Official English publication is not verified Chinese-English translation mapping.']}
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    return manifest


def finalize(out, generated_file):
    plan = read(out / 'work_registry.jsonl')
    inputs = [r for f in (out / 'generation_inputs').glob('*.jsonl') for r in read(f)]
    replacements = validate_generated(plan, inputs, read(generated_file))
    manifest = json.loads((out / 'manifest.json').read_text(encoding='utf-8'))
    if hashlib.sha256(FROZEN.read_bytes()).hexdigest() != manifest['frozen_file_sha256']:
        raise ValueError('Frozen exclusion set changed')
    destination = out / 'regenerated_release'
    if destination.exists():
        raise ValueError('Release already exists; refusing overwrite')
    destination.mkdir()
    original = read(out / 'sources/original_generation.jsonl')
    write_jsonl(destination / 'generation_results.jsonl', [replacements.get(wid(r), r) for r in original])
    merged_sources = destination / 'official_sources'; merged_sources.mkdir()
    updated_sources = {wid(r): r for r in inputs}
    for source in ('tapread', 'wuxiaworld', '17k'):
        write_jsonl(merged_sources / f'{source}.jsonl',
                    [updated_sources.get(wid(r), r) for r in read(out / f'sources/{source}.jsonl')])
    subprocess.run([sys.executable, str(ROOT / 'scripts/clean_catalog_reward_data.py'),
                    '--input', str(destination / 'generation_results.jsonl'),
                    '--output-dir', str(destination / 'cleaned')], cwd=ROOT, check=True)
    subprocess.run([sys.executable, str(ROOT / 'scripts/export_catalog_reward_pairs.py'),
                    '--input', str(destination / 'cleaned/cleaned_records.jsonl'),
                    '--source-dir', str(merged_sources), '--frozen-file', str(FROZEN),
                    '--output-dir', str(destination / 'training')], cwd=ROOT, check=True)
    manifest['status'] = 'regenerated_weak_training_release_with_review_lanes'
    manifest['pending_candidate_count'] = 0
    manifest['generated_results_sha256'] = hashlib.sha256(generated_file.read_bytes()).hexdigest()
    manifest['limitations'][0] = 'Review and excluded lanes are not training examples.'
    manifest['training_manifest'] = 'regenerated_release/training/manifest.json'
    stats=json.loads((destination / 'training/manifest.json').read_text(encoding='utf-8'))
    manifest['current_train_pairs']=stats['train']['pairs']
    manifest['current_dev_pairs']=stats['dev']['pairs']
    manifest['lanes']['regenerated_works']=manifest['lanes'].pop('pending_regeneration')
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    return manifest



def reuse_with_recovered_context(original, recovered, original_source):
    if original['source_sha256'] != source_digest(original_source):
        raise ValueError('Original generation provenance mismatch')
    if wid(original) != wid(recovered) or clean(original['positive_title']) != clean(recovered['title']):
        raise ValueError('Recovered source does not match original work/title')
    row = json.loads(json.dumps(original))
    row['generation_source_sha256'] = original['source_sha256']
    row['generation_context_sha256'] = source_digest(original['context'])
    row['generation_context'] = original['context']
    row['candidate_context_status'] = 'reused_from_shorter_context_not_regenerated_or_semantically_reviewed'
    row['source_sha256'] = source_digest(recovered)
    synopsis = clean(recovered['synopsis'])
    synopsis = re.sub(re.escape(clean(recovered['title'])), '[this novel]', synopsis, flags=re.I)
    row['context'] = {**original['context'], 'synopsis': synopsis, 'genre': clean(recovered.get('genre'))}
    row['quality_flags'] = [f for f in row.get('quality_flags', []) if f != 'possibly_truncated_synopsis']
    return row


def reuse_existing(out):
    manifest = json.loads((out / 'manifest.json').read_text(encoding='utf-8'))
    if hashlib.sha256(FROZEN.read_bytes()).hexdigest() != manifest['frozen_file_sha256']:
        raise ValueError('Frozen exclusion set changed')
    plan = read(out / 'work_registry.jsonl')
    pending = {r['work_id'] for r in plan if r['lane'] == 'pending_regeneration'}
    recovered = {wid(r): r for r in read(out / 'sources/recovered_official_sources.jsonl')}
    original_sources = {wid(r): r for source in ('tapread', 'wuxiaworld', '17k')
                        for r in read(out / f'sources/{source}.jsonl')}
    original = read(out / 'sources/original_generation.jsonl')
    merged = [reuse_with_recovered_context(r, recovered[wid(r)], original_sources[wid(r)])
              if wid(r) in pending else r for r in original]
    destination = out / 'training_release'
    if destination.exists():
        raise ValueError('Training release already exists; refusing overwrite')
    destination.mkdir()
    write_jsonl(destination / 'candidate_records_with_provenance.jsonl', merged)
    sources = destination / 'official_sources'; sources.mkdir()
    for source in ('tapread', 'wuxiaworld', '17k'):
        write_jsonl(sources / f'{source}.jsonl',
                    [recovered[wid(r)] if wid(r) in pending else r
                     for r in original_sources.values() if r['source'] == source])
    subprocess.run([sys.executable, str(ROOT / 'scripts/clean_catalog_reward_data.py'),
                    '--input', str(destination / 'candidate_records_with_provenance.jsonl'),
                    '--output-dir', str(destination / 'cleaned')], cwd=ROOT, check=True)
    subprocess.run([sys.executable, str(ROOT / 'scripts/export_catalog_reward_pairs.py'),
                    '--input', str(destination / 'cleaned/cleaned_records.jsonl'),
                    '--source-dir', str(sources), '--frozen-file', str(FROZEN),
                    '--output-dir', str(destination / 'training')], cwd=ROOT, check=True)
    stats = json.loads((destination / 'training/manifest.json').read_text(encoding='utf-8'))
    manifest.update(status='weak_training_release_with_review_lanes', pending_candidate_count=0,
                    candidates_regenerated=False,
                    candidate_policy='reuse_same_work_candidates_with_explicit_original_generation_context',
                    current_train_pairs=stats['train']['pairs'], current_dev_pairs=stats['dev']['pairs'],
                    training_manifest='training_release/training/manifest.json')
    manifest['lanes']['reused_candidates_updated_context'] = manifest['lanes'].pop('pending_regeneration')
    manifest['limitations'][0] = 'Repaired-context pairs reuse old candidates; faithfulness has not been semantically reassessed.'
    shutil.copyfile(out / 'work_registry.jsonl', out / 'provenance/original_work_registry.jsonl')
    for r in plan:
        if r['lane'] == 'pending_regeneration':
            r['lane'] = 'reused_candidates_updated_context'
    write_jsonl(out / 'work_registry.jsonl', plan)
    return manifest



def finish_package(out, manifest):
    if manifest['status'] != 'weak_training_release_with_review_lanes':
        return manifest
    training = out / 'training_release/training'
    pairs = read(training / 'all_pairs_reference_only.jsonl')
    full = {
        'train_all': [r for r in pairs if r['metadata']['split'] == 'train' and not r['metadata'].get('export_blocker')],
        'dev_all': [r for r in pairs if r['metadata']['split'] == 'dev']}
    for name, rows in full.items():
        write_jsonl(training / f'{name}.jsonl', rows)
    report_path = training / 'manifest.json'
    report = json.loads(report_path.read_text(encoding='utf-8'))
    report['full_candidate_splits'] = {name: {'pairs': len(rows), 'works': len({r['metadata']['work_id'] for r in rows})}
                                      for name, rows in full.items()}
    report['output_hashes'] = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in training.glob('*.jsonl')}
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    manifest['full_candidate_splits'] = report['full_candidate_splits']
    instructions = """Catalog RM v2: official published title vs same-work LLM title

Recommended files: training_release/training/train.jsonl and dev.jsonl.
All-candidate alternative: train_all.jsonl and dev_all.jsonl in the same folder.
Choose one variant. Do not concatenate variants; they contain overlapping pairs.
Use only prompt, chosen, rejected as model inputs. Keep metadata for auditing.
chosen = official English published title; rejected = same-work generated title.
All preferences are weak labels, not human-confirmed superiority.

Original candidates are reused. For 1,208 works the RM synopsis was repaired;
metadata retains generation_source_sha256, generation_context_sha256 and
candidate_context_status. Original generation contexts and prompts are retained
in sources/original_generation.jsonl and training_release/candidate_records_with_provenance.jsonl.
Reusing them is intentional, not a claim that candidates were regenerated.

Both variants use the same grouped train/dev partition. All matching title strings
across train/dev are removed from train. Dev is exploratory, not independent test.
Do not train on all_pairs_reference_only.jsonl: it includes dev and blocked pairs.
Do not mix baseline_training with this release: work assignments can differ.
Review/private key files must not be included in model inputs or shown to blind reviewers.
446 Chinese-only works have unlabeled comparisons; 92 synopsis cases need review;
41 original exclusions remain excluded. No label is inferred for these records.

The registry accounts for all 1,981 input works. Official-title provenance is verified
against local official crawl snapshots; bilingual translation mappings are not established.
"""
    (out / 'USAGE.txt').write_text(instructions, encoding='utf-8')
    return manifest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir',type=Path,required=True)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--generated-results',type=Path)
    mode.add_argument('--reuse-existing-candidates',action='store_true')
    a=p.parse_args()
    out=a.output_dir.resolve()
    manifest=(reuse_existing(out) if a.reuse_existing_candidates else
              finalize(out,a.generated_results) if a.generated_results else prepare(out))
    manifest=finish_package(out,manifest)
    manifest['output_sha256']=inventory(out)
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    if manifest['status'] == 'weak_training_release_with_review_lanes':
        shutil.make_archive(str(out), 'zip', root_dir=out.parent, base_dir=out.name)
    print(json.dumps({k:v for k,v in manifest.items() if k!='output_sha256'},indent=2))

if __name__=='__main__':main()
