import importlib.util
import json
from pathlib import Path


def test_unlabeled_source_blind_export(tmp_path):
    path = Path(__file__).resolve().parents[1] / 'scripts/prepare_dual_platform_rm.py'
    spec = importlib.util.spec_from_file_location('dual_platform_rm', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    source = tmp_path/'source'
    (source/'review_prep').mkdir(parents=True)
    works = [{'work_id': p+':1', 'platform': p, 'genre_original': 'Fantasy',
              'synopsis': 'A student discovers a hidden city.'} for p in ('webnovel','tapread')]
    candidates = [{'candidate_id': str(i)+w['platform'], 'work_id': w['work_id'],
                   'platform': w['platform'], 'title': title, 'source_type': 'official' if i==0 else 'model',
                   'generator': 'hidden-model'} for w in works
                  for i,title in enumerate(['The City', 'Hidden Gates', 'The City'])]
    module.write(source/'works.jsonl',works)
    module.write(source/'review_prep/candidates.jsonl',candidates)
    output = tmp_path/'out'
    module.prepare(source,output)
    scores = module.read(output/'scoring_inputs.jsonl')
    pairs = module.read(output/'annotation/pair_pool.jsonl')
    assert len(scores)==6 and len(pairs)==4
    assert all(p['preference'] is None and p['split'] is None for p in pairs)
    assert all(set(s)=={'sample_id','messages'} for s in scores)
    assert all('hidden-model' not in json.dumps(s) for s in scores)
    assert all([m['role'] for m in s['messages']]==['user','assistant'] for s in scores)
    assert json.loads((output/'manifest.json').read_text())['training_pairs']==0
