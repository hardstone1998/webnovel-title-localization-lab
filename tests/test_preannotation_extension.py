"""Batch extensions preserve provenance and never silently reuse changed inputs."""
import csv
import io
import json

import pytest
from scripts import preannotate_titles_deepseek as runner


@pytest.fixture
def original_batch(tmp_path, monkeypatch):
    source = tmp_path / 'source'
    source.mkdir()
    works = [{'work_id': f'work:{i}', 'qidian_title': f'原名{i}', 'webnovel_title': f'Title {i}',
              'context': {'source_title': f'原名{i}', 'synopsis': 'A scholar learns.'}}
             for i in range(3)]
    (source / 'works.jsonl').write_text('\n'.join(json.dumps(w) for w in works), encoding='utf-8')
    (source / 'excluded_frozen.json').write_text('[]', encoding='utf-8')
    with (source / 'candidates.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=['work_id', 'candidate_id', 'title', 'model'])
        writer.writeheader()
        for work in works:
            for i in range(2):
                writer.writerow({
                    'work_id': work['work_id'],
                    'candidate_id': str(i),
                    'title': f'Scholar {i}',
                    'model': 'synthetic',
                })
    monkeypatch.setattr(runner, 'SOURCE', source)
    old = tmp_path / 'old'
    monkeypatch.setattr(runner, 'OUT', old)
    tasks, manifest, _ = runner.prepare(1)
    task = tasks[0]
    rows = [{'candidate_id': c['candidate_id'], 'validity': 'valid', 'validity_evidence': 'scholar',
             'violations': [], 'dimensions': {d: {'score': 8, 'status': 'scored', 'rationale': 'reason',
                'evidence': 'scholar', 'confidence': 'high'} for d in runner.DIMS}}
            for c in task['input']['candidates']]
    runner.save(old / 'responses' / (task['work_id'].replace(':', '_') + '.json'),
                {'run_fingerprint': manifest['run_fingerprint'], 'input_sha256': task['input_sha256'],
                 'requested_model': runner.MODEL, 'response_model': runner.MODEL, 'response': {'annotations': rows}})
    return old, manifest


def test_extension_reuses_and_retains_annotation_ids(original_batch, tmp_path, monkeypatch):
    old, before = original_batch
    old_response = next((old / 'responses').glob('*.json')).read_bytes()
    expanded = tmp_path / 'expanded'
    monkeypatch.setattr(runner, 'OUT', expanded)
    tasks, manifest, _ = runner.prepare(2, old)
    assert len(tasks) == 2
    assert manifest['annotation_batch_id'] == before['run_fingerprint']
    assert manifest['run_fingerprint'] != before['run_fingerprint']
    files = list((expanded / 'responses').glob('*.json'))
    assert len(files) == 1
    response = json.loads(files[0].read_text(encoding='utf-8'))
    assert response['origin_run_fingerprint'] == before['run_fingerprint']
    assert response['run_fingerprint'] == manifest['run_fingerprint']
    assert next((old / 'responses').glob('*.json')).read_bytes() == old_response
    assert runner.prepare(2, old)[1] == manifest
    summary = runner.export(tasks, manifest)
    assert summary['completed_works'] == 1 and summary['pending_works'] == 1


def test_extension_refuses_source_changes(original_batch, tmp_path, monkeypatch):
    old, _ = original_batch
    with (runner.SOURCE / 'works.jsonl').open('a', encoding='utf-8') as handle:
        handle.write('\n')
    monkeypatch.setattr(runner, 'OUT', tmp_path / 'changed')
    with pytest.raises(ValueError, match='Reuse mismatch: source_hashes'):
        runner.prepare(2, old)


@pytest.mark.parametrize('response_model', ['deepseek-flash', 'unexpected-model'])
def test_format_retry_and_exact_model(original_batch, tmp_path, monkeypatch, response_model):
    old, manifest = original_batch
    task = json.loads((old / 'selection.private.json').read_text(encoding='utf-8'))[0]
    valid = json.loads(next((old / 'responses').glob('*.json')).read_text(encoding='utf-8'))['response']
    out = tmp_path / 'retry'
    monkeypatch.setattr(runner, 'OUT', out)
    monkeypatch.setattr(runner.time, 'sleep', lambda _: None)
    runner.save(out / 'invalid_responses' / (task['work_id'].replace(':', '_') + '_previous.json'), {})

    def respond(request, timeout):
        sent = json.loads(request.data)
        assert sent['model'] == 'deepseek-flash'
        assert sent['messages'][0]['role'] == 'system'
        assert all(code in sent['messages'][0]['content'] for code in runner.VALID_CODES)
        return io.BytesIO(json.dumps({'model': response_model, 'id': 'synthetic', 'usage': {},
            'choices': [{'finish_reason': 'stop', 'message': {'content': json.dumps(valid)}}]}).encode())

    monkeypatch.setattr(runner.urllib.request, 'urlopen', respond)
    result = runner.run_task(task, manifest, 'synthetic policy', 'synthetic-key')
    if response_model == 'deepseek-flash':
        assert result['status'] == 'completed'
        record = json.loads(next((out / 'responses').glob('*.json')).read_text(encoding='utf-8'))
        assert record['format_guidance'] and record['response_model'] == response_model
    else:
        assert result['status'] == 'failed'
        assert not list((out / 'responses').glob('*.json'))
