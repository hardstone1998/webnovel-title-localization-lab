"""Verify manual labels survive reloads and remain isolated from model references."""
import csv
import hashlib
import io
import json

import pytest
from app.annotation import DIMS, RUBRIC, create_annotation_app
from fastapi.testclient import TestClient


@pytest.fixture
def workbench(tmp_path):
    batch = tmp_path / 'batch'
    batch.mkdir()
    context = {'source_title': '合成作品', 'synopsis': 'A scholar receives a system.', 'genre': '学术系统'}
    tasks = [{'work_id': 'synthetic:1', 'input': {'context': context, 'target_platform': 'webnovel',
              'candidates': [{'candidate_id': 't001', 'title': 'A Scholar'},
                             {'candidate_id': 't002', 'title': '=2+2'}]}}]
    rows = [{'annotation_id': 'annotation-' + str(i), 'work_id': 'synthetic:1',
             'candidate_id': 't00' + str(i), 'model': 'deepseek-flash', 'validity': 'valid',
             'validity_evidence': 'model-only-evidence',
             'dimensions': {d: {'score': 9, 'status': 'scored', 'rationale': 'model-only-rationale',
                                'evidence': 'model-only-evidence', 'confidence': 'high'} for d in DIMS}}
            for i in (1, 2)]
    manifest = {'run_fingerprint': 'synthetic-batch', 'works': 1, 'unique_candidate_titles': 2,
                'rubric_sha256': hashlib.sha256(RUBRIC.read_bytes()).hexdigest()}
    (batch / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    (batch / 'selection.private.json').write_text(json.dumps(tasks), encoding='utf-8')
    (batch / 'annotations.model.jsonl').write_text('\n'.join(json.dumps(x) for x in rows), encoding='utf-8')
    db = tmp_path / 'labels.sqlite'
    return lambda: TestClient(create_annotation_app(batch, db))


def payload(**overrides):
    return {'reviewer': '评审A', 'revision': 0, 'dimensions': {}, **overrides}


def complete_dimensions():
    return {d: {'score': 8, 'status': 'scored', 'rationale': '人工理由', 'evidence': '简介依据',
                'confidence': 'medium'} for d in DIMS}


def test_blind_dataset_and_rubric(workbench):
    client = workbench()
    assert client.get('/').status_code == 200
    assert client.get('/static/app.js').status_code == 200
    response = client.get('/api/dataset')
    assert response.status_code == 200
    data = response.json()
    assert data['total_titles'] == 2 and data['total_dimensions'] == 16
    assert len(data['dimensions']) == 8
    assert all(set(d['anchors']) == {str(i) for i in range(1, 11)} for d in data['dimensions'])
    assert 'model-only' not in response.text
    assert 'generator' not in response.text
    assert 'official_title' not in response.text


def test_draft_persistence_reviewer_isolation_and_conflict(workbench):
    client = workbench()
    saved = client.post('/api/reviews/annotation-1', json=payload(dimensions={
        DIMS[0]: {'score': 7, 'status': 'scored'}}))
    assert saved.status_code == 200 and saved.json()['revision'] == 1
    loaded = workbench().get('/api/reviews', params={'reviewer': '评审A'}).json()
    assert loaded['reviews']['annotation-1']['dimensions'][DIMS[0]]['score'] == 7
    assert workbench().get('/api/reviews', params={'reviewer': '评审B'}).json()['reviews'] == {}
    assert client.post('/api/reviews/annotation-1', json=payload()).status_code == 409
    assert client.post('/api/reviews/annotation-1', json=payload(revision=1, notes='修订')).json()['revision'] == 2


def test_extended_batch_preserves_human_reviews_and_exposures(workbench, tmp_path):
    client = workbench()
    client.post('/api/model/annotation-1', json={'reviewer': '评审A'})
    saved = client.post('/api/reviews/annotation-1', json=payload(
        status='submitted', validity='valid', validity_evidence='人工确认',
        dimensions=complete_dimensions())).json()
    path = tmp_path / 'batch' / 'manifest.json'
    manifest = json.loads(path.read_text(encoding='utf-8'))
    manifest.update(run_fingerprint='extended-batch', annotation_batch_id='synthetic-batch')
    path.write_text(json.dumps(manifest), encoding='utf-8')
    extended = workbench()
    assert extended.get('/api/dataset').json()['batch_id'] == 'synthetic-batch'
    restored = extended.get('/api/reviews', params={'reviewer': '评审A'}).json()
    assert restored['reviews']['annotation-1']['dimensions'] == saved['dimensions']
    assert restored['reviews']['annotation-1']['status'] == 'submitted'
    assert restored['reviews']['annotation-1']['revision'] == saved['revision']
    assert restored['exposed_ids'] == ['annotation-1']
    assert extended.post('/api/reviews/annotation-1', json=payload()).status_code == 409


@pytest.mark.parametrize('score', [0, 11, 7.5, '8', True])
def test_invalid_score_is_rejected(workbench, score):
    response = workbench().post('/api/reviews/annotation-1', json=payload(dimensions={
        DIMS[0]: {'score': score, 'status': 'scored'}}))
    assert response.status_code == 422


def test_unjudgeable_is_null_and_submission_requires_evidence(workbench):
    client = workbench()
    dims = complete_dimensions()
    dims[DIMS[0]] = {'score': None, 'status': 'unjudgeable', 'rationale': '缺少机制说明',
                     'evidence': '简介没有确认循环', 'confidence': 'low'}
    incomplete = client.post('/api/reviews/annotation-1', json=payload(status='submitted', dimensions=dims))
    assert incomplete.status_code == 422
    saved = client.post('/api/reviews/annotation-1', json=payload(status='submitted', validity='uncertain',
                       validity_evidence='循环机制无法核实', dimensions=dims))
    assert saved.status_code == 200
    assert saved.json()['dimensions'][DIMS[0]]['score'] is None
    assert client.post('/api/reviews/annotation-2', json=payload(dimensions={'unknown': {}})).status_code == 422
    assert client.post('/api/reviews/not-a-candidate', json=payload()).status_code == 404


def test_reference_exposure_and_export_do_not_copy_model_labels(workbench):
    client = workbench()
    revealed = client.post('/api/model/annotation-1', json={'reviewer': '评审A'})
    assert revealed.status_code == 200
    assert revealed.json()['dimensions'][DIMS[0]]['score'] == 9
    assert client.get('/api/reviews', params={'reviewer': '评审A'}).json()['exposed_ids'] == ['annotation-1']
    assert client.get('/api/reviews', params={'reviewer': '评审B'}).json()['exposed_ids'] == []
    exported = client.get('/api/export', params={'reviewer': '评审A', 'format': 'jsonl'})
    rows = [json.loads(line) for line in exported.text.splitlines()]
    assert len(rows) == 2 and rows[0]['model_exposed'] is True
    assert all(row['training_ready'] is False and row['human_adjudicated'] is False for row in rows)
    assert all(dim['score'] is None for row in rows for dim in row['dimensions'].values())
    assert 'model-only' not in exported.text
    csv_response = client.get('/api/export', params={'reviewer': '评审A', 'format': 'csv'})
    flat = list(csv.DictReader(io.StringIO(csv_response.text.lstrip('\ufeff'))))
    assert len(flat) == 16
    assert flat[8]['title'].startswith("'=")


def test_submitted_human_labels_export_as_human_without_training_release(workbench):
    client = workbench()
    assert client.post('/api/reviews/annotation-1', json=payload(status='submitted', validity='valid',
           validity_evidence='学者身份有据', dimensions=complete_dimensions())).status_code == 200
    rows = [json.loads(x) for x in client.get('/api/export', params={
        'reviewer': '评审A', 'format': 'jsonl'}).text.splitlines()]
    assert rows[0]['human_reviewed'] is True
    assert rows[0]['dimensions'][DIMS[0]]['score'] == 8
    assert rows[0]['training_ready'] is False
    assert rows[1]['status'] == 'pending'


def test_prefill_does_not_count_as_human_confirmation(workbench):
    client = workbench()
    seeded = client.post('/api/prefill', json={'reviewer': '评审A'}).json()
    assert seeded['defaults']['annotation-1']['dimensions'][DIMS[0]]['score'] == 9
    assert seeded['defaults']['annotation-1']['status'] == 'preannotated'
    assert len(seeded['exposed_ids']) == 2
    assert client.get('/api/reviews', params={'reviewer': '评审A'}).json()['reviews'] == {}
    rows = [json.loads(x) for x in client.get('/api/export', params={
        'reviewer': '评审A', 'format': 'jsonl'}).text.splitlines()]
    assert all(r['label_source'] == 'model_preannotation' and not r['human_reviewed'] for r in rows)
    assert rows[0]['dimension_origins'][DIMS[0]] == 'model_preannotation'
    flat = list(csv.DictReader(io.StringIO(client.get('/api/export', params={
        'reviewer': '评审A', 'format': 'csv'}).text.lstrip('\ufeff'))))
    assert flat[0]['effective_score'] == '9' and flat[0]['human_score'] == ''


def test_prefill_preserves_old_edits_and_new_explicit_clears(workbench):
    client = workbench()
    assert client.post('/api/reviews/annotation-1', json=payload(dimensions={
        DIMS[0]: {'score': 6, 'status': 'scored'}})).status_code == 200
    seed = client.post('/api/prefill', json={'reviewer': '评审A'}).json()['defaults']['annotation-1']
    assert seed['revision'] == 1
    assert seed['dimensions'][DIMS[0]]['score'] == 6
    assert seed['dimensions'][DIMS[1]]['score'] == 9
    dims = seed['dimensions']
    dims[DIMS[1]] = {'score': None, 'status': 'pending', 'rationale': '', 'evidence': '', 'confidence': None}
    saved = client.post('/api/reviews/annotation-1', json=payload(revision=1,
        prefill_version='deepseek-flash-v1', dimensions=dims))
    assert saved.status_code == 200
    again = workbench().post('/api/prefill', json={'reviewer': '评审A'}).json()['defaults']['annotation-1']
    assert again['dimensions'][DIMS[0]]['score'] == 6
    assert again['dimensions'][DIMS[1]]['status'] == 'pending'


def test_unchanged_prefill_can_be_confirmed_and_edited_value_is_traceable(workbench):
    client = workbench()
    seed = client.post('/api/prefill', json={'reviewer': '评审A'}).json()['defaults']['annotation-1']
    dims = seed['dimensions']
    dims[DIMS[0]]['score'] = 7
    response = client.post('/api/reviews/annotation-1', json=payload(
        status='submitted', prefill_version='deepseek-flash-v1', validity=seed['validity'],
        validity_evidence=seed['validity_evidence'], dimensions=dims))
    assert response.status_code == 200
    rows = [json.loads(x) for x in client.get('/api/export', params={
        'reviewer': '评审A', 'format': 'jsonl'}).text.splitlines()]
    assert rows[0]['human_reviewed'] is True and rows[0]['label_source'] == 'human_reviewed_model'
    assert rows[0]['dimension_origins'][DIMS[0]] == 'human_edited'
    assert rows[0]['dimension_origins'][DIMS[1]] == 'model_accepted'
    assert rows[0]['training_ready'] is False
