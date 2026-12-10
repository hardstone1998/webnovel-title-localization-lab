import pytest
from scripts.export_catalog_reward_pairs import exclusion_keys, export, source_digest


def fixture(n=12):
    rows, sources = [], {}
    for i in range(n):
        wid = f'wuxiaworld:{i}'
        src = {'source': 'wuxiaworld', 'source_id': str(i),
               'source_url': f'https://www.wuxiaworld.com/novel/{i}',
               'language': 'en', 'title': f'Official Novel {i}',
               'synopsis': ' '.join(f'word{i}_{j}' for j in range(20))}
        sources[wid] = src
        rows.append({'work_id': wid, 'platform': 'wuxiaworld', 'source_sha256': source_digest(src),
                     'positive_title': src['title'], 'context': {'synopsis': src['synopsis'], 'genre': 'Fantasy'},
                     'review_blockers': [], 'leakage_group': wid,
                     'model_id': 'test', 'prompt_version': 'test',
                     'candidates': [{'candidate_id': f'{i}_{j}', 'title': f'Alternative {i} Path {j}'} for j in range(8)]})
    return rows, sources


def test_pair_direction_count_and_source_not_exposed():
    rows, sources = fixture()
    all_pairs, selected, *_ = export(rows, sources, set())
    assert len(all_pairs) == 96 and len(selected) == 48
    for p in selected:
        assert p['chosen'] == sources[p['metadata']['work_id']]['title']
        assert p['chosen'] not in p['prompt']
        assert 'official_url' not in p['prompt']
        assert p['metadata']['label_source'] == 'official_anchor_weak'


def test_mismatched_source_fails_closed():
    rows, sources = fixture(1)
    sources['wuxiaworld:0']['title'] = 'changed'
    with pytest.raises(ValueError, match='provenance mismatch'):
        export(rows, sources, set())


def test_quarantine_and_frozen_exclusion():
    rows, sources = fixture(3)
    rows[0]['review_blockers'] = ['suspected_truncation']
    frozen = exclusion_keys([{'en_title': 'Official Novel 1'}])
    pairs, _, quarantine, *_ = export(rows, sources, frozen)
    assert len(quarantine) == 2
    assert all(p['metadata']['work_id'] == 'wuxiaworld:2' for p in pairs)


def test_group_split_and_shared_response_purge():
    rows, sources = fixture()
    rows[1]['leakage_group'] = rows[0]['leakage_group']
    for row in rows:
        row['candidates'][0]['title'] = 'A Shared Candidate'
    pairs, selected, *_ = export(rows, sources, set())
    splits = {p['metadata']['work_id']: p['metadata']['split'] for p in pairs}
    assert splits['wuxiaworld:0'] == splits['wuxiaworld:1']
    responses = {split: {p[k] for p in selected if p['metadata']['split'] == split for k in ('chosen','rejected')} for split in ('train','dev')}
    assert not responses['train'] & responses['dev']
    assert export(rows, sources, set())[1] == selected


def test_near_duplicate_contexts_grouped():
    rows, sources = fixture()
    sources['wuxiaworld:1']['synopsis'] = sources['wuxiaworld:0']['synopsis']
    rows[1]['source_sha256'] = source_digest(sources['wuxiaworld:1'])
    pairs, _, _, _, edges, _ = export(rows, sources, set())
    group = {p['metadata']['work_id']: p['metadata']['group_id'] for p in pairs}
    assert edges and group['wuxiaworld:0'] == group['wuxiaworld:1']
