from scripts.clean_catalog_reward_data import build, clean


def record(i, title='Real Title', synopsis='A complete synopsis with enough story details for a reviewer to inspect.'):
    return {'source': 'tapread', 'source_id': str(i), 'status': 'success',
            'positive_title': title, 'published_title': title, 'quality_flags': [],
            'context': {'synopsis': synopsis, 'genre': 'Fantasy'},
            'candidates': [{'candidate_id': str(i), 'title': 'Another Title'}]}


def test_clean_entities_and_unicode():
    assert clean('A&amp;#39;s <br> world\u00a0') == "A's world"


def test_blockers_and_exclusions_never_enter_review():
    a, b = record(1), record(2)
    a['quality_flags'] = ['possibly_truncated_synopsis']
    b['positive_title'] = None
    result = build([a, b, {'status': 'excluded_frozen_overlap'}])
    assert len(result[0]) == 2 and len(result[1]) == 1
    assert result[3] == []


def test_groups_blinding_and_no_fake_labels():
    a, b = record(1), record(2, 'Other Anchor')
    cleaned, _, edges, review, private = build([a, b])
    assert cleaned[0]['leakage_group'] == cleaned[1]['leakage_group']
    assert edges and len(review) == 2
    for r, mapping, source in zip(review, private, cleaned):
        assert r['option_' + mapping['anchor_option'].lower()] == source['positive_title']
        assert r['preference'] == '' and 'anchor_option' not in r
        assert source['candidates'][0]['label'] == 'unreviewed_candidate'


def test_normalized_duplicates_and_decoded_anchor_redaction():
    a = record(1, "Hero's Journey", 'Hero&#39;s Journey follows a young hero through a very dangerous distant kingdom.')
    a['candidates'] += [{'candidate_id': '2', 'title': 'Another  Title'},
                        {'candidate_id': '3', 'title': 'Hero&#39;s Journey'}]
    cleaned, _, _, review, _ = build([a])
    assert len(cleaned[0]['candidates']) == 1
    assert len(cleaned[0]['removed_candidates']) == 2
    assert "Hero's Journey" not in review[0]['synopsis']
