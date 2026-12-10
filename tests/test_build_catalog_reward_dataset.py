import pytest
from scripts.build_catalog_reward_dataset import plan_records, validate_generated
from scripts.export_catalog_reward_pairs import source_digest


def test_every_record_gets_one_lane_and_exclusion_wins():
    original=[{'source':'tapread','source_id':str(i),'status':'success','source_sha256':'old'} for i in range(3)]
    original[2]['status']='excluded_frozen_overlap'
    cleaned=[{**r,'review_blockers':[]} for r in original]
    recovered=[{**r,'synopsis_recovery':{'ends_with_ellipsis':False}} for r in original[1:]]
    plan=plan_records(original,cleaned,recovered)
    assert [r['lane'] for r in plan]==['existing_weak_pairs','pending_regeneration','excluded_original']


def test_stale_generation_and_incomplete_runs_are_rejected():
    plan=[{'work_id':'tapread:1','lane':'pending_regeneration'}]
    source={'source':'tapread','source_id':'1','synopsis':'restored full context'}
    with pytest.raises(ValueError,match='incomplete'):
        validate_generated(plan,[source],[])
    generated={**source,'status':'success','candidates':[{}]*8,'source_sha256':'old'}
    with pytest.raises(ValueError,match='stale'):
        validate_generated(plan,[source],[generated])
    generated['source_sha256']=source_digest(source)
    assert validate_generated(plan,[source],[generated])['tapread:1']==generated
    generated['status']='partial'
    with pytest.raises(ValueError,match='Incomplete'):
        validate_generated(plan,[source],[generated])


def test_reuse_preserves_generation_provenance_and_changes_only_rm_context():
    from scripts.build_catalog_reward_dataset import reuse_with_recovered_context
    src={'source':'tapread','source_id':'1','title':'The Anchor','synopsis':'An old incomplete synopsis...'}
    old={'source':'tapread','source_id':'1','positive_title':'The Anchor',
         'source_sha256':source_digest(src),'context':{'synopsis':src['synopsis'],'genre':'Fantasy'},
         'quality_flags':['possibly_truncated_synopsis'],'candidates':[{'title':'Old Candidate'}]}
    recovered={**src,'synopsis':'The Anchor follows a traveler through a dangerous kingdom with a hidden secret.', 'genre':'Fantasy'}
    new=reuse_with_recovered_context(old,recovered,src)
    assert new['generation_context']==old['context']
    assert new['generation_source_sha256']==old['source_sha256']
    assert new['source_sha256']==source_digest(recovered)
    assert new['candidates']==old['candidates']
    assert 'The Anchor' not in new['context']['synopsis']
    assert old['quality_flags']==['possibly_truncated_synopsis']
    assert new['quality_flags']==[]
