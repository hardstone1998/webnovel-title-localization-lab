import hashlib

from scripts.recover_catalog_synopses import extract, recover


def test_visible_intro_instead_of_short_meta():
    page='<meta property="og:description" content="Short..."><link rel="canonical" href="https://www.tapread.com/detail/1-X.html"><div>Introduction</div><div class="txt">Full <b>story</b><br>with ending.</div>'
    values,url=extract(page,'tapread')
    assert values==['Full story with ending.']
    assert url.endswith('/1-X.html')


def test_wuxiaworld_section_stops_before_other_content():
    values,_=extract('<h4>Synopsis</h4><div>Story<p>Next paragraph</p></div><div>Reviews</div>','wuxiaworld')
    assert values==['Story Next paragraph']


def test_recovery_requires_hash_identity_and_prefix(tmp_path):
    page='<link rel="canonical" href="https://www.tapread.com/detail/1-X.html"><div>Introduction</div><div class="txt">A young hero visits a distant kingdom and discovers a hidden ancient secret.</div>'
    path=tmp_path/'1.html';path.write_text(page,encoding='utf-8')
    row={'raw_path':str(path),'raw_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
         'source':'tapread','source_url':'https://www.tapread.com/detail/1-X.html',
         'synopsis':'A young hero visits a distant kingdom...'}
    recovered,_=recover(row)
    assert recovered['synopsis_recovery']['expanded']
    assert row['synopsis'].endswith('...')
    row['synopsis']='An unrelated story starts somewhere else'
    assert recover(row)[1]=='synopsis_prefix_mismatch'
    row['raw_sha256']='wrong'
    assert recover(row)[1]=='cache_hash_mismatch'
