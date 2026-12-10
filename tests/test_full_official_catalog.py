import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import crawl_official_publisher_catalogs as catalog
import run_full_official_catalog as full


def test_17k_browser_metadata_and_identity(tmp_path):
    seed = {'source':'17k', 'source_id':'123',
            'source_url':'https://www.17k.com/book/123.html', 'language':'zh-CN'}
    page = '''<meta property="og:title" content="《测试小说》测试作者著-17K小说网">
    <meta property="og:url" content="https://www.17k.com/book/123.html">
    <meta name="Description" content="测试小说由作家测试作者所著的玄幻奇幻小说">
    <meta property="og:description" content="第一段&lt;br&gt;第二段">'''.encode()
    row = full.parse_browser_17k(seed, page, tmp_path/'123.html')
    assert row['title'] == '测试小说'
    assert row['author'] == '测试作者'
    assert row['genre'] == '玄幻奇幻'
    assert row['synopsis'] == '第一段 第二段'
    with pytest.raises(ValueError, match='URL does not match'):
        full.parse_browser_17k({**seed, 'source_url':'https://www.17k.com/book/456.html'},
                              page, tmp_path/'456.html')


def test_removed_page_is_not_a_novel(tmp_path):
    with pytest.raises(ValueError, match='Not a book detail'):
        catalog.parse_detail(catalog.SOURCES['tapread'], {'source_id':'1'},
            b'<meta property="og:title" content="Page Not Found">', tmp_path/'1.html')
