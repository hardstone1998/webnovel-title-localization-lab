from __future__ import annotations

import gzip
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_script(name: str):
    path = ROOT / "scripts" / name
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


CRAWLER = load_script("crawl_official_publisher_catalogs.py")
MATCHER = load_script("match_publisher_catalog_by_reference.py")


def test_xml_locations_handles_gzip() -> None:
    content = gzip.compress(
        b'<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">'
        b"<url><loc>https://www.17k.com/book/383151.html</loc></url></urlset>"
    )
    assert CRAWLER.xml_locations(content) == ["https://www.17k.com/book/383151.html"]


def test_official_patterns_extract_only_book_ids() -> None:
    tapread = CRAWLER.SOURCES["tapread"]
    wuxiaworld = CRAWLER.SOURCES["wuxiaworld"]
    source_17k = CRAWLER.SOURCES["17k"]
    assert tapread.book_pattern.fullmatch(
        "https://www.tapread.com/detail/23-Against-the-Gods.html"
    ).group(1) == "23"
    assert wuxiaworld.book_pattern.fullmatch(
        "https://www.wuxiaworld.com/novel/coiling-dragon"
    ).group(1) == "coiling-dragon"
    assert source_17k.book_pattern.fullmatch(
        "https://www.17k.com/book/383151.html"
    ).group(1) == "383151"
    assert not source_17k.book_pattern.fullmatch("https://www.17k.com/list/383151.html")


def test_parse_tapread_book_json_ld(tmp_path: Path) -> None:
    seed = {
        "source": "tapread",
        "source_id": "23",
        "source_url": "https://www.tapread.com/detail/23-Against-the-Gods.html",
        "language": "en",
        "discovered_from": "test.xml",
    }
    content = b"""<html><head>
    <meta property="og:title" content="Against the Gods by Mars Gravity | TapRead">
    <script type="application/ld+json">{
      "@context":"https://schema.org", "@type":"Book", "name":"Against the Gods",
      "author":{"@type":"Person","name":"Mars Gravity"},
      "genre":["Fantasy","Xianxia"], "description":"Story", "inLanguage":"en",
      "url":"https://www.tapread.com/detail/23-Against-the-Gods.html"
    }</script></head></html>"""
    record = CRAWLER.parse_detail(
        CRAWLER.SOURCES["tapread"], seed, content, tmp_path / "23.html"
    )
    assert record["title"] == "Against the Gods"
    assert record["author"] == "Mars Gravity"
    assert record["genre"] == "Fantasy | Xianxia"
    assert record["synopsis"] == "Story"


def test_challenge_page_is_rejected(tmp_path: Path) -> None:
    seed = {
        "source": "17k",
        "source_id": "383151",
        "source_url": "https://www.17k.com/book/383151.html",
        "language": "zh-CN",
        "discovered_from": "test.xml",
    }
    try:
        CRAWLER.parse_detail(
            CRAWLER.SOURCES["17k"],
            seed,
            b"<script name='aliyunwaf'>document.cookie='x'</script>",
            tmp_path / "383151.html",
        )
    except ValueError as error:
        assert "no bypass attempted" in str(error)
    else:
        raise AssertionError("challenge response should not be accepted as metadata")


def test_author_alias_can_match_bilingual_publisher_label() -> None:
    assert MATCHER.author_matches("I Eat Tomatoes (我吃西红柿)", {"ieattomatoes"})
    assert not MATCHER.author_matches("Ann", {"anna"})
