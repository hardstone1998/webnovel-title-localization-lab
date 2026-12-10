from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_script(name: str):
    path = ROOT / "scripts" / name
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


CRAWLER = load_script("crawl_official_novel_metadata.py")
MATCHER = load_script("match_official_novel_pairs.py")


def test_parse_qidian_json_ld(tmp_path: Path) -> None:
    page = """
    <meta name="description" content="某作者创作，已更新1,418章">
    <meta property="og:novel:status" content="完本">
    <script type="application/ld+json">
    {"@graph":[{"@type":"Book","name":"诡秘之主",
    "identifier":{"value":"1010868264"},"author":{"name":"爱潜水的乌贼"},
    "genre":"异世大陆","description":"中文简介","inLanguage":"zh-CN"}]}
    </script>
    """
    record = CRAWLER.parse_qidian_html(
        page.encode(), "https://m.qidian.com/book/1010868264/", tmp_path / "qidian.html"
    )
    assert record["title"] == "诡秘之主"
    assert record["author"] == "爱潜水的乌贼"
    assert record["chapter_count"] == 1418
    assert record["status"] == "完本"


def test_parse_webnovel_json(tmp_path: Path) -> None:
    payload = {
        "Result": 0,
        "Data": {
            "BookId": 11022733006234505,
            "BookName": "Lord of Mysteries",
            "CategoryName": "Fantasy",
            "Description": "English synopsis",
            "LanguageName": "en",
            "Status": 50,
            "ChapterNum": 1432,
            "AuthorInfo": {"AuthorName": "Cuttlefish That Loves Diving"},
            "TransInfo": {
                "Translators": [{"TranslatorName": "CKtalon"}],
                "Editors": [],
            },
        },
    }
    record = CRAWLER.parse_webnovel_json(
        json.dumps(payload).encode(),
        "https://idruid.webnovel.com/app/api/book/get-book?bookId=11022733006234505",
        tmp_path / "webnovel.json",
    )
    assert record["title"] == "Lord of Mysteries"
    assert record["author"] == "Cuttlefish That Loves Diving"
    assert record["translators"] == ["CKtalon"]
    assert record["status"] == "completed"


def test_complete_official_pair_is_high_confidence() -> None:
    qidian = {
        "title": "诡秘之主",
        "author": "爱潜水的乌贼",
        "genre": "异世大陆",
        "synopsis": "中文简介",
        "status": "完本",
        "chapter_count": 1418,
        "source_url": "q",
    }
    webnovel = {
        "title": "Lord of Mysteries",
        "author": "Cuttlefish That Loves Diving",
        "genre": "Fantasy",
        "synopsis": "English synopsis",
        "status": "completed",
        "chapter_count": 1432,
        "source_url": "w",
        "translators": ["CKtalon"],
    }
    completeness = MATCHER.completeness_for(qidian, webnovel)
    score, notes = MATCHER.score_pair(qidian, webnovel)
    assert completeness == 1.0
    assert score >= 0.94
    assert MATCHER.confidence_tier(score, completeness) == "high"
    assert notes == []


def test_chapter_conflict_without_translator_is_not_trusted() -> None:
    qidian = {
        "title": "三寸人间",
        "author": "耳根",
        "genre": "仙侠",
        "synopsis": "中文简介",
        "status": "完本",
        "chapter_count": 1490,
        "source_url": "q",
    }
    webnovel = {
        "title": "Legend of Ling Tian",
        "author": "Feng Ling Tian Xia",
        "genre": "Eastern",
        "synopsis": "English synopsis",
        "status": "completed",
        "chapter_count": 713,
        "source_url": "w",
        "translators": [],
    }
    completeness = MATCHER.completeness_for(qidian, webnovel)
    score, notes = MATCHER.score_pair(qidian, webnovel)
    assert MATCHER.confidence_tier(score, completeness) == "needs_review"
    assert any("strong mismatch rule" in note for note in notes)
