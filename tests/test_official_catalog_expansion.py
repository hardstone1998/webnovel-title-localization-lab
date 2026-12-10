from __future__ import annotations

import importlib.util
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_script(name: str):
    path = ROOT / "scripts" / name
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


CATALOG = load_script("crawl_official_catalog_10000.py")
MATCHER = load_script("match_official_catalog_by_reference.py")


def empty_ids():
    return {"qidian": defaultdict(set), "webnovel": defaultdict(set)}


def test_csv_discovery_extracts_ids_and_paired_edges(tmp_path: Path) -> None:
    source = tmp_path / "pairs.csv"
    source.write_text(
        "qidianBookId,webnovelBookId,qidianUrl,webnovelUrl\n"
        "1010868264,11022733006234505,https://m.qidian.com/book/1010868264/,"
        "https://www.webnovel.com/book/lord-of-mysteries_11022733006234505\n",
        encoding="utf-8",
    )
    ids = empty_ids()
    pairs = CATALOG.read_input(source, ids)
    assert set(ids["qidian"]) == {"1010868264"}
    assert set(ids["webnovel"]) == {"11022733006234505"}
    assert pairs == [{"qidianBookId": "1010868264", "webnovelBookId": "11022733006234505"}]


def test_sitemap_parser_handles_index_and_book_urls() -> None:
    index = b'<sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9"><sitemap><loc>https://www.webnovel.com/sitemap/books-1.xml</loc></sitemap></sitemapindex>'
    children, books = CATALOG.parse_sitemap(index, "https://www.webnovel.com/sitemap/sitemap.xml")
    assert children == ["https://www.webnovel.com/sitemap/books-1.xml"]
    assert books == []

    urlset = b'<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9"><url><loc>https://www.webnovel.com/book/lord-of-mysteries_11022733006234505</loc></url></urlset>'
    children, books = CATALOG.parse_sitemap(urlset, "https://www.webnovel.com/sitemap/books-1.xml")
    assert children == []
    assert books == ["https://www.webnovel.com/book/lord-of-mysteries_11022733006234505"]


def test_queue_honors_per_source_target(tmp_path: Path) -> None:
    ids = empty_ids()
    for source_id in ("3", "1", "2"):
        ids["qidian"][source_id].add("test")
        ids["webnovel"][source_id].add("test")
    selected = CATALOG.write_queue(tmp_path / "queue.csv", ids, target=2)
    assert selected == {"qidian": ["1", "2"], "webnovel": ["1", "2"]}


def test_plain_id_file_uses_source_hint(tmp_path: Path) -> None:
    source = tmp_path / "qidian_ids.txt"
    source.write_text("1010868264\n1011449273\n", encoding="utf-8")
    ids = empty_ids()
    CATALOG.read_input(source, ids, source_hint="qidian")
    assert set(ids["qidian"]) == {"1010868264", "1011449273"}
    assert ids["webnovel"] == {}


def test_reference_loader_builds_bilingual_exact_indexes(tmp_path: Path) -> None:
    source = tmp_path / "reference.json"
    source.write_text(
        json.dumps(
            [
                {
                    "id": 5,
                    "name": "Lord of Mysteries",
                    "assoc_names": ["诡秘之主", "Guimi Zhi Zhu"],
                    "original_language": "chinese",
                    "authors": ["爱潜水的乌贼", "Cuttlefish That Loves Diving"],
                }
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    references, zh_index, en_index = MATCHER.load_reference(source)
    assert set(references) == {"5"}
    assert zh_index[MATCHER.normalize_title("诡秘之主")] == {"5"}
    assert en_index[MATCHER.normalize_title("Lord of Mysteries")] == {"5"}


def test_reference_edge_needs_two_publisher_signals_for_high_confidence() -> None:
    reference = {
        "authors": ["爱潜水的乌贼", "Cuttlefish That Loves Diving"],
        "original_publisher": "qidian",
        "english_publisher": "webnovel",
    }
    qidian = {
        "author": "爱潜水的乌贼",
        "status": "完本",
        "chapter_count": 1418,
    }
    webnovel = {
        "author": "Cuttlefish That Loves Diving",
        "status": "completed",
        "chapter_count": 1432,
        "translators": ["CKtalon"],
    }
    score, evidence, notes = MATCHER.score_reference_edge(qidian, webnovel, reference)
    assert score >= 0.94
    assert any("Qidian" in item for item in evidence)
    assert notes == []


def test_reference_edge_chapter_conflict_is_not_high_confidence() -> None:
    reference = {
        "authors": [],
        "original_publisher": "qidian",
        "english_publisher": "webnovel",
    }
    qidian = {"status": "完本", "chapter_count": 1500}
    webnovel = {"status": "completed", "chapter_count": 500, "translators": []}
    score, _evidence, notes = MATCHER.score_reference_edge(qidian, webnovel, reference)
    assert MATCHER.tier(score, 1.0) == "needs_review"
    assert any("conflict" in note for note in notes)
