import hashlib
import json

from scripts.organize_platform_reward_data import candidate_records, repair_source


def test_webnovel_rebuilds_description_and_retains_old_text(tmp_path):
    path = tmp_path / "book.json"
    full = "A hero explores a distant kingdom, discovering an ancient forgotten history."
    path.write_text(json.dumps({"Result": 0, "Data": {
        "BookId": 123, "BookName": "Synthetic Novel", "Description": full}}), encoding="utf-8")
    row = {"source": "webnovel", "source_id": "123", "title": "Synthetic Novel",
           "source_url": "https://www.webnovel.com/book/123", "synopsis": "A hero...",
           "genre": "Fantasy", "raw_path": str(path),
           "raw_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    result = repair_source(row)
    assert result["synopsis"] == full
    assert result["synopsis_audit"]["original_synopsis"] == "A hero..."
    assert result["synopsis_audit"]["expanded"]
    assert row["synopsis"] == "A hero..."
    row["raw_sha256"] = "invalid"
    assert "raw_cache_hash_mismatch" in repair_source(row)["synopsis_audit"]["review_reasons"]


def test_wrong_work_cache_cannot_replace_synopsis(tmp_path):
    path = tmp_path / "book.json"
    path.write_text(json.dumps({"Result": 0, "Data": {
        "BookId": 999, "BookName": "Synthetic Novel", "Description": "Wrong story"}}), encoding="utf-8")
    row = {"source": "webnovel", "source_id": "123", "title": "Synthetic Novel",
           "source_url": "https://www.webnovel.com/book/123", "synopsis": "Original story...",
           "raw_path": str(path), "raw_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    result = repair_source(row)
    assert result["synopsis"] == "Original story..."
    assert "webnovel_cache_identity_mismatch" in result["synopsis_audit"]["review_reasons"]


def test_repaired_context_does_not_relabel_or_rewrite_generated_title():
    run = {"source": "tapread", "source_id": "1", "model_id": "qwen-test",
           "context": {"synopsis": "A short story.", "genre": "Fantasy"},
           "status": "success", "candidates": [{"candidate_id": "c1", "title": "Original Title"}]}
    official = {"title": "Official Title", "language": "en", "genre": "Fantasy",
                "synopsis": "Official Title follows a hero through a much longer story.",
                "synopsis_audit": {"review_reasons": []}, "frozen_title_overlap": False}
    result = candidate_records(run, official)[0]
    assert result["synopsis_context_status"] == "requires_reassessment_after_synopsis_change"
    assert result["source_platform"] == "tapread"
    assert result["generator"] == "qwen-test"
    assert result["preference"] is None
    assert result["title"] == "Original Title"
    assert run["context"]["synopsis"] == "A short story."


def test_chinese_visible_intro_requires_identity_and_prefix(tmp_path):
    from scripts.organize_platform_reward_data import recover_chinese_body
    path = tmp_path / "book.html"
    text = "A young hero explores a kingdom and discovers a long forgotten ancient mystery."
    path.write_text('<link rel="canonical" href="https://www.17k.com/book/1.html">'
                    f'<p class="intro">{text}</p>', encoding="utf-8")
    row = {"source": "17k", "source_url": "https://www.17k.com/book/1.html",
           "synopsis": "A young hero explores a kingdom..."}
    assert recover_chinese_body(row, path)[0] == text
    row["source_url"] = "https://www.17k.com/book/2.html"
    assert recover_chinese_body(row, path)[0] is None
