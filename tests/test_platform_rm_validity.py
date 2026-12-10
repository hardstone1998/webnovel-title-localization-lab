import json

from scripts.judge_platform_rm_pilot_validity import parse_response, prompt


def work():
    return {
        "work_id": "sample:1", "platform": "webnovel", "genre": "Fantasy",
        "synopsis": "A guardian protects her family in a world ruled by strength.",
        "titles": [{"review_id": f"r{i}", "title": f"Title {i}"} for i in range(1, 10)],
    }


def response(evidence: str, validity: str = "invalid", error_type: str = "entity_error"):
    items = [{"id": f"T{i}", "validity": "valid", "error_type": "none",
              "evidence": "", "confidence": "high"} for i in range(1, 10)]
    items[0].update(validity=validity, error_type=error_type, evidence=evidence)
    return {"response": json.dumps({"items": items})}


def test_absence_only_invalid_is_downgraded_to_uncertain():
    rows = parse_response(response("The named realm is not mentioned in the synopsis."), work())
    assert rows[0]["validity"] == "uncertain"
    assert rows[0]["error_type"] == "insufficient_context"
    assert rows[0]["raw_validity"] == "invalid"
    assert rows[0]["normalization_note"] == "absence_is_uncertain"
    assert parse_response(response("The synopsis does not mention a wife."), work())[0]["validity"] == "uncertain"


def test_explicit_contradiction_remains_invalid():
    rows = parse_response(response("Title says he; synopsis explicitly says the guardian is a woman."), work())
    assert rows[0]["validity"] == "invalid"
    assert rows[0]["error_type"] == "entity_error"
    assert rows[1]["validity"] == "valid"
    assert rows[1]["evidence"]


def test_uncertain_with_no_error_code_gets_context_code():
    rows = parse_response(response("The synopsis does not establish the named power.",
                                   validity="uncertain", error_type="none"), work())
    assert rows[0]["validity"] == "uncertain"
    assert rows[0]["error_type"] == "insufficient_context"


def test_duplicate_is_not_a_validity_failure():
    rows = parse_response(response("Duplicate title", error_type="duplicate"), work())
    assert rows[0]["validity"] == "valid"
    assert rows[0]["error_type"] == "none"
    assert rows[0]["raw_validity"] == "invalid"
    assert rows[0]["normalization_note"] == "preference_or_diversity_not_validity"


def test_prompt_is_source_blind_and_excludes_style_scoring():
    text = prompt(work())
    assert "source_type" not in text
    assert "generator" not in text
    assert "review_id" not in text
    assert "Judge each title independently" in text
