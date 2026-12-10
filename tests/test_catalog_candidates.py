"""Guard anchor isolation and weak-label semantics for catalog generation."""
from app.pipeline.generation import GenerationResponse
from scripts.run_catalog_candidates import generate, prepare, title_key


def row(language="en"):
    return {"source": "test", "source_id": "1", "source_url": "https://example.org/1",
            "title": "Secret Anchor", "language": language, "genre": "Fantasy",
            "synopsis": "Secret Anchor follows an exiled apprentice who repairs ancient machines in a ruined city."}


def test_anchor_never_enters_generation_context():
    context, anchor, flags = prepare(row(), set())
    assert anchor == "Secret Anchor"
    assert "Secret Anchor" not in str(context)
    assert "anchor_self_reference_redacted" in flags


def test_frozen_overlap_is_excluded_before_model_call():
    result = generate(row(), type("Adapter", (), {"model_id": "test"})(),
                      {title_key("Secret Anchor")}, 2)
    assert result["status"] == "excluded_frozen_overlap"
    assert result["candidates"] == []


def test_generated_titles_are_not_automatically_confirmed_negatives():
    class Adapter:
        model_id = "test"

        def generate(self, request):
            assert "Secret Anchor" not in request.prompt
            return GenerationResponse(("Secret Anchor", "Clockwork Exile", "Clockwork Exile",
                                       "The Ruined City"), "test", {})

    result = generate(row(), Adapter(), set(), 2)
    assert result["status"] == "success"
    assert len(result["candidates"]) == 2
    assert all(c["label"] == "unreviewed_negative_candidate" for c in result["candidates"])
    assert result["positive_label"] == "platform_anchor_weak"


def test_chinese_catalog_has_no_english_positive():
    _, anchor, _ = prepare(row("zh-CN"), set())
    assert anchor is None
