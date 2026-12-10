from __future__ import annotations

import importlib.util
from pathlib import Path


def _module(project_root: Path):
    path = project_root / "scripts/filter_high_confidence_novel_pairs.py"
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _row(**overrides: str) -> dict[str, str]:
    row = {
        "pair_id": "pair-1",
        "source_record_id": "novelupdates:1",
        "zh_title": "原名",
        "en_title": "Localized Title",
        "author_zh": "作者",
        "author_en": "Author Alias",
        "mapping_source_url": "https://example.test/mapping",
        "title_evidence": "Same entity across snapshots",
        "author_evidence": "Bilingual alias across snapshots",
        "mapping_type": "same_entity_bilingual_alias_cross_snapshot",
        "cross_snapshot_validated": "True",
        "review_status": "formal",
        "confidence_tier": "high_confidence",
        "source_entity_score": "0.55",
        "title_evidence_score": "0.20",
        "author_evidence_score": "0.15",
        "quality_issues": "missing_zh_original_synopsis",
    }
    row.update(overrides)
    return row


def test_accepts_cross_snapshot_pair_with_author_alias_evidence(project_root) -> None:
    module = _module(project_root)

    selected, rejected = module.select_rows([_row()])

    assert selected == [_row()]
    assert rejected == {}


def test_rejects_author_ambiguity_even_when_source_marks_high_confidence(project_root) -> None:
    module = _module(project_root)

    selected, rejected = module.select_rows(
        [_row(quality_issues="missing_zh_original_synopsis | author_alias_not_cross_validated")]
    )

    assert selected == []
    assert rejected == {"identity_ambiguity:author_alias_not_cross_validated": 1}


def test_rejects_unreviewed_single_snapshot_pair(project_root) -> None:
    module = _module(project_root)

    selected, rejected = module.select_rows(
        [
            _row(
                mapping_type="same_entity_bilingual_alias_single_snapshot",
                cross_snapshot_validated="False",
                review_status="needs_review",
                confidence_tier="review_needed",
            )
        ]
    )

    assert selected == []
    assert rejected == {"mapping_type_not_cross_snapshot_entity": 1}
