from __future__ import annotations

import importlib.util
from pathlib import Path


def _module(project_root: Path):
    path = project_root / "scripts" / "compare_candidate_pool_coverage.py"
    spec = importlib.util.spec_from_file_location("candidate_pool_coverage_comparison", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _csv(path: Path, selected: str, candidate: str) -> None:
    path.write_text(
        "pair_id,published_target_title,status,selected_title,rank,candidate_id,candidate_title,candidate_strategy,candidate_coverage_slot,candidate_prompt_version,critical_violation_codes\n"
        f"one,Published Title,success,{selected},1,cand_1,{candidate},source_title,short_canonical,source-v4,[]\n",
        encoding="utf-8",
    )


def test_compare_candidate_pool_exports_allows_changed_candidate_ids(project_root, tmp_path) -> None:
    module = _module(project_root)
    baseline = tmp_path / "baseline.csv"
    matrix = tmp_path / "matrix.csv"
    _csv(baseline, "Old Title", "Old Title")
    _csv(matrix, "Published Title", "Published Title")

    report = module.compare(baseline, matrix, expected_candidates=1)

    assert report["coverage"]["baseline"]["platform_title_coverage"]["hit_any"] == 0.0
    assert report["coverage"]["coverage_matrix"]["platform_title_coverage"]["hit_any"] == 1.0
    assert report["selection_change"]["records_with_changed_selected_title"] == 1
