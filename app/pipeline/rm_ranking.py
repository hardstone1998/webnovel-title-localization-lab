"""Score generated titles with Skywork and rank the eligible candidates."""
from __future__ import annotations

import logging
import math
from datetime import datetime, timezone
from decimal import Decimal
from time import perf_counter

from ..config.reward_config import RewardConfig
from ..domain.contracts import (
    RANKING_RESULT_SCHEMA_VERSION,
    CandidateScore,
    CandidateSet,
    RankingResult,
    RewardDimensionScore,
    SourceRecord,
    fingerprint,
)
from ..domain.errors import ProviderError
from ..llm.rm_client import RewardClient
from ..utils.logging import RunLogContext

logger = logging.getLogger(__name__)


def rank_rewards(
    source: SourceRecord,
    pool: CandidateSet,
    candidate_fingerprint: str,
    config: RewardConfig,
    run_context: RunLogContext | None,
) -> RankingResult:
    context = {
        key: getattr(source, key)
        for key in ("source_title", "source_language", "target_language", "genre", "synopsis")
    }
    started = perf_counter()
    response = RewardClient(config).request("/v1/rewards", {
        "context": context,
        "candidates": [
            {"candidate_id": item.candidate_id, "title": item.title}
            for item in pool.candidates
        ],
        "dimensions": [dim for dim, weight in config.weights.items() if weight > 0],
    })
    result = rank_reward_scores(
        pool, candidate_fingerprint, config, response.get("rewards"), response.get("prompt_version")
    )
    logger.info(
        "rm_scored request_id=%s model_id=%s candidates=%d eligible=%d duration_ms=%.0f",
        (run_context or RunLogContext()).correlation_id, config.model_id, len(pool.candidates),
        len(result.ordered_candidate_ids), (perf_counter() - started) * 1000,
    )
    return result


def _percentile_points(value: float, pool_values: list[float]) -> int:
    # A win earns two points and a tie earns one. Remove the candidate's own tie.
    return sum(2 * (value > other) + (value == other) for other in pool_values) - 1


def rank_reward_scores(
    pool: CandidateSet,
    candidate_fingerprint: str,
    config: RewardConfig,
    rewards: dict[str, dict[str, float]],
    prompt_version: str,
) -> RankingResult:
    """Apply the pool-relative fidelity gate and rank from raw RM rewards."""
    weights = {dim: weight for dim, weight in config.weights.items() if weight > 0}
    candidates = {item.candidate_id: item.title for item in pool.candidates}
    if (
        not isinstance(prompt_version, str) or not prompt_version
        or not isinstance(rewards, dict) or rewards.keys() != candidates.keys()
        or any(
            not isinstance(row, dict) or row.keys() != weights.keys()
            or any(type(value) is not float or not math.isfinite(value) for value in row.values())
            for row in rewards.values()
        )
    ):
        raise ProviderError("RM 未返回完整的候选奖励。", code="INVALID_RM_RESPONSE")

    min_fidelity = config.min_fidelity_percentile
    fidelity = {}
    eligible_ids = list(candidates)
    if min_fidelity is not None:
        full_fidelity = [row["F"] for row in rewards.values()]
        full_denominator = 2 * (len(candidates) - 1)
        fidelity_points = {
            cid: _percentile_points(rewards[cid]["F"], full_fidelity) for cid in candidates
        }
        fidelity = {
            cid: Decimal(points * 100) / full_denominator
            for cid, points in fidelity_points.items()
        }
        eligible_ids = [
            cid for cid in candidates
            if fidelity_points[cid] * 100 >= min_fidelity * full_denominator
        ]

    # A singleton has no comparisons, so use the same neutral percentile as a tie.
    denominator = 2 * max(1, len(eligible_ids) - 1)
    weighted_denominator = denominator * config.weight_total
    eligible_values = {dim: [rewards[cid][dim] for cid in eligible_ids] for dim in weights}
    points = {
        cid: {
            dim: _percentile_points(rewards[cid][dim], values) if len(values) > 1 else 1
            for dim, values in eligible_values.items()
        }
        for cid in eligible_ids
    }
    totals = {cid: sum(weights[dim] * row[dim] for dim in weights) for cid, row in points.items()}
    order = tuple(sorted(eligible_ids, key=lambda cid: (
        -totals[cid], -points[cid].get("F", 0), -points[cid].get("GM", 0), cid,
    )))
    scores = []
    for cid in order:
        dimensions = {
            dim: RewardDimensionScore(
                score=Decimal(points[cid][dim] * 100) / denominator,
                raw_reward=rewards[cid][dim],
                authoritative_contribution=Decimal(points[cid][dim] * weight * 100)
                / weighted_denominator,
            )
            for dim, weight in weights.items()
        }
        scores.append(CandidateScore(
            candidate_id=cid,
            title=candidates[cid],
            dimensions=dimensions,
            violations=(),
            model_total=None,
            authoritative_total=Decimal(totals[cid] * 100) / weighted_denominator,
            arithmetic_mismatch=False,
            eligible=True,
        ))
    scores.extend(
        CandidateScore(
            candidate_id=cid,
            title=title,
            dimensions={
                dim: RewardDimensionScore(
                    score=fidelity[cid] if dim == "F" else None,
                    raw_reward=reward,
                    authoritative_contribution=None,
                )
                for dim, reward in rewards[cid].items()
            },
            violations=(),
            model_total=None,
            authoritative_total=None,
            arithmetic_mismatch=False,
            eligible=False,
        )
        for cid, title in candidates.items() if cid not in points
    )
    provenance = {
        "model_id": config.model_id,
        "prompt_version": prompt_version,
        "score_type": "rm_rank_percentile",
        "fact_check": "disabled",
        "platform_references": "disabled",
    }
    if min_fidelity is not None:
        provenance["min_fidelity_percentile"] = min_fidelity
        provenance["original_fidelity_percentiles"] = fidelity
    if config.weight_total != 100:
        provenance["weight_total"] = config.weight_total
    ranking_id = fingerprint([candidate_fingerprint, provenance, config.weight_version, config.weights, rewards])
    return RankingResult(
        schema_version=RANKING_RESULT_SCHEMA_VERSION,
        ranking_id=f"rank_{ranking_id[:16]}",
        candidate_set_id=pool.candidate_set_id,
        candidate_set_fingerprint=candidate_fingerprint,
        sample_id=pool.sample_id,
        created_at=datetime.now(timezone.utc).isoformat(),
        rubric_version="webnovel-rm-v3",
        weight_version=config.weight_version,
        weights=dict(config.weights),
        scoring_provenance=provenance,
        input_permutation=tuple(candidates),
        attempts=1,
        scores=tuple(scores),
        ordered_candidate_ids=order,
        winner_candidate_id=order[0] if order else None,
        outcome="winner_selected" if order else "no_eligible_winner",
        no_winner_reason=None if order else "所有候选的语义忠实度均低于门槛。",
    )
