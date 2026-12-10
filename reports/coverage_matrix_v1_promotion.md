# Coverage Matrix V1 Promotion Record

Status: evaluated on the first 30 Pilot records on 2026-08-12. The existing `4 / 4 / 4` configuration remains the default.

## Predeclared promotion gate

- Use the same Pilot input set and fixed `eight-dimension-score-v2` configuration as the baseline.
- The candidate pool must be complete for every successful record (12 unique candidates, `6 / 3 / 3` quota).
- Strict Published-title Hit@Any must improve by at least 2 percentage points versus the recorded baseline.
- Candidate critical-violation rate must not rise by more than 0.5 percentage points.
- Record strict and near-exact coverage separately; near-exact coverage cannot satisfy the strict-coverage gate.

## Required evidence

- Input fingerprint, configuration and prompt versions, request failures, elapsed time, and provider cost metadata.
- `scripts/evaluate_platform_title_coverage.py` report for the coverage matrix.
- `scripts/compare_candidate_pool_coverage.py` report against the frozen `4 / 4 / 4` batch export.
- A manual review note for short canonical source-title slots and the first two anchor-preserving market slots.

## Controlled 30-record Pilot result

The run used `configs/title_selection.coverage_matrix_v1.json`, its V4 generation prompts, and the fixed `eight-dimension-score-v2` second-stage scorer. All 30 requests succeeded and every result contained 12 candidates in the `6 / 3 / 3` quota. Batch elapsed time was 942.7 seconds (31.4 seconds per successful record); no request failed. The configured provider did not expose per-request token usage or price data, so provider cost is explicitly recorded as unavailable rather than estimated. The request input SHA-256 was `5b19e8fc160a154ae93713fb9a722cb6e27a9aaceee93d3ff02879b2ded345ce`; the result SHA-256 was `9b4e527ce0bcef91c369aa42d33ef4be84f8795b922175dad68314735045f1de`; the configuration SHA-256 was `84e141923556cd5f2eb8d17407e9c4abb3ff698ccfbf5214d3266d0934882937`.

| Metric | `4 / 4 / 4` baseline | `6 / 3 / 3` coverage matrix |
| --- | ---: | ---: |
| Strict Published-title Hit@Any | 16.67% (5/30) | 16.67% (5/30) |
| Top-1 agreement | 6.67% (2/30) | 10.00% (3/30) |
| Mean rank when strict hit | 3.4 | 1.4 |
| Critical candidate rate | 3.61% | 0.56% |
| Candidate completeness | 100% | 100% |

The new short canonical slot recovered `Library of Heaven's Path`, and improved the rankings for `Release That Witch` and `Thriller Paradise`; however, `Lord of Mysteries` disappeared from this particular generated pool. The strict Hit@Any promotion gate therefore did not improve by the predeclared two percentage points. Near-exact Hit@Any also fell from 26.67% to 23.33%, and one normalized duplicate candidate was observed (0.28%).

## Decision

Do not promote the coverage-matrix configuration to `configs/title_selection.default.json`. Preserve the experiment and its outputs, address the observed duplicate and short-canonical stability issues, then repeat on the full Pilot set before reconsidering the default.
