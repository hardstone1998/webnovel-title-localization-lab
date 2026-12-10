# Catalog candidate generation on <gpu-host-old>

This run collects candidate negatives; it does not train an RM or assert that every generated title is worse than the publisher title.

## Model and service

- Server: `<user>@<gpu-host>:2222`, Ubuntu WSL2, RTX 4060 Ti 16GB.
- Requested model: Qwen3-8B, Q4_K_M. Downloads use Qwen's official ModelScope repository after Ollama registry connection failures.
- GGUF SHA-256: `d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785`.
- Ollama model alias: `qwen3-title-candidates-v1`; non-thinking generation, temperature 0.7, top-p 0.8, top-k 20, context 4096, maximum output 1024 tokens.
- Planned persistent service: `ollama.service`, running as `<user>`, listening on `127.0.0.1:11434`.
- Installation and data-generation jobs run independently of the SSH session. Check status files before assuming installation or generation succeeded.

## Server status

After SSH login:

```bash
cat ~/title-lab-deploy/deployment-status.txt
cat ~/title-lab-deploy/batch-status.txt
tail -n 20 ~/title-lab-deploy/batch.log
cat ~/title-lab-deploy/project/artifacts/catalog_qwen3_20260919/progress.json
```

Deployment proceeds through downloading, verifying, installing, ready.
Batch processing proceeds through waiting_for_model, smoke_test, running_full_batch, complete.
A failed prerequisite stops the job with a FAILED status; logs explain the cause.
The smoke test uses the first five records from each of the three sources and requires valid output plus a model resident in GPU memory before full processing.

## Input and label policy

Input: `data/external/official_publisher_catalogs/complete/*.jsonl`, 1,981 records at launch.
English catalog titles are stored as weak positive anchors. Chinese-only 17K records have no English positive anchor.
Generation uses only synopsis and genre; published English titles and source URLs do not enter the prompt. Direct mentions of the English anchor in the synopsis are redacted.
Candidates matching the anchor after punctuation/case normalization are discarded. Remaining candidates are labeled `unreviewed_negative_candidate`.
Frozen-set title overlaps and synopses shorter than 40 characters are excluded.
Possible truncation is flagged, not repaired. This run is a collection artifact, not a finalized training split. Entity/series-level leakage checks, semantic review, and train/development grouping remain necessary before training.

## Outputs and resume

Server output: `~/title-lab-deploy/project/artifacts/catalog_qwen3_20260919/`.

- `records/*.json`: atomic per-work checkpoints, prompts, context, provenance and candidates.
- `candidates.csv`: one row per candidate, with positive anchor where available.
- `results.jsonl`: source-level results.
- `manifest.json`: input hashes and run configuration.
- `progress.json`: counts, refreshed every ten new inputs.
- `smoke-report.json`, `gpu-model-state.json`: initial verification artifacts.
- Completed archive: `~/title-lab-deploy/catalog-results.tar.gz`.

Resume on the server only after confirming the existing batch is no longer active:

```bash
cd ~/title-lab-deploy/project
flock -n ~/title-lab-deploy/batch.lock python3 -u scripts/run_catalog_candidates.py \
  --input-dir data/external/official_publisher_catalogs/complete \
  --output-dir artifacts/catalog_qwen3_20260919 \
  --frozen-file data/processed/novel_pairs/100/novel_pairs_100.jsonl \
  --model qwen3-title-candidates-v1
```

Completed records are skipped; failed records are retried. Changed inputs/configuration require a new output directory. Partial candidate sets remain explicitly marked and prevent the supervisor from reporting full success.

For local API access, establish an SSH tunnel:

```powershell
ssh -N -p 2222 -L 11435:127.0.0.1:11434 <user>@<gpu-host>
```

Then use `http://127.0.0.1:11435` as the Ollama base URL.

## Reward-data cleaning and blind review

Run the standard-library-only cleaner into a **new** directory (existing output
is refused to protect annotations):

```powershell
python scripts/clean_catalog_reward_data.py --input artifacts/catalog_qwen3_20260919_remote/results.jsonl --output-dir artifacts/catalog_reward_clean_v1
```

The source stays unchanged. `audit.json` records its SHA256. The cleaner decodes
HTML entities, strips markup, normalizes Unicode/whitespace, redacts decoded
anchor self-references and checks candidate duplicates. Original generation
provenance remains attached; normalization does not imply regeneration.

- `cleaned_records.jsonl`: normalized development collection, not training labels.
- `repair_queue.jsonl`: original URLs and blockers for context repair or missing
  English anchors. Suspected truncation is a heuristic, not a verified defect.
- `grouping_edges.jsonl`: conservative exact-title/synopsis grouping hints. A
  shared generic title does not establish identity; do not delete by title alone.
- `blind_review.csv`: pairs without generator/anchor identity, with deterministic
  A/B placement. Keep `review_key.private.jsonl` away from reviewers.

Review protocol (`catalog-review-v1`): first mark `context_sufficient` yes/no.
If no, set preference `insufficient_context`. Otherwise assess `a_faithful` and
`b_faithful` as yes/no/uncertain. Compare natural English, genre fit and platform
naming fit only after checking story faithfulness. Set `preference` to A, B,
tie, both_bad, or insufficient_context; set confidence low/medium/high and fill
reviewer_id, reviewed_at (ISO 8601), and a short evidence-based note. Do not force
a winner. Platform publication is not proof of superior quality or reader CTR.
Independent second review and adjudication are recommended before trusting labels.
This script deliberately does not export chosen/rejected training pairs.

Repair contexts from the official detail page's complete synopsis, retaining the
old record, URL, acquisition time and hash. The current publisher parser prefers
structured Product/Book descriptions then og:description; these can be shortened
SEO summaries. Check cached detail HTML/full-description fields before recrawling.
Never ask a model to invent missing plot. After substantive context changes,
regenerate or re-review the old candidates; do not silently treat them as generated
from the repaired context. Chinese-only works require a verified English anchor
or independently reviewed candidate-vs-candidate preferences.

Before any training export, resolve aliases/series/near duplicates, inspect shared
candidate-title overlap across partitions, and assign entire work groups together.
The present collection has already influenced development and is not a fresh
frozen test. Collect an untouched independent test set for final evaluation.
Platform/genre balance and additional generators (including valid one-word titles)
remain necessary experiments; normalization cannot remove those sampling biases.
Do not publish private review text or source records without verified rights.

## Official-anchor RM preference export (user-authorized weak labels)

The user-authorized export treats an official published English title as chosen
and a generated title for the **same source record** as rejected. Human review is
not a prerequisite for this weak-label experiment. This does not verify a
Chinese-to-English translation mapping, nor establish that each candidate is worse.

```powershell
python scripts/export_catalog_reward_pairs.py --input artifacts/catalog_reward_clean_v1/cleaned_records.jsonl --source-dir data/external/official_publisher_catalogs/complete --frozen-file data/processed/novel_pairs/100/novel_pairs_100.jsonl --output-dir artifacts/catalog_reward_pairs_v1
```

Use `train.jsonl` for training and `dev.jsonl` for exploratory validation. Each row
has `prompt`, `chosen`, `rejected`, and provenance `metadata`. Only the first three
fields are model inputs. Both alternatives use the same prompt. Do not put label
source, official URL, or generator identity into model input. No optimizer-specific
sample weights are assumed. At most four candidates per work are selected using
lexical diversity and global repetition frequency, not semantic preference scores.

`all_pairs_reference_only.jsonl` retains all eligible pairs with selection and
split metadata. It is an audit pool, not an additional training file: it includes
dev records and pairs blocked for response overlap. `quarantine.jsonl` lists
records needing repairs; blocked records are not silently accepted for training.
`manifest.json` records input/output hashes, limitations and counts.

The exporter checks local official snapshot hashes and hostnames. It does not
recrawl websites. Official English titles are not relabeled as verified bilingual
translations. Suspected incomplete contexts and records lacking English anchors
are quarantined. Frozen title/alias matches are excluded. Existing leakage groups,
exact normalized anchors and synopsis 5-gram Jaccard similarity >= 0.8 form work
groups. Seeded platform-stratified group assignment creates an approximate 90/10
train/dev split; shared response strings are then removed from train. Alias/series
identity beyond these checks is not guaranteed.

Because generation and dataset inspection predate the split, this is explicitly
an exploratory pilot split, not a retrospective independent frozen test. Dev
metrics measure agreement with weak official-anchor labels. Evaluate general
preference quality on a separate independently annotated collection.

## Recovering truncated catalog synopses

Run `python scripts/recover_catalog_synopses.py --output-dir <new-directory>` to
recover visible Introduction/Synopsis sections from existing official HTML caches.
The recovery checks the stored raw SHA256, canonical URL path and normalized
synopsis prefix before accepting a section. It never rewrites source snapshots or
existing preference datasets. `synopsis_recovery` preserves old text, fetch time,
URL, raw hash and candidate-regeneration requirement. Terminal ellipses are review
signals, not proof of incomplete text; visible body recovery does not certify
semantic adequacy. Recovery tests use a separate pytest basetemp when the default
Windows temporary directory is locked.

Current recovery artifacts live under `artifacts/catalog_synopsis_recovery_v1`.
`recovered_sources.jsonl` contains all recovered official body sections.
`regeneration_inputs_without_terminal_ellipsis` contains the conservative subset;
`synopsis_manual_review.jsonl` contains terminal-ellipsis cases. Generate a new
candidate batch from repaired contexts into a new output directory, retaining
frozen exclusions; never replace the old context inside old training pairs and
claim the candidates were generated from the repaired synopsis.

`python scripts/prepare_17k_candidate_review.py` searches the local bilingual
collection for title leads, rejects author conflicts and prepares 17K candidate
pairs with blank preferences. This is not an exhaustive web search or proof that
no official translation exists. Third-party directory titles and unofficial
translations cannot be promoted to official positives. The review sheet allows
A/B/tie/both_bad/insufficient_context, and requires reviewer identity, confidence
and date. Its 47 flagged contexts require review before preference annotation.
No preferred answer is assigned automatically. The 41 original excluded records
remain separately preserved and are not reconsidered by either recovery path.

## Complete catalog RM bundle v2

Build the inventory with `python scripts/build_catalog_reward_dataset.py --output-dir
data/processed/reward/catalog_rm_v2` (on one line), then finalize without a model
server using the same command plus `--reuse-existing-candidates`.

Reusing existing same-work candidates is permitted for the user-requested weak
preference objective. Regeneration is optional, not a prerequisite. Repaired RM
contexts retain original generation context/hash in the provenance records and
explicitly identify candidate reuse. This does not constitute semantic reassessment
of the candidate under the longer synopsis. No official label or English anchor
is invented for the unpaired 17K collection.

The completed package and sibling ZIP contain all 1,981 works in mutually exclusive
registry lanes. Use `training_release/training/train.jsonl` plus `dev.jsonl` for
at-most-four-candidates-per-work training, or `train_all.jsonl` plus `dev_all.jsonl`
for all eligible candidates. Do not concatenate variants or combine old baseline
splits with the new split. All-pairs reference and review files are not training
inputs. Read `USAGE.txt` and the dataset manifest before running training.

The `--generated-results` alternative verifies complete eight-candidate sets and
source hashes before merging a future regenerated batch; stale-context results
are rejected. Existing finalized releases are not overwritten.
