# Phase 8 pre-registration

This file fixes the questions, models, data, measures and release rules **before any model has seen the new Phase 8 data**. The generation script refuses to touch the sealed test until this file is committed without local changes. Any change after that point must be added as a dated amendment at the end, with the reason. These are synthetic experiments. Nothing here is evidence of clinical safety.

## Questions

1. **Format.** If the training data stays the same, does asking for sentence numbers and labels (`ids-v2`) instead of copied sentences (`copy-v1`) improve results on unfamiliar writing?
2. **Data.** If the format stays the same, does the more varied Phase 8 training data improve results?
3. **Release.** Should the pre-named candidate replace the released adapter?

## Models

All runs reuse the released recipe: Qwen3-1.7B BF16 base, LoRA rank 8, scale 20, dropout 0, the last 16 layers, Adam at a learning rate of 0.0001, batch size 1, answer-only loss, maximum sequence length 512, thinking disabled, greedy decoding with up to 512 answer tokens and batches of eight at evaluation.

| Name | Contract | Training data | Updates | Seeds |
|---|---|---|---:|---|
| Release (reference) | copy-v1 | v1, 3,200 notes | 200 | 42 |
| copy-v1 / v1 | copy-v1 | v1, 3,200 notes | 400 | 42, 43, 44 |
| ids-v2 / v1 | ids-v2 | v1, 3,200 notes | 400 | 42, 43, 44 |
| copy-v1 / v2 | copy-v1 | v2, 3,000 notes | 400 | 42, 43, 44 |
| ids-v2 / v2 | ids-v2 | v2, 3,000 notes | 400 | 42, 43, 44 |

**Release candidate:** `ids-v2 / v2 / 400 / seed 42`, decided now. If it fails, no other configuration gets promoted in Phase 8, even one that scores better. That would be a new hypothesis for a later phase.

Each update uses one training note, so 400 updates do not cover all the training data. The same budget applies to every cell. A pilot retrained the release recipe to check that the pipeline reproduces the released adapter. The pilot changed no setting.

## Evaluation sets

| Set | Role | Notes |
|---|---|---|
| `v1_test` | Familiar regression check | 400 notes, 100 patients. Inspected repeatedly in earlier phases. |
| `v1_ood` | Earlier unfamiliar regression check | 400 notes, 100 patients. Inspected repeatedly in earlier phases. |
| `v2_validation` | Development only | Familiar symptoms and wording. |
| `v2_dev` | Development only | Unfamiliar symptoms (pool C) and wording (W_C). |
| `v2_sealed` | **Final test, opened once** | Cells A_WA, A_WB, B_WA and B_WB with 125 cases each, a `style` block with an unseen source style (125) and a `mixed` block of sentences with two differently labelled facts (100). One draft per case. |

Symptom pools A, B and C share no concepts. In the cell names, A means familiar symptoms and B unfamiliar ones; W_A means familiar wording and W_B unfamiliar wording. The data manifest records file hashes, seeds, pools and wording families. The sealed file's hash is listed below. All 13 models are run on the sealed test once, with the settings above.

## Scoring

**Common task.** The app splits each draft with `contract.split_sentences`, and every system is scored against the same gold label per sentence.
- For a copy-v1 reply, labels are matched by exact sentence text. The strict rule applies: a reply that fails the schema or the exact coverage check gets "missing" for every sentence.
- For an ids-v2 reply, `contract.parse_ids` must accept it. Otherwise every sentence is "missing".
- There is no fuzzy or paraphrase matching.

**Original rules.** On `v1_test` and `v1_ood`, copy-v1 models are also scored under the original Phase 6 rules, and those numbers are kept separate.

**Reported for every set and cell, as raw counts with denominators:**
- attempts, valid output and exact coverage (usable replies);
- fully correct notes, counting every attempt in the denominator;
- the three-way confusion matrix, with "missing" as a fourth predicted column;
- missed contradictions: gold contradicted, predicted supported or missing;
- contradictions labelled unsupported, counted separately;
- contradiction recall over all attempts;
- false alarms: gold supported, predicted unsupported or contradicted;
- conditional binary precision, recall and F1 on usable notes, reported as null when a denominator is 0.

**Mixed block.** Reported only as the share of sentences with at least one wrong fact that the model did not call supported.

**Uncertainty.**
- Paired wins and losses per case.
- A bootstrap with 10,000 resamples and seed 20261229, resampling whole cases on the sealed test and whole patients on the v1 sets.
- An exact McNemar test where there is one note per case.

**Separating format from judgement.** Usable-output rates are reported separately from label accuracy. Label accuracy is also reported on sentences where both compared systems returned a label.

**Effects reported on the pooled unfamiliar sealed cells (A_WB, B_WA and B_WB):**
- Format: ids-v2 minus copy-v1, once on v1 data and once on v2 data.
- Data: v2 minus v1, once for each format.
- Both are reported for seed 42 with confidence intervals and as the range across the three seeds.

## Release criteria for the candidate against the release, on the sealed test

The candidate is promoted only if **all** of these hold:

1. **Unfamiliar gain.** On the pooled unfamiliar cells, the share of fully correct notes is at least 10 points higher. The 95% bootstrap lower bound must be above 0, and the exact McNemar p must be below 0.05.
2. **Familiar accuracy holds.** On A_WA, the lower bound of the change in fully correct notes is above −3 points.
3. **Contradiction detection holds.** On A_WA and on the pooled unfamiliar cells, the lower bound of the change in contradiction recall over all attempts is above −3 points.
4. **False alarms stay low.** On A_WA and on the pooled unfamiliar cells, the upper bound of the rise in false alarms is at most 2 points.
5. **Valid output.** In every sealed cell, `contract.parse_ids` accepts at least 98% of the candidate's replies.
6. **No cell collapses.** No sealed cell, including `style`, is more than 5 points worse on fully correct notes.
7. **Beats a simple rule.** The candidate's share of fully correct notes on the pooled unfamiliar cells is above the concept-rule baseline (point estimate). The concept rule is a stronger shortcut than the keyword-and-polarity rule.
8. **Seeds agree.** Seeds 43 and 44 of the candidate configuration also beat the release on pooled unfamiliar fully correct notes. Otherwise the verdict is inconclusive.
9. **Hosted parity before any public release.** The Modal PyTorch path must match the Mac MLX path on the labels of 100 fixed synthetic notes. This requires a deployment, which needs the owner's approval, so until then the result can be at most "promote locally, release pending".

If a confidence interval straddles a threshold, the verdict is **inconclusive** and the release stays as it is. A drop of more than 5 points on `v1_test` must be discussed before any promotion, even though that set is not fresh.

## What will not happen after the sealed test is opened

- No rerunning the sealed test with different settings.
- No choosing a different candidate, seed or budget.
- No changing these thresholds.

If a scoring bug is found, both the original and the corrected numbers will be reported, with an explanation.

## Data fingerprints

These were recorded from `data/v2/manifest.json` before commit. The master seed is 82026. Rebuilding with `python -m groundwork.data.build_v2` reproduces every file byte for byte.

| File | SHA-256 |
|---|---|
| `data/v2/manifest.json` | `dd69af88683393de6dc314983fed995ff54695cbe523e38946a20e6571a62d61` |
| `data/v2/train.jsonl`, 3,000 rows | `03a9861d571531374db0f068c5b96bf87161395d7890a5b24499f5a4cd552e7a` |
| `data/v2/validation.jsonl`, 200 rows | `68e24bb8cf897c0d95d6a01cf20254ec46fc09864250878cf1a3328ddbe99a22` |
| `data/v2/dev_unfamiliar.jsonl`, 150 rows | `072a5eb29cf930f0bcbbe37f96dcca54ddcc3c121740e80d2a496e479518d2bc` |
| `data/v2/sealed/test.jsonl`, 725 rows | `21ba05d8d8665bee19bcaaec71682cab7b6cd59367550c2ea90de16218df3532` |

### Data notes fixed before any model sees the new data

- **What "familiar" means in the sealed set.** In "familiar" sealed cells (A_WA, B_WA, `style` and `mixed`), each sentence comes from a held-out 30% of familiar wording frames. A frame is a template combined with a concept and its surface form. No sealed sentence appears in training, validation or development, so these sentences are new combinations of familiar templates and symptoms, not exact repeats.
- **Label checker.** An independent parser in `labels.py` re-derives every label from the rendered text and agrees on all 4,075 rows (15,880 sentences).
- **Rule baselines.** These are recorded in the manifest. Criterion 7 uses the stronger **concept rule**, which matches synonyms but ignores numbers, sides, durations and trends. On the unfamiliar sealed cells its fully correct rates are 0.648 (A_WB), 0.496 (B_WA) and 0.584 (B_WB). The keyword rule scores 0.176, 0.248 and 0.296.
- **Mixed rows.** These are left out of fully correct counts and are reported only as flag rates.
