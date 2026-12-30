# Phase 9 pre-registration

This file fixes the questions, models, data, measures and release rules **before any Phase 9 model is trained and before any model sees the new sealed test**. The generation script refuses to touch either sealed set until this file is committed without local changes. Any change after that point must be added as a dated amendment at the end, with the reason. These are synthetic experiments. Nothing here is evidence of clinical safety.

## Why this phase exists

The Phase 8 candidate (`ids-v2 / v2 / 400 / seed 42`) gave a valid reply for only 104 of 125 sealed notes whose source used an unseen question-and-answer style. In 12 replies it labelled sentence numbers that did not exist, and in 9 it repeated numbers until it hit the length limit. Its training sources used only two styles, narrative and field list. Phase 9 tests whether training on an even mix of source styles removes that failure. Every other part of the training data is left unchanged.

## Questions

1. **Style.** With the same cases, drafts, labels, format, recipe and budget, does training on four source styles instead of two improve results on source styles that appear in neither training nor development?
2. **Release.** Should the pre-named candidate replace the released adapter?

## What changes, and what does not

The v3 training data uses the same 3,000 v2 training cases, drafts and labels, in the same order. Only the source text is re-rendered. Each case's style is drawn evenly from:
- `narrative`;
- `fields`;
- `qa`;
- `bullets` (new).

The validation set (200) and the unfamiliar development set (150) are re-rendered the same way. A test checks that every draft, label and case ID equals its v2 counterpart.

Two kinds of style are kept out of training:
- **Development only:** `sections`, headed SUBJECTIVE and OBJECTIVE blocks.
- **Sealed test only:** `table`, a pipe table, and `numbered`, a numbered list. The numbered list is chosen on purpose: its line numbers look like the sentence numbers the model must return.

## Models

All runs reuse the Phase 8 recipe:
- Qwen3-1.7B BF16 base, with thinking disabled.
- LoRA rank 8, scale 20, dropout 0, on the last 16 layers.
- Adam at a learning rate of 0.0001, batch size 1, answer-only loss, maximum sequence length 512.
- Evaluation uses greedy decoding with up to 512 answer tokens, in batches of eight.

| Name | Contract | Training data | Updates | Seeds | Role |
|---|---|---|---:|---|---|
| Release | copy-v1 | v1 | 200 | 42 | Reference for release rules |
| `ids-v2_v2_400` (Phase 8) | ids-v2 | v2, two styles | 400 | 42, 43, 44 | Matched baseline for question 1 |
| `copy-v1_v2_400_s42` (Phase 8) | copy-v1 | v2, two styles | 400 | 42 | False-alarm comparator (rule 4) |
| `ids-v2_v3_400` (new) | ids-v2 | v3, four styles | 400 | 42, 43, 44 | Phase 9 runs |

**Release candidate:** `ids-v2_v3_400_s42`, decided now. If it fails, no other configuration gets promoted in Phase 9, even one that scores better.

The Phase 8 adapters are used as they are. They are not retrained.

## Evaluation sets

| Set | Role | Notes |
|---|---|---|
| `v3_sealed` | **Final test, opened once** | 500 new cases in four cells of 125, one draft each. `table_A_WA` and `numbered_A_WA` use familiar symptoms (pool A) and familiar wording (W_A) from held-out frames. `table_B_WB` and `numbered_B_WB` use unfamiliar symptoms (pool B) and unfamiliar wording (W_B). |
| `v2_sealed` | Regression only, **already opened in Phase 8** | The 725-note Phase 8 sealed test, unchanged. Its `style` cell is no longer an unseen style for the Phase 9 models, because question-and-answer is now in training. |
| `v3_dev_style` | Development only | 150 new pool A / W_A cases in the `sections` style. |
| `v3_validation`, `v3_dev` | Development only | The v2 validation and unfamiliar development cases, re-rendered. |
| `v1_test`, `v1_ood` | Regression only | The original sets, inspected repeatedly in earlier phases. |

The new cases are drawn with the v2 sampler and master seed. The v2 cells come first in their original order and the new cells are appended. So every v2 case is unchanged, and every new case differs from every v2 case. Rebuilding the v2 sealed cells inside the v3 build reproduces the Phase 8 sealed file hash. That build check does not write or read the Phase 8 file.

**Who runs what.**
- New models: `v1_test`, `v1_ood`, `v3_validation`, `v3_dev`, `v3_dev_style`, `v2_sealed` and `v3_sealed`.
- The release, the three matched Phase 8 models and `copy-v1_v2_400_s42`: `v3_dev_style` and `v3_sealed`.
- Each model and set is run once with the settings above.

## Scoring

Scoring is unchanged from Phase 8:
- **Common task.** The app splits each draft with `contract.split_sentences`, and every system is scored against the same gold label per sentence. Matching is exact: a reply that fails the strict parser or schema gets "missing" for every sentence.
- **What is reported**, as raw counts with denominators, for every set and cell:
  - attempts, valid output and usable replies;
  - fully correct notes (every attempt counts in the denominator);
  - the confusion matrix with a "missing" column;
  - missed contradictions;
  - contradiction recall over all attempts;
  - false alarms over all attempts;
  - binary precision, recall and F1 on usable notes.
- **Uncertainty.**
  - Paired wins and losses.
  - A bootstrap with 10,000 resamples and seed 20261229, resampling whole cases on the sealed sets and whole patients on the v1 sets.
  - An exact McNemar test.
- **Format and judgement are kept apart.** Usable-output rates are reported separately from label accuracy. Accuracy is also reported on the sentences where both compared systems returned a label.

**Question 1, the style effect.** For each seed, `ids-v2_v3_400_sN` is compared with `ids-v2_v2_400_sN`. The measures are usable replies and fully correct notes:
- on all of `v3_sealed`;
- on each style (`table`, `numbered`);
- on each pool (familiar, unfamiliar);
- on `v3_dev_style`.

Seed 42 gets bootstrap intervals and McNemar. The other seeds are reported as the range across seeds. Question 1 is a measured effect, not a release gate.

## Release criteria for the candidate, on `v3_sealed` unless stated

On `v3_sealed`, familiar means `table_A_WA` and `numbered_A_WA` pooled, and unfamiliar means `table_B_WB` and `numbered_B_WB` pooled. The candidate is promoted only if **all** of these hold:

1. **Unfamiliar gain.** On the unfamiliar pool, the share of fully correct notes is at least 10 points higher than the release's. The 95% bootstrap lower bound is above 0, and the exact McNemar p is below 0.05.
2. **Familiar accuracy holds.** On the familiar pool, the lower bound of the change in fully correct notes against the release is above −3 points.
3. **Contradiction detection holds.** On both pools, the lower bound of the change in contradiction recall against the release is above −3 points.
4. **False alarms stay low (changed from Phase 8).** The comparator is `copy-v1_v2_400_s42`, not the release. The comparison counts gold-supported sentences where both systems returned a label. On each pool, the upper bound of the candidate's false-alarm rate minus the comparator's is at most 2 points. If there are no such sentences, the result is inconclusive. The all-attempts false-alarm rate against the release is reported but does not gate.
5. **Valid output.** `contract.parse_ids` accepts at least 98% of the candidate's replies in every cell of `v3_sealed` **and** in every cell of `v2_sealed`, including `style` and `mixed`.
6. **No cell collapses.**
   - No `v3_sealed` cell is more than 5 points worse than the release on fully correct notes.
   - No `v2_sealed` cell (A_WA, A_WB, B_WA, B_WB and `style`) is more than 5 points worse than the Phase 8 candidate, `ids-v2_v2_400_s42`.
7. **Beats a simple rule.** The candidate's share of fully correct notes on the unfamiliar pool is above the concept-rule baseline from the v3 manifest (point estimate).
8. **Seeds agree.** Seeds 43 and 44 of the candidate configuration also beat the release on fully correct notes in the unfamiliar pool. Otherwise the verdict is inconclusive.
9. **Hosted parity before any public release.** The Modal PyTorch path must match the Mac MLX path on the labels of 100 fixed synthetic notes. This needs a deployment, which needs the owner's approval. Until then, the result can be at most "promote locally, release pending".

Where a pass needs an interval to clear a threshold and the interval straddles it, the verdict is **inconclusive** and the release stays as it is. A drop of more than 5 points on `v1_test` against the release must be discussed before any promotion. It does not gate, because that set is not fresh. The Phase 8 candidate already showed an 11.75-point drop there, and Phase 9 does not try to fix it.

### Why rule 4 changed, and why the change is fair

In Phase 8 the release returned a usable reply for 1 of 725 sealed notes, so its false-alarm rate of 0 came from silence, not accuracy. Rule 4 compared the candidate with that silence and failed. The Phase 8 report, published before any Phase 9 data existed, named the fix: compare against a system that answers. The best choice is the matched `copy-v1 / v2` model.

Two safeguards keep the fix from becoming the same problem in reverse:
- The comparison counts only sentences where both systems gave a label, so silence cannot make either side look better.
- The 2-point limit is unchanged.

The owner approved this change on 2026-12-30, before the v3 data was built.

## What will not happen after the sealed test is opened

- No rerunning either sealed set with different settings.
- No choosing a different candidate, seed, budget or style mix.
- No changing these thresholds.

If a scoring bug is found, both the original and the corrected numbers will be reported, with an explanation.

## Data fingerprints

The data builder and the scoring code (`src/groundwork/evaluation/phase9.py`, which implements the rules above) were committed in `4b598ba` and `9d65604`, before this file. These fingerprints were recorded from `data/v3/manifest.json` before this file was committed. The master seed is 82026. Rebuilding with `python -m groundwork.data.build_v3` reproduces every file byte for byte, and `python -m groundwork.data.build_v2` still reproduces every v2 file.

| File | SHA-256 |
|---|---|
| `data/v3/manifest.json` | `fdcbb35332c49a820e68c2a473449ea82041afeaa432fa8898bba45bf5395cbd` |
| `data/v3/dev_style.jsonl`, 150 rows | `8939c3bbc2487cfd9cd3325b71c774c4511517e780a88c07c89c5e290b3378e1` |
| `data/v3/dev_unfamiliar.jsonl`, 150 rows | `37bd795bf77e4af80e39e2c10d70c628e00d144ee5191df12a68ea62cae83743` |
| `data/v3/sealed/test.jsonl`, 500 rows | `532bf40f834aef91b5a2f10c4631cdea9ecc73280b7129d436f97a2e3caf14c7` |
| `data/v3/train.jsonl`, 3,000 rows | `e445a2673670149c0ebae013d1c00d7605f4f294ac16d4aab422489bcbc8d62b` |
| `data/v3/validation.jsonl`, 200 rows | `1b14f439920b7920f50a17d2f9168b42326a79798a0122be2a4f0a090f33d296` |
| `data/v2/sealed/test.jsonl` (regression, regenerated inside the v3 build) | `21ba05d8d8665bee19bcaaec71682cab7b6cd59367550c2ea90de16218df3532` |

Rule baselines on `v3_sealed`, as fully correct rates. Criterion 7 uses the concept rule.

| Cell | Concept rule | Keyword rule |
|---|---:|---:|
| `table_A_WA` | 0.648 | 0.208 |
| `numbered_A_WA` | 0.64 | 0.184 |
| `table_B_WB` | 0.6 | 0.24 |
| `numbered_B_WB` | 0.624 | 0.288 |

The concept-rule threshold for criterion 7 on the unfamiliar pool is 0.612. Label checker agreement is 1.0 on 4,000 rows (15,632 sentences). The longest training example is 392 tokens for ids-v2.

### Data notes fixed before any model sees the new data

- **What is new in `v3_sealed`.** The cases and both source styles are new. The draft sentences are not entirely new: they use the same wording families and symptom pools as the Phase 8 sealed cells, so many draft sentence strings also occur in the already-opened `v2_sealed` test. No model has trained on `v2_sealed`, so this is not leakage into training. It does mean the fresh part of this test is mainly the source side, which is what Phase 9 is about.
- **Held-out wording.** The `table` and `numbered` styles have their own item wording, not shared with any training style. A test checks that no sealed source line, with its number or table markup removed, equals a segment or item of a training-style source for the same case.
- **Label checker.** An independent parser in `labels.py` reads each style's grammar and re-derives every label from the rendered text. A reviewer also hand-checked 45 sentences across the four new styles, and all 45 gold labels were correct.

## Amendment, 2026-12-30: scoring code completed before any sealed reply existed

After this file was committed (`fa86ce3`, 13:29), a final code review found that the scoring code gave bootstrap intervals and McNemar tests only for fully correct notes. The Questions section above promises them for usable replies too. Commit `c429d6c` (13:45) fixed that and changed nothing in the rules. It added:
- seed-42 intervals and McNemar for usable replies, with the range across seeds, for every grouping that question 1 lists;
- a check that the data on disk matches the fingerprints above, which turns any mismatch into "do not promote";
- a verdict that is computed whenever every input it reads exists.

The release rules, thresholds, candidate, models and sets are unchanged. The first model reply on `v3_sealed` was written at 13:52, after `c429d6c`, and no reply was scored before this amendment was committed. This file was not edited while generation ran, because the generation script checks it before each run.
