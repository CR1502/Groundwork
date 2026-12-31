# Phase 10 pre-registration

This file fixes the questions, models, data, training recipe, checkpoint rule, measures and release rules **before any Phase 10 model is trained and before any model sees the new sealed test**. The generation script refuses to open the new sealed test until this file is committed without local changes. Any later change must be added as a dated amendment at the end, with the reason. These are synthetic experiments. Nothing here is evidence of clinical safety.

## Why this phase exists

Phase 9 ([results](phase9.md)) did not promote its candidate. Three problems remained:
- **Numbered-list sources.** Every model that returns sentence numbers labelled a numbered source's lines instead of the note's sentences on most numbered notes. Its candidate gave valid replies for only 23 of 250.
- **Unstable runs.** One of three seeds lost most of its contradiction detection, and the configuration's effect changed sign across seeds.
- **Old wording.** Two of three seeds missed most contradictions written as "The patient denies X" on the old test.

A post-hoc check ([phase10_diagnostic.json](phase10_diagnostic.json)) reran the three Phase 9 seeds on the already-opened numbered sealed notes. Valid replies rose from 23–56 of 250 to 207–238 when the list numbers became letters, and to 249–250 when the markers were removed. So the source's list markers cause the failure, mostly through their numbers.

## Questions

1. **Release.** Should the pre-named candidate replace the released adapter?
2. **Normalisation alone.** With no retraining, does removing list markers from the source improve the Phase 9 candidate on the new sealed test?
3. **Stability.** Across five seeds, how far apart are the results, compared with Phase 9's three seeds?
4. **Old wording.** Does every seed keep the old familiar test's contradictions?

## What changes

**A new answer contract, ids-v3.** The reply format and parser are the same as ids-v2, and so is the system prompt. Before the prompt is built, the server removes the enumeration markers from every *run* of list lines in the source:
- A run is two or more consecutive lines that each start with a marker of the same scheme, with values that increase by one from line to line.
- Schemes: `1.` `1)` `(1)` `#1`; `a.` `a)` `(a)`; `A.` `A)`; roman numerals `i.` `i)` `(i)` up to xx, in lower or upper case.
- Only the marker and the space after it are removed. Numbers inside a line, single numbered lines, bullets and word-prefixed numbers such as "Problem 1:" are left unchanged.

The app does not register ids-v3. Selecting it is refused, as for ids-v2.

**Training data v4.** It contains:
- the 3,000 v3 training rows, which keep the four source styles: narrative, field list, question-and-answer and bullets;
- 600 rows from the original v1 training data: 150 whole patients with four drafts each, chosen with the master seed.

Validation is the 200 v3 validation rows plus 48 v1 validation rows from 12 whole patients.

**A steadier recipe.** The LoRA settings are unchanged: rank 8, scale 20, dropout 0, the last 16 layers, Adam, batch size 1, answer-only loss and a maximum length of 512. What changes:
- **Length:** 1,200 updates instead of 400.
- **Learning rate:** it rises linearly from 0 to 0.0001 over the first 50 updates, then follows a cosine decay towards 0.00001. MLX reads the schedule before it counts the update, so update 1 runs at a rate of 0 and update 51 at the peak. The rate used by every update is recorded in each run's report.
- **Checkpoints:** saved at updates 400, 600, 800, 1,000 and 1,200.
- **Which checkpoint is used:** the one with the lowest validation loss over the whole validation set. If two tie, the later one is used. This rule is fixed here, before any run.

## Models

| Name | Contract | Training data | Updates | Seeds | Role |
|---|---|---|---:|---|---|
| Release | copy-v1 | v1 | 200 | 42 | Reference for release rules |
| `copy-v1_v2_400_s42` (Phase 8) | copy-v1 | v2 | 400 | 42 | False-alarm comparator (rule 4) |
| `ids-v2_v2_400_s42` (Phase 8 candidate) | ids-v2 | v2 | 400 | 42 | Reference for rule 6 on `v2_sealed` |
| `ids-v2_v3_400_s42` (Phase 9 candidate) | ids-v2 | v3 | 400 | 42 | Question 2, with its own prompt |
| `ids-v2_v3_400_s42@ids-v3` | ids-v3 prompt on the Phase 9 adapter | v3 | 400 | 42 | Question 2, normalisation alone |
| `ids-v3_v4_1200` (new) | ids-v3 | v4 | 1,200, best checkpoint | 42, 43, 44, 45, 46 | Phase 10 runs |

**Release candidate:** `ids-v3_v4_1200_s42`, decided now. If it fails, no other configuration, seed or checkpoint is promoted in Phase 10.

## Evaluation sets

| Set | Role | Notes |
|---|---|---|
| `v4_sealed` | **Final test, opened once** | 750 new cases in six cells of 125, one draft each. Three source styles appear in neither training nor development: `paren_list` ("1) …" lines, which the normaliser handles), `problem_list` ("Problem 1: …" lines, which it **deliberately does not** handle) and `shorthand` (compact text with many numbers and no list markers). Each style has a familiar cell (pool A, wording W_A, held-out frames) and an unfamiliar cell (pool B, wording W_B). |
| `v3_sealed` | Development and regression, **opened in Phase 9** | Includes the 250 numbered-list notes. |
| `v2_sealed` | Regression only, **opened in Phases 8 and 9** | Candidate only. |
| `v4_validation`, `v3_dev`, `v3_dev_style` | Development only | |
| `v1_test` | Regression only | All new seeds. |
| `v1_ood` | Regression only | Candidate only. |

**Who runs what.** Each model and set is run once with greedy decoding, up to 512 answer tokens and batches of eight.
- **The five new models:** `v4_sealed`, `v3_sealed`, `v4_validation`, `v3_dev`, `v3_dev_style` and `v1_test`.
- **The candidate also runs:** `v2_sealed` and `v1_ood`.
- **The release, the false-alarm comparator and both Phase 9 candidate prompts:** `v4_sealed` only.
- **Reused, not rerun:**
  - The Phase 8 candidate's replies on `v2_sealed` and the release's replies on `v1_test` are read from the saved Phase 8 outputs, as in Phase 9. Every batch is checked against its saved run key, which was computed from the model files when the replies were generated, and against the data rows. The adapter files are not hashed again.
  - Phase 9's three-seed figures for question 3 are read from the committed [phase9.json](phase9.json).

## Scoring

Scoring is unchanged from Phase 9:
- **Common task.** Every system is scored on the same per-sentence answer key, with exact matching. A reply that fails the strict parser gets "missing" for every sentence.
- **Raw counts with denominators** for every set and cell:
  - attempts, valid output and usable replies;
  - fully correct notes over all attempts;
  - the confusion matrix;
  - contradiction recall;
  - false alarms;
  - binary precision, recall and F1 on usable notes.
- **Uncertainty.**
  - Paired bootstrap, resampling whole cases, with 10,000 resamples and seed 20261229.
  - Exact McNemar test.

**Question 2.** `ids-v2_v3_400_s42@ids-v3` is compared with `ids-v2_v3_400_s42` on usable replies and fully correct notes. The comparison is made on all of `v4_sealed`, on each style and on each pool, with bootstrap intervals and McNemar.

**Question 3.** For each of the five seeds, the following are reported with their range:
- pooled-unfamiliar fully correct on `v4_sealed`;
- fully correct on `v1_test`;
- fully correct on `v3_dev`.

Phase 9's three-seed ranges are reported beside them. Phase 9's seeds were not run on `v4_sealed`, so its sealed figure is pooled-unfamiliar fully correct on its own sealed test, `v3_sealed` (table and numbered B_WB cells).

**Question 4.** For each seed, fully correct notes and contradiction recall on `v1_test`.

Questions 2 to 4 are measured effects, not release gates.

## Release criteria for the candidate, on `v4_sealed` unless stated

Familiar means the three A_WA cells pooled, and unfamiliar means the three B_WB cells pooled. The candidate is promoted only if **all** of these hold. Rules 1 to 9 are Phase 9's rules applied to the new sets. Rule 10 is new and can only make promotion harder.

1. **Unfamiliar gain.** On the unfamiliar pool, the share of fully correct notes is at least 10 points higher than the release's. The 95% bootstrap lower bound is above 0, and the exact McNemar p is below 0.05.
2. **Familiar accuracy holds.** On the familiar pool, the lower bound of the change in fully correct notes against the release is above −3 points.
3. **Contradiction detection holds.** On both pools, the lower bound of the change in contradiction recall against the release is above −3 points.
4. **False alarms stay low.**
   - The comparator is `copy-v1_v2_400_s42`, and the comparison counts gold-supported sentences where both systems returned a label.
   - On each pool, the upper bound of the candidate's false-alarm rate minus the comparator's must be at most 2 points.
   - If there are no such sentences, the result is inconclusive.
5. **Valid output.** `contract.parse_ids` accepts at least 98% of the candidate's replies in every cell of `v4_sealed`, including both `problem_list` cells, and in every cell of `v2_sealed`.
6. **No cell collapses.**
   - No `v4_sealed` cell is more than 5 points worse than the release on fully correct notes.
   - No `v2_sealed` cell (A_WA, A_WB, B_WA, B_WB and `style`) is more than 5 points worse than the Phase 8 candidate.
7. **Beats a simple rule.** The candidate's share of fully correct notes on the unfamiliar pool is above the concept-rule baseline from the v4 manifest (point estimate).
8. **Seeds agree.** Seeds 43, 44, 45 and 46 also beat the release on fully correct notes in the unfamiliar pool. Otherwise the verdict is inconclusive.
9. **Hosted parity before any public release.**
   - The Modal PyTorch path must match the Mac MLX path on the labels of 100 fixed synthetic notes.
   - This needs a deployment, which needs the owner's approval.
   - Until then, the best possible result is "promote locally, release pending".
10. **Stable across seeds (new).** Across seeds 42–46, both must hold on point estimates. Otherwise do not promote.
    - The pooled-unfamiliar fully correct rates span at most 15 points.
    - Every seed's pooled-unfamiliar contradiction recall is within 15 points of the candidate's.

Where a pass needs an interval to clear a threshold and the interval straddles it, the verdict is **inconclusive**, and the release stays as it is. A drop of more than 5 points on `v1_test` against the release must be discussed before any promotion. It does not gate, because that set is not fresh, and the v1 rows now in training come from the same templates.

## What will not happen after the sealed test is opened

- No rerunning the sealed test with different settings.
- No choosing a different candidate, seed, checkpoint, budget, schedule or data mix.
- No changing the normaliser's schemes.
- No changing these thresholds.

If a scoring bug is found, both the original and the corrected numbers will be reported, with an explanation.

## Data fingerprints

The contract and training runner (`0fa3733`), the data builder (`644ff99`) and the generation and scoring code (`2ec1a4a`, which implements the rules above) were committed before this file. These fingerprints were recorded from `data/v4/manifest.json` before this file was committed. The master seed is 82026. Rebuilding with `python -m groundwork.data.build_v4` reproduces every file byte for byte. Rebuilding v2 and v3 still reproduces their data files.

| File | SHA-256 |
|---|---|
| `data/v4/manifest.json` | `2567a8c44fd36425cb2b4c957ff79bee4f03e8e594061e1bd8cb7327be0e940d` |
| `data/v4/train.jsonl`, 3,600 rows | `8d2b7564ccedea521deaabaab3f204302da930c33ef01d50b461b6249fde0904` |
| `data/v4/validation.jsonl`, 248 rows | `64c9eac72cc98cab1913503561d8811f15f980fa5303c1c962d7a98e576a2518` |
| `data/v4/sealed/test.jsonl`, 750 rows | `f64516a12d77dab419fbb6c1a196110abdc0638d202a572c343ad0bdfb106601` |
| `data/v3/manifest.json` (development sets) | `fdcbb35332c49a820e68c2a473449ea82041afeaa432fa8898bba45bf5395cbd` |
| `data/v2/sealed/test.jsonl` | `21ba05d8d8665bee19bcaaec71682cab7b6cd59367550c2ea90de16218df3532` |
| `data/splits/test.jsonl` (v1_test) | `3a41f0fd31703ce2e3f234fb623e2577dd4f01ac1eca75a9ca526221c45978ea` |
| `data/ood/test.jsonl` (v1_ood) | `155a66136bb6a709184fd03eafeb7ac1525d7cbecb4eaea68dd8f0dcab093fe4` |

Rule baselines on `v4_sealed`, as fully correct notes out of 125. Rule 7 uses the concept rule.

| Cell | Concept rule | Keyword rule |
|---|---:|---:|
| `paren_list_A_WA` | 69 | 13 |
| `paren_list_B_WB` | 81 | 22 |
| `problem_list_A_WA` | 81 | 21 |
| `problem_list_B_WB` | 72 | 10 |
| `shorthand_A_WA` | 86 | 15 |
| `shorthand_B_WB` | 79 | 15 |

**Thresholds.**
- **Rule 7:** the candidate must fully check **more than 232 of the 375** unfamiliar notes (61.87%). The comparison uses exact counts.
- **Concept rule on the familiar pool:** 236 of 375.

**Data checks.**
- **Label checker:** its agreement is 1.0 on 4,750 rows (18,423 sentences).
- **Prompt lengths:** the longest ids-v3 training example is 392 tokens and the longest evaluation prompt is 348 tokens. Both include the instruction that turns off thinking, and both are under the 512-token limit.
- **Normaliser on `v4_sealed`:** it removes the markers from all 250 `paren_list` sources and leaves all 500 `problem_list` and `shorthand` sources unchanged.

### Data notes fixed before any model sees the new data

- **Held-out wording.** Each new sealed style has its own item wording and line labels.
  - **How it is checked.** A test compares every built sealed source with every training and validation source, the old v1 rows included. An independent review repeated the scan and found no shared phrase of two or more words, apart from symptom names.
  - **Single words shared on purpose:**
    - "Problem": the bullets training label "Main problem:" and `problem_list`'s "Problem 1:";
    - "side": question-and-answer training uses "right side", and `paren_list` uses "side right";
    - "years": `paren_list` uses "Years lived", and the opened v3 table style uses "Age in years".
  - **The two list styles are related.** `paren_list` and `problem_list` both write attributes as "side" and "duration", so they are less different from each other than from training.
- **Held-out sentences.** The added v1 rows use some draft templates that earlier phases held out for familiar sealed cells. Those templates are excluded from the new sealed drafts. A test checks that no familiar sealed draft sentence or template occurs in the training or validation notes. An independent review confirmed this for all 1,272 familiar sealed sentences.
- **Labels.** Independent reviewers hand-checked 49 sealed sentences across the six cells, 12 of them after the last `paren_list` change. Every gold label was correct.
- **Rebuilds.** Rebuilding v2 and v3 still reproduces their data files byte for byte. Their manifests' source-code hashes change by design. The renderer and label checker gained new styles, and the v2 row builder gained an optional template filter that does not change its output.

## Amendment, 2026-12-31: four scoring and gate fixes before any model reply existed

After this file was committed (`e4554d0`, 00:39), the final code review's remaining findings were fixed in commit `e081000` (00:53), with the owner's approval. Seed 42 had started training at 00:40. No model had replied to any set, and the sealed test was unopened. The training code and data did not change. The fixes:
- **Whole-set summary on mixed sets.** Rows without a cell were scored under the cell name "all", which replaced the whole-set summary of the same name. Only `v4_validation` mixes rows with and without cells, so its whole-set summary would have counted only the 48 v1 rows instead of all 248. Those rows are now reported as `no_cell`. Rules 1 to 10 and questions 2 to 4 never read this summary.
- **Training data check.** Scoring now also checks the training-file hash each Phase 10 run recorded against `data/v4/train.jsonl` in the table above. A mismatch gives "do not promote", like any other data mismatch.
- **Sealed gate.** The generation script now opens `v4_sealed` only for the nine models this file runs on it: the release, `copy-v1_v2_400_s42`, `ids-v2_v3_400_s42`, `ids-v2_v3_400_s42@ids-v3` and `ids-v3_v4_1200_s42` to `s46`.
- **Comments.** Two stale comments saying the manifest hash was not yet pinned were removed.

The release rules, thresholds, candidate, models, sets and training recipe are unchanged.
