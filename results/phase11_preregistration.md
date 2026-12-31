# Phase 11 pre-registration

This file fixes the questions, models, data, training recipe, checkpoint and candidate selection rules, measures and release rules **before any Phase 11 model is trained and before any model sees the new sealed test**. The generation script refuses to open the new sealed test until this file is committed without local changes. Any later change must be added as a dated amendment at the end, with the reason. These are synthetic experiments. Nothing here is evidence of clinical safety.

## Why this phase exists

Phase 10 ([results](phase10.md)) did not promote its candidate. Two problems remained.

**Note IDs can be imitated by the source.** The ids-v2 and ids-v3 prompts show the note's sentences as `[1] …`, `[2] …`. Phase 10 removed numbered list markers from the source. But "Problem N:" lines, which the normaliser leaves alone, still made 22 of 1,500 replies label the source's problems instead of the note's sentences. Any numbering the normaliser does not know about can do the same.

**Seeds disagree on new layouts, and validation loss did not warn.** The five Phase 10 seeds fully checked 216 to 302 of the 375 unfamiliar sealed notes, a 22.9-point spread. The difference was mostly false alarms on unfamiliar notes: 52 to 178 of 1,001 supported sentences. All five seeds chose their last checkpoint by validation loss, and the validation set has only the training layouts.

A post-hoc look at Phase 10's saved replies, made before this file, suggests why. The opened `v3_sealed` test has layouts that are not in training. On its unfamiliar cells, the seeds ranked s42 (236 of 250), s46 (232), s43 (226), s44 (219), s45 (210). That is almost the same order as on `v4_sealed`'s unfamiliar cells: s46 (302 of 375), s42 (294), s43 (289), s44 (251), s45 (216). The wording-only development set `v3_dev` (127 to 134 of 150) did not separate them. So a development set used for choosing runs needs layouts the runs never trained on, not only new wording. This is one observation on five seeds, not a tested result.

## Questions

1. **Release.** Should the selected candidate replace the released adapter?
2. **S-labels against numbers.** On the new sealed test, does labelling note sentences S1, S2, … give more usable and fully correct replies than Phase 10's numbered prompt?
3. **Selection.** Does choosing each run's checkpoint on unseen layouts beat choosing it by validation loss, on the new sealed test?
4. **Stability.** How far apart are the five seeds on the new sealed test, compared with Phase 10's 22.9 points?
5. **Old wording.** Does every seed keep the old familiar test's accuracy and contradictions?

Questions 2 to 5 are measured effects, not release gates.

## What changes

**A new answer contract, ids-v4.**
- The note's sentences are shown as `[S1] …`, `[S2] …`. The reply is `{"claims":[{"id":"S1","label":"supported"}, …]}`.
- Each ID must be exactly the string `S` followed by the sentence number, with no leading zero, from S1 to the number of sentences. An integer ID, a lowercase `s1`, `S01` or `S 1` is refused, as are duplicates and missing sentences. Otherwise the parser is as strict as ids-v2's.
- The source is normalised exactly as in ids-v3.
- The contract lives in its own research module. The app does not know it, and selecting it is refused.
- Replies are scored by translating a valid ids-v4 reply into the equivalent ids-v2 reply. An invalid reply becomes an empty string, which always fails. The shared scorer is unchanged.

**Training.** The data and recipe are Phase 10's, unchanged:
- `data/v4/train.jsonl` (3,600 rows) and `validation.jsonl` (248 rows), pinned below;
- LoRA rank 8, scale 20, dropout 0, the last 16 layers, Adam, batch size 1, answer-only loss, maximum length 512;
- 1,200 updates, warm-up from 0 to 0.0001 over 50 updates, then cosine decay towards 0.00001;
- checkpoints at updates 400, 600, 800, 1,000 and 1,200;
- seeds 42, 43, 44, 45 and 46.

Only the contract changes. Normalising the source changes none of the 3,848 training and validation sources, which is checked by a test.

**Checkpoint selection on unseen layouts.** The validation loss of every checkpoint is still recorded, but it no longer chooses.
- **The selection set** is the 625 unfamiliar-pool notes of the two opened sealed tests:
  - `v3_sealed`: `numbered_B_WB` and `table_B_WB`, 250 notes;
  - `v4_sealed`: `paren_list_B_WB`, `problem_list_B_WB` and `shorthand_B_WB`, 375 notes.
  - No training or validation row uses these layouts.
- **Each run's checkpoint** is the one with the most fully correct notes on the selection set, under the strict parser. Ties go to fewer false alarms, then to the later update.
- **The release candidate** is the seed whose chosen checkpoint has the most fully correct notes on the selection set. Ties go to fewer false alarms, then to the lower seed.
- Both choices are made by code from the saved replies and written to `outputs/phase11/selection.json` before the new sealed test is opened. Scoring repeats the whole selection from the saved replies and gives "do not promote" if anything differs.

## The new sealed test, `v5_sealed`

750 new cases in six cells of 125, one draft each. Three layouts appear in no training, validation or selection set, and the normaliser leaves all three unchanged:
- **`bracket_list`:** every line starts `[1] `, `[2] `, …, the same marker the numbered prompt uses for note sentences.
- **`inline_list`:** one paragraph, with the findings numbered `(1) …; (2) …` inside the line.
- **`coded_list`:** finding lines coded `S1:`, `S2:`, … and vital lines `V1:`, `V2:`, …. This deliberately imitates the new S IDs, to check whether S-labels only move the problem.

Each layout has two cells:
- **Familiar (`A_WA`):** symptom pool A and wording W_A, using only sentence frames that are held out of training. The frames used by the v1 rows in training are also excluded, as in Phase 10.
- **Unfamiliar (`D_WD`):** a new symptom pool D and a new wording family W_D. These appear in no earlier dataset, so the selection set, which uses pool B and wording W_B, cannot leak into the test's unfamiliar cells.

## Models

| Name | Contract | Training data | Updates | Seeds | Role |
|---|---|---|---:|---|---|
| Release | copy-v1 | v1 | 200 | 42 | Reference for release rules |
| `copy-v1_v2_400_s42` (Phase 8) | copy-v1 | v2 | 400 | 42 | False-alarm comparator (rule 4) |
| `ids-v2_v2_400_s42` (Phase 8 candidate) | ids-v2 | v2 | 400 | 42 | Reference for rule 6 on `v2_sealed` |
| `ids-v3_v4_1200_s42` (Phase 10 candidate) | ids-v3 | v4 | 1,200, last checkpoint | 42 | Question 2: numbered prompt |
| `ids-v4_v4_1200_s{seed}` (new) | ids-v4 | v4 | 1,200, checkpoint chosen on the selection set | 42–46 | Phase 11 runs |
| `ids-v4_v4_1200_s{seed}-c{step}` | ids-v4 | v4 | the checkpoint at `step` | 42–46 | Selection, and question 3 |

## Evaluation sets

| Set | Role | Notes |
|---|---|---|
| `v5_sealed` | **Final test, opened once** | Described above. |
| `selection` | Checkpoint and candidate choice | 625 rows of the opened `v3_sealed` and `v4_sealed`, listed above. |
| `v2_sealed` | Regression only, opened in Phases 8–10 | Candidate only. |
| `v1_test` | Regression only | All five selected runs. |
| `v1_ood` | Regression only | Candidate only. |

**Who runs what.** Each model and set is run once with greedy decoding, up to 512 answer tokens and batches of eight.
- **All 25 checkpoints (five seeds × five updates):** `selection`.
- **The five selected runs:** `v5_sealed` and `v1_test`. The candidate also runs `v2_sealed` and `v1_ood`.
- **Each seed's validation-loss checkpoint, where it differs from the chosen one:** `v5_sealed`, for question 3. Where they are the same, the selected run's replies serve both.
- **The release, the false-alarm comparator and the Phase 10 candidate:** `v5_sealed` only.
- **Reused, not rerun:** the Phase 8 candidate's replies on `v2_sealed` and the release's replies on `v1_test` are read from the saved Phase 8 outputs, as in Phases 9 and 10. Every batch is checked against its saved run key and the data rows.

The generation script opens `v5_sealed` only for these names, and only after `selection.json` exists and each selected run's adapter matches it.

## Scoring

Scoring is unchanged from Phases 9 and 10:
- **Common task.** Every system is scored on the same per-sentence answer key, with exact matching. A reply that fails the strict parser gets "missing" for every sentence.
- **Raw counts with denominators** for every set and cell: attempts, valid output and usable replies, fully correct notes over all attempts, the confusion matrix, contradiction recall, false alarms, and binary precision, recall and F1 on usable notes.
- **Uncertainty.** Paired bootstrap, resampling whole cases, with 10,000 resamples and seed 20261229, and the exact McNemar test.

**Question 2.** The candidate is compared with `ids-v3_v4_1200_s42` on usable replies and fully correct notes. The comparison covers all of `v5_sealed`, each layout and each pool, with bootstrap intervals and McNemar. Valid output per cell is also reported for every seed.

**Question 3.** For each seed, the chosen checkpoint is compared with the validation-loss checkpoint on `v5_sealed`. The report gives the pooled-unfamiliar fully correct notes and false alarms of each, and the seed spread under each rule. The selection-set score of every checkpoint is reported.

**Question 4.** The five selected runs' pooled-unfamiliar fully correct rates on `v5_sealed`, with their range, beside Phase 10's.

**Question 5.** For each seed, fully correct notes and contradiction recall on `v1_test`.

## Release criteria for the candidate, on `v5_sealed` unless stated

Familiar means the three A_WA cells pooled, and unfamiliar means the three D_WD cells pooled. The candidate is promoted only if **all** of these hold. They are Phase 10's ten rules, unchanged except for the set, the cells and the other seeds' names.

1. **Unfamiliar gain.** On the unfamiliar pool, the share of fully correct notes is at least 10 points higher than the release's. The 95% bootstrap lower bound is above 0, and the exact McNemar p is below 0.05.
2. **Familiar accuracy holds.** On the familiar pool, the lower bound of the change in fully correct notes against the release is above −3 points.
3. **Contradiction detection holds.** On both pools, the lower bound of the change in contradiction recall against the release is above −3 points.
4. **False alarms stay low.**
   - The comparator is `copy-v1_v2_400_s42`, and the comparison counts gold-supported sentences where both systems returned a label.
   - On each pool, the upper bound of the candidate's false-alarm rate minus the comparator's must be at most 2 points.
   - If there are no such sentences, the result is inconclusive.
5. **Valid output.** The ids-v4 parser accepts at least 98% of the candidate's replies in every cell of `v5_sealed`, including both `coded_list` cells, and in every cell of `v2_sealed`.
6. **No cell collapses.**
   - No `v5_sealed` cell is more than 5 points worse than the release on fully correct notes.
   - No `v2_sealed` cell (A_WA, A_WB, B_WA, B_WB and `style`) is more than 5 points worse than the Phase 8 candidate.
7. **Beats a simple rule.** The candidate's share of fully correct notes on the unfamiliar pool is above the concept-rule baseline from the v5 manifest (point estimate).
8. **Seeds agree.** The other four selected runs also beat the release on fully correct notes in the unfamiliar pool. Otherwise the verdict is inconclusive.
9. **Hosted parity before any public release.**
   - The Modal PyTorch path must match the Mac MLX path on the labels of 100 fixed synthetic notes.
   - This needs a deployment, which needs the owner's approval.
   - Until then, the best possible result is "promote locally, release pending".
10. **Stable across seeds.** Across the five selected runs, both must hold on point estimates. Otherwise do not promote.
    - The pooled-unfamiliar fully correct rates span at most 15 points.
    - Every run's pooled-unfamiliar contradiction recall is within 15 points of the candidate's.

Where a pass needs an interval to clear a threshold and the interval straddles it, the verdict is **inconclusive**, and the release stays as it is. A drop of more than 5 points on `v1_test` against the release must be discussed before any promotion. It does not gate, because that set is not fresh, and the v1 rows in training come from the same templates.

## What will not happen after the sealed test is opened

- No rerunning the sealed test with different settings.
- No choosing a different candidate, seed, checkpoint, selection set, budget, schedule or data mix.
- No changing the contract, the parser or the normaliser.
- No changing these thresholds.

If a scoring bug is found, both the original and the corrected numbers will be reported, with an explanation.

## Data fingerprints

The following were committed before this file:
- the data builder (`263606d`);
- the contract, training runner and selection (`7de6bd9`);
- the generation and scoring code (`8354761`), which implements the rules above.

These fingerprints were recorded from `data/v5/manifest.json` before this file was committed. No Phase 11 model has been trained, and no model has seen `v5_sealed`.

The master seed is 82026. Running `python -m groundwork.data.build_v5` rebuilds `data/v5` byte for byte. Running `build_v2`, `build_v3` and `build_v4` still reproduces their data files byte for byte. Their manifests change only in the source-code hashes, by design: the vocabulary, renderer and label checker gained pool D, W_D and the three layouts.

| File | SHA-256 |
|---|---|
| `data/v5/manifest.json` | `4ce2e624ef6064a34b82896363941198018f285d8e2a86eceb219775d29061ec` |
| `data/v5/sealed/test.jsonl`, 750 rows | `b05f011af8d13531193138194bd0b0addb54741b5000867fa54b8526ec94fc63` |
| `data/v4/train.jsonl`, 3,600 rows (training) | `8d2b7564ccedea521deaabaab3f204302da930c33ef01d50b461b6249fde0904` |
| `data/v4/validation.jsonl`, 248 rows | `64c9eac72cc98cab1913503561d8811f15f980fa5303c1c962d7a98e576a2518` |
| `data/v4/manifest.json` | `2567a8c44fd36425cb2b4c957ff79bee4f03e8e594061e1bd8cb7327be0e940d` |
| `data/v4/sealed/test.jsonl` (selection set, part) | `f64516a12d77dab419fbb6c1a196110abdc0638d202a572c343ad0bdfb106601` |
| `data/v3/manifest.json` | `fdcbb35332c49a820e68c2a473449ea82041afeaa432fa8898bba45bf5395cbd` |
| `data/v3/sealed/test.jsonl` (selection set, part) | `532bf40f834aef91b5a2f10c4631cdea9ecc73280b7129d436f97a2e3caf14c7` |
| `data/v2/sealed/test.jsonl` | `21ba05d8d8665bee19bcaaec71682cab7b6cd59367550c2ea90de16218df3532` |
| `data/splits/test.jsonl` (v1_test) | `3a41f0fd31703ce2e3f234fb623e2577dd4f01ac1eca75a9ca526221c45978ea` |
| `data/ood/test.jsonl` (v1_ood) | `155a66136bb6a709184fd03eafeb7ac1525d7cbecb4eaea68dd8f0dcab093fe4` |

Rule baselines on `v5_sealed`, as fully correct notes out of 125. Rule 7 uses the concept rule.

| Cell | Concept rule | Keyword rule |
|---|---:|---:|
| `bracket_list_A_WA` | 86 | 20 |
| `bracket_list_D_WD` | 81 | 28 |
| `inline_list_A_WA` | 84 | 18 |
| `inline_list_D_WD` | 78 | 17 |
| `coded_list_A_WA` | 74 | 21 |
| `coded_list_D_WD` | 70 | 26 |

The keyword rule does not know the new layouts' negation words ("Lacking", "Lacks", "Negated"), so its numbers are not comparable with earlier phases. No rule uses it.

**Thresholds.**
- **Rule 7:** the candidate must fully check **more than 229 of the 375** unfamiliar notes (61.07%). The comparison uses exact counts.
- **Concept rule on the familiar pool:** 244 of 375.

**Data checks.**
- **Label checker:** its agreement is 1.0 on all 750 rows (2,865 sentences).
- **Prompt lengths:** the longest ids-v4 training example is 411 tokens. The longest `v5_sealed` prompts are 336 tokens for ids-v4, 323 for ids-v3 and 338 for copy-v1. All include the instruction that turns off thinking, and all are under the 512-token limit.
- **Normaliser:** it changes none of the 750 `v5_sealed` sources and none of the 3,848 training and validation sources.

### Data notes fixed before any model sees the new data

- **Pool D** has 14 symptoms: hiccups or hiccoughs; nosebleeds or epistaxis; fainting or syncope; snoring; canker sores or aphthous ulcers; excessive thirst or polydipsia; hives or urticaria; drowsiness or somnolence; easy bruising; jaundice or icterus; and four that can have a side: elbow pain, hand tingling or hand paresthesia, eyelid twitching, and ankle soreness.
- **W_D wording:**
  - "Experiencing X." and "Acknowledges X.";
  - "Asymptomatic regarding X." and "Nil X upon questioning.";
  - "X, onset N days prior." and "X persisting N days.";
  - "X, localized left.";
  - "X progressively better.";
  - "Temperature charted 38.1 °C.";
  - "Presently 45 yrs."
- **Held-out vocabulary and wording.** Tests and an independent scan found:
  - no pool D word, W_D word or layout label in any earlier data file or prompt, apart from the shared word "pain";
  - two single words used on purpose: "at" (earlier sources say "measured at") and "ago" (earlier drafts say "started … ago");
  - no two-word phrase shared with earlier sources or notes except fact values, such as "heart rate", "5 days" or "getting better". The phrase test treats these values like symptom names.
- **Held-out sentences.** No familiar sentence occurs in the training or validation notes (0 of 1,315), and no unfamiliar sentence occurs in any earlier note (0 of 1,550). Familiar sentences do repeat sentences from the earlier sealed tests. That is by design, because those cells reuse the held-out frames, and the selection set uses only unfamiliar cells.
- **Earlier layouts are never detected as new ones.** Style detection misreads none of the 12,025 earlier rows as a new layout.
- **Labels.**
  - Before the reviewer's check, the lead hand-checked one note per cell (23 sentences).
  - An independent reviewer hand-labelled 82 sentences without the checker, 66 of them in a blind random sample, covering every cell and every W_D kind. There were no disagreements with the gold labels.
  - The reviewer found one loose synonym. "Mouth ulcers" is broader than "canker sores", so it was replaced with "aphthous ulcers" before any model saw the set. This changed 65 unfamiliar sources and notes; no label changed.
  - "Hand paresthesia" for "hand tingling" was kept. It is about as loose as pool A's "rigors" for "chills", which earlier phases accepted.
