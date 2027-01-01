# Phase 11: sentence labels S1, S2 and selection on unseen layouts

**Verdict: do not promote.** The released copy-v1 adapter stays live. The candidate, `ids-v4 / v4 data / 1,200 updates / seed 42, checkpoint 800`, was chosen by code from its scores on opened notes in layouts it never trained on. It passed eight of the nine release rules that could be run:
- It fully checked 291 of 375 unfamiliar sealed notes (77.6%). The concept rule checked 229, and the release none.
- The five seeds agreed within 14.4 points, inside the 15-point limit. In Phase 10 the spread was 22.9.

One rule failed:
- **Valid output failed.** The parser accepted only 81 of 125 replies in the familiar `coded_list` cell (64.8%), and 101 to 109 in three other cells, against a floor of 98%.

**The main finding.** The new `[S1]` labels fixed sources that use the old `[1]` labels, and failed on sources that use `S1:` codes. On every rejected reply, the model labelled the source's numbered or coded lines instead of the note's sentences. The test included both layouts on purpose, to see whether new labels only move the problem. They do.

Choosing checkpoints on unseen layouts did not beat choosing them by validation loss.

All of these are synthetic experiments on a Mac with MLX. Nothing here measures the hosted demo or says anything about clinical use. The full numbers are in [phase11.json](phase11.json). The questions, models, recipe, selection rules, data fingerprints and release rules were committed in [the pre-registration](phase11_preregistration.md) before any Phase 11 model was trained. Rerunning the scoring script writes a byte-identical file.

## What was compared

| Name | Answer format | Training data | Updates | Seeds | Role |
|---|---|---|---:|---|---|
| Release | copy-v1: copy each sentence into a category | v1 | 200 | 42 | Reference for release rules |
| copy-v1 / v2 (Phase 8) | copy-v1 | v2 | 400 | 42 | False-alarm comparator for rule 4 |
| ids-v3 / v4 (Phase 10 candidate) | ids-v3: note sentences shown as `[1]`, `[2]` | v4 | 1,200, last checkpoint | 42 | Question 2 |
| **ids-v4 / v4** (new; candidate is seed 42) | ids-v4: note sentences shown as `[S1]`, `[S2]`, with the reply naming `"S1"`, `"S2"` | v4 | 1,200, checkpoint chosen on unseen layouts | 42–46 | Phase 11 runs |

**What changed from Phase 10.**
- **The labels (ids-v4).** The note's sentences are shown as `[S1] …`, `[S2] …`, and the reply names each one as the string `"S1"`, `"S2"`. The parser refuses anything else, including plain numbers. The source is cleaned of list markers exactly as in Phase 10.
- **Checkpoint choice.** Each seed still saved checkpoints at updates 400, 600, 800, 1,000 and 1,200, and validation loss was still recorded. But each seed's checkpoint was the one that fully checked the most notes in a **selection set**: 625 unfamiliar notes from the two opened sealed tests, in five layouts absent from training. The candidate was the seed whose chosen checkpoint scored best there. Code made both choices and saved them before the new sealed test was opened.
- **Training data and recipe** are Phase 10's, unchanged.

**The new sealed test.** It has 750 new cases, one draft each, in six cells of 125. The sources use three layouts that appear in no training, validation or selection set. The Phase 10 cleaner leaves all three unchanged.
- `bracket_list`: lines start `[1] `, `[2] `, the same marker the Phase 10 prompt uses for note sentences.
- `inline_list`: one paragraph with findings numbered `(1) …; (2) …` inside the line.
- `coded_list`: finding lines coded `S1:`, `S2:` and vital lines `V1:`, `V2:`. This imitates the new labels on purpose.

"Familiar" cells use symptoms and wording from training, but held-out sentence frames. "Unfamiliar" cells use a new symptom pool and a new wording family that appear in no earlier dataset.

**Scoring** is unchanged from Phases 8 to 10. Every system is scored on the same per-sentence answer key. A reply that fails the strict parser gets "missing" for every sentence and is never correct.

## Sealed test: fully correct notes over all attempts

Seed-42 counts come first, then the range across seeds 42–46 in brackets. The concept rule matches synonyms but ignores numbers, sides, durations and trends.

| Cell, of 125 | Release | copy-v1 / v2 | Phase 10 candidate (`[1]` labels) | **ids-v4 / v4** (`[S1]` labels) | Concept rule |
|---|---:|---:|---:|---:|---:|
| `bracket_list`, familiar | 0 | 44 | 50 | **88** [88–106] | 86 |
| `bracket_list`, unfamiliar | 0 | 39 | 51 | **90** [87–101] | 81 |
| `inline_list`, familiar | 0 | 48 | 102 | **103** [103–112] | 84 |
| `inline_list`, unfamiliar | 0 | 47 | 116 | **121** [104–121] | 78 |
| `coded_list`, familiar | 0 | 43 | 106 | **58** [58–90] | 74 |
| `coded_list`, unfamiliar | 0 | 42 | 116 | **80** [64–98] | 70 |
| Pooled familiar, of 375 | 0 | 135 | 258 | **249** [249–291] | 244 |
| Pooled unfamiliar, of 375 | 0 | 128 | 283 | **291** [265–319] | 229 |
| Usable replies, of 750 | 1 | 679 | 624 | **644** [644–725] | — |

The release returned valid JSON for 741 of 750 notes but rewrote the draft's sentences, for example "Pt c/o lightheadedness" as "The patient reports lightheadedness", instead of copying them. Only 1 reply covered the draft. Phases 8 to 10 found the same failure.

The candidate was the weakest of the five seeds on familiar notes and on valid output.

## Pre-registered release rules: candidate against release

The intervals come from a 10,000-resample bootstrap that resamples whole cases, with seed 20261229.

| Rule | Result | Evidence |
|---|---|---|
| 1. Unfamiliar gain of at least 10 points, lower bound above 0, McNemar p < 0.05 | pass | 0/375 → 291/375 (+77.6 points, 95% CI 73.3–81.9). McNemar p = 5.0 × 10⁻⁸⁸. |
| 2. Familiar fully correct, lower bound above −3 points | pass | 0/375 → 249/375 (+66.4, CI 61.6–71.2). |
| 3. Contradiction recall, lower bound above −3 points | pass | Familiar 0/223 → 148/223 (CI +59.3 to +73.2). Unfamiliar 0/259 → 213/259 (CI +76.8 to +87.3). |
| 4. False alarms against copy-v1 / v2, upper bound at most 2 points | pass | On supported sentences both systems labelled: familiar 20/682 → 18/682 (−0.3, CI −2.6 to +1.6); unfamiliar 50/785 → 5/785 (−5.7, CI −8.1 to −3.7). |
| 5. Valid output of at least 98% in every cell of both sealed sets | **fail** | `coded_list` familiar 81/125 (64.8%), `coded_list` unfamiliar 101/125 (80.8%), `bracket_list` unfamiliar 103/125 (82.4%), `bracket_list` familiar 109/125 (87.2%). Both `inline_list` cells 125/125. Phase 8 sealed test: 125/125 in all five whole cells and 100/100 in its mixed cell. |
| 6. No cell worse by more than 5 points | pass | New sealed cells: +46.4 to +96.8 points against the release. Phase 8 sealed cells: +14.4 to +33.6 against the Phase 8 candidate. |
| 7. Above the concept rule on pooled unfamiliar | pass | 291/375 (77.6%) against 229/375 (61.1%). |
| 8. Seeds 43–46 also beat the release | pass | 319, 298, 265 and 274 of 375, against 0. |
| 9. Hosted parity on Modal | not run | This needs an approved deployment. |
| 10. Seeds stable: unfamiliar fully correct within 15 points; each seed's unfamiliar contradiction recall within 15 points of the candidate's | pass, narrowly | Fully correct 265–319 of 375 (70.7% to 85.1%, a 14.4-point spread). Contradiction recall 70.3% to 88.8%, at most 12.0 points from the candidate's 82.2%. |
| Old familiar test (discuss if the drop exceeds 5 points) | +22.5 points | v1_test 310/400 → 400/400. Not a fair test now: v1 drafts from the same templates are in training. |

**How to read rules 1, 2, 3, 6 and 8.** They compare the candidate with a release that covered the draft for 1 of 750 notes, so passing them takes little more than giving readable answers. The copy-v1 / v2 comparator also caught none of the 482 sealed contradictions, so rule 4 says only that the candidate did not raise more false alarms. Rules 5 and 7 and the question 2 comparison below say more.

**Rule 5.** No seed would have passed it. The best seed in the `coded_list` cells, seed 43, gave valid replies for 116 and 115 of 125.

## Why replies were rejected

Every one of the candidate's 106 rejected sealed replies named more sentences than the note has. The model labelled the source's lines instead of the note's sentences:
- In `coded_list`, it labelled the source's `S1:`, `S2:` findings. In 34 replies it kept counting past them, `S5`, `S6` and on, until the 512-token limit cut the reply off.
- In `bracket_list`, it gave one label per `[1]`, `[2]` source line.

The Phase 10 candidate failed the same way on the layout that imitates its own labels: 122 of its 126 rejected replies labelled `bracket_list` source lines. It gave valid replies for all 250 `coded_list` notes.

The app's strict parser rejects these replies, so the user gets no verdict rather than a wrong one. This breakdown was made after the results were seen.

## Question 2: do S-labels beat numbered labels?

Each figure is the candidate minus the Phase 10 candidate, with the 95% CI and exact McNemar p.

| Group | Fully correct notes | Usable replies |
|---|---|---|
| Whole sealed test, 750 | 541 → 540 (−0.1 points, CI −4.0 to +3.7, p = 1.0) | 624 → 644 (+2.7, CI −0.7 to +6.0, p = 0.13) |
| `bracket_list`, 250 (imitates `[1]`) | 101 → 178 (+30.8, CI 24.4–37.6, p = 1.8 × 10⁻¹⁶) | 127 → 212 (+34.0, CI 28.0–40.0, p = 1.3 × 10⁻²³) |
| `inline_list`, 250 | 218 → 224 (+2.4, CI −1.6 to +6.4, p = 0.35) | 247 → 250 (+1.2, CI 0.0–2.8, p = 0.25) |
| `coded_list`, 250 (imitates `S1`) | 222 → 138 (−33.6, CI −40.0 to −27.2, p = 5.9 × 10⁻²¹) | 250 → 182 (−27.2, CI −32.8 to −21.6, p = 6.8 × 10⁻²¹) |
| Familiar pool, 375 | 258 → 249 (−2.4, CI −8.5 to +3.5, p = 0.48) | +1.1 (CI −4.0 to +6.1) |
| Unfamiliar pool, 375 | 283 → 291 (+2.1, CI −2.9 to +7.2, p = 0.47) | +4.3 (CI 0.0 to +8.5) |

**Answer.** Not overall. S-labels fixed sources that look like the old labels and broke sources that look like the new ones, by about the same amount. Over the whole test, the two gave the same number of fully correct notes. Any fixed label can be copied by some source.

Valid replies for every seed, of 125:

| Cell | Seed 42 | 43 | 44 | 45 | 46 |
|---|---:|---:|---:|---:|---:|
| `bracket_list`, familiar | 109 | 123 | 124 | 123 | 125 |
| `bracket_list`, unfamiliar | 103 | 121 | 120 | 120 | 124 |
| `inline_list`, both cells | 125 | 125 | 125 | 125 | 125 |
| `coded_list`, familiar | 81 | 116 | 110 | 96 | 107 |
| `coded_list`, unfamiliar | 101 | 115 | 115 | 107 | 116 |

## Question 3: does choosing checkpoints on unseen layouts help?

Each seed's chosen checkpoint against its lowest-validation-loss checkpoint, on the new sealed test's unfamiliar pool.

| Seed | Chosen update | Lowest-loss update | Fully correct, of 375 (chosen vs lowest loss) | False alarms, of 1,040 (chosen vs lowest loss) |
|---|---:|---:|---|---|
| 42 (candidate) | 800 | 1,000 | 291 vs 305 | 5 vs 5 |
| 43 | 800 | 1,000 | 319 vs 295 | 8 vs 28 |
| 44 | 1,200 | 1,200 | 298 (same) | 33 (same) |
| 45 | 1,000 | 1,200 | 265 vs 286 | 37 vs 55 |
| 46 | 1,200 | 1,200 | 274 (same) | 69 (same) |
| Spread across seeds | | | 14.4 points vs 8.3 points | |

**Answer.** No. Where the two rules chose differently, the unseen-layout rule won once and lost twice, by 11 notes in total, and it left the seeds further apart. It did choose checkpoints with the same or fewer false alarms.

**The selection set did not predict the sealed ranking.** Seeds ranked 42, 45, 43, 46, 44 on the selection set (528, 518, 517, 483 and 475 of 625). On the sealed unfamiliar pool they ranked 43, 44, 42, 46, 45. Seed 44 went from last to second, and seed 45 from second to last. This phase was motivated by the opposite observation on Phase 10's seeds: their rankings on two earlier tests nearly matched. With five seeds, neither observation is strong evidence. The selection set has no source that imitates S-labels, so it could not see the candidate's main weakness. That explanation is a **hypothesis**; it was not tested.

## Question 4: how far apart are the seeds?

| Measure | Phase 11, seeds 42–46 | Phase 10, seeds 42–46 |
|---|---|---|
| Sealed pooled unfamiliar fully correct | 77.6, 85.1, 79.5, 70.7, 73.1 (range 14.4 points) | 78.4, 77.1, 66.9, 57.6, 80.5 (range 22.9) |
| The same with lowest-loss checkpoints | 81.3, 78.7, 79.5, 76.3, 73.1 (range 8.3) | — |
| Unfamiliar false alarms | 5 to 69 of 1,040 supported sentences | 52 to 178 of 1,001 |

**Answer.** Closer than in Phase 10, and within the 15-point rule. The two phases used different sealed tests, so the comparison is indicative only.

## Question 5: does old wording hold?

Every seed fully checked 398 to 400 of 400 v1_test notes and caught all 200 contradictions. v1 drafts from the same templates are in training, so this shows the wording was kept, not that it generalises.

On v1_ood, which only the candidate runs, it scored 363 of 400, against 385 for the Phase 10 candidate and 392 for the Phase 9 candidate. The reason was not examined.

## Regression sets

| Set | Release | Candidate | Phase 10 candidate | Phase 8 candidate |
|---|---:|---:|---:|---:|
| Phase 8 sealed test, of 625 whole notes | 0* | 550 | 575 | 396 |
| Phase 8 sealed, mixed sentences flagged, of 144 | 0* | 102 | 106 | 92 |
| v1_test, of 400 | 310 | 400 | 400 | — |
| v1_ood, of 400 | — | 363 | 385 | — |

\*From the Phase 8 report; the release was not rerun on this test. The Phase 8 sealed test was opened in earlier phases, so these figures carry less weight than the new sealed test.

## Resources on this Mac

All runs were measured on an Apple M3 Pro with 18 GB of unified memory, using MLX with BF16 weights. "Serial seconds per note" is the mean over 12 single validation notes after one warm-up note. The peak training memory comes from each run's training report.

| Configuration | Answer tokens trained | Training seconds | Training peak GB | Serial seconds per note | Evaluation peak GB |
|---|---:|---:|---:|---:|---:|
| ids-v4 / v4 | 49,010–49,700 | 1,900–2,063 | 5.14 | 1.48–1.57 | 3.99 |

In batches of eight, seeds 43 to 46 answered the 750 sealed notes in 349–391 seconds. The candidate took 655 seconds, because 34 of its replies ran to the 512-token limit. The Phase 10 candidate took 337 seconds, and the two copy-v1 models 466–478 seconds. The whole run took 6 hours 52 minutes:
- training the five models;
- scoring 25 checkpoints on the 625-note selection set;
- every sealed and regression reply.

## What was learned

1. **Any fixed sentence label can be copied by a source.** `[S1]` labels fixed sources numbered `[1]` and broke sources coded `S1:`, by about the same amount. Cleaning the source and changing the labels each cover only the patterns someone thought of.
2. **The strict parser did its job.** Every reply that labelled the source instead of the note was rejected, so the app would have given no verdict rather than a wrong one.
3. **Choosing checkpoints on unseen layouts did not help.** It did no better than validation loss, and the selection set did not predict how the seeds ranked on the new test.
4. **The seeds were steadier.** They agreed within 14.4 points, against 22.9 in Phase 10. Lowest-loss checkpoints would have given 8.3.
5. **The rules made the decision again.** The candidate passed every other rule that could be run. Under the pre-registration, a model that gives no usable answer for a third of one layout's notes is not promoted.

## Proposed next steps (not run)

- **Let the program write the IDs.** The app already knows how many sentences the note has. During generation it could write `{"id":"S1","label":"` itself and let the model choose only among the three labels, then move to S2. Then a reply can never name a source line or run past the last sentence. This needs its own pre-registration, a new sealed test with imitating layouts, and the same constraint on the Modal path.
- **Keep one imitating layout in every sealed test.** Each phase so far has found a layout its own labels could not handle. A test source that copies the current labels checks this directly.
- **Choose checkpoints by validation loss again, or on a larger selection set.** The unseen-layout rule did not earn its cost here: 25 extra runs of 625 notes.
- **Look into the v1_ood drop** from 385 to 363 of 400 before relying on the candidate's older-data results.
- **Hosted parity.** Before any public release, check that the Modal PyTorch path gives the same labels as the Mac MLX path on 100 fixed notes. This needs an approved deployment, and only makes sense once a candidate passes locally.

## Changes and readings after the pre-registration was committed

1. **No amendments.** The pre-registration was committed at `caf0186` before any Phase 11 model was trained, and no code or data changed afterwards. The first sealed reply was written at 17:53 that day, after the commit at 12:41.
2. **Two Phase 8 reply sets were reused, not regenerated:** the Phase 8 candidate's replies on the Phase 8 sealed test and the release's replies on v1_test. Every batch was checked against its saved run key and the data rows, as pre-registered.
3. **Readings made after the results were seen:**
   - the breakdown of rejected replies;
   - the comparison of selection-set and sealed rankings;
   - the v1_ood note;
   - the remark about why the selection set missed the failure.

   They explain the result; they are not evidence for promotion.
4. **The independent check.** Before this report was written, a separate script recounted every sealed model and cell from the raw replies, with its own counting after the strict parsers. It also recounted the candidate's other sets and all 25 selection scores. Attempts, valid replies, fully correct notes, contradiction recall and false alarms matched for every entry, and rules 5, 7 and 10 came out the same. The chosen checkpoints and the candidate also matched `selection.json`. Every sealed batch matches its model's run key.
