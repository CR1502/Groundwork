# Phase 10: list-safe prompts and steadier training

**Verdict: do not promote.** The released copy-v1 adapter stays live. The pre-named candidate, `ids-v3 / v4 data / 1,200 updates / seed 42`, passed seven of the nine release rules that could be run:
- It fully checked 294 of 375 unfamiliar sealed notes (78.4%). The release checked 2, and the concept rule 232.
- It gave a valid reply for all 750 sealed notes.

Two rules did not pass:
- **Stability failed.** The five seeds' unfamiliar scores ranged from 216 to 302 of 375, a spread of 22.9 points against a limit of 15. The weakest seed fell below the concept rule.
- **False alarms were inconclusive.** On unfamiliar notes the candidate and the matched copy-v1 / v2 model raised the same number of false alarms, but the interval reached 2.3 points, just past the 2-point limit.

Removing list markers from the source fixed the numbered-list failure that stopped Phase 9: every Phase 10 seed gave valid replies for all 250 numbered and all 250 `paren_list` notes. The longer, steadier training made the seeds agree on familiar and development data, but not on unfamiliar wording, where they differed mainly in how many supported sentences they flagged.

All of these are synthetic experiments on a Mac with MLX. Nothing here measures the hosted demo or says anything about clinical use. The full numbers are in [phase10.json](phase10.json). The questions, models, recipe, data fingerprints and rules were committed in [the pre-registration](phase10_preregistration.md) before any Phase 10 model was trained. Rerunning the scoring script writes a byte-identical file.

## What was compared

| Name | Answer format | Training data | Updates | Seeds | Role |
|---|---|---|---:|---|---|
| Release | copy-v1: copy each sentence into a category | v1 | 200 | 42 | Reference for release rules |
| copy-v1 / v2 (Phase 8) | copy-v1 | v2 | 400 | 42 | False-alarm comparator for rule 4 |
| ids-v2 / v3 (Phase 9 candidate) | ids-v2: one label per numbered sentence | v3 | 400 | 42 | Question 2, with its own prompt |
| ids-v2 / v3 with the ids-v3 prompt | the same adapter, source normalised | v3 | 400 | 42 | Question 2, normalisation alone |
| **ids-v3 / v4** (new; candidate is seed 42) | ids-v3: ids-v2 with list markers removed from the source | v4 | 1,200, best checkpoint | 42–46 | Phase 10 runs |

**What changed from Phase 9.**
- **The prompt (ids-v3).** Before the model sees a source, the server removes enumeration markers such as `1.`, `2)`, `(a)` or `iv.` from runs of two or more consecutive lines that count up by one. Bullets and lines such as "Problem 1:" are left alone. The reply format is unchanged.
- **The recipe.** Each seed trained for 1,200 updates instead of 400. The learning rate warmed up over 50 updates, then followed a cosine curve from 1e-4 down towards 1e-5. Validation loss was measured on the whole validation set at updates 400, 600, 800, 1,000 and 1,200, and the checkpoint with the lowest loss was kept. All five seeds kept the last one.
- **Old wording in training.** The v4 training set adds 600 v1 drafts (150 whole patients) to the 3,000 v3 cases, so "The patient denies X" sentences are seen again.

**The new sealed test.** It has 750 new cases, one draft each, in six cells of 125. The sources use three styles that appear in neither training nor development:
- `paren_list`: "1) …" lines, which the normaliser handles;
- `problem_list`: "Problem 1: …" lines, which it deliberately does not handle;
- `shorthand`: compact text with many numbers and no list markers.

"Familiar" cells use symptoms and wording from training, but held-out sentence frames. "Unfamiliar" cells use new symptoms and new wording.

**Scoring** is unchanged from Phases 8 and 9. Every system is scored on the same per-sentence answer key. A reply that fails the strict parser gets "missing" for every sentence and is never correct.

## Sealed test: fully correct notes over all attempts

Seed-42 counts come first, then the range across seeds 42–46 in brackets. The concept rule matches synonyms but ignores numbers, sides, durations and trends.

| Cell, of 125 | Release | copy-v1 / v2 | Phase 9 candidate | Phase 9 + ids-v3 prompt | **ids-v3 / v4** | Concept rule |
|---|---:|---:|---:|---:|---:|---:|
| `paren_list`, familiar | 0 | 38 | 18 | 83 | **101** [85–103] | 69 |
| `paren_list`, unfamiliar | 0 | 41 | 20 | 94 | **90** [57–109] | 81 |
| `problem_list`, familiar | 0 | 35 | 97 | 97 | **109** [107–113] | 81 |
| `problem_list`, unfamiliar | 1 | 34 | 111 | 111 | **119** [93–119] | 72 |
| `shorthand`, familiar | 1 | 57 | 89 | 89 | **96** [89–101] | 86 |
| `shorthand`, unfamiliar | 1 | 43 | 84 | 84 | **85** [66–85] | 79 |
| Pooled familiar, of 375 | 1 | 130 | 204 | 269 | **306** [292–312] | 236 |
| Pooled unfamiliar, of 375 | 2 | 118 | 215 | 289 | **294** [216–302] | 232 |
| Usable replies, of 750 | 4 | 612 | 548 | 744 | **750** [739–750] | — |

The release returned JSON for 725 of 750 notes but rewrote the draft's sentences instead of copying them, so only 4 replies covered the draft. Phases 8 and 9 found the same failure.

## Pre-registered release rules: candidate against release

The intervals come from a 10,000-resample bootstrap that resamples whole cases, with seed 20261229.

| Rule | Result | Evidence |
|---|---|---|
| 1. Unfamiliar gain of at least 10 points, lower bound above 0, McNemar p < 0.05 | pass | 2/375 → 294/375 (+77.9 points, 95% CI 73.6–82.1). McNemar p = 2.5 × 10⁻⁸⁸. |
| 2. Familiar fully correct, lower bound above −3 points | pass | 1/375 → 306/375 (+81.3, CI 77.3–85.1). |
| 3. Contradiction recall, lower bound above −3 points | pass | Familiar 0/225 → 192/225 (CI +80.5 to +89.8). Unfamiliar 0/243 → 212/243 (CI +83.0 to +91.2). |
| 4. False alarms against copy-v1 / v2, upper bound at most 2 points | **inconclusive** | On supported sentences both systems labelled: familiar 60/725 → 20/725 (−5.5, CI −8.3 to −2.9); unfamiliar 43/769 → 43/769 (0.0, CI −2.4 to +2.3). |
| 5. Valid output of at least 98% in every cell of both sealed sets | pass | 125/125 in all six new cells and in all five whole Phase 8 sealed cells, and 100/100 in its mixed cell. |
| 6. No cell worse by more than 5 points | pass | New sealed cells: +67.2 to +94.4 points against the release. Phase 8 sealed cells: +21.6 to +37.6 against the Phase 8 candidate. |
| 7. Above the concept rule on pooled unfamiliar | pass | 294/375 (78.4%) against 232/375 (61.9%). |
| 8. Seeds 43–46 also beat the release | pass | 289, 251, 216 and 302 of 375, against 2. |
| 9. Hosted parity on Modal | not run | This needs an approved deployment. |
| 10. Seeds stable: unfamiliar fully correct within 15 points; each seed's unfamiliar contradiction recall within 15 points of the candidate's | **fail** | Fully correct 216–302 of 375 (57.6% to 80.5%, a 22.9-point spread). Contradiction recall 87.2% to 93.0%, at most 5.8 points from the candidate. |
| Old familiar test (discuss if the drop exceeds 5 points) | +22.5 points | v1_test 310/400 → 400/400. Not a fair test now: v1 drafts from the same templates are in training. |

**How to read rules 1, 2, 3, 6 and 8.** They compare the candidate with a release that returned a usable reply for 4 of 750 notes, so passing them takes little more than giving readable answers. Rule 7 and the question 2 comparison below say more.

**Rule 4.** In the familiar cells the candidate raised a third as many false alarms as the comparator (20 against 60 on the same 725 sentences). In the unfamiliar cells both raised 43 on the same 769 sentences. The interval for that difference ran from −2.4 to +2.3 points, so it neither cleared nor broke the 2-point limit. The comparator caught none of the 468 sealed contradictions, as in Phase 9, so it is a reference for false alarms only.

**Rule 10.** This rule is new in Phase 10 and was written to catch exactly what happened: one seed configuration giving very different models. It can only make promotion harder.

## Question 2: what did removing list markers do on its own?

Each figure is the Phase 9 candidate with the ids-v3 prompt minus the same adapter with its own prompt, with the 95% CI and exact McNemar p. No retraining was involved.

| Group | Fully correct notes | Usable replies |
|---|---|---|
| Whole sealed test, 750 | +18.5 points (CI 15.7–21.5, p = 2.3 × 10⁻³⁸) | 548 → 744 (+26.1, CI 22.9–29.3, p = 2.0 × 10⁻⁵⁹) |
| `paren_list`, 250 | +55.6 (CI 49.2–62.0, p = 2.3 × 10⁻³⁸) | 54 → 250 (+78.4, CI 73.2–83.2) |
| `problem_list`, 250 | 0 | 244 → 244 |
| `shorthand`, 250 | 0 | 250 → 250 |
| Familiar pool, 375 | +17.3 (CI 13.3–21.3) | +26.1 (CI 21.9–30.7) |
| Unfamiliar pool, 375 | +19.7 (CI 15.7–23.7) | +26.1 (CI 21.9–30.7) |

**Answer.** Removing the markers fixed the list failure without retraining. Where the normaliser leaves the source unchanged (`problem_list` and `shorthand`), the prompt is identical and so were all 500 replies, as greedy decoding should give.

## Question 3: are the five seeds stable?

| Measure | Phase 10, seeds 42–46 | Phase 9, seeds 42–44 |
|---|---|---|
| Sealed pooled unfamiliar fully correct | 78.4, 77.1, 66.9, 57.6, 80.5 (range 22.9 points) | 48.8, 24.8, 45.2 on its own sealed test (range 24.0) |
| v3_dev (unfamiliar development) fully correct, of 150 | 130, 129, 133, 134, 127 (range 4.7 points) | 118, 66, 98 (range 34.7) |
| v1_test fully correct, of 400 | 400 for every seed | 396, 250, 270 |
| Sealed pooled familiar fully correct, of 375 | 306, 292, 312, 295, 301 (range 5.3 points) | — |

**Answer.** Much steadier on familiar and development data, not on unfamiliar sealed wording. The seeds differ mainly in false alarms. On the 1,001 supported sentences of the unfamiliar sealed cells, the seeds flagged:

| Seed | 42 | 43 | 44 | 45 | 46 |
|---|---:|---:|---:|---:|---:|
| Supported sentences flagged, of 1,001 | 52 | 67 | 128 | 178 | 60 |
| Contradictions caught, of 243 | 212 | 217 | 224 | 224 | 226 |
| Fully correct, of 375 | 294 | 289 | 251 | 216 | 302 |

The weaker seeds called supported sentences in unfamiliar wording contradicted or unsupported. Most of the spread sits in two cells: unfamiliar `paren_list` (57–109 of 125) and unfamiliar `shorthand` (66–85).

**Validation loss did not warn of this.** Every seed kept its last checkpoint. Seed 45 had the lowest final validation loss (0.0062) and the best validation score (232 of 248), yet the worst sealed unfamiliar score. The validation set holds only familiar symptoms and wording, so it cannot see how a run treats new wording. That reading is a **hypothesis**: it was not tested.

## Question 4: does old wording come back?

Every seed fully checked 400 of 400 v1_test notes and caught all 200 contradictions. In Phase 9, two of three seeds missed most old-style contradictions. But v1 drafts from the same templates are now in training, so this shows the wording was learned, not that it generalises. On v1_ood the candidate scored 385 of 400, against 392 for the Phase 9 candidate.

## Lists the normaliser does not touch

`problem_list` was left unnormalised on purpose, to see whether other numbering still collides. Across the six ID-format adapters, 22 of 1,500 `problem_list` replies were invalid. The Phase 9 adapter is counted once, because its two prompts are identical on this style.

| Model | Invalid, of 250 |
|---|---:|
| Phase 9 candidate (either prompt) | 6 |
| ids-v3 / v4 seed 42 (candidate) | 0 |
| Seeds 43, 44, 45, 46 | 11, 4, 1, 0 |

All 22 came from sources with exactly four "Problem N:" lines, and every one labelled IDs 1 to 4: the problem numbers, not the note's sentences. It is the Phase 9 collision in a milder form. The app rejects these replies and gives no verdict. This breakdown was made after the results were seen.

## Regression sets

| Set | Release | Seed 42 (candidate) | Seed 43 | Seed 44 | Seed 45 | Seed 46 |
|---|---:|---:|---:|---:|---:|---:|
| Phase 9 sealed test, of 500 | 0* | 465 | 435 | 442 | 423 | 457 |
| Phase 9 sealed, numbered cells, of 250 | 0* | 234 | 224 | 225 | 218 | 236 |
| Phase 8 sealed test, of 625 whole notes | 0* | 575 | — | — | — | — |
| Phase 8 sealed, mixed sentences flagged, of 144 | 0* | 106 | — | — | — | — |
| v1_test, of 400 | 310 | 400 | 400 | 400 | 400 | 400 |
| v1_ood, of 400 | — | 385 | — | — | — | — |
| v3_dev_style (sections style), of 150 | — | 132 | 130 | 137 | 133 | 132 |

\*From the Phase 8 and 9 reports; the release was not rerun on those tests. For reference, on the Phase 8 sealed test the Phase 8 candidate scored 396 of 625 and the Phase 9 candidate 533, with 92 and 97 of 144 mixed sentences flagged. On the Phase 9 numbered cells, the Phase 9 candidate scored 20 of 250 and gave valid replies for 23.

Every Phase 10 seed gave valid replies for all 500 Phase 9 sealed notes. Both older sealed tests were opened in earlier phases, and the Phase 9 numbered sources were also used for the diagnostic that chose the normaliser, so these figures carry less weight than the new sealed test.

## Resources on this Mac

All runs were measured on an Apple M3 Pro with 18 GB of unified memory, using MLX with BF16 weights. "Serial seconds per note" is the mean over 12 single validation notes after one warm-up note.

| Configuration | Answer tokens trained | Training seconds | Training peak GB | Serial seconds per note | Evaluation peak GB |
|---|---:|---:|---:|---:|---:|
| ids-v3 / v4 | 44,524–45,136 | 1,329–1,772 | 5.14 | 1.33–1.34 | 3.97 |

Seed 42 took longest; tests and reviews ran on the Mac during part of its training. In batches of eight, each ID-format model answered the 750 sealed notes in 305–330 seconds, against 453–469 for the two copy-v1 models, which write longer replies. Training the five models and generating every reply took about 3 hours 47 minutes.

## What was learned

1. **The numbering collision is fixed where the markers are removed.** Valid replies went to 100% on `paren_list` and on the Phase 9 numbered sources for every seed. The normaliser alone took the Phase 9 adapter from 54 to 250 valid `paren_list` replies.
2. **A normaliser only covers the patterns it knows.** "Problem N:" lines, left alone on purpose, still produced the same collision in up to 11 of 250 notes for one seed.
3. **Longer training with checkpoint selection steadied the seeds on familiar data, not on new wording.** On unfamiliar sealed notes, the seeds still ranged from 216 to 302 of 375, mostly through false alarms.
4. **The validation set could not see the problem.** It holds only familiar wording, and the seed it ranked best was worst on unfamiliar notes.
5. **The rules made the decision again.** The candidate passed every rule it could be held to except stability and an inconclusive false-alarm comparison. Under the pre-registration, one good seed from an unstable configuration is not promoted.

## Proposed next steps (not run)

- **Sentence labels that cannot collide with any source.** For example, the server could mark note sentences `S1`, `S2`, and the reply would use those. This would cover numbering the normaliser does not know, such as "Problem 1:". It is a new answer format and needs its own pre-registration and a new sealed test.
- **Select and test runs on unseen wording.** Add a development set with unfamiliar symptoms and wording, separate from any sealed test, and use it for checkpoint selection or to check stability before choosing a candidate. Fix that choice in a pre-registration.
- **Find why some seeds over-flag new wording.** For example, compare which supported sentences seeds 42 and 45 disagree on, and test whether more paraphrase variety in training narrows the gap.
- **A larger false-alarm comparison.** Rule 4 was inconclusive on 769 shared sentences. A larger sealed test would narrow the interval.
- **Hosted parity.** Before any public release, check that the Modal PyTorch path gives the same labels as the Mac MLX path on 100 fixed notes. This needs an approved deployment, and only makes sense once a candidate passes locally.

## Changes and readings after the pre-registration was committed

1. **Dated amendment.** Commit `e081000` made four fixes from the final code review, with the owner's approval:
   - one development-set summary that would have counted 48 of 248 rows;
   - a check that each run trained on the pre-registered data;
   - a sealed test limited to the nine pre-registered models;
   - two stale comments removed.

   It was committed while seed 42 was training, before any model replied to any set. The amendment at the end of [the pre-registration](phase10_preregistration.md) records this. The rules did not change, and the data and all five training files matched every fingerprint.
2. **Two Phase 8 reply sets were reused, not regenerated:** the Phase 8 candidate's replies on the Phase 8 sealed test and the release's replies on v1_test. Every batch was checked against its saved run key and the data rows, as pre-registered.
3. **Readings made after the results were seen.** The false-alarm breakdown by seed, the "Problem N:" breakdown and the remark about validation loss were not pre-registered. They explain the result; they are not evidence for promotion.
4. **The independent check.** Before this report was written, a separate script re-scored every model, set and cell from the raw replies, with its own coverage and counting code. Attempts, usable replies, fully correct notes, contradiction recall and false alarms matched for all 134 entries, and rules 5 to 8 and 10 came out the same. Every scoring-code hash in [phase10.json](phase10.json) matches the committed code, and every sealed batch matches its model's run key. The first sealed reply was written at 02:40, after the amendment was committed at 00:53.
