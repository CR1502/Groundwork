# Phase 9: training on mixed source styles

**Verdict: do not promote.** The released copy-v1 adapter stays live. The pre-named candidate, `ids-v2 / v3 data / 400 updates / seed 42`, fully checked 122 of 250 unfamiliar sealed notes. The release checked none. The candidate failed two pre-registered release rules, and a third was inconclusive:
- **Valid output failed.** When the source was a numbered list, the candidate gave a valid reply for only 23 of 250 notes.
- **Beating the simple rule failed.** It fully checked 48.8% of unfamiliar notes, below the concept rule's 61.2%.
- **False alarms were inconclusive.** The interval for the change against the matched copy-v1 / v2 model straddled the 2-point limit.

Training on four source styles instead of two did not fix the failure it targeted. Every model that numbers sentences, trained on two styles or four and at every seed, labelled the source's numbered lines instead of the note's sentences on most numbered-list sources.

All of these are synthetic experiments on a Mac with MLX. Nothing here measures the hosted demo or says anything about clinical use. The full numbers are in [phase9.json](phase9.json). The questions, models, data fingerprints and rules were committed in [the pre-registration](phase9_preregistration.md) before any Phase 9 model was trained. Rerunning the scoring script writes a byte-identical file.

## What was compared

| Name | Answer format | Training data | Updates | Seeds | Role |
|---|---|---|---:|---|---|
| Release | copy-v1: copy each sentence into a category | v1 | 200 | 42 | Reference for release rules |
| copy-v1 / v2 (Phase 8) | copy-v1 | v2, two source styles | 400 | 42 | False-alarm comparator for rule 4 |
| ids-v2 / v2 (Phase 8) | ids-v2: one label per numbered sentence | v2, two source styles | 400 | 42, 43, 44 | Matched baseline for the style question |
| **ids-v2 / v3** (new; candidate is seed 42) | ids-v2 | v3, four source styles | 400 | 42, 43, 44 | Phase 9 runs |

The v3 training data has the same 3,000 cases, drafts and labels as v2, in the same order. Only the source text was rewritten. Each case's source style was drawn evenly from narrative, field list, question-and-answer and bullets. Each seed trained on the same rows in the same order for v2 and v3: the answer tokens trained match exactly (16,144, 15,462 and 15,712). So each pair of runs differs only in how the sources were written.

**The new sealed test.** It has 500 new cases with one draft each, in four cells of 125. The sources use two styles that appear in neither training nor development:
- a pipe table;
- a numbered list, chosen on purpose because its line numbers look like the sentence numbers the model must return.

"Familiar" cells use symptoms and wording from training. "Unfamiliar" cells use new symptoms and new wording. A third held-out style, headed SUBJECTIVE and OBJECTIVE sections, was kept for development only.

**Scoring** is unchanged from Phase 8. Every system is scored on the same per-sentence answer key. A reply that fails the strict parser gets "missing" for every sentence and is never correct.

## Sealed test: fully correct notes over all attempts

Seed-42 counts come first, then the range across seeds 42–44 in brackets. The concept rule matches synonyms but ignores numbers, sides, durations and trends.

| Cell | Release | copy-v1 / v2 | ids-v2 / v2 | **ids-v2 / v3** | Concept rule |
|---|---:|---:|---:|---:|---:|
| Table, familiar | 0 | 47 | 88 [84–88] | **92** [74–92] | 81 |
| Numbered, familiar | 0 | 37 | 3 [3–11] | **7** [7–16] | 80 |
| Table, unfamiliar | 0 | 40 | 81 [81–88] | **109** [50–109] | 75 |
| Numbered, unfamiliar | 0 | 44 | 6 [6–16] | **13** [12–21] | 78 |
| Pooled familiar, of 250 | 0 | 84 | 91 [91–99] | **99** [82–104] | 161 |
| Pooled unfamiliar, of 250 | 0 | 84 | 87 [87–103] | **122** [62–122] | 153 |
| Usable replies, of 500 | 0 | 431 | 266 [266–288] | **273** [273–306] | — |
| Sections style (development only), of 150 | 0 | 52 | 90 [88–108] | **119** [69–119] | — |

The release returned JSON for 488 of 500 notes but rewrote draft sentences instead of copying them, so none of its replies covered the draft. That is the same failure Phase 8 found.

## Pre-registered release rules: candidate against release

The intervals come from a 10,000-resample bootstrap that resamples whole cases, with seed 20261229.

| Rule | Result | Evidence |
|---|---|---|
| 1. Unfamiliar gain of at least 10 points, lower bound above 0, McNemar p < 0.05 | pass | 0/250 → 122/250 (+48.8 points, 95% CI 42.8–55.2). McNemar p = 3.8 × 10⁻³⁷. |
| 2. Familiar fully correct, lower bound above −3 points | pass | 0/250 → 99/250 (+39.6, CI 33.6–46.0). |
| 3. Contradiction recall, lower bound above −3 points | pass | Familiar 0/148 → 67/148 (CI +36.2 to +54.5). Unfamiliar 0/165 → 91/165 (CI +46.4 to +63.9). |
| 4. False alarms against copy-v1 / v2, upper bound at most 2 points | **inconclusive** | On supported sentences both systems labelled: familiar 13/269 → 24/269 (+4.1, CI 0.0–8.2); unfamiliar 11/331 → 13/331 (+0.6, CI −2.1 to +3.3). |
| 5. Valid output of at least 98% in every cell of both sealed sets | **fail** | Numbered familiar 8/125 (6.4%), numbered unfamiliar 15/125 (12.0%). Both table cells and all six Phase 8 sealed cells were 125/125 or 100/100. |
| 6. No cell worse by more than 5 points | pass | New sealed cells: +5.6 to +87.2 points against the release. Phase 8 sealed cells: +12.8 to +27.2 against the Phase 8 candidate. |
| 7. Above the concept rule on pooled unfamiliar | **fail** | 48.8% against 61.2%. |
| 8. Seeds 43 and 44 also beat the release | pass | 62/250 and 113/250, against 0. |
| 9. Hosted parity on Modal | not run | This needs an approved deployment. |
| Old familiar test (discuss if the drop exceeds 5 points) | +21.5 points | v1_test 310/400 → 396/400. No drop for the candidate. Seeds 43 and 44 scored 250 and 270 (see below). |

**How to read rules 1, 3, 6 and 8.** These compare the candidate with a release that returned no usable reply on this test, so passing them takes little more than giving readable answers. The comparison that answers the Phase 9 question is with the matched ids-v2 / v2 model, in the next section. All-attempts false alarms against the release (familiar 0/512 → 26/512, unfamiliar 0/678 → 15/678) are reported but do not gate, as pre-registered.

**Rule 4.** In the familiar cells the candidate raised more false alarms than the comparator (24 against 13 on the same 269 sentences), and the interval ran from 0 to 8.2 points. In the unfamiliar cells the two were close. Neither interval cleared the 2-point limit or ruled it out, so the rule is inconclusive. The verdict would not change either way, because rules 5 and 7 failed.

## Question 1: did mixing source styles help?

Each figure is ids-v2 / v3 minus ids-v2 / v2 at the same seed. Seed 42 has its 95% CI and exact McNemar p. The bracket gives the seed-42/43/44 differences.

| Group | Fully correct notes | Usable replies |
|---|---|---|
| Whole new sealed test, 500 | +8.6 points (CI 4.8–12.2, p = 9.4 × 10⁻⁶) [+8.6, −11.6, +5.6] | +1.4 (CI 0.4–2.6, p = 0.016) [+1.4, −0.8, +4.4] |
| Table style, 250 | +12.8 (CI 6.0–19.6, p = 4.5 × 10⁻⁴) [+12.8, −20.4, +3.2] | 0 at every seed (249 or 250 of 250 for every model) |
| Numbered style, 250 | +4.4 (CI 1.6–7.2, p = 0.003) [+4.4, −2.8, +8.0] | +2.8 (CI 0.8–5.2, p = 0.016) [+2.8, −1.6, +8.8] |
| Familiar pool, 250 | +3.2 (CI −2.4 to +8.8, p = 0.32) [+3.2, −6.8, +5.2] | +0.8 (CI 0.0–2.0, p = 0.5) [+0.8, −0.4, +4.8] |
| Unfamiliar pool, 250 | +14.0 (CI 9.2–19.2, p = 3.1 × 10⁻⁸) [+14.0, −16.4, +6.0] | +2.0 (CI 0.4–4.0, p = 0.063) [+2.0, −1.2, +4.0] |
| Sections style (development), 150 | +19.3 (CI 10.7–28.0, p = 3.9 × 10⁻⁵) [+19.3, −26.0, +12.7] | 0 [0, +1.3, +0.7] |

**Answer.** On usable replies, which is what Phase 9 set out to fix, mixing styles made almost no difference on unseen styles. Every ID-format model was at least 98% usable on tables and on sections, and below 25% usable on numbered lists, at every seed. On fully correct notes, two of three seeds improved and one got much worse. The seed-42 gain is real for that run, but the configuration's effect is not stable.

**Question-and-answer sources, now seen in training.** On the Phase 8 sealed test's question-and-answer cell, the candidate gave valid replies for 125 of 125 notes, against 104 for the Phase 8 candidate. Seeds 43 and 44 gave 120 and 125. That cell is no longer an unseen style for these models, so this shows that training on a style fixes it for that style. It does not show that the fix carries to new styles.

## Why numbered-list sources fail

The prompt marks the note's sentences `[1]`, `[2]` and so on. A numbered-list source starts its lines `1.`, `2.` and so on. On the 250 numbered notes, the seed-42 candidate replied as follows:

| Reply | Count |
|---|---:|
| One label per **source line**, numbered 1 to the number of source lines | 226 |
| Valid, where the note happened to have as many sentences as the source had lines | 11 |
| Valid, with different counts, so the note's sentences were labelled | 12 |
| Malformed: an entry with no label, among IDs for the source lines | 1 |

All six ID-format models show the same failure, whether trained on two styles or four:
- between 194 and 231 of their 250 numbered replies used IDs past the end of the note;
- between 133 and 226 matched the source lines exactly;
- most of the rest stopped one or two lines short.

Phase 8's question-and-answer failure, where the model treated source lines as draft sentences, looks like a milder form of the same thing. The strict parser rejected every one of these replies, and the app would show "Check incomplete" with no verdict. That is the intended safe behaviour, but it makes the checker unusable on a common way of writing notes.

**A post-hoc observation, not a rule.** On the table cells, where this collision cannot happen, the candidate fully checked 109 of 125 unfamiliar notes (87.2%), against 75 (60.0%) for the concept rule. This cell was singled out after the results were seen, so it supports the next experiment's design and is not evidence for promotion.

## Regression sets

| Set | Release | Seed 42 (candidate) | Seed 43 | Seed 44 |
|---|---:|---:|---:|---:|
| Phase 8 sealed test, 725 notes, fully correct | 0* | 533 | 317 | 463 |
| Phase 8 sealed, pooled unfamiliar, of 375 | 0* | 330 | 175 | 286 |
| Phase 8 sealed, mixed sentences flagged, of 144 | 0* | 97 | 105 | 97 |
| v1_test, of 400 | 310 | 396 | 250 | 270 |
| v1_ood, of 400 | — | 392 | 348 | 296 |

\*From the Phase 8 report; the release was not rerun on the Phase 8 sealed test. For reference, the Phase 8 candidate scored 396 of 725, 249 of 375 and 92 of 144 there.

The Phase 8 sealed test was opened in Phase 8. The rows are unchanged, but repeated use means these figures carry less weight than the new sealed test.

## Stability

- **Seed 43 lost contradiction detection.** Across every set it caught far fewer contradictions than seeds 42 and 44:
  - v1_test: 50 of 200, against 200 and 70;
  - new sealed test: 40 of 313, against 158 and 163;
  - unfamiliar development set: 16 of 112, against 98 and 85.

  Its final validation loss was 0.043, against 0.019 for the other two. It had been 0.022 ten updates earlier. A likely reading is that the last few updates moved it, because the final adapter is whatever the last step produced. This is a **hypothesis**: it was not tested.
- **Seed 44 also misses old-style contradictions.** On v1_test it called 130 of 200 contradictions supported, which is why it scored 270 of 400.
- **Each run sees few examples.** With batch size 1 and 400 updates, each run trains on 400 of the 3,000 rows, a different 400 for each seed. This is unchanged from Phase 8, where the same configuration scored 263, 314 and 376 on v1_test.
- **The candidate's 396 of 400 on v1_test is real but not typical.** An independent rescoring from the raw replies gave the same counts for all three seeds.

## Resources on this Mac

All runs were measured on an Apple M3 Pro with 18 GB of unified memory, using MLX with BF16 weights. "Serial seconds per note" is the mean over 12 single validation notes after one warm-up note.

| Configuration | Answer tokens trained | Training seconds | Training peak GB | Serial seconds per note | Evaluation peak GB |
|---|---:|---:|---:|---:|---:|
| ids-v2 / v3 | 15,462–16,144 | 348–542 | 5.14 | 1.33–1.35 | 3.97 |

The Phase 8 ids-v2 / v2 runs took 337–444 seconds, peaked at 4.90 GB in training, and took 1.31–1.34 seconds per note. Training the three new models and generating every reply took about 1 hour 45 minutes.

## What was learned

1. **More source styles did not fix the numbering failure.** Training on four styles left numbered-list sources almost entirely unusable. The cause is a collision between the source's line numbers and the note's sentence numbers, not unfamiliarity with the style in general. Tables and sections, both unseen, were fully usable.
2. **The style mix may help judgement, but not reliably.** Two of three seeds checked more notes correctly on unseen styles, and one checked far fewer. One run per configuration would have given either story.
3. **The candidate is not ready to replace the release.** It fails on numbered-list sources and falls below a simple concept rule overall.
4. **The rules made the decision again.** A large gain against the release, a 396 of 400 on the old test and a large gain on tables did not override two failed rules.

## Proposed next steps (not run)

- **Mark sentences so source numbers cannot collide.** For example, the server could mark note sentences with labels that cannot appear in a source, such as `S1`, `S2`, and the reply would use those. This is a new answer format and needs its own pre-registration and a new sealed test, because this one is now opened.
- **Make runs stable before choosing a candidate.** Options include choosing the final adapter by validation loss at fixed points, more updates or a lower learning rate, and pre-registering the choice. Every phase so far has had at least one seed that behaved very differently.
- **Keep old wording in training.** v1-style drafts are still absent from training, and two of three seeds lost old-style contradictions.
- **Hosted parity.** Before any public release, check that the Modal PyTorch path gives the same labels as the Mac MLX path on 100 fixed notes. This needs an approved deployment.

## Changes and readings after the pre-registration was committed

1. **Dated amendment.** Commit `c429d6c` added usable-reply intervals and McNemar tests (which the pre-registration already promised), a check that the data matches the pre-registered fingerprints, and a verdict computed whenever its inputs exist. It was committed before the first sealed reply was written. The amendment at the end of [the pre-registration](phase9_preregistration.md) records this. The rules did not change, and the data matched every fingerprint.
2. **Two Phase 8 reply sets were reused, not regenerated.** These were the Phase 8 candidate's replies on the Phase 8 sealed test (725) and the release's replies on v1_test (400). Both were loaded from the Phase 8 outputs, with every batch checked against the model files and data rows, so the Phase 8 sealed test was not run again. This was part of the scoring code committed before the pre-registration.
3. **Reading of rule 1.** The rule passes only when all three conditions hold. It fails when the whole interval is below 10 points, and is otherwise inconclusive. Here it passed by a wide margin, but against a release that gave no usable reply.
4. **Mixed sentences in the false-alarm count.** Rule 4's shared-sentence comparison skips a note entirely if it contains a mixed sentence. The new sealed test has none, so this did not affect any figure.
5. **The independent check.** Before this report was written, fully correct and valid counts for every candidate cell, the Phase 8 sealed cells and all three seeds on v1_test were recomputed from the raw replies with a separate script. Every count matched.
