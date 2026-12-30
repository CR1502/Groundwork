# Phase 8: separating sentence identification from judgement

**Verdict: do not promote.** The released copy-v1 adapter stays live. The pre-named candidate, `ids-v2 / v2 data / 400 updates / seed 42`, fully checked 249 of the 375 unfamiliar sealed notes. The release checked none of them. The candidate still failed two pre-registered release rules: one on false alarms and one on valid output in an unseen source style. It also lost 11.75 points on the old familiar test.

All of these are synthetic experiments on a Mac with MLX. Nothing here measures the hosted demo or says anything about clinical use. The full numbers are in [phase8.json](phase8.json). The rules were committed in [the pre-registration](phase8_preregistration.md) before any model saw the new data. The scoring code was committed before any candidate reply was scored.

## What was compared

| Name | Answer format | Training data | Updates | Seeds |
|---|---|---|---:|---|
| Release (reference) | copy-v1: copy each sentence into a category | v1, 3,200 template notes | 200 | 42 |
| copy-v1 / v1 | copy-v1 | v1 | 400 | 42, 43, 44 |
| ids-v2 / v1 | ids-v2: one label per numbered sentence | v1 | 400 | 42, 43, 44 |
| copy-v1 / v2 | copy-v1 | v2, 3,000 varied notes | 400 | 42, 43, 44 |
| ids-v2 / v2 (candidate is seed 42) | ids-v2 | v2 | 400 | 42, 43, 44 |

Every run used the released LoRA recipe. A pilot that reran the release settings reproduced the published adapter bit for bit, with a maximum weight difference of 0.0. The release model's Phase 8 replies on the v1 test matched its Phase 6 replies on 400 of 400 notes.

**Scoring.** Every system is scored on the same per-sentence answer key, with no paraphrase matching.
- A copy-v1 reply counts only if it returns every draft sentence exactly once.
- An ids-v2 reply counts only if `contract.parse_ids` accepts it.
- A reply that fails either check gets "missing" for every sentence and is never correct.

## Sealed test: fully correct notes over all attempts

Each cell has 125 synthetic cases, one note each. "Unfamiliar" pools the three cells where the wording or the symptoms, or both, never appeared in training. Seed-42 counts come first, then the range across seeds 42–44 in brackets.

| Cell | Release | copy-v1 / v1 | ids-v2 / v1 | copy-v1 / v2 | **ids-v2 / v2** |
|---|---:|---:|---:|---:|---:|
| A_WA: familiar symptoms and wording | 0 | 0 [0–0] | 22 [12–22] | 38 [38–43] | **81** [79–101] |
| A_WB: unfamiliar wording | 0 | 0 [0–2] | 7 [7–25] | 39 [39–48] | **77** [77–88] |
| B_WA: unfamiliar symptoms | 0 | 0 [0–0] | 13 [13–24] | 40 [40–50] | **91** [89–98] |
| B_WB: both unfamiliar | 0 | 0 [0–1] | 17 [12–23] | 34 [32–38] | **81** [81–95] |
| Pooled unfamiliar, of 375 | 0 | 0 [0–3] | 37 [37–72] | 113 [113–130] | **249** [249–281] |
| Unseen question-and-answer source style | 0 | 0 [0–1] | 9 [9–19] | 41 [41–44] | **66** [66–74] |
| Usable replies, of 725 | 1 | 0 [0–10] | 244 [244–522] | 609 [512–617] | **703** [695–725] |
| Sentences with a mixed fact flagged, of 144 | 0 | 0 [0–0] | 35 [0–35] | 49 [0–67] | **92** [80–94] |

For comparison, the shortcut rules get the following on the pooled unfamiliar cells:
- **Concept rule** (matches synonyms but ignores numbers, sides, durations and trends): 216 of 375 (57.6%).
- **Keyword-and-polarity rule:** 90 of 375 (24.0%). The same rule gets 400 of 400 on both old test sets, which is why the old sets could not separate understanding from template matching.

## Pre-registered release rules: candidate against release

The intervals below come from a 10,000-resample bootstrap that resamples whole cases, with seed 20261229.

| Rule | Result | Evidence |
|---|---|---|
| 1. Unfamiliar gain of at least 10 points, lower bound above 0, McNemar p < 0.05 | pass | 0/375 → 249/375 (+66.4 points, 95% CI 61.6–71.2). McNemar p = 2.2 × 10⁻⁷⁵. |
| 2. Familiar fully correct, lower bound above −3 points | pass | A_WA 0/125 → 81/125 (+64.8, CI 56.0–72.8). |
| 3. Contradiction recall, lower bound above −3 points | pass | Unfamiliar 0/258 → 186/258. A_WA 0/73 → 54/73. |
| 4. Rise in false alarms, upper bound at most 2 points | **fail** | Unfamiliar 0/988 → 51/988 (+5.2, CI 3.8–6.6). A_WA 0/239 → 7/239 (+2.9, CI 1.0–5.2). |
| 5. Valid output of at least 98% in every sealed cell | **fail** | The unseen-style cell reached 104/125 (83.2%). Every other cell was at least 124/125. |
| 6. No cell worse by more than 5 points | pass | Every cell improved by between 52.8 and 72.8 points. |
| 7. Above the concept rule on pooled unfamiliar | pass | 66.4% against 57.6%. |
| 8. Seeds 43 and 44 also beat the release | pass | 281/375 and 256/375. |
| 9. Hosted parity on Modal | not run | This needs an approved deployment. |
| Old familiar test (discuss if the drop exceeds 5 points) | **−11.75 points** | v1_test 310/400 → 263/400. |

**Why rule 4 failed and how to read it.** On the sealed test, the release returned a usable reply for 1 of 725 notes. A reply that is never readable never raises a false alarm, so the release's rate of 0 reflects silence, not accuracy. The rule was applied as written and the verdict stands. The lesson for the next pre-registration is to compare false alarms against a system that actually answers. The best choice is the matched copy-v1 / v2 model, which raised 72 false alarms on 1,553 supported sealed sentences. The candidate raised 78.

**Why rule 5 failed.** In the unseen question-and-answer source style, the candidate sometimes treated source lines as draft sentences.
- 12 replies labelled IDs that do not exist.
- 9 replies repeated IDs until they reached the 512-token limit.

The strict parser rejected all 21, and the app would show "Check incomplete" with no verdict for each. This is the intended safe behaviour, but it is a real robustness gap, and it is not limited to seed 42. Seed 43 was valid on 101 of 125 replies in this cell, and seed 44 on 125 of 125.

**Why the old familiar test dropped.**
- The candidate caught only 74 of 200 contradictions on v1_test. The release caught 148.
- The other seeds of the same configuration caught 114 and 200.
- The v2 data uses varied, short negation forms, while v1 drafts say "The patient denies X" in full sentences. Matching that older style looks seed-sensitive at this budget.

## Format or data: which change mattered?

Each effect below is a difference in fully correct notes on the pooled unfamiliar sealed cells. The first figure is seed 42 with its 95% CI; the bracket gives the seed-42/43/44 differences.

| Change | Held fixed | Effect |
|---|---|---|
| copy-v1 → ids-v2 | v1 data | +9.9 points (CI 6.9–13.1) [+9.9, +18.4, +10.7] |
| copy-v1 → ids-v2 | v2 data | **+36.3 points** (CI 30.7–42.1) [+36.3, +42.9, +33.6] |
| v1 → v2 data | copy-v1 | +30.1 points (CI 25.3–34.9) [+30.1, +31.2, +34.7] |
| v1 → v2 data | ids-v2 | **+56.5 points** (CI 51.2–62.1) [+56.5, +55.7, +57.6] |

Both changes help on unfamiliar inputs, and they help most together. Neither alone explains the result.

### Formatting gains and judgement gains

A model can score better because more of its replies become readable, or because its labels are more often right. We can separate the two by looking only at sentences where both systems returned a label.
- **On v2 data:** in the pooled unfamiliar sealed cells, both systems labelled 1,182 sentences. ids-v2 (seed 42) was right on 1,074 (90.9%) and copy-v1 on 893 (75.5%).
- **Contradictions:** the copy-format v2 models caught 0, 55 and 96 of 461 sealed contradictions. The ID-format v2 models caught 324, 298 and 325. The copy models mostly filed contradictions as unsupported: 188, 234 and 104 times.

So on the same data the ID format also improved labelling, especially of contradictions. Why this happens is a **hypothesis, not a finding**. The ID format spends every answer token on the decision. The copy format spends most of them copying text and, for a contradiction, writing a source quote. Each update also trains about half as many answer tokens in the ID format: about 16,000 against 31,000 over 400 updates on v2.

### The old unfamiliar test

On v1 data the ID format turns the old Phase 6 failure around. With the same training data, the ID-format models fully checked 390, 327 and 100 of the 400 old unfamiliar notes, where every copy-format model checked 0. This matches the 8A diagnosis that rewording, not judgement, caused most of those failures. It does **not** carry over to new symptoms and wording on its own: on the sealed unfamiliar cells, ids-v2 / v1 managed only 37–72 of 375.

## Stability and failures that remain

- **One run collapsed.** Seed 44 of ids-v2 / v1 learned to call every sentence supported. Its final validation loss was 0.105, against 0.0006 and 0.0002 for the other seeds. It scored exactly 100 of 400 on each old set, which is the number of all-supported notes. A single seed would have hidden this.
- **Large seed variation remains.** For example, ids-v2 / v2 scored 263, 314 and 376 of 400 on v1_test.
- **Contradictions are still missed.** The candidate missed 112 of 461 sealed contradictions (24.3%) by calling them supported or returning no label, and called 25 of them unsupported.
- **Mixed sentences.** These contain two facts with different labels. The candidate flagged 92 of 144 (63.9%) and called the rest supported.
- **Unverified explanations.** The ID format gives no explanations. The interface says "The model gives no explanation." and shows no confidence. Explanations from copy-v1 remain unverified.
- **Template data.** The v2 data is still template text. An independent parser that knows the grammar labels it perfectly. Beating the concept rule shows the models compare attributes. It does not show general clinical reading.

## Resources on this Mac

All runs were measured on an Apple M3 Pro with 18 GB of unified memory, using MLX with BF16 weights. "Serial seconds per note" is the mean over 12 single validation notes after one warm-up note. Evaluation peaked at 3.99 GB of MLX memory for every model.

| Configuration | Answer tokens trained (400 updates) | Training seconds | Training peak GB | Serial seconds per note |
|---|---:|---:|---:|---:|
| Release (200 updates, Phase 6) | — | 169 | 4.77 | 2.66 |
| copy-v1 / v1 | 24,451–24,793 | 331–340 | 4.77 | 1.99–2.47 |
| ids-v2 / v1 | 12,370–12,450 | 251–252 | 4.50 | 1.09–1.46 |
| copy-v1 / v2 | 30,780–31,632 | 427–447* | 5.27 | 2.04–3.26 |
| ids-v2 / v2 | 15,462–16,144 | 337–444 | 4.90 | 1.31–1.34 |

\*One copy-v1 / v2 run took 1,193 seconds because the Mac went to sleep. Wall-clock times on a laptop include load and sleep. ID-format replies are shorter, so checks took about half the time.

## What was learned

1. **Asking for sentence IDs worked as a format.** Unfamiliar wording stopped making replies unusable. The candidate produced 703 usable replies out of 725, against 1 for the release. Rewording could no longer hide a contradiction, because the app keeps the original text.
2. **More varied data was needed as well.** The ID format alone did not generalise to new symptoms and wording in the sealed set.
3. **The candidate is not ready to replace the release.** It invents IDs on an unseen source style, it raises more false alarms than a model that answers almost nothing, and it is weaker than the release on the old template wording.
4. **The rules made the decision.** A large headline gain did not override them.

## Proposed next steps (not run)

- **Mixed source styles.** Train with several source styles, including question-and-answer and bullet lists. Add a training signal that discourages labelling sentence numbers that do not exist.
- **Old wording in training.** Include v1-style drafts in the training data so the older wording is not lost. Then compare false alarms against the matched copy-v1 / v2 model, not a model that abstains.
- **More seeds or a larger budget.** Use either before choosing a candidate, because one run in twelve collapsed.
- **Hosted parity.** Before any public release, check that the Modal PyTorch path gives the same labels as the Mac MLX path on 100 fixed notes. This needs an approved deployment.

## Changes made after the pre-registration was committed

All of these happened before any candidate reply was scored.

1. **Data notes.** The pre-registration was edited before its first commit to add the data fingerprints and the concept-rule baseline. It has not changed since commit a5c0d6f.
2. **Scoring fixes from an independent code review.**
   - Thresholds are compared after rounding.
   - A rule now fails only when its whole interval is on the wrong side, as the pre-registration says, and is inconclusive when the interval straddles the threshold.
   - The change on v1_test is computed.
   - The scoring-code hashes are recorded in `phase8.json`.

   These changes were committed (9dd118f) after the release model's replies had been scored as a pipeline check, but before any candidate reply was scored.
3. **Mixed-sentence flag rate.** It counts a sentence only when the model labelled it unsupported or contradicted. A missing label does not count as flagged. This is stricter than the pre-registration's "did not call supported".
4. **Whitespace in copy-v1 claims.** The copy-v1 parser trims surrounding whitespace from claims before exact matching. This is inherited from Phase 6.
5. **The 8A diagnostic.** It was rebuilt from its description because the original scratch scripts had been cleared. Every headline figure reproduced. Two small unofficial sub-counts changed: near-miss extra claims went from 17 to 2 and duration-only extras from 4 to 2.
