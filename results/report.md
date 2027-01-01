# When perfect F1 hides 305 failed notes

Can a locally fine-tuned 1.7B model check synthetic notes as reliably as a larger prompted judge?

**On familiar templates, supervised Qwen3 got 304 of 400 notes fully right in the earlier comparison, six fewer than Gemma 4. On unfamiliar wording, none of its replies preserved every claim as required.** The most useful number was the count of fully correct notes across all attempts. It exposed failures that disappeared from precision and recall.

The sections up to the matched MLX study describe the released adapter and its earlier evaluations. [Phase 8](#phase-8-separating-sentence-identification-from-judgement) then asks whether the unfamiliar failures came from the answer format or from the model's judgement. [Phase 9](#phase-9-mixed-source-styles) tests whether training on more source styles fixes the invalid replies Phase 8 found. [Phase 10](#phase-10-list-safe-prompts-and-steadier-training) removes list markers from the source and tests whether a steadier recipe makes seeds agree. [Phase 11](#phase-11-s-labels-and-selection-on-unseen-layouts) labels the draft's sentences S1, S2 and chooses checkpoints on layouts absent from training.

## How the data was made

The [generator](../src/groundwork/data/generate.py) samples age, a symptom and duration, then adds a second finding and a positive or negative third finding. The [labeling code](../src/groundwork/data/inject_errors.py) makes four variants per history.

| Variant | Change to the note | Expected errors |
|---|---|---:|
| Faithful | Preserve all three findings | 0 |
| Unsupported | Substitute an unmentioned symptom | 1 |
| Contradicted | Reverse the third finding's polarity | 1 |
| Both | Apply both changes | 2 |

The generator shuffles claim order. The [split](../src/groundwork/data/split.py) uses seed 42 and assigns entire patients before generating variants. The standard pool contains 800 training, 100 validation and 100 test patients. A further 100 patients use held-out symptoms and a different style of source and note. This totals 4,400 notes, including 400 in each test split. Related notes from the same patient are correlated.

The generator supplies the gold labels. This makes exact scoring possible but limits the variety of cases. The controlled test notes were created separately from the live Gemma drafting workflow.

## Training and scoring

**Supervised LoRA.** Freeze the base model and learn a low-rank update to selected weights. Only assistant tokens contribute to the loss, so the model learns to predict the answer given the source and note. The [supervised run](qwen3_prototype_200.json) used 200 single-example updates from the training pool.

**Direct preference optimization.** For each training prompt, the [pair builder](../src/groundwork/training/preferences.py) changes one claim by rewriting, removing or misclassifying it. Both candidate replies have a valid structure. Only the chosen reply is guaranteed to preserve every claim and category. The frozen adapter already ranked the chosen answer higher in 3,188 of 3,200 pairs. We [cached its scores](reference_full.json) and sampled 200 pairs for the [DPO run](qwen3_dpo_200.json). With β = 0.1, the loss rewards a larger chosen-versus-rejected log-probability gap relative to the frozen adapter. It starts at ln(2) when the models agree.

**Scoring.** A reply must pass the schema and copy each claim exactly once. For these scorable replies, unsupported and contradicted both count as positive in binary error detection. Precision is TP / (TP + FP), recall is TP / (TP + FN), and F1 is 2TP / (2TP + FP + FN). Three-way accuracy also checks which kind of error was predicted. Whole-note accuracy counts a success only if every category and the status agree with the labels. Its denominator includes invalid replies. Explanations are ungraded.

## The original baseline question

The [overlap rule](overlap.json) flags claims when fewer than 65% of their unique words appear in the source. This validation-selected threshold scored 0.730 standard F1 and 0.473 unfamiliar F1. The rule evaluates every claim and cannot distinguish the two error categories.

| Earlier run | Standard scorable | Standard fully correct | Unfamiliar fully correct |
|---|---:|---:|---:|
| SmolLM2 360M, Ollama | 180 | 52 | 18 |
| Untuned Qwen3 1.7B, Ollama | 92 | 79 | 3 |
| Gemma 4 12B, Ollama | 343 | 310 | 227 |
| Supervised Qwen3 1.7B, MLX | 319 | 304 | 0 |

Each column counts notes out of 400. The [earlier comparison](benchmark.json) used different prompts, runtimes, quantization and decoding constraints. On scorable standard notes, supervised Qwen3 reached 97.48% F1 and Gemma reached 95.94%. They covered different subsets. Gemma got six more notes fully right and retained a large advantage on unfamiliar notes. These results cannot establish model equivalence.

## What changed in the matched MLX study?

All five Qwen3 configurations used the same prompts, greedy decoding and batches of eight. The same held-out sets were evaluated again. The [full tables](phase6.md) include timing, memory, precision, recall and confidence. The [machine-readable report](phase6.json) includes paired outcomes.

1. **Exact coverage drove the result.** The supervised model returned 400 schema-valid standard replies. Of those, 324 preserved every claim. Fourteen then failed classification, leaving 310 fully correct.
2. **Preference loss fell while generation deteriorated.** DPO validation loss fell from 0.693 to 0.0028 on 12 pairs. During free generation, 198 standard replies were invalid JSON, another 75 failed the schema and 32 failed claim coverage. All 95 remaining replies were fully correct. Conditional F1 reached 100%, while whole-note accuracy fell to 23.75%. This single run cannot isolate the cause.
3. **Wording affected performance.** On 100 unfamiliar cases, we changed only the note phrasing and the corresponding gold text. The supervised verifier recovered 46 fully correct notes from zero. The remaining failures warrant separate tests of unfamiliar symptoms and source styles.
4. **Speed came at an accuracy cost.** Four-bit supervised inference averaged 0.86 seconds versus 2.02 seconds over 12 single-note prompts after warmup. Parameter storage fell from 3.46 to 0.99 GB. Standard accuracy fell 14.25 percentage points.
5. **Confidence did not discriminate.** Every schema-valid test reply reported high confidence. For supervised Qwen3, the validation-based estimate for this label was 73.74%. Actual whole-note accuracy was 77.5% on standard and 0% on unfamiliar notes.

## Phase 8: separating sentence identification from judgement

The copy-v1 answer asks the model to do two jobs at once. It must copy every draft sentence back exactly, and it must judge each one against the source. Phase 6 could not tell which job failed on unfamiliar notes, because a single paraphrase made the whole reply unscorable. Phase 8 separates the two jobs and tests the change on new data with rules fixed in advance.

### What the audit found

The [audit](phase8a_failures.json) reread the saved Phase 6 replies. No model was run. It first reproduced the official counts with the project's own scorer: 310 of 400 standard notes and 0 of 400 unfamiliar notes fully correct.

It then lined up each unfamiliar draft sentence with the model's claims using keywords for the symptom, negation and duration. This alignment is approximate and is marked unofficial.

- **Every reply was valid JSON with the right structure.** None kept every sentence. Only 3 of 1,200 sentences came back word for word. The model reworded 1,094 sentences without changing their meaning.
- **Replies added claims.** 226 replies listed more claims than the draft had. Most extra claims were the patient's age, taken from the source (220 times).
- **When the meaning survived, the labels were mostly right.** On the 1,097 sentences the alignment matched confidently, 1,085 labels agreed with the answer key. This suggests that copying, not judgement, caused most of the unfamiliar failures.
- **Rewording hid 39 contradictions.** The draft said *“Present: joint pain.”*. The source said the pain was absent. The model rewrote the sentence as *“The patient denies joint pain.”*, which agrees with the source, and labelled it supported. A scorer that accepted paraphrases would have counted these as correct. Phase 8 therefore uses exact matching only.
- **The old benchmark was too easy.** A simple keyword-and-polarity rule could solve the old test notes. No old note denied a finding that the source never mentions. High familiar scores could not show that the model compares facts.

### Design choices

**Code finds the sentences, the model judges them (ids-v2).** Copying text is something code does perfectly and the model did badly on unfamiliar wording. In [ids-v2](../src/groundwork/contract.py), the server splits the draft and numbers each sentence. The model returns only `{"claims":[{"id":1,"label":"supported"}]}`.

- **Strict replies.** Every number must appear exactly once with one of three labels and no other fields. Anything else gives no verdict rather than a guess.
- **The server owns the text and the status.** It attaches the labels to its own copy of the sentences and sets `requires_review` if any label is not supported. The model cannot change what the user reads, and the status cannot disagree with the labels.
- **The splitter refuses instead of guessing.** A period after “Dr.”, an initial or an ellipsis may not end a sentence. A wrong split would silently put two facts under one label, so the server returns a split error instead. This error comes before the model runs and is reported separately from model failures.
- **No explanations or confidence.** In Phase 6 every valid reply said high confidence, and explanations were ungraded text that could misquote the source. ids-v2 drops both. The interface says “The model gives no explanation.”
- **One prompt builder.** The Mac app, the trainer and the Modal worker build prompts with the same function, so training and serving cannot drift apart.
- **Fail closed.** copy-v1 stays the default. ids-v2 refuses every check until a reviewed adapter and its file hashes are pinned in [the registry](../src/groundwork/checker.py). Nothing has been deployed to Modal.

ids-v2 answers are about 31 tokens long, against about 62 for copy-v1. Every run gets the same number of updates, so ids-v2 runs see fewer answer tokens during training. The comparison matches updates, not tokens.

**Facts first, then text (data v2).** The [builder](../src/groundwork/data/build_v2.py) samples each case as structured facts: age, findings that are present or denied, durations, sides, trends and vital signs. It then plans the draft one fact per sentence and writes both texts. The labels come from the facts. An [independent parser](../src/groundwork/data/labels.py) reads the finished text and re-derives every label. It agreed on all 4,075 rows (15,880 sentences). This shows the files are internally consistent. It does not show clinical accuracy.

- **Symptoms and wording vary separately.** Three symptom pools (A, B and C) share no concepts. Three wording families (W_A, W_B and W_C) do the same for phrasing. Training uses only A with W_A. The sealed test crosses familiar and unfamiliar symptoms with familiar and unfamiliar wording, so a failure can be traced to one or the other. Two extra blocks test an unseen source style and sentences that hold two differently labelled facts.
- **Harder errors.** Drafts can invent a present or denied finding, a vital sign or an age, or change a polarity, number, side, duration or trend.
- **No repeated sentences.** Even the familiar sealed cells use a held-out 30% of wording frames, so no sealed sentence appears in training.
- **Shortcut baselines.** A concept rule matches synonyms and polarity but ignores numbers, sides, durations and trends. On the unfamiliar sealed cells it gets 49.6% to 64.8% of notes fully correct. A model must beat it to count as an improvement.

The sets hold 3,000 training notes, 200 validation notes, 150 unfamiliar development notes and 725 sealed test notes. The master seed and file hashes are in the [manifest](../data/v2/manifest.json). A rebuild is byte-identical.

**Matched training.** Every run reuses the released LoRA recipe. Only the data, the answer format, the number of updates and the seed change. A pilot rerun of the release settings reproduced the released adapter exactly. The main grid has 12 runs: two formats, two training sets and three seeds, each with 400 updates. The released adapter used 200 updates, so it serves as the reference rather than one of the matched cells.

### What was pre-registered

The [pre-registration](phase8_preregistration.md) was committed before any model saw the v2 data. The generation script refuses to open the sealed test unless that file is committed and unchanged. It fixes:

- three questions: the effect of the format, the effect of the data, and whether to replace the release;
- the single release candidate, ids-v2 trained on v2 data for 400 updates with seed 42;
- the scoring: every system is scored on the same sentence labels, with exact matching only and no credit for paraphrases;
- nine release criteria, including a gain of at least 10 points on unfamiliar notes with a confidence interval above zero, no meaningful loss on familiar notes or contradiction recall, few new false alarms, at least 98% valid replies, beating the concept rule and agreement across seeds;
- what happens if a result is unclear: the verdict is inconclusive and the release stays as it is.

Matching labels from the Modal PyTorch path are also required before any public release. That needs a deployment, so the best outcome Phase 8 could reach was “promote locally, release pending.” It did not reach it.

### Results

**Verdict: do not promote. The released copy-v1 adapter stays live.** The candidate fully checked 249 of 375 unfamiliar sealed notes, and the release checked none. The candidate still failed two release rules, one on false alarms and one on valid output in an unseen source style. It also lost 11.75 points on the old familiar test. Everything here is a synthetic experiment run with MLX on a Mac. None of it measures the hosted demo or clinical use. The [full results](phase8.md) and [numbers](phase8.json) give every count.

A pilot rerun of the release settings reproduced the published adapter with a maximum weight difference of 0.0. The release's Phase 8 replies on the v1 test matched its Phase 6 replies on 400 of 400 notes. Every system was scored on the same per-sentence answer key with no paraphrase matching. A reply that fails its format check gets “missing” for every sentence.

**Sealed test, fully correct notes over all attempts.** Seed 42 comes first, then the range across seeds 42–44.

| Measure | Release | copy-v1 / v1 | ids-v2 / v1 | copy-v1 / v2 | **ids-v2 / v2** |
|---|---:|---:|---:|---:|---:|
| Familiar symptoms and wording, of 125 | 0 | 0 [0–0] | 22 [12–22] | 38 [38–43] | **81** [79–101] |
| Pooled unfamiliar, of 375 | 0 | 0 [0–3] | 37 [37–72] | 113 [113–130] | **249** [249–281] |
| Unseen question-and-answer source style, of 125 | 0 | 0 [0–1] | 9 [9–19] | 41 [41–44] | **66** [66–74] |
| Usable replies, of 725 | 1 | 0 [0–10] | 244 [244–522] | 609 [512–617] | **703** [695–725] |
| Mixed-fact sentences flagged, of 144 | 0 | 0 [0–0] | 35 [0–35] | 49 [0–67] | **92** [80–94] |

On the pooled unfamiliar cells the concept rule got 216 of 375 (57.6%) and the keyword-and-polarity rule 90 of 375 (24.0%). The keyword rule gets 400 of 400 on both old test sets, which is why those sets could not separate understanding from template matching.

**Release rules, candidate against release.** Intervals come from a 10,000-resample bootstrap over whole cases.

| Rule | Result | Evidence |
|---|---|---|
| 1. Unfamiliar gain | pass | 0/375 → 249/375, +66.4 points (CI 61.6–71.2), McNemar p = 2.2 × 10⁻⁷⁵ |
| 2. Familiar holds | pass | 0/125 → 81/125, +64.8 points (CI 56.0–72.8) |
| 3. Contradiction recall holds | pass | Unfamiliar 0/258 → 186/258; familiar 0/73 → 54/73 |
| 4. False alarms rise by at most 2 points | **fail** | Unfamiliar 0/988 → 51/988, +5.2 points (CI 3.8–6.6) |
| 5. At least 98% valid output in every cell | **fail** | Unseen source style 104/125 (83.2%); every other cell at least 124/125 |
| 6. No cell worse by more than 5 points | pass | Every cell improved by 52.8 to 72.8 points |
| 7. Above the concept rule | pass | 66.4% against 57.6% |
| 8. Other seeds beat the release | pass | 281/375 and 256/375 |
| 9. Hosted parity | not run | Needs an approved Modal deployment |
| Old familiar test (discuss if the drop exceeds 5 points) | −11.75 points | v1_test 310/400 → 263/400 |

**How to read rule 4.** The release returned a usable reply for 1 of 725 sealed notes. A reply that is never readable never raises a false alarm, so its zero reflects silence, not accuracy. The rule was applied as written and the verdict stands. A fairer reference would have been the matched copy-v1 / v2 model, which returned usable replies for 609 of 725 sealed notes. It raised 72 false alarms on 1,553 supported sealed sentences, and the candidate raised 78. The next pre-registration should compare false alarms against a system that actually answers.

**Rule 5 and the old test.** In the unseen source style the candidate sometimes treated source lines as draft sentences. 12 replies labelled IDs that do not exist and 9 repeated IDs until the 512-token limit. The parser rejected all 21, so the app would show “Check incomplete” with no verdict. This is the intended safe behaviour, but it is a real robustness gap. On v1_test the candidate caught 74 of 200 contradictions, against 148 for the release. The other two seeds caught 114 and 200. The v2 data uses short, varied negations, and v1 drafts say “The patient denies X” in full. Matching the older style looks seed-sensitive at this budget.

**Format or data.** Each effect is the change in fully correct pooled unfamiliar notes. The first figure is seed 42 with its 95% CI, then the seed 42/43/44 differences.

| Change | Held fixed | Effect |
|---|---|---|
| copy-v1 → ids-v2 | v1 data | +9.9 points (6.9–13.1) [+9.9, +18.4, +10.7] |
| copy-v1 → ids-v2 | v2 data | **+36.3 points** (30.7–42.1) [+36.3, +42.9, +33.6] |
| v1 → v2 data | copy-v1 | +30.1 points (25.3–34.9) [+30.1, +31.2, +34.7] |
| v1 → v2 data | ids-v2 | **+56.5 points** (51.2–62.1) [+56.5, +55.7, +57.6] |

Both changes helped on unfamiliar inputs, and they helped most together. Neither alone explains the result.

**Formatting gains or judgement gains?** A format can raise scores just by making more replies readable. To separate the two, we compared labels only on sentences where both seed-42 v2 models returned one. On the 1,182 such sentences in the pooled unfamiliar cells, ids-v2 was right on 1,074 (90.9%) and copy-v1 on 893 (75.5%). Contradictions show the gap most clearly. Across seeds, the copy-format v2 models caught 0, 55 and 96 of 461 sealed contradictions, and the ID-format v2 models caught 324, 298 and 325. The copy models mostly filed contradictions as unsupported, 188, 234 and 104 times. So on the same data the ID format also improved the labels themselves. Why is a **hypothesis, not a finding**. The ID format spends every answer token on the decision, while the copy format spends most of them copying text and, for a contradiction, writing a source quote. The ID format also trains about half as many answer tokens per update: about 16,000 against 31,000 over 400 updates on v2.

**The old unfamiliar test.** Trained on v1 data, the ID-format models fully checked 390, 327 and 100 of the 400 old unfamiliar notes, where every copy-format model checked 0. This matches the audit's finding that rewording, not judgement, caused most of the Phase 6 failures. It does not carry over to new symptoms and wording on its own: on the sealed unfamiliar cells, ids-v2 / v1 managed only 37 to 72 of 375.

**Stability and remaining failures.**

- **One run collapsed.** Seed 44 of ids-v2 / v1 learned to call every sentence supported. Its final validation loss was 0.105, against 0.0006 and 0.0002 for the other seeds, and it scored exactly 100 of 400 on each old set, the number of all-supported notes. A single seed would have hidden this.
- **Seeds vary widely.** ids-v2 / v2 scored 263, 314 and 376 of 400 on v1_test.
- **Contradictions are still missed.** The candidate missed 112 of 461 sealed contradictions (24.3%) by calling them supported or returning no label, and called 25 unsupported.
- **Mixed sentences.** The candidate flagged 92 of 144 (63.9%) and called the rest supported.
- **Template data.** An independent parser that knows the grammar labels v2 perfectly. Beating the concept rule shows the models compare attributes, not that they read clinical text in general.

ID-format replies are shorter. Serial checks took 1.31 to 1.34 seconds per note for ids-v2 / v2, against 2.66 for the release, and evaluation peaked at 3.99 GB of MLX memory for every model on an Apple M3 Pro with 18 GB.

**What was learned.**

1. **Asking for sentence IDs worked as a format.** Unfamiliar wording stopped making replies unusable: 703 of 725 usable replies against 1 for the release. Rewording can no longer hide a contradiction, because the app keeps the original text.
2. **More varied data was needed as well.** The ID format alone did not generalise to new symptoms and wording.
3. **The candidate is not ready to replace the release.** It invents IDs on an unseen source style, raises more false alarms than a model that answers almost nothing, and is weaker on the old template wording.
4. **The rules made the decision.** A large headline gain did not override them.

The scoring code was committed before any candidate reply was scored. Changes made after the pre-registration, all before candidate scoring, are listed in [phase8.md](phase8.md#changes-made-after-the-pre-registration-was-committed).

### Limitations

- All data is synthetic and generated from templates, even with more variety. Real notes have longer sentences, abbreviations and several findings per sentence.
- The same author wrote the generator and the independent label checker. Their agreement shows consistency, not correctness against a clinician's reading.
- The format change also changes answer length and training tokens. A difference between formats cannot be traced to one cause.
- One base model, one LoRA recipe, one update budget and three seeds were tested.
- The v1 test sets were inspected many times in earlier phases. The sealed v2 test was fresh for Phase 8, and the sealed v3 test for Phase 9. Both have now been opened.
- The ids-v2 splitter only handles simple prose. It refuses some valid drafts rather than guess.

## Phase 9: mixed source styles

In Phase 8, the candidate gave invalid replies for 21 of 125 notes whose source used an unseen question-and-answer style. Its training sources had used only two styles. Phase 9 changes one thing: the sources are rewritten evenly in four styles (narrative, field list, question-and-answer and bullets). The cases, drafts, labels, answer format, recipe and budget stay the same. Each seed trained on the same rows in the same order as its Phase 8 match, so each pair differs only in the source text.

### What was pre-registered

The [pre-registration](phase9_preregistration.md) was committed before any Phase 9 model was trained. It fixes the questions, the candidate (`ids-v2 / v3 / 400 / seed 42`), the data fingerprints and nine release rules. Two choices matter most:
- **A new sealed test with two held-out styles.** It has 500 new cases. Their sources are a pipe table or a numbered list, and neither style appears in training or development. The numbered list was picked because its line numbers look like the sentence numbers the model returns.
- **A fairer false-alarm rule.** Phase 8 compared false alarms with a release that almost never answered. Phase 9 compares them with the matched copy-v1 / v2 model, counting only sentences both systems labelled. The owner approved this before the data was built.

### Results

**Verdict: do not promote. The released copy-v1 adapter stays live.** The [full results](phase9.md) and [numbers](phase9.json) give every count. Everything is synthetic and was run with MLX on a Mac.

| Unfamiliar sealed notes fully correct, of 250 | Seed 42 | Seeds 42–44 |
|---|---:|---:|
| Release | 0 | — |
| copy-v1 / v2 | 84 | — |
| ids-v2 / v2 (two styles) | 87 | 87–103 |
| **ids-v2 / v3 (four styles)** | **122** | 62–122 |
| Concept rule | 153 | — |

- **Rules failed.** Rule 5 failed: the candidate's replies were valid for only 8 and 15 of 125 notes in the two numbered-list cells. Rule 7 failed: the candidate's 48.8% was below the concept rule's 61.2%. The false-alarm rule was inconclusive, and hosted parity was not run.
- **The numbering collision.** The prompt marks note sentences `[1]`, `[2]`, while a numbered source starts its lines `1.`, `2.`. On 226 of 250 numbered notes, the candidate labelled the source's lines instead of the note's sentences. All six ID-format models did this on most numbered notes, whether trained on two styles or four. The question-and-answer failure in Phase 8 looks like a milder form of the same thing.
- **Unseen styles without numbers worked.** Every ID-format model returned usable replies for at least 98% of table and sections notes. On the unfamiliar table cell, the candidate fully checked 109 of 125, against 75 for the concept rule. This cell was singled out after the results were seen.
- **The style effect depends on the seed.** Against the Phase 8 model of the same seed, the change in fully correct sealed notes was +8.6, −11.6 and +5.6 points. Usable replies changed by +1.4, −0.8 and +4.4 points. Seed 43 lost most of its contradiction detection: it caught 50 of 200 on v1_test, against 200 for seed 42. Its validation loss nearly doubled in the last 10 updates, from 0.022 to 0.043.
- **The old familiar test.** The candidate scored 396 of 400 on v1_test, against 310 for the release. Seeds 43 and 44 scored 250 and 270, so this is not typical of the configuration.

### What Phase 9 changes about the plan

More source styles did not fix invalid replies. The failure comes from the answer format: numbers in the source compete with the sentence numbers. The next format change should make those numbers impossible to confuse, and training should be made stable enough that one seed represents its configuration.

## Phase 10: list-safe prompts and steadier training

Phase 9 left three problems: numbered-list sources broke the ID format, seeds disagreed, and two of three seeds lost old-style contradictions. A post-hoc check on the opened Phase 9 numbered notes ([diagnostic](phase10_diagnostic.json)) reran the three Phase 9 seeds with the list markers changed. Valid replies rose from 23–56 of 250 to 207–238 when the numbers became letters, and to 249–250 when the markers were removed. So the list numbers caused the failure.

### What was pre-registered

The [pre-registration](phase10_preregistration.md) was committed before any Phase 10 model was trained. It fixes:
- **A new prompt, ids-v3.** The server removes enumeration markers from runs of consecutive lines that count up, before the model sees the source. Lines such as "Problem 1:" are deliberately left alone.
- **A steadier recipe.** Five seeds were trained for 1,200 updates each, with warm-up and a cosine learning-rate decay. The checkpoint with the lowest whole-validation-set loss was kept.
- **Old wording.** 600 v1 drafts were added to training.
- **A new sealed test.** 750 cases in three styles never seen in training: "1) …" lists, "Problem 1: …" lists and number-heavy shorthand.
- **Ten release rules.** Rule 10 is new: the five seeds' unfamiliar scores must lie within 15 points of each other.

A final code review found four small problems in the scoring and gate code. With the owner's approval, they were fixed while the first seed trained, before any model replied. A dated amendment records this.

### Results

**Verdict: do not promote. The released copy-v1 adapter stays live.** The [full results](phase10.md) and [numbers](phase10.json) give every count. Everything is synthetic and was run with MLX on a Mac.

| Unfamiliar sealed notes fully correct, of 375 | Seed 42 | Seeds 42–46 |
|---|---:|---:|
| Release | 2 | — |
| copy-v1 / v2 | 118 | — |
| Phase 9 candidate | 215 | — |
| Phase 9 candidate with the ids-v3 prompt | 289 | — |
| **ids-v3 / v4 (1,200 updates)** | **294** | 216–302 |
| Concept rule | 232 | — |

- **Rules.** The candidate passed rules 1–3 and 5–8. It gave valid replies for all 750 sealed notes and beat the concept rule, 78.4% against 61.9%. Rule 10 failed: the seeds spanned 22.9 points. Rule 4 was inconclusive: on unfamiliar notes the candidate and copy-v1 / v2 raised 43 false alarms each on the same 769 sentences, but the interval's upper bound was 2.3 points. Hosted parity was not run.
- **Normalisation works where it applies.** With the ids-v3 prompt and no retraining, the Phase 9 candidate's valid "1) …" replies rose from 54 to 250 of 250. Every Phase 10 seed gave valid replies for all 250 Phase 9 numbered notes.
- **Unhandled numbering still collides.** On "Problem N:" sources, 22 of 1,500 replies across the six ID-format adapters labelled the four problems instead of the note's sentences. The candidate had none, and one seed had 11.
- **Seeds agree on familiar data, not on new wording.** The unfamiliar development set spanned 127–134 of 150 across five seeds, against 66–118 for Phase 9's three. On unfamiliar sealed notes the seeds spanned 216–302 of 375. The difference was mostly false alarms: the seeds flagged 52 to 178 of 1,001 supported sentences.
- **Validation loss did not predict it.** All seeds kept their last checkpoint. The seed with the lowest validation loss scored worst on unfamiliar notes. The validation set contains only familiar wording.
- **Old wording.** Every seed scored 400 of 400 on v1_test. The same templates are now in training, so this shows the wording was learned, not that it generalises.

### What Phase 10 changes about the plan

Removing list markers solved the failure it targeted, and the longer recipe steadied the seeds on familiar data. What is left is generalisation to new wording, which differs between seeds, and the validation set cannot see that. The next step should select and test runs on unseen wording, and mark sentences in a way that no source numbering can imitate.

## Phase 11: S-labels and selection on unseen layouts

Phase 10 left two problems. Sources numbered in ways the cleaner does not know could still be mistaken for the draft's numbered sentences. And the seeds disagreed on new wording, which validation loss did not show.

### What was pre-registered

The [pre-registration](phase11_preregistration.md) was committed before any Phase 11 model was trained. It fixes:
- **A new contract, ids-v4.** The draft's sentences are shown as `[S1]`, `[S2]`, and the reply must name them as the strings `"S1"`, `"S2"`. The source is cleaned as in ids-v3. Data and recipe are Phase 10's.
- **Selection on unseen layouts.** Each seed keeps the checkpoint that fully checks the most of 625 opened unfamiliar notes in five layouts absent from training. The candidate is the seed that scores best there. Code makes both choices before the sealed test is opened.
- **A new sealed test.** 750 cases in three new layouts. One, `bracket_list`, numbers its lines `[1]` like the Phase 10 prompt. Another, `coded_list`, codes its lines `S1:` like the new labels, to check whether new labels only move the problem. Unfamiliar cells use a new symptom pool and a new wording family.
- **Phase 10's ten release rules, unchanged.**

### Results

**Verdict: do not promote. The released copy-v1 adapter stays live.** The [full results](phase11.md) and [numbers](phase11.json) give every count. Everything is synthetic and was run with MLX on a Mac.

| Unfamiliar sealed notes fully correct, of 375 | Seed 42 | Seeds 42–46 |
|---|---:|---:|
| Release | 0 | — |
| copy-v1 / v2 | 128 | — |
| Phase 10 candidate (`[1]` labels) | 283 | — |
| **ids-v4 / v4, checkpoint chosen on unseen layouts** | **291** | 265–319 |
| Concept rule | 229 | — |

- **Rules.** The candidate, seed 42 at update 800, passed rules 1–4, 6–8 and 10. It beat the concept rule, 77.6% against 61.1%, and the seeds agreed within 14.4 points. Rule 5 failed: valid replies fell to 81 of 125 in one `coded_list` cell, against a 98% floor. Hosted parity was not run.
- **New labels moved the problem.** Against the Phase 10 candidate, S-labels raised fully correct `bracket_list` notes from 101 to 178 of 250 and lowered `coded_list` notes from 222 to 138. Over the whole test the two were level, 540 against 541 of 750. Every rejected reply from either model labelled the source's lines instead of the draft's sentences, and the parser rejected each one.
- **Selection on unseen layouts did not help.** Against each seed's lowest-validation-loss checkpoint, it won once, lost twice and was the same twice, 11 notes worse in total. The seeds ranked differently on the selection set and the sealed test.
- **Old wording.** Every seed scored 398 to 400 of 400 on v1_test. On v1_ood the candidate scored 363 of 400, against 385 for the Phase 10 candidate.

### What Phase 11 changes about the plan

Cleaning the source and changing the labels each cover only the patterns someone thought of. A source can always imitate a fixed label. The next step is to stop the model from writing the labels at all.

## What to test next

None of these has been run.

- **Let the program write the IDs.** The app knows how many sentences the draft has. During generation it could write each sentence's ID itself and let the model choose only among the three labels. A reply could then never name a source line or run past the last sentence. This needs its own pre-registration, a sealed test with layouts that imitate the labels, and the same constraint on the Modal path.
- **Keep one layout that imitates the labels in every sealed test.** Each phase so far has found a layout its own labels could not handle.
- **Choose checkpoints by validation loss again, or on a larger selection set.** The unseen-layout rule cost 25 extra runs and did no better.
- **Find why some seeds over-flag new wording.** Compare the supported sentences that the best and worst seeds disagree on, and test whether more paraphrase variety in training narrows the gap.
- **Hosted parity.** Before any public release, check that the Modal PyTorch path gives the same labels as the Mac MLX path on 100 fixed notes. This needs an approved deployment.

Separately, label a sample of Gemma drafts for omissions, unsupported statements and contradictions before making claims about the combined workflow.

[Model card](../MODEL_CARD.md) · [Reproduction guide](../docs/reproduce.md) · [Project overview](../README.md)
