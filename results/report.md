# When perfect F1 hides 305 failed notes

Can a locally fine-tuned 1.7B model check synthetic notes as reliably as a larger prompted judge?

**On familiar templates, supervised Qwen3 got 304 of 400 notes fully right in the earlier comparison, six fewer than Gemma 4. On unfamiliar wording, none of its replies preserved every claim as required.** The most useful number was the count of fully correct notes across all attempts. It exposed failures that disappeared from precision and recall.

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

## What to test next

Use a new patient-held-out set that varies phrasing and symptoms independently. Compare copying full sentences with returning stable claim identifiers. Evaluate harder preference pairs across several seeds, measuring generated-note quality alongside preference loss. Separately label a sample of Gemma drafts for omissions, unsupported statements and contradictions before making claims about the combined workflow.

[Model card](../MODEL_CARD.md) · [Reproduction guide](../docs/reproduce.md) · [Project overview](../README.md)
