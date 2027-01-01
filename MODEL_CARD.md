# Model card · Groundwork supervised verifier

**Intended use** — Research and teaching with short, English, synthetic source–note pairs. The model classifies claims relative to the supplied source. It has no clinical validation. Do not use it for patient care, triage, diagnosis, treatment or review of real records.

## Identity

| Property | Recorded run |
|---|---|
| Base | Qwen3-1.7B, BF16, MLX |
| Adapter | `outputs/adapters/qwen3_200/` |
| Adapter SHA-256 | `87653b24a505b658de975c513dcdb39360f4b78c64a47db4836afd9968964e35` |
| Fine-tuning | Supervised LoRA, last 16 layers, rank 8, scale 20, dropout 0 |
| Trainable parameters | 4,980,736 |
| Optimization | Adam, learning rate 0.0001, 200 updates, batch size 1, seed 42 |
| Input limit | 512 prompt tokens including instructions and chat formatting |
| Decoding | Greedy, up to 512 generated tokens, thinking disabled |

The app selects the supervised adapter because it had the strongest matched whole-note performance. The separate DPO adapter is an experimental comparison. Gemma 4 12B drafts notes in the optional generation workflow and is outside this model card.

This card describes the released **copy-v1** adapter. Phases 8 and 9 did not change it. The files, hashes and default setting are the same, and the app still uses it unless `GROUNDWORK_VERIFIER` selects another pinned contract.

## Inputs and outputs

For manual verification, supply two nonempty strings, `source` and `generated_note`. Keep one finding per sentence. The first block is the request body. The second shows the `output` field of a successful local response. The API also returns `seconds` for inference time.

```json
{
  "source": "The 62-year-old reports cough for 10 days. They also report headache. They deny nausea.",
  "generated_note": "The patient reports nausea. The patient reports cough for 10 days. The patient reports sore throat."
}
```

```json
{
  "status": "requires_review",
  "unsupported_claims": [
    {"claim": "The patient reports sore throat.", "reason": "The source does not mention sore throat."}
  ],
  "contradicted_claims": [
    {"claim": "The patient reports nausea.", "source_says": "The patient denies nausea."}
  ],
  "supported_claims": ["The patient reports cough for 10 days."],
  "confidence": "high"
}
```

The [schema](src/groundwork/schemas.py) checks types, required fields and status consistency. The [claim check](src/groundwork/baselines/judge.py) compares the returned sentences with the note split at periods followed by whitespace. The demo withholds a verdict if this check fails. A valid response can still be wrong. Reasons and `source_says` are generated text and may paraphrase the source.

## Training and evaluation

The training pool contains four note variants for each of 800 synthetic histories. All examples follow a small set of templates. A simple keyword-and-polarity rule can solve these templates, so high scores on familiar notes say little about understanding. No training note denied a finding that its source never mentions. Supervised learning uses the assistant response tokens as targets. The [training log](results/qwen3_prototype_200.json) records losses and reload verification. The [reference manifest](results/reference_full.json) records local file hashes.

| Held-out test | Schema valid | Scorable | Fully correct | Binary claim F1 |
|---|---:|---:|---:|---:|
| Standard | 400/400 | 324/400 | 310/400 | 97.70% |
| Unfamiliar symptoms and format | 400/400 | 0/400 | 0/400 | Undefined |

F1 covers scorable replies only. Each split has 100 patients with four related notes each. These results use batches of eight. An earlier single-note run got 304 standard notes fully correct. The live UI checks one note at a time. See the [evaluation protocol](results/phase6.md).

## Failure modes

- On unfamiliar notes the verifier routinely paraphrased the claim, breaking the exact-copy requirement. A failed check cannot establish whether a claim is supported. A [Phase 8 audit](results/phase8a_failures.json) of the 400 unfamiliar replies found only 3 of 1,200 sentences copied word for word.
- **Rewording can hide a contradiction.** In 39 audited sentences, the verifier reversed the meaning while rewording and then labelled the result supported. For example, *“Present: joint pain.”* against a source saying the pain is absent came back as *“The patient denies joint pain.”*, labelled supported. The exact-copy check rejects these replies, which is why the app does not accept paraphrases.
- **It adds claims the draft does not make.** 226 of the 400 unfamiliar replies listed more claims than the draft had sentences. The most common addition was the patient's age, copied from the source. The audit's sentence-level counts come from a keyword alignment and are unofficial.
- Every schema-valid test reply reported high confidence. The label offers no way to rank likely errors.
- A note can omit an important fact and still receive `ok`. The task checks only claims present in the note.
- Multiple findings in one sentence, abbreviations, long histories and unfamiliar terminology can violate the training assumptions. Performance across clinical populations, institutions, languages and demographic groups is unknown.
- A wrong source can produce a faithful but medically wrong note. Always inspect the input, output and explanation together.

## Phase 8 research adapters

Phase 8 trained 12 research adapters with the same LoRA recipe: two answer formats, two training sets and three seeds, each with 400 updates. A pilot rerun of the release settings reproduced the released adapter exactly. The **ids-v2** adapters read numbered draft sentences and return only `{"claims":[{"id":1,"label":"supported"}]}`. The server keeps the sentence text and derives the status, and these replies carry no explanation or confidence.

These adapters exist only on the development Mac. They are not published, not registered in the [verifier registry](src/groundwork/checker.py) and not deployed to Modal. Selecting ids-v2 today returns HTTP 503 with no verdict. The [pre-registration](results/phase8_preregistration.md) set the rules a candidate had to pass before it could replace this adapter. A public release would also need matching labels from the Modal PyTorch path.

**Outcome: not promoted.** The released adapter described above is unchanged and remains the live model. The pre-named candidate was ids-v2 trained on v2 data for 400 updates with seed 42. It was tested on synthetic sealed notes with MLX on a Mac, not on the hosted demo. It fully checked 249 of 375 unfamiliar notes, where this adapter checked 0 and a concept-matching rule got 216. It failed two pre-registered rules. On the unfamiliar cells, false alarms rose from 0 to 51 of 988 supported sentences. In an unseen question-and-answer source style, only 104 of 125 replies were valid. On the old standard test it got 263 of 400 notes fully right, against 310 for this adapter. The [Phase 8 results](results/phase8.md) give the full numbers.

Failure modes that remain in the research adapters:

- **Unstable training.** One of the 12 runs (ids-v2 on v1 data, seed 44) learned to call every sentence supported. Seeds also vary widely: the candidate's configuration got 263, 314 and 376 of 400 old standard notes fully right.
- **Missed contradictions.** The candidate missed 112 of 461 sealed contradictions by calling them supported or returning no label. It called another 25 unsupported.
- **Mixed sentences.** When one sentence held two facts with different labels, the candidate flagged 92 of 144 and called the rest supported.
- **Invented sentence numbers.** On the unseen source style, 12 replies labelled IDs that do not exist and 9 repeated IDs until the 512-token limit. The parser rejected all 21, so the app gives no verdict.
- **No explanations or confidence.** The ID format returns labels only.
- **Template data.** The v2 data is still template text. Beating the concept rule shows the models compare attributes such as numbers and sides. It does not show general clinical reading.

## Phase 9 research adapters

Phase 9 trained three more ids-v2 adapters, one for each of seeds 42, 43 and 44, with the same recipe and 400 updates. They used v3 data: the v2 cases, drafts and labels, with sources rewritten evenly in four styles. Like the Phase 8 adapters, they exist only on the development Mac. They are not published, not registered and not deployed.

**Outcome: not promoted.** The released adapter is unchanged and remains the live model. The pre-named candidate, seed 42, was tested with MLX on a Mac on 500 new synthetic sealed notes whose sources used a table or a numbered list, neither seen in training. It fully checked 122 of 250 unfamiliar notes, where this adapter checked 0 and a concept-matching rule got 153. It failed two pre-registered rules:
- With numbered-list sources, only 23 of 250 replies were valid. In 226 the model labelled the source's numbered lines instead of the note's sentences.
- It fell below the concept rule on unfamiliar notes.

Seed 43 missed most contradictions on every test set. The [Phase 9 results](results/phase9.md) give the full numbers.

## Phase 10 research adapters

Phase 10 trained five adapters, one for each of seeds 42 to 46. Each used the same LoRA settings for 1,200 updates, with a learning-rate warm-up and cosine decay, and kept the checkpoint with the lowest validation loss. Every seed kept its last one. They read sources through the **ids-v3** prompt: the server first removes list markers such as `1.` or `2)` from consecutive lines, then numbers the draft's sentences as in ids-v2. The reply format is unchanged. The v4 training data adds 600 old-style v1 drafts to the v3 cases. Like the earlier research adapters, they exist only on the development Mac. They are not published, not registered and not deployed. Selecting ids-v3 in the app returns HTTP 503 with no verdict.

**Outcome: not promoted.** The released adapter is unchanged and remains the live model. The pre-named candidate, seed 42, was tested with MLX on a Mac on 750 new synthetic sealed notes, in three source styles not seen in training. It gave valid replies for all 750. It fully checked 294 of 375 unfamiliar notes, where this adapter checked 2 and a concept-matching rule got 232. It passed every rule that could be run except two:
- **Stability failed.** The five seeds fully checked between 216 and 302 of the 375 unfamiliar notes, beyond the 15-point limit.
- **The false-alarm comparison was inconclusive.**

The [Phase 10 results](results/phase10.md) give the full numbers.

Failure modes that remain in these adapters:
- **False alarms on new wording vary by seed.** On unfamiliar sealed notes the seeds flagged between 52 and 178 of 1,001 supported sentences as contradicted or unsupported. Validation loss did not show which seeds would do this.
- **Numbering the normaliser does not know can still collide.** On "Problem N:" sources with four problems, some seeds labelled the four problems instead of the draft's sentences: 11 of 250 replies for one seed, none for the candidate. The parser rejects these replies, so the app gives no verdict.
- **The old familiar test is no longer independent.** Every seed scored 400 of 400 on it, but drafts from the same templates are now in training.
- **No explanations or confidence, and template data,** as for the Phase 8 adapters.

## Phase 11 research adapters

Phase 11 trained five more adapters, one for each of seeds 42 to 46, with the Phase 10 data and recipe. They use the **ids-v4** contract: the server cleans list markers as in ids-v3, shows the draft's sentences as `[S1]`, `[S2]`, and the reply names each sentence as the string `"S1"`, `"S2"`. Each seed kept the checkpoint that fully checked the most of 625 opened notes in layouts absent from training. Like the earlier research adapters, they exist only on the development Mac. They are not published, not registered and not deployed. The app does not know the ids-v4 contract.

**Outcome: not promoted.** The released adapter is unchanged and remains the live model. The candidate, seed 42 at update 800, was tested with MLX on a Mac on 750 new synthetic sealed notes, in three source layouts not seen in training. It fully checked 291 of 375 unfamiliar notes, where this adapter checked none and a concept-matching rule got 229. The five seeds agreed within 14.4 points. It failed one rule:
- **Valid output failed.** In sources whose lines are coded `S1:`, `S2:`, it gave valid replies for only 81 and 101 of 125 notes. In sources numbered `[1]`, `[2]`, it gave 109 and 103. The rule requires 98% in every cell.

The [Phase 11 results](results/phase11.md) give the full numbers.

Failure modes that remain in these adapters:
- **Sources that imitate the sentence labels.** Every rejected reply labelled the source's coded or numbered lines instead of the draft's sentences. Some kept counting until the 512-token limit. The parser rejects these replies, so the app gives no verdict. Phase 10's adapters fail the same way on `[1]` sources.
- **The other failure modes of the Phase 10 adapters** also apply.

## Availability

[Try the hosted verifier](https://cr1502--groundwork.us-east.modal.run/) with synthetic text. The [Modal deployment](docs/modal.md) uses PyTorch with the published adapter on an NVIDIA GPU. The reported evaluation figures apply to the MLX implementation on Apple Silicon.

The repository includes code, aggregate results and selected synthetic predictions. Download the [supervised MLX adapter](https://huggingface.co/CR1502/Groundwork-Qwen3-1.7B-MLX-LoRA) and the separate [Qwen3 checkpoint](https://huggingface.co/Qwen/Qwen3-1.7B) using the [setup commands](README.md#first-time-setup). See [reproduction instructions](docs/reproduce.md) for the expected files. Groundwork’s original code and documentation use the [MIT License](LICENSE). Check the applicable upstream model terms separately before redistribution.
