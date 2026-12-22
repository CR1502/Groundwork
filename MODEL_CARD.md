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

The training pool contains four note variants for each of 800 synthetic histories. All examples follow a small set of templates. Supervised learning uses the assistant response tokens as targets. The [training log](results/qwen3_prototype_200.json) records losses and reload verification. The [reference manifest](results/reference_full.json) records local file hashes.

| Held-out test | Schema valid | Scorable | Fully correct | Binary claim F1 |
|---|---:|---:|---:|---:|
| Standard | 400/400 | 324/400 | 310/400 | 97.70% |
| Unfamiliar symptoms and format | 400/400 | 0/400 | 0/400 | Undefined |

F1 covers scorable replies only. Each split has 100 patients with four related notes each. These results use batches of eight. An earlier single-note run got 304 standard notes fully correct. The live UI checks one note at a time. See the [evaluation protocol](results/phase6.md).

## Failure modes

- On unfamiliar notes the verifier routinely paraphrased the claim, breaking the exact-copy requirement. A failed check cannot establish whether a claim is supported.
- Every schema-valid test reply reported high confidence. The label offers no way to rank likely errors.
- A note can omit an important fact and still receive `ok`. The task checks only claims present in the note.
- Multiple findings in one sentence, abbreviations, long histories and unfamiliar terminology can violate the training assumptions. Performance across clinical populations, institutions, languages and demographic groups is unknown.
- A wrong source can produce a faithful but medically wrong note. Always inspect the input, output and explanation together.

## Availability

[Try the hosted verifier](https://cr1502--groundwork.us-east.modal.run/) with synthetic text. The [Modal deployment](docs/modal.md) uses PyTorch with the published adapter on an NVIDIA GPU. The reported evaluation figures apply to the MLX implementation on Apple Silicon.

The repository includes code, aggregate results and selected synthetic predictions. Download the [supervised MLX adapter](https://huggingface.co/CR1502/Groundwork-Qwen3-1.7B-MLX-LoRA) and the separate [Qwen3 checkpoint](https://huggingface.co/Qwen/Qwen3-1.7B) using the [setup commands](README.md#first-time-setup). See [reproduction instructions](docs/reproduce.md) for the expected files. Groundwork’s original code and documentation use the [MIT License](LICENSE). Check the applicable upstream model terms separately before redistribution.
