# Evaluating five Qwen3 configurations

**Keep the supervised BF16 adapter as the research baseline.** It got 310 of 400 standard notes fully correct. On the 400 out-of-distribution (OOD) notes, no configuration produced a reply that passed both the schema and exact-claim checks. These are synthetic experiments. They provide no evidence of readiness for clinical use.

## Matched Qwen3-1.7B comparison

All runs used MLX, greedy decoding, thinking disabled, the same prompt and 512-token limit, and batches of eight. Each test split contains four notes per synthetic patient for 100 patients. The splits have distinct patients. The standard and OOD cases were previously evaluated in Phase 4, so these are repeated benchmarks. Each row below uses the same 400 standard notes.

| Configuration | Valid JSON | Valid schema | Scorable | Fully correct | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Untuned BF16 | 400 | 0 | 0 | 0% | — | — | — |
| Supervised BF16 | 400 | 400 | 324 | 77.50% | 100% | 95.50% | 97.70% |
| Supervised 4-bit | 399 | 392 | 286 | 63.25% | 100% | 87.50% | 93.33% |
| DPO BF16 | 202 | 127 | 95 | 23.75% | 100% | 100% | 100% |
| DPO 4-bit | 208 | 108 | 58 | 14.50% | 100% | 100% | 100% |

Scorable replies pass the schema and return every original claim exactly once. Precision, recall and F1 measure binary error detection only within those replies. Fully correct requires the right status and all three-way claim labels, counting every note in the denominator. Explanation quality is ungraded. The [full scores](phase6.json) include confusion matrices and paired comparisons. Undefined metrics appear as null.

The [200-step DPO run](qwen3_dpo_200.json) used one seeded sample of 200 of 3,200 training pairs and a learning rate of 0.000005. Validation preference loss fell from 0.693 to 0.0028 on 12 pairs. Free generation deteriorated. Compared with supervised BF16, DPO lost 235 previously correct standard notes and gained 20. Of the remaining 305 failures, 198 were invalid JSON, 75 more failed the schema, and 32 failed claim coverage. The perfect conditional F1 therefore hides a major reliability loss. This experiment evaluates a single recipe and seed.

## Generalization and confidence

| Configuration | OOD valid schema / 400 | OOD scorable / 400 | Correct after rephrasing / 100 |
|---|---:|---:|---:|
| Untuned BF16 | 0 | 0 | 0 |
| Supervised BF16 | 400 | 0 | 46 |
| Supervised 4-bit | 400 | 0 | 28 |
| DPO BF16 | 206 | 0 | 15 |
| DPO 4-bit | 169 | 0 | 2 |

The original OOD subset scored 0/100 for every model. The diagnostic changed only generated-note phrasing and the matching gold spans, retaining the same source, symptoms and patient. One note per patient rotated through the four error patterns. The improvement implicates phrasing as one failure mode. OOD claim-level F1 and the F1 generalization gap are undefined. A verbatim mismatch alone cannot establish whether the model understood a clinical fact.

Every schema-valid test reply reported high confidence. Confidence could not rank cases by risk. For each configuration we mapped each confidence label to the observed fraction fully correct among schema-valid validation replies on a fixed 100-note subset. For supervised BF16, high mapped to 73/99, or 73.74%. Observed accuracy was 77.5% on standard notes and 0% on OOD. The corresponding absolute calibration gaps were 3.76 and 73.74 percentage points. Brier scores were 0.176 and 0.544. These describe a fitted constant probability. The model supplies no numeric probabilities. Invalid schemas and levels absent from validation have no mapped probability.

## Resource measurements

| Configuration | Parameter GB | Serial peak MLX GB | Mean seconds | Median seconds |
|---|---:|---:|---:|---:|
| Untuned BF16 | 3.44 | 3.77 | 4.38 | 4.40 |
| Supervised BF16 | 3.46 | 3.97 | 2.02 | 2.11 |
| Supervised 4-bit | 0.99 | 1.49 | 0.86 | 0.82 |
| DPO BF16 | 3.46 | 3.97 | 2.99 | 2.06 |
| DPO 4-bit | 0.99 | 1.49 | 2.84 | 1.07 |

Timing used the same 12 single validation prompts after one warmup, excluding model preparation. Peak MLX allocation excludes loading and conversion. GB uses decimal units. Generation times vary with output length and machine load. Quantization used MLX affine 4-bit base weights in groups of 64 with unchanged LoRA adapters. It cut supervised parameter memory by about 71% and cost 14.25 accuracy points.

## Earlier comparisons and reproducibility

The [earlier comparison](benchmark.json) includes the overlap rule and cached Ollama baselines. Gemma 4 12B got 310/400 standard and 227/400 OOD notes fully right under a different prompt, constrained decoding and runtime. Earlier single-note supervised Qwen3 scored 304/400 standard compared with 310/400 in this batched run. Keep those protocols separate.

### Reproduce the comparison

Follow the [reproduction guide](../docs/reproduce.md) from the beginning. It creates a separate run directory, trains both adapters and generates the five sets of replies. If that directory is already prepared, resume at [matched evaluation](../docs/reproduce.md#reproduce-the-matched-evaluation).

Run the scoring command inside the replay directory. It writes `results/phase6.json` relative to the current directory, so running it from the repository root can replace the published report. Raw replies stay in the ignored `outputs/` directory.
