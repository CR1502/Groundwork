# Groundwork

Groundwork will check whether each claim in an AI-generated clinical note
is supported by its source. It will flag missing evidence and contradictions
separately. It cannot verify whether the source itself is medically correct.

## Research question

How close can a small local model get to a large prompted judge on claim
precision and recall? We will measure both baselines before training, then
compare them with the fine-tuned models on the same held-out examples.

## Plan

1. Define the input and output format and label five examples by hand.
2. Generate synthetic notes, split by patient and reserve unfamiliar cases.
3. Measure a text overlap baseline and a large prompted judge.
4. Fine-tune with LoRA and measure again.
5. Tune with preference pairs using DPO.
6. Evaluate accuracy, JSON validity, confidence, speed and memory across model sizes and quantization levels.
7. Package a local CLI and report the results.

## Data and models

Use only synthetic or public data. Never use real patient records.
Only the large judge baseline may use a remote model, with synthetic data only.

Local inference will use Ollama with these models in order:

- `hf.co/unsloth/SmolLM2-360M-Instruct-GGUF:Q4_K_M`
- `hf.co/unsloth/Qwen3-1.7B-GGUF:Q4_K_M` with `/no_think` appended to every prompt

Training requires separate trainable weights.

## Status

Scaffold only. No runnable checks or training yet.
