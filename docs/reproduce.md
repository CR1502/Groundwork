# Reproducing Groundwork

**Just want to use the app?** Follow the [one-time setup](../README.md#first-time-setup) to download the [trained adapter](https://huggingface.co/CR1502/Groundwork-Qwen3-1.7B-MLX-LoRA) and launch the server without training. This guide is for people who want to rerun the experiments.

The [preview](../README.md#try-the-demo) needs only Python 3. Live inference and training were tested on macOS with an M3 Pro, 18 GB unified memory and Python 3.12. Commands below assume a shell in the repository root. Keep the same terminal open through the training steps.

## Environment and model files

1. Install uv and run the environment setup below. The first sync may fetch Python and locked dependencies.
2. Follow [steps 1 and 2](../README.md#first-time-setup) to place the trainable BF16 Qwen3-1.7B checkpoint and tokenizer in `models/Qwen3-1.7B/`. The original layout has two safetensors shards, their index, config and tokenizer files. Compare local hashes with the model entries in [reference_full.json](../results/reference_full.json). The recorded hashes identify the files used here. The quick start pins an upstream revision for repeatable downloads. The original run recorded file hashes rather than a revision ID. A GGUF file cannot substitute for these MLX training inputs.
3. To generate drafts, start the local Ollama service and confirm `ollama list` includes `gemma4:12b`. Verification alone needs no Gemma model. The two earlier GGUF baselines are optional.
4. For PDF import, check `swift --version` on macOS. A document with scans or blank pages may fail extraction. Paste synthetic text instead.

```sh
uv sync --locked --python 3.12
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export PYTHONPATH="$PWD/src"
.venv/bin/python -m pytest -q
```

The tests exercise the API with model doubles. A tokenizer check skips when the local tokenizer is absent. Running tests alone does not verify model inference.

## Prepare a separate run

Training refuses to overwrite existing adapters or reports. A fresh clone already includes the published reports. Use a new working directory under ignored `outputs/` so those reports stay intact. All remaining experiment commands use paths relative to that directory.

```sh
repo="$PWD"
py="$repo/.venv/bin/python"
mkdir -p outputs
run=$(mktemp -d "$repo/outputs/replay.XXXXXX")
mkdir "$run/results"
ln -s "$repo/models" "$run/models"
cd "$run"
"$py" -m groundwork.data.split
"$py" -m groundwork.training.prepare
"$py" -m groundwork.training.preferences
"$py" -m groundwork.baselines.overlap > results/overlap.json
wc -l data/splits/train.jsonl data/splits/validation.jsonl data/splits/test.jsonl data/ood/test.jsonl
```

Expect 3,200, 400, 400 and 400 lines. The generator splits patients before making variants. Training data includes 3,200 preference pairs, one per note. The overlap threshold should be 0.65. Save the value of `$run` if you plan to resume later.

## Train the application adapter

For a full research replay, train inside the new experiment directory even if you already set up the live app. This produces the training log needed by the dashboard exporter.

```sh
"$py" -m groundwork.training.prototype --model qwen3 --steps 200
```

The trainer checks that the saved adapter reproduces the final validation prompt logits after reload. This step used about 4.77 GB peak MLX allocation in the recorded run. Keep this adapter in the replay directory for research. The live checker only accepts the exact published files. For live inference, use the [pinned downloads](../README.md#first-time-setup). Stop the live server before memory-intensive experiments.

## Reproduce the preference experiment

These steps are optional for using the app. Continue inside the experiment directory with the supervised adapter present there. Reference scoring took about 70 minutes on the development Mac. It saves every 25 pairs. Rerunning the same command resumes a matching checkpoint.

```sh
"$py" -m groundwork.training.reference_full
"$py" -m groundwork.training.train_dpo --steps 10
"$py" -m groundwork.training.train_dpo --steps 200
```

Both experiments start from the supervised adapter. The 200 updates use 200 sampled pairs, not an entire epoch. The frozen scores are reused. Changing the model, tokenizer, training file or adapter invalidates the reference cache.

## Reproduce the matched evaluation

This is a long local inference run. Each variant processes 400 standard, 400 unfamiliar, 100 validation and 100 rephrased notes plus a separate timing probe. Use a fresh process per variant. If interrupted, rerun the same variant to continue from saved batches.

```sh
for variant in base sft sft4 dpo dpo4
do
    "$py" -m groundwork.evaluation.phase6_generate "$variant" || break
done
"$py" -m groundwork.evaluation.phase6
```

Compare `$run/results/phase6.json` with [the recorded report](../results/phase6.json). Hardware, runtime and batch shape can affect exact predictions. The earlier Ollama results are a separate experiment. To rebuild the dashboard with those historical baselines and your new MLX results, the following optional commands **replace the tracked web data**. The exporter writes beside its source code.

```sh
cp "$repo/results/benchmark.json" results/benchmark.json
"$py" -m groundwork.evaluation.export_dashboard
cd "$repo"
git diff --stat -- src/groundwork/web/research.json
```

## Browser checks

With the preview on port 8000 and the live app on port 8765, run `node tests/browser_review.cjs` from the repository root. The optional script needs a locally resolvable Playwright package and Chromium. Set `CHROMIUM_PATH` if using an existing browser executable. The script simulates generation and a failed check to test draft recovery, keyboard navigation, layout and network destinations. For a real inference check, use the synthetic example in the README.

## Troubleshooting

| Symptom | Action |
|---|---|
| The site shows Example mode | Open the FastAPI server on port 8765. The static server on 8000 only serves saved examples. |
| Address already in use | Check whether the existing local URL is serving Groundwork before starting another server. |
| Local weights unavailable | Check the model directory and the adapter directory. The adapter requires both `adapter_config.json` and `adapters.safetensors`. |
| Check incomplete | Inspect the original source and draft. Shorten long inputs and separate claims into sentences. A failed check gives no verdict. |
| Training reports already exist | Start a new replay directory. Keep the original results for comparison. |
