# Reproducing Groundwork

**Just want to use the app?** Follow the [one-time setup](../README.md#first-time-setup) to download the [trained adapter](https://huggingface.co/CR1502/Groundwork-Qwen3-1.7B-MLX-LoRA) and launch the server without training. This guide is for people who want to rerun the experiments.

The [static preview](../README.md#run-a-model-free-preview-on-your-computer) needs only Git and Python 3. The experiments below were tested on an M3 Pro with 18 GB unified memory and Python 3.12. Keep one terminal open throughout.

## Environment and model files

1. Complete [step 1 of the Mac setup](../README.md#first-time-setup) to clone the repository and install the locked dependencies with uv. Start in the repository root.
2. For training and evaluation, complete step 2 to download the BF16 Qwen3-1.7B checkpoint and tokenizer **before** enabling offline mode below. You can skip the download to just prepare the data. These experiments train their own adapter and need neither Ollama nor Gemma.
3. For a full replay, compare files in `models/Qwen3-1.7B/` with the hashes in [reference_full.json](../results/reference_full.json). MLX needs the original Safetensors shards, index, config and tokenizer files. A GGUF file will not work.

```sh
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
printf "Replay folder: %s\n" "$run"
cd "$run"
"$py" -m groundwork.data.split
"$py" -m groundwork.training.prepare
"$py" -m groundwork.training.preferences
"$py" -m groundwork.baselines.overlap > results/overlap.json
wc -l data/splits/train.jsonl data/splits/validation.jsonl data/splits/test.jsonl data/ood/test.jsonl
```

Expect 3,200, 400, 400 and 400 lines. The generator splits patients before making variants. Training data includes 3,200 preference pairs, one per note. The overlap threshold should be 0.65. If you only wanted to rebuild the data, stop here and run `cd "$repo"`. To resume later, restore the environment exports from the repository root, set `repo="$PWD"`, `py="$repo/.venv/bin/python"` and `run` to the saved absolute replay path, then run `cd "$run"`.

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
(
    set -e
    for variant in base sft sft4 dpo dpo4
    do
        "$py" -m groundwork.evaluation.phase6_generate "$variant"
    done
    "$py" -m groundwork.evaluation.phase6
)
```

Compare `$run/results/phase6.json` with [the recorded report](../results/phase6.json). Hardware, runtime and batch shape can affect exact predictions. The earlier Ollama results are a separate experiment. The optional preview below combines those historical baselines with your new results in a separate copy of the website. The repository dashboard stays unchanged.

```sh
cp "$repo/results/benchmark.json" "$run/results/benchmark.json"
mkdir -p "$run/web"
cp -R "$repo/src/groundwork/web/." "$run/web/"
"$py" -m groundwork.evaluation.export_dashboard --output "$run/web/research.json" &&
    "$py" -m http.server 8001 --bind 127.0.0.1 --directory "$run/web"
```

Open [your replay dashboard](http://127.0.0.1:8001/#benchmarks). Press Ctrl+C to stop the preview and run `cd "$repo"` to return to the repository.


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
