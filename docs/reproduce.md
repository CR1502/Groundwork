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

The tests exercise the API with model doubles. Some tests skip when the local Qwen3 tokenizer, the generated v1 or v2 datasets, the saved model replies or `results/phase8.json` are absent. Running tests alone does not verify model inference.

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


## Reproduce Phase 8: sentence IDs and varied data

Phase 8 compares two checker formats. The released **copy-v1** model copies every draft sentence into its answer. The new **ids-v2** model sees numbered sentences and returns only an ID and a label for each. Each format is trained on the original data (v1) and on more varied synthetic data (v2), with three seeds per cell. The [pre-registration](../results/phase8_preregistration.md) fixes the models, the measures and the release rules. The results are in [phase8.md](../results/phase8.md) and [phase8.json](../results/phase8.json).

Run these commands from the repository root, with the environment exports above and the BF16 base in `models/Qwen3-1.7B`.

**Before you start:**
- If `outputs/phase8/` already holds a run, rename it first. The trainer refuses to overwrite an adapter, and the generator refuses to mix model files.
- The v1 splits must exist (see [Prepare a separate run](#prepare-a-separate-run), or run `python -m groundwork.data.split` from the root).

```sh
"$py" -m groundwork.data.build_v2              # byte-identical to data/v2/manifest.json
shasum -a 256 data/v2/*.jsonl data/v2/sealed/test.jsonl
for d in v1 v2; do for c in copy-v1 ids-v2; do for s in 42 43 44; do
    "$py" -m groundwork.training.phase8_train --data $d --contract $c --steps 400 --seed $s
done; done; done
```

Compare the hashes with the [pre-registration](../results/phase8_preregistration.md#data-fingerprints).

**Training.** Each run takes about 4–6 minutes and peaks at about 4.8 GB of MLX memory. The run saves `train_report.json` beside the adapter. That report includes the loss curve, the answer tokens trained and a reload check.

**Pipeline check.** To confirm your training pipeline before starting, train `--data v1 --contract copy-v1 --steps 200 --seed 42 --root outputs/phase8/pilot`. Its weights should equal the released `outputs/adapters/qwen3_200` exactly.

Next, generate replies. Use one fresh process per model. The sealed test only runs with `--sealed` when the pre-registration file is committed and unchanged.

```sh
for m in release copy-v1_v1_400_s42 copy-v1_v1_400_s43 copy-v1_v1_400_s44 \
         ids-v2_v1_400_s42 ids-v2_v1_400_s43 ids-v2_v1_400_s44 \
         copy-v1_v2_400_s42 copy-v1_v2_400_s43 copy-v1_v2_400_s44 \
         ids-v2_v2_400_s42 ids-v2_v2_400_s43 ids-v2_v2_400_s44; do
    "$py" -m groundwork.evaluation.phase8_generate $m v1_test v1_ood v2_validation v2_dev v2_sealed --sealed
done
"$py" -m groundwork.evaluation.phase8 --output outputs/phase8/phase8_replay.json
```

**Scoring.** Pass `--output` as shown so the published `results/phase8.json` stays unchanged. Raw replies stay in `outputs/phase8/generations/`. Rerunning a model skips finished batches, and it stops if the model files or rows changed.

## Reproduce Phase 9: mixed source styles

Phase 9 retrains the ids-v2 model on the same cases, drafts and labels as v2. Only the source text changes: it is rewritten in four styles (narrative, field list, question-and-answer and bullets). The models are tested on a new sealed test whose sources use two styles never seen in training, a pipe table and a numbered list. The [pre-registration](../results/phase9_preregistration.md) fixes the models, the measures and the release rules.

**Before you start:**
- Phase 9 reuses the Phase 8 adapters and two sets of saved Phase 8 replies, so run Phase 8 first.
- If `outputs/phase9/` already holds a run, rename it first.

```sh
"$py" -m groundwork.data.build_v3              # byte-identical to data/v3/manifest.json
shasum -a 256 data/v3/*.jsonl data/v3/sealed/test.jsonl
for s in 42 43 44; do
    "$py" -m groundwork.training.phase8_train --data v3 --contract ids-v2 --steps 400 --seed $s \
        --root outputs/phase9/adapters
done
```

Compare the hashes with the [pre-registration](../results/phase9_preregistration.md#data-fingerprints). The v3 build also rebuilds the Phase 8 sealed cells in memory and checks their hash, without writing them.

Next, generate replies with one fresh process per model. Both sealed sets only run with `--sealed` when the Phase 9 pre-registration is committed and unchanged.

```sh
for s in 42 43 44; do
    "$py" -m groundwork.evaluation.phase9_generate ids-v2_v3_400_s$s \
        v3_sealed v2_sealed v3_dev_style v3_validation v3_dev v1_test v1_ood --sealed
done
for m in release ids-v2_v2_400_s42 copy-v1_v2_400_s42 ids-v2_v2_400_s43 ids-v2_v2_400_s44; do
    "$py" -m groundwork.evaluation.phase9_generate $m v3_sealed v3_dev_style --sealed
done
"$py" -m groundwork.evaluation.phase9 --output outputs/phase9/phase9_replay.json
```

**Scoring.** Scoring reads the Phase 8 candidate's replies on the Phase 8 sealed test and the release's replies on `v1_test` from `outputs/phase8/generations/`, so neither set is opened again. It checks the data against the pre-registered fingerprints. Training and generation took about 1 hour 45 minutes on an M3 Pro, so keep the Mac awake, for example with `caffeinate -i -s`.

## Reproduce Phase 10: list-safe prompts and steadier training

Phase 10 removes list markers from the source before the model sees it (the ids-v3 prompt). It trains five seeds for 1,200 updates each, keeping the checkpoint with the lowest validation loss. Training adds 600 old-style v1 drafts. The models are tested on a new sealed test in three source styles never seen in training. The [pre-registration](../results/phase10_preregistration.md) fixes the recipe, the models, the measures and the release rules.

**Before you start:**
- Phase 10 reuses the Phase 8 and 9 adapters and two sets of saved Phase 8 replies, so run Phases 8 and 9 first.
- If `outputs/phase10/` already holds a run, rename it first.

**The diagnostic that chose the normaliser** reruns the Phase 9 adapters on the opened Phase 9 numbered notes, with the list markers rewritten. Its `score` step rewrites `results/phase10_diagnostic.json`, so check `git diff` afterwards.

```sh
for s in 42 43 44; do
    "$py" -m groundwork.evaluation.numbering_diagnostic run ids-v2_v3_400_s$s
done
"$py" -m groundwork.evaluation.numbering_diagnostic score
```

**Data and training:**

```sh
"$py" -m groundwork.data.build_v4              # byte-identical to data/v4/manifest.json
shasum -a 256 data/v4/*.jsonl data/v4/sealed/test.jsonl
for s in 42 43 44 45 46; do
    "$py" -m groundwork.training.phase10_train --seed $s
done
```

Compare the hashes with the [pre-registration](../results/phase10_preregistration.md#data-fingerprints). Each run writes its checkpoints to `outputs/phase10/adapters/ids-v3_v4_1200_s<seed>/checkpoints/`. It copies the selected one to the run's top level and checks that it reloads with the same outputs. If a run crashes, delete its partial directory before training that seed again.

**Replies and scoring.** Generate replies with one fresh process per model. The new sealed test only runs with `--sealed`, when the Phase 10 pre-registration is committed and unchanged, and only for the nine models it names.

```sh
for s in 42 43 44 45 46; do
    sets=(v4_sealed v3_sealed v4_validation v3_dev v3_dev_style v1_test)
    if [ $s = 42 ]; then sets+=(v2_sealed v1_ood); fi
    "$py" -m groundwork.evaluation.phase10_generate ids-v3_v4_1200_s$s "${sets[@]}" --sealed
done
for m in release copy-v1_v2_400_s42 ids-v2_v3_400_s42 ids-v2_v3_400_s42@ids-v3; do
    "$py" -m groundwork.evaluation.phase10_generate $m v4_sealed --sealed
done
"$py" -m groundwork.evaluation.phase10 --output outputs/phase10/phase10_replay.json
```

The array syntax needs zsh or bash. `ids-v2_v3_400_s42@ids-v3` runs the Phase 9 adapter with the ids-v3 prompt, and its replies are saved under `ids-v2_v3_400_s42_as_ids-v3`. Scoring reads the same two Phase 8 reply sets as Phase 9. It checks the data and each run's training file against the pre-registered fingerprints. Training and generation took about 3 hours 47 minutes on an M3 Pro, so keep the Mac awake, for example with `caffeinate -i -s`.

## Reproduce Phase 11: S-labels and selection on unseen layouts

Phase 11 marks the draft's sentences `[S1]`, `[S2]` and asks for replies that name them as `"S1"`, `"S2"` (the ids-v4 contract). It trains five seeds with the Phase 10 data and recipe. Each seed's checkpoint, and the candidate seed, are chosen on 625 opened unfamiliar notes in layouts never seen in training. The models are then tested on a new sealed test in three more unseen layouts. The [pre-registration](../results/phase11_preregistration.md) fixes the recipe, the selection rules, the models, the measures and the release rules.

**Before you start:**
- Phase 11 reuses the Phase 8 and Phase 10 adapters, the opened Phase 9 and 10 sealed tests and two sets of saved Phase 8 replies. Run Phases 8 to 10 first.
- If `outputs/phase11/` already holds a run, rename it first.

**Data and training:**

```sh
"$py" -m groundwork.data.build_v5              # byte-identical to data/v5/manifest.json
shasum -a 256 data/v5/sealed/test.jsonl data/v4/*.jsonl
for s in 42 43 44 45 46; do
    "$py" -m groundwork.training.phase11_train --seed $s
    for step in 400 600 800 1000 1200; do
        "$py" -m groundwork.evaluation.phase11_generate ids-v4_v4_1200_s$s-c$step selection
    done
done
"$py" -m groundwork.evaluation.phase11_select
```

Compare the hashes with the [pre-registration](../results/phase11_preregistration.md#data-fingerprints). Each run writes its five checkpoints to `outputs/phase11/adapters/ids-v4_v4_1200_s<seed>/checkpoints/`. `phase11_select` scores every checkpoint on the selection set, copies each seed's chosen checkpoint to the run's top level, and writes `outputs/phase11/selection.json`. It refuses to run if that file or any copied adapter already exists. If a run crashes, delete its partial directory, or the partial selection files, by hand before running that step again.

**Replies and scoring.** The new sealed test only runs with `--sealed`, when the Phase 11 pre-registration is committed and unchanged, and `selection.json` matches every run's adapter. It runs only for the models the pre-registration names.

```sh
cand=$("$py" -c "import json;print(json.load(open('outputs/phase11/selection.json'))['candidate_seed'])")
for s in 42 43 44 45 46; do
    sets=(v5_sealed v1_test)
    if [ $s = $cand ]; then sets+=(v2_sealed v1_ood); fi
    "$py" -m groundwork.evaluation.phase11_generate ids-v4_v4_1200_s$s "${sets[@]}" --sealed
done
for m in ids-v4_v4_1200_s42-c1000 ids-v4_v4_1200_s43-c1000 ids-v4_v4_1200_s45-c1200 \
         release copy-v1_v2_400_s42 ids-v3_v4_1200_s42; do
    "$py" -m groundwork.evaluation.phase11_generate $m v5_sealed --sealed
done
"$py" -m groundwork.evaluation.phase11 --output outputs/phase11/phase11_replay.json
```

The three `-c` names are the seeds whose lowest-validation-loss checkpoint differs from the chosen one; `phase11_generate.sealed_models()` lists the names the gate allows. Scoring repeats the checkpoint selection from the saved replies and checks it against `selection.json`, the training reports and the pre-registered fingerprints. Training, selection and generation took 6 hours 52 minutes on an M3 Pro, so keep the Mac awake, for example with `caffeinate -dims`.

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
