# Groundwork

**[Try Groundwork live](https://cr1502--groundwork.us-east.modal.run/)** · [Explore benchmarks](results/phase6.md) · [Download the adapter](https://huggingface.co/CR1502/Groundwork-Qwen3-1.7B-MLX-LoRA)

Groundwork checks whether a draft clinical note agrees with a synthetic source. Paste a history, upload a document, or bring your own draft. Gemma 4 can write the note. A fine-tuned Qwen3 model checks each sentence.

If the source says *“They deny nausea,”* a draft that says *“The patient reports nausea”* contradicts it. If the draft adds a sore throat the source never mentions, that claim is unsupported.

> **Use synthetic data only.** The online demo sends text and files to Modal. Never enter real patient information. Groundwork cannot establish medical truth, guarantee completeness or guide care.

## Try the demo

1. Open [Groundwork in your browser](https://cr1502--groundwork.us-east.modal.run/). No installation or API key is required.
2. Leave the prefilled source in place. Click **Generate & verify** once. The first draft after inactivity can take a few minutes while the GPU starts.
3. Review the draft and its claim labels. Try the [deliberately flawed draft](#check-a-draft-you-wrote) to see how the checker handles different errors.

The [benchmarks](https://cr1502--groundwork.us-east.modal.run/#benchmarks) show saved experiments on Apple Silicon. The online demo runs on NVIDIA GPUs. Predictions and timings can differ.

## Choose a setup

| Goal | Requirements | Instructions |
|---|---|---|
| Use both models online | Browser | [Live demo](#try-the-demo) |
| Explore saved examples offline | Git and Python 3 | [Local preview on port 8000](#run-a-model-free-preview-on-your-computer) |
| Check your own synthetic draft locally | Apple Silicon Mac, uv, Qwen3 and adapter | [Mac setup on port 8765](#first-time-setup) |
| Generate a draft locally | Mac setup plus Ollama and Gemma 4 | [Automatic drafting](#generate-a-note-from-a-source) |
| Repeat the research | Apple Silicon Mac and Python 3.12 | [Reproduction guide](docs/reproduce.md) |
| Host your own instance | Modal account and uv | [Deployment guide](docs/modal.md) |

[Results](#what-the-experiment-found) · [Phase 8](#phase-8-sentence-ids-and-varied-data) · [Phase 9](#phase-9-mixed-source-styles) · [Architecture](#architecture) · [Local API](#local-api) · [Troubleshooting](#troubleshooting) · [Tests](#run-the-tests)

![Local checker showing three supported claims in a synthetic cough example.](docs/images/local-check.png)

### Run a model-free preview on your computer

This optional preview serves saved examples only. If you already cloned Groundwork, run the last line from the project root.

```sh
git clone https://github.com/CR1502/Groundwork.git
cd Groundwork
python3 -m http.server 8000 --bind 127.0.0.1 --directory src/groundwork/web
```

Open the [note checker](http://127.0.0.1:8000/#checker) to explore five hand-labeled examples. The [benchmarks dashboard](http://127.0.0.1:8000/#benchmarks) includes **50 synthetic cases and 250 saved model replies**. Try switching from Supervised to DPO, then compare F1 with whole-note accuracy. Select an unfamiliar case to see what happened to the wording.

![The dashboard compares whole-note accuracy across five Qwen3 configurations and shows the source beside the generated note.](docs/images/benchmarks.png)

Press **Control+C** in that terminal to stop the preview. You can skip this server entirely when using the online demo or the local checker.

## Run the live checker

These steps run inference on your own Apple Silicon Mac using MLX. We tested an M3 Pro with 18 GB unified memory. On other platforms, use the [online demo](#try-the-demo).

### First-time setup

**1. Prepare the project.** You need Git and a terminal. Install [uv](https://docs.astral.sh/uv/getting-started/installation/). If you already cloned Groundwork, open a terminal in that folder and run only the last line.

```sh
git clone https://github.com/CR1502/Groundwork.git
cd Groundwork
uv sync --locked --python 3.12
```

**2. Get the verifier.** Skip this download if you already have the matching [Qwen3-1.7B files](https://huggingface.co/Qwen/Qwen3-1.7B/tree/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e) in `models/Qwen3-1.7B/`. Allow about 4.1 GB for the model. The local checker expects the BF16 Safetensors checkpoint and tokenizer. An Ollama or GGUF copy uses a different format.

```sh
.venv/bin/hf download Qwen/Qwen3-1.7B \
  --revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e \
  --local-dir models/Qwen3-1.7B
```

**3. Download the [trained adapter](https://huggingface.co/CR1502/Groundwork-Qwen3-1.7B-MLX-LoRA).** This small update teaches Qwen3 how to label claims. It is about 20 MB. Skip this step if you already have the matching files. If you trained a different adapter in this folder, keep it in a separate directory before downloading.

```sh
.venv/bin/hf download CR1502/Groundwork-Qwen3-1.7B-MLX-LoRA \
  adapters.safetensors adapter_config.json \
  --revision dfb56dafe9d9f3ab2e7e6eadbbeca58a47d116c7 \
  --local-dir outputs/adapters/qwen3_200
```

You can now [start the server](#start-the-server) and choose **Verify existing note**. No training is required. To train your own adapter or repeat the benchmarks, follow the [reproduction guide](docs/reproduce.md).

**4. Optional automatic drafting.** Install and open [Ollama](https://ollama.com/download/mac). Run `ollama list` first. If [Gemma 4 12B](https://ollama.com/library/gemma4:12b) is missing, download it once with the following command.

```sh
ollama pull gemma4:12b
```

Keep Ollama running while generating drafts. For PDF import, check that `swift --version` works on macOS. You can also paste text or import TXT and DOCX files.

### Start the server

```sh
PYTHONPATH=src .venv/bin/python -m groundwork.server
```

Open [the live checker](http://127.0.0.1:8765/#checker). Keep the terminal open while you work. Press **Control+C** in that terminal to stop the server.

### Generate a note from a source

1. Select **Generate & verify**. You only need the source.
2. Import a TXT, DOCX or PDF file and review the extracted text, or paste this synthetic history.

   ```text
   The 62-year-old reports cough for 10 days. They also report headache. They deny nausea.
   ```

3. Click **Generate & verify**. Gemma 4 writes the draft. Qwen3 then checks it against the original history.
4. Compare the draft with the source, including any details the draft left out. If the check fails, the draft remains available for manual review.

### Check a draft you wrote

Select **Verify existing note** in the online demo or local checker. Fill in both fields.

**Source document**

```text
The 62-year-old reports cough for 10 days. They also report headache. They deny nausea.
```

**Existing note**

```text
The patient reports nausea. The patient reports cough for 10 days. The patient reports sore throat.
```

Click **Check note**. Here is the answer key for manual comparison. The model can disagree or fail to return a complete check.

| Draft sentence | Expected finding |
|---|---|
| The patient reports nausea. | Contradicted. The source denies nausea. |
| The patient reports cough for 10 days. | Supported. The duration agrees. |
| The patient reports sore throat. | Unsupported. The source never mentions sore throat. |

The draft omits the headache. The checker evaluates claims that appear in the draft, so it does not flag this omission.

### Read the verdict

The interface shows each sentence and the number of flagged claims. The [local API](#local-api) also returns a status code in the JSON result.

- **`ok`** means the verifier labeled every draft sentence as supported. Compare the source separately for omissions.
- **`requires_review`** means the verifier flagged at least one unsupported or contradicted sentence.
- **Check incomplete** means there is no verdict. For example, if the verifier paraphrases a draft sentence, the app cannot reliably match the label back to the original text.

## What the experiment found

This section reports the earlier Phase 6 results for the released adapter. [Phase 8](#phase-8-sentence-ids-and-varied-data) follows below.

The experiment used **4,400 synthetic notes** from 1,100 patient histories. Each history produced four drafts with zero, one or two errors. All variants of a history stayed in the same split. The unfamiliar test set changed both symptom vocabulary and writing style.

Supervised fine-tuning trained a small set of weights (a LoRA adapter) on labeled answers. Direct preference optimization (DPO) then trained the model to prefer a correct answer over a flawed one. Each stage ran for 200 updates.

The supervised adapter got **310 of 400 standard notes** fully right. After preference tuning, the model got only **95** right, despite perfect F1 on the replies it could score. Here is where the 400 DPO replies went.

| Outcome | Notes |
|---|---:|
| Invalid JSON | 198 |
| Valid JSON with an invalid response structure | 75 |
| Missing, repeated or rewritten claims | 32 |
| Scorable and fully correct | 95 |

**F1 measures error detection on scorable replies only.** The 95 surviving replies earned 100% F1. Whole-note accuracy counts every attempt, so the same run scored 95 ÷ 400 = **23.75%**. This is why the live checker uses the supervised adapter.

### Matched comparison (Phase 6)

All five configurations used the same prompts, greedy decoding and batches of eight.

| Qwen3 1.7B | Scorable standard notes | Fully correct standard notes | Fully correct unfamiliar notes |
|---|---:|---:|---:|
| Untuned | 0/400 | 0% | 0% |
| Supervised LoRA | 324/400 | **77.50%** | 0% |
| Supervised LoRA, 4-bit | 286/400 | 63.25% | 0% |
| DPO | 95/400 | 23.75% | 0% |
| DPO, 4-bit | 58/400 | 14.50% | 0% |

A scorable reply must pass the schema and copy every sentence exactly once. A fully correct note must also have the right status and every category correct. On unfamiliar notes, **no reply met the coverage requirement**. Rephrasing the same facts in familiar language recovered 46 of 100 cases for the supervised model. [See the matched evaluation](results/phase6.json).

These numbers evaluate the verifier on controlled synthetic notes. They do not measure the quality of drafts generated by Gemma in the live application.

For training details and earlier baselines, read the [research report](results/report.md). The [evaluation tables](results/phase6.md) cover speed, memory and calibration. The [model card](MODEL_CARD.md) describes intended use and limitations.

## Phase 8: sentence IDs and varied data

Phase 8 asks why the released verifier failed every unfamiliar note. It is a research comparison. The live demo still runs the released copy-v1 adapter.

- **What went wrong.** An [audit](results/phase8a_failures.json) of the 400 unfamiliar replies found that all of them passed the schema, but none kept every draft sentence exactly. Only 3 of 1,200 sentences came back word for word. 226 replies listed more claims than the draft had, usually by adding the age from the source. Rewording also hid 39 contradictions. For example, the draft said *“Present: joint pain.”* against a source that says *“Absent: joint pain.”* The model rewrote it as *“The patient denies joint pain.”* and labelled it supported. The sentence-level counts come from a keyword alignment and are marked unofficial.
- **Sentence IDs (`ids-v2`).** The server splits the draft into numbered sentences before the model runs. The model returns only a number and a label for each sentence. The server keeps the original text and derives the status in code, so the model cannot rewrite, drop or add claims.
- **Varied data (v2).** A simple keyword-and-polarity rule could solve the old test notes. The [new data](data/v2/manifest.json) builds each case as structured facts, then writes it out with separate symptom lists, wording styles and source formats for training, development and a sealed test. It adds harder errors, such as a note that denies a symptom the source never mentions, or a changed number, side, duration or trend.
- **Pre-registration.** The questions, the 12 training runs, the release candidate and the release rules were [committed](results/phase8_preregistration.md) before any model saw the new data. The sealed test is scored once.

**Result: do not promote. The released copy-v1 adapter stays live and remains the default.** No ids-v2 adapter is registered or deployed. All figures below are synthetic, measured with MLX on a Mac, not on the hosted demo. The [Phase 8 results](results/phase8.md) have the full tables.

- **A large gain on unfamiliar notes.** The pre-named candidate (ids-v2, v2 data, 400 updates, seed 42) fully checked 249 of 375 unfamiliar sealed notes (66.4%). The release checked 0. A concept-matching shortcut rule got 216 (57.6%).
- **Too many false alarms.** On the unfamiliar cells the candidate flagged 51 of 988 supported sentences, against 0 for the release. That broke the pre-registered limit. The release's zero reflects silence, not accuracy: it returned a usable reply for only 1 of 725 sealed notes.
- **Invalid replies in an unseen source style.** On question-and-answer sources, only 104 of 125 replies were valid. The others labelled sentence IDs that do not exist or repeated IDs until the token limit. The app rejected each one and gave no verdict.
- **Weaker on the old familiar test.** The candidate got 263 of 400 old standard notes fully right. The release got 310.
- **Format and data both mattered.** For seed 42 on the unfamiliar cells, the ID format added 36.3 points when both models used v2 data. With the ID format, v2 data added 56.5 points over the original data.
- **IDs alone fixed the old unfamiliar test, but not the new one.** Trained only on the original data, the ID format fully checked 390, 327 and 100 of the 400 old unfamiliar notes across three seeds, where copy-v1 checked 0. The run that scored 100 collapsed to calling every sentence supported. On the new sealed unfamiliar notes, the same models checked only 37 to 72 of 375.

The [research report](results/report.md#phase-8-separating-sentence-identification-from-judgement) explains each design choice. The [reproduction guide](docs/reproduce.md#reproduce-phase-8-sentence-ids-and-varied-data) lists the commands.

## Phase 9: mixed source styles

Phase 9 asks whether the Phase 8 candidate's invalid replies on an unseen source style came from seeing too few styles in training. It is a research comparison. The live demo still runs the released copy-v1 adapter.

- **One change.** The v3 training data keeps the v2 cases, drafts and labels, in the same order. Only the sources were rewritten, evenly across four styles: narrative, field list, question-and-answer and bullets. Three seeds were trained and each was compared with the Phase 8 model of the same seed.
- **New sealed test.** It has 500 new cases whose sources use two styles never seen in training: a pipe table and a numbered list. The numbered list was chosen on purpose, because its line numbers look like the sentence numbers the model returns.
- **Pre-registration.** The questions, models, data fingerprints and release rules were [committed](results/phase9_preregistration.md) before any Phase 9 model was trained. False alarms are now compared with the matched copy-v1 / v2 model, which answers, rather than with the release, which almost never does.

**Result: do not promote. The released copy-v1 adapter stays live and remains the default.** No ids-v2 adapter is registered or deployed. All figures are synthetic and were measured with MLX on a Mac. The [Phase 9 results](results/phase9.md) have the full tables.

- **Numbered-list sources still break the ID format.** On those sources, the candidate (ids-v2, v3 data, 400 updates, seed 42) gave valid replies for only 23 of 250 notes. In 226 replies it labelled the source's numbered lines instead of the note's sentences. Every ID-format model, trained on two styles or four, did the same. The app rejected each reply and gave no verdict.
- **Tables were fine.** On the unseen table style, every ID-format model returned usable replies for at least 249 of 250 notes. The candidate fully checked 109 of 125 unfamiliar table notes.
- **Below a simple rule overall.** The candidate fully checked 122 of 250 unfamiliar sealed notes (48.8%). A concept-matching rule got 61.2%, and the release got 0.
- **The effect of mixing styles depends on the seed.** On the new sealed test, two seeds checked more notes correctly than their Phase 8 match (+8.6 and +5.6 points) and one checked fewer (−11.6 points). That run also missed most contradictions.
- **Usable replies barely changed.** Mixing styles raised them by 1.4 points for seed 42 on the new sealed test.

The likely fix is to mark note sentences with labels that cannot appear in a source. That is a proposal and has not been tested. The [reproduction guide](docs/reproduce.md#reproduce-phase-9-mixed-source-styles) lists the commands.

## Phase 10: list-safe prompts and steadier training

Phase 10 tries to fix the three problems Phase 9 left: numbered-list sources, seeds that disagree and lost old-style contradictions. It is a research comparison. The live demo still runs the released copy-v1 adapter.

- **List markers removed (`ids-v3`).** A [post-hoc check](results/phase10_diagnostic.json) showed that the source's list numbers caused the Phase 9 failure. Before the model runs, the server now removes markers such as `1.`, `2)` or `(a)` from runs of lines that count up. The reply format is unchanged.
- **Steadier training.** Each of five seeds trained for 1,200 updates with a warm-up and a falling learning rate. The checkpoint with the lowest validation loss was kept. 600 old-style drafts were added to training.
- **New sealed test.** It has 750 new cases in three source styles never seen in training: "1) …" lists, "Problem 1: …" lists (deliberately not cleaned) and number-heavy shorthand.
- **Pre-registration.** The questions, models, recipe, data fingerprints and ten release rules were [committed](results/phase10_preregistration.md) before any Phase 10 model was trained. The new tenth rule requires the five seeds to agree within 15 points.

**Result: do not promote. The released copy-v1 adapter stays live and remains the default.** No ID-format adapter is registered or deployed. All figures are synthetic and were measured with MLX on a Mac. The [Phase 10 results](results/phase10.md) have the full tables.

- **The list failure is fixed where markers are removed.** Every seed gave valid replies for all 750 new sealed notes except a few "Problem N:" sources, and for all 250 of Phase 9's numbered notes. Removing the markers alone took the Phase 9 model from 54 to 250 valid replies on "1) …" lists.
- **The candidate passed seven of the nine rules that could be run.** The candidate (ids-v3, v4 data, 1,200 updates, seed 42) fully checked 294 of 375 unfamiliar sealed notes (78.4%), against 232 for a concept-matching rule and 2 for the release.
- **The seeds still disagree on new wording.** Across the five seeds, unfamiliar scores ranged from 216 to 302 of 375. That breaks the new stability rule. The weaker seeds flagged many more correct sentences in unfamiliar wording: 178 of 1,001 for the worst, against 52 for the candidate.
- **False alarms were inconclusive.** Against the matched copy-v1 / v2 model, the candidate raised the same number on unfamiliar notes, but the interval reached 2.3 points, just past the 2-point limit.
- **Validation loss gave no warning.** The validation set holds only familiar wording, and the seed with the lowest loss scored worst on unfamiliar notes.

The [reproduction guide](docs/reproduce.md#reproduce-phase-10-list-safe-prompts-and-steadier-training) lists the commands.

## Phase 11: S-labels and selection on unseen layouts

Phase 11 tries to fix the two problems Phase 10 left: source numbering that the model mistakes for the draft's sentence numbers, and seeds that disagree on new wording. It is a research comparison. The live demo still runs the released copy-v1 adapter.

- **New sentence labels (`ids-v4`).** The draft's sentences are shown as `[S1]`, `[S2]`, and the reply must name them as `"S1"`, `"S2"`.
- **Checkpoints chosen on unseen layouts.** Each of five seeds kept the checkpoint that fully checked the most of 625 opened notes in layouts absent from training. The best seed became the candidate. Data and recipe are Phase 10's.
- **New sealed test.** It has 750 new cases in three layouts never seen in training. One numbers its lines `[1]` like the Phase 10 prompt. Another codes them `S1:` like the new labels, to check whether new labels only move the problem.
- **Pre-registration.** The questions, selection rules, data fingerprints and Phase 10's ten release rules were [committed](results/phase11_preregistration.md) before any Phase 11 model was trained.

**Result: do not promote. The released copy-v1 adapter stays live and remains the default.** No ID-format adapter is registered or deployed. All figures are synthetic and were measured with MLX on a Mac. The [Phase 11 results](results/phase11.md) have the full tables.

- **New labels moved the problem.** S-labels fixed `[1]` sources (101 → 178 of 250 fully correct against the Phase 10 candidate) and broke `S1:` sources (222 → 138). Over the whole test the two were level. Every rejected reply labelled the source's lines instead of the draft's sentences, and the parser rejected each one.
- **The candidate passed eight of the nine rules that could be run.** It fully checked 291 of 375 unfamiliar sealed notes (77.6%), against 229 for a concept-matching rule and none for the release. The five seeds agreed within 14.4 points, inside the 15-point limit.
- **Valid output failed.** In `S1:` sources the candidate gave valid replies for only 81 and 101 of 125 notes, against a 98% floor. No seed would have passed.
- **Choosing checkpoints on unseen layouts did not help.** It did no better than validation loss, and the selection set ranked the seeds differently from the sealed test.

The next proposal, not yet tested, is to have the program write each sentence's ID and let the model choose only the label. The [reproduction guide](docs/reproduce.md#reproduce-phase-11-s-labels-and-selection-on-unseen-layouts) lists the commands.

## Architecture

The diagram shows local inference. The [Modal version](docs/modal.md) runs a separate web service and an on-demand GPU worker.

```mermaid
flowchart TD
    A[Paste synthetic source or import PDF, DOCX or TXT] --> B[Review source text]
    B --> C[Gemma 4 12B via local Ollama]
    C --> D[Generated draft]
    B --> E[User-supplied draft]
    B --> F[Supervised Qwen3 1.7B via MLX]
    D --> F
    E --> F
    F --> G{Schema and exact claims valid?}
    G -->|Yes| H[Claim breakdown and evidence]
    G -->|No| I[Check incomplete and retain draft]
    J[Saved evaluation results] --> K[Static benchmark dashboard]
```

The diagram shows the default copy-v1 path. With ids-v2, the server first splits and numbers the draft, and the check accepts only one allowed label for every sentence number.

The [FastAPI server](src/groundwork/server.py) binds to loopback. It reads uploads in memory, serializes model requests and disables access logs. The [generator](src/groundwork/generator.py) releases cached Qwen3 weights before loading Gemma and checks that Gemma unloads before the [verifier](src/groundwork/checker.py) runs. The static preview never calls the model API.

The checker accepts UTF-8 TXT, DOCX body text and unlocked, selectable-text PDFs up to 20 pages. The upload limit is 5 MiB and the extracted text limit is 100,000 characters. For generation, select an excerpt of up to 1,200 characters. The hosted checker also limits the combined source and draft to 3,000 characters. The verifier limits its **entire prompt** to 512 tokens, so even a source that fits generation can require shortening.

## Security boundaries

- In local mode the models run on your Mac. Keep ports 8765 and 11434 on loopback and avoid tunnels, reverse proxies and port forwarding. Local programs can still call these services.
- Before loading Qwen3, the checker verifies SHA-256 hashes for the weights, adapter, configuration and tokenizer. It rejects unexpected files and disables remote model code. Use a trusted copy of Groundwork and the pinned downloads above. Keep research adapters separate.
- Before drafting on a Mac, Groundwork checks the release digest reported by Ollama. The expected `gemma4:12b` ID begins with `c7597fc90b86`. If the tag changes, automatic drafting stops. You can still verify an existing draft.
- Treat documents and predictions as untrusted text. Instructions in a document can affect model responses. Groundwork gives the models no tools to run commands. Review the output manually and use only synthetic data.

## Local API

The web interface makes separate requests for import, generation and verification. You can skip the first two if you already have both texts. Send one request at a time to `http://127.0.0.1:8765`.

| POST route | Request body | Successful response fields |
|---|---|---|
| `/api/import/{kind}` | Raw bytes as `application/octet-stream`, with `txt`, `docx` or `pdf` in the URL | `source` |
| `/api/generate` | JSON with `source` | `generated_note`, `seconds` |
| `/api/check` | JSON with `source` and `generated_note` | `output`, `seconds` |

With the Mac server running, try the same example from a second terminal.

```sh
curl -sS http://127.0.0.1:8765/api/check \
  -H 'Content-Type: application/json' \
  -d '{
    "source": "The 62-year-old reports cough for 10 days. They also report headache. They deny nausea.",
    "generated_note": "The patient reports nausea. The patient reports cough for 10 days. The patient reports sore throat."
  }' | python3 -m json.tool
```

Look for `output.status` and the three claim lists defined in the [response schema](src/groundwork/schemas.py). Treat `confidence` cautiously. Every schema-valid reply in the matched test sets reported high confidence. If the response contains `error`, no verdict is available.

### Choose a verifier contract

The server reads `GROUNDWORK_VERIFIER` on each check. It defaults to `copy-v1`, the released adapter described above. Setting it to `ids-v2` selects the sentence-ID contract, but only a pinned adapter can serve it. Each contract needs an entry in the [verifier registry](src/groundwork/checker.py) with its adapter path and file hashes. No ids-v2 adapter is registered yet, so every check returns HTTP 503 with no verdict. Nothing falls back to another model. The Phase 10 and 11 research contracts, `ids-v3` and `ids-v4`, are not registered either and also return HTTP 503.

```sh
GROUNDWORK_VERIFIER=ids-v2 PYTHONPATH=src .venv/bin/python -m groundwork.server
```

An ids-v2 response returns one entry per sentence, in draft order. `text` is the server's copy of the sentence, and `start` and `end` are character offsets in the draft. The labels below show the expected answer for the example, not a saved model reply.

```json
{
  "output": {
    "contract": "ids-v2",
    "status": "requires_review",
    "claims": [
      {"id": 1, "text": "The patient reports nausea.", "label": "contradicted", "start": 0, "end": 27},
      {"id": 2, "text": "The patient reports cough for 10 days.", "label": "supported", "start": 28, "end": 66},
      {"id": 3, "text": "The patient reports sore throat.", "label": "unsupported", "start": 67, "end": 99}
    ]
  },
  "seconds": 1.2
}
```

There are no reasons, `source_says` or `confidence` fields. The interface shows “The model gives no explanation.” for every ids-v2 claim.

Before any model runs, ids-v2 splits the draft at line breaks and after `.`, `!` or `?` followed by a space. It refuses to guess when a period might not end a sentence, such as after “Dr.”, an initial or an ellipsis. It also refuses drafts over 20 sentences. A split failure returns HTTP 422 with `"stage": "split"`. A reply the model gets wrong returns an `error` without a stage.

```json
{"error": "Groundwork could not split this draft into sentences: A period in “Seen by Dr.” may not end a sentence.", "stage": "split"}
```

## Troubleshooting

| Symptom | What to do |
|---|---|
| Cloud demo is busy or unavailable | Wait for the current request to finish and retry once. If the GPU is unavailable, the benchmark dashboard still works. |
| I can only browse examples | Open the [live app](http://127.0.0.1:8765/#checker) after starting the Python server. Port 8000 serves the preview. |
| The action button is disabled | Wait for any active request to finish. In automatic mode, enter 1–1,200 source characters. In manual mode, fill in both fields. |
| Address already in use | Try opening the existing local URL. On macOS, run `lsof -nP -iTCP:8765 -sTCP:LISTEN` to identify the listener. Use `8000` for the preview. |
| Model integrity check failed | Move the affected directories aside and download the pinned files into clean directories. Keep the expected hashes unchanged. |
| The weights or adapter are unavailable | Check the paths under [first-time setup](#first-time-setup). Installing dependencies alone leaves both directories empty on a fresh clone. |
| The prompt exceeds 512 tokens | Shorten the source or draft. The checker counts both texts and its instructions together. |
| The check is incomplete | Review the preserved draft manually. For another attempt, use one claim per sentence ending with a period. |
| PDF extraction fails | Use an unlocked PDF with selectable text on every page, or paste the relevant excerpt. |
| The selected verifier is not available | `GROUNDWORK_VERIFIER` names a contract with no pinned adapter. Unset it to use the released copy-v1 verifier. |
| Groundwork could not split this draft (ids-v2) | Spell out titles such as “Dr.”, remove initials and ellipses, and keep to 20 sentences or fewer. |

## Run the tests

On an Apple Silicon Mac, complete [setup step 1](#first-time-setup) and run the suite from the repository root. Model downloads are optional. Some tests skip when the Qwen3 tokenizer, the generated datasets or saved model replies are absent.

```sh
PYTHONPATH=src .venv/bin/python -m pytest -q
```

The API tests use stand-ins for the models. The optional [browser checks](docs/reproduce.md#browser-checks) cover both local servers. To exercise real inference, try the live workflow above. To repeat the research runs without overwriting published results, use the [reproduction guide](docs/reproduce.md).

## Project map

| Area | Start here |
|---|---|
| Data and labels | [Synthetic generator](src/groundwork/data/generate.py), [error injection](src/groundwork/data/inject_errors.py), [schemas](src/groundwork/schemas.py) |
| Phase 8 data | [v2 builder](src/groundwork/data/build_v2.py), [structured cases](src/groundwork/data/cases.py), [text rendering](src/groundwork/data/render.py), [independent label checker](src/groundwork/data/labels.py), [manifest](data/v2/manifest.json) |
| Phase 9 data | [v3 builder](src/groundwork/data/build_v3.py), [source styles](src/groundwork/data/render.py), [manifest](data/v3/manifest.json) |
| Phase 10 data | [v4 builder](src/groundwork/data/build_v4.py), [manifest](data/v4/manifest.json) |
| Phase 11 data | [v5 builder](src/groundwork/data/build_v5.py), [manifest](data/v5/manifest.json) |
| Verifier contracts | [Sentence splitter, shared prompts and reply parser](src/groundwork/contract.py), [verifier registry](src/groundwork/checker.py) |
| Training | [Supervised LoRA](src/groundwork/training/prototype.py), [preference pairs](src/groundwork/training/preferences.py), [DPO](src/groundwork/training/train_dpo.py), [Phase 8 and 9 runs](src/groundwork/training/phase8_train.py) |
| Evaluation | [Metrics](src/groundwork/evaluation/metrics.py), [matched comparison](src/groundwork/evaluation/phase6.py), [dashboard export](src/groundwork/evaluation/export_dashboard.py) |
| Phase 8 evaluation | [Failure audit](src/groundwork/evaluation/failure_analysis.py), [common-task scoring](src/groundwork/evaluation/common_task.py), [reply generation](src/groundwork/evaluation/phase8_generate.py), [scoring and release rules](src/groundwork/evaluation/phase8.py), [pre-registration](results/phase8_preregistration.md) |
| Phase 9 evaluation | [Reply generation](src/groundwork/evaluation/phase9_generate.py), [scoring and release rules](src/groundwork/evaluation/phase9.py), [pre-registration](results/phase9_preregistration.md), [results](results/phase9.md) |
| Phase 10 | [Numbering diagnostic](src/groundwork/evaluation/numbering_diagnostic.py), [source normaliser](src/groundwork/contract.py), [training with checkpoint selection](src/groundwork/training/phase10_train.py), [reply generation](src/groundwork/evaluation/phase10_generate.py), [scoring and release rules](src/groundwork/evaluation/phase10.py), [pre-registration](results/phase10_preregistration.md), [results](results/phase10.md) |
| Phase 11 | [S-label contract](src/groundwork/contract_v4.py), [training](src/groundwork/training/phase11_train.py), [checkpoint selection](src/groundwork/evaluation/phase11_select.py), [reply generation](src/groundwork/evaluation/phase11_generate.py), [scoring and release rules](src/groundwork/evaluation/phase11.py), [pre-registration](results/phase11_preregistration.md), [results](results/phase11.md) |
| Application | [Web interface](src/groundwork/web/), [document import](src/groundwork/documents.py), [tests](tests/) |

## License

Groundwork’s original code and documentation use the [MIT License](LICENSE). The [Qwen3](https://huggingface.co/Qwen/Qwen3-1.7B) and [Gemma](https://ollama.com/library/gemma4:12b) model weights are distributed separately under their respective terms.
