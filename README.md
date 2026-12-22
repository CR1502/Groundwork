# Groundwork

**[Try Groundwork live](https://cr1502--groundwork.us-east.modal.run/)** · [Explore benchmarks](results/phase6.md) · [Download the adapter](https://huggingface.co/CR1502/Groundwork-Qwen3-1.7B-MLX-LoRA)

**Can a small language model catch errors in a clinical note?** Groundwork lets you generate a draft from a synthetic history, check each sentence against the source, and inspect where the verifier itself fails.

Suppose the source says *“They deny nausea.”* A draft that says *“The patient reports nausea”* reverses the meaning. A draft that adds *“The patient reports sore throat”* introduces a finding the source never mentions. Groundwork distinguishes these two errors.

> **Synthetic data only.** Never enter real patient information. Groundwork checks agreement with the supplied text. It cannot establish medical truth, catch every omission, or guide care.

[Quick start](#try-the-demo) · [Live app](#run-the-live-checker) · [Results](#what-the-experiment-found) · [Architecture](#architecture) · [Local API](#local-api) · [Troubleshooting](#troubleshooting)

![Live Groundwork showing Gemma's synthetic cough example and three claims marked supported by Qwen3.](docs/images/local-check.png)

## Do I need to install models?

**The [hosted app](https://cr1502--groundwork.us-east.modal.run/) runs both models on Modal.** Visitors need only a browser. Text and files submitted there go to Modal. Use synthetic examples only.

For live checks on your own Mac, download Qwen3 and the trained adapter once. Add Gemma only if you want automatic drafting. Neither workflow requires a paid API key.

| I want to… | What I need | Where to start |
|---|---|---|
| Generate and verify synthetic notes online | Browser | [Cloud demo](https://cr1502--groundwork.us-east.modal.run/) |
| Explore saved examples and benchmarks | Python 3 | [Local preview](#try-the-demo) |
| Check a draft I wrote | Local Qwen3 and the supervised adapter | [Live app on port 8765](#run-the-live-checker) |
| Upload a source and generate a checked draft | Live checker plus Gemma 4 in Ollama | [Generate & verify](#generate-a-note-from-a-source) |
| Train the verifier or repeat the experiments | Apple Silicon, Python 3.12, uv and local model files | [Reproduction guide](docs/reproduce.md) |

## Try the demo

1. Open [Groundwork](https://cr1502--groundwork.us-east.modal.run/). Leave the synthetic example in place and select **Generate & verify**.
2. Allow a few minutes for the GPU to start after inactivity. The app will show the draft, then check each sentence. The shared demo handles one operation at a time.
3. Select **Verify existing note** to try a draft you wrote. The [example with deliberate errors](#check-a-draft-you-wrote) includes an answer key.

The [benchmarks](https://cr1502--groundwork.us-east.modal.run/#benchmarks) are recorded MLX runs on Apple Silicon. The cloud demo runs on NVIDIA GPUs and can produce different results. See the [deployment guide](docs/modal.md) for architecture, limits and setup.

### Run a model-free preview on your computer

From a fresh clone, run the preview with Python 3. It uses only the files in the web directory.

```sh
git clone https://github.com/CR1502/Groundwork.git
cd Groundwork
python3 -m http.server 8000 --bind 127.0.0.1 --directory src/groundwork/web
```

Open the [note checker](http://127.0.0.1:8000/#checker) to explore five hand-labeled examples. The [benchmarks dashboard](http://127.0.0.1:8000/#benchmarks) includes **50 synthetic cases and 250 saved model replies**. Try switching from Supervised to DPO, then compare F1 with whole-note accuracy. Select an unfamiliar case to see what happened to the wording.

![The dashboard compares whole-note accuracy across five Qwen3 configurations and shows the source beside the generated note.](docs/images/benchmarks.png)

The preview serves saved examples only. To work with your own synthetic text, start the live app below. The two servers can run independently.

## Run the live checker

The live app uses Apple Silicon and MLX. The recorded run used an M3 Pro with 18 GB unified memory. On other platforms, start with the [model-free preview](#try-the-demo).

### First-time setup

**1. Prepare the project.** Install [uv](https://docs.astral.sh/uv/getting-started/installation/). If you already cloned Groundwork, open a terminal in that folder and run only the last line.

```sh
git clone https://github.com/CR1502/Groundwork.git
cd Groundwork
uv sync --locked --python 3.12
```

**2. Get the verifier.** Skip this download if you already have the matching [Qwen3-1.7B files](https://huggingface.co/Qwen/Qwen3-1.7B/tree/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e) in `models/Qwen3-1.7B/`. Allow about 4.1 GB for the model. An Ollama or GGUF copy cannot be used for this training step.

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

Select **Verify existing note**. Use the same source above and paste this deliberately flawed draft into **Generated note**.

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

- **`ok`** means the verifier labeled every draft sentence as supported. Compare the source separately for omissions.
- **`requires_review`** means the verifier flagged at least one unsupported or contradicted sentence.
- **Check incomplete** means there is no verdict. For example, if the verifier paraphrases a draft sentence, the app cannot reliably match the label back to the original text.

## What the experiment found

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

### Matched comparison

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

The [FastAPI server](src/groundwork/server.py) binds to loopback. It reads uploads in memory, serializes model requests and disables access logs. The [generator](src/groundwork/generator.py) releases cached Qwen3 weights before loading Gemma and checks that Gemma unloads before the [verifier](src/groundwork/checker.py) runs. The static preview never calls the model API.

The app accepts UTF-8 TXT, DOCX body text and unlocked, selectable-text PDFs up to 20 pages. The upload limit is 5 MiB. Generation accepts 1,200 source characters. The verifier limits its **entire prompt** to 512 tokens, so even a source that fits generation can require shortening.

## Security boundaries

- The public adapter is a download. The live app runs on your Mac. Keep ports 8765 and 11434 on loopback and avoid tunnels, reverse proxies and port forwarding. Local programs can still call these services.
- Before loading Qwen3, the checker verifies SHA-256 hashes for the weights, adapter, configuration and tokenizer. It rejects unexpected files and disables remote model code. Use a trusted copy of Groundwork and the pinned downloads above. Keep research adapters separate.
- Before drafting, Groundwork checks the release digest reported by local Ollama. The expected `gemma4:12b` ID begins with `c7597fc90b86`. If the tag changes, automatic drafting stops. You can still verify an existing draft.
- Treat documents and predictions as untrusted text. Instructions in a document can affect model responses. Groundwork gives the models no tools to run commands. Review the output manually and use only synthetic data.

## Local API

The web interface makes separate requests for import, generation and verification. You can skip the first two if you already have both texts. Send one request at a time to `http://127.0.0.1:8765`.

| POST route | Request body | Successful response fields |
|---|---|---|
| `/api/import/{kind}` | Raw bytes as `application/octet-stream`, with `txt`, `docx` or `pdf` in the URL | `source` |
| `/api/generate` | JSON with `source` | `generated_note`, `seconds` |
| `/api/check` | JSON with `source` and `generated_note` | `output`, `seconds` |

With the live server running, try the same example from a second terminal.

```sh
curl -sS http://127.0.0.1:8765/api/check \
  -H 'Content-Type: application/json' \
  -d '{
    "source": "The 62-year-old reports cough for 10 days. They also report headache. They deny nausea.",
    "generated_note": "The patient reports nausea. The patient reports cough for 10 days. The patient reports sore throat."
  }' | python3 -m json.tool
```

Look for `output.status` and the three claim lists defined in the [response schema](src/groundwork/schemas.py). Treat `confidence` cautiously. Every schema-valid reply in the matched test sets reported high confidence. If the response contains `error`, no verdict is available.

## Troubleshooting

| Symptom | What to do |
|---|---|
| I can only browse examples | Open the [live app](http://127.0.0.1:8765/#checker) after starting the Python server. Port 8000 serves the preview. |
| The action button is disabled | Wait for any active request to finish. In automatic mode, enter 1–1,200 source characters. In manual mode, fill in both fields. |
| Address already in use | Try opening the existing local URL. On macOS, run `lsof -nP -iTCP:8765 -sTCP:LISTEN` to identify the listener. Use `8000` for the preview. |
| Model integrity check failed | Move the affected directories aside and download the pinned files into clean directories. Keep the expected hashes unchanged. |
| The weights or adapter are unavailable | Check the paths under [first-time setup](#first-time-setup). Installing dependencies alone leaves both directories empty on a fresh clone. |
| The prompt exceeds 512 tokens | Shorten the source or draft. The checker counts both texts and its instructions together. |
| The check is incomplete | Review the preserved draft manually. For another attempt, use one claim per sentence ending with a period. |
| PDF extraction fails | Use an unlocked PDF with selectable text on every page, or paste the relevant excerpt. |

## Run the tests

After environment setup, run the Python suite from the repository root.

```sh
PYTHONPATH=src .venv/bin/python -m pytest -q
```

The API tests use stand-ins for the models. To exercise real inference, try the live workflow above. To repeat the research runs without overwriting published results, use the [reproduction guide](docs/reproduce.md).

## Project map

| Area | Start here |
|---|---|
| Data and labels | [Synthetic generator](src/groundwork/data/generate.py), [error injection](src/groundwork/data/inject_errors.py), [schemas](src/groundwork/schemas.py) |
| Training | [Supervised LoRA](src/groundwork/training/prototype.py), [preference pairs](src/groundwork/training/preferences.py), [DPO](src/groundwork/training/train_dpo.py) |
| Evaluation | [Metrics](src/groundwork/evaluation/metrics.py), [matched comparison](src/groundwork/evaluation/phase6.py), [dashboard export](src/groundwork/evaluation/export_dashboard.py) |
| Application | [Web interface](src/groundwork/web/), [document import](src/groundwork/documents.py), [tests](tests/) |

## License

Groundwork’s original code and documentation use the [MIT License](LICENSE). The [Qwen3](https://huggingface.co/Qwen/Qwen3-1.7B) and [Gemma](https://ollama.com/library/gemma4:12b) model weights are distributed separately under their respective terms.
