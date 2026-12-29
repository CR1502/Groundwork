# Hosting Groundwork on Modal

The [public demo](https://cr1502--groundwork.us-east.modal.run/) processes synthetic text and files on Modal. Never enter real patient data. For processing on a Mac, follow the [local setup](../README.md#first-time-setup).

## What runs where

- The [web service](../src/groundwork/cloud_web.py) serves the interface and benchmarks on CPU. TXT and DOCX use the same readers as the Mac app. Linux uses Poppler for selectable PDF text. Review extracted text before generating a draft.
- The [worker](../modal_app.py) starts on demand for generation or verification. Ollama uses the Linux GGUF release of Gemma 4 12B. The Mac uses a different build. The website sends source text and drafts to the worker. It does not forward documents to an external language model API.
- The [verifier](../src/groundwork/cloud_model.py) checks the published file hashes, loads BF16 Qwen3 and applies all 112 LoRA updates in PyTorch. It uses the same prompt builder as the Mac app. The released copy-v1 verifier is the default. `GROUNDWORK_VERIFIER` can select another contract only after its adapter, file hashes and LoRA count are pinned in [checker.py](../src/groundwork/checker.py). Until then the worker and the website refuse to check notes. Set the variable on both images. Each update computes `20 × (x @ A) @ B` in float32 before adding it to the projected output. The original MLX files stay unchanged.
- The dashboard shows the original Mac experiments. Hardware, quantization and decoding differences can change individual results. The web app withholds verdicts when the output schema or sentence coverage fails.

## Operating limits

The public app has no login. Browser origin checks reduce cross-site requests. They cannot authenticate a caller. One web container accepts up to 12 API requests per rolling minute and processes one operation at a time. The counter resets when the container restarts. A full draft and check uses two requests.

The deployment requests one L4 with A10G and L40S as alternatives, requests GPU shutdown after 40 seconds of inactivity, and mounts no persistent volumes. The first request after inactivity can take longer while Modal allocates hardware and loads weights. If the demo is busy or an allocation times out, wait and retry. The app does not write a history of submitted notes. Modal handles network traffic, execution and platform logs.

## Redeploy

Review the workspace [billing limits](https://modal.com/settings/usage) before deploying. GPU time and image builds can consume credits. A public endpoint can exhaust a workspace's available credits. The deployment does not configure billing.

Run from the repository root with Python 3.12 and uv. Skip this first block if the project already has a working Modal CLI at `outputs/modal-cli/bin/modal`.

```sh
mkdir -p outputs
uv venv --python 3.12 outputs/modal-cli
uv pip install --python outputs/modal-cli/bin/python modal==1.7.1
```

If you have not signed in, run `outputs/modal-cli/bin/modal token new --expires-in 7d` and complete browser sign-in. Check that the active profile belongs to the intended workspace before deploying.

```sh
outputs/modal-cli/bin/modal profile current
```

The following command publishes a public endpoint.

```sh
PYTHONPATH=src outputs/modal-cli/bin/modal deploy modal_app.py
```

The expected origin is fixed as `ORIGIN` in `src/groundwork/cloud_web.py`. For another workspace or region, change it to the exact HTTPS origin printed by Modal (without a trailing slash) and rerun the deploy command. Until the origin matches, the page may load while API requests fail. Keep the origin check enabled. The build downloads the models into the remote image. It does not require the Mac's model directories or a Hugging Face write token.

Check the sample source in both modes and verify the benchmark tab. To see usage, run `outputs/modal-cli/bin/modal billing summary`. To take down the app, run `outputs/modal-cli/bin/modal app stop groundwork` in the owning workspace.
