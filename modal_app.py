"""Deploy with PYTHONPATH=src outputs/modal-cli/bin/modal deploy modal_app.py."""
import modal

# Ollama distributes GGUF on Linux and MLX on Apple Silicon.
LINUX_GEMMA = "6114515d63c17436a7c0417d82820ac65ad643e2806c5a3c89cb62846436ed0b"
app = modal.App("groundwork")
base = modal.Image.debian_slim(python_version="3.12").pip_install("pydantic==2.12.5")
gpu_image = (
    base.apt_install("curl", "zstd", "libgomp1")
    .run_commands(
        "curl --retry 3 -fsSL https://github.com/ollama/ollama/releases/download/v0.40.21/ollama-linux-amd64.tar.zst -o /tmp/ollama.zst",
        "echo 'cd138f8e33433ad7d5c227859e7dc04f6333e69fb1ad1729da5d972602064d7b  /tmp/ollama.zst' | sha256sum -c - && tar --zstd -xf /tmp/ollama.zst -C /usr && rm /tmp/ollama.zst",
    )
    .env({"OLLAMA_NO_CLOUD": "1", "OLLAMA_MODELS": "/opt/gemma", "HF_HUB_DISABLE_TELEMETRY": "1"})
    .run_commands(
        "ollama serve >/tmp/build.log 2>&1 & pid=$!; sleep 3; ollama pull gemma4:12b >/tmp/pull.log 2>&1 && ollama list | grep 6114515d63c1; status=$?; kill $pid; rm -f /root/.ollama/id_ed25519* /tmp/pull.log /tmp/build.log; exit $status"
    )
    .pip_install("torch==2.8.0", "transformers==4.57.6", "safetensors==0.7.0")
    .run_commands(
        "hf download Qwen/Qwen3-1.7B --revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e --local-dir /opt/qwen",
        "hf download CR1502/Groundwork-Qwen3-1.7B-MLX-LoRA adapters.safetensors adapter_config.json --revision dfb56dafe9d9f3ab2e7e6eadbbeca58a47d116c7 --local-dir /opt/adapter",
    )
    .env({"HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"})
)

@app.cls(image=gpu_image.add_local_python_source("groundwork"), gpu=["L4", "A10G", "L40S"],
         max_containers=1, min_containers=0, scaledown_window=40,
         timeout=250, startup_timeout=240, block_network=True)
class Models:
    @modal.enter()
    def start(self):
        import subprocess
        from concurrent.futures import ThreadPoolExecutor
        from time import sleep
        from groundwork import checker, cloud_model, generator

        self.ollama = subprocess.Popen(["ollama", "serve"], stdout=subprocess.DEVNULL,
                                       stderr=subprocess.DEVNULL)
        # GROUNDWORK_VERIFIER picks a pinned release. Unpinned choices fail before loading.
        self.contract = checker.selected()
        # Hydrate large image files sequentially before Ollama reads scattered tensors.
        with ThreadPoolExecutor(max_workers=1) as pool:
            weights = pool.submit(cloud_model.prepare_gemma)
            self.predict = cloud_model.load(self.contract)
            weights.result()
        print("Verified both model releases", flush=True)
        for _ in range(40):
            try:
                generator.ollama("/api/tags")
                return
            except checker.CheckError:
                sleep(0.25)
        raise RuntimeError("Gemma service did not start")

    @modal.method()
    def run(self, operation, payload):
        from groundwork import checker, generator
        try:
            if operation == "generate":
                print("Starting draft", flush=True)
                draft = generator.generate(payload, expected_digest=LINUX_GEMMA, keep_alive="2m")
                print("Draft complete", flush=True)
                return 200, draft
            if operation == "check":
                return 200, checker.check(payload, predictor=self.predict, contract=self.contract)
            return 404, {"error": "Unknown operation."}
        except checker.CheckError as exc:
            return exc.code, checker.error_body(exc) if exc.code == 422 else {"error": "Model unavailable. Try again later."}


web_image = (
    base.apt_install("poppler-utils")
    .pip_install("fastapi==0.168.4")
    .add_local_python_source("groundwork")
    .add_local_dir("src/groundwork/web", remote_path="/site")
)


@app.function(image=web_image, max_containers=1, min_containers=0,
              scaledown_window=60, timeout=300)
@modal.concurrent(max_inputs=12)
@modal.asgi_app(label="groundwork")
def web():
    from groundwork.cloud_web import create_app

    import asyncio
    worker = Models()

    async def invoke(operation, payload):
        call = await worker.run.spawn.aio(operation, payload)
        try:
            return await call.get.aio()
        except asyncio.CancelledError:
            await call.cancel.aio()
            raise

    return create_app(invoke)
