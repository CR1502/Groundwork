"""NVIDIA inference for the pinned Groundwork verifier. No MLX dependency."""
import hashlib
import json
from pathlib import Path
from time import perf_counter

from groundwork import checker
from groundwork.contract import COPY_V1, build_messages


def prepare_gemma():
    root = Path("/opt/gemma")
    expected = "bb722270d54346adc198f213851dbe0207e87c3ecf2a0aff4d92262726215391"
    with (root / "blobs" / ("sha256-" + expected)).open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError("Unexpected Gemma weights")


def chat(contract, note):
    """The shared prompt with /no_think on the user turn, as qwen_tokens adds it on the Mac."""
    return [{**m, "content": m["content"] + "\n/no_think"} if m["role"] == "user" else m
            for m in build_messages(contract, note.source, note.generated_note)]


def encode(tokenizer, contract, note):
    ids = tokenizer.apply_chat_template(chat(contract, note), enable_thinking=False,
        add_generation_prompt=True, return_tensors="pt", return_dict=False)
    if ids.shape[1] > checker.MAX_PROMPT:
        raise checker.CheckError("The prompt exceeds 512 tokens. Shorten the source or note.")
    return ids


def attach(model, weights, scale, expected):
    """Hook every LoRA pair onto its projection. The release fixes how many there must be."""
    # MLX uses x @ A @ B. Keep the update separate and in float32, as in MLX.
    def update(a, b):
        def apply(module, args, output):
            delta = (args[0].float() @ a) @ b
            return output + (delta * scale).to(output.dtype)
        return apply

    count = 0
    for name, module in model.named_modules():
        if name + ".lora_a" in weights:
            a, b = weights[name + ".lora_a"], weights[name + ".lora_b"]
            if (b.shape[1], a.shape[0]) != tuple(module.weight.shape):
                raise ValueError("Adapter projection shape mismatch")
            module.register_forward_hook(update(a, b))
            count += 1
    if count != expected or len(weights) != count * 2:
        raise ValueError("Incomplete Groundwork adapter")


def load(contract=COPY_V1):
    release = checker.release(contract)  # Unpinned contracts stop before any file is read.
    import torch
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base, adapter = Path("/opt/qwen"), release.remote
    checker.verify_files(base, checker.MODEL_FILES)
    checker.verify_files(adapter, release.files)
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        base, dtype=torch.bfloat16, local_files_only=True, trust_remote_code=False,
        attn_implementation="sdpa",
    ).eval().to("cuda")
    weights = load_file(adapter / "adapters.safetensors", device="cuda:0")
    config = json.loads((adapter / "adapter_config.json").read_text())
    attach(model, weights, config["lora_parameters"]["scale"], release.lora_layers)

    @torch.inference_mode()
    def infer(note):
        ids = encode(tokenizer, contract, note)
        start = perf_counter()
        output = model.generate(ids.to("cuda"), attention_mask=torch.ones_like(ids, device="cuda"),
                                do_sample=False, max_new_tokens=512, pad_token_id=tokenizer.pad_token_id)
        text = tokenizer.decode(output[0, ids.shape[1]:], skip_special_tokens=True)
        return text, perf_counter() - start

    return infer
