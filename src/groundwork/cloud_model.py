"""NVIDIA inference for the pinned Groundwork verifier. No MLX dependency."""
import hashlib
import json
from pathlib import Path
from time import perf_counter

from groundwork import checker


def prepare_gemma():
    root = Path("/opt/gemma")
    expected = "bb722270d54346adc198f213851dbe0207e87c3ecf2a0aff4d92262726215391"
    with (root / "blobs" / ("sha256-" + expected)).open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError("Unexpected Gemma weights")


def load():
    import torch
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base, adapter = Path("/opt/qwen"), Path("/opt/adapter")
    checker.verify_files(base, checker.MODEL_FILES)
    checker.verify_files(adapter, checker.ADAPTER_FILES)
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        base, dtype=torch.bfloat16, local_files_only=True, trust_remote_code=False,
        attn_implementation="sdpa",
    ).eval().to("cuda")
    weights = load_file(adapter / "adapters.safetensors", device="cuda:0")
    config = json.loads((adapter / "adapter_config.json").read_text())
    scale = config["lora_parameters"]["scale"]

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
    if count != 112 or len(weights) != count * 2:
        raise ValueError("Incomplete Groundwork adapter")

    @torch.inference_mode()
    def infer(note):
        messages = [
            {"role": "system", "content": checker.INSTRUCTIONS},
            {"role": "user", "content": f"Source: {note.source}\nGenerated note: {note.generated_note}\n/no_think"},
        ]
        ids = tokenizer.apply_chat_template(messages, enable_thinking=False,
            add_generation_prompt=True, return_tensors="pt", return_dict=False)
        if ids.shape[1] > 512:
            raise checker.CheckError("The prompt exceeds 512 tokens. Shorten the source or note.")
        start = perf_counter()
        output = model.generate(ids.to("cuda"), attention_mask=torch.ones_like(ids, device="cuda"),
                                do_sample=False, max_new_tokens=512, pad_token_id=tokenizer.pad_token_id)
        text = tokenizer.decode(output[0, ids.shape[1]:], skip_special_tokens=True)
        return text, perf_counter() - start

    return infer
