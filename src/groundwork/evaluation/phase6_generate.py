"""Run matched local MLX evaluations. Each variant runs in a fresh process."""

import argparse
import hashlib
import json
import re
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from groundwork.baselines.judge import check_reply
from groundwork.evaluation.benchmark import SPLITS, load_rows
from groundwork.evaluation.qwen_comparison import ADAPTER
from groundwork.schemas import NoteInput
from groundwork.training.prepare import make_conversation

DPO = Path("outputs/adapters/qwen3_dpo_200")
VARIANTS = {"base": None, "sft": ADAPTER, "sft4": ADAPTER, "dpo": DPO, "dpo4": DPO}
ROOT = Path("outputs/phase6")
BATCH = 8
LIMIT = 512


def rephrase(row):
    """Only change note style and the corresponding answer spans. Preserve source and facts."""
    def convert(text):
        text = re.sub(r"(?:Presenting concern|Also present|Present): ", "The patient reports ", text)
        return text.replace("Absent: ", "The patient denies ")

    result = json.loads(json.dumps(row))
    result["input"]["generated_note"] = convert(row["input"]["generated_note"])
    gold = result["output"]
    gold["supported_claims"] = [convert(s) for s in gold["supported_claims"]]
    for item in gold["unsupported_claims"] + gold["contradicted_claims"]:
        item["claim"] = convert(item["claim"])
    check_reply(NoteInput.model_validate(result["input"]), json.dumps(gold))
    return result


def datasets():
    data = {name: load_rows(path) for name, path in SPLITS.items()}
    validation = load_rows(Path("data/splits/validation.jsonl"))
    patients = set()
    for rows in [*data.values(), validation]:
        ids = [r["patient_id"] for r in rows]
        if len(rows) != 400 or len(set(ids)) != 100 or patients.intersection(ids):
            raise ValueError("Unexpected or overlapping patients")
        if any(len(set(ids[i:i+4])) != 1 for i in range(0, 400, 4)):
            raise ValueError("Expected four consecutive notes per patient")
        patients.update(ids)
    # One note per patient, rotating evenly through the four error patterns.
    data["validation"] = [validation[4*i + i%4] for i in range(100)]
    data["rephrased"] = [rephrase(data["ood"][4*i + i%4]) for i in range(100)]
    return data


def batch_key(rows):
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


def run(variant):
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten
    from mlx_lm import load, generate
    from mlx_lm.generate import batch_generate
    from mlx_lm.sample_utils import make_sampler
    from mlx_lm.tuner.utils import load_adapters
    from groundwork.training.finetune import MODELS, qwen_tokens
    from groundwork.training.reference_full import fingerprint, save

    data = datasets()
    path = MODELS["qwen3"]
    adapter = VARIANTS[variant]
    directory = ROOT / variant
    directory.mkdir(parents=True, exist_ok=True)
    files = sorted(path.glob("*.json")) + sorted(path.glob("*.safetensors"))
    if adapter:
        files.extend([adapter / "adapter_config.json", adapter / "adapters.safetensors"])
    identity = {str(f): fingerprint(f) for f in files}
    model, tokenizer = load(str(path))
    if variant in ("dpo4", "sft4"):
        nn.quantize(model, group_size=64, bits=4, mode="affine")
    if adapter:
        load_adapters(model, str(adapter))
    model.eval()
    mx.eval(model.parameters())
    params = sum(v.nbytes for _, v in tree_flatten(model.parameters()))
    mx.clear_cache()
    mx.reset_peak_memory()
    sampler = make_sampler(temp=0.0)

    def prompt(row):
        messages = make_conversation(row)["messages"][:2]
        return qwen_tokens(tokenizer, messages, add_generation_prompt=True)

    settings = {"variant": variant, "files": identity, "batch": BATCH, "limit": LIMIT,
                "probe_prompt": prompt(data["validation"][0])}
    key = batch_key(settings)
    timing = directory / "timing.json"
    if timing.exists() and json.loads(timing.read_text())["key"] != key:
        raise ValueError("Model or prompt changed, use a fresh output directory")
    if not timing.exists():
        times = []
        for row in data["validation"][:13]:
            tokens = prompt(row)
            start = perf_counter()
            generate(model, tokenizer, prompt=tokens, max_tokens=LIMIT, sampler=sampler)
            times.append(perf_counter() - start)
        save(timing, {"key": key, "parameter_bytes": params, "serial_seconds": times[1:],
                      "mean_seconds": mean(times[1:]), "median_seconds": median(times[1:]),
                      "serial_peak_bytes": mx.get_peak_memory()})
        print(variant, "mean serial seconds", mean(times[1:]), "parameter bytes", params)
    for name, rows in data.items():
        for i in range(0, len(rows), BATCH):
            group = rows[i:i+BATCH]
            dest = directory / f"{name}_{i}.json"
            digest = batch_key(group)
            if dest.exists():
                old = json.loads(dest.read_text())
                if old["key"] != key or old["rows"] != digest:
                    raise ValueError("Stale evaluation batch")
                continue
            prompts = [prompt(row) for row in group]
            start = perf_counter()
            response = batch_generate(model, tokenizer, prompts, max_tokens=LIMIT, sampler=sampler)
            elapsed = perf_counter() - start
            if len(response.texts) != len(group):
                raise ValueError("Incomplete batch")
            save(dest, {"key": key, "rows": digest, "texts": response.texts,
                        "seconds": elapsed, "peak": mx.get_peak_memory()})
            if (i + BATCH) % 80 == 0 or i + BATCH >= len(rows):
                print(variant, name, min(i+BATCH, len(rows)), "of", len(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("variant", choices=VARIANTS)
    run(parser.parse_args().variant)
