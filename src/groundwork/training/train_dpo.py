"""Run a fixed-budget, local preference experiment on the supervised adapter."""

import argparse
import json
import math
from pathlib import Path
from random import Random
from time import perf_counter

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
from mlx_lm import load
from mlx_lm.tuner.utils import load_adapters

from groundwork.evaluation.qwen_comparison import ADAPTER, read_records
from groundwork.training.dpo import dpo_loss, response_log_probs
from groundwork.training.finetune import ARGS, MODELS, QwenDataset
from groundwork.training.preferences import MISTAKES, make_pair
from groundwork.training.reference import TRAIN, score_pair
from groundwork.training.reference_full import CACHE, fingerprint, save, verify

BETA = 0.1
RATE = 0.000005
SEED = 42
DPO = Path("outputs/adapters/qwen3_dpo_200")


def training_sample(steps):
    pairs = read_records(TRAIN)
    state = json.loads(CACHE.read_text())
    report = json.loads(Path("results/reference_full.json").read_text())
    if state["identity"] != report["identity"] or any(
        fingerprint(Path(path)) != digest for path, digest in state["identity"].items()
    ):
        raise ValueError("Reference inputs have changed")
    scores = state["scores"]
    if len(scores) != len(pairs) or len(pairs) != 3200:
        raise ValueError("Incomplete reference cache")
    verify(pairs, scores)
    return Random(SEED).sample(list(zip(pairs, scores)), steps)


def encode(tokenizer, pair, ref):
    inputs = []
    for key in ("chosen", "rejected"):
        answer = pair[key]
        row = {"messages": pair["prompt"] + [{"role": "assistant", "content": answer}]}
        tokens, start = QwenDataset([row], tokenizer, mask_prompt=True).process(row)
        if not 0 < start < len(tokens) <= ARGS.max_seq_length:
            raise ValueError("Invalid pair length")
        if tokenizer.decode(tokens[start:]) != answer + tokenizer.eos_token + "\n":
            raise ValueError("Incorrect response boundary")
        inputs.append((mx.array([tokens]), mx.array([[start, len(tokens)]]), mx.array([ref[key]])))
    return inputs


def pair_loss(model, inputs):
    chosen, rejected = inputs
    return dpo_loss(response_log_probs(model, *chosen[:2]),
                    response_log_probs(model, *rejected[:2]), chosen[2], rejected[2], beta=BETA)


def validation(model, examples):
    model.eval()
    losses = [pair_loss(model, pair).item() for pair in examples]
    model.train()
    return sum(losses) / len(losses)


def run(steps):
    directory = DPO.with_name(f"qwen3_dpo_{steps}")
    report = Path(f"results/qwen3_dpo_{steps}.json")
    if directory.exists() or report.exists():
        raise FileExistsError("Refusing to overwrite a DPO experiment")
    sample = training_sample(steps)
    mx.random.seed(SEED)
    model, tokenizer = load(str(MODELS["qwen3"]))
    model.freeze()
    load_adapters(model, str(ADAPTER))
    model.eval()
    params = dict(tree_flatten(model.trainable_parameters()))
    original = mx.load(str(ADAPTER / "adapters.safetensors"))
    if not params or params.keys() != original.keys() or any(
        not k.endswith(("lora_a", "lora_b")) for k in params
    ):
        raise ValueError("Expected only the original adapter parameters")
    train = [encode(tokenizer, pair, ref) for pair, ref in sample]
    initial = pair_loss(model, train[0]).item()
    if abs(initial - math.log(2)) > 1e-4:
        raise ValueError(f"Reference mismatch: {initial}")
    rng = Random(SEED)
    rows = read_records(Path("data/splits/validation.jsonl"))
    valid = []
    for i in range(12):
        pair = make_pair(rows[4 * i + i % 4], MISTAKES[i % 3], rng)
        valid.append(encode(tokenizer, pair, score_pair(model, tokenizer, pair)))
    before = validation(model, valid)
    print("Initial validation loss", before, flush=True)
    optimizer = optim.Adam(learning_rate=RATE)
    gradient = nn.value_and_grad(model, pair_loss)
    losses = []
    start = perf_counter()
    for step, inputs in enumerate(train, 1):
        loss, gradients = gradient(model, inputs)
        if not math.isfinite(loss.item()):
            raise ValueError(f"Invalid loss at step {step}")
        optimizer.update(model, gradients)
        mx.eval(model.trainable_parameters(), optimizer.state)
        losses.append(loss.item())
        if step % 10 == 0:
            print(step, "mean loss", sum(losses[-10:]) / 10, flush=True)
    elapsed = perf_counter() - start
    after = validation(model, valid)
    updated = dict(tree_flatten(model.trainable_parameters()))
    changed = sum(not mx.array_equal(v, original[k]).item() for k, v in updated.items())
    if not changed or not math.isfinite(after):
        raise ValueError("Invalid trained adapter")
    directory.mkdir()
    (directory / "adapter_config.json").write_bytes((ADAPTER / "adapter_config.json").read_bytes())
    mx.save_safetensors(str(directory / "adapters.safetensors"), updated)
    peak = mx.get_peak_memory()
    del gradient, gradients, optimizer, model
    mx.clear_cache()
    restored, _ = load(str(MODELS["qwen3"]), adapter_path=str(directory))
    reloaded = validation(restored, valid)
    if not math.isclose(after, reloaded, abs_tol=1e-5):
        raise ValueError("Validation loss changed on reload")
    result = {
        "base": MODELS["qwen3"].name, "start_adapter": ADAPTER.name,
        "seed": SEED, "sample": "Uniform without replacement from 3200 training pairs",
        "steps": steps, "pairs_per_update": 1, "optimizer": "Adam", "learning_rate": RATE,
        "beta": BETA, "initial_cached_loss": initial, "training_loss_per_step": losses,
        "validation_pairs": len(valid), "validation_before": before, "validation_after": after,
        "validation_reloaded": reloaded, "update_seconds": elapsed, "mlx_peak_bytes": peak,
        "trainable_parameters": sum(p.size for p in params.values()),
        "changed_adapter_tensors": changed, "adapter_tensors": len(updated),
        "adapter_sha256": fingerprint(directory / "adapters.safetensors"),
    }
    save(report, result)
    print("Reloaded validation loss", reloaded, "seconds", elapsed, "peak bytes", peak)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", choices=[10, 200], type=int, required=True)
    run(parser.parse_args().steps)
