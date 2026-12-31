"""Train one Phase 10 LoRA adapter with a warmup + cosine schedule and checkpoint selection.

The recipe is the Phase 8 recipe (rank 8, scale 20, last 16 layers, Adam, batch size 1,
answer-only loss) with 1,200 updates, the learning rate warming up from 0 to 0.0001 over
50 updates and then following a cosine decay to 0.00001 at update 1,200. The adapter is
saved at updates 400, 600, 800, 1,000 and 1,200. Each checkpoint is scored on every
validation row once, in file order, and the lowest whole-set loss is kept (ties go to the
later update). The 10-batch probe of Phase 8 is still logged every 10 updates but never
used for selection.

    python -m groundwork.training.phase10_train --seed 42
"""

import argparse
import json
import math
import shutil
from pathlib import Path
from time import perf_counter

from groundwork.contract import CONTRACTS, IDS_V3
from groundwork.training.phase8_train import run_name, sha256, write_conversations

DATA = {"v4": (Path("data/v4/train.jsonl"), Path("data/v4/validation.jsonl"))}
ROOT = Path("outputs/phase10/adapters")
CHECKPOINTS = (400, 600, 800, 1000, 1200)
STEPS = 1200
WARMUP = 50
PEAK = 1e-4
FLOOR = 1e-5


def schedule():
    """Learning rate by optimizer step: linear 0 to PEAK over WARMUP, then cosine to FLOOR."""
    import mlx.optimizers as optim

    return optim.join_schedules(
        [optim.linear_schedule(0.0, PEAK, WARMUP), optim.cosine_decay(PEAK, STEPS - WARMUP, FLOOR)],
        [WARMUP],
    )


def select(losses):
    """The checkpoint with the lowest loss. Ties go to the later update."""
    if not losses:
        raise ValueError("No checkpoint losses.")
    return min(losses, key=lambda step: (losses[step], -step))


def whole_set_batches(dataset, max_seq_length):
    """Every row once, in file order, as batches of one padded like mlx_lm's iterate_batches."""
    import mlx.core as mx
    import numpy as np

    for index in range(len(dataset)):
        tokens, start = dataset[index]
        length = min(len(tokens), max_seq_length)
        width = min(1 + 32 * ((length + 31) // 32), max_seq_length)
        row = np.zeros((1, width), np.int32)
        row[0, :length] = tokens[:length]
        yield mx.array(row), mx.array([[start, length]])


def whole_set_loss(model, dataset, max_seq_length):
    from groundwork.training.prototype import validation_loss

    return validation_loss(model, whole_set_batches(dataset, max_seq_length))


def train(contract, seed, root=ROOT):
    data = "v4"
    if contract not in CONTRACTS:
        raise ValueError(f"Unknown verifier contract: {contract}")
    train_rows, valid_rows = DATA[data]
    for path in (train_rows, valid_rows):
        if not path.is_file():
            raise FileNotFoundError(f"Missing data file: {path}")
    directory = root / run_name(data, contract, STEPS, seed)
    if directory.exists():
        raise FileExistsError(f"{directory} already exists. Use a new name.")

    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten
    from mlx_lm import load
    from mlx_lm.tuner.trainer import iterate_batches
    from mlx_lm.tuner.utils import linear_to_lora_layers

    from groundwork.training.finetune import (
        ARGS, LORA, MODELS, NUM_LAYERS, load_split, response_loss,
    )
    from groundwork.training.prototype import validation_loss

    directory.mkdir(parents=True)
    sizes = {
        "train": write_conversations(train_rows, directory / "train.jsonl", contract),
        "validation": write_conversations(valid_rows, directory / "validation.jsonl", contract),
    }

    model_path = MODELS["qwen3"]
    model, tokenizer = load(str(model_path))
    train_set = load_split(directory / "train.jsonl", tokenizer, "qwen3")
    valid_set = load_split(directory / "validation.jsonl", tokenizer, "qwen3")
    mx.random.seed(seed)
    model.freeze()
    linear_to_lora_layers(model, NUM_LAYERS, LORA)
    params = tree_flatten(model.trainable_parameters())
    if not params or any(not key.endswith(("lora_a", "lora_b")) for key, _ in params):
        raise ValueError("Only LoRA adapters should be trainable.")

    probe = iterate_batches(valid_set, ARGS.batch_size, ARGS.max_seq_length, seed=seed)
    fixed = [next(probe) for _ in range(ARGS.val_batches)]
    batches = iterate_batches(train_set, ARGS.batch_size, ARGS.max_seq_length, seed=seed)
    rate = schedule()
    optimizer = optim.Adam(learning_rate=rate)
    loss_and_grad = nn.value_and_grad(model, response_loss)

    start = perf_counter()
    probe_scores = {0: validation_loss(model, fixed)}
    checkpoint_scores = {}
    losses, answer_tokens = [], 0
    for step in range(1, STEPS + 1):
        batch, lengths = next(batches)
        (loss, count), gradients = loss_and_grad(model, batch, lengths)
        if not math.isfinite(loss.item()):
            raise ValueError(f"Non-finite loss at step {step}")
        optimizer.update(model, gradients)
        mx.eval(model.trainable_parameters(), optimizer.state)
        losses.append(loss.item())
        answer_tokens += count.item()
        if step % ARGS.steps_per_eval == 0:
            probe_scores[step] = validation_loss(model, fixed)
        if step in CHECKPOINTS:
            checkpoint_scores[step] = whole_set_loss(model, valid_set, ARGS.max_seq_length)
            saved = directory / "checkpoints" / str(step)
            saved.mkdir(parents=True)
            mx.save_safetensors(str(saved / "adapters.safetensors"),
                                dict(tree_flatten(model.trainable_parameters())))
            print(directory.name, "checkpoint", step, "validation loss",
                  round(checkpoint_scores[step], 4), flush=True)
        if step % 50 == 0:
            print(directory.name, "step", step, "recent loss",
                  round(sum(losses[-50:]) / len(losses[-50:]), 4), flush=True)
    elapsed = perf_counter() - start
    peak = mx.get_peak_memory()

    selected = select(checkpoint_scores)
    weights = directory / "adapters.safetensors"
    settings = {"fine_tune_type": "lora", "num_layers": NUM_LAYERS, "lora_parameters": LORA}
    (directory / "adapter_config.json").write_text(json.dumps(settings, indent=2) + "\n")
    shutil.copyfile(directory / "checkpoints" / str(selected) / "adapters.safetensors", weights)

    # Put the selected weights in the live model, then reload from disk and compare logits.
    model.load_weights(str(weights), strict=False)
    batch, lengths = fixed[0]
    prompt = batch[:, :lengths[0, 0].item()]
    model.eval()
    expected = model(prompt)[:, -1, :]
    mx.eval(expected)
    del model, optimizer, loss_and_grad, gradients
    mx.clear_cache()
    restored, _ = load(str(model_path), adapter_path=str(directory))
    restored.eval()
    actual = restored(prompt)[:, -1, :]
    if not mx.allclose(expected, actual).item():
        raise ValueError("Reloaded predictions differ from the selected checkpoint.")

    report = {
        "name": directory.name, "data": data, "contract": contract, "steps": STEPS,
        "seed": seed, "model": model_path.name, "optimizer": "Adam",
        "schedule": {"warmup_steps": WARMUP, "peak": PEAK, "floor": FLOOR, "decay": "cosine"},
        "learning_rate_per_step": [float(rate(i)) for i in range(STEPS)],
        "batch_size": ARGS.batch_size, "max_seq_length": ARGS.max_seq_length, **settings,
        "rows": sizes, "train_file_sha256": sha256(train_rows),
        "conversation_sha256": sha256(directory / "train.jsonl"),
        "trainable_parameters": sum(p.size for _, p in params),
        "lora_tensors": len(params), "answer_tokens_trained": answer_tokens,
        "training_loss_per_step": losses,
        "probe_validation_loss": probe_scores,
        "checkpoint_validation_loss": checkpoint_scores, "selected_step": selected,
        "training_seconds": elapsed, "mlx_peak_bytes_before_reload": peak,
        "adapter_bytes": weights.stat().st_size, "adapter_sha256": sha256(weights),
        "reload_max_logit_difference": mx.max(mx.abs(expected - actual)).item(),
    }
    (directory / "train_report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("Saved and verified", directory, "selected step", selected, flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--contract", choices=CONTRACTS, default=IDS_V3)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    train(args.contract, args.seed, args.root)
