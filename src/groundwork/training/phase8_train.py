"""Train one Phase 8 LoRA adapter: a chosen contract, training file, budget and seed.

The recipe matches the released supervised run (rank 8, scale 20, last 16 layers, Adam at
0.0001, batch size 1, answer-only loss). Only the data file, the contract, the number of
updates and the seed change. Every run writes to its own ignored directory and refuses to
overwrite an earlier one.

    python -m groundwork.training.phase8_train --data v2 --contract ids-v2 --steps 400 --seed 42
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

from groundwork.contract import CONTRACTS
from groundwork.training.prepare import make_conversation

DATA = {
    "v1": (Path("data/splits/train.jsonl"), Path("data/splits/validation.jsonl")),
    "v2": (Path("data/v2/train.jsonl"), Path("data/v2/validation.jsonl")),
    "v3": (Path("data/v3/train.jsonl"), Path("data/v3/validation.jsonl")),
}
ROOT = Path("outputs/phase8/adapters")


def run_name(data, contract, steps, seed):
    return f"{contract}_{data}_{steps}_s{seed}"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_conversations(source, destination, contract):
    rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()]
    rows = [row for row in rows if "mixed" not in row.get("labels", [])]
    lines = [json.dumps(make_conversation(row, contract), ensure_ascii=False) for row in rows]
    destination.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(lines)


def train(data, contract, steps, seed, root=ROOT):
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten
    from mlx_lm import load
    from mlx_lm.tuner.trainer import iterate_batches
    from mlx_lm.tuner.utils import linear_to_lora_layers

    from groundwork.training.finetune import (
        ARGS, LEARNING_RATE, LORA, MODELS, NUM_LAYERS, load_split, response_loss,
    )
    from groundwork.training.prototype import validation_loss

    directory = root / run_name(data, contract, steps, seed)
    if directory.exists():
        raise FileExistsError(f"{directory} already exists. Use a new name.")
    directory.mkdir(parents=True)
    train_rows, valid_rows = DATA[data]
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

    validation = iterate_batches(valid_set, ARGS.batch_size, ARGS.max_seq_length, seed=seed)
    fixed = [next(validation) for _ in range(ARGS.val_batches)]
    batches = iterate_batches(train_set, ARGS.batch_size, ARGS.max_seq_length, seed=seed)
    optimizer = optim.Adam(learning_rate=LEARNING_RATE)
    loss_and_grad = nn.value_and_grad(model, response_loss)

    start = perf_counter()
    scores = {0: validation_loss(model, fixed)}
    losses, answer_tokens = [], 0
    for step in range(1, steps + 1):
        batch, lengths = next(batches)
        (loss, count), gradients = loss_and_grad(model, batch, lengths)
        if not math.isfinite(loss.item()):
            raise ValueError(f"Non-finite loss at step {step}")
        optimizer.update(model, gradients)
        mx.eval(model.trainable_parameters(), optimizer.state)
        losses.append(loss.item())
        answer_tokens += count.item()
        if step % ARGS.steps_per_eval == 0:
            scores[step] = validation_loss(model, fixed)
        if step % 50 == 0:
            print(directory.name, "step", step, "recent loss",
                  round(sum(losses[-50:]) / len(losses[-50:]), 4), flush=True)
    elapsed = perf_counter() - start
    peak = mx.get_peak_memory()

    weights = directory / "adapters.safetensors"
    settings = {"fine_tune_type": "lora", "num_layers": NUM_LAYERS, "lora_parameters": LORA}
    (directory / "adapter_config.json").write_text(json.dumps(settings, indent=2) + "\n")
    mx.save_safetensors(str(weights), dict(tree_flatten(model.trainable_parameters())))

    # Reload from disk and compare next-token scores on a validation prompt.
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
        raise ValueError("Reloaded predictions differ from the trained model.")

    report = {
        "name": directory.name, "data": data, "contract": contract, "steps": steps,
        "seed": seed, "model": model_path.name, "optimizer": "Adam",
        "learning_rate": LEARNING_RATE, "batch_size": ARGS.batch_size,
        "max_seq_length": ARGS.max_seq_length, **settings,
        "rows": sizes, "train_file_sha256": sha256(train_rows),
        "conversation_sha256": sha256(directory / "train.jsonl"),
        "trainable_parameters": sum(p.size for _, p in params),
        "lora_tensors": len(params), "answer_tokens_trained": answer_tokens,
        "training_loss_per_step": losses, "validation_loss": scores,
        "training_seconds": elapsed, "mlx_peak_bytes_before_reload": peak,
        "adapter_bytes": weights.stat().st_size, "adapter_sha256": sha256(weights),
        "reload_max_logit_difference": mx.max(mx.abs(expected - actual)).item(),
    }
    (directory / "train_report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("Saved and verified", directory, flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", choices=DATA, required=True)
    parser.add_argument("--contract", choices=CONTRACTS, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    train(args.data, args.contract, args.steps, args.seed, args.root)
