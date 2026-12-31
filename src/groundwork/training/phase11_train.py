"""Train one Phase 11 LoRA adapter: the Phase 10 recipe on the ids-v4 contract (S IDs).

The recipe is Phase 10's (rank 8, scale 20, last 16 layers, Adam, batch size 1, answer-only
loss, 1,200 updates, warm-up then cosine schedule, checkpoints at 400, 600, 800, 1,000 and
1,200). The trainer does not choose a checkpoint. It records every checkpoint's whole
validation loss and which step has the lowest (ties to the later step) as
validation_loss_step. phase11_select chooses on unseen layouts. Every checkpoint directory
holds adapters.safetensors and adapter_config.json, so each loads with
mlx_lm.load(..., adapter_path=<checkpoint directory>).

    python -m groundwork.training.phase11_train --seed 42
"""

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

from groundwork.contract_v4 import IDS_V4
from groundwork.training.phase10_train import (
    CHECKPOINTS, FLOOR, PEAK, STEPS, WARMUP, schedule, select, whole_set_loss,
)
from groundwork.training.phase8_train import run_name, sha256, write_conversations

DATA = {"v4": (Path("data/v4/train.jsonl"), Path("data/v4/validation.jsonl"))}
ROOT = Path("outputs/phase11/adapters")
V4_TRAIN_SHA256 = "8d2b7564ccedea521deaabaab3f204302da930c33ef01d50b461b6249fde0904"


def validation_loss_step(losses):
    """The step with the lowest whole-validation loss. Ties go to the later step."""
    return select(losses)


def train(seed, root=ROOT):
    data = "v4"
    train_rows, valid_rows = DATA[data]
    for path in (train_rows, valid_rows):
        if not path.is_file():
            raise FileNotFoundError(f"Missing data file: {path}")
    if sha256(train_rows) != V4_TRAIN_SHA256:
        raise ValueError(f"{train_rows} does not match the pinned v4 train hash.")
    directory = root / run_name(data, IDS_V4, STEPS, seed)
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
        "train": write_conversations(train_rows, directory / "train.jsonl", IDS_V4),
        "validation": write_conversations(valid_rows, directory / "validation.jsonl", IDS_V4),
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
    settings = {"fine_tune_type": "lora", "num_layers": NUM_LAYERS, "lora_parameters": LORA}

    probe = iterate_batches(valid_set, ARGS.batch_size, ARGS.max_seq_length, seed=seed)
    fixed = [next(probe) for _ in range(ARGS.val_batches)]
    batches = iterate_batches(train_set, ARGS.batch_size, ARGS.max_seq_length, seed=seed)
    rate = schedule()
    optimizer = optim.Adam(learning_rate=rate)
    loss_and_grad = nn.value_and_grad(model, response_loss)

    start = perf_counter()
    probe_scores = {0: validation_loss(model, fixed)}
    checkpoint_scores, checkpoint_hashes = {}, {}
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
            (saved / "adapter_config.json").write_text(json.dumps(settings, indent=2) + "\n")
            checkpoint_hashes[step] = {name: sha256(saved / name) for name in
                                       ("adapters.safetensors", "adapter_config.json")}
            print(directory.name, "checkpoint", step, "validation loss",
                  round(checkpoint_scores[step], 4), flush=True)
        if step % 50 == 0:
            print(directory.name, "step", step, "recent loss",
                  round(sum(losses[-50:]) / len(losses[-50:]), 4), flush=True)
    elapsed = perf_counter() - start
    peak = mx.get_peak_memory()

    lowest = validation_loss_step(checkpoint_scores)
    report = {
        "name": directory.name, "data": data, "contract": IDS_V4, "steps": STEPS,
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
        "checkpoint_validation_loss": checkpoint_scores, "validation_loss_step": lowest,
        "checkpoint_sha256": checkpoint_hashes,
        "training_seconds": elapsed, "mlx_peak_bytes": peak,
    }
    (directory / "train_report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("Saved", directory, "validation-loss step", lowest, flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    train(args.seed, args.root)
