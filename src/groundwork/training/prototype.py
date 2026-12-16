"""Run a local LoRA experiment and verify the saved LoRA adapter."""

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
from mlx_lm import load
from mlx_lm.tuner.trainer import iterate_batches

from groundwork.training.finetune import (
    ADAPTERS, ARGS, LEARNING_RATE, LORA, MODELS, NUM_LAYERS, response_loss, setup,
)

REPORT = Path("results/smollm2_prototype.json")


def validation_loss(model, batches):
    """Average loss over response tokens, weighting longer answers accordingly."""
    model.eval()
    total = 0.0
    tokens = 0
    for batch, lengths in batches:
        loss, count = response_loss(model, batch, lengths)
        total += loss.item() * count.item()
        tokens += count.item()
    model.train()
    return total / tokens


def adapter_directory(steps, name="smollm2"):
    if name == "smollm2" and steps == 20:
        return ADAPTERS
    return ADAPTERS.with_name(f"{name}_{steps}")


def run(steps=ARGS.iters, name="smollm2"):
    model_path = MODELS[name]
    directory = adapter_directory(steps, name)
    report_path = REPORT.with_name(f"{name}_prototype_{steps}.json")
    if name == "smollm2" and steps == 20:
        report_path = REPORT
    weights = directory / "adapters.safetensors"
    config = directory / "adapter_config.json"
    if any(path.exists() for path in (weights, config, report_path)):
        raise FileExistsError("This prototype already has saved outputs.")

    directory.mkdir(parents=True, exist_ok=True)
    model, train, valid = setup(name)
    params = tree_flatten(model.trainable_parameters())
    if not params or any(not key.endswith(("lora_a", "lora_b")) for key, _ in params):
        raise ValueError("Only LoRA adapters should be trainable.")

    # Reuse the same ten validation notes before and after updates.
    validation = iterate_batches(valid, ARGS.batch_size, ARGS.max_seq_length, seed=42)
    fixed = [next(validation) for _ in range(ARGS.val_batches)]
    batches = iterate_batches(train, ARGS.batch_size, ARGS.max_seq_length, seed=42)
    optimizer = optim.Adam(learning_rate=LEARNING_RATE)
    loss_and_grad = nn.value_and_grad(model, response_loss)

    start = perf_counter()
    validation_scores = {0: validation_loss(model, fixed)}
    print("Initial validation loss", validation_scores[0])
    losses = []
    update_seconds = 0.0
    for step in range(1, steps + 1):
        batch, lengths = next(batches)
        tick = perf_counter()
        (loss, _), gradients = loss_and_grad(model, batch, lengths)
        if not math.isfinite(loss.item()):
            raise ValueError(f"Non-finite loss at step {step}")
        optimizer.update(model, gradients)
        mx.eval(model.trainable_parameters(), optimizer.state)
        update_seconds += perf_counter() - tick
        losses.append(loss.item())

        if step % ARGS.steps_per_report == 0:
            recent = losses[-ARGS.steps_per_report:]
            print("Step", step, "mean training loss", sum(recent) / len(recent))
        if step % ARGS.steps_per_eval == 0:
            validation_scores[step] = validation_loss(model, fixed)
            print("Validation loss", validation_scores[step])

    elapsed = perf_counter() - start
    peak = mx.get_peak_memory()
    settings = {"fine_tune_type": "lora", "num_layers": NUM_LAYERS, "lora_parameters": LORA}
    config.write_text(json.dumps(settings, indent=2) + "\n")
    mx.save_safetensors(str(weights), dict(tree_flatten(model.trainable_parameters())))

    # Compare next-token scores at the end of a validation prompt.
    batch, lengths = fixed[0]
    prompt = batch[:, :lengths[0, 0].item()]
    model.eval()
    expected = model(prompt)[:, -1, :]
    # Release the training model before loading a fresh copy on unified memory.
    mx.eval(expected)
    del model, optimizer, loss_and_grad, gradients
    mx.clear_cache()
    restored, _ = load(str(model_path), adapter_path=str(directory))
    restored.eval()
    actual = restored(prompt)[:, -1, :]
    if not mx.allclose(expected, actual).item():
        raise ValueError("Reloaded predictions differ from the trained model.")

    report = {
        "model": model_path.name, "seed": 42, "optimizer": "Adam",
        "learning_rate": LEARNING_RATE, "batch_size": ARGS.batch_size,
        "steps": steps, "validation_batches": len(fixed), **settings,
        "trainable_parameters": sum(p.size for _, p in params),
        "training_loss_per_step": losses, "validation_loss": validation_scores,
        "training_and_validation_seconds": elapsed, "update_seconds": update_seconds,
        "mlx_peak_bytes_before_reload": peak, "adapter_bytes": weights.stat().st_size,
        "reload_max_logit_difference": mx.max(mx.abs(expected - actual)).item(),
    }
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("Verified adapter reload. Results saved to", report_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODELS, default="smollm2")
    parser.add_argument("--steps", type=int, choices=[20, 200], default=20)
    args = parser.parse_args()
    run(args.steps, args.model)
