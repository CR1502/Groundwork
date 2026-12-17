"""Configure and check local LoRA adapters without updating weights."""

import argparse
import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from mlx_lm import load
from mlx_lm.tuner.datasets import CacheDataset, ChatDataset
from mlx_lm.tuner.trainer import TrainingArgs, iterate_batches
from mlx_lm.tuner.utils import linear_to_lora_layers

MODEL = Path("models/SmolLM2-360M-Instruct")
ADAPTERS = Path("outputs/adapters/smollm2")
MODELS = {"smollm2": MODEL, "qwen3": Path("models/Qwen3-1.7B")}
LEARNING_RATE = 0.0001
NUM_LAYERS = 16
LORA = {"rank": 8, "scale": 20.0, "dropout": 0.0}
ARGS = TrainingArgs(
    batch_size=1,
    iters=20,
    max_seq_length=512,
    steps_per_report=5,
    steps_per_eval=10,
    val_batches=10,
    steps_per_save=20,
    adapter_file=str(ADAPTERS / "adapters.safetensors"),
)


def response_token_losses(model, batch, lengths):
    """Return negative log probabilities, zeroing prompt and padding positions."""
    # Each token predicts the next one, so target positions start at 1.
    logits = model(batch[:, :-1])
    targets = batch[:, 1:]
    positions = mx.arange(1, batch.shape[1])
    start = lengths[:, 0:1]  # first assistant token
    end = lengths[:, 1:2]    # first padding token
    mask = (positions >= start) & (positions < end)
    losses = nn.losses.cross_entropy(logits, targets)
    return (losses * mask).astype(mx.float32), mask.sum()


def response_loss(model, batch, lengths):
    losses, count = response_token_losses(model, batch, lengths)
    return losses.sum() / count, count


def qwen_tokens(tokenizer, messages, *, add_generation_prompt):
    # Copy the user message so the shared dataset stays unchanged.
    chat = []
    for message in messages:
        if message["role"] == "user":
            message = {**message, "content": message["content"] + "\n/no_think"}
        chat.append(message)
    return tokenizer.apply_chat_template(
        chat, enable_thinking=False, add_generation_prompt=add_generation_prompt,
        return_dict=False,
    )


class QwenDataset(ChatDataset):
    def process(self, row):
        messages = row["messages"]
        prompt = qwen_tokens(self.tokenizer, messages[:-1], add_generation_prompt=True)
        tokens = qwen_tokens(self.tokenizer, messages, add_generation_prompt=False)
        # Qwen places empty thinking markers before the JSON. Mask them too.
        if tokens[:len(prompt)] != prompt:
            raise ValueError("Qwen training and generation prompts differ")
        return tokens, len(prompt)


def load_split(path: Path, tokenizer, name="smollm2") -> CacheDataset:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if not rows:
        raise ValueError(f"Empty dataset: {path}")
    dataset_type = QwenDataset if name == "qwen3" else ChatDataset
    dataset = CacheDataset(dataset_type(rows, tokenizer, mask_prompt=True))
    for index, row in enumerate(rows):
        tokens, start = dataset[index]
        if not 0 < start < len(tokens) <= ARGS.max_seq_length:
            raise ValueError(f"Invalid length or mask in {path}, row {index + 1}")
        answer = row["messages"][-1]["content"]
        if tokenizer.decode(tokens[start:]) != answer + tokenizer.eos_token + "\n":
            raise ValueError(f"Incorrect response boundary in {path}, row {index + 1}")
    return dataset


def setup(name="smollm2"):
    path = MODELS[name]
    if not path.is_dir():
        raise FileNotFoundError(path)
    model, tokenizer = load(str(path))
    splits = Path("data/splits")
    train = load_split(splits / "train_sft.jsonl", tokenizer, name)
    valid = load_split(splits / "validation_sft.jsonl", tokenizer, name)

    mx.random.seed(42)
    model.freeze()
    linear_to_lora_layers(model, NUM_LAYERS, LORA)
    return model, train, valid


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check local LoRA setup without training.")
    parser.add_argument("--model", choices=MODELS, default="smollm2")
    name = parser.parse_args().model
    model, train, valid = setup(name)
    params = tree_flatten(model.trainable_parameters())
    if not params or any(not name.endswith(("lora_a", "lora_b")) for name, _ in params):
        raise ValueError("Expected only LoRA parameters to be trainable")
    print("Trainable adapter parameters:", sum(p.size for _, p in params))
    model.eval()
    for split, dataset in [("train", train), ("validation", valid)]:
        batches = iterate_batches(dataset, ARGS.batch_size, ARGS.max_seq_length, seed=42)
        batch, lengths = next(batches)
        loss, count = response_loss(model, batch, lengths)
        start, end = lengths.tolist()[0]
        if count.item() != end - start or not mx.isfinite(loss).item():
            raise ValueError(f"Invalid masked loss for {split}")
        longest = max(len(dataset[i][0]) for i in range(len(dataset)))
        print(split, len(dataset), "rows, longest sequence", longest,
              "sample loss", loss.item(), "response tokens", count.item())
    print("MLX peak memory (GB):", mx.get_peak_memory() / 1e9)
