"""Precompute frozen reference scores for the full DPO training split."""

import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from time import perf_counter

import mlx.core as mx
from mlx_lm import load

from groundwork.evaluation.qwen_comparison import ADAPTER
from groundwork.training.finetune import MODELS
from groundwork.training.reference import TRAIN, score_pair

CACHE = Path("outputs/reference_full.json")
REPORT = Path("results/reference_full.json")


def fingerprint(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def verify(pairs, scores):
    """A checkpoint must match the beginning of the training file exactly."""
    if len(scores) > len(pairs):
        raise ValueError("Too many saved scores")
    for i, (pair, score) in enumerate(zip(pairs, scores), 1):
        key = hashlib.sha256(json.dumps(pair, sort_keys=True).encode()).hexdigest()
        if score["pair_sha256"] != key or score["mistake"] != pair["mistake"]:
            raise ValueError(f"Wrong pair at row {i}")
        for side in ("chosen", "rejected"):
            value = score[side]
            if not math.isfinite(value) or value > 0:
                raise ValueError(f"Invalid {side} score at row {i}")


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def compute(pairs, identity, cache, model_path):
    state = {"identity": identity, "scores": [], "scoring_seconds": 0.0, "mlx_peak_bytes": 0}
    if cache.exists():
        state = json.loads(cache.read_text())
        if state["identity"] != identity:
            raise ValueError("Training data or model changed since checkpoint")
    scores = state["scores"]
    verify(pairs, scores)
    if len(scores) == len(pairs):
        return state

    model, tokenizer = load(str(model_path), adapter_path=str(ADAPTER))
    model.eval()
    model.freeze()
    mx.eval(model.parameters())
    for start in range(len(scores), len(pairs), 25):
        batch = pairs[start:start + 25]
        before = perf_counter()
        new = [score_pair(model, tokenizer, pair) for pair in batch]
        state["scoring_seconds"] += perf_counter() - before
        verify(batch, new)
        scores.extend(new)
        state["mlx_peak_bytes"] = max(state["mlx_peak_bytes"], mx.get_peak_memory())
        save(cache, state)
        if len(scores) % 100 == 0 or len(scores) == len(pairs):
            print(len(scores), "pairs saved,", round(state["scoring_seconds"]), "seconds", flush=True)
    return state


def run():
    path = MODELS["qwen3"]
    if not path.is_dir():
        raise FileNotFoundError(path)
    pairs = [json.loads(line) for line in TRAIN.read_text().splitlines()]
    if len(pairs) != 3200:
        raise ValueError("Expected 3200 training pairs")
    files = [TRAIN, ADAPTER / "adapters.safetensors", ADAPTER / "adapter_config.json",
             *sorted(path.glob("*.json")), *sorted(path.glob("*.safetensors"))]
    identity = {str(file): fingerprint(file) for file in files}
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    compute(pairs, identity, CACHE, path)
    state = json.loads(CACHE.read_text())
    scores = state.pop("scores")
    verify(pairs, scores)
    if len(scores) != len(pairs) or state["identity"] != identity:
        raise ValueError("Incomplete or mismatched reference file")
    report = {
        **state, "model": path.name, "adapter": ADAPTER.name,
        "pairs": len(scores), "responses": 2 * len(scores),
        "seconds_per_pair": state["scoring_seconds"] / len(scores),
        "mistakes": dict(Counter(item["mistake"] for item in scores)),
        "chosen_higher": sum(item["chosen"] > item["rejected"] for item in scores),
        "ties": sum(item["chosen"] == item["rejected"] for item in scores),
    }
    save(REPORT, report)


if __name__ == "__main__":
    run()
