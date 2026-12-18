"""Measure frozen Qwen3 reference scoring on 12 training pairs."""

import hashlib
import json
import math
from itertools import islice
from pathlib import Path
from time import perf_counter

import mlx.core as mx
from mlx_lm import load

from groundwork.evaluation.qwen_comparison import ADAPTER
from groundwork.training.dpo import response_log_probs
from groundwork.training.finetune import ARGS, MODELS, QwenDataset

TRAIN = Path("data/splits/train_dpo.jsonl")
PILOT = Path("outputs/reference_pilot.json")
REPORT = Path("results/reference_pilot.json")


def score_pair(model, tokenizer, pair):
    # Keep each score tied to its exact prompt and answers even after shuffling.
    key = hashlib.sha256(json.dumps(pair, sort_keys=True).encode()).hexdigest()
    scores = {"pair_sha256": key, "mistake": pair["mistake"]}
    for side in ("chosen", "rejected"):
        answer = pair[side]
        messages = pair["prompt"] + [{"role": "assistant", "content": answer}]
        row = {"messages": messages}
        tokens, start = QwenDataset([row], tokenizer, mask_prompt=True).process(row)
        if not 0 < start < len(tokens) <= ARGS.max_seq_length:
            raise ValueError("Invalid response length")
        if tokenizer.decode(tokens[start:]) != answer + tokenizer.eos_token + "\n":
            raise ValueError("Incorrect response boundary")
        lengths = mx.array([[start, len(tokens)]])
        score = response_log_probs(model, mx.array([tokens]), lengths).item()
        if not math.isfinite(score):
            raise ValueError("Non-finite reference score")
        scores[side] = score
    return scores


def run_pilot():
    with TRAIN.open(encoding="utf-8") as file:
        pairs = [json.loads(line) for line in islice(file, 12)]
    if len(pairs) != 12:
        raise ValueError("Expected 12 training pairs")

    path = MODELS["qwen3"]
    if not path.is_dir():
        raise FileNotFoundError(path)
    weights = hashlib.sha256((ADAPTER / "adapters.safetensors").read_bytes()).hexdigest()
    start = perf_counter()
    model, tokenizer = load(str(path), adapter_path=str(ADAPTER))
    model.eval()
    model.freeze()
    mx.eval(model.parameters())
    loaded = perf_counter()
    scores = [score_pair(model, tokenizer, pair) for pair in pairs]
    elapsed = perf_counter() - loaded
    report = {
        "model": path.name, "adapter": ADAPTER.name, "adapter_sha256": weights,
        "pairs": len(scores), "responses": 2 * len(scores),
        "load_seconds": loaded - start, "scoring_seconds": elapsed,
        "seconds_per_pair": elapsed / len(scores), "mlx_peak_bytes": mx.get_peak_memory(),
    }
    PILOT.write_text(json.dumps({**report, "scores": scores}, indent=2) + "\n")
    REPORT.write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    run_pilot()
