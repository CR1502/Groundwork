"""Run Qwen3 on local notes with or without a local adapter."""

import json
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from groundwork.evaluation.compare import sample_notes, score_replies
from groundwork.training.prepare import make_conversation

REPLIES = Path("outputs/qwen3_mlx_baseline.jsonl")
REPORT = Path("results/qwen3_mlx_baseline.json")


def predict_rows(rows, adapter=None):
    import mlx.core as mx
    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler

    from groundwork.training.finetune import MODELS, qwen_tokens

    path = MODELS["qwen3"]
    if not path.is_dir():
        raise FileNotFoundError(path)
    model, tokenizer = load(str(path), adapter_path=str(adapter) if adapter else None)
    model.eval()
    sampler = make_sampler(temp=0.0)
    for row in rows:
        # Only the system and user messages go to the model.
        messages = make_conversation(row)["messages"][:2]
        prompt = qwen_tokens(tokenizer, messages, add_generation_prompt=True)
        start = perf_counter()
        reply = generate(model, tokenizer, prompt=prompt, sampler=sampler, max_tokens=512)
        seconds = perf_counter() - start
        record = {
            "patient_id": row["patient_id"], "version": "lora" if adapter else "original",
            "reply": reply, "seconds": seconds, "mlx_peak_bytes": mx.get_peak_memory(),
        }
        yield record


def generate_replies(rows, destination=REPLIES, adapter=None):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf-8") as file:
        for record in predict_rows(rows, adapter):
            print(json.dumps(record), file=file, flush=True)
            print(record["patient_id"], round(record["seconds"], 2), "seconds", flush=True)


def summarize(rows, records, steps=0):
    scores, _ = score_replies(rows, records)
    times = [record["seconds"] for record in records]
    return {
        "model": "Qwen3-1.7B", "framework": "MLX", "adapter_steps": steps,
        "split": "validation", "patient_ids": [row["patient_id"] for row in rows],
        "temperature": 0, "max_tokens": 512, "enable_thinking": False,
        "mean_generation_seconds": mean(times), "median_generation_seconds": median(times),
        "mlx_peak_bytes": max(record["mlx_peak_bytes"] for record in records),
        **scores,
    }


if __name__ == "__main__":
    rows = sample_notes()
    generate_replies(rows)
    records = [json.loads(line) for line in REPLIES.read_text().splitlines()]
    REPORT.write_text(json.dumps(summarize(rows, records), indent=2) + "\n")
