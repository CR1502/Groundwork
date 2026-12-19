"""Score saved predictions without loading model weights or making network calls."""

import json
from collections import Counter
from pathlib import Path

from pydantic import ValidationError

from groundwork.evaluation.benchmark import f1_gap, quality
from groundwork.evaluation.phase6_generate import BATCH, LIMIT, ROOT, VARIANTS, batch_key, datasets
from groundwork.evaluation.qwen_comparison import categories
from groundwork.schemas import NoteOutput

REPORT = Path("results/phase6.json")


def load_batches(directory, key, name, rows):
    replies = []
    seconds = peak = 0
    for i in range(0, len(rows), BATCH):
        group = rows[i:i+BATCH]
        batch = json.loads((directory / f"{name}_{i}.json").read_text())
        if (batch["key"] != key or batch["rows"] != batch_key(group)
                or len(batch["texts"]) != len(group)):
            raise ValueError(f"Mismatched predictions for {name} batch {i}")
        replies.extend({"reply": text} for text in batch["texts"])
        seconds += batch["seconds"]
        peak = max(peak, batch["peak"])
    return replies, seconds, peak


def confidence(rows, records, correct):
    # A valid response can still fail the verbatim claim rule. Count it as incorrect.
    counts = Counter()
    hits = Counter()
    copied = 0
    for i, (row, record) in enumerate(zip(rows, records, strict=True)):
        try:
            prediction = NoteOutput.model_validate_json(record["reply"])
        except ValidationError:
            continue
        counts[prediction.confidence] += 1
        hits[prediction.confidence] += i in correct
        gold = NoteOutput.model_validate(row["output"])
        copied += len(categories(gold).keys() & categories(prediction).keys())
    bins = {
        label: {"notes": counts[label], "correct": hits[label],
                "accuracy": hits[label] / counts[label] if counts[label] else None}
        for label in ("low", "medium", "high")
    }
    return bins, copied


def calibration(bins, validation):
    """Map confidence labels to validation accuracy, leaving unseen labels unscored."""
    n = squared = gap = 0
    for label, group in bins.items():
        p = validation[label]["accuracy"]
        if p is None or not group["notes"]:
            continue
        n += group["notes"]
        squared += group["correct"] * (1 - p)**2 + (group["notes"] - group["correct"]) * p**2
        gap += group["notes"] * abs(group["accuracy"] - p)
    return {"mapped_notes": n, "brier": squared / n if n else None,
            "expected_calibration_error": gap / n if n else None}


def evaluate(variant, data):
    directory = ROOT / variant
    timing = json.loads((directory / "timing.json").read_text())
    result = {"timing": timing}
    correct = {}
    for name, rows in data.items():
        replies, seconds, peak = load_batches(directory, timing["key"], name, rows)
        scores, correct[name] = quality(rows, replies)
        bins, copied = confidence(rows, replies, correct[name])
        if sum(v["correct"] for v in bins.values()) != len(correct[name]):
            raise ValueError("Confidence counts disagree with note accuracy")
        result[name] = {
            **scores, "confidence": bins, "verbatim_claims_in_valid_replies": copied,
            "batch_seconds": seconds, "notes_per_second": len(rows) / seconds, "peak_bytes": peak,
        }
    for name in ("standard", "ood"):
        result[name]["calibration"] = calibration(
            result[name]["confidence"], result["validation"]["confidence"])
    result["standard_minus_ood_f1_points"] = f1_gap(result)
    original = [data["ood"][4*i + i%4] for i in range(100)]
    records, _, _ = load_batches(directory, timing["key"], "ood", data["ood"])
    matched, _ = quality(original, [records[4*i + i%4] for i in range(100)])
    result["original_ood_subset"] = matched
    return result, correct


def paired(left, right, n):
    return {"both_correct": len(left & right), "left_only": len(left - right),
            "right_only": len(right - left), "both_wrong": n - len(left | right),
            "right_minus_left_points": 100 * (len(right) - len(left)) / n}


def run():
    data = datasets()
    models = {}
    hits = {}
    for variant in VARIANTS:
        models[variant], hits[variant] = evaluate(variant, data)
    comparisons = {}
    for left, right in [("base", "sft"), ("sft", "dpo"), ("dpo", "dpo4"), ("sft", "sft4")]:
        comparisons[f"{left}_vs_{right}"] = {
            name: paired(hits[left][name], hits[right][name], len(data[name]))
            for name in ("standard", "ood")
        }
    report = {
        "model": "Qwen3-1.7B MLX", "temperature": 0, "thinking": False,
        "max_tokens": LIMIT, "batch_size": BATCH,
        "quantization": "dpo4 and sft4 use 4-bit affine base weights in groups of 64 with unchanged adapters.",
        "timing": "Single-note generation on 12 validation prompts after one warmup. "
                  "Peak MLX allocation since model preparation. Batch throughput measured separately.",
        "scoring": "Binary and category metrics require complete, exact claim coverage. "
                   "End-to-end counts every note, requiring correct status and claim categories. "
                   "Explanations are ungraded. Null indicates unavailable or undefined.",
        "calibration": "Validation accuracy per reported confidence level on 100 validation notes "
                       "maps labels to probabilities. Brier and ECE exclude invalid schemas and "
                       "levels unseen in validation. These are post-hoc estimates.",
        "diagnostic": "100 OOD notes rephrased in training style with unchanged source and facts. "
                      "Compare with original_ood_subset only. No changes to test files.",
        "models": models, "paired_end_to_end": comparisons,
    }
    REPORT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    run()
