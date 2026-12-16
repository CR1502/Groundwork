"""Compare the saved MLX baseline with the 200-step Qwen3 adapter."""

import json
from pathlib import Path

from groundwork.evaluation import qwen_baseline
from groundwork.evaluation.compare import sample_notes, score_replies

ADAPTER = Path("outputs/adapters/qwen3_200")
REPLIES = Path("outputs/qwen3_mlx_200.jsonl")
REPORT = Path("results/qwen3_mlx_comparison_200.json")


def categories(output):
    labels = {claim: "supported" for claim in output.supported_claims}
    for item in output.unsupported_claims:
        labels[item.claim] = "unsupported"
    for item in output.contradicted_claims:
        labels[item.claim] = "contradicted"
    return labels


def category_scores(pairs):
    """Rows of the confusion matrix are actual labels, columns are predictions."""
    labels = ("supported", "unsupported", "contradicted")
    matrix = {label: dict.fromkeys(labels, 0) for label in labels}
    total = correct = 0
    for gold, prediction in pairs:
        predicted = categories(prediction)
        for claim, expected in categories(gold).items():
            actual = predicted[claim]
            matrix[expected][actual] += 1
            total += 1
            correct += actual == expected
    return {
        "correct": correct, "total": total,
        "accuracy": correct / total if total else None,
        "actual_by_predicted": matrix,
    }


def comparison(rows, original, tuned):
    results = {}
    scorable = []
    for version, records, steps in [("original", original, 0), ("lora", tuned, 200)]:
        if any(record["version"] != version for record in records):
            raise ValueError(f"Expected {version} predictions")
        summary = qwen_baseline.summarize(rows, records, steps)
        _, pairs = score_replies(rows, records)
        summary["categories_on_scorable_notes"] = category_scores(pairs.values())
        results[version] = summary
        scorable.append(set(pairs))
    results["shared_scorable_patients"] = sorted(scorable[0] & scorable[1])
    return results


def read_records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


if __name__ == "__main__":
    rows = sample_notes()
    original = read_records(qwen_baseline.REPLIES)
    if qwen_baseline.summarize(rows, original) != json.loads(qwen_baseline.REPORT.read_text()):
        raise ValueError("Saved replies do not reproduce the baseline")
    if not REPLIES.exists():
        qwen_baseline.generate_replies(rows, REPLIES, ADAPTER)
    report = comparison(rows, original, read_records(REPLIES))
    REPORT.write_text(json.dumps(report, indent=2) + "\n")
