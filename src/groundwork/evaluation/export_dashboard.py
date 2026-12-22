"""Bundle aggregate metrics and 50 synthetic comparisons for the static demo."""

import argparse
import json
from pathlib import Path

from pydantic import ValidationError

from groundwork.baselines.judge import check_reply
from groundwork.evaluation.phase6 import ROOT, datasets, load_batches
from groundwork.evaluation.qwen_comparison import categories
from groundwork.schemas import NoteInput, NoteOutput

DESTINATION = Path(__file__).resolve().parents[1] / "web" / "research.json"


def outcome(row, reply):
    try:
        prediction = check_reply(NoteInput.model_validate(row["input"]), reply)
    except ValidationError:
        return "Invalid response"
    except ValueError:
        return "Claim mismatch"
    gold = NoteOutput.model_validate(row["output"])
    if categories(gold) != categories(prediction) or gold.status != prediction.status:
        return "Wrong classification"
    return "Fully correct"


def build():
    report = json.loads(Path("results/phase6.json").read_text())
    earlier = json.loads(Path("results/benchmark.json").read_text())["models"]
    splits = datasets()
    data = {"models": {}, "cases": {}, "training": {}, "baselines": {}}
    for split in ("standard", "ood"):
        # First 25 patients, one variant each. Rotate the four error patterns.
        indices = [4*i + (i+3) % 4 for i in range(25)]
        rows = splits[split]
        cases = [dict(input=rows[i]["input"], gold=rows[i]["output"], predictions={}) for i in indices]
        data["cases"][split] = cases
        for name, model in report["models"].items():
            timing = model["timing"]
            summary = data["models"].setdefault(name, {
                "seconds": timing["mean_seconds"], "gb": timing["serial_peak_bytes"] / 1e9,
                "weights": timing["parameter_bytes"] / 1e9,
                "original": model["original_ood_subset"]["fully_correct_notes"],
                "rephrased": model["rephrased"]["fully_correct_notes"],
            })
            scores = model[split]
            summary[split] = {
                "invalid_json": scores["notes"] - scores["valid_json"],
                "high_confidence": scores["confidence"]["high"]["notes"],
                "valid": scores["valid_schema"],
                "accuracy": scores["end_to_end_accuracy"], "correct": scores["fully_correct_notes"],
                "schema": scores["valid_schema"] / scores["notes"], "scorable": scores["scorable"],
                "coverage": scores["reliability"], "calibration": scores["calibration"],
                **(scores["metrics_on_scorable_notes"] or {}),
            }
            records, _, _ = load_batches(ROOT / name, timing["key"], split, rows)
            for case, i in zip(cases, indices):
                reply = records[i]["reply"]
                case["predictions"][name] = {"status": outcome(rows[i], reply), "text": reply}
        data["baselines"][split] = {
            name: scores[split].get("fully_correct_notes")
            for name, scores in earlier.items() if name not in ("overlap", "qwen3_200_mlx")
        }
    for name, path in [("sft", "qwen3_prototype_200"), ("dpo", "qwen3_dpo_200")]:
        run = json.loads(Path(f"results/{path}.json").read_text())
        loss = run["training_loss_per_step"]
        validation = run.get("validation_loss") or {"0": run["validation_before"], "200": run["validation_after"]}
        data["training"][name] = {
            "train": [sum(loss[i:i+10])/10 for i in range(0, 200, 10)],
            "validation": validation,
        }
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DESTINATION, help="Path for the exported JSON")
    parser.parse_args().output.write_text(json.dumps(build(), ensure_ascii=False, allow_nan=False, indent=2) + "\n")
