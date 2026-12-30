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
PHASE8 = Path("results/phase8.json")
UNFAMILIAR = ("A_WB", "B_WA", "B_WB")
CONFIGS = [(c, d) for d in ("v1", "v2") for c in ("copy-v1", "ids-v2")]
SEEDS = (42, 43, 44)
# Dashboard row -> (set, cells, metric). Several cells are pooled by summing counts and denominators.
ROWS = {
    "A_WA": ("v2_sealed", ("A_WA",), "fully_correct"),
    "A_WB": ("v2_sealed", ("A_WB",), "fully_correct"),
    "B_WA": ("v2_sealed", ("B_WA",), "fully_correct"),
    "B_WB": ("v2_sealed", ("B_WB",), "fully_correct"),
    "unfamiliar": ("v2_sealed", UNFAMILIAR, "fully_correct"),
    "style": ("v2_sealed", ("style",), "fully_correct"),
    "mixed_flagged": ("v2_sealed", ("mixed",), "mixed_flag_rate"),
    "usable": ("v2_sealed", ("all",), "usable"),
    "recall_familiar": ("v2_sealed", ("A_WA",), "contradiction_recall"),
    "recall_unfamiliar": ("v2_sealed", UNFAMILIAR, "contradiction_recall"),
    "false_alarms_familiar": ("v2_sealed", ("A_WA",), "false_alarms"),
    "false_alarms_unfamiliar": ("v2_sealed", UNFAMILIAR, "false_alarms"),
    "v1_test": ("v1_test", ("all",), "fully_correct"),
    "v1_ood": ("v1_ood", ("all",), "fully_correct"),
}
CRITERIA = {
    "1_unfamiliar_gain": "Unfamiliar gain of at least 10 points",
    "2_familiar_holds": "Familiar accuracy holds",
    "3_contradictions_hold": "Contradiction detection holds",
    "4_false_alarms_low": "False alarms stay low",
    "5_valid_output": "Valid output in every sealed cell",
    "6_no_cell_collapse": "No sealed cell drops more than 5 points",
    "7_beats_concept_rule": "Beats the concept rule",
    "8_seeds_agree": "Seeds 43 and 44 agree",
    "9_hosted_parity": "Hosted parity",
}


def phase8_metric(entry, set_name, cells, metric):
    """{count, of, rate} for one model, or None when the set or cell was not scored."""
    summaries = ((entry or {}).get(set_name) or {}).get("common_task", {})
    if not all(cell in summaries for cell in cells):
        return None
    if len(cells) == 1:
        return dict(summaries[cells[0]][metric])
    count = sum(summaries[cell][metric]["count"] for cell in cells)
    total = sum(summaries[cell][metric]["of"] for cell in cells)
    return {"count": count, "of": total, "rate": count / total if total else None}


def phase8_summary(report):
    """Phase 8 rows for the release, each configuration at seed 42, and each seed range."""
    per_model = {}
    for name in report["sets"]["v2_sealed"].keys() | report["models"].keys():
        entry = {set_name: models.get(name) for set_name, models in report["sets"].items()}
        rows = {row: phase8_metric(entry, *spec) for row, spec in ROWS.items()}
        per_model[name] = rows if any(rows.values()) else None
    configs = []
    for contract, data in CONFIGS:
        runs = {seed: per_model.get(f"{contract}_{data}_400_s{seed}") for seed in SEEDS}
        ranges = {}
        for row in ROWS:
            values = [(seed, runs[seed][row]) for seed in SEEDS
                      if runs[seed] and runs[seed][row] and runs[seed][row]["rate"] is not None]
            ranges[row] = None if not values else {
                "min": min(values, key=lambda v: v[1]["rate"])[1],
                "max": max(values, key=lambda v: v[1]["rate"])[1],
                "seeds": [seed for seed, _ in values]}
        configs.append({"contract": contract, "data": data, "name": f"{contract}_{data}_400_s42",
                        "seed_42": runs[42], "range": ranges})
    criteria = report.get("criteria")
    settings = report["settings"]
    return {
        "label": "Synthetic data only. Measured locally on a Mac with MLX, not on the hosted demo.",
        "hardware": settings["hardware"], "steps": settings["steps"], "candidate": settings["candidate"],
        "release_reproduces_phase6_v1_test": report.get("release_reproduces_phase6_v1_test"),
        "release": per_model.get("release"),
        "configs": configs,
        "criteria": criteria and {
            "verdict": criteria["verdict"],
            "results": [{"id": key, "label": CRITERIA.get(key, key), "result": value}
                        for key, value in criteria["results"].items()]},
    }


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


def phase8_export(path):
    """The Phase 8 block, or None before results/phase8.json exists."""
    return phase8_summary(json.loads(path.read_text())) if path.exists() else None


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
    if (phase8 := phase8_export(PHASE8)) is not None:
        data["phase8"] = phase8
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DESTINATION, help="Path for the exported JSON")
    parser.parse_args().output.write_text(json.dumps(build(), ensure_ascii=False, allow_nan=False, indent=2) + "\n")
