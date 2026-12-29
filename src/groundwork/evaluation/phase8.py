"""Score saved Phase 8 replies and apply the pre-registered release rules.

    python -m groundwork.evaluation.phase8 [--output results/phase8.json]

Reads raw replies from outputs/phase8/generations, written by phase8_generate. Every system is
scored on the same per-sentence labels with exact matching only. The criteria and thresholds
come from results/phase8_preregistration.md. They are written here as code, so the verdict
follows from the numbers.
"""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from groundwork.evaluation import protocol, uncertainty
from groundwork.evaluation.benchmark import quality
from groundwork.evaluation.common_task import score_set
from groundwork.evaluation.phase8_generate import (
    ADAPTERS, PREREGISTRATION, ROOT, SETS, model_spec, replies,
)
from groundwork.training.phase8_train import run_name

SEEDS = (42, 43, 44)
STEPS = 400
CELLS = [(d, c) for d in ("v1", "v2") for c in ("copy-v1", "ids-v2")]
MODELS = ["release"] + [run_name(d, c, STEPS, s) for d, c in CELLS for s in SEEDS]
CANDIDATE = run_name("v2", "ids-v2", STEPS, 42)
UNFAMILIAR = ("A_WB", "B_WA", "B_WB")
FAMILIAR = "A_WA"
WHOLE_CELLS = ("A_WA", "A_WB", "B_WA", "B_WB", "style")
RESAMPLES, SEED = 10_000, 20261229
MANIFEST = Path("data/v2/manifest.json")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pick(records, cells):
    return [r for r in records if r["cell"] in cells]


def rate(summary, key):
    return summary[key]["rate"]


def shared_accuracy(a, b):
    """Label accuracy on sentences where both systems returned a label: judgement, not format."""
    counts = {"sentences": 0, "a_correct": 0, "b_correct": 0}
    for left, right in uncertainty._pair(a, b):
        for gold, pa, pb in zip(left["gold"], left["predicted"], right["predicted"]):
            if gold == "mixed" or "missing" in (pa, pb):
                continue
            counts["sentences"] += 1
            counts["a_correct"] += pa == gold
            counts["b_correct"] += pb == gold
    n = counts["sentences"]
    counts["a_rate"] = counts["a_correct"] / n if n else None
    counts["b_rate"] = counts["b_correct"] / n if n else None
    return counts


def compare(a, b):
    result = uncertainty.compare(a, b, RESAMPLES, SEED)
    result["shared_sentences"] = shared_accuracy(a, b)
    return result


def model_info(name):
    adapter, contract = model_spec(name)
    timing = json.loads((ROOT / name / "timing.json").read_text())
    info = {"contract": contract, "adapter": str(adapter),
            "adapter_sha256": sha256(adapter / "adapters.safetensors"),
            "serial_mean_seconds": timing["mean_seconds"],
            "serial_median_seconds": timing["median_seconds"],
            "serial_peak_bytes": timing["serial_peak_bytes"],
            "parameter_bytes": timing["parameter_bytes"]}
    report = adapter / "train_report.json"
    if report.exists():
        train = json.loads(report.read_text())
        info["training"] = {key: train[key] for key in (
            "data", "steps", "seed", "rows", "train_file_sha256", "answer_tokens_trained",
            "training_seconds", "mlx_peak_bytes_before_reload", "adapter_bytes",
            "reload_max_logit_difference")}
        info["training"]["final_validation_loss"] = train["validation_loss"][str(train["steps"])]
    return info


def batch_seconds(name, set_name, count):
    total = 0.0
    for i in range(0, count, 8):
        total += json.loads((ROOT / name / f"{set_name}_{i}.json").read_text())["seconds"]
    return total


def score_all():
    scored, sets = {}, {}
    for set_name in SETS:
        sets[set_name] = {}
        for name in MODELS:
            if not (ROOT / name / f"{set_name}_0.json").exists():
                continue
            rows, texts = replies(name, set_name)
            contract = model_spec(name)[1]
            records = score_set(rows, texts, contract)
            for record in records:
                record["cell"] = record["cell"] or "all"
            scored[name, set_name] = records
            entry = {"common_task": protocol.report(records),
                     "per_sentence_exact": protocol.summarize(records, "predicted_exact"),
                     "batched_seconds": batch_seconds(name, set_name, len(rows))}
            if contract == "copy-v1" and set_name in ("v1_test", "v1_ood"):
                original, _ = quality(rows, [{"reply": text} for text in texts])
                entry["original_rules"] = original
            sets[set_name][name] = entry
    return scored, sets


def concept_rule_unfamiliar():
    cells = json.loads(MANIFEST.read_text())["rule_baselines"]["sealed_test"]
    return [cells[cell]["concept_rule"]["fully_correct_rate"] for cell in UNFAMILIAR]


def criteria(scored):
    """Apply the pre-registered criteria. Each is pass, fail or inconclusive."""
    release, candidate = scored["release", "v2_sealed"], scored[CANDIDATE, "v2_sealed"]
    pooled = compare(pick(release, UNFAMILIAR), pick(candidate, UNFAMILIAR))
    familiar = compare(pick(release, [FAMILIAR]), pick(candidate, [FAMILIAR]))
    results = {}

    # Round so that an exact threshold (for example +2 points) is not lost to float noise.
    def bound(comparison, metric, side):
        return round(comparison["bootstrap"]["metrics"][metric]["interval"][side], 9)

    def diff(comparison, metric):
        return round(comparison["bootstrap"]["metrics"][metric]["difference"], 9)

    # Pre-registration: fail only when the whole interval is on the wrong side of a threshold.
    # An interval that straddles a threshold is inconclusive.
    gain, p = diff(pooled, "fully_correct_rate"), pooled["mcnemar"].get("p_value")
    lower, upper = (bound(pooled, "fully_correct_rate", side) for side in (0, 1))
    if gain >= 0.10 and lower > 0 and p is not None and p < 0.05:
        results["1_unfamiliar_gain"] = "pass"
    elif upper < 0.10:
        results["1_unfamiliar_gain"] = "fail"
    else:
        results["1_unfamiliar_gain"] = "inconclusive"

    def floor(comparison, metric, limit):
        if bound(comparison, metric, 0) > limit:
            return "pass"
        return "fail" if bound(comparison, metric, 1) <= limit else "inconclusive"

    def ceiling(comparison, metric, limit):
        if bound(comparison, metric, 1) <= limit:
            return "pass"
        return "fail" if bound(comparison, metric, 0) > limit else "inconclusive"

    def worst(*outcomes):
        return "fail" if "fail" in outcomes else "inconclusive" if "inconclusive" in outcomes else "pass"

    results["2_familiar_holds"] = floor(familiar, "fully_correct_rate", -0.03)
    results["3_contradictions_hold"] = worst(floor(familiar, "contradiction_recall", -0.03),
                                             floor(pooled, "contradiction_recall", -0.03))
    results["4_false_alarms_low"] = worst(ceiling(familiar, "false_alarm_rate", 0.02),
                                          ceiling(pooled, "false_alarm_rate", 0.02))
    candidate_cells = protocol.report(candidate)
    release_cells = protocol.report(release)
    valid = {cell: rate(candidate_cells[cell], "usable") for cell in candidate_cells if cell != "all"}
    results["5_valid_output"] = "pass" if min(valid.values()) >= 0.98 else "fail"
    drops = {cell: round(rate(candidate_cells[cell], "fully_correct")
                         - rate(release_cells[cell], "fully_correct"), 9)
             for cell in WHOLE_CELLS}
    results["6_no_cell_collapse"] = "pass" if min(drops.values()) >= -0.05 else "fail"
    # Not a gate: a drop of more than 5 points on the old familiar test must be discussed.
    v1 = {name: rate(protocol.summarize(scored[name, "v1_test"]), "fully_correct")
          for name in ("release", CANDIDATE)}
    v1_change = round(v1[CANDIDATE] - v1["release"], 9)
    rule = sum(concept_rule_unfamiliar()) / len(UNFAMILIAR)
    mine = rate(protocol.summarize(pick(candidate, UNFAMILIAR)), "fully_correct")
    results["7_beats_concept_rule"] = "pass" if mine > rule else "fail"
    base = rate(protocol.summarize(pick(release, UNFAMILIAR)), "fully_correct")
    other = {}
    for seed in SEEDS[1:]:
        records = scored[run_name("v2", "ids-v2", STEPS, seed), "v2_sealed"]
        other[seed] = rate(protocol.summarize(pick(records, UNFAMILIAR)), "fully_correct")
    results["8_seeds_agree"] = "pass" if all(v > base for v in other.values()) else "inconclusive"
    results["9_hosted_parity"] = "pending: requires an approved Modal deployment"

    gating = [v for k, v in results.items() if not k.startswith("9")]
    verdict = ("promote locally; public release pending hosted parity" if all(v == "pass" for v in gating)
               else "do not promote" if "fail" in gating else "inconclusive: keep the release")
    return {"results": results, "verdict": verdict,
            "details": {"pooled_unfamiliar": pooled, "familiar": familiar,
                        "valid_output_by_cell": valid, "fully_correct_change_by_cell": drops,
                        "concept_rule_pooled_unfamiliar": rule,
                        "candidate_pooled_unfamiliar": mine, "release_pooled_unfamiliar": base,
                        "other_seed_pooled_unfamiliar": other,
                        "v1_test_fully_correct": v1, "v1_test_change": v1_change,
                        "v1_test_drop_needs_discussion": v1_change < -0.05}}


def effects(scored):
    """Format effect (ids minus copy) at fixed data, and data effect (v2 minus v1) at fixed format."""
    contrasts = {
        "format_on_v1_data": (("v1", "copy-v1"), ("v1", "ids-v2")),
        "format_on_v2_data": (("v2", "copy-v1"), ("v2", "ids-v2")),
        "data_for_copy_format": (("v1", "copy-v1"), ("v2", "copy-v1")),
        "data_for_id_format": (("v1", "ids-v2"), ("v2", "ids-v2")),
    }
    result = {}
    for label, (a, b) in contrasts.items():
        entry = {}
        for set_name, cells in (("v2_sealed", UNFAMILIAR), ("v2_sealed_familiar", (FAMILIAR,)),
                                ("v1_ood", ("all",)), ("v1_test", ("all",))):
            source = "v2_sealed" if set_name.startswith("v2_sealed") else set_name
            per_seed = {}
            for seed in SEEDS:
                left = pick(scored[run_name(*a, STEPS, seed), source], cells)
                right = pick(scored[run_name(*b, STEPS, seed), source], cells)
                per_seed[seed] = (rate(protocol.summarize(right), "fully_correct")
                                  - rate(protocol.summarize(left), "fully_correct"))
            left = pick(scored[run_name(*a, STEPS, 42), source], cells)
            right = pick(scored[run_name(*b, STEPS, 42), source], cells)
            entry[set_name] = {"seed_42": compare(left, right),
                               "fully_correct_difference_by_seed": per_seed}
        result[label] = entry
    return result


def release_reproduces_phase6():
    """Compare the release's Phase 8 replies on v1_test with the saved Phase 6 replies."""
    old = Path("outputs/phase6/sft")
    if not old.exists():
        return None
    _, new = replies("release", "v1_test")
    texts = []
    for i in range(0, 400, 8):
        texts.extend(json.loads((old / f"standard_{i}.json").read_text())["texts"])
    return {"identical": sum(a == b for a, b in zip(texts, new)), "of": len(new)}


def old_keyword_rule():
    """The keyword-and-polarity shortcut on the original splits, by fully correct notes."""
    from groundwork.data.build_v2 import keyword_rule
    from groundwork.evaluation.common_task import gold_labels
    from groundwork.contract import split_sentences

    result = {}
    for name in ("v1_test", "v1_ood"):
        rows = [json.loads(line) for line in SETS[name].read_text().splitlines()]
        correct = 0
        for row in rows:
            source, note = row["input"]["source"], row["input"]["generated_note"]
            guesses = [keyword_rule(source, s.text) for s in split_sentences(note)]
            correct += guesses == gold_labels(row)
        result[name] = {"fully_correct": correct, "of": len(rows)}
    return result


CODE = ["evaluation/phase8.py", "evaluation/phase8_generate.py", "evaluation/common_task.py",
        "evaluation/protocol.py", "evaluation/uncertainty.py", "contract.py"]


def preregistration_commit():
    log = subprocess.run(["git", "log", "-1", "--format=%H", "--", str(PREREGISTRATION)],
                         capture_output=True, text=True)
    return log.stdout.strip() or None


def main(output):
    scored, sets = score_all()
    result = {
        "preregistration": {"file": str(PREREGISTRATION), "commit": preregistration_commit(),
                            "sha256": sha256(PREREGISTRATION)},
        "data_files": {name: sha256(path) for name, path in SETS.items() if path.exists()},
        "settings": {"steps": STEPS, "seeds": SEEDS, "candidate": CANDIDATE,
                     "bootstrap_resamples": RESAMPLES, "bootstrap_seed": SEED,
                     "unfamiliar_cells": UNFAMILIAR, "familiar_cell": FAMILIAR,
                     "hardware": "Apple M3 Pro, 18 GB unified memory, MLX, batches of 8"},
        "models": {name: model_info(name) for name in MODELS if (ROOT / name / "timing.json").exists()},
        "scoring_code_sha256": {path: sha256(Path(__file__).parents[1] / path) for path in CODE},
        "release_reproduces_phase6_v1_test": release_reproduces_phase6(),
        "old_benchmark_keyword_rule": old_keyword_rule(),
        "sets": sets,
    }
    if all((name, "v2_sealed") in scored for name in MODELS):
        result["criteria"] = criteria(scored)
        result["effects"] = effects(scored)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("Saved", output, "verdict:", result.get("criteria", {}).get("verdict"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("results/phase8.json"))
    main(parser.parse_args().output)
