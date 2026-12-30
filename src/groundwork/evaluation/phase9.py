"""Score saved Phase 9 replies and apply the pre-registered release rules.

    python -m groundwork.evaluation.phase9 [--output results/phase9.json]

Reads raw replies from outputs/phase9/generations, written by phase9_generate. Every system is
scored on the same per-sentence labels with exact matching only. The rules come from
results/phase9_preregistration.md. They are written here as code, so the verdict follows from
the numbers. Rounding and the fail/inconclusive logic for straddled intervals match Phase 8.
"""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from random import Random
from fractions import Fraction
from math import ceil, comb, floor

from groundwork.evaluation import protocol, uncertainty
from groundwork.evaluation.common_task import score_set
from groundwork.evaluation import phase8_generate
from groundwork.evaluation.phase8 import shared_accuracy
from groundwork.evaluation.phase9_generate import (
    PREREGISTRATION, ROOT, SETS, model_spec, replies,
)

SEEDS = (42, 43, 44)
NEW = [f"ids-v2_v3_400_s{s}" for s in SEEDS]
MATCHED = [f"ids-v2_v2_400_s{s}" for s in SEEDS]
CANDIDATE = "ids-v2_v3_400_s42"
PHASE8_CANDIDATE = "ids-v2_v2_400_s42"
FALSE_ALARM_COMPARATOR = "copy-v1_v2_400_s42"
MODELS = ["release", *MATCHED, FALSE_ALARM_COMPARATOR, *NEW]
FAMILIAR = ("table_A_WA", "numbered_A_WA")
UNFAMILIAR = ("table_B_WB", "numbered_B_WB")
V3_CELLS = FAMILIAR + UNFAMILIAR
V2_CELLS = ("A_WA", "A_WB", "B_WA", "B_WB", "style", "mixed")
V2_WHOLE = V2_CELLS[:-1]
RESAMPLES, SEED = 10_000, 20261229
MANIFEST = Path("data/v3/manifest.json")
# Phase 8 replies reused as is, so the Phase 8 sealed set is not opened again. The data files
# are the same in both phases, and phase8_generate.replies checks every batch key against them.
V2_SEALED_SHA256 = "21ba05d8d8665bee19bcaaec71682cab7b6cd59367550c2ea90de16218df3532"
MANIFEST_SHA256 = "fdcbb35332c49a820e68c2a473449ea82041afeaa432fa8898bba45bf5395cbd"
PHASE8_REUSE = {("ids-v2_v2_400_s42", "v2_sealed"), ("release", "v1_test")}
FLAGGED = uncertainty.FLAGGED


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pick(records, cells):
    return [r for r in records if r["cell"] in cells]


def rate(summary, key):
    return summary[key]["rate"]


def shared_false_alarms(a, b, resamples=RESAMPLES, seed=SEED):
    """False-alarm rates of two systems on gold-supported sentences where both gave a label.

    Skips rows whose gold contains "mixed". The interval is a percentile bootstrap of b minus a
    that resamples whole cases (case_id, or patient_id when case_id is absent).
    """
    clusters = {}
    for left, right in uncertainty._pair(a, b):
        if "mixed" in left["gold"]:
            continue
        counts = clusters.setdefault(left.get("case_id") or left["patient_id"], [0, 0, 0])
        for gold, pa, pb in zip(left["gold"], left["predicted"], right["predicted"]):
            if gold != "supported" or "missing" in (pa, pb):
                continue
            counts[0] += pa in FLAGGED
            counts[1] += pb in FLAGGED
            counts[2] += 1
    columns = list(clusters.values())
    total = [sum(c[i] for c in columns) for i in range(3)]
    result = {"a": {"false_alarms": total[0], "supported": total[2], "rate": None},
              "b": {"false_alarms": total[1], "supported": total[2], "rate": None},
              "difference": None, "interval": None, "sentences": total[2]}
    if not total[2]:
        return result
    result["a"]["rate"], result["b"]["rate"] = total[0] / total[2], total[1] / total[2]
    result["difference"] = (total[1] - total[0]) / total[2]
    rng, everything, differences = Random(seed), range(len(columns)), []
    for _ in range(resamples):
        picked = [columns[i] for i in rng.choices(everything, k=len(columns))]
        n = sum(c[2] for c in picked)
        if n:
            differences.append((sum(c[1] for c in picked) - sum(c[0] for c in picked)) / n)
    if differences:
        differences.sort()
        last = len(differences) - 1
        result["interval"] = [differences[floor(0.025 * last)], differences[ceil(0.975 * last)]]
    return result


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
            "reload_max_logit_difference") if key in train}
        info["training"]["final_validation_loss"] = train["validation_loss"][str(train["steps"])]
    return info


def batch_seconds(name, set_name, count, root=ROOT):
    total = 0.0
    for i in range(0, count, 8):
        total += json.loads((root / name / f"{set_name}_{i}.json").read_text())["seconds"]
    return total


def score_all():
    """Score every saved reply. Returns (scored, sets, reused); reused lists Phase 8 pairs used."""
    scored, sets, reused = {}, {}, []
    for set_name in SETS:
        sets[set_name] = {}
        for name in MODELS:
            if (ROOT / name / f"{set_name}_0.json").exists():
                rows, texts = replies(name, set_name)
                seconds = batch_seconds(name, set_name, len(rows))
            elif (name, set_name) in PHASE8_REUSE and (
                    phase8_generate.ROOT / name / f"{set_name}_0.json").exists():
                rows, texts = phase8_generate.replies(name, set_name)
                seconds = batch_seconds(name, set_name, len(rows), phase8_generate.ROOT)
                reused.append([name, set_name])
            else:
                continue
            contract = model_spec(name)[1]
            records = score_set(rows, texts, contract)
            for record in records:
                record["cell"] = record["cell"] or "all"
            scored[name, set_name] = records
            sets[set_name][name] = {
                "common_task": protocol.report(records),
                "per_sentence_exact": protocol.summarize(records, "predicted_exact"),
                "batched_seconds": seconds}
    return scored, sets, reused


def concept_rule_unfamiliar():
    cells = json.loads(MANIFEST.read_text())["rule_baselines"]["sealed_test"]
    return [cells[cell]["concept_rule"]["fully_correct_rate"] for cell in UNFAMILIAR]


def criteria(scored):
    """Apply the pre-registered rules 1 to 9. Each is pass, fail or inconclusive."""
    release = scored["release", "v3_sealed"]
    candidate = scored[CANDIDATE, "v3_sealed"]
    comparator = scored[FALSE_ALARM_COMPARATOR, "v3_sealed"]
    pooled = compare(pick(release, UNFAMILIAR), pick(candidate, UNFAMILIAR))
    familiar = compare(pick(release, FAMILIAR), pick(candidate, FAMILIAR))
    results = {}

    # Round so that an exact threshold (for example +2 points) is not lost to float noise.
    def bound(comparison, metric, side):
        return round(comparison["bootstrap"]["metrics"][metric]["interval"][side], 9)

    def diff(comparison, metric):
        return round(comparison["bootstrap"]["metrics"][metric]["difference"], 9)

    # Fail only when the whole interval is on the wrong side of a threshold.
    # An interval that straddles a threshold is inconclusive.
    gain, p = diff(pooled, "fully_correct_rate"), pooled["mcnemar"].get("p_value")
    lower, upper = (bound(pooled, "fully_correct_rate", side) for side in (0, 1))
    if gain >= 0.10 and lower > 0 and p is not None and p < 0.05:
        results["1_unfamiliar_gain"] = "pass"
    elif upper < 0.10:
        results["1_unfamiliar_gain"] = "fail"
    else:
        results["1_unfamiliar_gain"] = "inconclusive"

    def floor_rule(comparison, metric, limit):
        if bound(comparison, metric, 0) > limit:
            return "pass"
        return "fail" if bound(comparison, metric, 1) <= limit else "inconclusive"

    def worst(*outcomes):
        return "fail" if "fail" in outcomes else "inconclusive" if "inconclusive" in outcomes else "pass"

    results["2_familiar_holds"] = floor_rule(familiar, "fully_correct_rate", -0.03)
    results["3_contradictions_hold"] = worst(floor_rule(familiar, "contradiction_recall", -0.03),
                                             floor_rule(pooled, "contradiction_recall", -0.03))

    def false_alarm_rule(shared):
        interval = shared["interval"]
        if interval is None:
            return "inconclusive"
        low, high = (round(v, 9) for v in interval)
        return "pass" if high <= 0.02 else "fail" if low > 0.02 else "inconclusive"

    shared = {label: shared_false_alarms(pick(comparator, cells), pick(candidate, cells),
                                         RESAMPLES, SEED)
              for label, cells in (("familiar", FAMILIAR), ("unfamiliar", UNFAMILIAR))}
    results["4_false_alarms_low"] = worst(*(false_alarm_rule(s) for s in shared.values()))

    candidate_v3 = protocol.report(candidate)
    candidate_v2 = protocol.report(scored[CANDIDATE, "v2_sealed"])
    valid = {f"v3_sealed/{cell}": rate(candidate_v3[cell], "usable") for cell in V3_CELLS}
    valid.update({f"v2_sealed/{cell}": rate(candidate_v2[cell], "usable") for cell in V2_CELLS})
    results["5_valid_output"] = "pass" if round(min(valid.values()), 9) >= 0.98 else "fail"

    release_v3 = protocol.report(release)
    phase8_v2 = protocol.report(scored[PHASE8_CANDIDATE, "v2_sealed"])
    drops = {f"v3_sealed/{cell}": round(rate(candidate_v3[cell], "fully_correct")
                                        - rate(release_v3[cell], "fully_correct"), 9)
             for cell in V3_CELLS}
    drops.update({f"v2_sealed/{cell}": round(rate(candidate_v2[cell], "fully_correct")
                                             - rate(phase8_v2[cell], "fully_correct"), 9)
                  for cell in V2_WHOLE})
    results["6_no_cell_collapse"] = "pass" if min(drops.values()) >= -0.05 else "fail"

    # Not a gate: a drop of more than 5 points on the old familiar test must be discussed.
    v1 = {name: rate(protocol.summarize(scored[name, "v1_test"]), "fully_correct")
          for name in ("release", CANDIDATE) if (name, "v1_test") in scored}
    v1_change = round(v1[CANDIDATE] - v1["release"], 9) if len(v1) == 2 else None

    rule = sum(concept_rule_unfamiliar()) / len(UNFAMILIAR)
    mine = rate(protocol.summarize(pick(candidate, UNFAMILIAR)), "fully_correct")
    results["7_beats_concept_rule"] = "pass" if mine > rule else "fail"
    base = rate(protocol.summarize(pick(release, UNFAMILIAR)), "fully_correct")
    other = {}
    for name in NEW[1:]:
        other[name] = rate(protocol.summarize(pick(scored[name, "v3_sealed"], UNFAMILIAR)),
                           "fully_correct")
    results["8_seeds_agree"] = "pass" if all(v > base for v in other.values()) else "inconclusive"
    results["9_hosted_parity"] = "pending: requires an approved Modal deployment"

    gating = [v for k, v in results.items() if not k.startswith("9")]
    verdict = ("promote locally; public release pending hosted parity" if all(v == "pass" for v in gating)
               else "do not promote" if "fail" in gating else "inconclusive: keep the release")
    return {"results": results, "verdict": verdict,
            "details": {"pooled_unfamiliar": pooled, "familiar": familiar,
                        "shared_false_alarms": shared,
                        "all_attempts_false_alarm_rate": {
                            label: {name: protocol.summarize(pick(records, cells))["false_alarms"]["rate"]
                                    for name, records in (("release", release),
                                                          ("comparator", comparator),
                                                          ("candidate", candidate))}
                            for label, cells in (("familiar", FAMILIAR), ("unfamiliar", UNFAMILIAR))},
                        "valid_output_by_cell": valid, "fully_correct_change_by_cell": drops,
                        "concept_rule_pooled_unfamiliar": rule,
                        "candidate_pooled_unfamiliar": mine, "release_pooled_unfamiliar": base,
                        "other_seed_pooled_unfamiliar": other,
                        "v1_test_fully_correct": v1, "v1_test_change": v1_change,
                        "v1_test_drop_needs_discussion":
                            None if v1_change is None else v1_change < -0.05}}


STYLES = {"table": ("table_A_WA", "table_B_WB"), "numbered": ("numbered_A_WA", "numbered_B_WB")}


def usable_comparison(a, b, resamples=RESAMPLES, seed=SEED):
    """Usable-reply comparison of b against a, paired by note. Differences are b minus a.

    Gives counts of notes usable in both, only a, only b and neither, an exact two-sided McNemar
    test on the discordant pairs (same formula as uncertainty.mcnemar), and a percentile
    bootstrap of the usable-rate difference that resamples whole cases.
    """
    clusters, counts = {}, {"both": 0, "only_a": 0, "only_b": 0, "neither": 0}
    for left, right in uncertainty._pair(a, b):
        x, y = bool(left["usable"]), bool(right["usable"])
        counts["both" if x and y else "only_a" if x else "only_b" if y else "neither"] += 1
        entry = clusters.setdefault(left.get("case_id") or left["patient_id"], [0, 0, 0])
        entry[0] += x
        entry[1] += y
        entry[2] += 1
    n = counts["only_a"] + counts["only_b"]
    tail = sum(Fraction(comb(n, k), 2 ** n) for k in range(min(counts["only_a"], counts["only_b"]) + 1)) if n else 1
    total = sum(c[2] for c in clusters.values())
    result = {"paired": counts,
              "mcnemar": {"test": "usable vs unusable, exact two-sided", "discordant": n,
                          "p_value": float(min(Fraction(1), 2 * tail))},
              "a_rate": None, "b_rate": None, "difference": None, "interval": None,
              "clusters": len(clusters), "resamples": resamples, "seed": seed}
    if not total:
        return result
    columns = list(clusters.values())
    ua, ub = sum(c[0] for c in columns), sum(c[1] for c in columns)
    result.update(a_rate=ua / total, b_rate=ub / total, difference=(ub - ua) / total)
    rng, everything, values = Random(seed), range(len(columns)), []
    for _ in range(resamples):
        picked = [columns[i] for i in rng.choices(everything, k=len(columns))]
        m = sum(c[2] for c in picked)
        if m:
            values.append((sum(c[1] for c in picked) - sum(c[0] for c in picked)) / m)
    if values:
        values.sort()
        last = len(values) - 1
        result["interval"] = [values[floor(0.025 * last)], values[ceil(0.975 * last)]]
    return result


def seed_range(by_seed):
    values = [v for v in by_seed.values() if v is not None]
    return {"min": min(values), "max": max(values)} if values else {"min": None, "max": None}


def style_effect(scored):
    """Matched Phase 8 model against the mixed-style model, same seed, on the v3 sets.

    Both measures (fully correct notes and usable replies) get, for seed 42, a bootstrap
    interval and a McNemar test, and for every seed the difference with the range across seeds.
    """
    groups = {"v3_sealed": {"all_cells": V3_CELLS, "table": STYLES["table"],
                            "numbered": STYLES["numbered"], "pool_A": FAMILIAR, "pool_B": UNFAMILIAR},
              "v3_dev_style": {"all_cells": None}}
    result = {}
    for set_name, cuts in groups.items():
        result[set_name] = {}
        for label, cells in cuts.items():
            per_seed = {"fully_correct": {}, "usable": {}}
            for seed, old, new in zip(SEEDS, MATCHED, NEW):
                left, right = scored[old, set_name], scored[new, set_name]
                if cells is not None:
                    left, right = pick(left, cells), pick(right, cells)
                a, b = protocol.summarize(left), protocol.summarize(right)
                for key in per_seed:
                    x, y = rate(a, key), rate(b, key)
                    per_seed[key][seed] = None if x is None or y is None else y - x
                if seed == 42:
                    seed_42 = compare(left, right)
                    seed_42_usable = usable_comparison(left, right)
            result[set_name][label] = {
                "fully_correct_difference_by_seed": per_seed["fully_correct"],
                "fully_correct_range_across_seeds": seed_range(per_seed["fully_correct"]),
                "usable_difference_by_seed": per_seed["usable"],
                "usable_range_across_seeds": seed_range(per_seed["usable"]),
                # Bootstrap and McNemar here are on full correctness of notes, not usable replies.
                "seed_42_fully_correct": seed_42,
                # Bootstrap and McNemar here are on usable replies.
                "seed_42_usable": seed_42_usable}
    return result


CODE = ["evaluation/phase9.py", "evaluation/phase9_generate.py", "evaluation/common_task.py",
        "evaluation/protocol.py", "evaluation/uncertainty.py", "contract.py"]


def preregistration_commit():
    log = subprocess.run(["git", "log", "-1", "--format=%H", "--", str(PREREGISTRATION)],
                         capture_output=True, text=True)
    return log.stdout.strip() or None


def check_data(result):
    """Compare data and manifest hashes with the manifest's file table and the pre-registered values."""
    mismatches = {}
    if not MANIFEST.is_file():
        return {"matches": False, "mismatches": {str(MANIFEST): {"expected": MANIFEST_SHA256,
                                                                  "actual": None}}}
    manifest = json.loads(MANIFEST.read_text())
    for name, expected in manifest["files"].items():
        path = MANIFEST.parent / name
        actual = sha256(path) if path.is_file() else None
        if actual != expected:
            mismatches[str(path)] = {"expected": expected, "actual": actual}
    v2 = SETS["v2_sealed"]
    actual = sha256(v2) if v2.is_file() else None
    if actual != V2_SEALED_SHA256:
        mismatches[str(v2)] = {"expected": V2_SEALED_SHA256, "actual": actual}
    if result["manifest_sha256"] != MANIFEST_SHA256:
        mismatches[str(MANIFEST)] = {"expected": MANIFEST_SHA256, "actual": result["manifest_sha256"]}
    return {"matches": not mismatches, "mismatches": mismatches}


def main(output=Path("results/phase9.json")):
    scored, sets, reused = score_all()
    result = {
        "preregistration": {"file": str(PREREGISTRATION), "commit": preregistration_commit(),
                            "sha256": sha256(PREREGISTRATION) if PREREGISTRATION.is_file() else None},
        "manifest_sha256": sha256(MANIFEST) if MANIFEST.is_file() else None,
        "data_files": {name: sha256(path) for name, path in SETS.items() if path.exists()},
        "settings": {"steps": 400, "seeds": SEEDS, "candidate": CANDIDATE,
                     "phase8_candidate": PHASE8_CANDIDATE,
                     "false_alarm_comparator": FALSE_ALARM_COMPARATOR,
                     "bootstrap_resamples": RESAMPLES, "bootstrap_seed": SEED,
                     "familiar_cells": FAMILIAR, "unfamiliar_cells": UNFAMILIAR,
                     "hardware": "Apple M3 Pro, 18 GB unified memory, MLX, batches of 8"},
        "models": {name: model_info(name) for name in MODELS if (ROOT / name / "timing.json").exists()},
        "scoring_code_sha256": {path: sha256(Path(__file__).parents[1] / path) for path in CODE},
        "phase8_replies_reused": reused,
        "sets": sets,
    }
    needed = ([(m, "v3_sealed") for m in ("release", FALSE_ALARM_COMPARATOR, *NEW)]
              + [(CANDIDATE, "v2_sealed"), (PHASE8_CANDIDATE, "v2_sealed")])
    missing = [key for key in needed if key not in scored]
    if not missing:
        result["criteria"] = criteria(scored)
    style_needed = [(m, s) for m in MATCHED + NEW for s in ("v3_sealed", "v3_dev_style")]
    style_missing = [key for key in style_needed if key not in scored]
    if not style_missing:
        result["style_effect"] = style_effect(scored)
    result["data_matches_preregistration"] = check_data(result)
    if not result["data_matches_preregistration"]["matches"]:
        message = "do not promote: the data does not match the pre-registration"
        if "criteria" in result:
            result["criteria"]["verdict_from_rules"] = result["criteria"]["verdict"]
            result["criteria"]["verdict"] = message
        result["verdict"] = message
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("Saved", output, "verdict:", result.get("verdict") or result.get("criteria", {}).get("verdict"))
    if missing:
        print("criteria not computed; missing (model, set):", missing)
    if style_missing:
        print("style_effect not computed; missing (model, set):", style_missing)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("results/phase9.json"))
    main(parser.parse_args().output)
