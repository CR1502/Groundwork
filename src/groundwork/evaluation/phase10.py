"""Score saved Phase 10 replies and apply the pre-registered release rules.

    python -m groundwork.evaluation.phase10 [--output results/phase10.json]

Reads raw replies from outputs/phase10/generations, written by phase10_generate. Rules 1 to 9
are the Phase 9 rules on the v4 sealed set; rule 10 (stable seeds) is new. They are written as
code, so the verdict follows from the numbers. Helpers come from phase9 and are not changed.
"""

import argparse
import json
from fractions import Fraction
from pathlib import Path

from groundwork.contract import IDS_V2
from groundwork.evaluation import phase8_generate, protocol, uncertainty
from groundwork.evaluation import phase9
from groundwork.evaluation.common_task import score_set
from groundwork.evaluation.phase9 import (
    batch_seconds, pick, rate, seed_range, sha256, shared_false_alarms, usable_comparison,
)
from groundwork.evaluation.phase10_generate import (
    ADAPTER_ROOTS, MANIFEST, MANIFEST_SHA256, PREREGISTRATION, ROOT, SETS, directory_name,
    model_spec, replies,
)
from groundwork.contract import IDS_V3

SEEDS = (42, 43, 44, 45, 46)
NEW = [f"ids-v3_v4_1200_s{s}" for s in SEEDS]
CANDIDATE = NEW[0]
PHASE9_CANDIDATE = "ids-v2_v3_400_s42"
NORMALISED = "ids-v2_v3_400_s42@ids-v3"
PHASE8_CANDIDATE = "ids-v2_v2_400_s42"
FALSE_ALARM_COMPARATOR = "copy-v1_v2_400_s42"
MODELS = ["release", PHASE8_CANDIDATE, FALSE_ALARM_COMPARATOR, PHASE9_CANDIDATE, NORMALISED, *NEW]
FAMILIAR = ("paren_list_A_WA", "problem_list_A_WA", "shorthand_A_WA")
UNFAMILIAR = ("paren_list_B_WB", "problem_list_B_WB", "shorthand_B_WB")
V4_CELLS = ("paren_list_A_WA", "paren_list_B_WB", "problem_list_A_WA", "problem_list_B_WB",
            "shorthand_A_WA", "shorthand_B_WB")
V2_CELLS = phase9.V2_CELLS
V2_WHOLE = phase9.V2_WHOLE
STYLES = {"paren_list": ("paren_list_A_WA", "paren_list_B_WB"),
          "problem_list": ("problem_list_A_WA", "problem_list_B_WB"),
          "shorthand": ("shorthand_A_WA", "shorthand_B_WB")}
RESAMPLES, SEED = 10_000, 20261229
SEED_SPREAD, RECALL_SPREAD = 0.15, 0.15
V3_MANIFEST = Path("data/v3/manifest.json")
ADAPTERS = ADAPTER_ROOTS[0]
V4_TRAIN_SHA256 = "8d2b7564ccedea521deaabaab3f204302da930c33ef01d50b461b6249fde0904"
V2_SEALED_SHA256 = phase9.V2_SEALED_SHA256
V3_MANIFEST_SHA256 = phase9.MANIFEST_SHA256
V1_TEST_SHA256 = "3a41f0fd31703ce2e3f234fb623e2577dd4f01ac1eca75a9ca526221c45978ea"
V1_OOD_SHA256 = "155a66136bb6a709184fd03eafeb7ac1525d7cbecb4eaea68dd8f0dcab093fe4"
PHASE9_RESULTS = Path("results/phase9.json")
PHASE9_RESULTS_SHA256 = "58e8243b9166eb521fd0de60028ecd52e1f68d7b16f5b86a8a35e89dcd8e94bf"
PHASE9_SEEDS = [f"ids-v2_v3_400_s{s}" for s in (42, 43, 44)]
# Phase 8 replies reused as is, so the Phase 8 sealed set is not opened again.
PHASE8_REUSE = {("ids-v2_v2_400_s42", "v2_sealed"), ("release", "v1_test")}


def scoring_contract(contract):
    """common_task scores ids-v3 replies exactly like ids-v2: the reply format is unchanged."""
    return IDS_V2 if contract == IDS_V3 else contract


def compare(a, b):
    result = uncertainty.compare(a, b, RESAMPLES, SEED)
    result["shared_sentences"] = phase9.shared_accuracy(a, b)
    return result


def model_info(name):
    adapter, contract = model_spec(name)
    timing = json.loads((ROOT / directory_name(name) / "timing.json").read_text())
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
            "reload_max_logit_difference", "selected_step", "checkpoint_validation_loss")
            if key in train}
        losses = train.get("validation_loss", {})
        if str(train.get("steps")) in losses:
            info["training"]["final_validation_loss"] = losses[str(train["steps"])]
    return info


def score_all():
    """Score every saved reply. Returns (scored, sets, reused); reused lists Phase 8 pairs used."""
    scored, sets, reused = {}, {}, []
    for set_name in SETS:
        sets[set_name] = {}
        for name in MODELS:
            directory = directory_name(name)
            if (ROOT / directory / f"{set_name}_0.json").exists():
                rows, texts = replies(name, set_name)
                seconds = batch_seconds(directory, set_name, len(rows), ROOT)
            elif (name, set_name) in PHASE8_REUSE and (
                    phase8_generate.ROOT / name / f"{set_name}_0.json").exists():
                rows, texts = phase8_generate.replies(name, set_name)
                seconds = batch_seconds(name, set_name, len(rows), phase8_generate.ROOT)
                reused.append([name, set_name])
            else:
                continue
            records = score_set(rows, texts, scoring_contract(model_spec(name)[1]))
            for record in records:
                # Not "all": that name is the whole-set summary in protocol.report.
                record["cell"] = record["cell"] or "no_cell"
            scored[name, set_name] = records
            sets[set_name][name] = {
                "common_task": protocol.report(records),
                "per_sentence_exact": protocol.summarize(records, "predicted_exact"),
                "batched_seconds": seconds}
    return scored, sets, reused


def concept_rule_counts():
    """(fully correct notes, scored notes) of the concept rule, summed over the unfamiliar cells."""
    cells = json.loads(MANIFEST.read_text())["rule_baselines"]["sealed_test"]
    return (sum(cells[c]["concept_rule"]["fully_correct_notes"] for c in UNFAMILIAR),
            sum(cells[c]["scored_notes"] for c in UNFAMILIAR))


def unfamiliar_values(records):
    """Pooled-unfamiliar (fully correct rate, contradiction recall) point estimates."""
    summary = protocol.summarize(pick(records, UNFAMILIAR))
    return rate(summary, "fully_correct"), rate(summary, "contradiction_recall")


def criteria(scored):
    """Apply the pre-registered rules 1 to 10. Each is pass, fail or inconclusive."""
    release = scored["release", "v4_sealed"]
    candidate = scored[CANDIDATE, "v4_sealed"]
    comparator = scored[FALSE_ALARM_COMPARATOR, "v4_sealed"]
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

    candidate_v4 = protocol.report(candidate)
    candidate_v2 = protocol.report(scored[CANDIDATE, "v2_sealed"])
    valid = {f"v4_sealed/{cell}": rate(candidate_v4[cell], "usable") for cell in V4_CELLS}
    valid.update({f"v2_sealed/{cell}": rate(candidate_v2[cell], "usable") for cell in V2_CELLS})
    results["5_valid_output"] = "pass" if round(min(valid.values()), 9) >= 0.98 else "fail"

    release_v4 = protocol.report(release)
    phase8_v2 = protocol.report(scored[PHASE8_CANDIDATE, "v2_sealed"])
    drops = {f"v4_sealed/{cell}": round(rate(candidate_v4[cell], "fully_correct")
                                        - rate(release_v4[cell], "fully_correct"), 9)
             for cell in V4_CELLS}
    drops.update({f"v2_sealed/{cell}": round(rate(candidate_v2[cell], "fully_correct")
                                             - rate(phase8_v2[cell], "fully_correct"), 9)
                  for cell in V2_WHOLE})
    results["6_no_cell_collapse"] = "pass" if min(drops.values()) >= -0.05 else "fail"

    # Not a gate: a drop of more than 5 points on the old familiar test must be discussed.
    v1 = {name: rate(protocol.summarize(scored[name, "v1_test"]), "fully_correct")
          for name in ("release", CANDIDATE) if (name, "v1_test") in scored}
    v1_change = round(v1[CANDIDATE] - v1["release"], 9) if len(v1) == 2 else None

    # Exact comparison from counts: "above" means a tie fails.
    rule_count, rule_total = concept_rule_counts()
    rule = rule_count / rule_total
    mine_summary = protocol.summarize(pick(candidate, UNFAMILIAR))["fully_correct"]
    mine = mine_summary["rate"]
    results["7_beats_concept_rule"] = ("pass" if Fraction(mine_summary["count"], mine_summary["of"])
                                       > Fraction(rule_count, rule_total) else "fail")
    base = rate(protocol.summarize(pick(release, UNFAMILIAR)), "fully_correct")
    other = {name: rate(protocol.summarize(pick(scored[name, "v4_sealed"], UNFAMILIAR)),
                        "fully_correct") for name in NEW[1:]}
    results["8_seeds_agree"] = "pass" if all(v > base for v in other.values()) else "inconclusive"
    results["9_hosted_parity"] = "pending: requires an approved Modal deployment"

    # Rule 10 (stricter): five seeds stay close to each other and to the candidate.
    values = {name: unfamiliar_values(scored[name, "v4_sealed"]) for name in NEW}
    rates = [v[0] for v in values.values()]
    spread = round(max(rates) - min(rates), 9)
    recall = values[CANDIDATE][1]
    recall_gaps = {name: None if v[1] is None or recall is None else round(abs(v[1] - recall), 9)
                   for name, v in values.items()}
    stable = spread <= SEED_SPREAD and all(g is not None and g <= RECALL_SPREAD
                                           for g in recall_gaps.values())
    results["10_seeds_stable"] = "pass" if stable else "fail"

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
                        "seed_stability": {
                            "pooled_unfamiliar_fully_correct": {n: v[0] for n, v in values.items()},
                            "pooled_unfamiliar_contradiction_recall": {n: v[1] for n, v in values.items()},
                            "fully_correct_spread": spread, "max_spread": SEED_SPREAD,
                            "recall_gap_to_candidate": recall_gaps, "max_recall_gap": RECALL_SPREAD},
                        "v1_test_fully_correct": v1, "v1_test_change": v1_change,
                        "v1_test_drop_needs_discussion":
                            None if v1_change is None else v1_change < -0.05}}


def normaliser_effect(scored):
    """Question 2, a measured effect: the Phase 9 candidate with its own prompt (a) against the
    same adapter with the ids-v3 prompt (b), on v4_sealed. Differences are b minus a."""
    left_all, right_all = scored[PHASE9_CANDIDATE, "v4_sealed"], scored[NORMALISED, "v4_sealed"]
    cuts = {"all_cells": V4_CELLS, "pool_A": FAMILIAR, "pool_B": UNFAMILIAR, **STYLES}
    result = {}
    for label, cells in cuts.items():
        left, right = pick(left_all, cells), pick(right_all, cells)
        result[label] = {"fully_correct": compare(left, right),
                         "usable": usable_comparison(left, right, RESAMPLES, SEED)}
    return result


def phase9_reference():
    """Phase 9's three-seed values from the committed results/phase9.json, hash-checked first.

    The pooled-unfamiliar value is Phase 9's own sealed set (v3_sealed table_B_WB and
    numbered_B_WB, counts summed), NOT v4_sealed: seeds 43 and 44 are not run on v4_sealed.
    """
    if sha256(PHASE9_RESULTS) != PHASE9_RESULTS_SHA256:
        raise ValueError(f"{PHASE9_RESULTS} does not match the pinned hash")
    sets = json.loads(PHASE9_RESULTS.read_text())["sets"]

    def fully_correct(set_name, name, cells):
        counts = [sets[set_name][name]["common_task"][c]["fully_correct"] for c in cells]
        return sum(c["count"] for c in counts) / sum(c["of"] for c in counts)

    measures = {
        "v1_test_fully_correct": ("v1_test", ("all",)),
        "v3_dev_fully_correct": ("v3_dev", ("all",)),
        "phase9_own_v3_sealed_pooled_unfamiliar_fully_correct_NOT_v4_sealed":
            ("v3_sealed", phase9.UNFAMILIAR)}
    result = {}
    for label, (set_name, cells) in measures.items():
        by_seed = {name: fully_correct(set_name, name, cells) for name in PHASE9_SEEDS}
        result[label] = {"by_seed": by_seed, "range": seed_range(by_seed)}
    return result


def seed_stability(scored, reference=None):
    """Questions 3 and 4, measured: per-seed values and ranges. A missing run gives None.

    Question 3 also carries Phase 9's three-seed values beside the Phase 10 ones.
    """
    def values(set_name, measure, cells=None):
        out = {}
        for name in NEW:
            records = scored.get((name, set_name))
            if records is not None and cells is not None:
                records = pick(records, cells)
            out[name] = None if records is None else rate(protocol.summarize(records), measure)
        return out

    q3 = {"v4_sealed_pooled_unfamiliar_fully_correct": values("v4_sealed", "fully_correct", UNFAMILIAR),
          "v1_test_fully_correct": values("v1_test", "fully_correct"),
          "v3_dev_fully_correct": values("v3_dev", "fully_correct")}
    q4 = {"v1_test_fully_correct": q3["v1_test_fully_correct"],
          "v1_test_contradiction_recall": values("v1_test", "contradiction_recall")}
    question_3 = {key: {"by_seed": v, "range": seed_range(v)} for key, v in q3.items()}
    if reference is not None:
        question_3["phase9_three_seeds"] = reference
    return {"question_3": question_3,
            "question_4": {key: {"by_seed": v, "range": seed_range(v)} for key, v in q4.items()}}


CODE = ["evaluation/phase10.py", "evaluation/phase10_generate.py", "evaluation/phase9.py",
        "evaluation/phase8_generate.py", "evaluation/phase8.py", "evaluation/common_task.py",
        "evaluation/protocol.py", "evaluation/uncertainty.py", "contract.py"]


def preregistration_commit():
    import subprocess
    log = subprocess.run(["git", "log", "-1", "--format=%H", "--", str(PREREGISTRATION)],
                         capture_output=True, text=True)
    return log.stdout.strip() or None


def check_data(result):
    """Compare data hashes with the v4 and v3 manifest file tables, the pinned values and the
    training-file hash each Phase 10 run recorded."""
    mismatches = {}

    def expect(path, expected):
        actual = sha256(path) if Path(path).is_file() else None
        if actual != expected:
            mismatches[str(path)] = {"expected": expected, "actual": actual}

    if not MANIFEST.is_file():
        return {"matches": False, "mismatches": {str(MANIFEST): {"expected": MANIFEST_SHA256,
                                                                  "actual": None}}}
    for manifest in (MANIFEST, V3_MANIFEST):
        if manifest.is_file():
            for name, expected in json.loads(manifest.read_text())["files"].items():
                expect(manifest.parent / name, expected)
        else:
            mismatches[str(manifest)] = {"expected": "present", "actual": None}
    expect(V3_MANIFEST, V3_MANIFEST_SHA256)
    expect(SETS["v2_sealed"], V2_SEALED_SHA256)
    expect(SETS["v1_test"], V1_TEST_SHA256)
    expect(SETS["v1_ood"], V1_OOD_SHA256)
    # Each Phase 10 run must have trained on the pre-registered train.jsonl.
    for name in NEW:
        report = ADAPTERS / name / "train_report.json"
        if report.is_file():
            actual = json.loads(report.read_text()).get("train_file_sha256")
            if actual != V4_TRAIN_SHA256:
                mismatches[str(report)] = {"expected": V4_TRAIN_SHA256, "actual": actual}
    if result["manifest_sha256"] != MANIFEST_SHA256:
        mismatches[str(MANIFEST)] = {"expected": MANIFEST_SHA256, "actual": result["manifest_sha256"]}
    return {"matches": not mismatches, "mismatches": mismatches}


def main(output=Path("results/phase10.json")):
    scored, sets, reused = score_all()
    result = {
        "preregistration": {"file": str(PREREGISTRATION), "commit": preregistration_commit(),
                            "sha256": sha256(PREREGISTRATION) if PREREGISTRATION.is_file() else None},
        "manifest_sha256": sha256(MANIFEST) if MANIFEST.is_file() else None,
        "data_files": {name: sha256(path) for name, path in SETS.items() if path.exists()},
        "settings": {"steps": 1200, "seeds": SEEDS, "candidate": CANDIDATE,
                     "phase9_candidate": PHASE9_CANDIDATE, "normalised": NORMALISED,
                     "phase8_candidate": PHASE8_CANDIDATE,
                     "false_alarm_comparator": FALSE_ALARM_COMPARATOR,
                     "bootstrap_resamples": RESAMPLES, "bootstrap_seed": SEED,
                     "familiar_cells": FAMILIAR, "unfamiliar_cells": UNFAMILIAR,
                     "seed_spread_limit": SEED_SPREAD, "recall_gap_limit": RECALL_SPREAD,
                     "hardware": "Apple M3 Pro, 18 GB unified memory, MLX, batches of 8"},
        "models": {name: model_info(name) for name in MODELS
                   if (ROOT / directory_name(name) / "timing.json").exists()},
        "scoring_code_sha256": {path: sha256(Path(__file__).parents[1] / path) for path in CODE},
        "phase8_replies_reused": reused,
        "sets": sets,
    }
    # Exactly what criteria() reads. Rules 8 and 10 need all five seeds on v4_sealed.
    needed = ([(m, "v4_sealed") for m in ("release", FALSE_ALARM_COMPARATOR, *NEW)]
              + [(CANDIDATE, "v2_sealed"), (PHASE8_CANDIDATE, "v2_sealed")])
    missing = [key for key in needed if key not in scored]
    if not missing:
        result["criteria"] = criteria(scored)
    # Exactly what normaliser_effect() reads.
    normaliser_needed = [(PHASE9_CANDIDATE, "v4_sealed"), (NORMALISED, "v4_sealed")]
    normaliser_missing = [key for key in normaliser_needed if key not in scored]
    if not normaliser_missing:
        result["question_2_normaliser"] = normaliser_effect(scored)
    # seed_stability() reads whatever exists and reports None for the rest.
    result["questions_3_and_4"] = seed_stability(scored, phase9_reference())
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
    if normaliser_missing:
        print("question 2 not computed; missing (model, set):", normaliser_missing)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("results/phase10.json"))
    main(parser.parse_args().output)
