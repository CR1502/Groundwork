"""Score saved Phase 11 replies and apply the pre-registered release rules.

    python -m groundwork.evaluation.phase11 [--output results/phase11.json]

Reads raw replies from outputs/phase11/generations, written by phase11_generate. Rules 1 to 10
are Phase 10's, applied to v5_sealed. The candidate is not named in advance: the whole
checkpoint and candidate selection is repeated here from the saved replies, and it must equal
outputs/phase11/selection.json and the adapter files on disk, or the verdict is "do not
promote". ids-v4 replies are translated to the equivalent ids-v2 reply (an invalid one becomes
"", which always fails) and scored by common_task as ids-v2; ids-v3 replies are scored as ids-v2.
Helpers come from phase10, phase9 and phase8_generate and are not changed.
"""

import argparse
import json
import subprocess
from fractions import Fraction
from pathlib import Path

from groundwork.contract import IDS_V2, IDS_V3, ReplyError, split_sentences
from groundwork.contract_v4 import IDS_V4, parse_sids, to_ids_v2_reply
from groundwork.evaluation import phase8_generate, phase9, phase10, phase11_select, protocol
from groundwork.evaluation.common_task import score_set
from groundwork.evaluation.phase9 import (
    batch_seconds, pick, rate, seed_range, sha256, shared_false_alarms, usable_comparison,
)
from groundwork.evaluation.phase10 import compare
from groundwork.evaluation.phase11_generate import (
    ADAPTER_FILES, ADAPTER_ROOTS, MANIFEST, MANIFEST_SHA256, PREREGISTRATION, ROOT, SELECTION_FILE,
    SELECTION_SET, SETS, checkpoint_name, model_spec, preregistered, read_selection, replies,
)

SEEDS = phase11_select.SEEDS
CHECKPOINTS = phase11_select.CHECKPOINTS
NEW = [f"ids-v4_v4_1200_s{s}" for s in SEEDS]
PHASE10_CANDIDATE = "ids-v3_v4_1200_s42"
PHASE8_CANDIDATE = "ids-v2_v2_400_s42"
FALSE_ALARM_COMPARATOR = "copy-v1_v2_400_s42"
MODELS = ["release", PHASE8_CANDIDATE, FALSE_ALARM_COMPARATOR, PHASE10_CANDIDATE, *NEW]
FAMILIAR = ("bracket_list_A_WA", "inline_list_A_WA", "coded_list_A_WA")
UNFAMILIAR = ("bracket_list_D_WD", "inline_list_D_WD", "coded_list_D_WD")
V5_CELLS = ("bracket_list_A_WA", "bracket_list_D_WD", "inline_list_A_WA", "inline_list_D_WD",
            "coded_list_A_WA", "coded_list_D_WD")
STYLES = {"bracket_list": ("bracket_list_A_WA", "bracket_list_D_WD"),
          "inline_list": ("inline_list_A_WA", "inline_list_D_WD"),
          "coded_list": ("coded_list_A_WA", "coded_list_D_WD")}
V2_CELLS = phase9.V2_CELLS
V2_WHOLE = phase9.V2_WHOLE
# The same values as phase10's, whose compare() reads its own copy.
RESAMPLES, SEED = 10_000, 20261229
SEED_SPREAD, RECALL_SPREAD = 0.15, 0.15
ADAPTERS = ADAPTER_ROOTS[0]
V4_MANIFEST = Path("data/v4/manifest.json")
V3_MANIFEST = Path("data/v3/manifest.json")
V4_MANIFEST_SHA256 = phase10.MANIFEST_SHA256
V3_MANIFEST_SHA256 = phase10.V3_MANIFEST_SHA256
V4_TRAIN_SHA256 = phase10.V4_TRAIN_SHA256
V2_SEALED_SHA256 = phase10.V2_SEALED_SHA256
V1_TEST_SHA256 = phase10.V1_TEST_SHA256
V1_OOD_SHA256 = phase10.V1_OOD_SHA256
PHASE10_RESULTS = Path("results/phase10.json")
PHASE10_RESULTS_SHA256 = "50cd86e1374d19ffc19fe19f62c2715466ecc27aaff4fdc3c9931e5caaff794f"
# Phase 8 replies reused as is, so the Phase 8 sealed set is not opened again.
PHASE8_REUSE = phase10.PHASE8_REUSE


def all_names():
    """Every model that may have replies: the fixed list, then every checkpoint of every seed."""
    return MODELS + [checkpoint_name(seed, step) for seed in SEEDS for step in CHECKPOINTS]


def scoring_contract(contract):
    """ids-v3 replies, and ids-v4 replies once translated, are scored exactly like ids-v2."""
    return IDS_V2 if contract in (IDS_V3, IDS_V4) else contract


def score(rows, texts, contract):
    """common_task records for one model's replies.

    An ids-v4 reply is first translated to the equivalent ids-v2 reply, or "" when invalid, so
    every count comes from the translation. For reporting only, the record then keeps the
    contract, whether the raw reply was JSON, and the ids-v4 parser's own error.
    """
    if contract != IDS_V4:
        return score_set(rows, texts, scoring_contract(contract))
    if len(rows) != len(texts):
        raise ValueError("Expected one reply per row.")
    counts = [len(split_sentences(row["input"]["generated_note"])) for row in rows]
    records = score_set(rows, [to_ids_v2_reply(t, n) for t, n in zip(texts, counts)], IDS_V2)
    for record, text, n in zip(records, texts, counts):
        record["contract"] = IDS_V4
        try:
            json.loads(text)
            record["valid_json"] = True
        except ValueError:
            record["valid_json"] = False
        if not record["usable"]:
            try:
                parse_sids(text, n)
            except ReplyError as error:
                record["error"] = str(error)
    return records


def model_info(name):
    adapter, contract = model_spec(name)
    timing = json.loads((ROOT / name / "timing.json").read_text())
    info = {"contract": contract, "adapter": str(adapter),
            "adapter_sha256": sha256(adapter / "adapters.safetensors"),
            "serial_mean_seconds": timing["mean_seconds"],
            "serial_median_seconds": timing["median_seconds"],
            "serial_peak_bytes": timing["serial_peak_bytes"],
            "parameter_bytes": timing["parameter_bytes"]}
    run = adapter.parent.parent if adapter.parent.name == "checkpoints" else adapter
    report = run / "train_report.json"
    if report.exists():
        train = json.loads(report.read_text())
        info["training"] = {key: train[key] for key in (
            "data", "steps", "seed", "rows", "train_file_sha256", "answer_tokens_trained",
            "training_seconds", "mlx_peak_bytes_before_reload", "adapter_bytes",
            "reload_max_logit_difference", "selected_step", "validation_loss_step",
            "checkpoint_validation_loss") if key in train}
    return info


def score_all():
    """Score every saved reply. Returns (scored, sets, reused); reused lists Phase 8 pairs used."""
    scored, sets, reused = {}, {}, []
    for set_name in (*SETS, SELECTION_SET):
        sets[set_name] = {}
        for name in all_names():
            if (ROOT / name / f"{set_name}_0.json").exists():
                rows, texts = replies(name, set_name)
                seconds = batch_seconds(name, set_name, len(rows), ROOT)
            elif (name, set_name) in PHASE8_REUSE and (
                    phase8_generate.ROOT / name / f"{set_name}_0.json").exists():
                rows, texts = phase8_generate.replies(name, set_name)
                seconds = batch_seconds(name, set_name, len(rows), phase8_generate.ROOT)
                reused.append([name, set_name])
            else:
                continue
            records = score(rows, texts, model_spec(name)[1])
            for record in records:
                # Not "all": that name is the whole-set summary in protocol.report.
                record["cell"] = record["cell"] or "no_cell"
            scored[name, set_name] = records
            sets[set_name][name] = {
                "common_task": protocol.report(records),
                "per_sentence_exact": protocol.summarize(records, "predicted_exact"),
                "batched_seconds": seconds}
    return scored, sets, reused


def _file_hash(path):
    return sha256(path) if Path(path).is_file() else None


def _generated_from(name):
    """The model files a generation run hashed (timing.json "files"), or None if not run."""
    timing = ROOT / name / "timing.json"
    return json.loads(timing.read_text()).get("files", {}) if timing.is_file() else None


def check_selection():
    """Repeat the whole selection from the saved replies; compare it with selection.json and disk.

    Every checkpoint's selection-set replies are counted by phase11_select.score, each seed's
    checkpoint is chosen by choose_checkpoint and the candidate by choose_candidate. The result
    must equal selection.json in every checkpoint's counts, each seed's chosen step, score,
    validation-loss step (which must also equal the run's train_report.json) and adapter hashes,
    and the candidate. Each top-level adapter file must equal its chosen checkpoint's file.

    Provenance is checked too: every checkpoint file must match the hash its run recorded in
    train_report.json ("checkpoint_sha256"), and every generation run of a checkpoint or a
    selected run must have hashed exactly those files (or, for a selected run, the files
    selection.json records) in its timing.json.

    The candidate is returned only when everything matches; "derived" is None when a
    checkpoint's replies are missing.
    """
    result = {"matches": False, "missing": [], "mismatches": {}, "derived": None, "candidate": None}
    counts, size = {}, None
    for seed in SEEDS:
        for step in CHECKPOINTS:
            name = checkpoint_name(seed, step)
            try:
                rows, texts = replies(name, SELECTION_SET)
            except FileNotFoundError:
                result["missing"].append([name, SELECTION_SET])
                continue
            counts[seed, step] = phase11_select.score(rows, texts)
            size = len(rows)
    if result["missing"]:
        return result
    chosen = {seed: phase11_select.choose_checkpoint({step: counts[seed, step] for step in CHECKPOINTS})
              for seed in SEEDS}
    winner = phase11_select.choose_candidate({seed: counts[seed, chosen[seed]] for seed in SEEDS})
    candidate = NEW[SEEDS.index(winner)]
    reports = {}
    for seed, name in zip(SEEDS, NEW):
        report = ADAPTERS / name / "train_report.json"
        reports[seed] = json.loads(report.read_text()) if report.is_file() else {}
    loss_steps = {seed: reports[seed].get("validation_loss_step") for seed in SEEDS}
    result["derived"] = {
        "rows": size, "candidate_seed": winner, "candidate": candidate, "chosen_step": chosen,
        "validation_loss_step": loss_steps,
        "checkpoints": {f"{seed}-c{step}": {"fully_correct": f, "false_alarms": a}
                        for (seed, step), (f, a) in counts.items()}}
    mismatches = result["mismatches"]

    def expect(label, derived, found):
        if derived != found:
            mismatches[label] = {"expected": derived, "actual": found}

    # Each checkpoint is the file its run recorded, and its replies were generated from it.
    for seed, name in zip(SEEDS, NEW):
        recorded = reports[seed].get("checkpoint_sha256", {})
        for step in CHECKPOINTS:
            directory = ADAPTERS / name / "checkpoints" / str(step)
            generated = _generated_from(checkpoint_name(seed, step))
            for file in ADAPTER_FILES:
                expected = recorded.get(str(step), {}).get(file)
                expect(f"{name}/checkpoints/{step}/{file}", expected, _file_hash(directory / file))
                if generated is not None:
                    expect(f"{checkpoint_name(seed, step)}/timing.json/{file}", expected,
                           generated.get(str(directory / file)))

    saved = read_selection(SELECTION_FILE)
    if saved is None:
        mismatches[str(SELECTION_FILE)] = {"expected": "present", "actual": None}
        return result
    expect("rows", size, saved["rows"])
    expect("candidate_seed", winner, saved["candidate_seed"])
    expect("candidate", candidate, saved["candidate"])
    expect("seeds", sorted(SEEDS), sorted(saved["seeds"]))
    expect("checkpoints", sorted(result["derived"]["checkpoints"]),
           sorted(f"{seed}-c{step}" for seed, step in saved["checkpoints"]))
    for (seed, step), value in counts.items():
        expect(f"checkpoints/{seed}-c{step}", value, saved["checkpoints"].get((seed, step)))
    for seed, name in zip(SEEDS, NEW):
        entry = saved["seeds"].get(seed, {})
        expect(f"seeds/{seed}/chosen_step", chosen[seed], entry.get("step"))
        expect(f"seeds/{seed}/score", counts[seed, chosen[seed]], entry.get("score"))
        expect(f"seeds/{seed}/validation_loss_step", loss_steps[seed], entry.get("validation_loss_step"))
        generated = _generated_from(name)
        for file in ADAPTER_FILES:
            checkpoint = _file_hash(ADAPTERS / name / "checkpoints" / str(chosen[seed]) / file)
            recorded = entry.get("adapter_sha256", {}).get(file)
            expect(f"seeds/{seed}/adapter_sha256/{file}", checkpoint, recorded)
            expect(f"{name}/{file}", checkpoint, _file_hash(ADAPTERS / name / file))
            if generated is not None:  # the selected run's replies came from the selected files
                expect(f"{name}/timing.json/{file}", recorded, generated.get(str(ADAPTERS / name / file)))
    result["matches"] = not mismatches
    result["candidate"] = candidate if result["matches"] else None
    return result


def concept_rule_counts():
    """(fully correct notes, scored notes) of the concept rule, summed over the unfamiliar cells."""
    cells = json.loads(MANIFEST.read_text())["rule_baselines"]["sealed_test"]
    return (sum(cells[c]["concept_rule"]["fully_correct_notes"] for c in UNFAMILIAR),
            sum(cells[c]["scored_notes"] for c in UNFAMILIAR))


def unfamiliar_values(records):
    """Pooled-unfamiliar (fully correct rate, contradiction recall) point estimates."""
    summary = protocol.summarize(pick(records, UNFAMILIAR))
    return rate(summary, "fully_correct"), rate(summary, "contradiction_recall")


def criteria(scored, candidate):
    """Apply the pre-registered rules 1 to 10. Each is pass, fail or inconclusive.

    The same rules as phase10.criteria, on v5_sealed, for the selected candidate. Rules 8 and
    10 use the other four selected runs, whichever seed the candidate is.
    """
    others = [name for name in NEW if name != candidate]
    release = scored["release", "v5_sealed"]
    mine = scored[candidate, "v5_sealed"]
    comparator = scored[FALSE_ALARM_COMPARATOR, "v5_sealed"]
    pooled = compare(pick(release, UNFAMILIAR), pick(mine, UNFAMILIAR))
    familiar = compare(pick(release, FAMILIAR), pick(mine, FAMILIAR))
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

    shared = {label: shared_false_alarms(pick(comparator, cells), pick(mine, cells), RESAMPLES, SEED)
              for label, cells in (("familiar", FAMILIAR), ("unfamiliar", UNFAMILIAR))}
    results["4_false_alarms_low"] = worst(*(false_alarm_rule(s) for s in shared.values()))

    candidate_v5 = protocol.report(mine)
    candidate_v2 = protocol.report(scored[candidate, "v2_sealed"])
    valid = {f"v5_sealed/{cell}": rate(candidate_v5[cell], "usable") for cell in V5_CELLS}
    valid.update({f"v2_sealed/{cell}": rate(candidate_v2[cell], "usable") for cell in V2_CELLS})
    results["5_valid_output"] = "pass" if round(min(valid.values()), 9) >= 0.98 else "fail"

    release_v5 = protocol.report(release)
    phase8_v2 = protocol.report(scored[PHASE8_CANDIDATE, "v2_sealed"])
    drops = {f"v5_sealed/{cell}": round(rate(candidate_v5[cell], "fully_correct")
                                        - rate(release_v5[cell], "fully_correct"), 9)
             for cell in V5_CELLS}
    drops.update({f"v2_sealed/{cell}": round(rate(candidate_v2[cell], "fully_correct")
                                             - rate(phase8_v2[cell], "fully_correct"), 9)
                  for cell in V2_WHOLE})
    results["6_no_cell_collapse"] = "pass" if min(drops.values()) >= -0.05 else "fail"

    # Not a gate: a drop of more than 5 points on the old familiar test must be discussed.
    v1 = {name: rate(protocol.summarize(scored[name, "v1_test"]), "fully_correct")
          for name in ("release", candidate) if (name, "v1_test") in scored}
    v1_change = round(v1[candidate] - v1["release"], 9) if len(v1) == 2 else None

    # Exact comparison from counts: "above" means a tie fails.
    rule_count, rule_total = concept_rule_counts()
    rule = rule_count / rule_total
    mine_summary = protocol.summarize(pick(mine, UNFAMILIAR))["fully_correct"]
    mine_rate = mine_summary["rate"]
    results["7_beats_concept_rule"] = ("pass" if Fraction(mine_summary["count"], mine_summary["of"])
                                       > Fraction(rule_count, rule_total) else "fail")
    base = rate(protocol.summarize(pick(release, UNFAMILIAR)), "fully_correct")
    other = {name: rate(protocol.summarize(pick(scored[name, "v5_sealed"], UNFAMILIAR)),
                        "fully_correct") for name in others}
    results["8_seeds_agree"] = "pass" if all(v > base for v in other.values()) else "inconclusive"
    results["9_hosted_parity"] = "pending: requires an approved Modal deployment"

    # Rule 10: the five selected runs stay close to each other and to the candidate.
    values = {name: unfamiliar_values(scored[name, "v5_sealed"]) for name in NEW}
    rates = [v[0] for v in values.values()]
    spread = round(max(rates) - min(rates), 9)
    recall = values[candidate][1]
    recall_gaps = {name: None if v[1] is None or recall is None else round(abs(v[1] - recall), 9)
                   for name, v in values.items()}
    stable = spread <= SEED_SPREAD and all(g is not None and g <= RECALL_SPREAD
                                           for g in recall_gaps.values())
    results["10_seeds_stable"] = "pass" if stable else "fail"

    gating = [v for k, v in results.items() if not k.startswith("9")]
    verdict = ("promote locally; public release pending hosted parity" if all(v == "pass" for v in gating)
               else "do not promote" if "fail" in gating else "inconclusive: keep the release")
    return {"results": results, "verdict": verdict,
            "details": {"candidate": candidate, "pooled_unfamiliar": pooled, "familiar": familiar,
                        "shared_false_alarms": shared,
                        "all_attempts_false_alarm_rate": {
                            label: {name: protocol.summarize(pick(records, cells))["false_alarms"]["rate"]
                                    for name, records in (("release", release),
                                                          ("comparator", comparator),
                                                          ("candidate", mine))}
                            for label, cells in (("familiar", FAMILIAR), ("unfamiliar", UNFAMILIAR))},
                        "valid_output_by_cell": valid, "fully_correct_change_by_cell": drops,
                        "concept_rule_pooled_unfamiliar": rule,
                        "candidate_pooled_unfamiliar": mine_rate, "release_pooled_unfamiliar": base,
                        "other_seed_pooled_unfamiliar": other,
                        "seed_stability": {
                            "pooled_unfamiliar_fully_correct": {n: v[0] for n, v in values.items()},
                            "pooled_unfamiliar_contradiction_recall": {n: v[1] for n, v in values.items()},
                            "fully_correct_spread": spread, "max_spread": SEED_SPREAD,
                            "recall_gap_to_candidate": recall_gaps, "max_recall_gap": RECALL_SPREAD},
                        "v1_test_fully_correct": v1, "v1_test_change": v1_change,
                        "v1_test_drop_needs_discussion":
                            None if v1_change is None else v1_change < -0.05}}


def s_labels_effect(scored, candidate):
    """Question 2, measured: the Phase 10 candidate with its numbered ids-v3 prompt (a) against
    the selected S-label candidate (b), on v5_sealed. Differences are b minus a."""
    left_all, right_all = scored[PHASE10_CANDIDATE, "v5_sealed"], scored[candidate, "v5_sealed"]
    cuts = {"all_cells": V5_CELLS, "pool_A": FAMILIAR, "pool_D": UNFAMILIAR, **STYLES}
    result = {}
    for label, cells in cuts.items():
        left, right = pick(left_all, cells), pick(right_all, cells)
        result[label] = {"fully_correct": compare(left, right),
                         "usable": usable_comparison(left, right, RESAMPLES, SEED)}
    return result


def valid_output(scored):
    """Question 2, measured: usable replies per v5_sealed cell for every selected run."""
    out = {}
    for name in NEW:
        records = scored.get((name, "v5_sealed"))
        out[name] = None if records is None else {
            cell: protocol.summarize(pick(records, (cell,)))["usable"] for cell in V5_CELLS}
    return out


def _spread(by_seed):
    """Values, range and max minus min; the spread is None unless every seed has a value."""
    values = list(by_seed.values())
    spread = None if None in values else round(max(values) - min(values), 9)
    return {"by_seed": by_seed, "range": seed_range(by_seed), "spread": spread}


def selection_effect(scored, derived):
    """Question 3, measured: each selected run against the same seed's validation-loss
    checkpoint (Phase 10's rule) on v5_sealed's pooled unfamiliar cells.

    When the two steps are the same, the selected run's replies serve both and the difference
    is zero by construction. Differences are selected minus validation-loss. A run that was not
    made gives None. The selection-set counts of every checkpoint are reported with it.
    """
    def measure(records):
        if records is None:
            return None
        summary = protocol.summarize(pick(records, UNFAMILIAR))
        return {"fully_correct": summary["fully_correct"], "false_alarms": summary["false_alarms"]}

    by_seed, rules = {}, {"selected": {}, "validation_loss": {}}
    for seed, name in zip(SEEDS, NEW):
        step, loss_step = derived["chosen_step"][seed], derived["validation_loss_step"][seed]
        same = step == loss_step
        other = name if same else None if loss_step is None else checkpoint_name(seed, loss_step)
        selected = measure(scored.get((name, "v5_sealed")))
        baseline = measure(scored.get((other, "v5_sealed")))
        difference = None
        if selected is not None and baseline is not None:
            difference = {}
            for key in ("fully_correct", "false_alarms"):
                a, b = selected[key], baseline[key]
                difference[f"{key}_count"] = a["count"] - b["count"]
                difference[f"{key}_rate"] = (None if a["rate"] is None or b["rate"] is None
                                             else round(a["rate"] - b["rate"], 9))
        by_seed[name] = {"selected_step": step, "validation_loss_step": loss_step,
                         "same_checkpoint": same, "validation_loss_name": other,
                         "selected": selected, "validation_loss": baseline, "difference": difference}
        rules["selected"][name], rules["validation_loss"][name] = selected, baseline
    spread = {rule: {key: _spread({name: None if m is None else m[key]["rate"]
                                   for name, m in values.items()})
                     for key in ("fully_correct", "false_alarms")}
              for rule, values in rules.items()}
    return {"by_seed": by_seed, "seed_spread": spread, "selection_set_scores": derived["checkpoints"]}


def phase10_reference():
    """Phase 10's five seeds on its own sealed test, from the committed results/phase10.json,
    hash-checked first: pooled-unfamiliar fully correct on v4_sealed, NOT v5_sealed."""
    if sha256(PHASE10_RESULTS) != PHASE10_RESULTS_SHA256:
        raise ValueError(f"{PHASE10_RESULTS} does not match the pinned hash")
    seeds = json.loads(PHASE10_RESULTS.read_text())["criteria"]["details"]["seed_stability"]
    by_seed = seeds["pooled_unfamiliar_fully_correct"]
    return {"by_seed": by_seed, "range": seed_range(by_seed), "spread": seeds["fully_correct_spread"]}


def stability(scored, reference=None):
    """Question 4, measured: the five selected runs' pooled-unfamiliar fully correct rates on
    v5_sealed with their range and spread (rule 10's measure), beside Phase 10's."""
    by_seed = {name: None if (name, "v5_sealed") not in scored
               else unfamiliar_values(scored[name, "v5_sealed"])[0] for name in NEW}
    result = {"v5_sealed_pooled_unfamiliar_fully_correct": _spread(by_seed)}
    if reference is not None:
        result["phase10_v4_sealed"] = reference
    return result


def old_wording(scored):
    """Question 5, measured: fully correct notes and contradiction recall on v1_test per run."""
    result = {}
    for measure in ("fully_correct", "contradiction_recall"):
        by_seed = {name: None if (name, "v1_test") not in scored
                   else rate(protocol.summarize(scored[name, "v1_test"]), measure) for name in NEW}
        result[f"v1_test_{measure}"] = {"by_seed": by_seed, "range": seed_range(by_seed)}
    return result


CODE = ["evaluation/phase11.py", "evaluation/phase11_generate.py", "evaluation/phase11_select.py",
        "contract_v4.py", "evaluation/phase10.py", "evaluation/phase10_generate.py",
        "evaluation/phase9.py", "evaluation/phase8_generate.py", "evaluation/phase8.py",
        "evaluation/common_task.py", "evaluation/protocol.py", "evaluation/uncertainty.py",
        "contract.py"]


def preregistration_commit():
    log = subprocess.run(["git", "log", "-1", "--format=%H", "--", str(PREREGISTRATION)],
                         capture_output=True, text=True)
    return log.stdout.strip() or None


def check_data(result):
    """Compare data hashes with the v5, v4 and v3 manifest file tables and the pinned values,
    the training-file hash each Phase 11 run recorded, and the pre-registration's commit."""
    mismatches = {}

    def expect(path, expected):
        actual = sha256(path) if Path(path).is_file() else None
        if actual != expected:
            mismatches[str(path)] = {"expected": expected, "actual": actual}

    if not MANIFEST.is_file():
        return {"matches": False, "mismatches": {str(MANIFEST): {"expected": MANIFEST_SHA256,
                                                                  "actual": None}}}
    # v4 and v3 hold the training data and the selection set's sources.
    for manifest in (MANIFEST, V4_MANIFEST, V3_MANIFEST):
        if manifest.is_file():
            for name, expected in json.loads(manifest.read_text())["files"].items():
                expect(manifest.parent / name, expected)
        else:
            mismatches[str(manifest)] = {"expected": "present", "actual": None}
    expect(V4_MANIFEST, V4_MANIFEST_SHA256)
    expect(V3_MANIFEST, V3_MANIFEST_SHA256)
    expect(SETS["v2_sealed"], V2_SEALED_SHA256)
    expect(SETS["v1_test"], V1_TEST_SHA256)
    expect(SETS["v1_ood"], V1_OOD_SHA256)
    # Each Phase 11 run must have trained on the pre-registered train.jsonl.
    for name in NEW:
        report = ADAPTERS / name / "train_report.json"
        if report.is_file():
            actual = json.loads(report.read_text()).get("train_file_sha256")
            if actual != V4_TRAIN_SHA256:
                mismatches[str(report)] = {"expected": V4_TRAIN_SHA256, "actual": actual}
    if result["manifest_sha256"] != MANIFEST_SHA256:
        mismatches[str(MANIFEST)] = {"expected": MANIFEST_SHA256, "actual": result["manifest_sha256"]}
    if not preregistered(PREREGISTRATION):
        mismatches[str(PREREGISTRATION)] = {"expected": "committed with no local changes",
                                            "actual": result.get("preregistration", {}).get("commit")}
    return {"matches": not mismatches, "mismatches": mismatches}


def main(output=Path("results/phase11.json")):
    scored, sets, reused = score_all()
    selection = check_selection()
    candidate = selection["candidate"]
    result = {
        "preregistration": {"file": str(PREREGISTRATION), "commit": preregistration_commit(),
                            "sha256": sha256(PREREGISTRATION) if PREREGISTRATION.is_file() else None},
        "manifest_sha256": sha256(MANIFEST) if MANIFEST.is_file() else None,
        "data_files": {name: sha256(path) for name, path in SETS.items() if Path(path).exists()},
        "settings": {"steps": 1200, "seeds": SEEDS, "checkpoints": CHECKPOINTS,
                     "candidate": candidate, "selection_cells": phase11_select.SELECTION_CELLS,
                     "phase10_candidate": PHASE10_CANDIDATE, "phase8_candidate": PHASE8_CANDIDATE,
                     "false_alarm_comparator": FALSE_ALARM_COMPARATOR,
                     "bootstrap_resamples": RESAMPLES, "bootstrap_seed": SEED,
                     "familiar_cells": FAMILIAR, "unfamiliar_cells": UNFAMILIAR,
                     "seed_spread_limit": SEED_SPREAD, "recall_gap_limit": RECALL_SPREAD,
                     "hardware": "Apple M3 Pro, 18 GB unified memory, MLX, batches of 8"},
        "models": {name: model_info(name) for name in all_names()
                   if (ROOT / name / "timing.json").exists()},
        "scoring_code_sha256": {path: sha256(Path(__file__).parents[1] / path) for path in CODE},
        "phase8_replies_reused": reused,
        "selection_check": selection,
        "sets": sets,
    }
    missing = q2_missing = []
    if candidate is not None:
        # Exactly what criteria() reads. Rules 8 and 10 need all five selected runs on v5_sealed.
        needed = ([(m, "v5_sealed") for m in ("release", FALSE_ALARM_COMPARATOR, *NEW)]
                  + [(candidate, "v2_sealed"), (PHASE8_CANDIDATE, "v2_sealed")])
        missing = [key for key in needed if key not in scored]
        if not missing:
            result["criteria"] = criteria(scored, candidate)
        q2_missing = [key for key in [(PHASE10_CANDIDATE, "v5_sealed"), (candidate, "v5_sealed")]
                      if key not in scored]
        if not q2_missing:
            result["question_2_s_labels"] = s_labels_effect(scored, candidate)
    result["question_2_valid_output_by_cell"] = valid_output(scored)
    result["question_3_selection"] = (None if selection["derived"] is None
                                      else selection_effect(scored, selection["derived"]))
    result["question_4_stability"] = stability(scored, phase10_reference())
    result["question_5_old_wording"] = old_wording(scored)
    result["data_matches_preregistration"] = check_data(result)
    problems = []
    if not result["data_matches_preregistration"]["matches"]:
        problems.append("the data does not match the pre-registration")
    if not selection["matches"]:
        problems.append("the selection does not match the saved replies")
    if problems:
        message = "do not promote: " + "; ".join(problems)
        if "criteria" in result:
            result["criteria"]["verdict_from_rules"] = result["criteria"]["verdict"]
            result["criteria"]["verdict"] = message
        result["verdict"] = message
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("Saved", output, "verdict:", result.get("verdict") or result.get("criteria", {}).get("verdict"))
    if not selection["matches"]:
        print("selection does not match; missing:", selection["missing"],
              "mismatches:", sorted(selection["mismatches"]))
    if missing:
        print("criteria not computed; missing (model, set):", missing)
    if q2_missing:
        print("question 2 not computed; missing (model, set):", q2_missing)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("results/phase11.json"))
    main(parser.parse_args().output)
