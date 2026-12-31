"""Check that the Phase 10 release rules produce the right verdicts on synthetic scores."""

import hashlib
import json

import pytest

from groundwork.contract import ids_answer
from groundwork.evaluation import phase10
from groundwork.evaluation.common_task import score_set

LABELS = ["supported", "contradicted", "unsupported"]
V4, V2 = phase10.V4_CELLS, phase10.V2_CELLS
REAL_CONCEPT_RULE_COUNTS = phase10.concept_rule_counts


def rows(cells, per_cell=40):
    return [{"case_id": f"{cell}-{i:03d}", "patient_id": f"{cell}-{i:03d}", "cell": cell,
             "split": "sealed_test",
             "input": {"source": "Cough for 2 days. Denies fever.",
                       "generated_note": "Cough. Fever. Rash."},
             "labels": LABELS} for cell in cells for i in range(per_cell)]


def records(cells, correct_share, *, invalid=None, silent=False, wrong=None):
    """ids-v2 records where the first share of each cell is fully correct, rest all supported.

    `wrong` is a share of notes (counted from the end) that get contradiction recall wrong
    while staying usable, to move contradiction recall independently."""
    invalid = invalid or {}
    data, replies = rows(cells), []
    for i, row in enumerate(data):
        position = (i % 40) / 40
        if silent:
            replies.append("not json")
        elif position < invalid.get(row["cell"], 0.0):
            replies.append("not json")
        elif position < (correct_share[row["cell"]] if isinstance(correct_share, dict)
                         else correct_share):
            replies.append(ids_answer(LABELS))
        else:
            replies.append(ids_answer(["supported"] * 3))
    return score_set(data, replies, "ids-v2")


def scored(release, candidate, *, seeds=None, comparator=None, v2=None, phase8=None):
    good = records(V4, 0.9)
    table = {(name, "v4_sealed"): good for name in phase10.MODELS}
    table["release", "v4_sealed"] = release
    table[phase10.FALSE_ALARM_COMPARATOR, "v4_sealed"] = comparator or good
    for name in phase10.NEW[1:]:
        table[name, "v4_sealed"] = (seeds or {}).get(name, good)
    table[phase10.CANDIDATE, "v4_sealed"] = candidate
    table[phase10.CANDIDATE, "v2_sealed"] = v2 or records(V2, 0.9)
    table[phase10.PHASE8_CANDIDATE, "v2_sealed"] = phase8 or records(V2, 0.9)
    table["release", "v1_test"] = release
    table[phase10.CANDIDATE, "v1_test"] = candidate
    return table


@pytest.fixture(autouse=True)
def rule(monkeypatch):
    monkeypatch.setattr(phase10, "concept_rule_counts", lambda: (60, 120))
    monkeypatch.setattr(phase10, "RESAMPLES", 500)


def weak_release():
    return records(V4, 0.3)


def test_constants_are_pinned():
    assert phase10.FAMILIAR == ("paren_list_A_WA", "problem_list_A_WA", "shorthand_A_WA")
    assert phase10.UNFAMILIAR == ("paren_list_B_WB", "problem_list_B_WB", "shorthand_B_WB")
    assert phase10.NEW == [f"ids-v3_v4_1200_s{s}" for s in (42, 43, 44, 45, 46)]
    assert phase10.CANDIDATE == "ids-v3_v4_1200_s42"
    assert phase10.PHASE9_CANDIDATE == "ids-v2_v3_400_s42"
    assert phase10.NORMALISED == "ids-v2_v3_400_s42@ids-v3"
    assert phase10.PHASE8_CANDIDATE == "ids-v2_v2_400_s42"
    assert phase10.FALSE_ALARM_COMPARATOR == "copy-v1_v2_400_s42"
    assert phase10.PHASE8_REUSE == {("ids-v2_v2_400_s42", "v2_sealed"), ("release", "v1_test")}
    assert phase10.SEED == 20261229 and phase10.SEED_SPREAD == 0.15 == phase10.RECALL_SPREAD


def test_all_rules_pass_and_promote_locally_only():
    result = phase10.criteria(scored(weak_release(), records(V4, 0.9)))
    assert all(v == "pass" for k, v in result["results"].items() if not k.startswith("9")), result["results"]
    assert result["verdict"] == "promote locally; public release pending hosted parity"
    assert "pending" in result["results"]["9_hosted_parity"]
    assert "10_seeds_stable" in result["results"]


def test_ids_v3_scores_like_ids_v2():
    assert phase10.scoring_contract("ids-v3") == "ids-v2"
    assert phase10.scoring_contract("ids-v2") == "ids-v2"
    assert phase10.scoring_contract("copy-v1") == "copy-v1"


def test_problem_list_cell_counts_for_valid_output_rule_5():
    candidate = records(V4, 0.9, invalid={"problem_list_B_WB": 0.05})  # 2 of 40 invalid
    result = phase10.criteria(scored(weak_release(), candidate))
    assert result["results"]["5_valid_output"] == "fail"
    assert result["details"]["valid_output_by_cell"]["v4_sealed/problem_list_B_WB"] == 0.95
    assert len(result["details"]["valid_output_by_cell"]) == 6 + 6
    assert result["verdict"] == "do not promote"


def test_v2_style_cell_at_97_5_percent_usable_fails_valid_output():
    v2 = records(V2, 0.9, invalid={"style": 0.025})
    result = phase10.criteria(scored(weak_release(), records(V4, 0.9), v2=v2))
    assert result["results"]["5_valid_output"] == "fail"
    assert result["details"]["valid_output_by_cell"]["v2_sealed/style"] == 0.975


def test_v2_cell_six_points_below_phase8_candidate_fails_rule_6():
    candidate_v2 = records(V2, 0.9)
    for record in candidate_v2:
        if record["cell"] == "A_WB" and 33 <= int(record["case_id"][-3:]) < 36:
            record["predicted"] = ["supported"] * 3
    result = phase10.criteria(scored(weak_release(), records(V4, 0.9), v2=candidate_v2))
    assert result["details"]["fully_correct_change_by_cell"]["v2_sealed/A_WB"] < -0.05
    assert result["results"]["6_no_cell_collapse"] == "fail"


def test_v4_cell_collapse_against_release_fails_rule_6():
    result = phase10.criteria(scored(records(V4, 0.9), records(V4, 0.8)))
    assert result["results"]["6_no_cell_collapse"] == "fail"
    assert len(result["details"]["fully_correct_change_by_cell"]) == 6 + 5


def test_silent_comparator_makes_false_alarm_rule_inconclusive():
    silent = records(V4, 0.9, silent=True)
    result = phase10.criteria(scored(weak_release(), records(V4, 0.9), comparator=silent))
    assert result["results"]["4_false_alarms_low"] == "inconclusive"
    assert result["verdict"] == "inconclusive: keep the release"


def test_extra_false_alarms_fail_rule_4():
    good = records(V4, 1.0)
    flagging = score_set(rows(V4), [ids_answer(["unsupported"] * 3)] * 240, "ids-v2")
    result = phase10.criteria(scored(weak_release(), flagging, comparator=good))
    assert result["results"]["4_false_alarms_low"] == "fail"


def test_rule_8_runs_over_the_four_other_seeds():
    weak = records(V4, 0.2)
    for name in phase10.NEW[1:]:
        result = phase10.criteria(scored(weak_release(), records(V4, 0.9), seeds={name: weak}))
        assert result["results"]["8_seeds_agree"] == "inconclusive", name
    assert set(result["details"]["other_seed_pooled_unfamiliar"]) == set(phase10.NEW[1:])


def test_rule_7_fails_when_not_above_concept_rule(monkeypatch):
    monkeypatch.setattr(phase10, "concept_rule_counts", lambda: (114, 120))
    result = phase10.criteria(scored(weak_release(), records(V4, 0.9)))
    assert result["results"]["7_beats_concept_rule"] == "fail"


def test_rule_7_tie_fails_one_note_above_passes_one_below_fails(monkeypatch):
    # The candidate is fully correct on 108 of 120 pooled-unfamiliar notes (0.9).
    for baseline, expected in ((108, "fail"), (107, "pass"), (109, "fail")):
        monkeypatch.setattr(phase10, "concept_rule_counts", lambda b=baseline: (b, 120))
        result = phase10.criteria(scored(weak_release(), records(V4, 0.9)))
        assert result["results"]["7_beats_concept_rule"] == expected, baseline


def test_concept_rule_counts_come_from_manifest_integers(tmp_path, monkeypatch):
    cells = {c: {"scored_notes": 100 + i, "concept_rule": {"fully_correct_notes": 10 + i}}
             for i, c in enumerate(phase10.UNFAMILIAR)}
    manifest = tmp_path / "m.json"
    manifest.write_text(json.dumps({"rule_baselines": {"sealed_test": cells}}))
    monkeypatch.setattr(phase10, "MANIFEST", manifest)
    assert REAL_CONCEPT_RULE_COUNTS() == (33, 303)


def pools(familiar, unfamiliar):
    cells = {c: familiar for c in phase10.FAMILIAR}
    cells.update({c: unfamiliar for c in phase10.UNFAMILIAR})
    return records(V4, cells)


def test_rule_1_fail_and_inconclusive_branches():
    # Candidate is worse than the release on the unfamiliar pool: the whole interval is under +10.
    worse = phase10.criteria(scored(pools(0.9, 0.9), pools(0.9, 0.5)))
    assert worse["results"]["1_unfamiliar_gain"] == "fail"
    # A 7.5-point gain: the interval straddles the 10-point threshold.
    small = phase10.criteria(scored(pools(0.9, 0.5), pools(0.9, 0.575)))
    assert small["results"]["1_unfamiliar_gain"] == "inconclusive"
    assert small["verdict"] != "promote locally; public release pending hosted parity"


def test_rules_2_and_3_inconclusive_when_interval_straddles_the_floor():
    # Familiar notes drop 5 points (6 of 120); the interval straddles -3, so neither pass nor fail.
    result = phase10.criteria(scored(pools(0.9, 0.3), pools(0.85, 0.9)))
    assert result["results"]["2_familiar_holds"] == "inconclusive"
    assert result["results"]["3_contradictions_hold"] == "inconclusive"


def seed_share(share):
    """Seeds whose pooled-unfamiliar fully correct rate is `share`; familiar cells stay 0.9."""
    cells = {c: 0.9 for c in V4}
    cells.update({c: share for c in phase10.UNFAMILIAR})
    return records(V4, cells)


def test_rule_10_range_edges():
    candidate = seed_share(0.9)
    # 0.9 vs 0.75: exactly 15 points (6 of 40 notes), allowed. 0.725 is 17.5 points, not.
    ok = phase10.criteria(scored(weak_release(), candidate,
                                 seeds={phase10.NEW[1]: seed_share(0.75)}))
    assert ok["details"]["seed_stability"]["fully_correct_spread"] == 0.15
    assert ok["results"]["10_seeds_stable"] == "pass"
    bad = phase10.criteria(scored(weak_release(), candidate,
                                  seeds={phase10.NEW[1]: seed_share(0.725)}))
    assert bad["results"]["10_seeds_stable"] == "fail"
    assert bad["verdict"] == "do not promote"
    # The spread counts any two seeds, not only against the candidate.
    two = phase10.criteria(scored(weak_release(), candidate, seeds={
        phase10.NEW[1]: seed_share(0.8), phase10.NEW[2]: seed_share(0.975)}))
    assert two["results"]["10_seeds_stable"] == "fail"


def test_rule_10_contradiction_recall_edges():
    candidate = records(V4, 0.9)
    # Recall equals the fully-correct share here, so 0.75 vs 0.9 is 15 points: allowed.
    edge = phase10.criteria(scored(weak_release(), candidate,
                                   seeds={phase10.NEW[1]: records(V4, 0.75)}))
    assert edge["details"]["seed_stability"]["recall_gap_to_candidate"][phase10.NEW[1]] == 0.15
    assert edge["results"]["10_seeds_stable"] == "pass"
    over = phase10.criteria(scored(weak_release(), candidate,
                                   seeds={phase10.NEW[1]: records(V4, 0.725)}))
    assert over["results"]["10_seeds_stable"] == "fail"


def test_rule_10_fails_when_recall_cannot_be_computed(monkeypatch):
    real = phase10.unfamiliar_values
    monkeypatch.setattr(phase10, "unfamiliar_values",
                        lambda records: (real(records)[0], None))
    result = phase10.criteria(scored(weak_release(), records(V4, 0.9)))
    assert result["results"]["10_seeds_stable"] == "fail"


def test_disagreeing_data_gives_do_not_promote_verdict(tmp_path, monkeypatch):
    table = scored(weak_release(), records(V4, 0.9))
    monkeypatch.setattr(phase10, "score_all", lambda: (table, {}, []))
    monkeypatch.setattr(phase10, "SETS", {})
    monkeypatch.setattr(phase10, "MODELS", [])
    monkeypatch.setattr(phase10, "phase9_reference", lambda: {})
    monkeypatch.setattr(phase10, "check_data",
                        lambda result: {"matches": False, "mismatches": {"x": {}}})
    monkeypatch.setattr(phase10, "MANIFEST", tmp_path / "none.json")
    monkeypatch.setattr(phase10, "PREREGISTRATION", tmp_path / "prereg.md")
    output = tmp_path / "o.json"
    phase10.main(output)
    result = json.loads(output.read_text())
    assert "does not match" in result["verdict"]
    assert result["criteria"]["verdict_from_rules"].startswith("promote locally")


def normaliser_table(own_usable_hit, v3_usable_hit):
    table = {}
    table[phase10.PHASE9_CANDIDATE, "v4_sealed"] = records(
        V4, 0.5, invalid={c: own_usable_hit for c in V4})
    table[phase10.NORMALISED, "v4_sealed"] = records(V4, 0.5, invalid={c: v3_usable_hit for c in V4})
    return table


def test_normaliser_effect_reports_usable_and_fully_correct_per_cut():
    effect = phase10.normaliser_effect(normaliser_table(0.2, 0.0))
    assert set(effect) == {"all_cells", "pool_A", "pool_B", "paren_list", "problem_list", "shorthand"}
    whole = effect["all_cells"]
    assert whole["usable"]["paired"]["only_b"] == 48
    assert whole["usable"]["difference"] == pytest.approx(0.2)
    assert whole["usable"]["interval"][0] > 0 and whole["usable"]["mcnemar"]["p_value"] < 1e-6
    assert "bootstrap" in whole["fully_correct"] and "mcnemar" in whole["fully_correct"]
    assert effect["pool_A"]["usable"]["paired"]["only_b"] == 24
    assert effect["shorthand"]["usable"]["paired"]["only_b"] == 16


def test_main_writes_question_2_only_when_both_models_are_present(tmp_path, monkeypatch):
    def run(table):
        monkeypatch.setattr(phase10, "score_all", lambda: (table, {}, []))
        monkeypatch.setattr(phase10, "SETS", {})
        monkeypatch.setattr(phase10, "MODELS", [])
        monkeypatch.setattr(phase10, "phase9_reference", lambda: {})
        monkeypatch.setattr(phase10, "check_data", lambda result: {"matches": True, "mismatches": {}})
        monkeypatch.setattr(phase10, "MANIFEST", tmp_path / "none.json")
        monkeypatch.setattr(phase10, "PREREGISTRATION", tmp_path / "prereg.md")
        output = tmp_path / "o.json"
        phase10.main(output)
        return json.loads(output.read_text())

    table = normaliser_table(0.2, 0.0)
    assert "question_2_normaliser" in run(table)
    del table[phase10.NORMALISED, "v4_sealed"]
    result = run(table)
    assert "question_2_normaliser" not in result and "criteria" not in result
    assert "questions_3_and_4" in result


def test_seed_stability_reports_values_and_ranges_with_gaps():
    table = {}
    for i, name in enumerate(phase10.NEW):
        table[name, "v4_sealed"] = seed_share(0.5 + 0.1 * (i % 2))
        table[name, "v1_test"] = records(V4, 0.5 + 0.1 * (i % 3))
    del table[phase10.NEW[3], "v1_test"]
    q = phase10.seed_stability(table)
    unfam = q["question_3"]["v4_sealed_pooled_unfamiliar_fully_correct"]
    assert unfam["range"] == {"min": pytest.approx(0.5), "max": pytest.approx(0.6)}
    assert q["question_3"]["v3_dev_fully_correct"]["range"] == {"min": None, "max": None}
    v1 = q["question_4"]["v1_test_fully_correct"]["by_seed"]
    assert v1[phase10.NEW[3]] is None and v1[phase10.NEW[0]] == pytest.approx(0.5)
    assert set(q["question_4"]["v1_test_contradiction_recall"]["by_seed"]) == set(phase10.NEW)


def test_missing_v1_test_gives_none_not_false():
    table = scored(weak_release(), records(V4, 0.9))
    del table["release", "v1_test"]
    details = phase10.criteria(table)["details"]
    assert details["v1_test_change"] is None
    assert details["v1_test_drop_needs_discussion"] is None


def test_score_all_reuses_phase8_replies_and_scores_override_names(tmp_path, monkeypatch):
    data = rows(["A_WA"], per_cell=2)
    new_root, old_root = tmp_path / "new", tmp_path / "old"
    monkeypatch.setattr(phase10, "SETS", {"v2_sealed": "unused", "v4_sealed": "unused"})
    monkeypatch.setattr(phase10, "MODELS", ["ids-v2_v2_400_s42", "release", "a@ids-v3"])
    monkeypatch.setattr(phase10, "ROOT", new_root)
    monkeypatch.setattr(phase10.phase8_generate, "ROOT", old_root)
    monkeypatch.setattr(phase10, "model_spec",
                        lambda name: (None, "ids-v3" if "@" in name else "ids-v2"))
    for name, seconds in (("ids-v2_v2_400_s42", 1.5), ("release", 1.0)):
        (old_root / name).mkdir(parents=True)
        (old_root / name / "v2_sealed_0.json").write_text(f'{{"seconds": {seconds}}}')
    monkeypatch.setattr(phase10.phase8_generate, "replies",
                        lambda name, set_name: (data, [ids_answer(LABELS)] * 2))
    (new_root / "a_as_ids-v3").mkdir(parents=True)
    (new_root / "a_as_ids-v3" / "v4_sealed_0.json").write_text('{"seconds": 2.0}')
    monkeypatch.setattr(phase10, "replies", lambda name, set_name: (data, [ids_answer(LABELS)] * 2))
    scored_all, sets, reused = phase10.score_all()
    assert reused == [["ids-v2_v2_400_s42", "v2_sealed"]]
    assert set(scored_all) == {("ids-v2_v2_400_s42", "v2_sealed"), ("a@ids-v3", "v4_sealed")}
    assert scored_all["a@ids-v3", "v4_sealed"][0]["usable"]  # ids-v3 reply scored as ids-v2
    assert sets["v4_sealed"]["a@ids-v3"]["batched_seconds"] == 2.0


def test_mixed_set_summary_counts_every_row(tmp_path, monkeypatch):
    """v4_validation mixes celled rows with cell-less v1 rows: "all" must cover all of them."""
    data = rows(["A_WA"], per_cell=3) + [dict(row, cell=None) for row in rows(["x"], per_cell=2)]
    monkeypatch.setattr(phase10, "SETS", {"v4_validation": "unused"})
    monkeypatch.setattr(phase10, "MODELS", ["a"])
    monkeypatch.setattr(phase10, "ROOT", tmp_path)
    monkeypatch.setattr(phase10, "model_spec", lambda name: (None, "ids-v3"))
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "v4_validation_0.json").write_text('{"seconds": 1.0}')
    monkeypatch.setattr(phase10, "replies",
                        lambda name, set_name: (data, [ids_answer(LABELS)] * len(data)))
    report = phase10.score_all()[1]["v4_validation"]["a"]["common_task"]
    assert report["all"]["attempts"] == 5
    assert report["A_WA"]["attempts"] == 3


def run_with_report(adapters, name, train_hash):
    (adapters / name).mkdir(parents=True)
    (adapters / name / "train_report.json").write_text(json.dumps({"train_file_sha256": train_hash}))


def check_main(tmp_path, monkeypatch, *, files_ok, manifest_ok=True):
    sealed = tmp_path / "sealed.jsonl"
    sealed.write_text("v2")
    train = tmp_path / "train.jsonl"
    train.write_text("train")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"files": {"train.jsonl": hashlib.sha256(
        b"train" if files_ok else b"other").hexdigest()}}))
    monkeypatch.setattr(phase10, "MANIFEST", manifest)
    monkeypatch.setattr(phase10, "V3_MANIFEST", tmp_path / "v3_manifest.json")
    v1 = tmp_path / "v1.jsonl"
    v1.write_text("v1")
    ood = tmp_path / "ood.jsonl"
    ood.write_text("ood")
    (tmp_path / "v3_manifest.json").write_text(json.dumps({"files": {}}))
    monkeypatch.setattr(phase10, "SETS", {"v2_sealed": sealed, "v1_test": v1, "v1_ood": ood})
    monkeypatch.setattr(phase10, "V2_SEALED_SHA256", hashlib.sha256(b"v2").hexdigest())
    monkeypatch.setattr(phase10, "V1_TEST_SHA256", hashlib.sha256(b"v1").hexdigest())
    monkeypatch.setattr(phase10, "V1_OOD_SHA256", hashlib.sha256(b"ood").hexdigest())
    monkeypatch.setattr(phase10, "V3_MANIFEST_SHA256", hashlib.sha256(
        (tmp_path / "v3_manifest.json").read_bytes()).hexdigest())
    monkeypatch.setattr(phase10, "phase9_reference", lambda: {})
    monkeypatch.setattr(phase10, "MANIFEST_SHA256",
                        hashlib.sha256(manifest.read_bytes()).hexdigest() if manifest_ok else "0")
    monkeypatch.setattr(phase10, "ROOT", tmp_path / "gen")
    monkeypatch.setattr(phase10, "ADAPTERS", tmp_path / "adapters")
    monkeypatch.setattr(phase10, "PREREGISTRATION", tmp_path / "prereg.md")
    monkeypatch.setattr(phase10, "score_all", lambda: ({}, {}, []))
    output = tmp_path / "out.json"
    phase10.main(output)
    return json.loads(output.read_text())


def test_main_flags_data_that_does_not_match(tmp_path, monkeypatch):
    good = check_main(tmp_path, monkeypatch, files_ok=True)
    assert good["data_matches_preregistration"] == {"matches": True, "mismatches": {}}
    assert "verdict" not in good
    bad = check_main(tmp_path, monkeypatch, files_ok=False)
    assert bad["data_matches_preregistration"]["matches"] is False
    assert str(tmp_path / "train.jsonl") in bad["data_matches_preregistration"]["mismatches"]
    assert "does not match" in bad["verdict"]
    assert check_main(tmp_path, monkeypatch, files_ok=True, manifest_ok=False)[
        "data_matches_preregistration"]["matches"] is False
    monkeypatch.setattr(phase10, "V1_TEST_SHA256", "0")
    result = phase10.check_data({"manifest_sha256": phase10.MANIFEST_SHA256})
    assert str(tmp_path / "v1.jsonl") in result["mismatches"]
    monkeypatch.setattr(phase10, "V3_MANIFEST_SHA256", "0")
    assert str(tmp_path / "v3_manifest.json") in phase10.check_data(
        {"manifest_sha256": phase10.MANIFEST_SHA256})["mismatches"]


def test_a_run_trained_on_other_data_gives_do_not_promote(tmp_path, monkeypatch):
    adapters = tmp_path / "adapters"
    run_with_report(adapters, phase10.NEW[0], phase10.V4_TRAIN_SHA256)
    assert check_main(tmp_path, monkeypatch, files_ok=True)["data_matches_preregistration"][
        "matches"] is True
    run_with_report(adapters, phase10.NEW[1], "0" * 64)
    result = check_main(tmp_path, monkeypatch, files_ok=True)
    report = str(adapters / phase10.NEW[1] / "train_report.json")
    assert result["data_matches_preregistration"]["mismatches"] == {
        report: {"expected": phase10.V4_TRAIN_SHA256, "actual": "0" * 64}}
    assert "does not match" in result["verdict"]


def test_phase9_reference_is_hash_checked_and_has_three_seeds(tmp_path, monkeypatch):
    reference = phase10.phase9_reference()  # reads the committed results/phase9.json
    own = "phase9_own_v3_sealed_pooled_unfamiliar_fully_correct_NOT_v4_sealed"
    assert set(reference) == {"v1_test_fully_correct", "v3_dev_fully_correct", own}
    for block in reference.values():
        assert set(block["by_seed"]) == set(phase10.PHASE9_SEEDS)
        assert block["range"]["min"] <= block["range"]["max"]
    fake = tmp_path / "phase9.json"
    fake.write_text("{}")
    monkeypatch.setattr(phase10, "PHASE9_RESULTS", fake)
    with pytest.raises(ValueError, match="pinned hash"):
        phase10.phase9_reference()


def test_question_3_carries_phase9_values_beside_phase10_ones():
    table = {(name, "v4_sealed"): seed_share(0.5) for name in phase10.NEW}
    q = phase10.seed_stability(table, {"v1_test_fully_correct": {"by_seed": {}, "range": {}}})
    assert "phase9_three_seeds" in q["question_3"]
    assert "phase9_three_seeds" not in phase10.seed_stability(table)["question_3"]


def preregistered_hash(path):
    import re
    from pathlib import Path
    text = Path("results/phase10_preregistration.md").read_text()
    row = next(line for line in text.splitlines()
               if f"`{path}`" in line and re.search(r"[0-9a-f]{64}", line))
    return re.search(r"[0-9a-f]{64}", row).group(0)


def test_pinned_manifest_hash_matches_preregistration_and_file():
    pinned = preregistered_hash("data/v4/manifest.json")
    assert phase10.MANIFEST_SHA256 == pinned
    assert phase10.sha256(phase10.MANIFEST) == pinned


def test_pinned_train_hash_matches_preregistration_and_file():
    from pathlib import Path
    pinned = preregistered_hash("data/v4/train.jsonl")
    assert phase10.V4_TRAIN_SHA256 == pinned
    assert phase10.sha256(Path("data/v4/train.jsonl")) == pinned
