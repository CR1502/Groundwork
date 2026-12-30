"""Check that the Phase 9 release rules produce the right verdicts on synthetic scores."""

import pytest

from groundwork.contract import ids_answer
from groundwork.evaluation import phase9
from groundwork.evaluation.common_task import score_set

LABELS = ["supported", "contradicted", "unsupported"]


def rows(cells, per_cell=40):
    return [{"case_id": f"{cell}-{i:03d}", "patient_id": f"{cell}-{i:03d}", "cell": cell,
             "split": "sealed_test",
             "input": {"source": "Cough for 2 days. Denies fever.",
                       "generated_note": "Cough. Fever. Rash."},
             "labels": LABELS} for cell in cells for i in range(per_cell)]


def records(cells, correct_share, *, invalid=None, silent=False):
    """ids-v2 records where the first share of each cell is fully correct, rest all supported."""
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
    v3, v2_cells = phase9.V3_CELLS, phase9.V2_CELLS
    good = records(v3, 0.9)
    table = {(name, "v3_sealed"): good for name in phase9.MODELS}
    table["release", "v3_sealed"] = release
    table[phase9.FALSE_ALARM_COMPARATOR, "v3_sealed"] = comparator or good
    for name in phase9.NEW[1:]:
        table[name, "v3_sealed"] = (seeds or {}).get(name, good)
    table[phase9.CANDIDATE, "v3_sealed"] = candidate
    table[phase9.CANDIDATE, "v2_sealed"] = v2 or records(v2_cells, 0.9)
    table[phase9.PHASE8_CANDIDATE, "v2_sealed"] = phase8 or records(v2_cells, 0.9)
    table["release", "v1_test"] = release
    table[phase9.CANDIDATE, "v1_test"] = candidate
    return table


@pytest.fixture(autouse=True)
def rule(monkeypatch):
    monkeypatch.setattr(phase9, "concept_rule_unfamiliar", lambda: [0.5, 0.5])
    monkeypatch.setattr(phase9, "RESAMPLES", 500)


def test_all_rules_pass_and_promote_locally_only():
    result = phase9.criteria(scored(records(phase9.V3_CELLS, 0.3), records(phase9.V3_CELLS, 0.9)))
    assert all(v == "pass" for k, v in result["results"].items() if not k.startswith("9")), result["results"]
    assert result["verdict"] == "promote locally; public release pending hosted parity"
    assert "pending" in result["results"]["9_hosted_parity"]


def test_v2_style_cell_at_97_5_percent_usable_fails_valid_output():
    v2 = records(phase9.V2_CELLS, 0.9, invalid={"style": 0.025})  # 1 of 40 invalid
    result = phase9.criteria(scored(records(phase9.V3_CELLS, 0.3), records(phase9.V3_CELLS, 0.9), v2=v2))
    assert result["results"]["5_valid_output"] == "fail"
    assert result["details"]["valid_output_by_cell"]["v2_sealed/style"] == 0.975
    assert result["verdict"] == "do not promote"


def test_v3_cell_below_98_percent_usable_fails():
    candidate = records(phase9.V3_CELLS, 0.9, invalid={"numbered_B_WB": 0.05})
    result = phase9.criteria(scored(records(phase9.V3_CELLS, 0.3), candidate))
    assert result["results"]["5_valid_output"] == "fail"


def test_v2_cell_six_points_below_phase8_candidate_fails_rule_6():
    # 36/40 fully correct against 33/40: 7.5 points lower on A_WB.
    candidate_v2 = records(phase9.V2_CELLS, 0.9)
    for record in candidate_v2:
        if record["cell"] == "A_WB" and int(record["case_id"][-3:]) >= 33 and int(record["case_id"][-3:]) < 36:
            record["predicted"] = ["supported"] * 3
    result = phase9.criteria(scored(records(phase9.V3_CELLS, 0.3), records(phase9.V3_CELLS, 0.9),
                                    v2=candidate_v2))
    change = result["details"]["fully_correct_change_by_cell"]
    assert change["v2_sealed/A_WB"] < -0.05
    assert result["results"]["6_no_cell_collapse"] == "fail"


def test_v3_cell_collapse_against_release_fails_rule_6():
    result = phase9.criteria(scored(records(phase9.V3_CELLS, 0.9), records(phase9.V3_CELLS, 0.8)))
    assert result["results"]["6_no_cell_collapse"] == "fail"


def test_shared_false_alarms_counts_only_shared_cases():
    data = rows(["x"], per_cell=3)
    flagged = ids_answer(["unsupported"] * 3)  # every supported-gold sentence flagged
    comparator = score_set(data, [ids_answer(["supported"] * 3), "not json", ids_answer(["supported"] * 3)],
                           "ids-v2")
    candidate = score_set(data, [flagged, flagged, ids_answer(["supported"] * 3)], "ids-v2")
    # Row 1 is silent for the comparator, so it is excluded. Rows 0 and 2 each have one supported.
    result = phase9.shared_false_alarms(comparator, candidate, 200, 1)
    assert result["sentences"] == 2
    assert result["a"] == {"false_alarms": 0, "supported": 2, "rate": 0.0}
    assert result["b"] == {"false_alarms": 1, "supported": 2, "rate": 0.5}
    assert result["difference"] == 0.5
    low, high = result["interval"]
    assert low <= 0.5 <= high


def test_shared_false_alarms_skips_mixed_rows_and_handles_no_overlap():
    data = rows(["x"], per_cell=2)
    data[0]["labels"] = ["supported", "mixed", "unsupported"]
    silent = score_set(data, ["not json"] * 2, "ids-v2")
    working = score_set(data, [ids_answer(["supported"] * 3)] * 2, "ids-v2")
    result = phase9.shared_false_alarms(silent, working, 50, 1)
    assert result["sentences"] == 0
    assert result["difference"] is None and result["interval"] is None
    assert result["a"]["rate"] is None


def test_silent_comparator_makes_false_alarm_rule_inconclusive():
    silent = records(phase9.V3_CELLS, 0.9, silent=True)
    result = phase9.criteria(scored(records(phase9.V3_CELLS, 0.3), records(phase9.V3_CELLS, 0.9),
                                    comparator=silent))
    assert result["results"]["4_false_alarms_low"] == "inconclusive"
    assert result["verdict"] == "inconclusive: keep the release"


def test_extra_false_alarms_fail_rule_4():
    # Comparator is always right; candidate calls every supported sentence unsupported on most notes.
    good = records(phase9.V3_CELLS, 1.0)
    flagging = score_set(rows(phase9.V3_CELLS), [ids_answer(["unsupported"] * 3)] * 160, "ids-v2")
    result = phase9.criteria(scored(records(phase9.V3_CELLS, 0.3), flagging, comparator=good))
    assert result["results"]["4_false_alarms_low"] == "fail"


def test_disagreeing_seed_is_inconclusive():
    weak = records(phase9.V3_CELLS, 0.2)
    result = phase9.criteria(scored(records(phase9.V3_CELLS, 0.3), records(phase9.V3_CELLS, 0.9),
                                    seeds={phase9.NEW[2]: weak}))
    assert result["results"]["8_seeds_agree"] == "inconclusive"
    assert result["verdict"] == "inconclusive: keep the release"


def test_style_effect_reports_each_seed():
    table = {}
    for old, new in zip(phase9.MATCHED, phase9.NEW):
        table[old, "v3_sealed"] = records(phase9.V3_CELLS, 0.5)
        table[new, "v3_sealed"] = records(phase9.V3_CELLS, 0.9)
        table[old, "v3_dev_style"] = records(("sections_A_WA",), 0.5)
        table[new, "v3_dev_style"] = records(("sections_A_WA",), 0.9)
    effect = phase9.style_effect(table)
    cut = effect["v3_sealed"]["table"]
    assert set(cut["fully_correct_difference_by_seed"]) == {42, 43, 44}
    assert cut["fully_correct_difference_by_seed"][42] == pytest.approx(0.4)
    assert cut["usable_difference_by_seed"][43] == 0.0
    assert "bootstrap" in cut["seed_42_fully_correct"]
    assert effect["v3_dev_style"]["all_cells"]["fully_correct_difference_by_seed"][44] == pytest.approx(0.4)


def test_constants_are_pinned():
    assert phase9.FAMILIAR == ("table_A_WA", "numbered_A_WA")
    assert phase9.UNFAMILIAR == ("table_B_WB", "numbered_B_WB")
    assert phase9.V2_CELLS == ("A_WA", "A_WB", "B_WA", "B_WB", "style", "mixed")
    assert phase9.V2_WHOLE == ("A_WA", "A_WB", "B_WA", "B_WB", "style")
    assert phase9.MATCHED == ["ids-v2_v2_400_s42", "ids-v2_v2_400_s43", "ids-v2_v2_400_s44"]
    assert phase9.NEW == ["ids-v2_v3_400_s42", "ids-v2_v3_400_s43", "ids-v2_v3_400_s44"]
    assert phase9.CANDIDATE == "ids-v2_v3_400_s42"
    assert phase9.PHASE8_CANDIDATE == "ids-v2_v2_400_s42"
    assert phase9.FALSE_ALARM_COMPARATOR == "copy-v1_v2_400_s42"
    assert phase9.PHASE8_REUSE == {("ids-v2_v2_400_s42", "v2_sealed"), ("release", "v1_test")}


def test_familiar_and_unfamiliar_pools_are_scored_separately():
    # The candidate gains only on unfamiliar cells and ties the release on familiar cells.
    release = records(phase9.V3_CELLS, 0.3)
    candidate = records(phase9.V3_CELLS, {"table_A_WA": 0.3, "numbered_A_WA": 0.3,
                                          "table_B_WB": 0.9, "numbered_B_WB": 0.9})
    result = phase9.criteria(scored(release, candidate))
    details = result["details"]
    unfamiliar = details["pooled_unfamiliar"]["bootstrap"]["metrics"]["fully_correct_rate"]
    familiar = details["familiar"]["bootstrap"]["metrics"]["fully_correct_rate"]
    assert unfamiliar["difference"] == pytest.approx(0.6)
    assert familiar["difference"] == 0.0
    assert result["results"]["1_unfamiliar_gain"] == "pass"


def test_comparator_false_alarm_gives_negative_difference():
    data = rows(["x"], per_cell=2)
    comparator = score_set(data, [ids_answer(["unsupported", "contradicted", "unsupported"]),
                                  ids_answer(LABELS)], "ids-v2")
    candidate = score_set(data, [ids_answer(LABELS)] * 2, "ids-v2")
    result = phase9.shared_false_alarms(comparator, candidate, 200, 1)
    assert result["a"]["false_alarms"] == 1 and result["b"]["false_alarms"] == 0
    assert result["difference"] == -0.5


def test_candidate_silent_case_is_excluded_from_both_sides():
    data = rows(["x"], per_cell=2)
    comparator = score_set(data, [ids_answer(["unsupported"] * 3), ids_answer(LABELS)], "ids-v2")
    candidate = score_set(data, ["not json", ids_answer(LABELS)], "ids-v2")
    result = phase9.shared_false_alarms(comparator, candidate, 200, 1)
    # Row 0 is excluded for both, so the comparator's false alarm there is not counted.
    assert result["sentences"] == 1
    assert result["a"] == {"false_alarms": 0, "supported": 1, "rate": 0.0}
    assert result["b"] == {"false_alarms": 0, "supported": 1, "rate": 0.0}


def test_missing_v1_test_gives_none_not_false():
    table = scored(records(phase9.V3_CELLS, 0.3), records(phase9.V3_CELLS, 0.9))
    del table["release", "v1_test"]
    details = phase9.criteria(table)["details"]
    assert details["v1_test_change"] is None
    assert details["v1_test_drop_needs_discussion"] is None


def test_all_attempts_false_alarm_rate_includes_release():
    result = phase9.criteria(scored(records(phase9.V3_CELLS, 0.3), records(phase9.V3_CELLS, 0.9)))
    rates = result["details"]["all_attempts_false_alarm_rate"]["unfamiliar"]
    assert set(rates) == {"release", "comparator", "candidate"}


def test_score_all_reuses_phase8_replies_and_records_them(tmp_path, monkeypatch):
    data = rows(["A_WA"], per_cell=2)
    new_root, old_root = tmp_path / "new", tmp_path / "old"
    monkeypatch.setattr(phase9, "SETS", {"v2_sealed": "unused", "v3_sealed": "unused"})
    monkeypatch.setattr(phase9, "MODELS", ["ids-v2_v2_400_s42", "release"])
    monkeypatch.setattr(phase9, "ROOT", new_root)
    monkeypatch.setattr(phase9.phase8_generate, "ROOT", old_root)
    monkeypatch.setattr(phase9, "model_spec", lambda name: (None, "ids-v2"))
    # Phase 8 has v2_sealed replies for both; only the candidate pair is on the reuse map.
    for name, seconds in (("ids-v2_v2_400_s42", 1.5), ("release", 1.0)):
        (old_root / name).mkdir(parents=True)
        (old_root / name / "v2_sealed_0.json").write_text(f'{{"seconds": {seconds}}}')
    monkeypatch.setattr(phase9.phase8_generate, "replies",
                        lambda name, set_name: (data, [ids_answer(LABELS)] * 2))
    scored, sets, reused = phase9.score_all()
    assert reused == [["ids-v2_v2_400_s42", "v2_sealed"]]
    assert set(scored) == {("ids-v2_v2_400_s42", "v2_sealed")}
    assert sets["v2_sealed"]["ids-v2_v2_400_s42"]["batched_seconds"] == 1.5


def test_usable_only_difference_is_detected_with_interval_and_mcnemar():
    cells = phase9.V3_CELLS
    left = records(cells, 0.0, invalid={c: 0.2 for c in cells})  # 80% usable, all usable wrong
    right = records(cells, 0.0)  # 100% usable, all wrong
    comparison = phase9.usable_comparison(left, right, 500, 1)
    assert comparison["paired"] == {"both": 128, "only_a": 0, "only_b": 32, "neither": 0}
    assert 0 < comparison["mcnemar"]["p_value"] < 1e-6
    assert comparison["difference"] == pytest.approx(0.2)
    assert comparison["interval"][0] > 0

    table = {}
    for old, new in zip(phase9.MATCHED, phase9.NEW):
        table[old, "v3_sealed"], table[new, "v3_sealed"] = left, right
        table[old, "v3_dev_style"] = records(("sections_A_WA",), 0.0, invalid={"sections_A_WA": 0.2})
        table[new, "v3_dev_style"] = records(("sections_A_WA",), 0.0)
    effect = phase9.style_effect(table)
    for set_name, cuts in effect.items():
        for cut in cuts.values():
            assert cut["usable_range_across_seeds"] == {"min": pytest.approx(0.2), "max": pytest.approx(0.2)}
            assert cut["fully_correct_range_across_seeds"] == {"min": 0.0, "max": 0.0}
            assert cut["seed_42_usable"]["mcnemar"]["p_value"] < 1
            assert cut["seed_42_usable"]["interval"][0] > 0
            assert cut["seed_42_fully_correct"]["mcnemar"]["p_value"] == 1.0


def test_usable_comparison_with_no_difference_has_p_one():
    same = records(phase9.V3_CELLS, 0.5)
    comparison = phase9.usable_comparison(same, same, 100, 1)
    assert comparison["mcnemar"]["p_value"] == 1.0 and comparison["difference"] == 0.0


def run_main(tmp_path, monkeypatch, *, files_ok, manifest_ok=True):
    import hashlib
    import json
    sealed = tmp_path / "sealed.jsonl"
    sealed.write_text("v2")
    train = tmp_path / "train.jsonl"
    train.write_text("train")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"files": {"train.jsonl": hashlib.sha256(
        b"train" if files_ok else b"other").hexdigest()}}))
    monkeypatch.setattr(phase9, "MANIFEST", manifest)
    monkeypatch.setattr(phase9, "SETS", {"v2_sealed": sealed})
    monkeypatch.setattr(phase9, "V2_SEALED_SHA256", hashlib.sha256(b"v2").hexdigest())
    monkeypatch.setattr(phase9, "MANIFEST_SHA256",
                        hashlib.sha256(manifest.read_bytes()).hexdigest() if manifest_ok else "0")
    monkeypatch.setattr(phase9, "ROOT", tmp_path / "gen")
    monkeypatch.setattr(phase9, "PREREGISTRATION", tmp_path / "prereg.md")
    monkeypatch.setattr(phase9, "score_all", lambda: ({}, {}, []))
    output = tmp_path / "out.json"
    phase9.main(output)
    return json.loads(output.read_text())


def test_main_flags_data_that_does_not_match(tmp_path, monkeypatch):
    good = run_main(tmp_path, monkeypatch, files_ok=True)
    assert good["data_matches_preregistration"] == {"matches": True, "mismatches": {}}
    assert "verdict" not in good
    bad = run_main(tmp_path, monkeypatch, files_ok=False)
    assert bad["data_matches_preregistration"]["matches"] is False
    assert str(tmp_path / "train.jsonl") in bad["data_matches_preregistration"]["mismatches"]
    assert "does not match" in bad["verdict"]
    assert run_main(tmp_path, monkeypatch, files_ok=True, manifest_ok=False)[
        "data_matches_preregistration"]["matches"] is False


def test_missing_seed_runs_do_not_block_the_release_verdict(tmp_path, monkeypatch):
    import json
    table = scored(records(phase9.V3_CELLS, 0.3), records(phase9.V3_CELLS, 0.9))
    for name in phase9.MATCHED[1:]:  # never read by criteria
        table.pop((name, "v3_sealed"), None)
    monkeypatch.setattr(phase9, "score_all", lambda: (table, {}, []))
    monkeypatch.setattr(phase9, "SETS", {})
    monkeypatch.setattr(phase9, "MODELS", [])
    monkeypatch.setattr(phase9, "check_data", lambda result: {"matches": True, "mismatches": {}})
    monkeypatch.setattr(phase9, "MANIFEST", tmp_path / "none.json")
    monkeypatch.setattr(phase9, "PREREGISTRATION", tmp_path / "prereg.md")
    output = tmp_path / "o.json"
    phase9.main(output)
    result = json.loads(output.read_text())
    assert "criteria" in result and "style_effect" not in result
