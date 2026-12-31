"""Check the Phase 11 release rules, the re-derived selection and the measured questions on
synthetic scores. No model is loaded."""

import hashlib
import json

import pytest

from groundwork.contract import ids_answer
from groundwork.contract_v4 import sids_answer
from groundwork.evaluation import phase10, phase11, phase11_select
from groundwork.evaluation import phase11_generate as gen
from groundwork.evaluation.common_task import score_set

LABELS = ["supported", "contradicted", "unsupported"]
V5, V2, V4 = phase11.V5_CELLS, phase11.V2_CELLS, phase10.V4_CELLS
NEW = phase11.NEW
CANDIDATE = NEW[0]
REAL_CONCEPT_RULE_COUNTS = phase11.concept_rule_counts
REAL_CHECK_SELECTION = phase11.check_selection


def rows(cells, per_cell=40):
    # IDs follow position, not cell names, so the bootstrap's cluster order is the same for any
    # set of cell names (the equivalence test below relies on this).
    return [{"case_id": f"case-{n:04d}", "patient_id": f"case-{n:04d}", "cell": cell,
             "split": "sealed_test",
             "input": {"source": "Cough for 2 days. Denies fever.",
                       "generated_note": "Cough. Fever. Rash."},
             "labels": LABELS}
            for n, cell in enumerate(c for c in cells for _ in range(per_cell))]


def records(cells, correct_share, *, invalid=None, silent=False, contract="ids-v4"):
    """Records where the first share of each cell is fully correct and the rest all supported."""
    invalid = invalid or {}
    answer = sids_answer if contract == "ids-v4" else ids_answer
    data, replies = rows(cells), []
    for i, row in enumerate(data):
        position = (i % 40) / 40
        share = correct_share[row["cell"]] if isinstance(correct_share, dict) else correct_share
        if silent or position < invalid.get(row["cell"], 0.0):
            replies.append("not json")
        elif position < share:
            replies.append(answer(LABELS))
        else:
            replies.append(answer(["supported"] * 3))
    if contract == "ids-v4":
        return phase11.score(data, replies, "ids-v4")
    return score_set(data, replies, "ids-v2")


def scored(release, candidate, *, seeds=None, comparator=None, v2=None, phase8=None, name=CANDIDATE):
    good = records(V5, 0.9)
    table = {(n, "v5_sealed"): (seeds or {}).get(n, good) for n in NEW}
    table["release", "v5_sealed"] = release
    table[phase11.FALSE_ALARM_COMPARATOR, "v5_sealed"] = comparator or good
    table[name, "v5_sealed"] = candidate
    table[name, "v2_sealed"] = v2 or records(V2, 0.9)
    table[phase11.PHASE8_CANDIDATE, "v2_sealed"] = phase8 or records(V2, 0.9)
    table["release", "v1_test"] = release
    table[name, "v1_test"] = candidate
    return table


@pytest.fixture(autouse=True)
def rule(monkeypatch):
    monkeypatch.setattr(phase11, "concept_rule_counts", lambda: (60, 120))
    monkeypatch.setattr(phase11, "RESAMPLES", 500)
    monkeypatch.setattr(phase10, "concept_rule_counts", lambda: (60, 120))
    monkeypatch.setattr(phase10, "RESAMPLES", 500)  # phase10.compare reads it


def weak_release():
    return records(V5, 0.3)


def seed_share(share):
    """Records whose pooled-unfamiliar fully correct rate is `share`; familiar cells stay 0.9."""
    cells = {c: 0.9 for c in V5}
    cells.update({c: share for c in phase11.UNFAMILIAR})
    return records(V5, cells)


def test_constants_are_pinned():
    assert phase11.SEEDS == (42, 43, 44, 45, 46) == phase11_select.SEEDS
    assert phase11.CHECKPOINTS == phase11_select.CHECKPOINTS == (400, 600, 800, 1000, 1200)
    assert phase11.NEW == [f"ids-v4_v4_1200_s{s}" for s in phase11.SEEDS]
    assert phase11.V5_CELLS == ("bracket_list_A_WA", "bracket_list_D_WD", "inline_list_A_WA",
                                "inline_list_D_WD", "coded_list_A_WA", "coded_list_D_WD")
    assert phase11.FAMILIAR == ("bracket_list_A_WA", "inline_list_A_WA", "coded_list_A_WA")
    assert phase11.UNFAMILIAR == ("bracket_list_D_WD", "inline_list_D_WD", "coded_list_D_WD")
    assert phase11.PHASE10_CANDIDATE == "ids-v3_v4_1200_s42"
    assert phase11.PHASE8_CANDIDATE == "ids-v2_v2_400_s42"
    assert phase11.FALSE_ALARM_COMPARATOR == "copy-v1_v2_400_s42"
    assert phase11.PHASE8_REUSE == {("ids-v2_v2_400_s42", "v2_sealed"), ("release", "v1_test")}
    assert phase11.SEED == phase10.SEED == 20261229
    assert phase11.SEED_SPREAD == 0.15 == phase11.RECALL_SPREAD
    assert phase11.V2_CELLS == phase10.V2_CELLS and phase11.V2_WHOLE == phase10.V2_WHOLE
    assert phase11.V4_TRAIN_SHA256 == phase10.V4_TRAIN_SHA256 == phase11_select.phase11_train.V4_TRAIN_SHA256
    # The v5_sealed models the generator may run are all scored.
    assert gen.FIXED_SEALED_MODELS <= set(phase11.MODELS) and set(NEW) <= set(phase11.MODELS)


def test_resamples_match_phase10_whose_compare_is_reused(monkeypatch):
    monkeypatch.undo()
    assert phase11.RESAMPLES == phase10.RESAMPLES == 10_000
    assert phase11.compare is phase10.compare


def test_all_rules_pass_and_promote_locally_only():
    result = phase11.criteria(scored(weak_release(), records(V5, 0.9)), CANDIDATE)
    assert all(v == "pass" for k, v in result["results"].items() if not k.startswith("9")), result["results"]
    assert result["verdict"] == "promote locally; public release pending hosted parity"
    assert "pending" in result["results"]["9_hosted_parity"]
    assert set(result["results"]) == {
        "1_unfamiliar_gain", "2_familiar_holds", "3_contradictions_hold", "4_false_alarms_low",
        "5_valid_output", "6_no_cell_collapse", "7_beats_concept_rule", "8_seeds_agree",
        "9_hosted_parity", "10_seeds_stable"}


def test_ids_v4_replies_are_translated_and_integer_or_malformed_ids_are_invalid():
    data = rows(["bracket_list_D_WD"], per_cell=1)
    assert phase11.scoring_contract("ids-v4") == "ids-v2"
    assert phase11.scoring_contract("ids-v3") == "ids-v2"
    assert phase11.scoring_contract("copy-v1") == "copy-v1"
    good = phase11.score(data, [sids_answer(LABELS)], "ids-v4")[0]
    assert good["usable"] and good["predicted"] == LABELS and good["contract"] == "ids-v4"
    integer = phase11.score(data, [ids_answer(LABELS)], "ids-v4")[0]  # {"id":1}: an ids-v2 reply
    assert not integer["usable"] and integer["predicted"] == ["missing"] * 3
    assert integer["outcome"] == "invalid" and integer["valid_json"] is True
    assert "sentence ID" in integer["error"]  # the ids-v4 parser's own message is kept
    for bad in ('{"claims":[{"id":"s1","label":"supported"},{"id":"s2","label":"contradicted"},'
                '{"id":"s3","label":"unsupported"}]}',
                sids_answer(LABELS).replace('"S1"', '"S01"'),
                sids_answer(LABELS).replace('"S1"', '"S 1"'),
                sids_answer(LABELS + ["supported"])):
        assert not phase11.score(data, [bad], "ids-v4")[0]["usable"], bad
    broken = phase11.score(data, ["not json"], "ids-v4")[0]
    assert not broken["usable"] and broken["valid_json"] is False
    # ids-v3 replies keep integer ids and are scored as ids-v2.
    assert phase11.score(data, [ids_answer(LABELS)], "ids-v3")[0]["usable"]
    with pytest.raises(ValueError):
        phase11.score(data, [], "ids-v4")


def test_selection_counts_equal_phase11_select_score():
    data = rows(V5[:2], per_cell=4)
    texts = [sids_answer(LABELS), sids_answer(["unsupported"] * 3), "garbage", ids_answer(LABELS)] * 2
    summary = phase11.protocol.summarize(phase11.score(data, texts, "ids-v4"))
    assert (summary["fully_correct"]["count"], summary["false_alarms"]["count"]) == \
        phase11_select.score(data, texts) == (2, 2)


@pytest.mark.parametrize("cell", V5)
def test_rule_5_covers_every_v5_cell(cell):
    candidate = records(V5, 0.9, invalid={cell: 0.05})  # 2 of 40 invalid
    result = phase11.criteria(scored(weak_release(), candidate), CANDIDATE)
    assert result["results"]["5_valid_output"] == "fail"
    valid = result["details"]["valid_output_by_cell"]
    assert valid[f"v5_sealed/{cell}"] == 0.95
    assert set(valid) == {f"v5_sealed/{c}" for c in V5} | {f"v2_sealed/{c}" for c in V2}
    assert result["verdict"] == "do not promote"


@pytest.mark.parametrize("cell", V5)
def test_rule_6_covers_every_v5_cell(cell):
    release = records(V5, {c: 0.9 if c == cell else 0.3 for c in V5})
    candidate = records(V5, {c: 0.8 if c == cell else 0.9 for c in V5})
    result = phase11.criteria(scored(release, candidate), CANDIDATE)
    drops = result["details"]["fully_correct_change_by_cell"]
    assert drops[f"v5_sealed/{cell}"] == pytest.approx(-0.1)
    assert set(drops) == {f"v5_sealed/{c}" for c in V5} | {f"v2_sealed/{c}" for c in phase11.V2_WHOLE}
    assert result["results"]["6_no_cell_collapse"] == "fail"


def test_v2_cell_at_97_5_percent_usable_fails_rule_5():
    v2 = records(V2, 0.9, invalid={"style": 0.025})
    result = phase11.criteria(scored(weak_release(), records(V5, 0.9), v2=v2), CANDIDATE)
    assert result["results"]["5_valid_output"] == "fail"
    assert result["details"]["valid_output_by_cell"]["v2_sealed/style"] == 0.975


def test_rule_10_range_edges():
    candidate = seed_share(0.9)
    # 0.9 vs 0.75: exactly 15 points (6 of 40 notes per cell), allowed. 0.725 is 17.5 points, not.
    ok = phase11.criteria(scored(weak_release(), candidate, seeds={NEW[1]: seed_share(0.75)}), CANDIDATE)
    assert ok["details"]["seed_stability"]["fully_correct_spread"] == 0.15
    assert ok["results"]["10_seeds_stable"] == "pass"
    bad = phase11.criteria(scored(weak_release(), candidate, seeds={NEW[1]: seed_share(0.725)}), CANDIDATE)
    assert bad["results"]["10_seeds_stable"] == "fail"
    assert bad["verdict"] == "do not promote"
    # The spread counts any two seeds, not only against the candidate.
    two = phase11.criteria(scored(weak_release(), candidate, seeds={
        NEW[1]: seed_share(0.8), NEW[2]: seed_share(0.975)}), CANDIDATE)
    assert two["results"]["10_seeds_stable"] == "fail"


def test_rule_10_contradiction_recall_edges():
    candidate = records(V5, 0.9)
    edge = phase11.criteria(scored(weak_release(), candidate, seeds={NEW[1]: records(V5, 0.75)}), CANDIDATE)
    assert edge["details"]["seed_stability"]["recall_gap_to_candidate"][NEW[1]] == 0.15
    assert edge["results"]["10_seeds_stable"] == "pass"
    over = phase11.criteria(scored(weak_release(), candidate, seeds={NEW[1]: records(V5, 0.725)}), CANDIDATE)
    assert over["results"]["10_seeds_stable"] == "fail"


def test_rules_8_and_10_use_the_other_four_seeds_of_a_selected_candidate():
    chosen = NEW[2]  # seed 44 selected
    table = scored(weak_release(), records(V5, 0.9), name=chosen,
                   seeds={NEW[0]: records(V5, 0.2)})
    result = phase11.criteria(table, chosen)
    assert set(result["details"]["other_seed_pooled_unfamiliar"]) == set(NEW) - {chosen}
    assert result["results"]["8_seeds_agree"] == "inconclusive"  # seed 42 is an "other" seed now
    gaps = result["details"]["seed_stability"]["recall_gap_to_candidate"]
    assert gaps[chosen] == 0.0 and gaps[NEW[0]] > 0
    # Seed 42 being weak does not matter once it is fine; the candidate's own score is not "other".
    fine = phase11.criteria(scored(weak_release(), records(V5, 0.9), name=chosen), chosen)
    assert fine["results"]["8_seeds_agree"] == "pass"


def test_rule_7_tie_fails_one_note_above_passes(monkeypatch):
    for baseline, expected in ((108, "fail"), (107, "pass"), (109, "fail")):
        monkeypatch.setattr(phase11, "concept_rule_counts", lambda b=baseline: (b, 120))
        result = phase11.criteria(scored(weak_release(), records(V5, 0.9)), CANDIDATE)
        assert result["results"]["7_beats_concept_rule"] == expected, baseline


def test_concept_rule_counts_come_from_v5_manifest_unfamiliar_cells(tmp_path, monkeypatch):
    cells = {c: {"scored_notes": 100 + i, "concept_rule": {"fully_correct_notes": 10 + i}}
             for i, c in enumerate(V5)}
    manifest = tmp_path / "m.json"
    manifest.write_text(json.dumps({"rule_baselines": {"sealed_test": cells}}))
    monkeypatch.setattr(phase11, "MANIFEST", manifest)
    # D_WD cells are positions 1, 3 and 5.
    assert REAL_CONCEPT_RULE_COUNTS() == (11 + 13 + 15, 101 + 103 + 105)


def test_missing_v1_test_gives_none_not_false():
    table = scored(weak_release(), records(V5, 0.9))
    del table["release", "v1_test"]
    details = phase11.criteria(table, CANDIDATE)["details"]
    assert details["v1_test_change"] is None and details["v1_test_drop_needs_discussion"] is None


# ---- Rules 1-10 are Phase 10's: same inputs (renamed) give the same outcome ----------------

def pools(cells, familiar, unfamiliar, **kwargs):
    shares = {c: familiar for c in cells[0::2]}
    shares.update({c: unfamiliar for c in cells[1::2]})
    return records(cells, shares, contract="ids-v2", **kwargs)


SCENARIOS = {
    "all_pass": lambda c: {"release": records(c, 0.3, contract="ids-v2"),
                           "candidate": records(c, 0.9, contract="ids-v2")},
    "rule_1_fail": lambda c: {"release": pools(c, 0.9, 0.9), "candidate": pools(c, 0.9, 0.5)},
    "rule_1_inconclusive": lambda c: {"release": pools(c, 0.9, 0.5), "candidate": pools(c, 0.9, 0.575)},
    "rules_2_3_inconclusive": lambda c: {"release": pools(c, 0.9, 0.3), "candidate": pools(c, 0.85, 0.9)},
    "rule_4_fail": lambda c: {
        "release": records(c, 0.3, contract="ids-v2"), "comparator": records(c, 1.0, contract="ids-v2"),
        "candidate": score_set(rows(c), [ids_answer(["unsupported"] * 3)] * 240, "ids-v2")},
    "rule_4_inconclusive": lambda c: {"release": records(c, 0.3, contract="ids-v2"),
                                      "candidate": records(c, 0.9, contract="ids-v2"),
                                      "comparator": records(c, 0.9, silent=True, contract="ids-v2")},
    "rule_5_fail": lambda c: {"release": records(c, 0.3, contract="ids-v2"),
                              "candidate": records(c, 0.9, invalid={c[3]: 0.05}, contract="ids-v2")},
    "rule_6_fail": lambda c: {"release": records(c, 0.9, contract="ids-v2"),
                              "candidate": records(c, 0.8, contract="ids-v2")},
    "rule_8_inconclusive": lambda c: {"release": records(c, 0.3, contract="ids-v2"),
                                      "candidate": records(c, 0.9, contract="ids-v2"),
                                      "seeds": {2: records(c, 0.2, contract="ids-v2")}},
    "rule_10_fail": lambda c: {"release": records(c, 0.3, contract="ids-v2"),
                               "candidate": records(c, 0.9, contract="ids-v2"),
                               "seeds": {1: pools(c, 0.9, 0.725)}},
}


def phase_table(roles, cells, set_name, new):
    good = records(cells, 0.9, contract="ids-v2")
    table = {(n, set_name): roles.get("seeds", {}).get(i, good) for i, n in enumerate(new)}
    table["release", set_name] = roles["release"]
    table["copy-v1_v2_400_s42", set_name] = roles.get("comparator", good)
    table[new[0], set_name] = roles["candidate"]
    table[new[0], "v2_sealed"] = records(V2, 0.9, contract="ids-v2")
    table["ids-v2_v2_400_s42", "v2_sealed"] = records(V2, 0.9, contract="ids-v2")
    return table


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_rules_match_phase10_criteria_on_renamed_inputs(scenario):
    old = phase10.criteria(phase_table(SCENARIOS[scenario](V4), V4, "v4_sealed", phase10.NEW))
    new = phase11.criteria(phase_table(SCENARIOS[scenario](V5), V5, "v5_sealed", NEW), CANDIDATE)
    assert new["results"] == old["results"]
    assert new["verdict"] == old["verdict"]
    for key in ("pooled_unfamiliar", "familiar", "shared_false_alarms", "all_attempts_false_alarm_rate",
                "concept_rule_pooled_unfamiliar", "candidate_pooled_unfamiliar",
                "release_pooled_unfamiliar"):
        assert new["details"][key] == old["details"][key], key
    for key in ("valid_output_by_cell", "fully_correct_change_by_cell"):
        assert list(new["details"][key].values()) == list(old["details"][key].values()), key
    old_seeds, new_seeds = old["details"]["seed_stability"], new["details"]["seed_stability"]
    assert new_seeds["fully_correct_spread"] == old_seeds["fully_correct_spread"]
    assert list(new_seeds["recall_gap_to_candidate"].values()) == list(
        old_seeds["recall_gap_to_candidate"].values())


# ---- Selection: re-derived from saved replies, compared with selection.json ---------------

TINY = [{"case_id": f"sel-{i}", "patient_id": f"sel-{i}", "cell": "table_B_WB",
         "input": {"source": "Cough for 2 days. Denies fever.", "generated_note": "Cough. Fever. Rash."},
         "labels": LABELS} for i in range(4)]
# (seed, step) -> correct notes of 4. Seed 44 at step 800 is best; 42 and 43 tie below it.
CORRECT = {(s, c): 1 for s in phase11.SEEDS for c in phase11.CHECKPOINTS}
CORRECT.update({(44, 800): 4, (42, 1000): 3, (43, 600): 3})


def fake_texts(seed, step):
    good, bad = sids_answer(LABELS), sids_answer(["unsupported"] * 3)  # bad: one false alarm
    n = CORRECT[seed, step]
    return [good] * n + [bad] * (len(TINY) - n)


@pytest.fixture
def selection(tmp_path, monkeypatch):
    """Five runs with every checkpoint, then selection.json written by phase11_select.main itself
    from fake replies; phase11 reads the same fake replies."""
    root, output = tmp_path / "adapters", tmp_path / "selection.json"
    for seed in phase11.SEEDS:
        directory = root / f"ids-v4_v4_1200_s{seed}"
        recorded = {}
        for step in phase11.CHECKPOINTS:
            saved = directory / "checkpoints" / str(step)
            saved.mkdir(parents=True)
            (saved / "adapters.safetensors").write_bytes(f"w{seed}-{step}".encode())
            (saved / "adapter_config.json").write_text("{}")
            recorded[str(step)] = {f: sha((saved / f).read_bytes()) for f in gen.ADAPTER_FILES}
        # As phase11_train writes it: checkpoint_sha256[step][file].
        (directory / "train_report.json").write_text(json.dumps(
            {"contract": "ids-v4", "validation_loss_step": 1200,
             "train_file_sha256": phase11.V4_TRAIN_SHA256, "checkpoint_sha256": recorded}))
    missing = set()

    def fake_replies(name, set_name):
        assert set_name == "selection"
        if name in missing:
            raise FileNotFoundError(name)
        seed, step = name.removeprefix("ids-v4_v4_1200_s").split("-c")
        return TINY, fake_texts(int(seed), int(step))

    monkeypatch.setattr(phase11_select, "selection_rows", lambda: TINY)
    monkeypatch.setattr(gen, "replies", fake_replies)
    monkeypatch.setattr(gen, "model_spec", lambda name: (None, "ids-v4"))
    phase11_select.main(root, output)
    monkeypatch.setattr(phase11, "replies", fake_replies)
    monkeypatch.setattr(phase11, "ADAPTERS", root)
    monkeypatch.setattr(phase11, "SELECTION_FILE", output)
    monkeypatch.setattr(phase11, "ROOT", tmp_path / "gen")
    return root, output, missing


def test_candidate_comes_from_the_re_derived_selection(selection):
    check = phase11.check_selection()
    assert check["matches"] is True and check["mismatches"] == {} and check["missing"] == []
    assert check["candidate"] == "ids-v4_v4_1200_s44"  # not pre-named: seed 44 won the selection
    derived = check["derived"]
    assert derived["chosen_step"] == {42: 1000, 43: 600, 44: 800, 45: 1200, 46: 1200}
    assert derived["validation_loss_step"] == {s: 1200 for s in phase11.SEEDS}
    assert derived["checkpoints"]["44-c800"] == {"fully_correct": 4, "false_alarms": 0}
    assert derived["checkpoints"]["42-c400"] == {"fully_correct": 1, "false_alarms": 3}
    assert len(derived["checkpoints"]) == 25 and derived["rows"] == 4


def tamper(output, change):
    saved = json.loads(output.read_text())
    change(saved)
    output.write_text(json.dumps(saved))


TAMPERING = {
    "candidate_seed": lambda s: s.update(candidate_seed=42, candidate="ids-v4_v4_1200_s42"),
    "checkpoints/45-c400": lambda s: s["checkpoints"]["45-c400"].update(false_alarms=0),
    "seeds/43/chosen_step": lambda s: s["seeds"]["43"].update(chosen_step=1200),
    "seeds/43/score": lambda s: s["seeds"]["43"].update(fully_correct=4),
    "seeds/46/validation_loss_step": lambda s: s["seeds"]["46"].update(validation_loss_step=800),
    "seeds/44/adapter_sha256/adapters.safetensors":
        lambda s: s["seeds"]["44"]["adapter_sha256"].update({"adapters.safetensors": "0" * 64}),
    "rows": lambda s: s.update(rows=625),
}


@pytest.mark.parametrize("key", TAMPERING)
def test_a_tampered_selection_json_is_a_mismatch(selection, key):
    _, output, _ = selection
    tamper(output, TAMPERING[key])
    check = phase11.check_selection()
    assert check["matches"] is False and check["candidate"] is None
    assert key in check["mismatches"], check["mismatches"]


def test_a_swapped_top_level_adapter_or_report_step_is_a_mismatch(selection):
    root, _, _ = selection
    (root / "ids-v4_v4_1200_s44" / "adapters.safetensors").write_bytes(b"w44-1200")
    check = phase11.check_selection()
    assert not check["matches"]
    assert "ids-v4_v4_1200_s44/adapters.safetensors" in check["mismatches"]
    (root / "ids-v4_v4_1200_s44" / "adapters.safetensors").write_bytes(b"w44-800")
    assert phase11.check_selection()["matches"]
    (root / "ids-v4_v4_1200_s43" / "train_report.json").write_text(json.dumps({"validation_loss_step": 600}))
    assert "seeds/43/validation_loss_step" in phase11.check_selection()["mismatches"]


def test_a_checkpoint_file_unlike_its_train_report_hash_is_a_mismatch(selection):
    root, _, _ = selection
    # Seed 45's step-400 checkpoint was not chosen, but its replies took part in selection.
    (root / "ids-v4_v4_1200_s45" / "checkpoints" / "400" / "adapter_config.json").write_text('{"x": 1}')
    check = phase11.check_selection()
    assert check["matches"] is False and check["candidate"] is None
    assert list(check["mismatches"]) == ["ids-v4_v4_1200_s45/checkpoints/400/adapter_config.json"]
    report = root / "ids-v4_v4_1200_s42" / "train_report.json"
    saved = json.loads(report.read_text())
    del saved["checkpoint_sha256"]  # a run that recorded no checkpoint hashes cannot be trusted
    report.write_text(json.dumps(saved))
    assert "ids-v4_v4_1200_s42/checkpoints/1200/adapters.safetensors" in phase11.check_selection()["mismatches"]


def write_timing(tmp_path, name, adapter, change=None):
    """A generation timing.json whose files table hashes the adapter as run() records it."""
    files = {str(adapter / f): sha((adapter / f).read_bytes()) for f in gen.ADAPTER_FILES}
    files["base/model.safetensors"] = "base"
    if change:
        files[str(adapter / change)] = "0" * 64
    (tmp_path / "gen" / name).mkdir(parents=True, exist_ok=True)
    (tmp_path / "gen" / name / "timing.json").write_text(json.dumps({"key": "k", "files": files}))


def test_generations_must_come_from_the_selected_and_recorded_adapter_files(selection, tmp_path):
    root, _, _ = selection
    for name in phase11.NEW:
        write_timing(tmp_path, name, root / name)
    for seed in phase11.SEEDS:
        for step in phase11.CHECKPOINTS:
            write_timing(tmp_path, f"ids-v4_v4_1200_s{seed}-c{step}",
                         root / f"ids-v4_v4_1200_s{seed}" / "checkpoints" / str(step))
    assert phase11.check_selection()["matches"] is True
    # The selected run's v5_sealed replies were made from other weights than selection chose.
    write_timing(tmp_path, "ids-v4_v4_1200_s44", root / "ids-v4_v4_1200_s44", change="adapters.safetensors")
    check = phase11.check_selection()
    assert list(check["mismatches"]) == ["ids-v4_v4_1200_s44/timing.json/adapters.safetensors"]
    assert check["candidate"] is None
    write_timing(tmp_path, "ids-v4_v4_1200_s44", root / "ids-v4_v4_1200_s44")
    # A checkpoint's selection replies were made from weights its run did not record.
    write_timing(tmp_path, "ids-v4_v4_1200_s43-c600", root / "ids-v4_v4_1200_s43" / "checkpoints" / "600",
                 change="adapter_config.json")
    assert list(phase11.check_selection()["mismatches"]) == [
        "ids-v4_v4_1200_s43-c600/timing.json/adapter_config.json"]


def test_a_provenance_mismatch_gives_do_not_promote(selection, tmp_path, monkeypatch):
    root, _, _ = selection
    (root / "ids-v4_v4_1200_s46" / "checkpoints" / "800" / "adapters.safetensors").write_bytes(b"other")
    table = scored(weak_release(), records(V5, 0.9), name="ids-v4_v4_1200_s44")
    result = main_with(tmp_path, monkeypatch, table)
    assert result["verdict"] == "do not promote: the selection does not match the saved replies"
    assert "ids-v4_v4_1200_s46/checkpoints/800/adapters.safetensors" in result["selection_check"]["mismatches"]


def test_missing_selection_replies_or_file_never_match(selection, tmp_path, monkeypatch):
    _, output, missing = selection
    missing.add("ids-v4_v4_1200_s45-c600")
    check = phase11.check_selection()
    assert check["matches"] is False and check["derived"] is None
    assert check["missing"] == [["ids-v4_v4_1200_s45-c600", "selection"]]
    missing.clear()
    output.unlink()
    check = phase11.check_selection()
    assert check["matches"] is False and str(output) in check["mismatches"]


def main_with(tmp_path, monkeypatch, table, *, data_ok=True):
    monkeypatch.setattr(phase11, "score_all", lambda: (table, {}, []))
    monkeypatch.setattr(phase11, "SETS", {})
    monkeypatch.setattr(phase11, "MODELS", [])
    monkeypatch.setattr(phase11, "phase10_reference", lambda: {})
    monkeypatch.setattr(phase11, "check_data", lambda result: {
        "matches": data_ok, "mismatches": {} if data_ok else {"x": {}}})
    monkeypatch.setattr(phase11, "MANIFEST", tmp_path / "none.json")
    monkeypatch.setattr(phase11, "PREREGISTRATION", tmp_path / "prereg.md")
    monkeypatch.setattr(phase11, "ROOT", tmp_path / "gen")
    output = tmp_path / "o.json"
    phase11.main(output)
    return json.loads(output.read_text())


def test_main_uses_the_derived_candidate_and_a_tampered_selection_gives_do_not_promote(
        selection, tmp_path, monkeypatch):
    _, output, _ = selection
    chosen = "ids-v4_v4_1200_s44"
    table = scored(weak_release(), records(V5, 0.9), name=chosen)
    table[phase11.PHASE10_CANDIDATE, "v5_sealed"] = records(V5, 0.9, invalid={c: 0.1 for c in V5})
    good = main_with(tmp_path, monkeypatch, table)
    assert good["settings"]["candidate"] == chosen
    assert good["selection_check"]["matches"] is True
    assert good["criteria"]["verdict"] == "promote locally; public release pending hosted parity"
    assert "verdict" not in good
    assert "question_2_s_labels" in good and good["question_3_selection"] is not None

    tamper(output, TAMPERING["candidate_seed"])
    bad = main_with(tmp_path, monkeypatch, table)
    assert bad["verdict"] == "do not promote: the selection does not match the saved replies"
    assert "candidate_seed" in bad["selection_check"]["mismatches"]
    assert "criteria" not in bad and bad["settings"]["candidate"] is None


def test_disagreeing_data_gives_do_not_promote_and_keeps_the_rule_verdict(selection, tmp_path, monkeypatch):
    table = scored(weak_release(), records(V5, 0.9), name="ids-v4_v4_1200_s44")
    result = main_with(tmp_path, monkeypatch, table, data_ok=False)
    assert result["verdict"] == "do not promote: the data does not match the pre-registration"
    assert result["criteria"]["verdict_from_rules"].startswith("promote locally")
    assert result["criteria"]["verdict"] == result["verdict"]


def test_main_without_v5_runs_reports_what_is_missing(selection, tmp_path, monkeypatch):
    result = main_with(tmp_path, monkeypatch, {})
    assert "criteria" not in result and "question_2_s_labels" not in result
    assert "verdict" not in result
    assert result["question_4_stability"]["v5_sealed_pooled_unfamiliar_fully_correct"]["spread"] is None


# ---- Questions 2 to 5 ------------------------------------------------------------------------

def test_question_2_compares_s_labels_with_numbers_per_cut():
    table = {(phase11.PHASE10_CANDIDATE, "v5_sealed"): records(V5, 0.5, invalid={c: 0.2 for c in V5}),
             (CANDIDATE, "v5_sealed"): records(V5, 0.5)}
    effect = phase11.s_labels_effect(table, CANDIDATE)
    assert set(effect) == {"all_cells", "pool_A", "pool_D", "bracket_list", "inline_list", "coded_list"}
    whole = effect["all_cells"]
    assert whole["usable"]["paired"]["only_b"] == 48  # b is the S-label candidate
    assert whole["usable"]["difference"] == pytest.approx(0.2)
    assert "bootstrap" in whole["fully_correct"] and "mcnemar" in whole["fully_correct"]
    assert effect["pool_D"]["usable"]["paired"]["only_b"] == 24
    assert effect["coded_list"]["usable"]["paired"]["only_b"] == 16


def test_question_2_valid_output_per_cell_for_every_seed():
    table = {(NEW[1], "v5_sealed"): records(V5, 0.9, invalid={"coded_list_D_WD": 0.05})}
    valid = phase11.valid_output(table)
    assert set(valid) == set(NEW) and valid[NEW[0]] is None
    assert valid[NEW[1]]["coded_list_D_WD"] == {"count": 38, "of": 40, "rate": 0.95}
    assert set(valid[NEW[1]]) == set(V5)


def test_question_3_compares_selected_and_validation_loss_checkpoints():
    derived = {"chosen_step": {42: 1000, 43: 1200, 44: 1200, 45: 1200, 46: 1200},
               "validation_loss_step": {s: 1200 for s in phase11.SEEDS},
               "checkpoints": {"42-c1000": {"fully_correct": 3, "false_alarms": 1}}}
    table = {(name, "v5_sealed"): seed_share(0.9) for name in NEW}
    # The validation-loss checkpoint flags the first (supported) sentence of every note.
    table["ids-v4_v4_1200_s42-c1200", "v5_sealed"] = phase11.score(
        rows(V5), [sids_answer(["unsupported"] * 3)] * 240, "ids-v4")
    q3 = phase11.selection_effect(table, derived)
    s42, s43 = q3["by_seed"][NEW[0]], q3["by_seed"][NEW[1]]
    assert s42["same_checkpoint"] is False and s42["validation_loss_name"] == "ids-v4_v4_1200_s42-c1200"
    # Of 120 unfamiliar notes: 108 against 0 fully correct; 0 against 120 false alarms.
    assert s42["selected"]["fully_correct"] == {"count": 108, "of": 120, "rate": 0.9}
    assert s42["validation_loss"]["false_alarms"] == {"count": 120, "of": 120, "rate": 1.0}
    assert s42["difference"] == {"fully_correct_count": 108, "fully_correct_rate": 0.9,
                                 "false_alarms_count": -120, "false_alarms_rate": -1.0}
    assert s43["same_checkpoint"] is True and s43["validation_loss_name"] == NEW[1]
    assert s43["difference"] == {"fully_correct_count": 0, "fully_correct_rate": 0.0,
                                 "false_alarms_count": 0, "false_alarms_rate": 0.0}
    spread = q3["seed_spread"]
    assert spread["selected"]["fully_correct"]["spread"] == 0.0
    assert spread["validation_loss"]["fully_correct"]["spread"] == 0.9
    assert spread["validation_loss"]["false_alarms"]["spread"] == 1.0
    assert q3["selection_set_scores"] == derived["checkpoints"]
    # A validation-loss checkpoint that was not run gives None, not a guess.
    del table["ids-v4_v4_1200_s42-c1200", "v5_sealed"]
    q3 = phase11.selection_effect(table, derived)
    assert q3["by_seed"][NEW[0]]["validation_loss"] is None
    assert q3["by_seed"][NEW[0]]["difference"] is None
    assert q3["seed_spread"]["validation_loss"]["fully_correct"]["spread"] is None


def test_question_4_reports_spread_beside_phase10(tmp_path, monkeypatch):
    table = {(name, "v5_sealed"): seed_share(0.5 + 0.025 * i) for i, name in enumerate(NEW)}
    reference = phase11.phase10_reference()  # reads the committed results/phase10.json
    assert reference["spread"] == 0.229333333
    assert set(reference["by_seed"]) == {f"ids-v3_v4_1200_s{s}" for s in phase11.SEEDS}
    q4 = phase11.stability(table, reference)
    block = q4["v5_sealed_pooled_unfamiliar_fully_correct"]
    assert block["spread"] == 0.1 and block["range"]["min"] == pytest.approx(0.5)
    assert q4["phase10_v4_sealed"] == reference
    fake = tmp_path / "phase10.json"
    fake.write_text("{}")
    monkeypatch.setattr(phase11, "PHASE10_RESULTS", fake)
    with pytest.raises(ValueError, match="pinned hash"):
        phase11.phase10_reference()


def test_question_5_old_wording_per_seed_with_gaps():
    table = {(name, "v1_test"): records(V5, 0.5 + 0.1 * (i % 3)) for i, name in enumerate(NEW)}
    del table[NEW[3], "v1_test"]
    q5 = phase11.old_wording(table)
    fully = q5["v1_test_fully_correct"]
    assert fully["by_seed"][NEW[3]] is None and fully["by_seed"][NEW[0]] == pytest.approx(0.5)
    assert fully["range"] == {"min": pytest.approx(0.5), "max": pytest.approx(0.7)}
    assert set(q5["v1_test_contradiction_recall"]["by_seed"]) == set(NEW)


# ---- Scoring every saved reply ---------------------------------------------------------------

def test_score_all_reuses_phase8_replies_and_translates_ids_v4(tmp_path, monkeypatch):
    data = rows(["bracket_list_A_WA"], per_cell=2)
    new_root, old_root = tmp_path / "new", tmp_path / "old"
    monkeypatch.setattr(phase11, "SETS", {"v2_sealed": "unused", "v5_sealed": "unused", "v1_test": "unused"})
    monkeypatch.setattr(phase11, "MODELS", ["ids-v2_v2_400_s42", "release", "ids-v4_v4_1200_s42"])
    monkeypatch.setattr(phase11, "ROOT", new_root)
    monkeypatch.setattr(phase11.phase8_generate, "ROOT", old_root)
    monkeypatch.setattr(phase11, "model_spec",
                        lambda name: (None, "ids-v4" if name.startswith("ids-v4") else "ids-v2"))
    # Phase 8 saved more than the two reused pairs; only those two may be read.
    for name in ("ids-v2_v2_400_s42", "release"):
        for set_name in ("v2_sealed", "v1_test"):
            (old_root / name).mkdir(parents=True, exist_ok=True)
            (old_root / name / f"{set_name}_0.json").write_text('{"seconds": 1.5}')
    monkeypatch.setattr(phase11.phase8_generate, "replies",
                        lambda name, set_name: (data, [ids_answer(LABELS)] * 2))
    for name, set_name, seconds in (("ids-v4_v4_1200_s42", "v5_sealed", 2.0),
                                    ("ids-v4_v4_1200_s42-c400", "selection", 3.0)):
        (new_root / name).mkdir(parents=True)
        (new_root / name / f"{set_name}_0.json").write_text(f'{{"seconds": {seconds}}}')
    monkeypatch.setattr(phase11, "replies",
                        lambda name, set_name: (data, [sids_answer(LABELS), ids_answer(LABELS)]))
    scored_all, sets, reused = phase11.score_all()
    assert reused == [["ids-v2_v2_400_s42", "v2_sealed"], ["release", "v1_test"]]
    assert set(scored_all) == {("ids-v2_v2_400_s42", "v2_sealed"), ("release", "v1_test"),
                               ("ids-v4_v4_1200_s42", "v5_sealed"),
                               ("ids-v4_v4_1200_s42-c400", "selection")}
    assert sets["v1_test"]["release"]["batched_seconds"] == 1.5
    v5 = scored_all["ids-v4_v4_1200_s42", "v5_sealed"]
    assert v5[0]["usable"] and not v5[1]["usable"]  # an integer-id reply is invalid under ids-v4
    assert sets["selection"]["ids-v4_v4_1200_s42-c400"]["batched_seconds"] == 3.0
    assert sets["v5_sealed"]["ids-v4_v4_1200_s42"]["common_task"]["all"]["usable"]["count"] == 1


# ---- Data checks -----------------------------------------------------------------------------

def sha(data):
    return hashlib.sha256(data).hexdigest()


def check_main(tmp_path, monkeypatch, *, files_ok=True, manifest_ok=True, prereg_ok=True):
    for version, files in (("v5", {"sealed/test.jsonl": b"sealed"}), ("v4", {"train.jsonl": b"train"}),
                           ("v3", {"sealed/test.jsonl": b"v3"})):
        directory = tmp_path / version
        (directory / "sealed").mkdir(parents=True, exist_ok=True)
        table = {}
        for name, content in files.items():
            (directory / name).write_bytes(content)
            table[name] = sha(content if files_ok or version != "v5" else b"other")
        (directory / "manifest.json").write_text(json.dumps({"files": table}))
    monkeypatch.setattr(phase11, "MANIFEST", tmp_path / "v5" / "manifest.json")
    monkeypatch.setattr(phase11, "V4_MANIFEST", tmp_path / "v4" / "manifest.json")
    monkeypatch.setattr(phase11, "V3_MANIFEST", tmp_path / "v3" / "manifest.json")
    monkeypatch.setattr(phase11, "MANIFEST_SHA256",
                        sha((tmp_path / "v5" / "manifest.json").read_bytes()) if manifest_ok else "0")
    monkeypatch.setattr(phase11, "V4_MANIFEST_SHA256", sha((tmp_path / "v4" / "manifest.json").read_bytes()))
    monkeypatch.setattr(phase11, "V3_MANIFEST_SHA256", sha((tmp_path / "v3" / "manifest.json").read_bytes()))
    sets = {}
    for name, content in (("v2_sealed", b"v2"), ("v1_test", b"v1"), ("v1_ood", b"ood")):
        sets[name] = tmp_path / f"{name}.jsonl"
        sets[name].write_bytes(content)
    monkeypatch.setattr(phase11, "SETS", sets)
    monkeypatch.setattr(phase11, "V2_SEALED_SHA256", sha(b"v2"))
    monkeypatch.setattr(phase11, "V1_TEST_SHA256", sha(b"v1"))
    monkeypatch.setattr(phase11, "V1_OOD_SHA256", sha(b"ood"))
    monkeypatch.setattr(phase11, "phase10_reference", lambda: {})
    monkeypatch.setattr(phase11, "ROOT", tmp_path / "gen")
    monkeypatch.setattr(phase11, "ADAPTERS", tmp_path / "adapters")
    monkeypatch.setattr(phase11, "PREREGISTRATION", tmp_path / "prereg.md")
    monkeypatch.setattr(phase11, "preregistered", lambda path: prereg_ok)
    monkeypatch.setattr(phase11, "score_all", lambda: ({}, {}, []))
    monkeypatch.setattr(phase11, "check_selection", lambda: {
        "matches": True, "mismatches": {}, "missing": [], "derived": None, "candidate": None})
    output = tmp_path / "out.json"
    phase11.main(output)
    return json.loads(output.read_text())


def test_main_flags_data_that_does_not_match(tmp_path, monkeypatch):
    good = check_main(tmp_path, monkeypatch)
    assert good["data_matches_preregistration"] == {"matches": True, "mismatches": {}}
    assert "verdict" not in good
    bad = check_main(tmp_path, monkeypatch, files_ok=False)
    assert str(tmp_path / "v5" / "sealed" / "test.jsonl") in bad["data_matches_preregistration"]["mismatches"]
    assert bad["verdict"] == "do not promote: the data does not match the pre-registration"
    pin = check_main(tmp_path, monkeypatch, manifest_ok=False)["data_matches_preregistration"]
    assert str(tmp_path / "v5" / "manifest.json") in pin["mismatches"]
    unregistered = check_main(tmp_path, monkeypatch, prereg_ok=False)["data_matches_preregistration"]
    assert unregistered["mismatches"] == {str(tmp_path / "prereg.md"): {
        "expected": "committed with no local changes", "actual": None}}
    for pin_name, path in (("V1_TEST_SHA256", tmp_path / "v1_test.jsonl"),
                           ("V1_OOD_SHA256", tmp_path / "v1_ood.jsonl"),
                           ("V2_SEALED_SHA256", tmp_path / "v2_sealed.jsonl"),
                           ("V4_MANIFEST_SHA256", tmp_path / "v4" / "manifest.json"),
                           ("V3_MANIFEST_SHA256", tmp_path / "v3" / "manifest.json")):
        with monkeypatch.context() as patch:
            patch.setattr(phase11, pin_name, "0")
            result = phase11.check_data({"manifest_sha256": phase11.MANIFEST_SHA256})
            assert str(path) in result["mismatches"], pin_name


def test_a_run_trained_on_other_data_gives_do_not_promote(tmp_path, monkeypatch):
    adapters = tmp_path / "adapters"
    for name, train_hash in ((NEW[0], phase11.V4_TRAIN_SHA256), (NEW[3], "0" * 64)):
        (adapters / name).mkdir(parents=True)
        (adapters / name / "train_report.json").write_text(json.dumps({"train_file_sha256": train_hash}))
    result = check_main(tmp_path, monkeypatch)
    report = str(adapters / NEW[3] / "train_report.json")
    assert result["data_matches_preregistration"]["mismatches"] == {
        report: {"expected": phase11.V4_TRAIN_SHA256, "actual": "0" * 64}}
    assert "does not match" in result["verdict"]


def test_pinned_hashes_reuse_the_phase10_pins():
    assert phase11.V4_MANIFEST_SHA256 == phase10.MANIFEST_SHA256
    assert phase11.V3_MANIFEST_SHA256 == phase10.V3_MANIFEST_SHA256
    assert phase11.V2_SEALED_SHA256 == phase10.V2_SEALED_SHA256
    assert phase11.V1_TEST_SHA256 == phase10.V1_TEST_SHA256
    assert phase11.V1_OOD_SHA256 == phase10.V1_OOD_SHA256
    assert phase11.MANIFEST_SHA256 is gen.MANIFEST_SHA256
