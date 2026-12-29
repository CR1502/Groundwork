"""Check that the pre-registered criteria produce the right verdicts on synthetic scores."""

import pytest

from groundwork.contract import ids_answer
from groundwork.evaluation import phase8
from groundwork.evaluation.common_task import score_set

CELLS = ("A_WA", "A_WB", "B_WA", "B_WB", "style")
LABELS = ["supported", "contradicted", "unsupported"]


def rows(per_cell=40):
    result = []
    for cell in CELLS:
        for i in range(per_cell):
            case = f"v2-sealed-{cell}-{i:03d}"
            result.append({"case_id": case, "patient_id": case, "cell": cell, "split": "sealed_test",
                           "input": {"source": "Cough for 2 days. Denies fever.",
                                     "generated_note": "Cough. Fever. Rash."},
                           "labels": LABELS})
    return result


def records(correct_share, *, invalid=0.0):
    """ids-v2 records where the first share of each cell is fully correct."""
    data = rows()
    replies = []
    for i, _ in enumerate(data):
        position = (i % 40) / 40
        if position < invalid:
            replies.append("not json")
        elif position < correct_share:
            replies.append(ids_answer(LABELS))
        else:
            replies.append(ids_answer(["supported"] * 3))
    return score_set(data, replies, "ids-v2")


def scored(release, candidate, seeds=None):
    table = {(name, "v2_sealed"): release for name in phase8.MODELS}
    table.update({(name, "v1_test"): release for name in phase8.MODELS})
    table[phase8.CANDIDATE, "v2_sealed"] = candidate
    table[phase8.CANDIDATE, "v1_test"] = candidate
    for seed, records_ in (seeds or {}).items():
        table[phase8.run_name("v2", "ids-v2", 400, seed), "v2_sealed"] = records_
    return table


@pytest.fixture(autouse=True)
def rule(monkeypatch):
    monkeypatch.setattr(phase8, "concept_rule_unfamiliar", lambda: [0.5, 0.5, 0.5])
    monkeypatch.setattr(phase8, "RESAMPLES", 500)


def test_clear_improvement_promotes_locally_only():
    better = records(0.9)
    result = phase8.criteria(scored(records(0.3), better, {43: better, 44: better}))
    assert all(v == "pass" for k, v in result["results"].items() if not k.startswith("9"))
    assert result["verdict"].startswith("promote locally")
    assert "pending" in result["results"]["9_hosted_parity"]


def test_small_gain_with_wide_interval_is_inconclusive():
    result = phase8.criteria(scored(records(0.4), records(0.475), {43: records(0.5), 44: records(0.5)}))
    assert result["results"]["1_unfamiliar_gain"] == "inconclusive"
    assert result["results"]["7_beats_concept_rule"] == "fail"  # 0.475 is below the 0.5 rule.
    assert result["verdict"] == "do not promote"


def test_v1_test_change_is_reported():
    result = phase8.criteria(scored(records(0.9), records(0.3)))
    assert result["details"]["v1_test_drop_needs_discussion"] is True


def test_worse_candidate_is_not_promoted():
    result = phase8.criteria(scored(records(0.9), records(0.3)))
    assert result["results"]["1_unfamiliar_gain"] == "fail"
    assert result["verdict"] == "do not promote"


def test_invalid_replies_fail_valid_output_rule():
    better = records(0.95, invalid=0.05)
    result = phase8.criteria(scored(records(0.3), better, {43: better, 44: better}))
    assert result["results"]["5_valid_output"] == "fail"


def test_disagreeing_seed_makes_the_result_inconclusive():
    result = phase8.criteria(scored(records(0.3), records(0.9), {43: records(0.9), 44: records(0.2)}))
    assert result["results"]["8_seeds_agree"] == "inconclusive"
    assert result["verdict"] == "inconclusive: keep the release"


def test_shared_accuracy_ignores_missing_labels():
    good, bad = records(1.0), records(0.0, invalid=0.5)
    counts = phase8.shared_accuracy(good, bad)
    assert counts["sentences"] == 3 * len(good) // 2
    assert counts["a_rate"] == 1.0
