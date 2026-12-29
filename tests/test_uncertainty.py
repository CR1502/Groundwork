"""Check paired comparisons, the cluster bootstrap and the exact McNemar test."""

import pytest

from groundwork.evaluation.uncertainty import bootstrap, compare, mcnemar, paired_outcomes


def scored(outcomes, patients=None):
    """One record per note; True means the note is fully correct."""
    records = []
    for index, correct in enumerate(outcomes):
        patient = patients[index] if patients else f"p{index}"
        gold = ["supported", "contradicted"]
        predicted = gold if correct else ["unsupported", "supported"]
        records.append({"case_id": patient, "patient_id": patient, "row_index": index,
                        "gold": gold, "predicted": predicted})
    return records


def test_paired_outcomes_and_mcnemar():
    a = scored([True, True, False, False, True, False])
    b = scored([True, False, True, True, True, True])
    assert paired_outcomes(a, b) == {"both_correct": 2, "only_a_correct": 1,
                                     "only_b_correct": 3, "neither_correct": 0}
    result = mcnemar(a, b)
    assert result["applicable"] and result["discordant"] == 4
    assert result["p_value"] == pytest.approx(0.625)  # 2 * (1 + 4) / 16
    assert mcnemar(a, a)["p_value"] == 1.0


def test_mcnemar_needs_one_note_per_cluster():
    a = scored([True, False], ["p1", "p1"])
    assert mcnemar(a, a)["applicable"] is False


def test_bootstrap_is_seeded_and_clustered():
    a = scored([True, False] * 10)
    b = scored([True, True] * 10)
    first = bootstrap(a, b, resamples=500, seed=3)
    assert first == bootstrap(a, b, resamples=500, seed=3)
    fully = first["metrics"]["fully_correct_rate"]
    assert fully["a"] == 0.5 and fully["b"] == 1.0 and fully["difference"] == 0.5
    low, high = fully["interval"]
    assert 0 < low <= 0.5 <= high <= 1
    alarms = first["metrics"]["false_alarm_rate"]
    assert alarms["a"] == 0.5 and alarms["b"] == 0.0
    clustered = bootstrap(scored([True, False] * 10, [f"p{i // 2}" for i in range(20)]),
                          scored([True, True] * 10, [f"p{i // 2}" for i in range(20)]),
                          resamples=200, seed=3)
    assert clustered["clusters"] == 10
    # Each cluster holds one right and one wrong note for A, so A never varies.
    assert clustered["metrics"]["fully_correct_rate"]["interval"] == [0.5, 0.5]


def test_misaligned_systems_raise():
    with pytest.raises(ValueError):
        compare(scored([True]), scored([True, False]), resamples=10)
    other = scored([True])
    other[0]["case_id"] = "elsewhere"
    with pytest.raises(ValueError):
        paired_outcomes(scored([True]), other)
