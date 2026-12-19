"""Check matched comparisons, confidence calibration and note-style controls."""

import json
from random import Random

import pytest

from groundwork.data.generate import generate_patients
from groundwork.data.inject_errors import make_examples
from groundwork.evaluation.benchmark import quality
from groundwork.evaluation.phase6 import calibration, confidence, load_batches, paired
from groundwork.evaluation.phase6_generate import batch_key, rephrase


def examples():
    rng = Random(7)
    patient = next(generate_patients(1, rng, ood=True))
    return list(make_examples(patient, rng))


def test_rephrase_changes_note_style_only():
    for row in examples():
        result = rephrase(row)
        assert row["input"]["source"] == result["input"]["source"]
        assert "Presenting concern:" in row["input"]["generated_note"]
        assert "The patient reports" in result["input"]["generated_note"]
        assert result["output"]["status"] == row["output"]["status"]
        for field in ("supported_claims", "unsupported_claims", "contradicted_claims"):
            assert len(result["output"][field]) == len(row["output"][field])


def test_confidence_counts_copy_failures_and_excludes_bad_schema():
    row = examples()[0]
    rows = [row] * 3
    records = [{"reply": json.dumps(row["output"])},
               {"reply": json.dumps(rephrase(row)["output"])}, {"reply": "{}"}]
    scores, hits = quality(rows, records)
    bins, copied = confidence(rows, records, hits)
    assert bins["high"] == {"correct": 1, "notes": 2, "accuracy": 0.5}
    assert scores["end_to_end_accuracy"] == 1 / 3
    assert copied == 3
    result = calibration(bins, {**bins, "high": {"accuracy": 0.75}})
    assert result == {"mapped_notes": 2, "brier": 0.3125, "expected_calibration_error": 0.25}
    assert calibration(bins, {**bins, "high": {"accuracy": None}})["brier"] is None


def test_paired_comparison_preserves_overlap():
    assert paired({0, 1}, {1, 2, 3}, 5) == {
        "both_correct": 1, "left_only": 1, "right_only": 2, "both_wrong": 1,
        "right_minus_left_points": 20,
    }


def test_batch_identity_and_input_order(tmp_path):
    rows = examples()
    batch = {"key": "run", "rows": batch_key(rows), "texts": ["{}"] * 4,
             "seconds": 2, "peak": 10}
    (tmp_path / "ood_0.json").write_text(json.dumps(batch))
    replies, seconds, peak = load_batches(tmp_path, "run", "ood", rows)
    assert (len(replies), seconds, peak) == (4, 2, 10)
    with pytest.raises(ValueError):
        load_batches(tmp_path, "run", "ood", rows[::-1])
    with pytest.raises(ValueError):
        load_batches(tmp_path, "other", "ood", rows)
