"""Test paired scoring without loading model weights."""

import json

import pytest

from groundwork.evaluation.compare import compare


def example(patient):
    return {
        "patient_id": patient,
        "input": {"source": "No cough.", "generated_note": "Cough."},
        "output": {
            "status": "requires_review",
            "supported_claims": [],
            "unsupported_claims": [],
            "contradicted_claims": [{"claim": "Cough.", "source_says": "No cough."}],
            "confidence": "high",
        },
    }


def test_shared_scores_use_only_matched_patients():
    rows = [example("A"), example("B")]
    correct = json.dumps(rows[0]["output"])
    missed = json.dumps(dict(rows[0]["output"], status="ok",
                             supported_claims=["Cough."], contradicted_claims=[]))
    records = [
        {"version": "original", "patient_id": "A", "reply": missed},
        {"version": "original", "patient_id": "B", "reply": "{}"},
        {"version": "lora", "patient_id": "B", "reply": missed},
        {"version": "lora", "patient_id": "A", "reply": correct},
    ]
    result = compare(rows, records)
    assert result["original"]["valid_json"] == 2
    assert result["original"]["valid_schema"] == 1
    assert result["shared"]["patient_ids"] == ["A"]
    assert result["shared"]["original"]["precision"] is None
    assert result["shared"]["original"]["f1"] == 0
    assert result["shared"]["lora"]["f1"] == 1
    assert result["lora"]["metrics_on_scorable_notes"]["recall"] == 0.5


def test_no_shared_notes_means_no_paired_scores():
    row = example("A")
    records = [
        {"version": "original", "patient_id": "A", "reply": "invalid"},
        {"version": "lora", "patient_id": "A", "reply": json.dumps(row["output"])},
    ]
    result = compare([row], records)
    assert result["original"]["valid_json"] == 0
    assert result["shared"] == {"patient_ids": [], "original": None, "lora": None}
    with pytest.raises(ValueError, match="one prediction"):
        compare([row], records[:1])


def test_extended_comparison_records_step_count():
    row = example("A")
    records = [
        {"version": version, "patient_id": "A", "reply": json.dumps(row["output"])}
        for version in ("original", "lora")
    ]
    result = compare([row], records, steps=200)
    assert result["adapter_steps"] == 200
    assert result["shared"]["lora"]["f1"] == 1
