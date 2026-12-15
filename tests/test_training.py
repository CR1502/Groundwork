"""Check conversation formatting and separation of the training split."""

import json

import pytest
from pydantic import ValidationError

from groundwork.training.prepare import make_conversation, prepare_training_data


@pytest.fixture
def row():
    return {
        "patient_id": "patient-0001",
        "input": {"source": "No fever.", "generated_note": "Fever."},
        "output": {
            "status": "requires_review",
            "unsupported_claims": [],
            "contradicted_claims": [{"claim": "Fever.", "source_says": "No fever."}],
            "supported_claims": [],
            "confidence": "high",
        },
    }


def test_conversation_keeps_answer_separate(row):
    conversation = make_conversation(row)
    system, user, assistant = conversation["messages"]
    assert system["role"] == "system"
    assert user == {"role": "user", "content": "Source: No fever.\nGenerated note: Fever."}
    assert assistant["role"] == "assistant"
    assert json.loads(assistant["content"]) == row["output"]
    assert row["patient_id"] not in json.dumps(conversation)


def test_only_training_rows_are_converted_once(tmp_path, row):
    (tmp_path / "train.jsonl").write_text(json.dumps(row) + "\n")
    (tmp_path / "validation.jsonl").write_text("excluded")
    (tmp_path / "test.jsonl").write_text("excluded")
    prepare_training_data(tmp_path)
    prepare_training_data(tmp_path)
    lines = (tmp_path / "train_sft.jsonl").read_text().splitlines()
    assert [json.loads(line) for line in lines] == [make_conversation(row)]


def test_inconsistent_status_rejected(row):
    row["output"]["status"] = "ok"
    with pytest.raises(ValidationError, match="requires_review"):
        make_conversation(row)
