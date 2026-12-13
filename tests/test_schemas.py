"""Check the note contract and the five synthetic examples."""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from groundwork.schemas import NoteInput, NoteOutput


def test_hand_labeled_examples():
    path = Path(__file__).parents[1] / "data/examples/hand_labeled.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 5

    for line in lines:
        example = json.loads(line)
        NoteInput.model_validate(example["input"])
        NoteOutput.model_validate(example["output"])


@pytest.mark.parametrize("field", ["source", "generated_note"])
def test_blank_input(field):
    data = {"source": "No fever.", "generated_note": "No fever."}
    data[field] = "  "
    with pytest.raises(ValidationError, match=field):
        NoteInput.model_validate(data)


@pytest.mark.parametrize(
    "changes, error",
    [
        ({"confidence": "extremely high"}, "confidence"),
        ({"extra_field": True}, "extra_field"),
        ({"supported_claims": [" "]}, "supported_claims"),
        ({"unsupported_claims": [{"claim": "Cough."}]}, "reason"),
        ({"contradicted_claims": [{"claim": "Fever."}]}, "source_says"),
        ({"status": "requires_review"}, "Expected status 'ok'"),
        (
            {"unsupported_claims": [{"claim": "Cough.", "reason": "No mention."}]},
            "Expected status 'requires_review'",
        ),
        (
            {"contradicted_claims": [{"claim": "Fever.", "source_says": "No fever."}]},
            "Expected status 'requires_review'",
        ),
    ],
)
def test_invalid_output(changes, error):
    data = {
        "status": "ok",
        "unsupported_claims": [],
        "contradicted_claims": [],
        "supported_claims": ["No fever."],
        "confidence": "high",
    }
    data.update(changes)
    with pytest.raises(ValidationError, match=error):
        NoteOutput.model_validate(data)
