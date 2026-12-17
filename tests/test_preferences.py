"""Verify preference pairs without loading a model."""

import json
from random import Random

import pytest

from groundwork.data.generate import generate_patients
from groundwork.data.inject_errors import make_examples
from groundwork.evaluation.qwen_comparison import categories
from groundwork.schemas import NoteOutput
from groundwork.training.preferences import MISTAKES, make_pair, prepare_preferences
from groundwork.training.prepare import make_conversation


def examples():
    rng = Random(10)
    return list(make_examples(next(generate_patients(1, rng)), rng))


@pytest.mark.parametrize("mistake", MISTAKES)
def test_one_mistake_per_pair(mistake):
    rng = Random(7)
    for row in examples():
        original = make_conversation(row)["messages"]
        pair = make_pair(row, mistake, rng)
        assert pair["prompt"] == original[:2]
        assert pair["chosen"] == original[2]["content"]
        assert make_conversation(row)["messages"] == original
        gold = categories(NoteOutput.model_validate_json(pair["chosen"]))
        other = categories(NoteOutput.model_validate_json(pair["rejected"]))
        assert len(gold.items() - other.items()) == 1
        if mistake == "missing":
            assert other.items() < gold.items()
        elif mistake == "rewritten":
            assert len(other) == len(gold)
            old, label = next(iter(gold.items() - other.items()))
            new, new_label = next(iter(other.items() - gold.items()))
            assert label == new_label
            assert new.endswith(old.removeprefix("The patient "))
            assert new != old
        else:
            assert gold.keys() == other.keys()


def test_training_only_and_repeatable(tmp_path):
    train = tmp_path / "train.jsonl"
    train.write_text("".join(json.dumps(row) + "\n" for row in examples()))
    (tmp_path / "test.jsonl").write_text("excluded")
    (tmp_path / "validation.jsonl").write_text("excluded")
    prepare_preferences(tmp_path)
    output = tmp_path / "train_dpo.jsonl"
    first = output.read_text()
    prepare_preferences(tmp_path)
    assert output.read_text() == first
    assert [json.loads(line)["mistake"] for line in first.splitlines()] == [*MISTAKES, "rewritten"]


def test_bad_label_does_not_replace_previous_pairs(tmp_path):
    row = examples()[0]
    row["output"]["supported_claims"].pop()
    (tmp_path / "train.jsonl").write_text(json.dumps(row))
    destination = tmp_path / "train_dpo.jsonl"
    destination.write_text("previous")
    with pytest.raises(ValueError, match="Missing"):
        prepare_preferences(tmp_path)
    assert destination.read_text() == "previous"
