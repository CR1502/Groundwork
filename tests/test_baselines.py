"""Test both baselines on small synthetic inputs."""

import json
from unittest.mock import Mock

import pytest

from groundwork.baselines import judge

from groundwork.baselines.overlap import choose_threshold, evaluate, overlap, score_file
from groundwork.data.split import build_dataset
from groundwork.local_model import chat_request
from groundwork.schemas import NoteInput


def test_overlap_ignores_case_punctuation_and_duplicates():
    assert overlap("Patient reports fever.", "patient reports nausea, nausea!") == 2 / 3
    assert overlap("No cough.", "Cough.") == 1
    assert overlap("No cough.", "Fever.") == 0
    with pytest.raises(ValueError):
        overlap("No cough.", "...")


def test_only_scores_below_threshold_are_flagged():
    scores = [(0.1, True), (0.2, False), (0.5, True), (0.6, False)]
    result = evaluate(scores, threshold=0.5)
    assert result["tp"] == result["fp"] == result["fn"] == result["tn"] == 1


def test_threshold_ties_use_lowest_cutoff():
    assert choose_threshold([(0.5, True), (0.9, False)]) == 0.55


def test_both_error_types_count_as_positive(tmp_path):
    build_dataset(tmp_path)
    scores = score_file(tmp_path / "splits/validation.jsonl")
    assert len(scores) == 1200
    assert sum(is_error for score, is_error in scores) == 400


def test_local_model_settings():
    request = chat_request("gemma4:12b", "Check this note.")
    assert request["think"] is False
    assert request["options"]["temperature"] == 0
    assert "status" in request["format"]["required"]
    qwen = chat_request("Qwen3-1.7B", "Check this note.")
    assert qwen["messages"][0]["content"].endswith("/no_think")


def test_judge_scores_flags_and_reuses_cache(tmp_path, monkeypatch):
    row = {
        "patient_id": "synthetic",
        "input": {"source": "No cough.", "generated_note": "Cough. Fever."},
        "output": {
            "status": "requires_review",
            "supported_claims": [],
            "unsupported_claims": [{"claim": "Fever.", "reason": "Missing."}],
            "contradicted_claims": [{"claim": "Cough.", "source_says": "No cough."}],
            "confidence": "high",
        },
    }
    reply = dict(row["output"], contradicted_claims=[], supported_claims=["Cough."])
    mock_chat = Mock(return_value=json.dumps(reply))
    monkeypatch.setattr(judge, "chat", mock_chat)
    results = judge.benchmark([row], tmp_path)
    assert results["scorable_notes"] == 1
    assert results["metrics_on_scorable_notes"]["recall"] == 0.5
    assert judge.benchmark([row], tmp_path) == results
    mock_chat.assert_called_once()
    assert "Missing." not in mock_chat.call_args.args[0]["messages"][0]["content"]


@pytest.mark.parametrize("claims", [["Cough."], ["Cough.", "Cough."], ["Cough.", "Cold."]])
def test_reject_incomplete_duplicate_or_changed_claims(claims):
    note = NoteInput(source="Cough and fever.", generated_note="Cough. Fever.")
    reply = {
        "status": "ok",
        "supported_claims": claims,
        "unsupported_claims": [],
        "contradicted_claims": [],
        "confidence": "high",
    }
    with pytest.raises(ValueError, match="Missing, repeated or rewritten"):
        judge.check_reply(note, json.dumps(reply))


def test_invalid_json_is_reported_not_scored(tmp_path, monkeypatch):
    monkeypatch.setattr(judge, "chat", Mock(return_value="invalid"))
    row = {"patient_id": "sample", "input": {"source": "Cough.", "generated_note": "Cough."}}
    result = judge.benchmark([row], tmp_path)
    assert result["schema_valid_notes"] == result["scorable_notes"] == 0
    assert result["metrics_on_scorable_notes"] is None


def test_small_models_use_separate_predictions(tmp_path, monkeypatch):
    note = NoteInput(source="Cough.", generated_note="Cough.")
    mock_chat = Mock(side_effect=["first", "second"])
    monkeypatch.setattr(judge, "chat", mock_chat)
    for name, reply in [("smollm2", "first"), ("qwen3", "second")]:
        model = judge.MODELS[name]
        assert judge.predict(note, tmp_path, model)["reply"] == reply
        payload = mock_chat.call_args.args[0]
        assert payload["model"] == model
        prompt = payload["messages"][0]["content"]
        assert prompt.endswith("/no_think") == (name == "qwen3")
    assert mock_chat.call_count == 2
