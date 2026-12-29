"""Check the unofficial OOD sentence alignment and the reproduction of official counts."""

import json
from pathlib import Path

import pytest

from groundwork.evaluation import failure_analysis
from groundwork.evaluation.failure_analysis import align, diagnose, extra_kind, parse, vocabulary

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ("Age 47. Presenting concern: itching. Duration: 4 days. "
          "Also present: skin rash. Absent: joint pain.")
SYMPTOMS = vocabulary([SOURCE, "Also present: dry skin. Present: wrist stiffness."])


def outcome(sentence, claims):
    return align(sentence, claims, SYMPTOMS)[0][0]["outcome"]


def test_vocabulary_and_parse():
    assert SYMPTOMS == ["wrist stiffness", "joint pain", "skin rash", "dry skin", "itching"]
    assert parse("Absent: joint pain.", SYMPTOMS) == {
        "symptom": "joint pain", "negated": True, "days": None}
    assert parse("The patient has joint pain for 1 day.", SYMPTOMS)["days"] == 1


def test_sentence_outcomes():
    assert outcome("Absent: joint pain.", ["Absent: joint pain."]) == "verbatim"
    assert outcome("Absent: joint pain.", ["The patient denies joint pain."]) == "reworded_meaning_kept"
    assert outcome("Present: joint pain.", ["The patient denies joint pain."]) == "polarity_reversed"
    assert outcome("Presenting concern: itching for 1 day.",
                   ["The patient reports itching for 1 day."]) == "reworded_meaning_kept"
    assert outcome("Presenting concern: itching for 1 day.",
                   ["The patient reports itching for 2 days."]) == "duration_changed"
    assert outcome("Absent: itching.", ["The patient does not itch."]) == "uncertain"
    assert outcome("Absent: itching.", ["The patient denies joint pain."]) == "missing"


def test_duplicate_claims_are_uncertain_and_consumed():
    aligned, left = align("Absent: joint pain.", [
        "The patient denies joint pain.", "The patient has joint pain.", "Age 47."], SYMPTOMS)
    assert aligned[0]["outcome"] == "uncertain"
    assert left == ["Age 47."]


def test_extra_claim_kinds():
    note = "Presenting concern: itching for 4 days. Absent: joint pain."
    assert extra_kind("The patient is 47 years old.", SOURCE, note, SYMPTOMS) == "age_from_source"
    assert extra_kind("Age 47.", SOURCE, note, SYMPTOMS) == "age_from_source"
    assert extra_kind("The patient presents skin rash.", SOURCE, note, SYMPTOMS) == (
        "source_symptom_not_in_draft")
    assert extra_kind("The skin is dry.", SOURCE, note, SYMPTOMS) == "near_miss_form"
    assert extra_kind("4 days.", SOURCE, note, SYMPTOMS) == "duration_only"
    assert extra_kind("The patient presents dry skin.", SOURCE, note, SYMPTOMS) == "other"


def test_hidden_contradiction_is_reported():
    row = {"input": {"source": SOURCE, "generated_note": "Present: joint pain. Also present: skin rash."},
           "output": {"status": "requires_review", "unsupported_claims": [],
                      "contradicted_claims": [{"claim": "Present: joint pain.",
                                               "source_says": "Absent: joint pain."}],
                      "supported_claims": ["Also present: skin rash."], "confidence": "high"}}
    reply = {"status": "ok", "unsupported_claims": [], "contradicted_claims": [],
             "supported_claims": ["The patient denies joint pain.", "The patient has skin rash.",
                                  "The patient is 47 years old."], "confidence": "high"}
    result = diagnose(row, json.dumps(reply), SYMPTOMS)
    first, second = result["aligned"]
    assert (first["outcome"], first["gold_label"], first["predicted_label"]) == (
        "polarity_reversed", "contradicted", "supported")
    assert second["outcome"] == "reworded_meaning_kept"
    assert [e["kind"] for e in result["extras"]] == ["age_from_source"]


def test_refuses_to_overwrite(tmp_path, monkeypatch):
    report = tmp_path / "report.json"
    report.write_text("{}")
    monkeypatch.setattr(failure_analysis, "REPORT", report)
    monkeypatch.setattr("sys.argv", ["failure_analysis"])
    with pytest.raises(SystemExit, match="--force"):
        failure_analysis.main()
    assert report.read_text() == "{}"


@pytest.mark.skipif(not (ROOT / "outputs/phase6/sft").exists() or not (ROOT / "data/ood").exists(),
                    reason="Saved Phase 6 replies and test data are local only")
def test_reproduces_official_counts(monkeypatch):
    monkeypatch.chdir(ROOT)
    report = failure_analysis.run()
    official = report["official"]
    assert report["unofficial_diagnostic"] is True
    assert (official["ood"]["scorable"], official["ood"]["notes"]) == (0, 400)
    assert (official["standard"]["scorable"], official["standard"]["fully_correct_notes"]) == (324, 310)
    assert official["rephrased"]["fully_correct_notes"] == 46
    heuristic = report["heuristic"]
    assert heuristic["sentence_outcomes"]["verbatim"] == 3
    assert heuristic["hidden_contradictions"]["count"] == 39
    assert heuristic["extra_claim_kinds"]["age_from_source"] == 220
