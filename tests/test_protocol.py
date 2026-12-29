"""Check the Phase 8 reporting protocol counts on hand-built scored records."""

import json

from groundwork.evaluation.protocol import report, summarize


def record(gold, predicted, usable=True, outcome="usable", cell="A_WA", exact=None):
    return {"case_id": "c", "patient_id": "c", "cell": cell, "outcome": outcome,
            "valid_json": outcome != "invalid_json", "valid_schema": usable, "usable": usable,
            "gold": gold, "predicted": predicted, "predicted_exact": exact or predicted}


RECORDS = [
    record(["supported", "contradicted"], ["supported", "contradicted"]),
    record(["contradicted", "supported"], ["unsupported", "unsupported"]),
    record(["contradicted", "unsupported"], ["missing", "missing"], usable=False,
           outcome="invalid_json", exact=["supported", "missing"]),
    record(["mixed", "supported"], ["contradicted", "supported"], cell="mixed"),
    record(["mixed"], ["supported"], cell="mixed"),
]


def test_counts_and_denominators():
    summary = summarize(RECORDS)
    assert summary["attempts"] == 5
    assert summary["usable"] == {"count": 4, "of": 5, "rate": 0.8}
    assert summary["valid_json"]["count"] == 4
    assert summary["fully_correct"] == {"count": 1, "of": 3, "rate": 1 / 3}
    confusion = summary["confusion"]
    assert confusion["contradicted"] == {"supported": 0, "unsupported": 1, "contradicted": 1,
                                         "missing": 1}
    assert confusion["supported"]["unsupported"] == 1
    assert summary["missed_contradictions"] == {"count": 1, "of": 3, "rate": 1 / 3}
    assert summary["contradicted_as_unsupported"]["count"] == 1
    assert summary["contradiction_recall"] == {"count": 1, "of": 3, "rate": 1 / 3}
    assert summary["false_alarms"] == {"count": 1, "of": 3, "rate": 1 / 3}
    binary = summary["binary_on_usable"]
    assert (binary["tp"], binary["fp"], binary["fn"], binary["tn"]) == (2, 1, 0, 2)
    assert summary["mixed_flag_rate"] == {"count": 1, "of": 2, "rate": 0.5}


def test_exact_variant_and_null_rates():
    exact = summarize(RECORDS, "predicted_exact")
    assert exact["confusion"]["contradicted"]["supported"] == 1
    empty = summarize([record(["supported"], ["supported"])])
    assert empty["contradiction_recall"]["rate"] is None
    assert empty["binary_on_usable"]["precision"] is None
    assert empty["binary_on_usable"]["f1"] is None
    assert summarize([])["usable"]["rate"] is None


def test_report_is_plain_json_by_cell():
    result = report(RECORDS)
    assert set(result) == {"all", "A_WA", "mixed"}
    assert result["mixed"]["fully_correct"]["of"] == 0
    text = json.dumps(result, allow_nan=False)
    assert "NaN" not in text
