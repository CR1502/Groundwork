"""Check common-task scoring for copy-v1 and ids-v2 replies."""

import json

import pytest

from groundwork.contract import COPY_V1, IDS_V2, ids_answer
from groundwork.evaluation.common_task import gold_labels, score_reply, score_set

SOURCE = "A 40-year-old presents with cough for 3 days. Denies chills."
NOTE = "Reports cough. Denies chills. HR 90 bpm."
ROW = {"case_id": "v2-test-00001", "patient_id": "v2-test-00001", "split": "validation",
       "cell": "A_WA", "draft_index": 0, "input": {"source": SOURCE, "generated_note": NOTE},
       "labels": ["supported", "supported", "unsupported"]}


def copy_reply(supported, unsupported=(), contradicted=()):
    status = "requires_review" if unsupported or contradicted else "ok"
    return json.dumps({
        "status": status, "supported_claims": list(supported),
        "unsupported_claims": [{"claim": c, "reason": "Not in the source."} for c in unsupported],
        "contradicted_claims": [{"claim": c, "source_says": "Denies chills."}
                                for c in contradicted],
        "confidence": "high"})


def test_copy_usable_reply_is_aligned_by_text():
    reply = copy_reply(["Denies chills.", "Reports cough."], ["HR 90 bpm."])
    result = score_reply(ROW, reply, COPY_V1)
    assert result["outcome"] == "usable"
    assert result["predicted"] == ["supported", "supported", "unsupported"]
    assert result["predicted_exact"] == result["predicted"]


@pytest.mark.parametrize("reply, outcome", [
    ("{not json", "invalid_json"),
    (json.dumps({"status": "ok"}), "invalid_schema"),
    (json.dumps([1, 2]), "invalid_schema"),
    (copy_reply(["Reports cough."], ["HR 90 bpm."]), "coverage_fail"),
])
def test_copy_failures_are_missing_under_the_strict_task(reply, outcome):
    result = score_reply(ROW, reply, COPY_V1)
    assert result["outcome"] == outcome
    assert not result["usable"]
    assert result["predicted"] == ["missing"] * 3


def test_exact_variant_keeps_copied_sentences_but_never_paraphrases():
    reply = copy_reply(["Reports cough.", "The patient denies chills."], ["HR 90 bpm."])
    result = score_reply(ROW, reply, COPY_V1)
    assert result["outcome"] == "coverage_fail"
    assert result["predicted"] == ["missing"] * 3
    assert result["predicted_exact"] == ["supported", "missing", "unsupported"]
    assert result["extra_claims"] == 1


def test_ids_replies_are_strict():
    good = score_reply(ROW, ids_answer(["supported", "contradicted", "unsupported"]), IDS_V2)
    assert good["outcome"] == "usable"
    assert good["predicted"] == ["supported", "contradicted", "unsupported"]
    for reply in ('{"claims":[{"id":1,"label":"supported"}]}', "nope",
                  '{"claims":[{"id":1,"label":"ok"},{"id":2,"label":"ok"},{"id":3,"label":"ok"}]}'):
        bad = score_reply(ROW, reply, IDS_V2)
        assert bad["outcome"] == "invalid"
        assert bad["predicted"] == bad["predicted_exact"] == ["missing"] * 3
    assert score_reply(ROW, "nope", IDS_V2)["valid_json"] is False


def test_v1_rows_get_gold_labels_from_the_answer_key():
    row = {"patient_id": "patient-0001", "input": ROW["input"],
           "output": json.loads(copy_reply(["Reports cough.", "Denies chills."], ["HR 90 bpm."]))}
    assert gold_labels(row) == ["supported", "supported", "unsupported"]
    scored = score_set([row, row], ["x", "y"], COPY_V1)
    assert [r["row_index"] for r in scored] == [0, 1]
    assert scored[0]["case_id"] == "patient-0001"


def test_unknown_contract_and_misaligned_inputs_raise():
    with pytest.raises(ValueError):
        score_reply(ROW, "{}", "copy-v9")
    with pytest.raises(ValueError):
        score_set([ROW], [], COPY_V1)
