"""Check the research-only ids-v4 contract: S IDs, strict parsing and that nothing else moves."""

import hashlib
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from groundwork import checker, contract, server
from groundwork.contract import MAX_REPLY_CHARS, ReplyError, normalize_source
from groundwork.contract_v4 import (
    IDS_V4, SIDS_INSTRUCTIONS, build_messages, parse_sids, sids_answer, to_ids_v2_reply,
)
from groundwork.training.prepare import make_conversation

ROOT = Path(__file__).parents[1]
NOTE = "Cough.\nFever."
LABELS = ["supported", "unsupported", "contradicted"]


def reply(*pairs):
    return json.dumps({"claims": [{"id": i, "label": label} for i, label in pairs]})


def test_prompt_shows_s_lines_and_a_normalised_source():
    system, user = build_messages("1. cough\n2. fever\nPlain", NOTE)
    assert system == {"role": "system", "content": SIDS_INSTRUCTIONS}
    assert user == {"role": "user", "content":
                    "Source: cough\nfever\nPlain\nGenerated note:\n[S1] Cough.\n[S2] Fever."}
    assert SIDS_INSTRUCTIONS.endswith('{"claims":[{"id":"S1","label":"supported"}]}')
    assert IDS_V4 == "ids-v4"


def test_answer_is_compact_json_with_s_ids_in_order():
    assert sids_answer(LABELS) == ('{"claims":[{"id":"S1","label":"supported"},'
                                   '{"id":"S2","label":"unsupported"},'
                                   '{"id":"S3","label":"contradicted"}]}')
    with pytest.raises(ValueError):
        sids_answer([])
    with pytest.raises(ValueError):
        sids_answer(["maybe"])


def test_parse_accepts_any_order():
    text = reply(("S3", "contradicted"), ("S1", "supported"), ("S2", "unsupported"))
    assert parse_sids(text, 3) == LABELS[:1] + LABELS[1:]
    assert parse_sids(sids_answer(LABELS), 3) == LABELS


GOOD = [("S1", "supported"), ("S2", "supported"), ("S3", "supported")]


@pytest.mark.parametrize("text", [
    reply(("S1", "supported"), ("S2", "supported")),                       # missing id
    reply(*GOOD, ("S4", "supported")),                                      # invented id
    reply(("S0", "supported"), ("S1", "supported"), ("S2", "supported")),
    reply(("S1", "supported"), ("S1", "supported"), ("S2", "supported"), ("S3", "supported")),
    reply((1, "supported"), ("S2", "supported"), ("S3", "supported")),     # int id
    reply((True, "supported"), ("S2", "supported"), ("S3", "supported")),
    reply(("1", "supported"), ("S2", "supported"), ("S3", "supported")),
    reply(("s1", "supported"), ("S2", "supported"), ("S3", "supported")),  # lowercase
    reply(("S01", "supported"), ("S2", "supported"), ("S3", "supported")),  # leading zero
    reply((" S1", "supported"), ("S2", "supported"), ("S3", "supported")),
    reply(("S1 ", "supported"), ("S2", "supported"), ("S3", "supported")),
    reply(("S1\n", "supported"), ("S2", "supported"), ("S3", "supported")),
    reply(("S 1", "supported"), ("S2", "supported"), ("S3", "supported")),
    reply(("S1.", "supported"), ("S2", "supported"), ("S3", "supported")),
    reply(("S١", "supported"), ("S2", "supported"), ("S3", "supported")),  # non-ASCII digit
    reply(("S100", "supported"), ("S2", "supported"), ("S3", "supported")),
    reply(("S1", "maybe"), ("S2", "supported"), ("S3", "supported")),
    reply(("S1", "Supported"), ("S2", "supported"), ("S3", "supported")),
    json.dumps({"claims": [{"id": "S1", "label": "supported", "text": "x"},
                           {"id": "S2", "label": "supported"}, {"id": "S3", "label": "supported"}]}),
    json.dumps({"claims": [{"id": f"S{i}", "label": "supported"} for i in (1, 2, 3)], "status": "ok"}),
    reply(*GOOD) + " Done.",
    reply(*GOOD)[:-5],
    '{"claims": NaN}',
    '{"claims": [], "claims": []}',
    '{"claims":[{"id":"S1","id":"S2","label":"supported"}]}',
    json.dumps({"claims": "S1"}),
    "", "null", "[]", "<think></think>",
    reply(*GOOD) + " " * MAX_REPLY_CHARS,
])
def test_parse_refuses_bad_replies(text):
    with pytest.raises(ReplyError):
        parse_sids(text, 3)


def test_parse_with_no_expected_sentences_is_a_programming_error():
    with pytest.raises(ValueError):
        parse_sids(reply(*GOOD), 0)


def test_translation_round_trips_valid_replies_and_blanks_the_rest():
    text = reply(("S2", "unsupported"), ("S1", "supported"), ("S3", "contradicted"))
    translated = to_ids_v2_reply(text, 3)
    assert translated == contract.ids_answer(LABELS)
    assert contract.parse_ids(translated, 3) == parse_sids(text, 3)
    assert to_ids_v2_reply(reply(*GOOD[:2]), 3) == ""
    assert to_ids_v2_reply("not json", 3) == ""
    assert to_ids_v2_reply(contract.ids_answer(LABELS), 3) == ""  # numeric ids are not ids-v4


def test_ids_v4_is_not_a_registered_contract_and_the_app_refuses_it(monkeypatch):
    assert IDS_V4 not in contract.CONTRACTS
    with pytest.raises(ValueError):
        contract.build_messages(IDS_V4, "x", NOTE)
    monkeypatch.setenv("GROUNDWORK_VERIFIER", IDS_V4)
    for target in ("infer", "load_local", "verify_files"):
        monkeypatch.setattr(checker, target, lambda *args: pytest.fail("loader called"))
    body = {"source": "Cough.", "generated_note": "Cough."}
    with TestClient(server.app, client=("127.0.0.1", 50000),
                    base_url=f"http://127.0.0.1:{server.PORT}") as client:
        response = client.post("/api/check", content=json.dumps(body),
                               headers={"Content-Type": "application/json"})
    assert response.status_code == 503 and "not available" in response.json()["error"]


# Hashes taken before ids-v4 was added to prepare.py.
BEFORE = {
    ("train", 0, "copy-v1"): "62c0da7bea736ab3a1c833d45e85d2c2e5c8faec997ee6ed729f72032067cf4e",
    ("train", 0, "ids-v2"): "c78383ebfd97d697de0c4f4106ee25bacd0cd9de4cc0011786dc0de606a9558b",
    ("train", 0, "ids-v3"): "c78383ebfd97d697de0c4f4106ee25bacd0cd9de4cc0011786dc0de606a9558b",
    ("train", 1, "copy-v1"): "c00b5e08f8ea3988fb5f3c38801f626717328dd319ffd824fa3210370f3877f7",
    ("train", 1, "ids-v2"): "36deb33f6c5110684afef8410d73656cbb24f8f9612fce27957972bb68640281",
    ("train", 1, "ids-v3"): "36deb33f6c5110684afef8410d73656cbb24f8f9612fce27957972bb68640281",
    ("train", 2, "copy-v1"): "77355a5cee3d738ad8902f77c89f8697e3c064ba6096d936d992518243d43cb8",
    ("train", 2, "ids-v2"): "c460063d4bb5f852816bf7d4df4509d3ecee7640745b7844adb591fd1ee98f47",
    ("train", 2, "ids-v3"): "c460063d4bb5f852816bf7d4df4509d3ecee7640745b7844adb591fd1ee98f47",
    ("numbered", 0, "copy-v1"): "58973f322d417f6aad4314718704a08cc226b70f7ab08775f8fc5d8ab3716025",
    ("numbered", 0, "ids-v2"): "264a1bc9269d93574bc8f525d6d52dd212aeba4a819b9cf4cec8c8808c28d971",
    ("numbered", 0, "ids-v3"): "8e7181b1c55ce95cc892b5125665ab0bea22f4a625e0431d5849ad8a0e3b24d7",
}
NUMBERED = {"input": {"source": "1. cough\n2. fever", "generated_note": "Cough. Fever."},
            "output": {"status": "ok", "supported_claims": ["Cough.", "Fever."],
                       "unsupported_claims": [], "contradicted_claims": [], "confidence": "high"},
            "labels": ["supported", "unsupported"]}


def sample(kind, index):
    if kind == "numbered":
        return NUMBERED
    with (ROOT / "data/v4/train.jsonl").open() as file:
        return [json.loads(next(file)) for _ in range(index + 1)][index]


@pytest.mark.parametrize("key", sorted(BEFORE))
def test_existing_conversations_are_byte_identical(key):
    kind, index, name = key
    text = json.dumps(make_conversation(sample(kind, index), name), ensure_ascii=False)
    assert hashlib.sha256(text.encode()).hexdigest() == BEFORE[key]


def test_make_conversation_dispatches_ids_v4():
    messages = make_conversation(NUMBERED, IDS_V4)["messages"]
    assert messages[:2] == build_messages("1. cough\n2. fever", "Cough. Fever.")
    assert messages[2] == {"role": "assistant", "content": sids_answer(["supported", "unsupported"])}
    assert len(messages) == 3


@pytest.mark.parametrize("name", ["train", "validation"])
def test_v4_training_sources_are_already_normalised(name):
    with (ROOT / f"data/v4/{name}.jsonl").open() as file:
        for line in file:
            source = json.loads(line)["input"]["source"]
            assert normalize_source(source) == source
