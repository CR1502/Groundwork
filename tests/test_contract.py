"""Check sentence splitting, prompts and strict ID replies for both verifier contracts."""

import hashlib
import json
from pathlib import Path

import pytest

from groundwork import contract
from groundwork.baselines.judge import check_reply
from groundwork.contract import ReplyError, SplitError
from groundwork.schemas import NoteInput, NoteOutput
from groundwork.training.prepare import make_conversation

EXAMPLES = Path(__file__).parents[1] / "data/examples/hand_labeled.jsonl"


def texts(note):
    return [s.text for s in contract.split_sentences(note)]


# Sentence splitting ---------------------------------------------------------

@pytest.mark.parametrize("note, expected", [
    ("The patient reports cough. The patient denies fever.",
     ["The patient reports cough.", "The patient denies fever."]),
    ("Temperature 38.5 C. Pulse 90.", ["Temperature 38.5 C.", "Pulse 90."]),
    ("Weight 70.2 kg for 3 days.", ["Weight 70.2 kg for 3 days."]),
    ("Cough.\nFever.", ["Cough.", "Fever."]),
    ("- Cough\n- No fever\n\n- Rash", ["- Cough", "- No fever", "- Rash"]),
    ("1. Cough.\n2. No fever.", ["1. Cough.", "2. No fever."]),
    ("Any fever? No. Rash present!", ["Any fever?", "No.", "Rash present!"]),
    ("Cough. Fever", ["Cough.", "Fever"]),
    ("  Reports headache and denies nausea.  ", ["Reports headache and denies nausea."]),
    ("Denies chest pain; reports cough.", ["Denies chest pain; reports cough."]),
])
def test_split_sentences(note, expected):
    assert texts(note) == expected


def test_split_keeps_offsets_and_repeats():
    note = "Cough. Cough.\nNo fever."
    sentences = contract.split_sentences(note)
    assert [s.id for s in sentences] == [1, 2, 3]
    assert [s.text for s in sentences] == ["Cough.", "Cough.", "No fever."]
    assert [note[s.start:s.end] for s in sentences] == [s.text for s in sentences]
    assert sentences[0].start != sentences[1].start


@pytest.mark.parametrize("note", [
    "Seen by Dr. Smith today. Fever.",
    "Amoxicillin 500 mg b.i.d. for 7 days.",
    "Common symptoms, e.g. cough, were absent.",
    "Cough... no fever.",
    "1. 2. Cough.",
    "Reviewed with J. Smith. Cough.",
    "Cough. 2. Fever.",
])
def test_split_refuses_ambiguous_periods(note):
    with pytest.raises(SplitError):
        contract.split_sentences(note)


@pytest.mark.parametrize("note", ["", "   ", "\n\n", " . "])
def test_split_refuses_empty(note):
    with pytest.raises(SplitError):
        contract.split_sentences(note)


def test_split_limits_sentence_count():
    assert len(contract.split_sentences("Cough. " * contract.MAX_SENTENCES)) == 20
    with pytest.raises(SplitError, match="at most"):
        contract.split_sentences("Cough. " * (contract.MAX_SENTENCES + 1))


def test_v2_split_matches_v1_on_single_line_notes():
    for line in EXAMPLES.read_text(encoding="utf-8").splitlines():
        note = json.loads(line)["input"]["generated_note"]
        assert texts(note) == contract.split_copy_v1(note)


# Prompts -------------------------------------------------------------------

def test_copy_v1_prompt_is_unchanged():
    messages = contract.build_messages(contract.COPY_V1, "Cough for 2 days.", "Cough. Fever.")
    assert messages == [
        {"role": "system", "content": contract.COPY_INSTRUCTIONS},
        {"role": "user", "content": "Source: Cough for 2 days.\nGenerated note: Cough. Fever."},
    ]
    # The released adapter was trained on exactly this text.
    digest = hashlib.sha256(contract.COPY_INSTRUCTIONS.encode()).hexdigest()
    assert digest == "005b190163e4f4e27874fbec8361ba6b78236ede41ba766aec2da287f8c026af"


def test_training_conversation_matches_inference_prompt():
    row = json.loads(EXAMPLES.read_text(encoding="utf-8").splitlines()[0])
    source, note = row["input"]["source"], row["input"]["generated_note"]
    messages = make_conversation(row)["messages"]
    assert messages[:2] == contract.build_messages(contract.COPY_V1, source, note)
    assert messages[2]["content"] == NoteOutput.model_validate(row["output"]).model_dump_json()


def test_ids_v2_prompt_numbers_sentences():
    messages = contract.build_messages(contract.IDS_V2, "Cough.", "Cough. Cough.\nNo fever.")
    assert messages[0] == {"role": "system", "content": contract.IDS_INSTRUCTIONS}
    assert messages[1]["content"] == (
        "Source: Cough.\nGenerated note:\n[1] Cough.\n[2] Cough.\n[3] No fever."
    )


def test_ids_v2_prompt_refuses_unsplittable_note():
    with pytest.raises(SplitError):
        contract.build_messages(contract.IDS_V2, "Cough.", "Seen by Dr. Smith.")


def test_unknown_contract():
    with pytest.raises(ValueError, match="Unknown verifier contract"):
        contract.build_messages("copy-v3", "Cough.", "Cough.")


# Training targets ------------------------------------------------------------

def test_labels_from_copy_output_follow_note_order():
    for line in EXAMPLES.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        note = row["input"]["generated_note"]
        try:
            check_reply(NoteInput.model_validate(row["input"]), json.dumps(row["output"]))
        except ValueError:
            continue  # Multi-fact examples do not have one claim per sentence.
        labels = contract.labels_from_copy_output(note, row["output"])
        assert len(labels) == len(contract.split_sentences(note))


def test_labels_from_copy_output_handles_repeats_and_mismatches():
    output = {"supported_claims": ["Cough."], "unsupported_claims": [],
              "contradicted_claims": [{"claim": "Cough.", "source_says": "No cough."}]}
    assert contract.labels_from_copy_output("Cough. Cough.", output) in (
        ["supported", "contradicted"], ["contradicted", "supported"])
    with pytest.raises(ValueError):
        contract.labels_from_copy_output("Cough. Fever.", output)


def test_ids_answer_round_trips():
    labels = ["contradicted", "supported", "unsupported"]
    answer = contract.ids_answer(labels)
    assert answer == ('{"claims":[{"id":1,"label":"contradicted"},'
                      '{"id":2,"label":"supported"},{"id":3,"label":"unsupported"}]}')
    assert contract.parse_ids(answer, 3) == labels


# Strict reply parsing --------------------------------------------------------

def reply(*items, **extra):
    return json.dumps({"claims": [dict(i) for i in items], **extra})


GOOD = [{"id": 1, "label": "supported"}, {"id": 2, "label": "contradicted"}]


def test_parse_ids_accepts_any_order_and_whitespace():
    assert contract.parse_ids(reply(*GOOD), 2) == ["supported", "contradicted"]
    assert contract.parse_ids(" \n" + reply(*GOOD[::-1]) + "\n", 2) == ["supported", "contradicted"]


@pytest.mark.parametrize("text", [
    reply(GOOD[0]),                                          # missing id
    reply(*GOOD, {"id": 3, "label": "supported"}),          # invented id
    reply(GOOD[0], GOOD[0]),                                 # duplicate id
    reply({"id": 0, "label": "supported"}, GOOD[1]),        # zero
    reply({"id": -1, "label": "supported"}, GOOD[1]),       # negative
    reply({"id": True, "label": "supported"}, GOOD[1]),     # bool
    reply({"id": 1.0, "label": "supported"}, GOOD[1]),      # float
    reply({"id": "1", "label": "supported"}, GOOD[1]),      # string
    reply({"id": 1, "label": "Supported"}, GOOD[1]),        # label case
    reply({"id": 1, "label": "omitted"}, GOOD[1]),          # unknown label
    reply({"id": 1, "label": None}, GOOD[1]),               # null label
    reply({"id": 1, "label": "supported", "reason": "x"}, GOOD[1]),  # extra item field
    reply({"id": 1}, GOOD[1]),                               # missing label
    reply(*GOOD, status="ok"),                               # extra top-level field
    json.dumps(GOOD),                                        # not an object
    json.dumps({"claims": {"1": "supported"}}),             # claims not a list
    json.dumps({"claims": [1, 2]}),                          # items not objects
    reply(*GOOD) + " extra",                                 # trailing text
    reply(*GOOD)[:-5],                                       # truncated
    '{"claims":[{"id":1,"label":"supported","label":"contradicted"},'
    '{"id":2,"label":"supported"}]}',                        # duplicate key
    '{"claims":[{"id":NaN,"label":"supported"},{"id":2,"label":"supported"}]}',
    "",
    "Sure! " + reply(*GOOD),
])
def test_parse_ids_rejects(text):
    with pytest.raises(ReplyError):
        contract.parse_ids(text, 2)


def test_parse_ids_rejects_oversized_reply():
    padded = reply(*GOOD).replace("{", "{" + " " * contract.MAX_REPLY_CHARS, 1)
    with pytest.raises(ReplyError, match="too long"):
        contract.parse_ids(padded, 2)


def test_parse_ids_needs_expected_count():
    with pytest.raises(ValueError):
        contract.parse_ids(reply(*GOOD), 0)


# Reconstruction ------------------------------------------------------------

def test_reconstruct_uses_server_text_and_derives_status():
    note = "Present: joint pain. Present: joint pain. No fever."
    sentences = contract.split_sentences(note)
    labels = contract.parse_ids(contract.ids_answer(["supported", "contradicted", "supported"]), 3)
    result = contract.reconstruct(sentences, labels)
    assert result == {
        "contract": "ids-v2",
        "status": "requires_review",
        "claims": [
            {"id": 1, "text": "Present: joint pain.", "label": "supported", "start": 0, "end": 20},
            {"id": 2, "text": "Present: joint pain.", "label": "contradicted", "start": 21, "end": 41},
            {"id": 3, "text": "No fever.", "label": "supported", "start": 42, "end": 51},
        ],
    }
    ok = contract.reconstruct(sentences, ["supported"] * 3)
    assert ok["status"] == "ok"


def test_reconstruct_requires_matching_lengths():
    sentences = contract.split_sentences("Cough. Fever.")
    with pytest.raises(ValueError):
        contract.reconstruct(sentences, ["supported"])
