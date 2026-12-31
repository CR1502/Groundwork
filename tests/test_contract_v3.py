"""Check ids-v3 source normalisation and that the app still refuses the contract."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from groundwork import checker, server
from groundwork.contract import (
    CONTRACTS, COPY_V1, IDS_V2, IDS_V3, build_messages, normalize_source,
)
from groundwork.schemas import NoteInput
from groundwork.training.prepare import make_conversation

NOTE = "Cough.\nFever."


@pytest.mark.parametrize("markers", [
    ["1.", "2.", "3."], ["1)", "2)"], ["(1)", "(2)", "(3)"], ["#1", "#2"], ["#1:", "#2:"],
    ["a.", "b.", "c."], ["(a)", "(b)"], ["A)", "B)", "C)"], ["A.", "B."],
    ["i.", "ii.", "iii.", "iv."], ["(ii)", "(iii)"], ["I)", "II)"], ["a)", "b)"],
])
def test_runs_lose_their_markers(markers):
    source = "\n".join(f"{m} item {n}" for n, m in enumerate(markers, 1))
    assert normalize_source(source) == "\n".join(f"item {n}" for n in range(1, len(markers) + 1))


def test_numbers_inside_lines_are_kept_and_layout_is_preserved():
    source = "Seen 3. times\r\n  1. BP 120/80, day 2.\n  2.   Pulse 90\n\nend 1. 2."
    assert normalize_source(source) == "Seen 3. times\r\n  BP 120/80, day 2.\n  Pulse 90\n\nend 1. 2."


@pytest.mark.parametrize("source", [
    "1. Cough",
    "J. Smith reports cough",
    "Problem 1: cough\nProblem 2: fever",
    "- cough\n- fever",
    "* cough\n* fever\n• rash",
    "1. cough\n3. fever",
    "2. cough\n1. fever",
    "1. cough\n\n2. fever",          # a blank line ends the run
    "1. cough\n1) fever",            # mixed schemes
    "1. cough\n(2) fever\n3) rash",
    "a. cough\n2. fever",
    "1.5 mg daily\n2.5 mg nightly",  # no whitespace after the dot
    "1.\n2.",                        # markers without text
    "i. cough\nii) fever",
])
def test_non_runs_are_unchanged(source):
    assert normalize_source(source) == source


def test_run_inside_other_text_and_ambiguous_letter_i():
    assert normalize_source("History:\n1. cough\n2. fever\nPlan: rest") == "History:\ncough\nfever\nPlan: rest"
    assert normalize_source("h. a\ni. b\nj. c") == "a\nb\nc"
    assert normalize_source("i. a\nii. b") == "a\nb"


@pytest.mark.parametrize("source", [
    "1. a\n2. b", "a) x\nb) y\nJ. Smith", "Problem 1: x\n- y", "1. 2. foo\n2. 3. bar", "",
])
def test_idempotent(source):
    once = normalize_source(source)
    assert normalize_source(once) == once


def test_copy_and_ids_v2_messages_are_unchanged_by_normalisation():
    source = "1. cough\n2. fever"
    assert build_messages(COPY_V1, source, NOTE)[1]["content"] == f"Source: {source}\nGenerated note: {NOTE}"
    v2 = build_messages(IDS_V2, source, NOTE)
    assert v2[1]["content"] == f"Source: {source}\nGenerated note:\n[1] Cough.\n[2] Fever."


def test_ids_v3_is_ids_v2_on_the_normalised_source():
    for source in ("1. cough\n2. fever\n3. rash", "Plain source.", "J. Smith: cough"):
        assert build_messages(IDS_V3, source, NOTE) == build_messages(
            IDS_V2, normalize_source(source), NOTE)
    assert build_messages(IDS_V3, "1. a\n2. b", NOTE)[0] == build_messages(IDS_V2, "x", NOTE)[0]
    assert "1. " not in build_messages(IDS_V3, "1. a\n2. b", NOTE)[1]["content"].split("Generated")[0]


def test_contracts_and_training_conversation():
    assert CONTRACTS == (COPY_V1, IDS_V2, IDS_V3)
    row = {"input": {"source": "1. cough\n2. fever", "generated_note": NOTE},
           "output": {}, "labels": ["supported", "unsupported"]}
    v2 = make_conversation(row, IDS_V2)["messages"]
    v3 = make_conversation(row, IDS_V3)["messages"]
    assert v3[-1] == v2[-1] == {"role": "assistant",
                                "content": '{"claims":[{"id":1,"label":"supported"},{"id":2,"label":"unsupported"}]}'}
    assert v3[1]["content"].startswith("Source: cough\nfever\n")
    assert v2[1]["content"].startswith("Source: 1. cough\n2. fever\n")
    NoteInput.model_validate(row["input"])


def test_app_refuses_ids_v3_like_an_unregistered_contract(monkeypatch):
    assert IDS_V3 not in checker.verifiers()
    monkeypatch.setenv("GROUNDWORK_VERIFIER", IDS_V3)
    results = {}
    for name in (IDS_V3, IDS_V2):
        monkeypatch.setenv("GROUNDWORK_VERIFIER", name)
        with TestClient(server.app, client=("127.0.0.1", 50000),
                        base_url=f"http://127.0.0.1:{server.PORT}") as client:
            response = client.post("/api/check", content=json.dumps(
                {"source": "The patient reports cough.", "generated_note": "Cough."}),
                headers={"Content-Type": "application/json"})
        results[name] = (response.status_code, response.json())
    assert results[IDS_V3] == results[IDS_V2]
    assert results[IDS_V3][0] == 503
