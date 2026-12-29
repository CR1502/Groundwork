"""Score one model reply on the common task: one label per gold sentence, for either contract.

Gold sentences come from contract.split_sentences. Predictions never use fuzzy or paraphrase
matching. copy-v1 replies are aligned by exact sentence text, and the official usable rule is
judge.check_reply. Under the strict common task a reply that is not usable predicts "missing" for
every sentence. The "exact" variant keeps every exactly copied sentence from a schema-valid reply,
and is reported separately. ids-v2 replies must pass contract.parse_ids or score all "missing".
"""

import json
from collections import defaultdict

from pydantic import ValidationError

from groundwork.baselines.judge import check_reply
from groundwork.contract import COPY_V1, IDS_V2, ReplyError, labels_from_copy_output, parse_ids
from groundwork.contract import split_sentences
from groundwork.schemas import NoteInput, NoteOutput

MISSING = "missing"
COPY_OUTCOMES = ("invalid_json", "invalid_schema", "coverage_fail", "usable")
IDS_OUTCOMES = ("invalid", "usable")


def gold_labels(row: dict) -> list[str]:
    """The row's per-sentence labels, or labels derived from a v1 answer key."""
    if row.get("labels"):
        return list(row["labels"])
    return labels_from_copy_output(row["input"]["generated_note"], row["output"])


def _exact_labels(texts: list[str], output: NoteOutput) -> tuple[list[str], int]:
    """Match reply claims to sentences by exact text, as a multiset in note order."""
    pending = defaultdict(list)
    for claim in output.supported_claims:
        pending[claim].append("supported")
    for item in output.unsupported_claims:
        pending[item.claim].append("unsupported")
    for item in output.contradicted_claims:
        pending[item.claim].append("contradicted")
    labels = [pending[text].pop(0) if pending[text] else MISSING for text in texts]
    return labels, sum(len(left) for left in pending.values())


def _score_copy(row: dict, reply: str, texts: list[str]) -> dict:
    result = {"valid_json": False, "valid_schema": False, "usable": False,
              "exact": [MISSING] * len(texts), "extra_claims": 0, "error": None}
    try:
        data = json.loads(reply)
    except ValueError as error:
        return {**result, "outcome": "invalid_json", "error": str(error)[:200]}
    result["valid_json"] = True
    try:
        output = NoteOutput.model_validate(data)
    except ValidationError as error:
        return {**result, "outcome": "invalid_schema", "error": str(error)[:200]}
    result["valid_schema"] = True
    result["exact"], result["extra_claims"] = _exact_labels(texts, output)
    try:
        check_reply(NoteInput.model_validate(row["input"]), reply)
    except ValueError as error:  # includes ValidationError, already ruled out above
        return {**result, "outcome": "coverage_fail", "error": str(error)[:200]}
    return {**result, "outcome": "usable", "usable": True}


def _score_ids(reply: str, texts: list[str]) -> dict:
    result = {"valid_json": True, "valid_schema": False, "usable": False,
              "exact": [MISSING] * len(texts), "extra_claims": 0, "error": None}
    try:
        json.loads(reply)
    except ValueError:
        result["valid_json"] = False
    try:
        labels = parse_ids(reply, len(texts))
    except ReplyError as error:
        return {**result, "outcome": "invalid", "error": str(error)}
    return {**result, "outcome": "usable", "valid_schema": True, "usable": True, "exact": labels}


def score_reply(row: dict, reply: str, contract: str) -> dict:
    """Return the reply outcome and strict and exact per-sentence predictions for one row."""
    texts = [s.text for s in split_sentences(row["input"]["generated_note"])]
    gold = gold_labels(row)
    if len(gold) != len(texts):
        raise ValueError(f"{row.get('case_id')}: gold labels do not match the note sentences")
    if contract == COPY_V1:
        result = _score_copy(row, reply, texts)
    elif contract == IDS_V2:
        result = _score_ids(reply, texts)
    else:
        raise ValueError(f"Unknown verifier contract: {contract}")
    strict = result["exact"] if result["usable"] else [MISSING] * len(texts)
    case_id = row.get("case_id") or row.get("patient_id")
    return {
        "case_id": case_id,
        "patient_id": row.get("patient_id") or case_id,
        "draft_index": row.get("draft_index", 0),
        "split": row.get("split"),
        "cell": row.get("cell"),
        "contract": contract,
        "outcome": result["outcome"],
        "valid_json": result["valid_json"],
        "valid_schema": result["valid_schema"],
        "usable": result["usable"],
        "gold": gold,
        "predicted": strict,
        "predicted_exact": result["exact"],
        "extra_claims": result["extra_claims"],
        "error": result["error"],
    }


def score_set(rows: list[dict], replies: list[str], contract: str) -> list[dict]:
    """Score aligned lists of rows and replies (one reply per row, same order)."""
    if len(rows) != len(replies):
        raise ValueError("Expected one reply per row.")
    scored = []
    for index, (row, reply) in enumerate(zip(rows, replies)):
        scored.append({**score_reply(row, reply, contract), "row_index": index})
    return scored
