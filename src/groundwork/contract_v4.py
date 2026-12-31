"""Research-only ids-v4 contract: note sentences are labelled S1, S2, ... instead of 1, 2, ...

The prompt is the ids-v3 prompt (source normalised by contract.normalize_source) with
sentence IDs written as "S1". Replies use string IDs "S1".."S20" and are parsed as strictly
as contract.parse_ids. The app never imports this module and contract.CONTRACTS does not
list ids-v4, so the app refuses it. Replies are translated to the equivalent ids-v2 reply
before scoring, and an invalid reply becomes an empty string, which always fails.
"""

import json
import re

from groundwork.contract import (
    LABELS, MAX_REPLY_CHARS, ReplyError, _no_constants, _unique_keys, ids_answer,
    normalize_source, split_sentences,
)

IDS_V4 = "ids-v4"

SIDS_INSTRUCTIONS = """Label each sentence of the generated note against the source only. Sentences are marked S1, S2 and so on.
Use supported when the source confirms the sentence.
Use contradicted when the source says the opposite, such as a denied finding reported as present, a different number, side or duration.
Use unsupported when the source neither confirms nor contradicts the sentence.
A note that denies a finding the source never mentions is unsupported, not supported.
Do not flag omissions. Return only JSON with one entry per sentence ID, in order:
{"claims":[{"id":"S1","label":"supported"}]}"""

_SID = re.compile(r"S([1-9]\d?)", re.ASCII)


def build_messages(source: str, note: str) -> list[dict]:
    numbered = "\n".join(f"[S{s.id}] {s.text}" for s in split_sentences(note))
    return [
        {"role": "system", "content": SIDS_INSTRUCTIONS},
        {"role": "user", "content":
            f"Source: {normalize_source(source)}\nGenerated note:\n{numbered}"},
    ]


def sids_answer(labels: list[str]) -> str:
    """The ids-v4 training target: compact JSON in sentence order."""
    if not labels or any(label not in LABELS for label in labels):
        raise ValueError("Expected at least one allowed label.")
    claims = [{"id": f"S{i}", "label": label} for i, label in enumerate(labels, 1)]
    return json.dumps({"claims": claims}, separators=(",", ":"))


def parse_sids(reply: str, expected: int) -> list[str]:
    """Validate an ids-v4 reply and return one label per sentence, ordered by ID."""
    if expected < 1:
        raise ValueError("Expected at least one sentence.")
    if len(reply) > MAX_REPLY_CHARS:
        raise ReplyError("The reply is too long.")
    try:
        data = json.loads(reply, object_pairs_hook=_unique_keys, parse_constant=_no_constants)
    except ReplyError:
        raise
    except ValueError:
        raise ReplyError("The reply is not one complete JSON object.") from None
    if not isinstance(data, dict) or set(data) != {"claims"}:
        raise ReplyError("The reply must contain only a claims list.")
    claims = data["claims"]
    if not isinstance(claims, list):
        raise ReplyError("claims must be a list.")
    labels = {}
    for item in claims:
        if not isinstance(item, dict) or set(item) != {"id", "label"}:
            raise ReplyError("Each claim must contain only id and label.")
        sid, label = item["id"], item["label"]
        match = _SID.fullmatch(sid) if isinstance(sid, str) else None
        if not match or not 1 <= int(match.group(1)) <= expected:
            raise ReplyError("Each id must be a sentence ID from the draft.")
        number = int(match.group(1))
        if number in labels:
            raise ReplyError(f"Sentence S{number} is labelled more than once.")
        if label not in LABELS:
            raise ReplyError("Each label must be supported, unsupported or contradicted.")
        labels[number] = label
    if len(labels) != expected:
        raise ReplyError("The reply does not label every sentence.")
    return [labels[number] for number in range(1, expected + 1)]


def to_ids_v2_reply(reply: str, expected: int) -> str:
    """The equivalent ids-v2 reply for a valid ids-v4 reply, or "" for an invalid one."""
    try:
        return ids_answer(parse_sids(reply, expected))
    except ReplyError:
        return ""
