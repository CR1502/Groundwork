"""Shared verifier contracts: sentence splitting, prompts, training targets and reply parsing.

copy-v1 is the released contract. The model copies every draft sentence into a category,
and the app aligns replies by exact text. ids-v2 numbers the sentences in code before
inference. The model returns one label per number and never sees its own words echoed
back as claims. This module has no MLX or Torch imports so the Mac app, the trainer and
the Linux worker can share it.
"""

import json
import re
from collections import defaultdict
from dataclasses import dataclass

COPY_V1 = "copy-v1"
IDS_V2 = "ids-v2"
CONTRACTS = (COPY_V1, IDS_V2)
LABELS = ("supported", "unsupported", "contradicted")
MAX_SENTENCES = 20
MAX_REPLY_CHARS = 4000

COPY_INSTRUCTIONS = """Check each sentence of the generated note against the source only.
Copy each note sentence exactly once, including punctuation, into one category.
Use supported_claims for sentences the source confirms.
Use unsupported_claims for sentences the source neither confirms nor contradicts.
Include the claim and a reason explaining what evidence is missing.
Use contradicted_claims when the source says the opposite.
Include the claim and state the conflicting fact in source_says.
Pay attention to negation. Do not flag omissions or add claims from the source.
Set status to requires_review if any claim is unsupported or contradicted, otherwise ok.
Set confidence to low, medium or high. Return only JSON, with empty lists for unused categories."""

IDS_INSTRUCTIONS = """Label each numbered sentence of the generated note against the source only.
Use supported when the source confirms the sentence.
Use contradicted when the source says the opposite, such as a denied finding reported as present, a different number, side or duration.
Use unsupported when the source neither confirms nor contradicts the sentence.
A note that denies a finding the source never mentions is unsupported, not supported.
Do not flag omissions. Return only JSON with one entry per sentence number, in order:
{"claims":[{"id":1,"label":"supported"}]}"""


class SplitError(ValueError):
    """The draft could not be divided into sentences without guessing."""


class ReplyError(ValueError):
    """The model reply does not follow the ids-v2 contract exactly."""


@dataclass(frozen=True)
class Sentence:
    id: int
    text: str
    start: int
    end: int


def split_copy_v1(note: str) -> list[str]:
    """The released splitter. Kept frozen because the original scores depend on it."""
    return re.split(r"(?<=\.)\s+", note)


_LINE = re.compile(r"[^\r\n]+")
_BOUNDARY = re.compile(r"(?<=[.!?])[ \t]+")
_MARKER = re.compile(r"\d{1,2}[.)]")
# A period after these may not end a sentence. Refuse instead of guessing.
_AMBIGUOUS = re.compile(
    r"(?:(?:^|[\s(])(?:dr|mr|mrs|ms|prof|st|vs|approx|fig|dept)\.$)"  # titles
    r"|(?:(?:^|[\s(])(?:[a-z]\.){2,}$)"                                # e.g. b.i.d. a.m.
    r"|(?:\.\.$)",                                                     # ellipsis
    re.IGNORECASE,
)
# A lone capital is an initial ("J. Smith") unless a number precedes it ("38.5 C.").
_INITIAL = re.compile(r"(?:^|(?<![\d\s])\s)[A-Z]\.$")


def _pieces(line: str, offset: int):
    """Yield (start, end) spans of stripped pieces split after sentence punctuation."""
    cuts = [0] + [m.end() for m in _BOUNDARY.finditer(line)] + [len(line)]
    for left, right in zip(cuts, cuts[1:]):
        text = line[left:right]
        stripped = text.strip()
        if stripped:
            start = left + text.index(stripped)
            yield offset + start, offset + start + len(stripped)


def split_sentences(note: str) -> list[Sentence]:
    """Split at line breaks and after . ! or ? followed by a space, keeping original spans."""
    spans = []
    for line in _LINE.finditer(note):
        pieces = list(_pieces(line.group(), line.start()))
        merged = []
        for index, (start, end) in enumerate(pieces):
            text = note[start:end]
            is_last = index == len(pieces) - 1
            if _MARKER.fullmatch(text):
                # "1. Cough." keeps its list number. Bare or stacked numbers are ambiguous.
                nxt = None if is_last else note[pieces[index + 1][0]:pieces[index + 1][1]]
                if index != 0 or nxt is None or _MARKER.fullmatch(nxt):
                    raise SplitError("The draft contains a list number without a sentence.")
                merged.append([start, None])
                continue
            if merged and merged[-1][1] is None:
                merged[-1][1] = end
            else:
                merged.append([start, end])
            if not is_last and (_AMBIGUOUS.search(text) or _INITIAL.search(text)):
                raise SplitError(f"A period in “{text[-20:]}” may not end a sentence.")
        spans.extend(merged)
    sentences = []
    for start, end in spans:
        text = note[start:end]
        if not re.search(r"\w", text):
            raise SplitError("The draft contains a fragment without words.")
        sentences.append(Sentence(len(sentences) + 1, text, start, end))
    if not sentences:
        raise SplitError("The draft has no sentences.")
    if len(sentences) > MAX_SENTENCES:
        raise SplitError(f"Drafts can contain at most {MAX_SENTENCES} sentences.")
    return sentences


def _require(contract: str) -> None:
    if contract not in CONTRACTS:
        raise ValueError(f"Unknown verifier contract: {contract}")


def build_messages(contract: str, source: str, note: str) -> list[dict]:
    """Return the system and user messages shared by training, the Mac app and the worker."""
    _require(contract)
    if contract == COPY_V1:
        return [
            {"role": "system", "content": COPY_INSTRUCTIONS},
            {"role": "user", "content": f"Source: {source}\nGenerated note: {note}"},
        ]
    numbered = "\n".join(f"[{s.id}] {s.text}" for s in split_sentences(note))
    return [
        {"role": "system", "content": IDS_INSTRUCTIONS},
        {"role": "user", "content": f"Source: {source}\nGenerated note:\n{numbered}"},
    ]


def labels_from_copy_output(note: str, output: dict) -> list[str]:
    """Convert a copy-v1 answer key into one label per sentence, in note order."""
    pending = defaultdict(list)
    for claim in output["supported_claims"]:
        pending[claim].append("supported")
    for item in output["unsupported_claims"]:
        pending[item["claim"]].append("unsupported")
    for item in output["contradicted_claims"]:
        pending[item["claim"]].append("contradicted")
    labels = []
    for sentence in split_sentences(note):
        if not pending[sentence.text]:
            raise ValueError(f"No label for sentence {sentence.id}")
        labels.append(pending[sentence.text].pop(0))
    if any(pending.values()):
        raise ValueError("The answer key has claims that are not note sentences.")
    return labels


def ids_answer(labels: list[str]) -> str:
    """The ids-v2 training target: compact JSON in sentence order."""
    if not labels or any(label not in LABELS for label in labels):
        raise ValueError("Expected at least one allowed label.")
    claims = [{"id": i, "label": label} for i, label in enumerate(labels, 1)]
    return json.dumps({"claims": claims}, separators=(",", ":"))


def _unique_keys(pairs):
    keys = [key for key, _ in pairs]
    if len(keys) != len(set(keys)):
        raise ReplyError("The reply repeats a JSON key.")
    return dict(pairs)


def _no_constants(name):
    raise ReplyError(f"The reply contains {name}.")


def parse_ids(reply: str, expected: int) -> list[str]:
    """Validate an ids-v2 reply and return one label per sentence, ordered by ID.

    Any order is accepted, but every ID from 1 to expected must appear exactly once.
    """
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
        number, label = item["id"], item["label"]
        if type(number) is not int or not 1 <= number <= expected:
            raise ReplyError("Each id must be a sentence number from the draft.")
        if number in labels:
            raise ReplyError(f"Sentence {number} is labelled more than once.")
        if label not in LABELS:
            raise ReplyError("Each label must be supported, unsupported or contradicted.")
        labels[number] = label
    if len(labels) != expected:
        raise ReplyError("The reply does not label every sentence.")
    return [labels[number] for number in range(1, expected + 1)]


def reconstruct(sentences: list[Sentence], labels: list[str]) -> dict:
    """Attach validated labels to the original sentences and derive the status in code."""
    if len(sentences) != len(labels) or any(label not in LABELS for label in labels):
        raise ValueError("Expected one allowed label per sentence.")
    claims = [{"id": s.id, "text": s.text, "label": label, "start": s.start, "end": s.end}
              for s, label in zip(sentences, labels)]
    status = "ok" if all(label == "supported" for label in labels) else "requires_review"
    return {"contract": IDS_V2, "status": status, "claims": claims}
