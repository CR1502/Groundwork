"""Re-derive v2 labels from the rendered text alone.

This checker never sees the generator's plan. It parses the source with the grammar of each
source style, reads every draft sentence with cue words (negation, duration, side, trend, numbers)
and a concept lexicon, then labels the sentence by comparing the two. Anything it cannot parse,
or a sentence that would only be partly supported, raises CheckError.
"""

import re

from groundwork.contract import split_sentences
from groundwork.data.vocab import CONCEPTS, VITALS


class CheckError(ValueError):
    """The text does not follow the v2 grammar, or its label would be ambiguous."""


FORM_TO_CONCEPT = {form.lower(): c.id for c in CONCEPTS.values() for form in c.forms}
_FORMS = sorted(FORM_TO_CONCEPT, key=len, reverse=True)
_CONCEPT = re.compile(r"(?<![\w-])(" + "|".join(map(re.escape, _FORMS)) + r")(?![\w-])",
                      re.IGNORECASE)
_VITAL_NAME = {v.name: v.id for v in VITALS.values()}
_VITAL_ABBR = {v.abbreviation: v.id for v in VITALS.values()}
_VITAL = re.compile(r"(?i:\b(" + "|".join(_VITAL_NAME) + r")\b)|\b("
                    + "|".join(_VITAL_ABBR) + r")\b")
_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_NEGATION = re.compile(r"\b(?:denies|denied|no|negative for|without|not present|none)\b",
                       re.IGNORECASE)
_DURATION = re.compile(r"(\d+)\s?(days?|weeks?|d|wk)\b")
_SIDE = re.compile(r"\b(left|right)\b|\(([LR])\)", re.IGNORECASE)
_TREND = re.compile(r"\b(improving|getting better|better|worsening|getting worse|worse)\b",
                    re.IGNORECASE)
_AGE = re.compile(r"(?:\b(\d+) years old|\b(\d+)-year-old|^(?:age|aged|patient age is) (\d+)$)",
                  re.IGNORECASE)
# Every other word in a draft sentence must be one of these wording words.
FILLER = set("""the patient reports pt c o positive for present is past x sided now history
notable presentation includes having duration of side affected by course endorses complaint
noted started ago on trending says there measured was recorded""".split())
TRENDS = {"improving": "improving", "getting better": "improving", "better": "improving",
          "worsening": "worsening", "getting worse": "worsening", "worse": "worsening"}
_TREND_WORDS = "improving|worsening|getting better|getting worse"


def _days(count: str, unit: str) -> int:
    return int(count) * (7 if unit.startswith("w") else 1)


def _concept(form: str) -> str:
    try:
        return FORM_TO_CONCEPT[form.lower()]
    except KeyError:
        raise CheckError(f"Unknown concept: {form}") from None


# ---------------------------------------------------------------- sources

def _present(facts, segment, side, form, count, unit, trend):
    concept = _concept(form)
    if concept in facts["findings"]:
        raise CheckError(f"The source mentions {concept} twice.")
    facts["findings"][concept] = {
        "present": True, "side": side.lower() if side else None,
        "duration": _days(count, unit) if count else None,
        "trend": TRENDS[trend] if trend else None, "segment": segment}


def _denied(facts, segment, form):
    concept = _concept(form)
    if concept in facts["findings"]:
        raise CheckError(f"The source mentions {concept} twice.")
    facts["findings"][concept] = {"present": False, "segment": segment}


def _vital(facts, segment, item):
    match = re.fullmatch(r"(.+?) (\d+(?:\.\d+)?)\s?(?:°C|degrees Celsius|bpm|/min|beats per minute"
                         r"|%|percent|breaths/min)", item)
    if not match:
        raise CheckError(f"Unreadable vital sign: {item}")
    name = match[1].lower()
    vital = _VITAL_NAME.get(name) or _VITAL_ABBR.get(match[1])
    if vital is None:
        raise CheckError(f"Unknown vital sign: {item}")
    facts["vitals"][vital] = {"value": float(match[2]), "segment": segment}


def _narrative(source, facts):
    item = re.compile(rf"(?:(left|right) )?(.+?)(?: for (\d+) (days?|weeks?))?"
                      rf"(?:, now ({_TREND_WORDS}))?")
    for segment in re.split(r"(?<=\.) ", source):
        if match := re.fullmatch(r"(?:An? (\d+)-year-old|The patient) presents with (.+)\.", segment):
            if match[1]:
                facts["age"] = {"value": int(match[1]), "segment": segment}
            _present(facts, segment, *item.fullmatch(match[2]).groups())
        elif match := re.fullmatch(r"Also reports (.+)\.", segment):
            _present(facts, segment, *item.fullmatch(match[1]).groups())
        elif match := re.fullmatch(r"(?:Denies (.+)|No (.+))\.", segment):
            for form in re.split(r", | and | or ", match[1] or match[2]):
                _denied(facts, segment, form)
        elif match := re.fullmatch(r"Vitals: (.+)\.", segment):
            for part in match[1].split(", "):
                _vital(facts, segment, part)
        else:
            raise CheckError(f"Unreadable source sentence: {segment}")


def _fields(source, facts):
    item = re.compile(rf"(?:(left|right) )?(.+?)(?: x (\d+) (days?|weeks?))?(?:, ({_TREND_WORDS}))?")
    for line in source.split("\n"):
        field, _, value = line.partition(": ")
        if field == "Age":
            facts["age"] = {"value": int(value), "segment": line}
        elif field in ("Chief complaint", "Associated symptoms"):
            for part in value.split("; "):
                _present(facts, line, *item.fullmatch(part).groups())
        elif field == "Pertinent negatives":
            for form in value.split(", "):
                _denied(facts, line, form)
        elif field == "Vitals":
            for part in value.split("; "):
                _vital(facts, line, part)
        else:
            raise CheckError(f"Unreadable source line: {line}")


def _qa(source, facts):
    main = re.compile(rf"(?:(Left|Right) )?(.+?)(?:, (\d+) (days?|weeks?))?(?:, ({_TREND_WORDS}))?")
    yes = re.compile(rf"(?:, (left|right) side)?(?:, for (\d+) (days?|weeks?))?(?:, ({_TREND_WORDS}))?")
    for line in source.split("\n"):
        if match := re.fullmatch(r"Q: Age\? A: (\d+)\.", line):
            facts["age"] = {"value": int(match[1]), "segment": line}
        elif match := re.fullmatch(r"Q: Main concern\? A: (.+)\.", line):
            _present(facts, line, *main.fullmatch(match[1]).groups())
        elif match := re.fullmatch(r"Q: Any (.+)\? A: No\.", line):
            _denied(facts, line, match[1])
        elif match := re.fullmatch(r"Q: Any (.+)\? A: Yes(.*)\.", line):
            side, count, unit, trend = yes.fullmatch(match[2]).groups()
            _present(facts, line, side, match[1], count, unit, trend)
        elif match := re.fullmatch(r"Q: (.+)\? A: (.+)\.", line):
            _vital(facts, line, f"{match[1]} {match[2]}")
        else:
            raise CheckError(f"Unreadable source line: {line}")


def source_style(source: str) -> str:
    if source.startswith("Q: "):
        return "qa"
    if re.search(r"^Chief complaint: ", source, re.MULTILINE):
        return "fields"
    return "narrative"


def parse_source(source: str) -> dict:
    """Return {"age", "findings": {concept: {...}}, "vitals": {vital: {...}}} with segments."""
    facts = {"age": None, "findings": {}, "vitals": {}}
    try:
        {"qa": _qa, "fields": _fields, "narrative": _narrative}[source_style(source)](source, facts)
    except AttributeError:  # an item pattern did not match
        raise CheckError("Unreadable source item.") from None
    return facts


# ---------------------------------------------------------------- drafts

def parse_clause(text: str) -> dict:
    """Read one fact from a draft sentence or clause (without its final period)."""
    vitals = list(_VITAL.finditer(text))
    if vitals:
        numbers = _NUMBER.findall(text[:vitals[0].start()] + " " + text[vitals[0].end():])
        if len(vitals) != 1 or len(numbers) != 1 or _CONCEPT.search(text):
            raise CheckError(f"Expected one vital sign: {text}")
        name = vitals[0][1] and vitals[0][1].lower()
        vital = _VITAL_NAME[name] if name else _VITAL_ABBR[vitals[0][2]]
        return {"kind": "vital", "vital": vital, "value": float(numbers[0])}
    concepts = list(_CONCEPT.finditer(text))
    if not concepts:
        match = _AGE.search(text)
        if not match or len(_NUMBER.findall(text)) != 1:
            raise CheckError(f"No concept, vital sign or age: {text}")
        return {"kind": "age", "value": int(next(g for g in match.groups() if g))}
    if len(concepts) != 1:
        raise CheckError(f"Expected one concept: {text}")
    rest = text[:concepts[0].start()] + " " + text[concepts[0].end():]
    fact = {"kind": "finding", "concept": _concept(concepts[0][1]),
            "negated": bool(_NEGATION.search(rest)), "duration": None, "side": None,
            "trend": None}
    if match := _DURATION.search(rest):
        fact["duration"] = _days(*match.groups())
    if match := _SIDE.search(rest):
        fact["side"] = {"l": "left", "r": "right"}[(match[1] or match[2])[0].lower()]
    if match := _TREND.search(rest):
        fact["trend"] = TRENDS[match[1].lower()]
    attributes = [key for key in ("duration", "side", "trend") if fact[key]]
    if len(attributes) > 1 or (attributes and fact["negated"]):
        raise CheckError(f"More than one fact in: {text}")
    for pattern in (_NEGATION, _DURATION, _SIDE, _TREND):
        rest = pattern.sub(" ", rest)
    leftover = set(re.findall(r"[a-z0-9]+", rest.lower())) - FILLER
    if leftover:
        raise CheckError(f"Unexpected words {sorted(leftover)} in: {text}")
    fact["attribute"] = attributes[0] if attributes else None
    return fact


def label_clause(facts: dict, claim: dict) -> tuple[str, str | None]:
    """Return (label, source segment that conflicts or None)."""
    if claim["kind"] in ("vital", "age"):
        recorded = facts["age"] if claim["kind"] == "age" else facts["vitals"].get(claim["vital"])
        if recorded is None:
            return "unsupported", None
        if recorded["value"] == claim["value"]:
            return "supported", None
        return "contradicted", recorded["segment"]
    finding = facts["findings"].get(claim["concept"])
    if finding is None:
        return "unsupported", None
    if claim["negated"] or not finding["present"]:
        if claim["attribute"]:
            raise CheckError("A side, duration or trend on a finding the source denies.")
        if claim["negated"] != (not finding["present"]):
            return "contradicted", finding["segment"]
        return "supported", None
    attribute = claim["attribute"]
    if attribute is None:
        return "supported", None
    if finding[attribute] is None:
        raise CheckError(f"Partly supported: the source gives no {attribute}.")
    if finding[attribute] == claim[attribute]:
        return "supported", None
    return "contradicted", finding["segment"]


def check_row(row: dict) -> dict:
    """Derive labels for a row from its text. Returns labels, components and conflicts."""
    source, note = row["input"]["source"], row["input"]["generated_note"]
    facts = parse_source(source)
    labels, components, conflicts = [], [], []
    for sentence in split_sentences(note):
        if not sentence.text.endswith("."):
            raise CheckError("Every draft sentence must end with a period.")
        clauses = sentence.text[:-1].split(", and ")
        if len(clauses) > 2:
            raise CheckError("At most two facts per sentence.")
        results = [label_clause(facts, parse_clause(clause)) for clause in clauses]
        parts = [label for label, _ in results]
        if len(parts) == 2:
            if parts[0] == parts[1]:
                raise CheckError("A mixed sentence needs two different labels.")
            labels.append("mixed")
        else:
            labels.append(parts[0])
        components.append(parts)
        conflicts.append([segment for _, segment in results])
    return {"labels": labels, "components": components, "conflicts": conflicts}


def source_signature(source: str) -> tuple:
    """The label-relevant facts read back from a source, for cross-split leakage checks."""
    facts = parse_source(source)
    findings = tuple(sorted(
        (concept, f["present"], f.get("duration"), f.get("side"), f.get("trend"))
        for concept, f in facts["findings"].items()))
    vitals = tuple(sorted((vital, f["value"]) for vital, f in facts["vitals"].items()))
    return facts["age"] and facts["age"]["value"], findings, vitals
