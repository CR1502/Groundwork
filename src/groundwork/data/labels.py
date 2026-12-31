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
# "asymptomatic regarding" and "nil" are W_D denials. No earlier source or draft has these words.
_NEGATION = re.compile(r"\b(?:denies|denied|no|negative for|without|not present|none"
                       r"|asymptomatic regarding|nil)\b", re.IGNORECASE)
_DURATION = re.compile(r"(\d+)\s?(days?|weeks?|d|wk)\b")
_SIDE = re.compile(r"\b(left|right)\b|\(([LR])\)", re.IGNORECASE)
_TREND = re.compile(r"\b(improving|getting better|better|worsening|getting worse|worse)\b",
                    re.IGNORECASE)
_AGE = re.compile(r"(?:\b(\d+) years old|\b(\d+)-year-old|^(?:age|aged|patient age is) (\d+)$"
                  r"|^presently (\d+) yrs$)", re.IGNORECASE)
# Every other word in a draft sentence must be one of these wording words. The last line is W_D.
FILLER = set("""the patient reports pt c o positive for present is past x sided now history
notable presentation includes having duration of side affected by course endorses complaint
noted started ago on trending says there measured was recorded
experiencing acknowledges upon questioning onset prior persisting localized progressively
""".split())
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


_PAREN = re.compile(
    rf"(?:(?P<side>left|right) )?(?P<form>.+?)(?: \((?:(?P<count>\d+) (?P<unit>days?|weeks?)"
    rf"(?:, (?P<t1>{_TREND_WORDS}))?|(?P<t2>{_TREND_WORDS}))\))?")
_DASH = re.compile(rf"(?P<form>.+?)(?: - (?P<side>left|right) side)?"
                   rf"(?: - (?P<count>\d+) (?P<unit>days?|weeks?))?(?: - (?P<trend>{_TREND_WORDS}))?")
_DETAIL = re.compile(rf"present(?:; (?P<primary>primary))?(?:; (?P<side>left|right))?"
                     rf"(?:; (?P<count>\d+) (?P<unit>days?|weeks?))?(?:; (?P<trend>{_TREND_WORDS}))?")


def _item_groups(match):
    """(side, form, count, unit, trend) from a named-group item match."""
    groups = match.groupdict()
    trend = groups.get("trend") or groups.get("t1") or groups.get("t2")
    return groups["side"], groups["form"], groups["count"], groups["unit"], trend


def _bullets(source, facts):
    for line in source.split("\n"):
        text = line[2:]
        if match := re.fullmatch(r"Age (\d+)", text):
            facts["age"] = {"value": int(match[1]), "segment": line}
        elif match := re.fullmatch(r"(?:Main problem|Also): (.+)", text):
            _present(facts, line, *_item_groups(_PAREN.fullmatch(match[1])))
        elif match := re.fullmatch(r"Negative: (.+)", text):
            for form in match[1].split(", "):
                _denied(facts, line, form)
        elif match := re.fullmatch(r"Vitals: (.+)", text):
            for part in match[1].split(", "):
                _vital(facts, line, part)
        else:
            raise CheckError(f"Unreadable source line: {line}")


def _numbered(source, facts):
    for number, line in enumerate(source.split("\n"), 1):
        match = re.fullmatch(r"(\d+)\. (.+)", line)
        if not match or int(match[1]) != number:
            raise CheckError(f"Unreadable source line: {line}")
        text = match[2]
        if found := re.fullmatch(r"Patient aged (\d+)", text):
            facts["age"] = {"value": int(found[1]), "segment": line}
        elif found := re.fullmatch(r"(?:Seen for|Additionally) (.+)", text):
            _present(facts, line, *_item_groups(_DASH.fullmatch(found[1])))
        elif found := re.fullmatch(r"No sign of (.+)", text):
            _denied(facts, line, found[1])
        elif found := re.fullmatch(r"(.+) measured at (.+)", text):
            _vital(facts, line, f"{found[1]} {found[2]}")
        else:
            raise CheckError(f"Unreadable source line: {line}")


_COMPLAINT = re.compile(
    rf"(?P<form>.+?)(?:, side (?P<side>left|right))?"
    rf"(?:, duration (?P<count>\d+) (?P<unit>days?|weeks?))?"
    rf"(?:, course (?P<trend>{_TREND_WORDS}))?")
_BRACKET = re.compile(
    rf"(?P<form>[^\[\]]+?)(?: \[side: (?P<side>left|right)\])?"
    rf"(?: \[duration: (?P<count>\d+) (?P<unit>days?|weeks?)\])?"
    rf"(?: \[trend: (?P<trend>{_TREND_WORDS})\])?")
_SHORT = re.compile(r"(?:(?P<side>[LR]) )?(?P<form>.+?)(?: (?P<count>\d+)(?P<unit>d|wk))?"
                    r"(?: (?P<trend>impr|wors))?")
_SHORT_TREND = {"impr": "improving", "wors": "worsening"}


def _paren_list(source, facts):
    for number, line in enumerate(source.split("\n"), 1):
        match = re.fullmatch(r"(\d+)\) (.+)", line)
        if not match or int(match[1]) != number:
            raise CheckError(f"Unreadable source line: {line}")
        text = match[2]
        if found := re.fullmatch(r"Years lived: (\d+)", text):
            facts["age"] = {"value": int(found[1]), "segment": line}
        elif found := re.fullmatch(r"(?:Lead|Extra) issue: (.+)", text):
            _present(facts, line, *_item_groups(_COMPLAINT.fullmatch(found[1])))
        elif found := re.fullmatch(r"Ruled out: (.+)", text):
            for form in found[1].split(", "):
                _denied(facts, line, form)
        elif found := re.fullmatch(r"Observed (.+) of (.+)", text):
            _vital(facts, line, f"{found[1]} {found[2]}")
        else:
            raise CheckError(f"Unreadable source line: {line}")


def _problem_list(source, facts):
    problems = 0
    for line in source.split("\n"):
        if found := re.fullmatch(r"Problem (\d+): (.+)", line):
            problems += 1
            if int(found[1]) != problems:
                raise CheckError(f"Problems must count up from 1: {line}")
            _present(facts, line, *_item_groups(_BRACKET.fullmatch(found[2])))
        elif found := re.fullmatch(r"Demographics: (\d+) years", line):
            facts["age"] = {"value": int(found[1]), "segment": line}
        elif found := re.fullmatch(r"Excluded: (.+)", line):
            for form in found[1].split(", "):
                _denied(facts, line, form)
        elif found := re.fullmatch(r"Vital sign: (.+) = (.+)", line):
            _vital(facts, line, f"{found[1]} {found[2]}")
        else:
            raise CheckError(f"Unreadable source line: {line}")
    if not problems:
        raise CheckError("A problem list needs at least one problem.")


def _shorthand(source, facts):
    if "\n" in source or not source.startswith("Hx: "):
        raise CheckError("Unreadable shorthand.")
    for segment in source[4:].split("; "):
        if found := re.fullmatch(r"(\d+)yo", segment):
            facts["age"] = {"value": int(found[1]), "segment": segment}
        elif found := re.fullmatch(r"neg (.+)", segment):
            for form in found[1].split(" & "):
                _denied(facts, segment, form)
        elif found := re.fullmatch(r"([A-Za-z0-9]+)=(.+)", segment):
            _vital(facts, segment, f"{found[1]} {found[2]}")
        else:
            groups = _SHORT.fullmatch(segment).groupdict()
            side = {"L": "left", "R": "right"}.get(groups["side"])
            unit = {"d": "days", "wk": "weeks"}.get(groups["unit"])
            _present(facts, segment, side, groups["form"], groups["count"], unit,
                     _SHORT_TREND.get(groups["trend"]))


_SITE = re.compile(
    rf"(?P<form>.+?)(?:, site (?P<side>left|right))?"
    rf"(?:, span (?P<count>\d+) (?P<unit>days?|weeks?))?"
    rf"(?:, trajectory (?P<trend>{_TREND_WORDS}))?")
_LOCATED = re.compile(
    rf"(?P<form>.+?)(?:, located (?P<side>left|right))?"
    rf"(?:, spanning (?P<count>\d+) (?P<unit>days?|weeks?))?"
    rf"(?:, currently (?P<trend>{_TREND_WORDS}))?")
_SLASH = re.compile(
    rf"(?P<form>[^/]+?)(?: / (?P<side>left|right))?"
    rf"(?: / (?P<count>\d+) (?P<unit>days?|weeks?))?(?: / (?P<trend>{_TREND_WORDS}))?")


def _age(facts, segment, value):
    if facts["age"] is not None:
        raise CheckError("The source gives the age twice.")
    facts["age"] = {"value": int(value), "segment": segment}


def _bracket_list(source, facts):
    principal = 0
    for number, line in enumerate(source.split("\n"), 1):
        match = re.fullmatch(r"\[([1-9]\d*)\] (.+)", line)
        if not match or int(match[1]) != number:
            raise CheckError(f"Unreadable source line: {line}")
        text = match[2]
        if found := re.fullmatch(r"(\d+) at last birthday", text):
            _age(facts, line, found[1])
        elif found := re.fullmatch(r"(Principal|Further): (.+)", text):
            principal += found[1] == "Principal"
            _present(facts, line, *_item_groups(_SITE.fullmatch(found[2])))
        elif found := re.fullmatch(r"Lacking: (.+)", text):
            for form in found[1].split(", "):
                _denied(facts, line, form)
        elif found := re.fullmatch(r"Parameter: (.+) value (.+)", text):
            _vital(facts, line, f"{found[1]} {found[2]}")
        else:
            raise CheckError(f"Unreadable source line: {line}")
    if principal != 1:
        raise CheckError("A bracket list needs exactly one principal finding.")


def _inline_list(source, facts):
    if "\n" in source:
        raise CheckError("An inline list is one paragraph.")
    lists = 0
    for segment in re.split(r"(?<=\.) ", source):
        if found := re.fullmatch(r"Born (\d+) yr ago\.", segment):
            _age(facts, segment, found[1])
        elif found := re.fullmatch(r"Ailments: (.+)\.", segment):
            lists += 1
            for number, item in enumerate(found[1].split("; "), 1):
                match = re.fullmatch(r"\(([1-9]\d*)\) (.+)", item)
                if not match or int(match[1]) != number:
                    raise CheckError(f"Unreadable list item: {item}")
                _present(facts, item, *_item_groups(_LOCATED.fullmatch(match[2])))
        elif found := re.fullmatch(r"Lacks (.+)\.", segment):
            for form in found[1].split(", "):
                _denied(facts, segment, form)
        elif found := re.fullmatch(r"Bedside figures: (.+)\.", segment):
            for part in found[1].split(", "):
                match = re.fullmatch(r"(.+) registering (.+)", part)
                if not match:
                    raise CheckError(f"Unreadable vital sign: {part}")
                _vital(facts, segment, f"{match[1]} {match[2]}")
        else:
            raise CheckError(f"Unreadable source sentence: {segment}")
    if lists != 1:
        raise CheckError("An inline list needs exactly one list of ailments.")


def _coded_list(source, facts):
    codes = {"S": 0, "V": 0}
    for line in source.split("\n"):
        if found := re.fullmatch(r"([SV])([1-9]\d*): (.+)", line):
            codes[found[1]] += 1
            if int(found[2]) != codes[found[1]]:
                raise CheckError(f"Codes must count up from 1: {line}")
            if found[1] == "S":
                _present(facts, line, *_item_groups(_SLASH.fullmatch(found[3])))
            else:
                match = re.fullmatch(r"([^/]+) / (.+)", found[3])
                if not match:
                    raise CheckError(f"Unreadable vital sign: {line}")
                _vital(facts, line, f"{match[1]} {match[2]}")
        elif found := re.fullmatch(r"Turned (\d+)", line):
            _age(facts, line, found[1])
        elif found := re.fullmatch(r"Negated: (.+)", line):
            for form in found[1].split(" / "):
                _denied(facts, line, form)
        else:
            raise CheckError(f"Unreadable source line: {line}")
    if not codes["S"]:
        raise CheckError("A coded list needs at least one finding.")


def _table(source, facts):
    lines = source.split("\n")
    if lines[0] != "| Item | Detail |":
        raise CheckError("Unreadable table header.")
    primary = 0
    for line in lines[1:]:
        match = re.fullmatch(r"\| (.+?) \| (.+) \|", line)
        if not match:
            raise CheckError(f"Unreadable source line: {line}")
        name, value = match.groups()
        if name == "Age in years":
            facts["age"] = {"value": int(value), "segment": line}
        elif value == "absent":
            _denied(facts, line, name)
        elif value.startswith("present"):
            found = _DETAIL.fullmatch(value)
            if not found:
                raise CheckError(f"Unreadable source line: {line}")
            primary += bool(found["primary"])
            _present(facts, line, found["side"], name, found["count"], found["unit"],
                     found["trend"])
        elif value.startswith("reading "):
            _vital(facts, line, f"{name} {value[8:]}")
        else:
            raise CheckError(f"Unreadable source line: {line}")
    if primary != 1:
        raise CheckError("A table needs exactly one primary row.")


def _sections(source, facts):
    lines = source.split("\n")
    if len(lines) != 4 or lines[0] != "SUBJECTIVE:" or lines[2] != "OBJECTIVE:":
        raise CheckError("Unreadable sections.")
    item = re.compile(rf"(?:(left|right) )?(.+?)(?: lasting (\d+) (days?|weeks?))?(?: and ({_TREND_WORDS}))?")
    for segment in re.split(r"(?<=\.) ", lines[1]):
        if match := re.fullmatch(r"(?:(\d+) y/o seen|Seen) for (.+)\.", segment):
            if match[1]:
                facts["age"] = {"value": int(match[1]), "segment": segment}
            _present(facts, segment, *item.fullmatch(match[2]).groups())
        elif match := re.fullmatch(r"Complains of (.+)\.", segment):
            _present(facts, segment, *item.fullmatch(match[1]).groups())
        elif match := re.fullmatch(r"ROS negative for (.+)\.", segment):
            for form in match[1].split(", "):
                _denied(facts, segment, form)
        else:
            raise CheckError(f"Unreadable source sentence: {segment}")
    for segment in re.split(r"(?<=\.) ", lines[3]):
        if segment == "No vitals recorded.":
            continue
        match = re.fullmatch(r"(.+) was (.+)\.", segment)
        if not match:
            raise CheckError(f"Unreadable source sentence: {segment}")
        _vital(facts, segment, f"{match[1]} {match[2]}")


def source_style(source: str) -> str:
    lines = source.split("\n")
    if source.startswith("Q: "):
        return "qa"
    if source.startswith("Hx: "):
        return "shorthand"
    # The v5 layouts. No earlier source starts a line with "[1] ", "S1: " or "V1: ", or has
    # "Ailments: ".
    if all(re.match(r"\[\d+\] ", line) for line in lines):
        return "bracket_list"
    if re.search(r"^[SV]\d+: ", source, re.MULTILINE):
        return "coded_list"
    if re.search(r"(?:^|\. )Ailments: ", source):
        return "inline_list"
    if all(re.match(r"\d+\) ", line) for line in lines):
        return "paren_list"
    if re.search(r"^Problem \d+: ", source, re.MULTILINE):
        return "problem_list"
    if lines[0] == "| Item | Detail |" and all(
            line.startswith("| ") and line.endswith(" |") for line in lines):
        return "table"
    if lines[0] == "SUBJECTIVE:" and "OBJECTIVE:" in lines[1:]:
        return "sections"
    if all(line.startswith("- ") for line in lines):
        return "bullets"
    if all(re.match(r"\d+\. ", line) for line in lines):
        return "numbered"
    if re.search(r"^Chief complaint: ", source, re.MULTILINE):
        return "fields"
    return "narrative"


def parse_source(source: str) -> dict:
    """Return {"age", "findings": {concept: {...}}, "vitals": {vital: {...}}} with segments."""
    facts = {"age": None, "findings": {}, "vitals": {}}
    parsers = {"qa": _qa, "fields": _fields, "narrative": _narrative, "bullets": _bullets,
               "numbered": _numbered, "table": _table, "sections": _sections,
               "paren_list": _paren_list, "problem_list": _problem_list,
               "shorthand": _shorthand, "bracket_list": _bracket_list,
               "inline_list": _inline_list, "coded_list": _coded_list}
    try:
        parsers[source_style(source)](source, facts)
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
