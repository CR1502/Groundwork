"""Write v2 sources and drafts from structured cases, and build the copy-v1 answer key.

Each source style records the segment (sentence, line or list item) that states each fact, so a
contradiction can quote it. Draft wording comes from template families. W_A is used for training,
W_C for the unfamiliar development split, W_B in the v2 to v4 sealed tests and W_D only in the v5
sealed test.

Familiar sealed sentences must never appear verbatim in training. A "frame" is a template with
everything except the numbers that vary inside it (concept and form, or vital and unit, or the age).
Frames are split by hash: training uses the train frames and familiar sealed cells use the rest.
"""

import hashlib
from random import Random

from groundwork.data.cases import Retry
from groundwork.data.vocab import CONCEPTS, POOL_OF, TREND_SHORT, TRENDS, UNITS, VITALS, format_value

FAMILIES = {
    "W_A": {
        "present": ("The patient reports {c}.", "Reports {c}.", "Positive for {c}.",
                    "Pt c/o {c}.", "{C} present."),
        "denied": ("The patient denies {c}.", "Denies {c}.", "Negative for {c}.", "No {c}.",
                   "Without {c}."),
        "duration": ("The patient reports {c} for {dl}.", "Reports {c} for the past {dl}.",
                     "{C} x{ds}.", "Positive for {c} x {dl}."),
        "side": ("The patient reports {s} {c}.", "{S}-sided {c}.", "{C} ({s1})."),
        "trend": ("The patient reports {ta} {c}.", "{C}, now {t}.", "{C}, {tw}."),
        "vital": ("{Vn} is {v}.", "{va} {v}."),
        "age": ("The patient is {a} years old.", "{a}-year-old patient.", "Age {a}."),
    },
    "W_C": {
        "present": ("History is notable for {c}.", "Presentation includes {c}."),
        "denied": ("There is no {c}.", "Patient denies having {c}."),
        "duration": ("Duration of {c}: {dl}.",),
        "side": ("{S} side affected by {c}.",),
        "trend": ("Course of {c}: {t}.",),
        "vital": ("Measured {vn} was {v}.",),
        "age": ("Patient age is {a}.",),
    },
    "W_B": {
        "present": ("Patient endorses {c}.", "Complaint of {c} noted."),
        "denied": ("Patient says there is no {c}.", "{C}: none."),
        "duration": ("{C} started {dl} ago.",),
        "side": ("{C} on the {s}.",),
        "trend": ("{C} trending {tw}.",),
        "vital": ("Recorded {vn}: {v}.",),
        "age": ("Aged {a}.",),
    },
    # Sealed for the v5 test. No word here occurs in an earlier family, pool, source style or the
    # v1 data, and no two fields are adjacent, so no two-word phrase is shared with W_A, W_B or W_C.
    "W_D": {
        "present": ("Experiencing {c}.", "Acknowledges {c}."),
        "denied": ("Asymptomatic regarding {c}.", "Nil {c} upon questioning."),
        "duration": ("{C}, onset {dl} prior.", "{C} persisting {dl}."),
        "side": ("{C}, localized {s}.",),
        "trend": ("{C} progressively {tw}.",),
        "vital": ("{Vn} charted {v}.",),
        "age": ("Presently {a} yrs.",),
    },
}
HELD_OUT_PERCENT = 30


def capital(text: str) -> str:
    return text[:1].upper() + text[1:]


def duration_text(duration: list, short: bool = False) -> str:
    count, unit = duration
    singular, plural, abbreviation = UNITS[unit]
    if short:
        return f"{count}{abbreviation}"
    return f"{count} {singular if count == 1 else plural}"


def vital_text(vital_id: str, value, unit_index: int) -> str:
    vital = VITALS[vital_id]
    return vital.units[unit_index].format(format_value(vital, value))


# ---------------------------------------------------------------- sources

def _source_form(rng: Random, concept_id: str) -> str:
    forms = CONCEPTS[concept_id].forms
    return forms[0] if len(forms) == 1 or rng.random() < 0.65 else rng.choice(forms[1:])


def _join_list(items: list[str], last: str) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + f" {last} " + items[-1]


def render_source(rng: Random, case: dict, style: str) -> tuple[str, dict]:
    """Return the source text and the segment that states each fact."""
    forms = {f["concept"]: _source_form(rng, f["concept"]) for f in case["findings"]}
    chief = case["findings"][0]
    others = [f for f in case["findings"][1:] if f["present"]]
    denied = [f for f in case["findings"] if not f["present"]]
    rng.shuffle(others)
    rng.shuffle(denied)
    vitals = list(case["vitals"].items())
    rng.shuffle(vitals)
    units = {vital: rng.randrange(len(VITALS[vital].units)) for vital, _ in vitals}
    trend_words = {f["concept"]: rng.choice(TRENDS[f["trend"]]) for f in case["findings"]
                   if f["trend"]}
    if style in ("sections", "inline_list"):
        render = {"sections": _sections, "inline_list": _inline_list}[style]
        return render(rng, case, chief, others, denied, vitals, forms, units, trend_words)
    render = {"narrative": _narrative, "fields": _fields, "qa": _qa, "bullets": _bullets,
              "table": _table, "numbered": _numbered, "paren_list": _paren_list,
              "problem_list": _problem_list, "shorthand": _shorthand,
              "bracket_list": _bracket_list, "coded_list": _coded_list}[style]
    head, rest, joiner = render(rng, case, chief, others, denied, vitals, forms, units,
                                trend_words)
    rng.shuffle(rest)
    segments = head + rest
    if style == "numbered":
        segments = [(f"{number}. {text}", keys) for number, (text, keys) in enumerate(segments, 1)]
    elif style == "paren_list":
        segments = [(f"{number}) {text}", keys) for number, (text, keys) in enumerate(segments, 1)]
    elif style == "bracket_list":
        segments = [(f"[{number}] {text}", keys) for number, (text, keys) in enumerate(segments, 1)]
    elif style == "problem_list":
        count = 0
        for position, (text, keys) in enumerate(segments):
            if text.startswith("Problem @: "):
                count += 1
                segments[position] = (text.replace("@", str(count), 1), keys)
    elif style == "coded_list":
        counts = {"S": 0, "V": 0}  # finding and vital codes, each numbered in display order
        for position, (text, keys) in enumerate(segments):
            if text[:3] in ("S@:", "V@:"):
                counts[text[0]] += 1
                segments[position] = (text.replace("@", str(counts[text[0]]), 1), keys)
    elif style == "table":
        segments = [("| Item | Detail |", [])] + segments
    evidence = {key: text for text, keys in segments for key in keys}
    text = joiner.join(text for text, _ in segments)
    return ("Hx: " + text if style == "shorthand" else text), evidence


def _item(finding, forms, trend_words, duration_prefix, trend_prefix):
    text = forms[finding["concept"]]
    if finding["side"]:
        text = f"{finding['side']} {text}"
    if finding["duration"]:
        text += f"{duration_prefix}{duration_text(finding['duration'])}"
    if finding["trend"]:
        text += f"{trend_prefix}{trend_words[finding['concept']]}"
    return text


def _narrative(rng, case, chief, others, denied, vitals, forms, units, trend_words):
    age = case["age"]
    article = "An" if age is not None and (str(age).startswith("8") or age in (11, 18)) else "A"
    opening = f"{article} {age}-year-old" if age is not None else "The patient"
    item = _item(chief, forms, trend_words, " for ", ", now ")
    head = [(f"{opening} presents with {item}.", ["age", f"finding:{chief['concept']}"])]
    rest = [(f"Also reports {_item(f, forms, trend_words, ' for ', ', now ')}.",
             [f"finding:{f['concept']}"]) for f in others]
    if denied:
        names = [forms[f["concept"]] for f in denied]
        text = rng.choice((f"Denies {_join_list(names, 'and')}.", f"No {_join_list(names, 'or')}."))
        rest.append((text, [f"finding:{f['concept']}" for f in denied]))
    if vitals:
        items = [f"{VITALS[v].name} {vital_text(v, value, units[v])}" for v, value in vitals]
        rest.append((f"Vitals: {', '.join(items)}.", [f"vital:{v}" for v, _ in vitals]))
    return head, rest, " "


def _fields(rng, case, chief, others, denied, vitals, forms, units, trend_words):
    head = []
    if case["age"] is not None:
        head.append((f"Age: {case['age']}", ["age"]))
    item = _item(chief, forms, trend_words, " x ", ", ")
    head.append((f"Chief complaint: {item}", [f"finding:{chief['concept']}"]))
    rest = []
    if others:
        items = [_item(f, forms, trend_words, " x ", ", ") for f in others]
        rest.append((f"Associated symptoms: {'; '.join(items)}",
                     [f"finding:{f['concept']}" for f in others]))
    if denied:
        rest.append((f"Pertinent negatives: {', '.join(forms[f['concept']] for f in denied)}",
                     [f"finding:{f['concept']}" for f in denied]))
    if vitals:
        abbreviate = rng.random() < 0.5
        items = [f"{VITALS[v].abbreviation if abbreviate else VITALS[v].name} "
                 f"{vital_text(v, value, units[v])}" for v, value in vitals]
        rest.append((f"Vitals: {'; '.join(items)}", [f"vital:{v}" for v, _ in vitals]))
    return head, rest, "\n"


def _qa(rng, case, chief, others, denied, vitals, forms, units, trend_words):
    head = []
    if case["age"] is not None:
        head.append((f"Q: Age? A: {case['age']}.", ["age"]))
    item = capital(_item(chief, forms, trend_words, ", ", ", "))
    head.append((f"Q: Main concern? A: {item}.", [f"finding:{chief['concept']}"]))
    rest = []
    for finding in others:
        answer = "Yes"
        if finding["side"]:
            answer += f", {finding['side']} side"
        if finding["duration"]:
            answer += f", for {duration_text(finding['duration'])}"
        if finding["trend"]:
            answer += f", {trend_words[finding['concept']]}"
        rest.append((f"Q: Any {forms[finding['concept']]}? A: {answer}.",
                     [f"finding:{finding['concept']}"]))
    for finding in denied:
        rest.append((f"Q: Any {forms[finding['concept']]}? A: No.",
                     [f"finding:{finding['concept']}"]))
    for vital, value in vitals:
        rest.append((f"Q: {capital(VITALS[vital].name)}? A: {vital_text(vital, value, units[vital])}.",
                     [f"vital:{vital}"]))
    return head, rest, "\n"


def _paren_item(finding, forms, trend_words):
    """Side first, then the form, then (duration, trend) in parentheses."""
    text = forms[finding["concept"]]
    if finding["side"]:
        text = f"{finding['side']} {text}"
    extras = []
    if finding["duration"]:
        extras.append(duration_text(finding["duration"]))
    if finding["trend"]:
        extras.append(trend_words[finding["concept"]])
    return f"{text} ({', '.join(extras)})" if extras else text


def _vital_parts(rng, vitals, units):
    """(name or abbreviation, value text, vital id) for each vital, one style per source."""
    abbreviate = rng.random() < 0.5
    return [(VITALS[v].abbreviation if abbreviate else VITALS[v].name,
             vital_text(v, value, units[v]), v) for v, value in vitals]


def _vital_items(rng, vitals, units):
    return [(f"{name} {value}", v) for name, value, v in _vital_parts(rng, vitals, units)]


def _dash_item(finding, forms, trend_words):
    """Form, then ' - left side', ' - 3 days' and ' - worsening' for what the finding has."""
    parts = [forms[finding["concept"]]]
    if finding["side"]:
        parts.append(f"{finding['side']} side")
    if finding["duration"]:
        parts.append(duration_text(finding["duration"]))
    if finding["trend"]:
        parts.append(trend_words[finding["concept"]])
    return " - ".join(parts)


def _bullets(rng, case, chief, others, denied, vitals, forms, units, trend_words):
    head = []
    if case["age"] is not None:
        head.append((f"- Age {case['age']}", ["age"]))
    head.append((f"- Main problem: {_paren_item(chief, forms, trend_words)}",
                 [f"finding:{chief['concept']}"]))
    rest = [(f"- Also: {_paren_item(f, forms, trend_words)}", [f"finding:{f['concept']}"])
            for f in others]
    if denied:
        rest.append((f"- Negative: {', '.join(forms[f['concept']] for f in denied)}",
                     [f"finding:{f['concept']}" for f in denied]))
    if vitals:
        items = _vital_items(rng, vitals, units)
        rest.append((f"- Vitals: {', '.join(text for text, _ in items)}",
                     [f"vital:{v}" for _, v in items]))
    return head, rest, "\n"


def _numbered(rng, case, chief, others, denied, vitals, forms, units, trend_words):
    """One fact per line. The renderer adds the line numbers."""
    head = []
    if case["age"] is not None:
        head.append((f"Patient aged {case['age']}", ["age"]))
    head.append((f"Seen for {_dash_item(chief, forms, trend_words)}",
                 [f"finding:{chief['concept']}"]))
    rest = [(f"Additionally {_dash_item(f, forms, trend_words)}", [f"finding:{f['concept']}"])
            for f in others]
    rest += [(f"No sign of {forms[f['concept']]}", [f"finding:{f['concept']}"]) for f in denied]
    rest += [(f"{capital(name)} measured at {value}", [f"vital:{v}"])
             for name, value, v in _vital_parts(rng, vitals, units)]
    return head, rest, "\n"


def _attribute_item(finding, forms, trend_words):
    """Form, then ', side left', ', duration 3 days' and ', course worsening' for what it has."""
    text = forms[finding["concept"]]
    if finding["side"]:
        text += f", side {finding['side']}"
    if finding["duration"]:
        text += f", duration {duration_text(finding['duration'])}"
    if finding["trend"]:
        text += f", course {trend_words[finding['concept']]}"
    return text


def _paren_list(rng, case, chief, others, denied, vitals, forms, units, trend_words):
    """One fact per line. The renderer adds the "1) " markers."""
    head = []
    if case["age"] is not None:
        head.append((f"Years lived: {case['age']}", ["age"]))
    head.append((f"Lead issue: {_attribute_item(chief, forms, trend_words)}",
                 [f"finding:{chief['concept']}"]))
    rest = [(f"Extra issue: {_attribute_item(f, forms, trend_words)}", [f"finding:{f['concept']}"])
            for f in others]
    if denied:
        rest.append((f"Ruled out: {', '.join(forms[f['concept']] for f in denied)}",
                     [f"finding:{f['concept']}" for f in denied]))
    rest += [(f"Observed {name} of {value}", [f"vital:{v}"])
             for name, value, v in _vital_parts(rng, vitals, units)]
    return head, rest, "\n"


def _bracket_item(finding, forms, trend_words):
    """Form, then [side: left] [duration: 3 days] [trend: worsening] for what the finding has."""
    text = forms[finding["concept"]]
    if finding["side"]:
        text += f" [side: {finding['side']}]"
    if finding["duration"]:
        text += f" [duration: {duration_text(finding['duration'])}]"
    if finding["trend"]:
        text += f" [trend: {trend_words[finding['concept']]}]"
    return text


def _problem_list(rng, case, chief, others, denied, vitals, forms, units, trend_words):
    """Each positive finding is a "Problem N: " line. The renderer fills in N after shuffling."""
    head = []
    if case["age"] is not None:
        head.append((f"Demographics: {case['age']} years", ["age"]))
    head.append((f"Problem @: {_bracket_item(chief, forms, trend_words)}",
                 [f"finding:{chief['concept']}"]))
    rest = [(f"Problem @: {_bracket_item(f, forms, trend_words)}", [f"finding:{f['concept']}"])
            for f in others]
    if denied:
        rest.append((f"Excluded: {', '.join(forms[f['concept']] for f in denied)}",
                     [f"finding:{f['concept']}" for f in denied]))
    rest += [(f"Vital sign: {name} = {value}", [f"vital:{v}"])
             for name, value, v in _vital_parts(rng, vitals, units)]
    return head, rest, "\n"


SHORT_TREND = {"improving": "impr", "worsening": "wors"}


def _short_item(finding, forms):
    """[L ]form[ 3d][ wors], with weeks as wk."""
    text = forms[finding["concept"]]
    if finding["side"]:
        text = f"{finding['side'][0].upper()} {text}"
    if finding["duration"]:
        count, unit = finding["duration"]
        text += f" {count}{'wk' if unit == 'week' else 'd'}"
    if finding["trend"]:
        text += f" {SHORT_TREND[finding['trend']]}"
    return text


def _shorthand(rng, case, chief, others, denied, vitals, forms, units, trend_words):
    """One line of semicolon-separated abbreviations after "Hx: ". No list markers."""
    head = []
    if case["age"] is not None:
        head.append((f"{case['age']}yo", ["age"]))
    head.append((_short_item(chief, forms), [f"finding:{chief['concept']}"]))
    rest = [(_short_item(f, forms), [f"finding:{f['concept']}"]) for f in others]
    if denied:
        rest.append((f"neg {' & '.join(forms[f['concept']] for f in denied)}",
                     [f"finding:{f['concept']}" for f in denied]))
    abbreviations = {v: VITALS[v].abbreviation for v, _ in vitals}
    rest += [(f"{abbreviations[v]}={vital_text(v, value, units[v])}", [f"vital:{v}"])
             for v, value in vitals]
    return head, rest, "; "


def _site_item(finding, forms, trend_words):
    """Form, then ', site left', ', span 3 days' and ', trajectory worsening' for what it has."""
    text = forms[finding["concept"]]
    if finding["side"]:
        text += f", site {finding['side']}"
    if finding["duration"]:
        text += f", span {duration_text(finding['duration'])}"
    if finding["trend"]:
        text += f", trajectory {trend_words[finding['concept']]}"
    return text


def _bracket_list(rng, case, chief, others, denied, vitals, forms, units, trend_words):
    """One fact per line. The renderer adds the "[1] " markers."""
    head = []
    if case["age"] is not None:
        head.append((f"{case['age']} at last birthday", ["age"]))
    head.append((f"Principal: {_site_item(chief, forms, trend_words)}",
                 [f"finding:{chief['concept']}"]))
    rest = [(f"Further: {_site_item(f, forms, trend_words)}", [f"finding:{f['concept']}"])
            for f in others]
    if denied:
        rest.append((f"Lacking: {', '.join(forms[f['concept']] for f in denied)}",
                     [f"finding:{f['concept']}" for f in denied]))
    rest += [(f"Parameter: {name} value {value}", [f"vital:{v}"])
             for name, value, v in _vital_parts(rng, vitals, units)]
    return head, rest, "\n"


def _located_item(finding, forms, trend_words):
    """Form, then ', located left', ', spanning 3 days' and ', currently worsening'."""
    text = forms[finding["concept"]]
    if finding["side"]:
        text += f", located {finding['side']}"
    if finding["duration"]:
        text += f", spanning {duration_text(finding['duration'])}"
    if finding["trend"]:
        text += f", currently {trend_words[finding['concept']]}"
    return text


def _inline_list(rng, case, chief, others, denied, vitals, forms, units, trend_words):
    """One paragraph. The positive findings are "(1) ...; (2) ..." inside one sentence, so no line
    starts with a number. Each finding's evidence is its own numbered item."""
    positive = [chief] + others
    items = [f"({number}) {_located_item(f, forms, trend_words)}"
             for number, f in enumerate(positive, 1)]
    evidence = {f"finding:{f['concept']}": item for f, item in zip(positive, items)}
    sentences = []
    if case["age"] is not None:
        sentences.append(f"Born {case['age']} yr ago.")
        evidence["age"] = sentences[0]
    sentences.append(f"Ailments: {'; '.join(items)}.")
    rest = []
    if denied:
        rest.append((f"Lacks {', '.join(forms[f['concept']] for f in denied)}.",
                     [f"finding:{f['concept']}" for f in denied]))
    if vitals:
        parts = _vital_parts(rng, vitals, units)
        text = ", ".join(f"{name} registering {value}" for name, value, _ in parts)
        rest.append((f"Bedside figures: {text}.", [f"vital:{v}" for *_, v in parts]))
    rng.shuffle(rest)
    for text, keys in rest:
        sentences.append(text)
        evidence.update({key: text for key in keys})
    return " ".join(sentences), evidence


def _slash_item(finding, forms, trend_words):
    """Form, then ' / left', ' / 3 days' and ' / worsening' for what the finding has."""
    parts = [forms[finding["concept"]]]
    if finding["side"]:
        parts.append(finding["side"])
    if finding["duration"]:
        parts.append(duration_text(finding["duration"]))
    if finding["trend"]:
        parts.append(trend_words[finding["concept"]])
    return " / ".join(parts)


def _coded_list(rng, case, chief, others, denied, vitals, forms, units, trend_words):
    """One item per line. Finding lines are "S@: ", vital lines "V@: ". The renderer numbers each
    code in display order. The age and denied lines have no code."""
    head = []
    if case["age"] is not None:
        head.append((f"Turned {case['age']}", ["age"]))
    head.append((f"S@: {_slash_item(chief, forms, trend_words)}", [f"finding:{chief['concept']}"]))
    rest = [(f"S@: {_slash_item(f, forms, trend_words)}", [f"finding:{f['concept']}"])
            for f in others]
    if denied:
        rest.append((f"Negated: {' / '.join(forms[f['concept']] for f in denied)}",
                     [f"finding:{f['concept']}" for f in denied]))
    rest += [(f"V@: {name} / {value}", [f"vital:{v}"])
             for name, value, v in _vital_parts(rng, vitals, units)]
    return head, rest, "\n"


def _table(rng, case, chief, others, denied, vitals, forms, units, trend_words):
    """Item is a concept form or vital name. Side, duration and trend go in Detail."""
    head = []
    if case["age"] is not None:
        head.append((f"| Age in years | {case['age']} |", ["age"]))

    def row(finding, main=False):
        parts = ["present"] + (["primary"] if main else [])
        if finding["side"]:
            parts.append(finding["side"])
        if finding["duration"]:
            parts.append(duration_text(finding["duration"]))
        if finding["trend"]:
            parts.append(trend_words[finding["concept"]])
        return (f"| {capital(forms[finding['concept']])} | {'; '.join(parts)} |",
                [f"finding:{finding['concept']}"])

    head.append(row(chief, True))
    rest = [row(f) for f in others]
    rest += [(f"| {capital(forms[f['concept']])} | absent |", [f"finding:{f['concept']}"])
             for f in denied]
    for name, value, v in _vital_parts(rng, vitals, units):
        rest.append((f"| {capital(name)} | reading {value} |",
                     [f"vital:{v}"]))
    return head, rest, "\n"


def _sections(rng, case, chief, others, denied, vitals, forms, units, trend_words):
    """SUBJECTIVE and OBJECTIVE headers on their own lines, sentences after each."""
    item = _item(chief, forms, trend_words, " lasting ", " and ")
    opening = f"{case['age']} y/o seen for" if case["age"] is not None else "Seen for"
    first = (f"{opening} {item}.", ["age"] * (case["age"] is not None)
             + [f"finding:{chief['concept']}"])
    subjective = [(f"Complains of {_item(f, forms, trend_words, ' lasting ', ' and ')}.",
                   [f"finding:{f['concept']}"]) for f in others]
    if denied:
        subjective.append((f"ROS negative for {', '.join(forms[f['concept']] for f in denied)}.",
                           [f"finding:{f['concept']}" for f in denied]))
    rng.shuffle(subjective)
    objective = [(f"{capital(name)} was {value}.", [f"vital:{v}"])
                 for name, value, v in _vital_parts(rng, vitals, units)]
    if not objective:
        objective = [("No vitals recorded.", [])]
    subjective = [first] + subjective
    evidence = {key: text for text, keys in subjective + objective for key in keys}
    text = ("SUBJECTIVE:\n" + " ".join(t for t, _ in subjective) + "\nOBJECTIVE:\n"
            + " ".join(t for t, _ in objective))
    return text, evidence


# ---------------------------------------------------------------- drafts

class Frames:
    """Decide which frames belong to training and which to the familiar sealed cells."""

    def __init__(self, master_seed: int, mode: str | None):
        self.master_seed = master_seed
        self.mode = mode  # "train", "sealed" or None for no restriction

    def held_out(self, frame: tuple) -> bool:
        digest = hashlib.sha256(f"{self.master_seed}|frame|{frame!r}".encode()).hexdigest()
        return int(digest[:8], 16) % 100 < HELD_OUT_PERCENT

    def allows(self, family: str, fact: dict, frame: tuple) -> bool:
        # Only W_A wording with familiar concepts, vitals or ages can also occur in training.
        if self.mode is None or family != "W_A":
            return True
        if fact["kind"] == "finding" and POOL_OF[fact["concept"]] != "A":
            return True
        return self.held_out(frame) == (self.mode == "sealed")


def template_kind(fact: dict) -> str:
    if fact["kind"] != "finding":
        return fact["kind"]
    if fact["polarity"] == "denied":
        return "denied"
    return fact["attribute"] or "present"


def _candidates(family: str, fact: dict):
    """Yield (frame, template index, variant index) for every way to word the fact."""
    kind = template_kind(fact)
    for index in range(len(FAMILIES[family][kind])):
        if fact["kind"] == "finding":
            for form in range(len(CONCEPTS[fact["concept"]].forms)):
                yield (family, kind, index, fact["concept"], form), index, form
        elif fact["kind"] == "vital":
            for unit in range(len(VITALS[fact["vital"]].units)):
                yield (family, kind, index, fact["vital"], unit, fact["value"]), index, unit
        else:
            yield (family, kind, index, fact["value"]), index, 0


def render_fact(rng: Random, family: str, fact: dict, frames: Frames | None) -> str:
    """Word one fact as a sentence ending in a period. Records the template and form used."""
    options = [(index, variant) for frame, index, variant in _candidates(family, fact)
               if frames is None or frames.allows(family, fact, frame)]
    if not options:
        raise Retry  # no allowed frame for this fact
    index, variant = rng.choice(options)
    kind = template_kind(fact)
    template = FAMILIES[family][kind][index]
    fields = {}
    if fact["kind"] == "finding":
        form = CONCEPTS[fact["concept"]].forms[variant]
        fields = {"c": form, "C": capital(form)}
        fact["form"] = form
        value = fact["value"]
        if fact["attribute"] == "duration":
            fields.update(dl=duration_text(value), ds=duration_text(value, short=True))
        elif fact["attribute"] == "side":
            fields.update(s=value, S=capital(value), s1=value[0].upper())
        elif fact["attribute"] == "trend":
            fields.update(t=rng.choice(TRENDS[value]), ta=value, tw=TREND_SHORT[value])
    elif fact["kind"] == "vital":
        vital = VITALS[fact["vital"]]
        fields = {"vn": vital.name, "Vn": capital(vital.name), "va": vital.abbreviation,
                  "v": vital_text(fact["vital"], fact["value"], variant)}
    else:
        fields = {"a": fact["value"]}
    fact["template"] = f"{family}.{kind}.{index}"
    return template.format(**fields)


def _lower_first(text: str) -> str:
    return text[:1].lower() + text[1:] if text[1:2].islower() else text


def render_sentence(rng: Random, family: str, entry: dict, frames: Frames | None) -> str:
    """A single fact, or two facts joined into one mixed sentence."""
    if len(entry["facts"]) == 1:
        return render_fact(rng, family, entry["facts"][0], frames)
    first, second = (render_fact(rng, family, fact, None) for fact in entry["facts"])
    return f"{first[:-1]}, and {_lower_first(second)}"


def reason(fact: dict) -> str:
    if fact["kind"] == "finding":
        return f"The source does not mention {fact['form']}."
    if fact["kind"] == "vital":
        return f"The source does not mention {VITALS[fact['vital']].name}."
    return "The source does not mention the patient's age."


def evidence_key(fact: dict) -> str:
    if fact["kind"] == "finding":
        return f"finding:{fact['concept']}"
    return f"vital:{fact['vital']}" if fact["kind"] == "vital" else "age"


def copy_output(sentences: list[str], plan: list[dict], evidence: dict) -> dict:
    """The copy-v1 answer key for a draft with one fact per sentence."""
    output = {"status": "ok", "unsupported_claims": [], "contradicted_claims": [],
              "supported_claims": [], "confidence": "high"}
    for text, entry in zip(sentences, plan):
        fact = entry["facts"][0]
        if entry["label"] == "supported":
            output["supported_claims"].append(text)
        elif entry["label"] == "unsupported":
            output["unsupported_claims"].append({"claim": text, "reason": reason(fact)})
        else:
            output["contradicted_claims"].append(
                {"claim": text, "source_says": evidence[evidence_key(fact)]})
    if output["unsupported_claims"] or output["contradicted_claims"]:
        output["status"] = "requires_review"
    return output
