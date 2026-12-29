"""Write v2 sources and drafts from structured cases, and build the copy-v1 answer key.

Each source style records the segment (sentence or line) that states each fact, so a
contradiction can quote it. Draft wording comes from three template families. W_A is used for
training, W_C for the unfamiliar development split and W_B only in the sealed test.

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
    render = {"narrative": _narrative, "fields": _fields, "qa": _qa}[style]
    head, rest, joiner = render(rng, case, chief, others, denied, vitals, forms, units,
                                trend_words)
    rng.shuffle(rest)
    segments = head + rest
    evidence = {key: text for text, keys in segments for key in keys}
    return joiner.join(text for text, _ in segments), evidence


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
