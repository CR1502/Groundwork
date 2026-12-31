"""Sample structured v2 cases and draft plans before any text is written.

A case holds the source facts: age, findings (present or denied, with optional duration, side and
trend) and vital signs. A draft plan lists one fact per sentence with its intended label and error
type. Mixed plans may also contain sentences with two facts that carry different labels.
"""

from random import Random

from groundwork.data.vocab import ALL_POOLS, LATERALITY, TRENDS, VITALS

ERROR_TYPES = {
    "unsupported": ("invented_present", "invented_denied", "invented_vital", "invented_age"),
    "contradicted": ("polarity_flip", "duration_change", "laterality_swap", "trend_flip",
                     "number_change"),
}
ERROR_COUNT_WEIGHTS = (3, 3, 3, 2)  # zero to three errors per draft
ATTRIBUTES = ("duration", "side", "trend")


class Retry(Exception):
    """The sampled plan cannot be realised. The caller draws again from the same generator."""


def sample_duration(rng: Random) -> list:
    if rng.random() < 0.7:
        return [rng.randint(1, 14), "day"]
    return [rng.randint(1, 6), "week"]


def days(duration: list) -> int:
    count, unit = duration
    return count * (7 if unit == "week" else 1)


def sample_value(rng: Random, vital_id: str) -> float | int:
    vital = VITALS[vital_id]
    if vital.decimals:
        return round(rng.uniform(vital.low, vital.high), vital.decimals)
    return rng.randint(int(vital.low), int(vital.high))


def sample_case(rng: Random, pool: str) -> dict:
    """Draw the source facts for one synthetic patient."""
    concepts = list(ALL_POOLS[pool])
    n_present = rng.randint(2, 4)
    chosen = rng.sample(concepts, n_present + rng.randint(1, 3))
    if rng.random() < 0.6 and not any(c.lateral for c in chosen[:n_present]):
        # Most cases mention a side so that side sentences can be supported or contradicted.
        chosen[rng.randrange(n_present)] = rng.choice(
            [c for c in concepts if c.lateral and c not in chosen])
    findings = []
    for index, concept in enumerate(chosen):
        present = index < n_present
        finding = {"concept": concept.id, "present": present, "chief": index == 0,
                   "duration": None, "side": None, "trend": None}
        if present:
            if index == 0 or rng.random() < 0.45:
                finding["duration"] = sample_duration(rng)
            if concept.lateral:
                finding["side"] = rng.choice(LATERALITY)
            if rng.random() < 0.35:
                finding["trend"] = rng.choice(sorted(TRENDS))
        findings.append(finding)
    chosen_vitals = sorted(rng.sample(sorted(VITALS), rng.choice((0, 1, 2, 2, 3))))
    return {
        "pool": pool,
        "age": rng.randint(18, 90) if rng.random() < 0.85 else None,
        "findings": findings,
        "vitals": {vital: sample_value(rng, vital) for vital in chosen_vitals},
    }


def case_signature(case: dict) -> tuple:
    """The label-relevant source facts. No two cases in any split may share one."""
    findings = tuple(sorted(
        (f["concept"], f["present"], days(f["duration"]) if f["duration"] else None,
         f["side"], f["trend"]) for f in case["findings"]))
    return case["age"], findings, tuple(sorted(case["vitals"].items()))


def _changed_duration(rng: Random, duration: list) -> list:
    count, unit = duration
    while True:
        if rng.random() < 0.3:
            new = [count, "week" if unit == "day" else "day"]
        else:
            new = [max(1, count + rng.choice((-1, 1)) * rng.randint(1, 5)), unit]
        if days(new) != days(duration):
            return new


def _changed_number(rng: Random, value, low, high, change, decimals):
    sign = rng.choice((-1, 1))
    if decimals:
        delta = round(rng.uniform(*change), decimals)
    else:
        delta = rng.randint(int(change[0]), int(change[1]))
    new = value + sign * delta
    if not low <= new <= high:
        new = value - sign * delta
    return round(new, decimals) if decimals else int(new)


def _finding(concept, polarity, attribute=None, value=None):
    return {"kind": "finding", "concept": concept, "polarity": polarity,
            "attribute": attribute, "value": value}


class _Planner:
    """Draws facts for one draft, never using a concept, vital or the age twice."""

    def __init__(self, rng: Random, case: dict):
        self.rng = rng
        self.case = case
        self.used = set()
        self.source = {f["concept"]: f for f in case["findings"]}

    def _free_findings(self, present=None):
        return [f for f in self.case["findings"] if f["concept"] not in self.used
                and (present is None or f["present"] == present)]

    def _options(self, label: str, findings_only: bool) -> dict:
        """Map each feasible kind or error type to (candidates, build), build(candidate) -> fact."""
        rng = self.rng
        present = self._free_findings(True)
        with_attribute = {a: [f for f in present if f[a]] for a in ATTRIBUTES}
        options = {}
        if label == "supported":
            options["present"] = (present, lambda f: _finding(f["concept"], "present"))
            for attribute in ATTRIBUTES:
                options[attribute] = (with_attribute[attribute], lambda f, a=attribute: _finding(
                    f["concept"], "present", a, f[a]))
            options["denied"] = (self._free_findings(False),
                                 lambda f: _finding(f["concept"], "denied"))
        elif label == "unsupported":
            invented = [c for c in ALL_POOLS[self.case["pool"]]
                        if c.id not in self.source and c.id not in self.used]
            kinds = [None, "duration", "trend"] + (["side"] if any(c.lateral for c in invented)
                                                   else [])
            options["invented_present"] = (kinds if invented else [],
                                           lambda kind: self._invented(invented, kind))
            options["invented_denied"] = (invented, lambda c: _finding(c.id, "denied"))
        else:
            options["polarity_flip"] = (self._free_findings(), lambda f: _finding(
                f["concept"], "denied" if f["present"] else "present"))
            options["duration_change"] = (with_attribute["duration"], lambda f: _finding(
                f["concept"], "present", "duration", _changed_duration(rng, f["duration"])))
            options["laterality_swap"] = (with_attribute["side"], lambda f: _finding(
                f["concept"], "present", "side", "left" if f["side"] == "right" else "right"))
            options["trend_flip"] = (with_attribute["trend"], lambda f: _finding(
                f["concept"], "present", "trend",
                "improving" if f["trend"] == "worsening" else "worsening"))
        if not findings_only:
            options.update(self._numeric_options(label))
        return {kind: option for kind, option in options.items() if option[0]}

    def _invented(self, invented, kind):
        """A finding the source never mentions, optionally with a side, duration or trend."""
        rng = self.rng
        if kind == "side":
            return _finding(rng.choice([c for c in invented if c.lateral]).id, "present", "side",
                            rng.choice(LATERALITY))
        concept = rng.choice(invented).id
        if kind == "duration":
            return _finding(concept, "present", "duration", sample_duration(rng))
        if kind == "trend":
            return _finding(concept, "present", "trend", rng.choice(sorted(TRENDS)))
        return _finding(concept, "present")

    def _numeric_options(self, label: str) -> dict:
        rng, case = self.rng, self.case
        vitals = [v for v in sorted(VITALS) if ("vital", v) not in self.used]
        recorded = [v for v in vitals if v in case["vitals"]]
        age_free = ("age",) not in self.used
        has_age = case["age"] is not None and age_free

        def vital(vital_id, value):
            return {"kind": "vital", "vital": vital_id, "value": value}

        def age(value):
            return {"kind": "age", "value": value}

        def changed(item):
            if item == "age":
                return age(_changed_number(rng, case["age"], 18, 95, (3, 15), 0))
            v = VITALS[item]
            return vital(item, _changed_number(rng, case["vitals"][item], v.low, v.high,
                                               v.change, v.decimals))

        if label == "supported":
            return {"vital": (recorded, lambda v: vital(v, case["vitals"][v])),
                    "age": (["age"] if has_age else [], lambda _: age(case["age"]))}
        if label == "unsupported":
            missing = [v for v in vitals if v not in case["vitals"]]
            no_age = ["age"] if case["age"] is None and age_free else []
            return {"invented_vital": (missing, lambda v: vital(v, sample_value(rng, v))),
                    "invented_age": (no_age, lambda _: age(rng.randint(18, 90)))}
        return {"number_change": (recorded + (["age"] if has_age else []), changed)}

    def fact(self, label: str, findings_only: bool = False) -> dict:
        options = self._options(label, findings_only)
        if not options:
            raise Retry
        kind = self.rng.choice(sorted(options))
        candidates, build = options[kind]
        fact = build(self.rng.choice(candidates))
        fact["label"] = label
        fact["error_type"] = None if label == "supported" else kind
        key = fact["concept"] if fact["kind"] == "finding" else (
            ("vital", fact["vital"]) if fact["kind"] == "vital" else ("age",))
        self.used.add(key)
        return fact


def sample_draft(rng: Random, case: dict, mixed: bool = False) -> list[dict]:
    """Return one entry per sentence: {"label", "facts": [fact]} (two facts when mixed)."""
    count = rng.randint(2, 6)
    compound = rng.choice((1, 2)) if mixed else 0
    errors = rng.choices(range(4), weights=ERROR_COUNT_WEIGHTS)[0]
    errors = min(errors, count - compound)
    labels = ["supported"] * (count - compound - errors)
    labels += [rng.choice(("unsupported", "contradicted")) for _ in range(errors)]
    labels += ["mixed"] * compound
    rng.shuffle(labels)
    planner = _Planner(rng, case)
    plan = []
    for label in labels:
        if label == "mixed":
            first, second = rng.sample(("supported", "unsupported", "contradicted"), 2)
            facts = [planner.fact(first, True), planner.fact(second, True)]
        else:
            facts = [planner.fact(label)]
        plan.append({"label": label, "facts": facts})
    return plan
