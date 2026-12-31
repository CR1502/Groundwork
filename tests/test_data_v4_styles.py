"""The three v4 sealed source styles render, parse back and keep their markers."""

import re
from random import Random

import pytest

from groundwork.data import labels
from groundwork.data.cases import days, sample_case
from groundwork.data.render import render_source
from groundwork.data.vocab import CONCEPTS, POOLS, SOURCE_STYLES, VITALS

NEW_STYLES = ("paren_list", "problem_list", "shorthand")


def check_round_trip(case, text, style):
    assert labels.source_style(text) == style
    parsed = labels.parse_source(text)
    assert (parsed["age"] and parsed["age"]["value"]) == case["age"]
    assert len(parsed["findings"]) == len(case["findings"])
    for finding in case["findings"]:
        got = parsed["findings"][finding["concept"]]
        assert got["present"] == finding["present"]
        if finding["present"]:
            assert got["side"] == finding["side"]
            assert got["duration"] == (days(finding["duration"]) if finding["duration"] else None)
            assert got["trend"] == finding["trend"]
    assert {v: f["value"] for v, f in parsed["vitals"].items()} == {
        v: float(value) for v, value in case["vitals"].items()}


def test_style_set():
    assert SOURCE_STYLES["v4_sealed"] == NEW_STYLES


@pytest.mark.parametrize("style", NEW_STYLES)
def test_every_style_round_trips(style):
    for pool in "ABC":
        for i in range(300):
            case = sample_case(Random(i), pool)
            text, _ = render_source(Random(i + 1000), case, style)
            check_round_trip(case, text, style)


@pytest.mark.parametrize("style", NEW_STYLES)
def test_every_concept_form_parses(style, monkeypatch):
    from groundwork.data import render

    for present in (True, False):
        for pool in "ABC":
            for concept in POOLS[pool]:
                for form_index in range(len(concept.forms)):
                    monkeypatch.setattr(render, "_source_form",
                                        lambda rng, cid, i=form_index: CONCEPTS[cid].forms[i]
                                        if i < len(CONCEPTS[cid].forms) else CONCEPTS[cid].forms[0])
                    chief = {"concept": POOLS[pool][0].id if concept is not POOLS[pool][0]
                             else POOLS[pool][1].id, "present": True, "chief": True,
                             "duration": [2, "week"], "side": None, "trend": "worsening"}
                    finding = {"concept": concept.id, "present": present, "chief": False,
                               "duration": [3, "day"] if present else None,
                               "side": "left" if present and concept.lateral else None,
                               "trend": "improving" if present else None}
                    case = {"pool": pool, "age": 41, "findings": [chief, finding],
                            "vitals": {v: VITALS[v].low for v in VITALS}}
                    text, _ = render_source(Random(form_index), case, style)
                    assert concept.forms[form_index].lower() in text.lower()
                    check_round_trip(case, text, style)


@pytest.mark.parametrize("style", NEW_STYLES)
def test_evidence_is_a_line_or_segment_of_the_source(style):
    for i in range(200):
        case = sample_case(Random(i), "ABC"[i % 3])
        text, evidence = render_source(Random(i), case, style)
        assert evidence
        for key, value in evidence.items():
            assert value in text and "\n" not in value, (key, value)
        parsed = labels.parse_source(text)
        segments = {f["segment"] for f in parsed["findings"].values()}
        assert segments <= set(evidence.values())


def test_style_markers():
    for i in range(100):
        case = sample_case(Random(i), "ABC"[i % 3])
        paren = render_source(Random(1), case, "paren_list")[0].split("\n")
        assert [line.split(") ")[0] for line in paren] == [str(n) for n in range(1, len(paren) + 1)]
        assert all(re.match(rf"{n}\) ", line) for n, line in enumerate(paren, 1))
        problems = render_source(Random(1), case, "problem_list")[0].split("\n")
        numbered = [line for line in problems if line.startswith("Problem ")]
        assert [line.split(":")[0] for line in numbered] == [
            f"Problem {n}" for n in range(1, len(numbered) + 1)]
        assert numbered and len(numbered) == 1 + len([f for f in case["findings"][1:]
                                                      if f["present"]])
        assert not any(re.match(r"\d+[.)] ", line) for line in problems)
        short = render_source(Random(1), case, "shorthand")[0]
        assert "\n" not in short and "; " in short
        assert not re.match(r"\s*(?:\d+[.)]|[-*]) ", short)


HAND_CASE = {
    "pool": "A", "age": 54, "vitals": {"heart_rate": 88, "temperature": 38.1},
    "findings": [
        {"concept": "knee_pain", "present": True, "chief": True, "duration": [2, "week"],
         "side": "left", "trend": "worsening"},
        {"concept": "cough", "present": True, "chief": False, "duration": [3, "day"],
         "side": None, "trend": None},
        {"concept": "nausea", "present": False, "chief": False, "duration": None,
         "side": None, "trend": None}],
}
HAND_SOURCES = {
    "paren_list": "1) Years lived: 54\n"
                  "2) Lead issue: knee pain, side left, duration 2 weeks, course getting worse\n"
                  "3) Extra issue: cough, duration 3 days\n"
                  "4) Observed heart rate of 88/min\n5) Ruled out: nausea\n"
                  "6) Observed temperature of 38.1 °C",
    "problem_list": "Demographics: 54 years\n"
                    "Problem 1: knee pain [side: left] [duration: 2 weeks] [trend: getting worse]\n"
                    "Vital sign: heart rate = 88/min\nProblem 2: cough [duration: 3 days]\n"
                    "Excluded: nausea\nVital sign: temperature = 38.1 °C",
    "shorthand": "Hx: 54yo; L knee pain 2wk wors; cough 3d; HR=88/min; neg nausea; T=38.1 °C",
}


@pytest.mark.parametrize("style", NEW_STYLES)
def test_hand_written_source_for_a_fixed_case(style, monkeypatch):
    from groundwork.data import render

    monkeypatch.setattr(render, "_source_form", lambda rng, cid: CONCEPTS[cid].forms[0])
    # Pin the random choices (order, vital units, trend wording) by trying seeds until one matches.
    for seed in range(400):
        text, _ = render_source(Random(seed), HAND_CASE, style)
        if text == HAND_SOURCES[style]:
            check_round_trip(HAND_CASE, text, style)
            return
    pytest.fail(f"No seed renders the hand-written {style} source.")


MALFORMED = [
    "1) Years lived: 5\n3) Lead issue: cough",
    "1) Years lived: 5\n2) Lead issue: cough, duration 3 daysworsening",
    "1) Lead issue: cough, course worsening, duration 3 days",
    "1) Lead issue: cough, duration ",
    "1) Lead issue: left cough",
    "1) Observed heart rate 88/min",
    "Problem 2: cough [duration: 3 days]",
    "Problem 1: cough [trend: worsening] [duration: 3 days]",
    "Problem 1: cough []",
    "Demographics: 5 years",
    "Hx: 5yo; cough 3 wks",
    "Hx: 5yo\n; cough",
    "Hx: 5yo; HR=",
]


@pytest.mark.parametrize("source", MALFORMED)
def test_parsers_reject_malformed_items(source):
    with pytest.raises(labels.CheckError):
        labels.parse_source(source)
