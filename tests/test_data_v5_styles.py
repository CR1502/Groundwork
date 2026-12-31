"""The three v5 sealed layouts, pool D and wording W_D render, parse back and keep their markers."""

import re
from random import Random

import pytest

from groundwork.contract import normalize_source
from groundwork.data import labels
from groundwork.data.build_v2 import Cell, make_rows, validate_row
from groundwork.data.cases import days, sample_case
from groundwork.data.render import FAMILIES, render_fact, render_source
from groundwork.data.vocab import (ALL_POOLS, CONCEPTS, EXTRA_POOLS, POOL_OF, POOLS, SOURCE_STYLES,
                                   TRENDS, VITALS)

NEW_STYLES = ("bracket_list", "inline_list", "coded_list")
ALL_POOL_NAMES = "ABCD"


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
    assert SOURCE_STYLES["v5_sealed"] == NEW_STYLES


def test_pool_d_is_sealed_and_kept_out_of_the_earlier_pools():
    assert "D" not in POOLS and set(EXTRA_POOLS) == {"D"}
    assert ALL_POOLS == {**POOLS, **EXTRA_POOLS}
    pool = EXTRA_POOLS["D"]
    assert len(pool) == 14 and sum(c.lateral for c in pool) == 4
    assert all(CONCEPTS[c.id] is c and POOL_OF[c.id] == "D" for c in pool)
    earlier = {c.id for p in POOLS.values() for c in p}
    assert not earlier & {c.id for c in pool}


def test_pool_d_synonyms_name_the_same_condition():
    # "mouth ulcers" is broader than canker sores, so a source and a note could disagree.
    assert CONCEPTS["canker_sores"].forms == ("canker sores", "aphthous ulcers")


@pytest.mark.parametrize("style", NEW_STYLES)
def test_every_style_round_trips(style):
    for pool in ALL_POOL_NAMES:
        for i in range(300):
            case = sample_case(Random(i), pool)
            text, _ = render_source(Random(i + 1000), case, style)
            check_round_trip(case, text, style)


@pytest.mark.parametrize("style", NEW_STYLES)
def test_every_concept_form_parses(style, monkeypatch):
    from groundwork.data import render

    for present in (True, False):
        for pool in ALL_POOL_NAMES:
            concepts = ALL_POOLS[pool]
            for concept in concepts:
                for form_index in range(len(concept.forms)):
                    monkeypatch.setattr(render, "_source_form",
                                        lambda rng, cid, i=form_index: CONCEPTS[cid].forms[i]
                                        if i < len(CONCEPTS[cid].forms) else CONCEPTS[cid].forms[0])
                    chief = {"concept": concepts[0].id if concept is not concepts[0]
                             else concepts[1].id, "present": True, "chief": True,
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
        case = sample_case(Random(i), ALL_POOL_NAMES[i % 4])
        text, evidence = render_source(Random(i), case, style)
        assert evidence
        for key, value in evidence.items():
            assert value in text and "\n" not in value, (key, value)
        parsed = labels.parse_source(text)
        segments = {f["segment"] for f in parsed["findings"].values()}
        segments |= {f["segment"] for f in parsed["vitals"].values()}
        assert segments <= set(evidence.values())


@pytest.mark.parametrize("style", NEW_STYLES)
def test_new_layouts_round_trip_through_the_label_checker(style):
    """Whole rows, familiar and unfamiliar: the checker re-derives every generated label."""
    checked = 0
    for pool, wording, frames in (("A", "W_A", "sealed"), ("D", "W_D", None)):
        cell = Cell("sealed_test", f"{style}_{pool}_{wording}", pool, wording, 60, 1, (style,), frames)
        for index in range(60):
            seed = 7_000 + index
            for row in make_rows(1, cell, index, seed, sample_case(Random(seed), pool)):
                validate_row(row)
                assert labels.check_row(row)["labels"] == row["labels"]
                assert row["meta"]["source_style"] == style
                checked += 1
    assert checked == 120


def test_style_markers():
    for i in range(200):
        case = sample_case(Random(i), ALL_POOL_NAMES[i % 4])
        present = 1 + len([f for f in case["findings"][1:] if f["present"]])
        bracket = render_source(Random(1), case, "bracket_list")[0].split("\n")
        assert all(line.startswith(f"[{n}] ") for n, line in enumerate(bracket, 1))
        inline = render_source(Random(1), case, "inline_list")[0]
        assert "\n" not in inline and "(1) " in inline and "; (2) " in inline
        assert re.findall(r"\((\d+)\) ", inline) == [str(n) for n in range(1, present + 1)]
        assert not re.match(r"\s*(?:\(?\d+[.):]|\[\d+\]|[-*]) ", inline)
        coded = render_source(Random(1), case, "coded_list")[0].split("\n")
        codes = [re.match(r"([SV])(\d+): ", line) for line in coded]
        findings = [int(m[2]) for m in codes if m and m[1] == "S"]
        vitals = [int(m[2]) for m in codes if m and m[1] == "V"]
        assert findings == list(range(1, present + 1))
        assert vitals == list(range(1, len(case["vitals"]) + 1))
        uncoded = [line for line, m in zip(coded, codes) if not m]
        assert len(uncoded) == (case["age"] is not None) + 1  # the age and the denied line


@pytest.mark.parametrize("style", NEW_STYLES)
def test_the_normaliser_leaves_every_new_layout_unchanged(style):
    for i in range(400):
        case = sample_case(Random(i), ALL_POOL_NAMES[i % 4])
        text, _ = render_source(Random(i), case, style)
        assert normalize_source(text) == text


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
    "bracket_list": "[1] 54 at last birthday\n"
                    "[2] Principal: knee pain, site left, span 2 weeks, trajectory getting worse\n"
                    "[3] Further: cough, span 3 days\n[4] Parameter: heart rate value 88/min\n"
                    "[5] Lacking: nausea\n[6] Parameter: temperature value 38.1 °C",
    "inline_list": "Born 54 yr ago. Ailments: (1) knee pain, located left, spanning 2 weeks, "
                   "currently getting worse; (2) cough, spanning 3 days. Lacks nausea. "
                   "Bedside figures: heart rate registering 88/min, temperature registering 38.1 °C.",
    "coded_list": "Turned 54\nS1: knee pain / left / 2 weeks / getting worse\n"
                  "V1: heart rate / 88/min\nS2: cough / 3 days\nNegated: nausea\n"
                  "V2: temperature / 38.1 °C",
}
HAND_EVIDENCE = {
    "bracket_list": ("[2] Principal: knee pain, site left, span 2 weeks, trajectory getting worse",
                     "[5] Lacking: nausea"),
    "inline_list": ("(1) knee pain, located left, spanning 2 weeks, currently getting worse",
                    "Lacks nausea."),
    "coded_list": ("S1: knee pain / left / 2 weeks / getting worse", "Negated: nausea"),
}


@pytest.mark.parametrize("style", NEW_STYLES)
def test_hand_written_source_for_a_fixed_case(style, monkeypatch):
    from groundwork.data import render

    monkeypatch.setattr(render, "_source_form", lambda rng, cid: CONCEPTS[cid].forms[0])
    # Pin the random choices (order, vital units, trend wording) by trying seeds until one matches.
    for seed in range(400):
        text, evidence = render_source(Random(seed), HAND_CASE, style)
        if text == HAND_SOURCES[style]:
            check_round_trip(HAND_CASE, text, style)
            assert (evidence["finding:knee_pain"], evidence["finding:nausea"]) == HAND_EVIDENCE[style]
            parsed = labels.parse_source(text)
            assert parsed["findings"]["knee_pain"]["segment"] == HAND_EVIDENCE[style][0]
            return
    pytest.fail(f"No seed renders the hand-written {style} source.")


MALFORMED = [
    # bracket_list
    "[1] 54 at last birthday\n[3] Principal: cough",
    "[0] Principal: cough",
    "[01] Principal: cough",
    "[1] Principal: cough, span 3 days, site left",
    "[1] Principal: cough, span ",
    "[1] Principal: cough, span 3 daysworsening",
    "[1] Further: cough",
    "[1] Principal: cough\n[2] Principal: hiccups",
    "[1] Principal: cough\n[2] Parameter: heart rate 88/min",
    "[1] Principal: cough\n[2] Lacking: ",
    "[1] Principal: cough\n[2] 54 at birthday",
    "[1] Principal: cough\n2) Further: hiccups",
    # inline_list
    "Born 54 yr ago. Ailments: (1) cough; (3) hiccups.",
    "Ailments: (2) cough; (3) hiccups.",
    "Ailments: (1) cough, spanning 3 days, located left; (2) hiccups.",
    "Ailments: (1) cough (2) hiccups.",
    "Ailments: (1) cough; (2) hiccups",
    "Born 54 yr ago.\nAilments: (1) cough; (2) hiccups.",
    "Born 54 yr ago. Ailments: (1) cough; (2) hiccups. Ailments: (1) hives; (2) snoring.",
    "Ailments: (1) cough; (2) hiccups. Bedside figures: heart rate 88/min.",
    "Ailments: (1) cough; (2) hiccups. Lacks .",
    "Ailments: (1) cough; (2) hiccups. Lacks nausea",
    # coded_list
    "S2: cough",
    "S01: cough",
    "S1: cough / 3 days / left",
    "S1: cough / ",
    "S1: cough /left",
    "S1: cough\nV2: heart rate / 88/min",
    "S1: cough\nV1: heart rate 88/min",
    "V1: heart rate / 88/min\nNegated: nausea",
    "S1: cough\nNegated: ",
    "S1: cough\nTurned 54 years",
    "S1: cough\ns2: hiccups",
]


@pytest.mark.parametrize("source", MALFORMED)
def test_parsers_reject_malformed_items(source):
    with pytest.raises(labels.CheckError):
        labels.parse_source(source)


# ---------------------------------------------------------------- pool D and W_D in drafts

def _facts_for(concept, kind):
    """Every fact of one template kind for one concept, with every attribute value."""
    if kind == "present":
        return [{"kind": "finding", "concept": concept.id, "polarity": "present",
                 "attribute": None, "value": None}]
    if kind == "denied":
        return [{"kind": "finding", "concept": concept.id, "polarity": "denied",
                 "attribute": None, "value": None}]
    if kind == "duration":
        values = [[1, "day"], [9, "day"], [1, "week"], [4, "week"]]
    elif kind == "side":
        values = ["left", "right"] if concept.lateral else []
    else:
        values = sorted(TRENDS)
    return [{"kind": "finding", "concept": concept.id, "polarity": "present", "attribute": kind,
             "value": value} for value in values]


def test_w_d_has_every_template_kind():
    assert set(FAMILIES["W_D"]) == set(FAMILIES["W_A"])
    assert all(FAMILIES["W_D"][kind] for kind in FAMILIES["W_A"])


@pytest.mark.parametrize("kind", ["present", "denied", "duration", "side", "trend"])
def test_every_w_d_finding_template_parses_for_every_pool_d_form(kind):
    templates, forms = set(), set()
    for concept in EXTRA_POOLS["D"]:
        for fact in _facts_for(concept, kind):
            for seed in range(40):
                rendered = dict(fact)
                sentence = render_fact(Random(seed), "W_D", rendered, None)
                templates.add(rendered["template"])
                forms.add(rendered["form"])
                assert sentence.endswith(".")
                claim = labels.parse_clause(sentence[:-1])
                assert claim["kind"] == "finding" and claim["concept"] == concept.id
                assert claim["negated"] == (kind == "denied")
                assert claim["attribute"] == (None if kind in ("present", "denied") else kind)
                if kind == "duration":
                    assert claim["duration"] == days(fact["value"])
                elif kind in ("side", "trend"):
                    assert claim[kind] == fact["value"]
    assert templates == {f"W_D.{kind}.{i}" for i in range(len(FAMILIES["W_D"][kind]))}
    lateral = [c for c in EXTRA_POOLS["D"] if c.lateral or kind != "side"]
    assert forms == {form for concept in lateral for form in concept.forms}


def test_every_w_d_vital_and_age_template_parses():
    templates = set()
    for vital in VITALS.values():
        for value in (vital.low, vital.high):
            for seed in range(20):
                fact = {"kind": "vital", "vital": vital.id, "value": value}
                sentence = render_fact(Random(seed), "W_D", fact, None)
                templates.add(fact["template"])
                claim = labels.parse_clause(sentence[:-1])
                assert claim == {"kind": "vital", "vital": vital.id, "value": float(value)}
    for age in (18, 54, 90):
        for seed in range(20):
            fact = {"kind": "age", "value": age}
            sentence = render_fact(Random(seed), "W_D", fact, None)
            templates.add(fact["template"])
            assert labels.parse_clause(sentence[:-1]) == {"kind": "age", "value": age}
    assert templates == {f"W_D.{kind}.{i}" for kind in ("vital", "age")
                         for i in range(len(FAMILIES["W_D"][kind]))}


def test_w_d_denials_read_as_denials():
    """A W_D denial must contradict a present finding and support a denied one."""
    source = "[1] Principal: hiccups\n[2] Lacking: snoring"
    facts = labels.parse_source(source)
    for template in FAMILIES["W_D"]["denied"]:
        for form, expected in (("hiccups", "contradicted"), ("snoring", "supported"),
                               ("hives", "unsupported")):
            claim = labels.parse_clause(template.format(c=form, C=form.capitalize())[:-1])
            assert claim["negated"]
            assert labels.label_clause(facts, claim)[0] == expected
