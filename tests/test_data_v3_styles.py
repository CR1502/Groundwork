"""The four v3 source styles render, parse back and keep their markers."""

from random import Random

import pytest

from groundwork import contract
from groundwork.data import labels
from groundwork.data.cases import days, sample_case
from groundwork.data.render import render_source
from groundwork.data.vocab import CONCEPTS, POOLS, VITALS

STYLES = ("narrative", "fields", "qa", "bullets", "sections", "table", "numbered")
NEW_STYLES = ("bullets", "sections", "table", "numbered")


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


@pytest.mark.parametrize("style", STYLES)
def test_every_style_round_trips(style):
    for pool in "ABC":
        for i in range(300):
            case = sample_case(Random(i), pool)
            text, _ = render_source(Random(i + 1000), case, style)
            check_round_trip(case, text, style)


@pytest.mark.parametrize("style", NEW_STYLES)
def test_every_concept_form_parses_in_new_styles(style, monkeypatch):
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


@pytest.mark.parametrize("style", STYLES)
def test_evidence_is_a_line_or_sentence_of_the_source(style):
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
    case = sample_case(Random(3), "A")
    bullets = render_source(Random(1), case, "bullets")[0].split("\n")
    assert all(line.startswith("- ") for line in bullets)
    sections = render_source(Random(1), case, "sections")[0].split("\n")
    assert sections[0] == "SUBJECTIVE:" and "OBJECTIVE:" in sections
    table = render_source(Random(1), case, "table")[0].split("\n")
    assert table[0] == "| Item | Detail |"
    assert all(line.startswith("| ") and line.endswith(" |") for line in table)
    numbered = render_source(Random(1), case, "numbered")[0].split("\n")
    assert [line.split(". ")[0] for line in numbered] == [str(n) for n in range(1, len(numbered) + 1)]


def test_numbered_source_keeps_draft_ids():
    source = "\n".join(f"{n}. Fact {n}" for n in range(1, 7))
    note = "The patient reports cough. Denies nausea. Age 40."
    for messages in (contract.build_messages(contract.IDS_V2, source, note),):
        user = messages[1]["content"]
        assert source in user
        draft = user.split("Generated note:\n")[1]
        assert draft.splitlines() == ["[1] The patient reports cough.", "[2] Denies nausea.",
                                      "[3] Age 40."]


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
    "bullets": "- Age 54\n- Main problem: left knee pain (2 weeks, getting worse)\n"
               "- Also: cough (3 days)\n- Vitals: heart rate 88/min, temperature 38.1 °C\n"
               "- Negative: nausea",
    "sections": "SUBJECTIVE:\n54 y/o seen for left knee pain lasting 2 weeks and getting worse. "
                "Complains of cough lasting 3 days. ROS negative for nausea.\n"
                "OBJECTIVE:\nHR was 88/min. T was 38.1 °C.",
    "table": "| Item | Detail |\n| Age in years | 54 |\n"
             "| Knee pain | present; primary; left; 2 weeks; getting worse |\n"
             "| Cough | present; 3 days |\n| Heart rate | reading 88/min |\n"
             "| Nausea | absent |\n| Temperature | reading 38.1 °C |",
    "numbered": "1. Patient aged 54\n2. Seen for knee pain - left side - 2 weeks - getting worse\n"
                "3. Additionally cough - 3 days\n4. Heart rate measured at 88/min\n"
                "5. No sign of nausea\n6. Temperature measured at 38.1 °C",
}


@pytest.mark.parametrize("style", NEW_STYLES)
def test_hand_written_source_for_a_fixed_case(style, monkeypatch):
    from groundwork.data import render

    monkeypatch.setattr(render, "_source_form", lambda rng, cid: CONCEPTS[cid].forms[0])
    text, _ = render_source(Random(0), HAND_CASE, style)
    assert text == HAND_SOURCES[style]
    check_round_trip(HAND_CASE, text, style)


MALFORMED = [
    "- Age 5\n- Main problem: cough (3 daysworsening)",
    "- Age 5\n- Main problem: cough ()",
    "- Age 5\n- Main problem: cough (, )",
    "1. Seen for cough - 3 days - ",
    "1. Seen for cough - worsening - 3 days",
]


@pytest.mark.parametrize("source", MALFORMED)
def test_parsers_reject_malformed_items(source):
    with pytest.raises(labels.CheckError):
        labels.parse_source(source)


def test_table_needs_exactly_one_primary_row():
    base = HAND_SOURCES["table"]
    with pytest.raises(labels.CheckError):
        labels.parse_source(base.replace("present; 3 days", "present; primary; 3 days"))
    with pytest.raises(labels.CheckError):
        labels.parse_source(base.replace("present; primary; left", "present; left"))


def test_numbered_vital_lines_are_capitalised():
    for i in range(100):
        case = sample_case(Random(i), "A")
        for line in render_source(Random(i), case, "numbered")[0].split("\n"):
            assert line.split(". ", 1)[1][0].isupper()
