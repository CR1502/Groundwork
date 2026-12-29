"""Check v2 labels against the independent checker, the copy-v1 judge and the balance rules."""

import json
import re
from collections import Counter, defaultdict
from random import Random

import pytest

from groundwork.baselines.judge import check_reply
from groundwork.contract import labels_from_copy_output, split_copy_v1, split_sentences
from groundwork.data import labels as checker
from groundwork.data.build_v2 import build
from groundwork.data.vocab import CONCEPTS
from groundwork.schemas import NoteInput


@pytest.fixture(scope="module")
def rows(tmp_path_factory):
    out = tmp_path_factory.mktemp("v2")
    build(out)
    found = []
    for name in ("train.jsonl", "validation.jsonl", "dev_unfamiliar.jsonl", "sealed/test.jsonl"):
        found += [json.loads(line) for line in (out / name).read_text().splitlines()]
    return found


def test_checker_agrees_on_a_sample(rows):
    for row in Random(0).sample(rows, 600):
        derived = checker.check_row(row)
        assert derived["labels"] == row["labels"]


def test_checker_is_not_vacuous():
    source = ("A 40-year-old presents with left knee pain for 3 days. Denies cough. "
              "Vitals: heart rate 90 bpm.")
    row = {"input": {"source": source, "generated_note":
           "Knee pain with cough. No SOB."}}
    with pytest.raises(checker.CheckError):
        checker.check_row(row)  # two concepts without the mixed-sentence joiner
    row["input"]["generated_note"] = "Knee pain (R). No SOB. Coughing present. HR 90 bpm."
    assert checker.check_row(row)["labels"] == [
        "contradicted", "unsupported", "contradicted", "supported"]
    row["input"]["generated_note"] = "Cough x3d."
    with pytest.raises(checker.CheckError):
        checker.check_row(row)  # contradicted by polarity, but the duration is not in the source
    row["input"]["generated_note"] = "Pt c/o knee pain, worse."
    with pytest.raises(checker.CheckError):
        checker.check_row(row)  # the source gives no trend: partly supported


def test_both_formats_and_splitters(rows):
    for row in rows:
        note = row["input"]["generated_note"]
        texts = [s.text for s in split_sentences(note)]
        assert texts == split_copy_v1(note)
        assert all(text.endswith(".") for text in texts)
        assert len(row["labels"]) == len(texts)
        if row["output"] is not None:
            check_reply(NoteInput(**row["input"]), json.dumps(row["output"]))
            assert labels_from_copy_output(note, row["output"]) == row["labels"]
    joiners = Counter("\n" in row["input"]["generated_note"] for row in rows)
    assert joiners[True] and joiners[False]


def test_contradictions_quote_the_source(rows):
    for row in rows:
        if row["output"] is None:
            continue
        for item in row["output"]["contradicted_claims"]:
            assert item["source_says"] in row["input"]["source"]
        for item in row["output"]["unsupported_claims"]:
            assert item["reason"].startswith("The source does not mention ")


def test_unsupported_concepts_are_absent_from_the_source(rows):
    for row in rows:
        source = row["input"]["source"].lower()
        for fact in row["facts"]:
            for part in fact.get("components", [fact]):
                if part["label"] == "unsupported" and part["kind"] == "finding":
                    for form in CONCEPTS[part["concept"]].forms:
                        assert not re.search(rf"(?<![\w-]){re.escape(form.lower())}(?![\w-])",
                                             source)


def test_no_template_or_position_has_one_label(rows):
    templates = defaultdict(Counter)
    positions = defaultdict(Counter)
    families = defaultdict(set)
    for row in rows:
        for index, (label, fact) in enumerate(zip(row["labels"], row["facts"])):
            for part in fact.get("components", [fact]):
                templates[part["template"]][part["label"]] += 1
                families[part["template"].split(".")[0]].add(part["label"])
            positions[row["split"], index][label] += 1
    for name, counts in list(templates.items()) + list(positions.items()):
        if sum(counts.values()) >= 30:
            assert max(counts.values()) / sum(counts.values()) <= 0.9, (name, counts)
    for family in ("W_A", "W_B", "W_C"):
        assert families[family] == {"supported", "unsupported", "contradicted"}


def test_label_mix_varies_and_every_error_type_occurs(rows):
    train = [row for row in rows if row["split"] == "train"]
    mixes = {tuple(sorted(Counter(row["labels"]).items())) for row in train}
    assert len(mixes) > 20
    errors = Counter(f["error_type"] for row in train for f in row["facts"] if f["error_type"])
    assert set(errors) == {"invented_present", "invented_denied", "invented_vital",
                           "invented_age", "polarity_flip", "duration_change",
                           "laterality_swap", "trend_flip", "number_change"}
    denied_unsupported = [f for row in train for f in row["facts"]
                          if f["error_type"] == "invented_denied"]
    assert len(denied_unsupported) > 100


def test_mixed_rows(rows):
    mixed = [row for row in rows if row["cell"] == "mixed"]
    assert mixed
    for row in mixed:
        assert row["output"] is None
        indexes = [i for i, label in enumerate(row["labels"]) if label == "mixed"]
        assert [item["index"] for item in row["mixed_components"]] == indexes
        for item in row["mixed_components"]:
            assert len(set(item["labels"])) == 2


def test_rebuild_is_byte_identical(tmp_path):
    first, second = tmp_path / "a", tmp_path / "b"
    build(first, scale=0.03)
    build(second, scale=0.03)
    files = sorted(p.relative_to(first) for p in first.rglob("*") if p.is_file())
    assert files and files == sorted(p.relative_to(second) for p in second.rglob("*")
                                     if p.is_file())
    for name in files:
        assert (first / name).read_bytes() == (second / name).read_bytes()
    build(tmp_path / "c", master_seed=1, scale=0.03)
    assert (tmp_path / "c/train.jsonl").read_bytes() != (first / "train.jsonl").read_bytes()
