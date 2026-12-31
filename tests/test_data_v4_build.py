"""Check the v4 build: v3 rows are kept, three sealed styles are new, v1 rows are whole patients."""

import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
from random import Random

import pytest

from groundwork.data import labels as checker
from groundwork.data.build_v2 import sample_cases
from groundwork.contract import split_copy_v1
from groundwork.data.build_v4 import (FILES, MASTER_SEED, NEW_CELLS, build, v1_frames,
                                      v4_cells)
from groundwork.data.cases import case_signature
from groundwork.data.render import render_source
from groundwork.data.vocab import CONCEPTS, SOURCE_STYLES
from tests.test_data_v3_build import (BARE_FORMS, _bare, _held_out_strings, _norm, _segments,
                                       _training_strings)

ROOT = Path(__file__).resolve().parents[1]
V3_MANIFEST = ROOT / "data" / "v3" / "manifest.json"
V2_MANIFEST = ROOT / "data" / "v2" / "manifest.json"
SPLITS = ROOT / "data" / "splits"
CELL_NAMES = ["paren_list_A_WA", "paren_list_B_WB", "problem_list_A_WA", "problem_list_B_WB",
              "shorthand_A_WA", "shorthand_B_WB"]
needs_data = pytest.mark.skipif(not (SPLITS / "train.jsonl").exists(), reason="v1 splits missing.")


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    out = tmp_path_factory.mktemp("v4")
    return out, build(out)


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_new_cells_are_the_six_planned_cells():
    assert [c.name for c in NEW_CELLS] == CELL_NAMES
    assert all(c.cases == 125 and c.drafts == 1 and c.split == "sealed_test" for c in NEW_CELLS)
    assert [c.frames for c in NEW_CELLS] == ["sealed", None] * 3
    assert [c.styles for c in NEW_CELLS][::2] == [(s,) for s in SOURCE_STYLES["v4_sealed"]]


def test_v3_files_regenerate_identically_in_memory(built):
    expected = json.loads(V3_MANIFEST.read_text())
    assert built[1]["v3_regenerated_sha256"] == expected["files"]
    assert built[1]["v2_sealed_regenerated_sha256"] == expected["v2_sealed_regenerated_sha256"]


@needs_data
def test_counts_and_checker(built):
    out, manifest = built
    train, validation, sealed = (load(out / FILES[s]) for s in ("train", "validation", "sealed_test"))
    assert (len(train), len(validation), len(sealed)) == (3600, 248, 750)
    assert Counter(r["cell"] for r in sealed) == {name: 125 for name in CELL_NAMES}
    assert {r["draft_index"] for r in sealed} == {0}
    assert manifest["label_checker"]["agreement"] == 1.0
    assert manifest["dataset"] == "groundwork-v4-synthetic"
    assert set(manifest["rule_baselines"]["sealed_test"]) == set(CELL_NAMES)
    assert "build_v4.py" in manifest["generator_sources"]


@needs_data
def test_v1_rows_are_whole_unchanged_patients_appended_after_v3(built):
    out, manifest = built
    v3 = json.loads(V3_MANIFEST.read_text())
    for split, name, patients, v3_rows in (("train", "train.jsonl", 150, 3000),
                                           ("validation", "validation.jsonl", 12, 200)):
        rows = load(out / name)
        v1_rows = rows[v3_rows:]
        assert all("cell" not in r for r in v1_rows) and all("cell" in r for r in rows[:v3_rows])
        source = load(SPLITS / f"{split}.jsonl")
        by_patient = {}
        for row in source:
            by_patient.setdefault(row["patient_id"], []).append(row)
        chosen = sorted(Random(MASTER_SEED).sample(sorted(by_patient), patients))
        assert manifest["v1_rows"][f"{split}_patients"] == chosen
        assert v1_rows == [row for p in chosen for row in by_patient[p]]
        assert len(v1_rows) == 4 * patients and all(len(by_patient[p]) == 4 for p in chosen)
        v3_part = [json.dumps(r, ensure_ascii=False) for r in rows[:v3_rows]]
        assert len(v3_part) == v3_rows
    assert v3["counts"]["train"]["A_WA"]["rows"] == 3000


def test_new_sealed_cases_differ_from_every_earlier_case(built):
    cells, _ = v4_cells()
    assigned = sample_cases(MASTER_SEED, cells)
    signatures = [case_signature(case) for _, _, _, case in assigned]
    assert len(set(signatures)) == len(signatures)
    new = [sig for (cell, *_), sig in zip(assigned, signatures) if cell in NEW_CELLS]
    old = [sig for (cell, *_), sig in zip(assigned, signatures) if cell not in NEW_CELLS]
    assert len(new) == 750 and len(old) == 3225
    assert not set(new) & set(old)
    sealed = load(built[0] / FILES["sealed_test"])
    signatures = [checker.source_signature(r["input"]["source"]) for r in sealed]
    assert len(set(signatures)) == len(signatures)
    for name in ("train.jsonl", "validation.jsonl"):
        for row in load(built[0] / name):
            if "cell" in row:
                assert checker.source_signature(row["input"]["source"]) not in set(signatures)
    for row in sealed:
        assert row["case_id"].startswith("v4-")
        assert checker.source_style(row["input"]["source"]) == row["meta"]["source_style"]
        assert row["meta"]["source_style"] == row["cell"].rsplit("_", 2)[0]


def test_rebuild_is_byte_identical(built, tmp_path):
    again = build(tmp_path)
    assert again["files"] == built[1]["files"]
    assert (tmp_path / "manifest.json").read_text().replace(str(tmp_path), "") == (
        built[0] / "manifest.json").read_text()


def test_v2_and_v3_builders_still_reproduce_their_manifests(tmp_path):
    for module, manifest in (("build_v2", V2_MANIFEST), ("build_v3", V3_MANIFEST)):
        if not manifest.exists():
            pytest.skip("manifest missing")
        out = tmp_path / module
        subprocess.run([sys.executable, "-m", f"groundwork.data.{module}", "--out", str(out),
                        "--skip-tokens"], check=True, cwd=ROOT, capture_output=True,
                       env={"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"})
        assert json.loads((out / "manifest.json").read_text())["files"] == (
            json.loads(manifest.read_text())["files"])


LABEL_ALLOWED = {"problem"}  # "Problem N:" is fixed by the design; bullets have "Main problem:"


def _pieces(text: str) -> set[str]:
    return {piece for piece in re.split(r", |; | & ", text) if piece}


def _held_out_v4(text: str, style: str) -> set[str]:
    """Every item a source states: the whole line, the item after each label, the text after the
    first word ("Observed ..." and similar prefixes), and each comma, semicolon or ampersand piece."""
    if style == "shorthand":
        parts = text[len("Hx: "):].split("; ")
    else:
        parts = [re.sub(r"^(?:\d+\) |Problem \d+: )", "", line) for line in text.split("\n")]
    found = set()
    for part in parts:
        candidates = {part}
        if ": " in part:
            candidates.add(part.split(": ", 1)[1])
        if " " in part and not any(
            part.lower() == form or part.lower().startswith(f"{form} ") for form in BARE_FORMS):
            candidates.add(part.split(" ", 1)[1])  # a prefix word such as "Observed"
        for candidate in list(candidates):
            found.add(candidate)
            for piece in _pieces(candidate):
                found.add(piece)
    return {_norm(item) for item in found}


def _label_tokens(text: str, style: str | None = None) -> set[str]:
    """Words of each line or segment label: the text before ": ", else the first word."""
    tokens = set()
    for segment in _segments(text):
        segment = re.sub(r"^(?:\d+[.)] |- )", "", segment)
        label = segment.split(": ", 1)[0] if ": " in segment else segment.split(" ", 1)[0]
        tokens.update(re.findall(r"[a-z]+", label.lower()))
    return tokens


def _other_wording(case, seed, own_style=None) -> tuple[set, set]:
    """(item strings, label tokens) of every training style and earlier sealed style."""
    strings, labels = set(), set()
    for style in ("narrative", "fields", "qa", "bullets"):
        text = render_source(Random(seed + 1), case, style)[0]
        strings |= _training_strings(text)
        labels |= _label_tokens(text)
    for style in ("sections", "table", "numbered"):
        text = render_source(Random(seed + 1), case, style)[0]
        strings |= _held_out_strings(text)
        labels |= _label_tokens(text)
    for style in SOURCE_STYLES["v4_sealed"]:
        if style != own_style:
            text = render_source(Random(seed + 1), case, style)[0]
            strings |= _held_out_v4(text, style)
            labels |= _label_tokens(text) if style != "shorthand" else set()
    return strings, labels


def _shared_with(source: str, style: str, strings: set, labels: set) -> set:
    shared = {t for t in _held_out_v4(source, style) & strings if not _bare(t)}
    if style != "shorthand":
        shared |= {f"label:{t}" for t in (_label_tokens(source) & labels) - LABEL_ALLOWED}
    return shared


def test_new_styles_share_no_wording_with_training_or_earlier_sealed_styles():
    cells, _ = v4_cells()
    checked = Counter()
    for cell, index, seed, case in sample_cases(MASTER_SEED, cells):
        if cell not in NEW_CELLS:
            continue
        (style,) = cell.styles
        strings, labels = _other_wording(case, seed, style)
        shared = _shared_with(render_source(Random(seed + 1), case, style)[0], style, strings, labels)
        assert not shared, (cell.key, shared)
        checked[cell.key] += 1
    assert sum(checked.values()) == 750


def _all_v4_training_sources(out: Path) -> list[str]:
    rows = load(out / "train.jsonl") + load(out / "validation.jsonl")
    v1 = load(SPLITS / "train.jsonl") + load(SPLITS / "validation.jsonl")
    return sorted({r["input"]["source"] for r in rows} | {r["input"]["source"] for r in v1})


@needs_data
def test_built_sealed_sources_share_no_wording_with_any_training_source(built):
    """Built rows against every v4 train and validation source and every v1 train and
    validation source (all 4,000 v1 patients' rows), not only fresh renders."""
    out = built[0]
    strings, labels = set(), set()
    for source in _all_v4_training_sources(out):
        strings |= _training_strings(source)
        labels |= _label_tokens(source)
    for row in load(out / FILES["sealed_test"]):
        style = row["meta"]["source_style"]
        shared = _shared_with(row["input"]["source"], style, strings, labels)
        assert not shared, (row["case_id"], shared)


@needs_data
def test_new_styles_share_no_wording_with_the_v1_template():
    v1 = {_norm(s) for row in load(SPLITS / "train.jsonl") + load(SPLITS / "validation.jsonl")
          for s in re.split(r"(?<=\.) ", row["input"]["source"])}
    for cell, index, seed, case in sample_cases(MASTER_SEED, v4_cells()[0])[-750:]:
        (style,) = cell.styles
        held_out = _held_out_v4(render_source(Random(seed + 1), case, style)[0], style)
        assert not {t for t in held_out & v1 if not _bare(t)}


def _sentences(rows):
    return {s for row in rows for s in split_copy_v1(row["input"]["generated_note"])}


def _frames_of(rows) -> set[tuple]:
    frames = set()
    for row in rows:
        for fact in row["facts"]:
            if fact.get("kind") == "finding" and fact["template"].startswith("W_A."):
                family, kind, index = fact["template"].split(".")
                frames.add((family, kind, int(index), fact["concept"],
                            CONCEPTS[fact["concept"]].forms.index(fact["form"])))
    return frames


@needs_data
def test_familiar_sealed_sentences_and_frames_never_occur_in_training_notes(built):
    out, _ = built
    train = load(out / "train.jsonl") + load(out / "validation.jsonl")
    sealed = [r for r in load(out / FILES["sealed_test"]) if r["cell"].endswith("_A_WA")]
    assert len(sealed) == 375
    assert not _sentences(sealed) & _sentences(train)
    v3_train = [r for r in train if "cell" in r]
    assert not _frames_of(sealed) & (_frames_of(v3_train) | v1_frames(
        [r for r in train if "cell" not in r]))


@needs_data
def test_v1_rows_are_disjoint_from_v1_test_and_ood(built):
    out, manifest = built
    chosen = set(manifest["v1_rows"]["train_patients"] + manifest["v1_rows"]["validation_patients"])
    rows = [r for name in ("train.jsonl", "validation.jsonl") for r in load(out / name)
            if "cell" not in r]
    for path in (SPLITS / "test.jsonl", ROOT / "data" / "ood" / "test.jsonl"):
        if not path.exists():
            pytest.skip(f"{path} missing")
        other = load(path)
        assert not chosen & {r["patient_id"] for r in other if "patient_id" in r}
        assert not {r["input"]["source"] for r in rows} & {r["input"]["source"] for r in other}
