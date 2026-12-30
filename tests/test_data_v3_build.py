"""Check the v3 build: v2 cases and drafts are kept, styles are mixed as planned, nothing leaks."""

import json
import re
from collections import Counter
from random import Random
from pathlib import Path

import pytest

from groundwork.contract import split_copy_v1
from groundwork.data import labels as checker
from groundwork.data.build_v3 import FILES, MASTER_SEED, NEW_CELLS, build, v3_cells
from groundwork.data.build_v2 import sample_cases
from groundwork.data.cases import case_signature
from groundwork.data.render import render_source
from groundwork.data.vocab import CONCEPTS

ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT / "data" / "v2"
V2_SEALED_SHA256 = "21ba05d8d8665bee19bcaaec71682cab7b6cd59367550c2ea90de16218df3532"
V3_TRAIN = {"narrative", "fields", "qa", "bullets"}


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    out = tmp_path_factory.mktemp("v3")
    return out, build(out)


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def rows_of(out: Path) -> dict[str, list[dict]]:
    return {split: load(out / name) for split, name in FILES.items()}


@pytest.mark.skipif(not (V2 / "train.jsonl").exists(), reason="v2 data is not generated.")
def test_v2_cells_keep_cases_drafts_and_labels(built):
    out, _ = built
    for split, name in (("train", "train.jsonl"), ("validation", "validation.jsonl"),
                        ("dev_unfamiliar", "dev_unfamiliar.jsonl")):
        old, new = load(V2 / name), rows_of(out)[split]
        assert len(old) == len(new)
        for a, b in zip(old, new):
            assert a["case_id"] == b["case_id"]
            assert a["input"]["generated_note"] == b["input"]["generated_note"]
            assert a["labels"] == b["labels"] and a["facts"] == b["facts"]
        changed = sum(a["input"]["source"] != b["input"]["source"] for a, b in zip(old, new))
        assert changed / len(old) >= 0.6


def test_regenerated_v2_sealed_matches_phase8(built):
    assert built[1]["v2_sealed_regenerated_sha256"] == V2_SEALED_SHA256


def test_style_mix(built):
    rows = rows_of(built[0])
    cases = Counter(r["meta"]["source_style"] for r in rows["train"] if r["draft_index"] == 0)
    assert set(cases) == V3_TRAIN
    assert all(0.2 <= n / sum(cases.values()) <= 0.3 for n in cases.values())
    for split in ("train", "validation", "dev_unfamiliar"):
        assert {r["meta"]["source_style"] for r in rows[split]} <= V3_TRAIN
    for group in rows.values():
        assert all(checker.source_style(r["input"]["source"]) == r["meta"]["source_style"]
                   for r in group)
    assert {r["meta"]["source_style"] for r in rows["dev_style"]} == {"sections"}
    for row in rows["sealed_test"]:
        assert row["meta"]["source_style"] == row["cell"].split("_")[0]
    assert {r["cell"] for r in rows["sealed_test"]} == {
        "table_A_WA", "table_B_WB", "numbered_A_WA", "numbered_B_WB"}


def test_new_cases_are_new(built):
    rows = rows_of(built[0])
    new = {"dev_style", "sealed_test"}
    old_signatures = set()
    for split, group in rows.items():
        if split not in new:
            old_signatures |= {checker.source_signature(r["input"]["source"]) for r in group}
    for split in new:
        signatures = [checker.source_signature(r["input"]["source"]) for r in rows[split]]
        assert not set(signatures) & old_signatures
        assert len(set(signatures)) == len(signatures)
    seen = set()
    for split in ("train", "validation", "dev_unfamiliar", "dev_style"):
        for row in rows[split]:
            seen.update(split_copy_v1(row["input"]["generated_note"]))
    for row in rows["sealed_test"]:
        assert not set(split_copy_v1(row["input"]["generated_note"])) & seen
    ids = {r["case_id"] for r in rows["dev_style"] + rows["sealed_test"]}
    assert all(i.startswith("v3-") for i in ids)
    assert not ids & {r["case_id"] for s in ("train", "validation", "dev_unfamiliar")
                      for r in rows[s]}


def test_counts_and_checker(built):
    out, manifest = built
    rows = rows_of(out)
    assert {s: len(r) for s, r in rows.items()} == {
        "train": 3000, "validation": 200, "dev_unfamiliar": 150, "dev_style": 150,
        "sealed_test": 500}
    assert manifest["label_checker"]["agreement"] == 1.0
    assert manifest["dataset"] == "groundwork-v3-synthetic"
    assert "build_v3.py" in manifest["generator_sources"]


def test_rebuild_is_byte_identical(built, tmp_path):
    assert build(tmp_path)["files"] == built[1]["files"]


def test_new_cases_are_new_against_every_v2_cell():
    cells, _ = v3_cells()
    assigned = sample_cases(MASTER_SEED, cells)
    signatures = [case_signature(case) for _, _, _, case in assigned]
    assert len(set(signatures)) == len(signatures)
    new = [sig for (cell, *_), sig in zip(assigned, signatures) if cell in NEW_CELLS]
    old = [sig for (cell, *_), sig in zip(assigned, signatures) if cell not in NEW_CELLS]
    assert len(new) == 650 and len(old) == 2575
    assert not set(new) & set(old)


BARE_FORMS = {form.lower() for concept in CONCEPTS.values() for form in concept.forms}


def _bare(text: str) -> bool:
    """Only concept forms (shared vocabulary), alone, with a side, or in a list."""
    pieces = re.split(r", | and | or ", text)
    return text.isdigit() or all(re.sub(r"^(left|right) ", "", piece) in BARE_FORMS for piece in pieces)


def _norm(text: str) -> str:
    return text.lower().strip().rstrip(".,;: ")


def _segments(text: str) -> list[str]:
    return [seg for line in text.split("\n") for seg in re.split(r"(?<=\.) ", line)]


def _training_strings(text: str) -> set[str]:
    found = set()
    for segment in _segments(text):
        found.add(_norm(re.sub(r"^- ", "", segment)))
        for separator in (": ", "? A: ", " with ", "reports "):
            if separator in segment:
                tail = segment.split(separator, 1)[1]
                found.add(_norm(tail))
                found.update(_norm(piece) for piece in re.split(r"; |, ", tail))
    return found


def _held_out_strings(text: str) -> set[str]:
    found = set()
    for segment in _segments(text):
        line = re.sub(r"^\d+\. ", "", segment)
        if line.startswith("| "):
            cells = line.strip("|").split(" | ")
            cells = [cell.strip() for cell in cells]
            found.update(cells[1:])  # the Detail cell. The Item cell is a bare concept form.
            found.add(" ".join(cells))
        found.add(line)
        for prefix in ("Seen for ", "Additionally ", "No sign of ", "Complains of ", "ROS negative for "):
            if line.startswith(prefix):
                found.add(line[len(prefix):])
    return {_norm(item) for item in found}


def test_sealed_styles_share_no_wording_with_training():
    cells, _ = v3_cells()
    checked = Counter()
    for cell, index, seed, case in sample_cases(MASTER_SEED, cells):
        if cell not in NEW_CELLS:
            continue
        training = set()
        for style in ("narrative", "fields", "qa", "bullets"):
            training |= _training_strings(render_source(Random(seed + 1), case, style)[0])
        (style,) = cell.styles
        held_out = _held_out_strings(render_source(Random(seed + 1), case, style)[0])
        shared = {text for text in held_out & training if not _bare(text)}
        assert not shared, (cell.key, shared)
        checked[cell.key] += 1
    assert sum(checked.values()) == 650
