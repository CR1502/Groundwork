"""Check that v2 splits, pools and wording stay apart, and that the manifest matches the files."""

import hashlib
import json
import re
from pathlib import Path

import pytest

from groundwork.contract import split_copy_v1
from groundwork.data import labels as checker
from groundwork.data.build_v2 import FILES, GENERATOR_FILES, build
from groundwork.data.vocab import POOLS, SHARED_TOKENS, pool_tokens, tokens

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "v2"
OLD_DATA = [ROOT / "data/examples/hand_labeled.jsonl", ROOT / "data/splits/train.jsonl",
            ROOT / "data/splits/validation.jsonl", ROOT / "data/splits/test.jsonl",
            ROOT / "data/ood/test.jsonl"]


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    out = tmp_path_factory.mktemp("v2")
    build(out)
    return out


def load(directory: Path) -> dict[str, list[dict]]:
    return {split: [json.loads(line) for line in (directory / name).read_text().splitlines()]
            for split, name in FILES.items()}


def check_separation(splits: dict[str, list[dict]]) -> None:
    owners, signatures, sentences = {}, {}, {}
    for split, rows in splits.items():
        for row in rows:
            assert row["split"] == split
            assert owners.setdefault(row["case_id"], split) == split
            signature = checker.source_signature(row["input"]["source"])
            assert signatures.setdefault(signature, row["case_id"]) == row["case_id"]
            sentences.setdefault(split, set()).update(split_copy_v1(row["input"]["generated_note"]))
    seen = sentences["train"] | sentences["validation"] | sentences["dev_unfamiliar"]
    assert not sentences["sealed_test"] & seen


def test_cases_facts_and_sealed_sentences_stay_in_one_split(built):
    check_separation(load(built))


def test_pools_are_disjoint():
    ids = {name: {c.id for c in pool} for name, pool in POOLS.items()}
    words = {name: pool_tokens(name) - set(SHARED_TOKENS) for name in POOLS}
    for a, b in (("A", "B"), ("A", "C"), ("B", "C")):
        assert not ids[a] & ids[b]
        assert not words[a] & words[b], words[a] & words[b]


def test_sealed_pool_never_appeared_in_old_data():
    present = [path for path in OLD_DATA if path.exists()]
    if not present:
        pytest.skip("The earlier datasets are not generated here.")
    old = set().union(*(tokens(path.read_text()) for path in present))
    assert not (pool_tokens("B") - set(SHARED_TOKENS)) & old


def test_pools_and_wording_per_cell(built):
    for split, rows in load(built).items():
        for row in rows:
            meta = row["meta"]
            assert row["cell"].startswith(meta["symptom_pool"]) or row["cell"] in ("style", "mixed")
            for fact in row["facts"]:
                for part in fact.get("components", [fact]):
                    assert part["template"].startswith(meta["wording"] + ".")
            if row["cell"] == "style":
                assert meta["source_style"] == "qa"
            else:
                assert meta["source_style"] in ("narrative", "fields")


@pytest.mark.skipif(not (DATA / "manifest.json").exists(), reason="No v2 manifest.")
def test_manifest_matches_generator_sources():
    manifest = json.loads((DATA / "manifest.json").read_text())
    source = ROOT / "src/groundwork/data"
    for name in GENERATOR_FILES:
        digest = hashlib.sha256((source / name).read_bytes()).hexdigest()
        assert manifest["generator_sources"][name] == digest, f"{name} changed: rebuild v2"


@pytest.mark.skipif(not (DATA / "train.jsonl").exists(), reason="v2 data is not generated.")
def test_generated_files_match_manifest_and_stay_apart():
    manifest = json.loads((DATA / "manifest.json").read_text())
    for name, digest in manifest["files"].items():
        assert hashlib.sha256((DATA / name).read_bytes()).hexdigest() == digest
    check_separation(load(DATA))


def test_shorthand_and_synonyms_appear_in_training(built):
    train = load(built)["train"]
    notes = " ".join(row["input"]["generated_note"] for row in train)
    for pattern in (r"\bSOB\b", r"\bPt c/o\b", r"x\d+d\b", r"\((L|R)\)", r"\bNo \w"):
        assert re.search(pattern, notes), pattern
