"""Check the v5 build: 750 new sealed rows in three new layouts, with a new pool D and wording W_D.

The earlier datasets are rebuilt into a temporary directory with the current generator. Their data
files must be byte-identical to the committed manifests, and every wording check below compares
the v5 sources against those rebuilt files, the v1 data and fresh renders of every earlier style.
"""

import hashlib
import json
import re
import subprocess
from collections import Counter
from pathlib import Path
from random import Random

import pytest

from groundwork.contract import normalize_source, split_copy_v1
from groundwork.data import build_v2, build_v3, build_v4, build_v5
from groundwork.data import labels as checker
from groundwork.data.build_v2 import sample_cases
from groundwork.data.build_v4 import v1_frames
from groundwork.data.build_v5 import FILES, MASTER_SEED, NEW_CELLS, build, v5_cells
from groundwork.data.cases import case_signature, sample_case
from groundwork.data.generate import generate_patients
from groundwork.data.inject_errors import make_examples
from groundwork.data.render import FAMILIES, render_source
from groundwork.data.vocab import (ALL_POOLS, CONCEPTS, POOLS, SHARED_TOKENS, SOURCE_STYLES, VITALS,
                                   pool_tokens, tokens)
from tests.test_data_v3_build import (BARE_FORMS, _bare, _held_out_strings, _norm, _segments,
                                       _training_strings)
from tests.test_data_v4_build import _frames_of, _held_out_v4, _sentences

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SPLITS = DATA / "splits"
CELL_NAMES = ["bracket_list_A_WA", "bracket_list_D_WD", "inline_list_A_WA", "inline_list_D_WD",
              "coded_list_A_WA", "coded_list_D_WD"]
EARLIER = {"v2": build_v2, "v3": build_v3, "v4": build_v4}
V1_FILES = [SPLITS / "train.jsonl", SPLITS / "validation.jsonl", SPLITS / "test.jsonl",
            DATA / "ood" / "test.jsonl", DATA / "examples" / "hand_labeled.jsonl"]
EARLIER_STYLES = ("narrative", "fields", "qa", "bullets", "sections", "table", "numbered",
                  "paren_list", "problem_list", "shorthand")
needs_data = pytest.mark.skipif(not (SPLITS / "train.jsonl").exists(), reason="v1 splits missing.")


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    out = tmp_path_factory.mktemp("v5")
    return out, build(out)


@pytest.fixture(scope="module")
def earlier(tmp_path_factory):
    """v2, v3 and v4 rebuilt with the current generator: {version: (directory, manifest)}."""
    if not (SPLITS / "train.jsonl").exists():
        pytest.skip("v1 splits missing: v4 cannot be rebuilt.")
    out = tmp_path_factory.mktemp("earlier")
    return {version: (out / version, module.build(out / version))
            for version, module in EARLIER.items()}


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def committed_manifest(version: str) -> dict:
    """The manifest as committed at HEAD, so a manifest rebuilt in place cannot match itself."""
    shown = subprocess.run(["git", "show", f"HEAD:data/{version}/manifest.json"], cwd=ROOT,
                           capture_output=True, text=True, check=True)
    return json.loads(shown.stdout)


def earlier_rows(earlier) -> list[dict]:
    """Every row of every rebuilt v2, v3 and v4 file, then every v1 row with a source."""
    rows = []
    for directory, manifest in earlier.values():
        for name in manifest["files"]:
            rows += load(directory / name)
    for path in V1_FILES:
        if path.exists():
            rows += [r for r in load(path) if "input" in r]
    return rows


# ---------------------------------------------------------------- cells, counts and ids

def test_new_cells_are_the_six_planned_cells():
    assert [c.name for c in NEW_CELLS] == CELL_NAMES
    assert all(c.cases == 125 and c.drafts == 1 and c.split == "sealed_test" for c in NEW_CELLS)
    assert [c.frames for c in NEW_CELLS] == ["sealed", None] * 3
    assert [(c.pool, c.wording) for c in NEW_CELLS] == [("A", "W_A"), ("D", "W_D")] * 3
    assert [c.styles for c in NEW_CELLS] == [(s,) for s in SOURCE_STYLES["v5_sealed"]
                                             for _ in range(2)]
    assert FILES == {"sealed_test": "sealed/test.jsonl"}


def test_counts_order_case_ids_and_manifest(built):
    out, manifest = built
    assert sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()) == [
        "manifest.json", "sealed/test.jsonl"]
    rows = load(out / "sealed" / "test.jsonl")
    assert len(rows) == 750
    assert [r["cell"] for r in rows] == [name for name in CELL_NAMES for _ in range(125)]
    for position, row in enumerate(rows):
        expected = f"v5-sealed_test-{row['cell']}-{position % 125 + 1:05d}"
        assert row["case_id"] == row["patient_id"] == expected
        assert row["split"] == "sealed_test" and row["draft_index"] == 0
        style = row["cell"].rsplit("_", 2)[0]
        assert row["meta"]["source_style"] == style == checker.source_style(row["input"]["source"])
        assert row["meta"]["symptom_pool"] == row["cell"][-4]
        assert row["meta"]["wording"] == f"W_{row['cell'][-4]}"
        assert all(part["template"].startswith(row["meta"]["wording"] + ".")
                   for fact in row["facts"] for part in fact.get("components", [fact]))
    assert manifest["dataset"] == "groundwork-v5-synthetic"
    assert manifest["master_seed"] == MASTER_SEED == 82026
    assert manifest["counts"] == {"sealed_test": {name: {"cases": 125, "rows": 125}
                                                  for name in CELL_NAMES}}
    assert list(manifest["cells"]) == [f"sealed_test/{name}" for name in CELL_NAMES]
    assert manifest["cell_order"] == CELL_NAMES
    assert manifest["earlier_cases"] == 3975
    assert manifest["files"] == {"sealed/test.jsonl": hashlib.sha256(
        (out / "sealed" / "test.jsonl").read_bytes()).hexdigest()}
    assert manifest["label_checker"] == {"rows": 750, "agreement": 1.0,
                                         "sentences": sum(len(r["labels"]) for r in rows)}
    assert set(manifest["rule_baselines"]["sealed_test"]) == set(CELL_NAMES)
    assert manifest["style_mix"]["sealed_test"] == {
        name: {name.rsplit("_", 2)[0]: 125} for name in CELL_NAMES}
    assert manifest["pools"] == {name: [c.id for c in pool] for name, pool in ALL_POOLS.items()}
    assert set(manifest["pool_tokens"]) == {"A", "B", "C", "D"}
    assert manifest["sources_changed_by_normaliser"] == 0
    assert "build_v5.py" in manifest["generator_sources"]
    assert "token_lengths" not in manifest
    labels = Counter(label for r in rows for label in r["labels"])
    assert set(labels) == {"supported", "unsupported", "contradicted"}


class _WordTokenizer:
    """Counts words. Stands in for the Qwen tokenizer, so no model files are read."""

    def apply_chat_template(self, chat, *, enable_thinking, add_generation_prompt, return_dict):
        assert enable_thinking is False and return_dict is False
        return " ".join(m["content"] for m in chat).split() + ["<gen>"] * add_generation_prompt


def test_token_lengths_cover_copy_v1_ids_v3_and_ids_v4(built):
    rows = load(built[0] / "sealed" / "test.jsonl")[::25]
    result = build_v5.longest_prompts(rows, _WordTokenizer())
    assert result["prompt_limit"] == 512 and "skipped" not in result
    assert set(result["longest"]) == {"copy-v1", "ids-v3", "ids-v4"}
    for entry in result["longest"].values():
        assert 0 < entry["prompt"] <= entry["example"]


def test_token_lengths_skip_ids_v4_when_its_module_is_absent(built, monkeypatch):
    monkeypatch.setattr(build_v5, "ids_v4_available", lambda: False)
    rows = load(built[0] / "sealed" / "test.jsonl")[:5]
    result = build_v5.longest_prompts(rows, _WordTokenizer())
    assert set(result["longest"]) == {"copy-v1", "ids-v3"}
    assert "contract_v4" in result["skipped"]["ids-v4"]


def test_token_lengths_refuse_a_prompt_over_the_limit(built, monkeypatch):
    monkeypatch.setattr(build_v5, "PROMPT_LIMIT", 20)
    with pytest.raises(ValueError, match="over 20"):
        build_v5.longest_prompts(load(built[0] / "sealed" / "test.jsonl")[:5], _WordTokenizer())


def test_rebuild_is_byte_identical(built, tmp_path):
    again = build(tmp_path)
    assert again["files"] == built[1]["files"]
    assert (tmp_path / "manifest.json").read_bytes() == (built[0] / "manifest.json").read_bytes()


def test_the_normaliser_changes_no_source(built):
    rows = load(built[0] / "sealed" / "test.jsonl")
    assert sum(normalize_source(r["input"]["source"]) != r["input"]["source"] for r in rows) == 0


# ---------------------------------------------------------------- earlier data is unchanged

def test_earlier_data_rebuilds_byte_identically(earlier):
    """Data files match the committed manifests. Manifests differ only in generator_sources
    (and token_lengths, which these rebuilds skip: they need the tokenizer)."""
    for version, (directory, manifest) in earlier.items():
        committed = committed_manifest(version)
        assert manifest["files"] == committed["files"], version
        for name, digest in manifest["files"].items():
            assert hashlib.sha256((directory / name).read_bytes()).hexdigest() == digest
            local = DATA / version / name
            if local.exists():
                assert hashlib.sha256(local.read_bytes()).hexdigest() == digest
        assert "token_lengths" not in manifest
        assert set(manifest["generator_sources"]) == set(committed["generator_sources"])
        ignored = {"generator_sources", "token_lengths"}
        assert {k: v for k, v in manifest.items() if k not in ignored} == {
            k: v for k, v in committed.items() if k not in ignored}, version


def test_new_cases_differ_from_every_earlier_case(built, earlier):
    assigned = sample_cases(MASTER_SEED, v5_cells())
    signatures = [case_signature(case) for _, _, _, case in assigned]
    assert len(set(signatures)) == len(signatures)
    new = [sig for (cell, *_), sig in zip(assigned, signatures) if cell in NEW_CELLS]
    old = [sig for (cell, *_), sig in zip(assigned, signatures) if cell not in NEW_CELLS]
    assert len(new) == 750 and len(old) == 3975
    assert not set(new) & set(old)
    sealed = load(built[0] / "sealed" / "test.jsonl")
    found = [checker.source_signature(r["input"]["source"]) for r in sealed]
    assert len(set(found)) == len(found)
    old_found = {checker.source_signature(r["input"]["source"]) for r in earlier_rows(earlier)
                 if "cell" in r}
    assert len(old_found) == 3975 and not set(found) & old_found
    assert not {r["input"]["source"] for r in sealed} & {
        r["input"]["source"] for r in earlier_rows(earlier)}


# ---------------------------------------------------------------- no shared wording

_FORM = re.compile(r"(?<![\w-])(" + "|".join(map(re.escape, sorted(BARE_FORMS, key=len, reverse=True)))
                   + r")(?![\w-])")
_MASKS = (
    (re.compile(r"\d+(?:\.\d+)?\s?(?:°c|degrees celsius|bpm|/min|beats per minute|%|percent"
                r"|breaths/min)"), "<val>"),
    (re.compile(r"\b\d+\s?(?:days?|weeks?|d|wk)\b"), "<dur>"),
    (_FORM, "<c>"),
    (re.compile(r"\b(?:" + "|".join([v.name for v in VITALS.values()]
                                    + [v.abbreviation.lower() for v in VITALS.values()]) + r")\b"),
     "<vital>"),
    (re.compile(r"\b(?:getting better|getting worse|improving|worsening|better|worse|impr|wors)\b"),
     "<trend>"),
    (re.compile(r"\b(?:left|right)\b"), "<side>"),
    (re.compile(r"\b\d+(?:\.\d+)?\b"), "<n>"),
)


def _masked(line: str) -> list[str]:
    """Word tokens of one line, with every fact value (symptom name, vital sign name, value with
    unit, duration, trend, side and number) replaced by a placeholder."""
    text = line.lower()
    for pattern, mark in _MASKS:
        text = pattern.sub(f" {mark} ", text)
    return re.findall(r"<[a-z]+>|[a-z0-9]+", text)


def two_word_phrases(source: str) -> set[tuple[str, str]]:
    """Adjacent word pairs in each line, apart from pairs of two fact values."""
    pairs = set()
    for line in source.split("\n"):
        words = _masked(line)
        pairs |= {(a, b) for a, b in zip(words, words[1:])
                  if not (a.startswith("<") and b.startswith("<"))}
    return pairs


def label_words(source: str) -> set[str]:
    """Words of each line or sentence label: the text before ": ", else the first word, after any
    list marker. Codes such as "S1" are kept whole."""
    found = set()
    for segment in _segments(source):
        segment = re.sub(r"^(?:\[\d+\] |\(?\d+[.)] |- )", "", segment)
        label = segment.split(": ", 1)[0] if ": " in segment else segment.split(" ", 1)[0]
        found.update(re.findall(r"\b[a-z][a-z0-9]*\b", label.lower()))
    return found


def _starts_with_form(text: str) -> bool:
    text = re.sub(r"^(?:left|right) ", "", text.lower())
    return any(re.match(rf"{re.escape(form)}(?:$|[ ,])", text) for form in BARE_FORMS)


def v5_items(source: str, style: str) -> set[str]:
    """Every item a v5 source states: each line or sentence, the text after its label, the text
    after its first word, each numbered inline item, and each comma, semicolon or ampersand piece."""
    if style == "inline_list":
        parts = []
        for segment in re.split(r"(?<=\.) ", source):
            parts.append(segment)
            if segment.startswith("Ailments: "):
                parts += [re.sub(r"^\(\d+\) ", "", item)
                          for item in segment[len("Ailments: "):-1].split("; ")]
    else:
        parts = [re.sub(r"^\[\d+\] ", "", line) for line in source.split("\n")]
    found = set()
    for part in parts:
        candidates = {part}
        if ": " in part:
            candidates.add(part.split(": ", 1)[1])
        if " " in part and not _starts_with_form(part):
            candidates.add(part.split(" ", 1)[1])
        for candidate in list(candidates):
            found.add(candidate)
            found.update(piece for piece in re.split(r", |; | & ", candidate) if piece)
    return {_norm(item) for item in found}


def _earlier_wording(case, seed) -> tuple[set, set, set]:
    """(item strings, label words, two-word phrases) of every earlier style for one case."""
    strings, labels, pairs = set(), set(), set()
    for style in EARLIER_STYLES:
        text = render_source(Random(seed + 1), case, style)[0]
        if style in ("narrative", "fields", "qa", "bullets"):
            strings |= _training_strings(text)
        elif style in ("sections", "table", "numbered"):
            strings |= _held_out_strings(text)
        else:
            strings |= _held_out_v4(text, style)
        if style != "shorthand":
            labels |= label_words(text)
        pairs |= two_word_phrases(text)
    return strings, labels, pairs


def test_new_layouts_share_no_wording_with_any_earlier_style_on_the_same_case():
    checked = Counter()
    for cell, index, seed, case in sample_cases(MASTER_SEED, v5_cells()):
        if cell not in NEW_CELLS:
            continue
        (style,) = cell.styles
        strings, labels, pairs = _earlier_wording(case, seed)
        source = render_source(Random(seed + 1), case, style)[0]
        assert not {t for t in v5_items(source, style) & strings if not _bare(t)}, cell.key
        assert not label_words(source) & labels, (cell.key, label_words(source) & labels)
        assert not two_word_phrases(source) & pairs, (cell.key, two_word_phrases(source) & pairs)
        checked[cell.key] += 1
    assert sum(checked.values()) == 750


def test_built_sources_share_no_two_word_phrase_or_label_with_any_earlier_source(built, earlier):
    """Against every source of every v2, v3 and v4 file (training, validation, development and the
    selection-set cells) and every v1 source, apart from fact values such as symptom names."""
    pairs, labels, strings = set(), set(), set()
    selection = 0
    for row in earlier_rows(earlier):
        source = row["input"]["source"]
        pairs |= two_word_phrases(source)
        if not source.startswith("Hx: "):
            labels |= label_words(source)
        strings |= _training_strings(source)
        selection += row.get("cell", "").endswith("_B_WB") and row["split"] == "sealed_test"
    assert selection == 625  # v3 numbered/table and v4 paren/problem/shorthand B_WB cells
    for row in load(built[0] / "sealed" / "test.jsonl"):
        source, style = row["input"]["source"], row["meta"]["source_style"]
        assert not two_word_phrases(source) & pairs, (row["case_id"], two_word_phrases(source) & pairs)
        assert not label_words(source) & labels, (row["case_id"], label_words(source) & labels)
        assert not {t for t in v5_items(source, style) & strings if not _bare(t)}, row["case_id"]


def test_the_phrase_check_is_not_vacuous():
    assert ("value", "<val>") in two_word_phrases("[1] Parameter: heart rate value 88/min")
    assert two_word_phrases("left knee pain x 3 days, getting worse") == {("<c>", "x"),
                                                                          ("x", "<dur>")}
    assert not two_word_phrases("left knee pain, 3 days, getting worse")
    assert two_word_phrases("Vitals: HR 88/min") == {("vitals", "<vital>")}
    assert label_words("S1: cough / 3 days\n[2] Principal: hives") == {"s1", "principal"}


# ---------------------------------------------------------------- pool D and W_D are new

def _template_words(family: str) -> set[str]:
    return {word for kind in FAMILIES[family].values() for template in kind
            for word in tokens(re.sub(r"\{[^}]+\}", " ", template))}


def _template_pairs(family: str) -> set[tuple[str, str]]:
    pairs = set()
    for kind in FAMILIES[family].values():
        for template in kind:
            words = re.findall(r"\{[^}]+\}|[a-z0-9]+", template.lower())
            words = ["<x>" if w.startswith("{") else w for w in words]
            pairs |= set(zip(words, words[1:]))
    return pairs


def _v1_template_tokens() -> set[str]:
    found = set()
    for ood in (False, True):
        rng = Random(5)
        for patient in generate_patients(300, rng, ood=ood):
            for row in make_examples(patient, rng):
                found |= tokens(row["input"]["source"]) | tokens(row["input"]["generated_note"])
    return found


def _earlier_tokens(earlier) -> set[str]:
    """Every token of pools A to C, the W_A, W_B and W_C templates, every earlier source style,
    the v1 templates and every source and note of the earlier data."""
    found = set().union(*(pool_tokens(name) for name in POOLS))
    for family in ("W_A", "W_B", "W_C"):
        found |= _template_words(family)
    for pool in POOLS:
        for i in range(200):
            case = sample_case(Random(i), pool)
            for style in EARLIER_STYLES:
                found |= tokens(render_source(Random(i), case, style)[0])
    found |= _v1_template_tokens()
    for row in earlier_rows(earlier):
        found |= tokens(row["input"]["source"]) | tokens(row["input"]["generated_note"])
    return found


def test_pool_d_and_w_d_share_no_token_or_two_word_phrase_with_anything_earlier(earlier):
    shared = set(SHARED_TOKENS)
    old = _earlier_tokens(earlier)
    assert {"endorses", "lived", "hx", "deny", "yes", "ruled", "concern"} <= old  # not vacuous
    pool_d = pool_tokens("D")
    assert not (pool_d - shared) & old, (pool_d - shared) & old
    w_d = _template_words("W_D")
    assert w_d and not (w_d - shared) & (old | pool_d), (w_d - shared) & (old | pool_d)
    earlier_pairs = set().union(*(_template_pairs(f) for f in ("W_A", "W_B", "W_C")))
    assert ("<x>", "<x>") in earlier_pairs  # "{s} {c}" in W_A
    assert not _template_pairs("W_D") & earlier_pairs, _template_pairs("W_D") & earlier_pairs
    for family in ("W_A", "W_B", "W_C"):
        assert not set(FAMILIES[family]) ^ set(FAMILIES["W_D"])


@needs_data
def test_pool_d_never_appears_in_the_v1_data_files():
    old = set().union(*(tokens(path.read_text(encoding="utf-8")) for path in
                        [*V1_FILES, SPLITS / "train_sft.jsonl", SPLITS / "validation_sft.jsonl",
                         SPLITS / "train_dpo.jsonl"] if path.exists()))
    assert not (pool_tokens("D") - set(SHARED_TOKENS)) & old
    assert not (_template_words("W_D") - set(SHARED_TOKENS)) & old


# ---------------------------------------------------------------- drafts

def test_familiar_sealed_sentences_and_frames_never_occur_in_v4_training_notes(built, earlier):
    directory, _ = earlier["v4"]
    train = load(directory / "train.jsonl") + load(directory / "validation.jsonl")
    for name in ("train.jsonl", "validation.jsonl"):
        local = DATA / "v4" / name
        if local.exists():
            assert local.read_bytes() == (directory / name).read_bytes()
    sealed = [r for r in load(built[0] / "sealed" / "test.jsonl") if r["cell"].endswith("_A_WA")]
    assert len(sealed) == 375
    assert not _sentences(sealed) & _sentences(train)
    v3_train = [r for r in train if "cell" in r]
    v1_train = [r for r in train if "cell" not in r]
    assert v1_train and not _frames_of(sealed) & (_frames_of(v3_train) | v1_frames(v1_train))


def test_unfamiliar_sentences_never_occur_in_any_earlier_note(built, earlier):
    unfamiliar = [r for r in load(built[0] / "sealed" / "test.jsonl") if r["cell"].endswith("_D_WD")]
    assert len(unfamiliar) == 375
    notes = _sentences(earlier_rows(earlier))
    assert not _sentences(unfamiliar) & notes
    for row in unfamiliar:
        for fact in row["facts"]:
            assert fact["kind"] != "finding" or CONCEPTS[fact["concept"]] in ALL_POOLS["D"]


def test_every_w_d_template_is_used_with_more_than_one_label(built):
    used = {}
    for row in load(built[0] / "sealed" / "test.jsonl"):
        if row["cell"].endswith("_D_WD"):
            for fact in row["facts"]:
                used.setdefault(fact["template"], set()).add(fact["label"])
    expected = {f"W_D.{kind}.{i}" for kind, templates in FAMILIES["W_D"].items()
                for i in range(len(templates))}
    assert set(used) == expected
    assert all(len(found) >= 2 for found in used.values()), used
