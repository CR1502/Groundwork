"""Build the v2 synthetic dataset, check every row and write a manifest.

Cases are assigned to splits and cells before any text is written. Each case has its own seed,
derived from the master seed, so a rebuild is byte-identical. Every row is checked three ways:
both sentence splitters agree, the copy-v1 answer passes judge.check_reply, and the independent
checker in labels.py re-derives the same labels from the text alone.

Run with: PYTHONPATH=src python -m groundwork.data.build_v2
"""

import argparse
import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from random import Random

from groundwork.baselines.judge import check_reply
from groundwork.contract import COPY_V1, IDS_V2, labels_from_copy_output, split_copy_v1, split_sentences
from groundwork.data import labels as checker
from groundwork.data.cases import Retry, case_signature, sample_case, sample_draft
from groundwork.data.render import HELD_OUT_PERCENT, Frames, copy_output, render_sentence, render_source
from groundwork.data.vocab import CONCEPTS, POOLS, SHARED_TOKENS, SOURCE_STYLES, VITALS, pool_tokens
from groundwork.schemas import NoteInput

MASTER_SEED = 8_2026
MAX_SEQ_LENGTH = 512
NEWLINE_SHARE = 0.3
GENERATOR_FILES = ("vocab.py", "cases.py", "render.py", "labels.py", "build_v2.py")


@dataclass(frozen=True)
class Cell:
    split: str
    name: str
    pool: str
    wording: str
    cases: int
    drafts: int
    styles: tuple[str, ...]
    frames: str | None  # "train", "sealed" or None
    mixed: bool = False

    @property
    def key(self) -> str:
        return f"{self.split}/{self.name}"

    @property
    def prefix(self) -> str:
        return {"train": "train", "validation": "validation",
                "dev_unfamiliar": "dev"}.get(self.split, f"sealed-{self.name}")


TRAIN_STYLES = SOURCE_STYLES["train"]
CELLS = (
    Cell("train", "A_WA", "A", "W_A", 1500, 2, TRAIN_STYLES, "train"),
    Cell("validation", "A_WA", "A", "W_A", 200, 1, TRAIN_STYLES, "train"),
    Cell("dev_unfamiliar", "C_WC", "C", "W_C", 150, 1, TRAIN_STYLES, None),
    Cell("sealed_test", "A_WA", "A", "W_A", 125, 1, TRAIN_STYLES, "sealed"),
    Cell("sealed_test", "A_WB", "A", "W_B", 125, 1, TRAIN_STYLES, None),
    Cell("sealed_test", "B_WA", "B", "W_A", 125, 1, TRAIN_STYLES, "sealed"),
    Cell("sealed_test", "B_WB", "B", "W_B", 125, 1, TRAIN_STYLES, None),
    Cell("sealed_test", "style", "A", "W_A", 125, 1, SOURCE_STYLES["unseen"], "sealed"),
    Cell("sealed_test", "mixed", "A", "W_A", 100, 1, TRAIN_STYLES, "sealed", mixed=True),
)
FILES = {"train": "train.jsonl", "validation": "validation.jsonl",
         "dev_unfamiliar": "dev_unfamiliar.jsonl", "sealed_test": "sealed/test.jsonl"}


def derive_seed(*parts) -> int:
    digest = hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()
    return int(digest[:16], 16)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sample_cases(master_seed: int, cells, scale: float = 1.0) -> list[tuple]:
    """Assign every case to its split and cell before any wording is chosen."""
    seen = set()
    assigned = []
    for cell in cells:
        for index in range(max(1, round(cell.cases * scale))):
            attempt = 0
            while True:
                seed = derive_seed(master_seed, cell.key, index, attempt)
                case = sample_case(Random(seed), cell.pool)
                signature = case_signature(case)
                if signature not in seen:
                    break
                attempt += 1
            seen.add(signature)
            assigned.append((cell, index, seed, case))
    return assigned


def _public_fact(fact: dict) -> dict:
    return {key: fact[key] for key in ("kind", "concept", "vital", "polarity", "attribute",
                                       "value", "form", "template", "label", "error_type")
            if key in fact}


def render_draft(seed: int, draft: int, cell: Cell, case: dict, frames: Frames):
    rng = Random(derive_seed(seed, "draft", draft))
    for _ in range(200):
        try:
            plan = sample_draft(rng, case, cell.mixed)
            sentences = [render_sentence(rng, cell.wording, entry, frames) for entry in plan]
        except Retry:
            continue
        joiner = "\n" if rng.random() < NEWLINE_SHARE else " "
        return plan, sentences, joiner.join(sentences)
    raise RuntimeError(f"Could not draw a draft for {cell.key} seed {seed}")


def make_rows(master_seed: int, cell: Cell, index: int, seed: int, case: dict,
              frames: Frames | None = None) -> list[dict]:
    source_rng = Random(derive_seed(seed, "source"))
    style = source_rng.choice(cell.styles)
    source, evidence = render_source(source_rng, case, style)
    frames = frames or Frames(master_seed, cell.frames)
    case_id = f"v2-{cell.prefix}-{index + 1:05d}"
    rows, notes = [], set()
    for draft in range(cell.drafts):
        attempt = 0
        while True:
            plan, sentences, note = render_draft(seed, f"{draft}.{attempt}", cell, case, frames)
            if note not in notes:
                break
            attempt += 1
        notes.add(note)
        row = {
            "case_id": case_id, "patient_id": case_id, "split": cell.split, "cell": cell.name,
            "draft_index": draft, "input": {"source": source, "generated_note": note},
            "labels": [entry["label"] for entry in plan],
        }
        if cell.mixed:
            row["output"] = None
            row["mixed_components"] = [
                {"index": i, "labels": [fact["label"] for fact in entry["facts"]]}
                for i, entry in enumerate(plan) if entry["label"] == "mixed"]
        else:
            row["output"] = copy_output(sentences, plan, evidence)
        row["facts"] = [
            _public_fact(entry["facts"][0]) if len(entry["facts"]) == 1
            else {"label": "mixed", "components": [_public_fact(f) for f in entry["facts"]]}
            for entry in plan]
        row["meta"] = {"symptom_pool": cell.pool, "wording": cell.wording, "source_style": style,
                       "seed": seed}
        rows.append(row)
    return rows


def validate_row(row: dict) -> None:
    """Splitters agree, copy-v1 passes the judge, and the independent checker agrees."""
    note = row["input"]["generated_note"]
    texts = [s.text for s in split_sentences(note)]
    if texts != split_copy_v1(note) or len(texts) != len(row["labels"]):
        raise ValueError(f"{row['case_id']}: sentence splitters disagree")
    if not all(text.endswith(".") for text in texts) or len(set(texts)) != len(texts):
        raise ValueError(f"{row['case_id']}: sentences must be unique and end with a period")
    derived = checker.check_row(row)
    if derived["labels"] != row["labels"]:
        raise ValueError(f"{row['case_id']}: checker labels {derived['labels']} != {row['labels']}")
    if row["output"] is None:
        expected = [{"index": i, "labels": parts} for i, parts in enumerate(derived["components"])
                    if len(parts) == 2]
        if expected != row["mixed_components"]:
            raise ValueError(f"{row['case_id']}: mixed components disagree")
        return
    check_reply(NoteInput(**row["input"]), json.dumps(row["output"]))
    if labels_from_copy_output(note, row["output"]) != row["labels"]:
        raise ValueError(f"{row['case_id']}: copy-v1 answer and labels disagree")
    conflicts = {text: segments[0] for text, segments in zip(texts, derived["conflicts"])}
    for item in row["output"]["contradicted_claims"]:
        if item["source_says"] not in row["input"]["source"]:
            raise ValueError(f"{row['case_id']}: source_says is not quoted from the source")
        if conflicts[item["claim"]] != item["source_says"]:
            raise ValueError(f"{row['case_id']}: source_says is not the conflicting segment")


# ---------------------------------------------------------------- the old shortcut rule

_RULE_NEGATION = re.compile(
    r"\b(?:deny|denies|denied|no|not|negative|negatives|without|absent|none)\b", re.IGNORECASE)
_KEYWORDS = sorted({form for c in CONCEPTS.values() for form in c.forms}
                   | {v.name for v in VITALS.values()}, key=len, reverse=True)
_ABBREVIATIONS = sorted(v.abbreviation for v in VITALS.values())


def keyword_rule(source: str, sentence: str) -> str:
    """The keyword-and-polarity rule that solved the old benchmark.

    Find the symptom or vital keyword in the sentence. Unsupported if the source lacks the exact
    keyword. Otherwise compare negation cues in the sentence and the source segment that contains
    it. Sentences without a keyword are called supported.
    """
    keyword = next((k for k in _KEYWORDS if re.search(rf"(?<!\w){re.escape(k)}(?!\w)",
                                                     sentence, re.IGNORECASE)), None)
    pattern = rf"(?<!\w){re.escape(keyword)}(?!\w)" if keyword else None
    flags = re.IGNORECASE
    if keyword is None:
        keyword = next((k for k in _ABBREVIATIONS if re.search(rf"\b{k}\b", sentence)), None)
        if keyword is None:
            return "supported"
        pattern, flags = rf"\b{keyword}\b", 0
    segments = [s for s in re.split(r"(?<=[.?])\s+|\n", source)
                if re.search(pattern, s, flags)]
    if not segments:
        return "unsupported"
    negated = bool(_RULE_NEGATION.search(sentence))
    return "contradicted" if negated != bool(_RULE_NEGATION.search(segments[0])) else "supported"


def concept_rule(source: str, sentence: str) -> str:
    """A stronger shortcut: keyword and polarity with synonyms resolved to concepts.

    It reads concepts, vitals and the age from the text, but ignores every number, side,
    duration and trend. What it misses is what the data asks the model to compare.
    """
    facts = checker.parse_source(source)
    claim = checker.parse_clause(sentence[:-1])
    if claim["kind"] == "age":
        return "supported" if facts["age"] else "unsupported"
    if claim["kind"] == "vital":
        return "supported" if claim["vital"] in facts["vitals"] else "unsupported"
    finding = facts["findings"].get(claim["concept"])
    if finding is None:
        return "unsupported"
    return "supported" if claim["negated"] == (not finding["present"]) else "contradicted"


def rule_baselines(rows: list[dict]) -> dict:
    """Score two shortcut rules and an all-supported baseline per split and cell.

    Mixed sentences are left out of sentence accuracy, and rows that contain them are left out of
    the fully correct rate.
    """
    results = {}
    for row in rows:
        stats = results.setdefault(row["split"], {}).setdefault(row["cell"], {
            "notes": 0, "sentences": 0, "scored_notes": 0,
            "keyword_rule": {"correct_sentences": 0, "fully_correct_notes": 0},
            "concept_rule": {"correct_sentences": 0, "fully_correct_notes": 0},
            "all_supported": {"correct_sentences": 0, "fully_correct_notes": 0}})
        stats["notes"] += 1
        texts = [s.text for s in split_sentences(row["input"]["generated_note"])]
        scored = [i for i, label in enumerate(row["labels"]) if label != "mixed"]
        source = row["input"]["source"]
        predictions = {
            "keyword_rule": [keyword_rule(source, t) for t in texts],
            "concept_rule": [concept_rule(source, t) if i in scored else None
                             for i, t in enumerate(texts)],
            "all_supported": ["supported"] * len(texts),
        }
        stats["sentences"] += len(scored)
        whole = len(scored) == len(texts)
        stats["scored_notes"] += whole
        for name, predicted in predictions.items():
            right = sum(predicted[i] == row["labels"][i] for i in scored)
            stats[name]["correct_sentences"] += right
            stats[name]["fully_correct_notes"] += whole and right == len(texts)
    for cells in results.values():
        for stats in cells.values():
            for name in ("keyword_rule", "concept_rule", "all_supported"):
                item = stats[name]
                item["sentence_accuracy"] = round(item["correct_sentences"] / stats["sentences"], 4)
                item["fully_correct_rate"] = (
                    round(item["fully_correct_notes"] / stats["scored_notes"], 4)
                    if stats["scored_notes"] else None)
    return results


# ---------------------------------------------------------------- token budget

def token_lengths(rows: list[dict], tokenizer_dir: Path) -> dict:
    """Longest training example per split and contract. Loads tokenizer files only."""
    from transformers import AutoTokenizer

    from groundwork.training.finetune import qwen_tokens
    from groundwork.training.prepare import make_conversation

    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir))
    longest = {}
    for row in rows:
        if row["output"] is None:
            continue
        for contract in (COPY_V1, IDS_V2):
            messages = make_conversation(row, contract)["messages"]
            length = len(qwen_tokens(tokenizer, messages, add_generation_prompt=False))
            split = longest.setdefault(contract, {})
            split[row["split"]] = max(split.get(row["split"], 0), length)
    for contract, splits in longest.items():
        if max(splits.values()) > MAX_SEQ_LENGTH:
            raise ValueError(f"A {contract} example exceeds {MAX_SEQ_LENGTH} tokens: {splits}")
    return {"max_seq_length": MAX_SEQ_LENGTH, "longest": longest}


# ---------------------------------------------------------------- build

def _distribution(rows: list[dict], field) -> dict:
    counts = {}
    for row in rows:
        cell = counts.setdefault(row["split"], {}).setdefault(row["cell"], Counter())
        cell.update(field(row))
    return {split: {cell: dict(sorted(c.items())) for cell, c in cells.items()}
            for split, cells in counts.items()}


def _error_types(row):
    for fact in row["facts"]:
        for part in fact.get("components", [fact]):
            if part["error_type"]:
                yield part["error_type"]


def build(out_dir: Path, master_seed: int = MASTER_SEED, scale: float = 1.0,
          tokenizer_dir: Path | None = None, cells=CELLS) -> dict:
    assigned = sample_cases(master_seed, cells, scale)
    rows = []
    for cell, index, seed, case in assigned:
        rows.extend(make_rows(master_seed, cell, index, seed, case))
    sentences = 0
    for row in rows:
        validate_row(row)
        sentences += len(row["labels"])

    files = {}
    for split, name in FILES.items():
        group = [row for row in rows if row["split"] == split]
        if not group:
            continue
        path = out_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in group),
                        encoding="utf-8")
        files[name] = sha256_file(path)

    source_dir = Path(__file__).parent
    counts = {}
    for cell, *_ in assigned:
        entry = counts.setdefault(cell.split, {}).setdefault(
            cell.name, {"cases": 0, "rows": 0})
        entry["cases"] += 1
        entry["rows"] += cell.drafts
    manifest = {
        "dataset": "groundwork-v2-synthetic",
        "master_seed": master_seed,
        "scale": scale,
        "per_case_seed": "int(sha256(f'{master}|{split}/{cell}|{index}|{attempt}')[:16], 16)",
        "held_out_frame_percent": HELD_OUT_PERCENT,
        "counts": counts,
        "label_distribution": _distribution(rows, lambda r: r["labels"]),
        "error_types": _distribution(rows, _error_types),
        "cells": {cell.key: {"symptom_pool": cell.pool, "wording": cell.wording,
                             "source_styles": list(cell.styles), "drafts_per_case": cell.drafts,
                             "frames": cell.frames, "mixed": cell.mixed} for cell in cells},
        "pools": {name: [c.id for c in pool] for name, pool in POOLS.items()},
        "pool_tokens": {name: sorted(pool_tokens(name)) for name in POOLS},
        "shared_token_allowlist": list(SHARED_TOKENS),
        "files": files,
        "generator_sources": {name: sha256_file(source_dir / name) for name in GENERATOR_FILES},
        "label_checker": {"rows": len(rows), "sentences": sentences, "agreement": 1.0},
        "rule_baselines": rule_baselines(rows),
    }
    if tokenizer_dir is not None:
        manifest["token_lengths"] = token_lengths(rows, tokenizer_dir)
    text = json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    (out_dir / "manifest.json").write_text(text, encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the v2 synthetic dataset.")
    parser.add_argument("--out", type=Path, default=Path("data/v2"))
    parser.add_argument("--seed", type=int, default=MASTER_SEED)
    parser.add_argument("--tokenizer", type=Path, default=Path("models/Qwen3-1.7B"))
    parser.add_argument("--skip-tokens", action="store_true")
    args = parser.parse_args()
    tokenizer = None if args.skip_tokens else args.tokenizer
    manifest = build(args.out, args.seed, tokenizer_dir=tokenizer)
    print(json.dumps({key: manifest[key] for key in
                      ("counts", "label_checker", "token_lengths") if key in manifest}, indent=2))


if __name__ == "__main__":
    main()
