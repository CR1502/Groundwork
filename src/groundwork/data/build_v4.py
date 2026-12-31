"""Build the v4 synthetic dataset: the v3 data, three new sealed source styles and v1 rows.

The v3 cells are regenerated unchanged and in order. Six new sealed cells are appended after them
(paren_list, problem_list and shorthand, each with a familiar and an unfamiliar wording cell), so
every earlier case is the same. Training gains 150 whole v1 training patients and validation 12
whole v1 validation patients. The v1 rows are copied unchanged and appended after the v3 rows.
The v3 files are regenerated only in memory, to hash them and prove nothing drifted.

Run with: PYTHONPATH=src python -m groundwork.data.build_v4
"""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from random import Random

from groundwork.data import build_v3
from groundwork.data.build_v2 import (Cell, _distribution, _error_types, make_rows, rule_baselines,
                                      sample_cases, sha256_file, validate_row)
from groundwork.data.render import HELD_OUT_PERCENT, Frames
from groundwork.data.vocab import CONCEPTS, POOLS, SHARED_TOKENS, SOURCE_STYLES, pool_tokens

MASTER_SEED = 8_2026
GENERATOR_FILES_V4 = build_v3.GENERATOR_FILES_V3 + ("build_v4.py",)
V1_TRAIN_PATIENTS = 150
V1_VALIDATION_PATIENTS = 12

NEW_CELLS = tuple(
    Cell("sealed_test", f"{style}_{pool}_{wording}", pool, f"W_{pool}", 125, 1, (style,), frames)
    for style in SOURCE_STYLES["v4_sealed"]
    for pool, wording, frames in (("A", "WA", "sealed"), ("B", "WB", None)))
FILES = {"train": "train.jsonl", "validation": "validation.jsonl", "sealed_test": "sealed/test.jsonl"}
V3_FILES = build_v3.FILES


def v4_cells() -> tuple[tuple[Cell, ...], tuple[Cell, ...]]:
    """Return (all cells in sampler order, the v3 cells that are written)."""
    v3_all, v3_written = build_v3.v3_cells()
    return v3_all + NEW_CELLS, v3_written


def _dump(rows: list[dict]) -> str:
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def _load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def choose_v1_rows(data_dir: Path, master_seed: int = MASTER_SEED) -> tuple[dict, dict]:
    """Whole v1 patients, chosen over sorted patient IDs. Returns (rows, patient ids) by split."""
    rows, patients = {}, {}
    for split, count in (("train", V1_TRAIN_PATIENTS), ("validation", V1_VALIDATION_PATIENTS)):
        source = _load(data_dir / "splits" / f"{split}.jsonl")
        by_patient = {}
        for row in source:
            by_patient.setdefault(row["patient_id"], []).append(row)
        chosen = sorted(Random(master_seed).sample(sorted(by_patient), count))
        patients[split] = chosen
        rows[split] = [row for patient in chosen for row in by_patient[patient]]
    return rows, patients


V1_SENTENCE = re.compile(r"The patient (reports|denies) (.+?)(?: for \d+ (?:days?|weeks?))?\.")
_FORM_INDEX = {form.lower(): (c.id, i) for c in CONCEPTS.values() for i, form in enumerate(c.forms)}


def v1_frames(rows: list[dict]) -> set[tuple]:
    """The W_A frames (family, kind, template, concept, form) the v1 notes already use."""
    frames = set()
    for row in rows:
        for sentence in re.split(r"(?<=\.) ", row["input"]["generated_note"]):
            match = V1_SENTENCE.fullmatch(sentence)
            if not match:
                raise ValueError(f"Unexpected v1 sentence: {sentence}")
            kind = "denied" if match[1] == "denies" else (
                "duration" if " for " in sentence else "present")
            concept, form = _FORM_INDEX[match[2].lower()]
            frames.add(("W_A", kind, 0, concept, form))
    return frames


class NewCellFrames(Frames):
    """Familiar sealed frames, minus every W_A frame the added v1 training notes use."""

    def __init__(self, master_seed: int, mode: str | None, blocked: set[tuple]):
        super().__init__(master_seed, mode)
        self.blocked = blocked

    def allows(self, family: str, fact: dict, frame: tuple) -> bool:
        if self.mode == "sealed" and family == "W_A" and frame in self.blocked:
            return False
        return super().allows(family, fact, frame)


def _token_lengths(rows_by_split: dict[str, list[dict]], tokenizer_dir: Path) -> dict:
    from transformers import AutoTokenizer

    from groundwork.contract import COPY_V1, IDS_V2
    from groundwork.training.finetune import qwen_tokens
    from groundwork.training.prepare import make_conversation
    from groundwork.data.build_v2 import MAX_SEQ_LENGTH

    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir))
    longest = {}
    for split, rows in rows_by_split.items():
        for row in rows:
            if row["output"] is None:
                continue
            for contract in (COPY_V1, IDS_V2):
                messages = make_conversation(row, contract)["messages"]
                length = len(qwen_tokens(tokenizer, messages, add_generation_prompt=False))
                entry = longest.setdefault(contract, {})
                entry[split] = max(entry.get(split, 0), length)
    for contract, splits in longest.items():
        if max(splits.values()) > MAX_SEQ_LENGTH:
            raise ValueError(f"A {contract} example exceeds {MAX_SEQ_LENGTH} tokens: {splits}")
    return {"max_seq_length": MAX_SEQ_LENGTH, "longest": longest}


def build(out_dir: Path, master_seed: int = MASTER_SEED, scale: float = 1.0,
          tokenizer_dir: Path | None = None, data_dir: Path | None = None) -> dict:
    data_dir = data_dir or Path(__file__).resolve().parents[3] / "data"
    cells, v3_written = v4_cells()
    v1_rows, v1_patients = choose_v1_rows(data_dir, master_seed)
    blocked = v1_frames(v1_rows["train"] + v1_rows["validation"])
    rows, v2_sealed = [], []
    for cell, index, seed, case in sample_cases(master_seed, cells, scale):
        frames = NewCellFrames(master_seed, cell.frames, blocked) if cell in NEW_CELLS else None
        made = make_rows(master_seed, cell, index, seed, case, frames)
        if cell in build_v3.NEW_CELLS or cell in NEW_CELLS:
            version = "v4" if cell in NEW_CELLS else "v3"
            for row in made:
                row["case_id"] = row["patient_id"] = (
                    f"{version}-{cell.split}-{cell.name}-{index + 1:05d}")
        (rows if cell in v3_written or cell in NEW_CELLS else v2_sealed).extend(made)
    for row in rows + v2_sealed:
        validate_row(row)
    sentences = sum(len(row["labels"]) for row in rows)

    # The v3 files, regenerated in memory only, to prove the v3 rows did not change.
    v3_rows = [row for row in rows if row["cell"] not in {c.name for c in NEW_CELLS}
               or row["split"] != "sealed_test"]
    v3_regenerated = {}
    for split, name in V3_FILES.items():
        group = [row for row in v3_rows if row["split"] == split]
        v3_regenerated[name] = hashlib.sha256(_dump(group).encode("utf-8")).hexdigest()
    v2_sealed_sha256 = hashlib.sha256(_dump(v2_sealed).encode("utf-8")).hexdigest()

    written = {
        "train": [row for row in rows if row["split"] == "train"] + v1_rows["train"],
        "validation": [row for row in rows if row["split"] == "validation"] + v1_rows["validation"],
        "sealed_test": [row for row in rows if row["split"] == "sealed_test"
                        and row["cell"] in {c.name for c in NEW_CELLS}],
    }
    files = {}
    for split, name in FILES.items():
        path = out_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(_dump(written[split]), encoding="utf-8")
        files[name] = sha256_file(path)

    new_names = {c.name for c in NEW_CELLS}
    sealed = [r for r in rows if r["split"] == "sealed_test" and r["cell"] in new_names]
    v3_part = [r for r in rows if r["split"] in ("train", "validation")]
    counted = v3_part + sealed
    counts = {"train": {"v3_rows": {}, "v1_rows": {"cases": 0, "rows": len(v1_rows["train"])}},
              "validation": {"v3_rows": {}, "v1_rows": {"cases": 0,
                                                        "rows": len(v1_rows["validation"])}},
              "sealed_test": {}}
    counts["train"]["v1_rows"]["cases"] = len(v1_patients["train"])
    counts["validation"]["v1_rows"]["cases"] = len(v1_patients["validation"])
    for row in counted:
        group = counts[row["split"]]
        group = group["v3_rows"] if row["split"] != "sealed_test" else group
        entry = group.setdefault(row["cell"], {"cases": 0, "rows": 0})
        entry["rows"] += 1
        entry["cases"] += row["draft_index"] == 0
    style_mix = {}
    for row in counted:
        if row["draft_index"] == 0:
            cell = style_mix.setdefault(row["split"], {}).setdefault(row["cell"], Counter())
            cell[row["meta"]["source_style"]] += 1
    style_mix = {split: {cell: dict(sorted(c.items())) for cell, c in group.items()}
                 for split, group in style_mix.items()}

    source_dir = Path(__file__).parent
    manifest = {
        "dataset": "groundwork-v4-synthetic",
        "master_seed": master_seed,
        "scale": scale,
        "per_case_seed": "int(sha256(f'{master}|{split}/{cell}|{index}|{attempt}')[:16], 16)",
        "held_out_frame_percent": HELD_OUT_PERCENT,
        "v2_sealed_regenerated_sha256": v2_sealed_sha256,
        "v3_regenerated_sha256": v3_regenerated,
        "v1_rows": {"rule": "random.Random(master_seed).sample(sorted patient ids, n), "
                            "chosen patients in sorted order, drafts in file order, "
                            "appended after the v3 rows",
                    "train_patients": v1_patients["train"],
                    "validation_patients": v1_patients["validation"],
                    "rows": {"train": len(v1_rows["train"]),
                             "validation": len(v1_rows["validation"])}},
        "counts": counts,
        "style_mix": style_mix,
        "label_distribution": _distribution(counted, lambda r: r["labels"]),
        "error_types": _distribution(counted, _error_types),
        "cells": {cell.key: {"symptom_pool": cell.pool, "wording": cell.wording,
                             "source_styles": list(cell.styles), "drafts_per_case": cell.drafts,
                             "frames": cell.frames, "mixed": cell.mixed} for cell in NEW_CELLS},
        "pools": {name: [c.id for c in pool] for name, pool in POOLS.items()},
        "pool_tokens": {name: sorted(pool_tokens(name)) for name in POOLS},
        "shared_token_allowlist": list(SHARED_TOKENS),
        "files": files,
        "generator_sources": {name: sha256_file(source_dir / name) for name in GENERATOR_FILES_V4},
        "label_checker": {"rows": len(rows), "sentences": sentences, "agreement": 1.0},
        "rule_baselines": rule_baselines(sealed),
    }
    if tokenizer_dir is not None:
        manifest["token_lengths"] = _token_lengths(
            {"train": written["train"], "validation": written["validation"],
             "sealed_test": written["sealed_test"]}, tokenizer_dir)
    text = json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    (out_dir / "manifest.json").write_text(text, encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the v4 synthetic dataset.")
    parser.add_argument("--out", type=Path, default=Path("data/v4"))
    parser.add_argument("--tokenizer", type=Path, default=Path("models/Qwen3-1.7B"))
    parser.add_argument("--skip-tokens", action="store_true")
    args = parser.parse_args()
    tokenizer = None if args.skip_tokens else args.tokenizer
    manifest = build(args.out, tokenizer_dir=tokenizer)
    print(json.dumps({key: manifest[key] for key in
                      ("counts", "style_mix", "v1_rows", "label_checker", "token_lengths")
                      if key in manifest}, indent=2))


if __name__ == "__main__":
    main()
