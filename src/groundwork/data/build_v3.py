"""Build the v3 synthetic dataset: the v2 cases and drafts with sources in several styles.

Every v2 case keeps its facts, its draft and its labels. Only the source wording changes. Training,
validation and the unfamiliar development split draw from four styles (v3_train). A development
split uses a fifth style (sections), and the sealed test uses two more (table, numbered). The v2
sealed cells are regenerated only to hash them, to prove the case sampling did not drift. They are
never written.

Run with: PYTHONPATH=src python -m groundwork.data.build_v3
"""

import argparse
import dataclasses
import hashlib
import json
from collections import Counter
from pathlib import Path

from groundwork.data.build_v2 import (CELLS as V2_CELLS, GENERATOR_FILES, Cell, _distribution,
                                      _error_types, make_rows, rule_baselines,
                                      sample_cases, sha256_file, token_lengths, validate_row)
from groundwork.data.render import HELD_OUT_PERCENT
from groundwork.data.vocab import POOLS, SHARED_TOKENS, SOURCE_STYLES, pool_tokens

MASTER_SEED = 8_2026
GENERATOR_FILES_V3 = GENERATOR_FILES + ("build_v3.py",)
REWRITTEN = ("train", "validation", "dev_unfamiliar")

NEW_CELLS = (
    Cell("dev_style", "sections_A_WA", "A", "W_A", 150, 1, SOURCE_STYLES["v3_dev"], "train"),
    Cell("sealed_test", "table_A_WA", "A", "W_A", 125, 1, ("table",), "sealed"),
    Cell("sealed_test", "table_B_WB", "B", "W_B", 125, 1, ("table",), None),
    Cell("sealed_test", "numbered_A_WA", "A", "W_A", 125, 1, ("numbered",), "sealed"),
    Cell("sealed_test", "numbered_B_WB", "B", "W_B", 125, 1, ("numbered",), None),
)
FILES = {"train": "train.jsonl", "validation": "validation.jsonl",
         "dev_unfamiliar": "dev_unfamiliar.jsonl", "dev_style": "dev_style.jsonl",
         "sealed_test": "sealed/test.jsonl"}


def v3_cells() -> tuple[tuple[Cell, ...], tuple[Cell, ...]]:
    """Return (all cells in build order, the cells that are written)."""
    cells = tuple(dataclasses.replace(cell, styles=SOURCE_STYLES["v3_train"])
                  if cell.split in REWRITTEN else cell for cell in V2_CELLS) + NEW_CELLS
    written = tuple(cell for cell in cells if cell in NEW_CELLS or cell.split in REWRITTEN)
    return cells, written


def _dump(rows: list[dict]) -> str:
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def build(out_dir: Path, master_seed: int = MASTER_SEED, scale: float = 1.0,
          tokenizer_dir: Path | None = None) -> dict:
    cells, written = v3_cells()
    rows, v2_sealed = [], []
    for cell, index, seed, case in sample_cases(master_seed, cells, scale):
        made = make_rows(master_seed, cell, index, seed, case)
        if cell in NEW_CELLS:
            for row in made:
                row["case_id"] = row["patient_id"] = (
                    f"v3-{cell.split}-{cell.name}-{index + 1:05d}")
        (rows if cell in written else v2_sealed).extend(made)
    for row in rows + v2_sealed:
        validate_row(row)
    sentences = sum(len(row["labels"]) for row in rows)
    v2_sealed_sha256 = hashlib.sha256(_dump(v2_sealed).encode("utf-8")).hexdigest()

    files = {}
    for split, name in FILES.items():
        group = [row for row in rows if row["split"] == split]
        path = out_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(_dump(group), encoding="utf-8")
        files[name] = sha256_file(path)

    counts = {}
    for row in rows:
        entry = counts.setdefault(row["split"], {}).setdefault(row["cell"], {"cases": 0, "rows": 0})
        entry["rows"] += 1
        entry["cases"] += row["draft_index"] == 0
    style_mix = {}
    for row in rows:
        if row["draft_index"] == 0:
            cell = style_mix.setdefault(row["split"], {}).setdefault(row["cell"], Counter())
            cell[row["meta"]["source_style"]] += 1
    style_mix = {split: {cell: dict(sorted(c.items())) for cell, c in group.items()}
                 for split, group in style_mix.items()}

    source_dir = Path(__file__).parent
    manifest = {
        "dataset": "groundwork-v3-synthetic",
        "master_seed": master_seed,
        "scale": scale,
        "per_case_seed": "int(sha256(f'{master}|{split}/{cell}|{index}|{attempt}')[:16], 16)",
        "held_out_frame_percent": HELD_OUT_PERCENT,
        "v2_sealed_regenerated_sha256": v2_sealed_sha256,
        "counts": counts,
        "style_mix": style_mix,
        "label_distribution": _distribution(rows, lambda r: r["labels"]),
        "error_types": _distribution(rows, _error_types),
        "cells": {cell.key: {"symptom_pool": cell.pool, "wording": cell.wording,
                             "source_styles": list(cell.styles), "drafts_per_case": cell.drafts,
                             "frames": cell.frames, "mixed": cell.mixed} for cell in written},
        "pools": {name: [c.id for c in pool] for name, pool in POOLS.items()},
        "pool_tokens": {name: sorted(pool_tokens(name)) for name in POOLS},
        "shared_token_allowlist": list(SHARED_TOKENS),
        "files": files,
        "generator_sources": {name: sha256_file(source_dir / name) for name in GENERATOR_FILES_V3},
        "label_checker": {"rows": len(rows), "sentences": sentences, "agreement": 1.0},
        "rule_baselines": rule_baselines(rows),
    }
    if tokenizer_dir is not None:
        manifest["token_lengths"] = token_lengths(rows, tokenizer_dir)
    text = json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    (out_dir / "manifest.json").write_text(text, encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the v3 synthetic dataset.")
    parser.add_argument("--out", type=Path, default=Path("data/v3"))
    parser.add_argument("--tokenizer", type=Path, default=Path("models/Qwen3-1.7B"))
    parser.add_argument("--skip-tokens", action="store_true")
    args = parser.parse_args()
    tokenizer = None if args.skip_tokens else args.tokenizer
    manifest = build(args.out, tokenizer_dir=tokenizer)
    print(json.dumps({key: manifest[key] for key in
                      ("counts", "style_mix", "v2_sealed_regenerated_sha256", "label_checker",
                       "token_lengths") if key in manifest}, indent=2))


if __name__ == "__main__":
    main()
