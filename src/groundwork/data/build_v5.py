"""Build the v5 sealed test: three new layouts, each with a familiar and an unfamiliar cell.

Every v4 cell is sampled first, in build_v4 order, so the new cases differ from every earlier case.
Six new sealed cells are appended after them. The familiar cells use pool A symptoms and W_A
wording with held-out frames only, minus every W_A frame the v1 training notes in v4 use. The
unfamiliar cells use the new pool D and the new wording W_D. Only the new sealed rows are written,
with a manifest. The normaliser of ids-v3 and ids-v4 must leave every source unchanged.

Run with: PYTHONPATH=src python -m groundwork.data.build_v5 [--out data/v5] [--skip-tokens]
"""

import argparse
import importlib.util
import json
from collections import Counter
from pathlib import Path

from groundwork.contract import normalize_source
from groundwork.data import build_v4
from groundwork.data.build_v2 import (Cell, _distribution, _error_types, make_rows, rule_baselines,
                                      sample_cases, sha256_file, validate_row)
from groundwork.data.build_v4 import NewCellFrames, choose_v1_rows, v1_frames
from groundwork.data.render import HELD_OUT_PERCENT
from groundwork.data.vocab import ALL_POOLS, SHARED_TOKENS, SOURCE_STYLES, pool_tokens

MASTER_SEED = 8_2026
GENERATOR_FILES_V5 = build_v4.GENERATOR_FILES_V4 + ("build_v5.py",)
PROMPT_LIMIT = 512  # the generation prompt limit of Phases 8 to 11

NEW_CELLS = tuple(
    Cell("sealed_test", f"{style}_{pool}_W{pool}", pool, f"W_{pool}", 125, 1, (style,), frames)
    for style in SOURCE_STYLES["v5_sealed"]
    for pool, frames in (("A", "sealed"), ("D", None)))
FILES = {"sealed_test": "sealed/test.jsonl"}


def v5_cells() -> tuple[Cell, ...]:
    """Every v4 cell in sampler order, then the new cells."""
    return build_v4.v4_cells()[0] + NEW_CELLS


def _dump(rows: list[dict]) -> str:
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


# ---------------------------------------------------------------- token budget

def ids_v4_available() -> bool:
    return importlib.util.find_spec("groundwork.contract_v4") is not None


def longest_prompts(rows: list[dict], tokenizer) -> dict:
    """The longest generation prompt and training example per contract, with the Qwen chat
    template. ids-v4 is measured only when its contract module exists."""
    from groundwork.contract import COPY_V1, IDS_V3
    from groundwork.training.finetune import qwen_tokens
    from groundwork.training.prepare import make_conversation

    contracts, skipped = [COPY_V1, IDS_V3], {}
    if ids_v4_available():
        contracts.append("ids-v4")
    else:
        skipped["ids-v4"] = "groundwork.contract_v4 is not available, so ids-v4 was not measured."
    longest = {}
    for contract in contracts:
        prompt = example = 0
        for row in rows:
            messages = make_conversation(row, contract)["messages"]
            prompt = max(prompt, len(qwen_tokens(tokenizer, messages[:-1],
                                                 add_generation_prompt=True)))
            example = max(example, len(qwen_tokens(tokenizer, messages,
                                                   add_generation_prompt=False)))
        if prompt > PROMPT_LIMIT:
            raise ValueError(f"A {contract} prompt is over {PROMPT_LIMIT} tokens: {prompt}")
        longest[contract] = {"prompt": prompt, "example": example}
    result = {"prompt_limit": PROMPT_LIMIT, "longest": longest}
    if skipped:
        result["skipped"] = skipped
    return result


def token_lengths(rows: list[dict], tokenizer_dir: Path) -> dict:
    """Loads tokenizer files only."""
    from transformers import AutoTokenizer

    return longest_prompts(rows, AutoTokenizer.from_pretrained(str(tokenizer_dir)))


# ---------------------------------------------------------------- build

def build(out_dir: Path, master_seed: int = MASTER_SEED, scale: float = 1.0,
          tokenizer_dir: Path | None = None, data_dir: Path | None = None) -> dict:
    data_dir = data_dir or Path(__file__).resolve().parents[3] / "data"
    v1_rows, _ = choose_v1_rows(data_dir, master_seed)
    blocked = v1_frames(v1_rows["train"] + v1_rows["validation"])
    cells = v5_cells()
    assigned = sample_cases(master_seed, cells, scale)
    rows = []
    for cell, index, seed, case in assigned:
        if cell not in NEW_CELLS:
            continue
        made = make_rows(master_seed, cell, index, seed, case,
                         NewCellFrames(master_seed, cell.frames, blocked))
        for row in made:
            row["case_id"] = row["patient_id"] = f"v5-{cell.split}-{cell.name}-{index + 1:05d}"
        rows.extend(made)
    for row in rows:
        validate_row(row)
    changed = sum(normalize_source(source) != source
                  for source in (row["input"]["source"] for row in rows))
    if changed:
        raise ValueError(f"The normaliser changes {changed} v5 sources.")
    sentences = sum(len(row["labels"]) for row in rows)

    path = out_dir / FILES["sealed_test"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_dump(rows), encoding="utf-8")
    files = {FILES["sealed_test"]: sha256_file(path)}

    counts, style_mix = {}, {}
    for row in rows:
        entry = counts.setdefault(row["split"], {}).setdefault(row["cell"], {"cases": 0, "rows": 0})
        entry["rows"] += 1
        entry["cases"] += row["draft_index"] == 0
        if row["draft_index"] == 0:
            mix = style_mix.setdefault(row["split"], {}).setdefault(row["cell"], Counter())
            mix[row["meta"]["source_style"]] += 1
    style_mix = {split: {cell: dict(sorted(c.items())) for cell, c in group.items()}
                 for split, group in style_mix.items()}

    source_dir = Path(__file__).parent
    manifest = {
        "dataset": "groundwork-v5-synthetic",
        "master_seed": master_seed,
        "scale": scale,
        "per_case_seed": "int(sha256(f'{master}|{split}/{cell}|{index}|{attempt}')[:16], 16)",
        "case_sampling": "every v4 cell first, in build_v4 order, then the new cells, so no new "
                         "case repeats an earlier case",
        "earlier_cases": len(assigned) - len(rows),
        "held_out_frame_percent": HELD_OUT_PERCENT,
        "blocked_v1_frames": {"rule": "familiar cells drop every W_A frame the v4 v1 training and "
                                      "validation notes use", "count": len(blocked)},
        "counts": counts,
        "cell_order": [cell.name for cell in NEW_CELLS],  # the order of rows in the sealed file
        "style_mix": style_mix,
        "label_distribution": _distribution(rows, lambda r: r["labels"]),
        "error_types": _distribution(rows, _error_types),
        "cells": {cell.key: {"symptom_pool": cell.pool, "wording": cell.wording,
                             "source_styles": list(cell.styles), "drafts_per_case": cell.drafts,
                             "frames": cell.frames, "mixed": cell.mixed} for cell in NEW_CELLS},
        "pools": {name: [c.id for c in pool] for name, pool in ALL_POOLS.items()},
        "pool_tokens": {name: sorted(pool_tokens(name)) for name in ALL_POOLS},
        "shared_token_allowlist": list(SHARED_TOKENS),
        "files": files,
        "generator_sources": {name: sha256_file(source_dir / name) for name in GENERATOR_FILES_V5},
        "label_checker": {"rows": len(rows), "sentences": sentences, "agreement": 1.0},
        "sources_changed_by_normaliser": changed,
        "rule_baselines": rule_baselines(rows),
    }
    if tokenizer_dir is not None:
        manifest["token_lengths"] = token_lengths(rows, tokenizer_dir)
    text = json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    (out_dir / "manifest.json").write_text(text, encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the v5 sealed test.")
    parser.add_argument("--out", type=Path, default=Path("data/v5"))
    parser.add_argument("--tokenizer", type=Path, default=Path("models/Qwen3-1.7B"))
    parser.add_argument("--skip-tokens", action="store_true")
    args = parser.parse_args()
    tokenizer = None if args.skip_tokens else args.tokenizer
    manifest = build(args.out, tokenizer_dir=tokenizer)
    print(json.dumps({key: manifest[key] for key in
                      ("counts", "label_checker", "sources_changed_by_normaliser", "token_lengths")
                      if key in manifest}, indent=2))


if __name__ == "__main__":
    main()
