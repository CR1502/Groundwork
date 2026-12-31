"""Post-hoc diagnostic: do numbered-list sources fail because their line numbers collide with
the note's sentence numbers?

The Phase 9 sealed test is already opened and scored, so this reuses it for diagnosis only. It
never feeds a release decision. Each numbered source is rewritten two ways and the existing
adapters are rerun with the Phase 9 settings:

- letters: "1. Patient aged 54" -> "a. Patient aged 54" (same list layout, no integers)
- stripped: "1. Patient aged 54" -> "Patient aged 54" (no list markers)

    python -m groundwork.evaluation.numbering_diagnostic run ids-v2_v3_400_s42
    python -m groundwork.evaluation.numbering_diagnostic score
"""

import argparse
import json
import re
import string
import subprocess
from pathlib import Path

from groundwork.evaluation.common_task import score_set
from groundwork.evaluation.phase8_generate import BATCH, LIMIT, digest, file_sha256
from groundwork.evaluation.phase9_generate import load_rows, model_spec, replies
from groundwork.evaluation.protocol import summarize

ROOT = Path("outputs/phase10/diagnostic")
RESULT = Path("results/phase10_diagnostic.json")
PHASE9_RESULT = Path("results/phase9.json")
MODELS = ("ids-v2_v3_400_s42", "ids-v2_v3_400_s43", "ids-v2_v3_400_s44")
VARIANTS = ("letters", "stripped")
_MARKER = re.compile(r"^(\d+)\. ", re.MULTILINE)


def rewrite(source: str, variant: str) -> str:
    """Rewrite the leading list numbers of a numbered source. Other text is unchanged."""
    if variant == "letters":
        def letter(match):
            index = int(match.group(1)) - 1
            if not 0 <= index < len(string.ascii_lowercase):
                raise ValueError(f"Cannot letter item {match.group(1)}")
            return f"{string.ascii_lowercase[index]}. "
        return _MARKER.sub(letter, source)
    if variant == "stripped":
        return _MARKER.sub("", source)
    raise ValueError(f"Unknown variant {variant}")


def numbered_rows():
    """The numbered-list rows of the opened Phase 9 sealed test, in file order."""
    return [row for row in load_rows("v3_sealed") if row["cell"].startswith("numbered")]


def variant_rows(variant):
    rows = []
    for row in numbered_rows():
        changed = dict(row)
        changed["input"] = dict(row["input"], source=rewrite(row["input"]["source"], variant))
        rows.append(changed)
    return rows


def phase9_scored():
    """The diagnostic may run only once the Phase 9 sealed results are committed and clean."""
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", str(PHASE9_RESULT)],
                             capture_output=True).returncode == 0
    clean = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", str(PHASE9_RESULT)],
                           capture_output=True).returncode == 0
    return tracked and clean


def run(name):
    if not phase9_scored():
        raise PermissionError("The Phase 9 sealed results must be committed before this diagnostic.")
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.generate import batch_generate
    from mlx_lm.sample_utils import make_sampler

    from groundwork.contract import build_messages
    from groundwork.training.finetune import MODELS as BASES, qwen_tokens

    adapter, contract = model_spec(name)
    base = BASES["qwen3"]
    files = sorted(base.glob("*.json")) + sorted(base.glob("*.safetensors"))
    files += [adapter / "adapter_config.json", adapter / "adapters.safetensors"]
    key = digest({"name": name, "contract": contract,
                  "files": {str(path): file_sha256(path) for path in files},
                  "batch": BATCH, "limit": LIMIT})
    model, tokenizer = load(str(base), adapter_path=str(adapter))
    model.eval()
    mx.eval(model.parameters())
    sampler = make_sampler(temp=0.0)
    directory = ROOT / name
    directory.mkdir(parents=True, exist_ok=True)
    for variant in VARIANTS:
        rows = variant_rows(variant)
        for i in range(0, len(rows), BATCH):
            group = rows[i:i + BATCH]
            dest = directory / f"{variant}_{i}.json"
            rows_key = digest([row["input"] for row in group])
            if dest.exists():
                old = json.loads(dest.read_text())
                if old["key"] != key or old["rows"] != rows_key:
                    raise ValueError(f"Stale batch {dest}")
                continue
            prompts = []
            for row in group:
                tokens = qwen_tokens(tokenizer, build_messages(
                    contract, row["input"]["source"], row["input"]["generated_note"]),
                    add_generation_prompt=True)
                if len(tokens) > LIMIT:
                    raise ValueError(f"Prompt over {LIMIT} tokens: {row['case_id']}")
                prompts.append(tokens)
            response = batch_generate(model, tokenizer, prompts, max_tokens=LIMIT, sampler=sampler)
            if len(response.texts) != len(group):
                raise ValueError("Incomplete batch")
            temp = dest.with_suffix(".tmp")
            temp.write_text(json.dumps({"key": key, "rows": rows_key, "texts": response.texts}))
            temp.replace(dest)
        print(name, variant, len(rows), "replies ready", flush=True)


def saved(name, variant):
    rows = variant_rows(variant)
    texts = []
    for i in range(0, len(rows), BATCH):
        batch = json.loads((ROOT / name / f"{variant}_{i}.json").read_text())
        if batch["rows"] != digest([row["input"] for row in rows[i:i + BATCH]]):
            raise ValueError(f"Stale batch for {name} {variant} {i}")
        texts.extend(batch["texts"])
    return rows, texts


def summary(rows, texts, contract):
    records = score_set(rows, texts, contract)
    by_cell = {}
    for cell in sorted({row["cell"] for row in rows}):
        picked = [r for r, row in zip(records, rows) if row["cell"] == cell]
        by_cell[cell] = summarize(picked)
    by_cell["all"] = summarize(records)
    return by_cell


def compact(block):
    return {cell: {"attempts": s["attempts"], "valid": s["valid_schema"]["count"],
                   "usable": s["usable"]["count"], "fully_correct": s["fully_correct"]["count"],
                   "contradiction_recall": s["contradiction_recall"],
                   "false_alarms": s["false_alarms"]}
            for cell, s in block.items()}


def score(output=RESULT):
    result = {"purpose": __doc__.split("\n\n")[0],
              "note": "Post-hoc diagnostic on the already-opened Phase 9 sealed test. Not a release test.",
              "rows": len(numbered_rows()), "models": {}}
    for name in MODELS:
        _, contract = model_spec(name)
        rows, texts = replies(name, "v3_sealed")
        keep = [(row, text) for row, text in zip(rows, texts) if row["cell"].startswith("numbered")]
        original = summary([r for r, _ in keep], [t for _, t in keep], contract)
        result["models"][name] = {"original": compact(original)}
        for variant in VARIANTS:
            v_rows, v_texts = saved(name, variant)
            result["models"][name][variant] = compact(summary(v_rows, v_texts, contract))
    output.write_text(json.dumps(result, indent=2) + "\n")
    print("Saved", output)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    run_parser = sub.add_parser("run")
    run_parser.add_argument("name", choices=MODELS)
    sub.add_parser("score")
    args = parser.parse_args()
    run(args.name) if args.command == "run" else score()
