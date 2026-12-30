"""Generate Phase 9 replies with MLX: one model per fresh process, fixed batches of eight.

    python -m groundwork.evaluation.phase9_generate ids-v2_v3_400_s42 v3_validation v3_dev
    python -m groundwork.evaluation.phase9_generate release v3_sealed --sealed

The sealed sets run only with --sealed, and only after the pre-registration is committed.
Raw replies stay in ignored outputs/. Scoring lives in groundwork.evaluation.phase9.
"""

import argparse
import json
import subprocess
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from groundwork.contract import COPY_V1, build_messages
from groundwork.evaluation.phase8_generate import BATCH, LIMIT, RELEASE, digest, file_sha256

SETS = {
    "v1_test": Path("data/splits/test.jsonl"),
    "v1_ood": Path("data/ood/test.jsonl"),
    "v3_validation": Path("data/v3/validation.jsonl"),
    "v3_dev": Path("data/v3/dev_unfamiliar.jsonl"),
    "v3_dev_style": Path("data/v3/dev_style.jsonl"),
    "v2_sealed": Path("data/v2/sealed/test.jsonl"),
    "v3_sealed": Path("data/v3/sealed/test.jsonl"),
}
SEALED = {"v2_sealed", "v3_sealed"}
ROOT = Path("outputs/phase9/generations")
ADAPTER_ROOTS = (Path("outputs/phase9/adapters"), Path("outputs/phase8/adapters"))
PREREGISTRATION = Path("results/phase9_preregistration.md")


def load_rows(name):
    return [json.loads(line) for line in SETS[name].read_text(encoding="utf-8").splitlines()]


def model_spec(name):
    """Return (adapter directory, contract) for the release or a Phase 8 or Phase 9 run."""
    if name == "release":
        return RELEASE, COPY_V1
    for root in ADAPTER_ROOTS:
        report = root / name / "train_report.json"
        if report.is_file():
            return root / name, json.loads(report.read_text())["contract"]
    raise FileNotFoundError(f"No train_report.json for {name} under {[str(r) for r in ADAPTER_ROOTS]}")


def preregistered():
    """True when the pre-registration file is tracked by Git with no local changes."""
    if not PREREGISTRATION.is_file():
        return False
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", str(PREREGISTRATION)],
                             capture_output=True).returncode == 0
    clean = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", str(PREREGISTRATION)],
                           capture_output=True).returncode == 0
    return tracked and clean


def run(name, sets, sealed=False):
    if SEALED & set(sets) and not (sealed and preregistered()):
        raise PermissionError("The sealed tests need --sealed and a committed pre-registration.")
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from mlx_lm import generate, load
    from mlx_lm.generate import batch_generate
    from mlx_lm.sample_utils import make_sampler

    from groundwork.training.finetune import MODELS, qwen_tokens

    adapter, contract = model_spec(name)
    base = MODELS["qwen3"]
    files = sorted(base.glob("*.json")) + sorted(base.glob("*.safetensors"))
    files += [adapter / "adapter_config.json", adapter / "adapters.safetensors"]
    identity = {str(path): file_sha256(path) for path in files}
    model, tokenizer = load(str(base), adapter_path=str(adapter))
    model.eval()
    mx.eval(model.parameters())
    parameter_bytes = sum(v.nbytes for _, v in tree_flatten(model.parameters()))
    sampler = make_sampler(temp=0.0)

    def prompt(row):
        source, note = row["input"]["source"], row["input"]["generated_note"]
        tokens = qwen_tokens(tokenizer, build_messages(contract, source, note),
                             add_generation_prompt=True)
        if len(tokens) > LIMIT:
            raise ValueError(f"Prompt over {LIMIT} tokens: {row.get('case_id') or row['patient_id']}")
        return tokens

    directory = ROOT / name
    directory.mkdir(parents=True, exist_ok=True)
    key = digest({"name": name, "contract": contract, "files": identity,
                  "batch": BATCH, "limit": LIMIT})
    timing = directory / "timing.json"
    if timing.exists() and json.loads(timing.read_text())["key"] != key:
        raise ValueError("Model files changed. Use a fresh output directory.")
    if not timing.exists():
        probe = load_rows("v3_validation" if SETS["v3_validation"].exists() else "v1_test")[:13]
        mx.clear_cache()
        mx.reset_peak_memory()
        times = []
        for row in probe:
            start = perf_counter()
            generate(model, tokenizer, prompt=prompt(row), max_tokens=LIMIT, sampler=sampler)
            times.append(perf_counter() - start)
        timing.write_text(json.dumps({
            "key": key, "name": name, "contract": contract, "files": identity,
            "parameter_bytes": parameter_bytes, "serial_seconds": times[1:],
            "mean_seconds": mean(times[1:]), "median_seconds": median(times[1:]),
            "serial_peak_bytes": mx.get_peak_memory(),
        }, indent=2) + "\n")
    for set_name in sets:
        rows = load_rows(set_name)
        for i in range(0, len(rows), BATCH):
            group = rows[i:i + BATCH]
            dest = directory / f"{set_name}_{i}.json"
            rows_key = digest([row["input"] for row in group])
            if dest.exists():
                old = json.loads(dest.read_text())
                if old["key"] != key or old["rows"] != rows_key:
                    raise ValueError(f"Stale batch {dest}")
                continue
            prompts = [prompt(row) for row in group]
            mx.reset_peak_memory()
            start = perf_counter()
            response = batch_generate(model, tokenizer, prompts, max_tokens=LIMIT, sampler=sampler)
            elapsed = perf_counter() - start
            if len(response.texts) != len(group):
                raise ValueError("Incomplete batch")
            temp = dest.with_suffix(".tmp")
            temp.write_text(json.dumps({"key": key, "rows": rows_key, "texts": response.texts,
                                        "seconds": elapsed, "peak": mx.get_peak_memory()}))
            temp.replace(dest)
        print(name, set_name, len(rows), "replies ready", flush=True)


def replies(name, set_name):
    """Load saved replies for one model and set, checking every batch key against the rows."""
    directory = ROOT / name
    key = json.loads((directory / "timing.json").read_text())["key"]
    rows = load_rows(set_name)
    texts = []
    for i in range(0, len(rows), BATCH):
        saved = json.loads((directory / f"{set_name}_{i}.json").read_text())
        if saved["key"] != key or saved["rows"] != digest([r["input"] for r in rows[i:i + BATCH]]):
            raise ValueError(f"Stale batch for {name} {set_name} {i}")
        texts.extend(saved["texts"])
    return rows, texts


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", help="release or a directory name under an adapter root")
    parser.add_argument("sets", nargs="+", choices=SETS)
    parser.add_argument("--sealed", action="store_true")
    args = parser.parse_args()
    run(args.name, args.sets, args.sealed)
