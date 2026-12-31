"""Generate Phase 10 replies with MLX: one model per fresh process, fixed batches of eight.

    python -m groundwork.evaluation.phase10_generate ids-v3_v4_1200_s42 v4_validation v3_dev
    python -m groundwork.evaluation.phase10_generate release v4_sealed --sealed
    python -m groundwork.evaluation.phase10_generate ids-v2_v3_400_s42@ids-v3 v4_sealed --sealed

Only v4_sealed is gated: it needs --sealed and a committed, clean pre-registration. v2_sealed and
v3_sealed were opened in earlier phases; they need no gate and are only ever read.
A name of the form `adapter@contract` runs that adapter with another contract's prompt. Its
replies are saved under `adapter_as_contract` (see directory_name), never under the plain name,
and the generation key includes the contract, so a prompt change cannot reuse old batches.
Raw replies stay in ignored outputs/. Scoring lives in groundwork.evaluation.phase10.
"""

import argparse
import json
import subprocess
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from groundwork.contract import COPY_V1, IDS_V2, IDS_V3, build_messages
from groundwork.evaluation.phase8_generate import BATCH, LIMIT, RELEASE, digest, file_sha256

SETS = {
    "v1_test": Path("data/splits/test.jsonl"),
    "v1_ood": Path("data/ood/test.jsonl"),
    "v4_validation": Path("data/v4/validation.jsonl"),
    "v3_dev": Path("data/v3/dev_unfamiliar.jsonl"),
    "v3_dev_style": Path("data/v3/dev_style.jsonl"),
    "v3_sealed": Path("data/v3/sealed/test.jsonl"),
    "v2_sealed": Path("data/v2/sealed/test.jsonl"),
    "v4_sealed": Path("data/v4/sealed/test.jsonl"),
}
SEALED = {"v4_sealed"}
# The nine models the pre-registration runs on v4_sealed; no other name may open it.
SEALED_MODELS = {"release", "copy-v1_v2_400_s42", "ids-v2_v3_400_s42", "ids-v2_v3_400_s42@ids-v3",
                 *(f"ids-v3_v4_1200_s{s}" for s in (42, 43, 44, 45, 46))}
ROOT = Path("outputs/phase10/generations")
ADAPTER_ROOTS = (Path("outputs/phase10/adapters"), Path("outputs/phase9/adapters"),
                 Path("outputs/phase8/adapters"))
PREREGISTRATION = Path("results/phase10_preregistration.md")
MANIFEST = Path("data/v4/manifest.json")
# Pinned from the pre-registration's "Data fingerprints" table.
MANIFEST_SHA256 = "2567a8c44fd36425cb2b4c957ff79bee4f03e8e594061e1bd8cb7327be0e940d"


def load_rows(name):
    return [json.loads(line) for line in SETS[name].read_text(encoding="utf-8").splitlines()]


def preregistered():
    """True when the Phase 10 pre-registration is tracked by Git with no local changes."""
    if not PREREGISTRATION.is_file():
        return False
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", str(PREREGISTRATION)],
                             capture_output=True).returncode == 0
    clean = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", str(PREREGISTRATION)],
                           capture_output=True).returncode == 0
    return tracked and clean


def sealed_data_matches():
    """True when the pinned manifest hash matches the file and the sealed file matches the manifest."""
    if not MANIFEST.is_file() or not SETS["v4_sealed"].is_file():
        return False
    if file_sha256(MANIFEST) != MANIFEST_SHA256:
        return False
    expected = json.loads(MANIFEST.read_text())["files"].get("sealed/test.jsonl")
    return file_sha256(SETS["v4_sealed"]) == expected


def generation_key(name, contract, identity):
    """Run key: includes the full name and the contract, so a prompt change never reuses batches."""
    return digest({"name": name, "contract": contract, "files": identity,
                   "batch": BATCH, "limit": LIMIT})


def prompt_digest(contract, rows):
    """Digest of the exact messages the model sees for these rows (covers normalize_source)."""
    return digest([build_messages(contract, r["input"]["source"], r["input"]["generated_note"])
                   for r in rows])


def directory_name(name):
    """Filesystem-safe reply directory: `adapter@contract` is saved as `adapter_as_contract`."""
    return name.replace("@", "_as_")


def model_spec(name):
    """Return (adapter directory, contract) for the release or a Phase 8, 9 or 10 run.

    `adapter@contract` keeps the adapter and swaps the prompt contract.
    """
    if name == "release":
        return RELEASE, COPY_V1
    base, _, override = name.partition("@")
    if override and override not in (COPY_V1, IDS_V2, IDS_V3):
        raise ValueError(f"Unknown contract in {name}")
    for root in ADAPTER_ROOTS:
        report = root / base / "train_report.json"
        if report.is_file():
            return root / base, override or json.loads(report.read_text())["contract"]
    raise FileNotFoundError(f"No train_report.json for {base} under {[str(r) for r in ADAPTER_ROOTS]}")


def run(name, sets, sealed=False):
    if SEALED & set(sets) and not (sealed and preregistered()):
        raise PermissionError("The sealed test needs --sealed and a committed pre-registration.")
    if SEALED & set(sets) and not sealed_data_matches():
        raise PermissionError("The v4 data does not match the pinned manifest hash.")
    if SEALED & set(sets) and name not in SEALED_MODELS:
        raise PermissionError(f"{name} is not pre-registered for the sealed test.")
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

    directory = ROOT / directory_name(name)
    directory.mkdir(parents=True, exist_ok=True)
    key = generation_key(name, contract, identity)
    timing = directory / "timing.json"
    if timing.exists() and json.loads(timing.read_text())["key"] != key:
        raise ValueError("Model files or prompt changed. Use a fresh output directory.")
    if not timing.exists():
        probe = load_rows("v4_validation" if SETS["v4_validation"].exists() else "v1_test")[:13]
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
            prompts_key = prompt_digest(contract, group)
            if dest.exists():
                old = json.loads(dest.read_text())
                if old["key"] != key or old["rows"] != rows_key or old.get("prompt") != prompts_key:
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
            temp.write_text(json.dumps({"key": key, "rows": rows_key, "prompt": prompts_key, "texts": response.texts,
                                        "seconds": elapsed, "peak": mx.get_peak_memory()}))
            temp.replace(dest)
        print(name, set_name, len(rows), "replies ready", flush=True)


def replies(name, set_name):
    """Load saved replies for one model and set, checking every batch key against the rows."""
    directory = ROOT / directory_name(name)
    key = json.loads((directory / "timing.json").read_text())["key"]
    contract = model_spec(name)[1]
    rows = load_rows(set_name)
    texts = []
    for i in range(0, len(rows), BATCH):
        saved = json.loads((directory / f"{set_name}_{i}.json").read_text())
        group = rows[i:i + BATCH]
        if (saved["key"] != key or saved["rows"] != digest([r["input"] for r in group])
                or saved.get("prompt") != prompt_digest(contract, group)):
            raise ValueError(f"Stale batch for {name} {set_name} {i}")
        texts.extend(saved["texts"])
    return rows, texts


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", help="release, a run directory name, or adapter@contract")
    parser.add_argument("sets", nargs="+", choices=SETS)
    parser.add_argument("--sealed", action="store_true")
    args = parser.parse_args()
    run(args.name, args.sets, args.sealed)
