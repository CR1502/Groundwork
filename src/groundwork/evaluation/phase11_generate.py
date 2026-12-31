"""Generate Phase 11 replies with MLX: one model per fresh process, fixed batches of eight.

    python -m groundwork.evaluation.phase11_generate ids-v4_v4_1200_s42-c400 selection
    python -m groundwork.evaluation.phase11_generate ids-v4_v4_1200_s42 v1_test
    python -m groundwork.evaluation.phase11_generate release v5_sealed --sealed

Model names: `release`; a Phase 8 or 10 run directory name; `ids-v4_v4_1200_s{seed}`, the
top-level adapter that phase11_select copies from the chosen checkpoint; and
`ids-v4_v4_1200_s{seed}-c{step}`, one saved checkpoint. The contract comes from the run's
train_report.json. ids-v4 prompts come from contract_v4, every other contract's from contract,
and both the generation key and each batch's prompt digest cover the prompt, so an ids-v3 and
an ids-v4 prompt can never share batches.

`selection` is a virtual set: the 625 rows phase11_select.selection_rows() returns. Only
v5_sealed is gated: it needs --sealed, a committed and clean pre-registration, data matching
the pinned manifest hash, and a name from sealed_models(), which is empty until selection.json
and the selected adapters check out. Raw replies stay in ignored outputs/. Scoring lives in
groundwork.evaluation.phase11.
"""

import argparse
import json
import re
import subprocess
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from groundwork import contract_v4
from groundwork.contract import COPY_V1, build_messages
from groundwork.evaluation.phase8_generate import BATCH, LIMIT, RELEASE, digest, file_sha256
from groundwork.evaluation.phase10_generate import generation_key

IDS_V4 = contract_v4.IDS_V4
SETS = {
    "v1_test": Path("data/splits/test.jsonl"),
    "v1_ood": Path("data/ood/test.jsonl"),
    "v2_sealed": Path("data/v2/sealed/test.jsonl"),
    "v5_sealed": Path("data/v5/sealed/test.jsonl"),
}
SELECTION_SET = "selection"  # virtual: rows come from phase11_select.selection_rows()
SEALED = {"v5_sealed"}
SEEDS = (42, 43, 44, 45, 46)
ROOT = Path("outputs/phase11/generations")
ADAPTER_ROOTS = (Path("outputs/phase11/adapters"), Path("outputs/phase10/adapters"),
                 Path("outputs/phase8/adapters"))
ADAPTER_FILES = ("adapters.safetensors", "adapter_config.json")
SELECTION_FILE = Path("outputs/phase11/selection.json")
PREREGISTRATION = Path("results/phase11_preregistration.md")
MANIFEST = Path("data/v5/manifest.json")
# Pinned from the pre-registration's "Data fingerprints" table.
MANIFEST_SHA256 = "4ce2e624ef6064a34b82896363941198018f285d8e2a86eceb219775d29061ec"
# The timing probe's 13 rows, as in Phase 10.
PROBE = Path("data/v4/validation.jsonl")
# Opened for v5_sealed with the selected runs, only once selection checks out (sealed_models).
FIXED_SEALED_MODELS = {"release", "copy-v1_v2_400_s42", "ids-v3_v4_1200_s42"}
_CHECKPOINT = re.compile(r"(?P<run>.+)-c(?P<step>[1-9]\d*)")


def run_name(seed):
    return f"ids-v4_v4_1200_s{seed}"


def checkpoint_name(seed, step):
    return f"{run_name(seed)}-c{step}"


def _read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]


def load_rows(name):
    if name == SELECTION_SET:
        # Imported here: phase11_select imports this module in its main().
        from groundwork.evaluation import phase11_select
        return phase11_select.selection_rows()
    return _read_jsonl(SETS[name])


def preregistered(path=None):
    """True when the pre-registration is tracked by Git with no local changes."""
    path = PREREGISTRATION if path is None else path
    if not Path(path).is_file():
        return False
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", str(path)],
                             capture_output=True).returncode == 0
    clean = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", str(path)],
                           capture_output=True).returncode == 0
    return tracked and clean


def sealed_data_matches():
    """True when the pinned manifest hash matches the file and the sealed file matches the manifest."""
    if not MANIFEST.is_file() or not SETS["v5_sealed"].is_file():
        return False
    if file_sha256(MANIFEST) != MANIFEST_SHA256:
        return False
    expected = json.loads(MANIFEST.read_text())["files"].get("sealed/test.jsonl")
    return file_sha256(SETS["v5_sealed"]) == expected


def read_selection(path=None):
    """selection.json, as phase11_select.main writes it, in one fixed shape; None if absent.

    This is the only reader of the file's keys. Returns
    {"rows": int, "candidate_seed": int, "candidate": str,
     "seeds": {seed: {"step", "validation_loss_step", "score": (fully_correct, false_alarms),
                      "adapter_sha256": {file: hex}}},
     "checkpoints": {(seed, step): (fully_correct, false_alarms)}}.
    """
    path = SELECTION_FILE if path is None else path
    if not Path(path).is_file():
        return None
    raw = json.loads(Path(path).read_text())
    seeds = {int(seed): {"step": entry["chosen_step"],
                         "validation_loss_step": entry["validation_loss_step"],
                         "score": (entry["fully_correct"], entry["false_alarms"]),
                         "adapter_sha256": dict(entry["adapter_sha256"])}
             for seed, entry in raw["seeds"].items()}
    checkpoints = {}
    for key, value in raw["checkpoints"].items():
        seed, step = key.split("-c")
        checkpoints[int(seed), int(step)] = (value["fully_correct"], value["false_alarms"])
    return {"rows": raw["rows"], "candidate_seed": raw["candidate_seed"],
            "candidate": raw["candidate"], "seeds": seeds, "checkpoints": checkpoints}


def _hash_or_none(path):
    return file_sha256(path) if Path(path).is_file() else None


def sealed_models():
    """The names the pre-registration runs on v5_sealed, or an empty set.

    The gate is all or nothing, and stays shut until selection.json exists and, for every seed:
    - the run's train_report.json gives the same validation-loss step as selection.json;
    - both top-level adapter files match the hashes selection.json records;
    - and both equal the files of the checkpoint selection.json says was chosen.
    Then it opens for the release, the false-alarm comparator, the Phase 10 candidate, the five
    selected runs, and each seed's validation-loss checkpoint when it differs from the chosen
    step. Any missing or differing file or step closes it to every name.
    """
    saved = read_selection()
    if saved is None:
        return set()
    names = set(FIXED_SEALED_MODELS)
    for seed in SEEDS:
        entry = saved["seeds"].get(seed)
        if entry is None:
            return set()
        directory = ADAPTER_ROOTS[0] / run_name(seed)
        report = directory / "train_report.json"
        if (not report.is_file() or json.loads(report.read_text()).get("validation_loss_step")
                != entry["validation_loss_step"]):
            return set()
        for file in ADAPTER_FILES:
            top = _hash_or_none(directory / file)
            chosen = _hash_or_none(directory / "checkpoints" / str(entry["step"]) / file)
            if top is None or top != entry["adapter_sha256"].get(file) or chosen != top:
                return set()
        names.add(run_name(seed))
        if entry["validation_loss_step"] != entry["step"]:
            names.add(checkpoint_name(seed, entry["validation_loss_step"]))
    return names


def messages(contract, source, note):
    """The prompt: contract_v4 for ids-v4, the shared contract module for everything else."""
    if contract == IDS_V4:
        return contract_v4.build_messages(source, note)
    return build_messages(contract, source, note)


def prompt_digest(contract, rows):
    """Digest of the exact messages the model sees for these rows (covers the ids-v4 prompt)."""
    return digest([messages(contract, r["input"]["source"], r["input"]["generated_note"])
                   for r in rows])


def model_spec(name):
    """Return (adapter directory, contract) for the release, a Phase 8, 10 or 11 run, or a
    Phase 11 checkpoint `run-c{step}`. The contract comes from the run's train_report.json."""
    if name == "release":
        return RELEASE, COPY_V1
    match = _CHECKPOINT.fullmatch(name)
    run = match["run"] if match else name
    for root in ADAPTER_ROOTS:
        report = root / run / "train_report.json"
        if report.is_file():
            contract = json.loads(report.read_text())["contract"]
            if not match:
                return root / run, contract
            directory = root / run / "checkpoints" / match["step"]
            if not directory.is_dir():
                raise FileNotFoundError(f"No checkpoint {match['step']} for {run}")
            return directory, contract
    raise FileNotFoundError(f"No train_report.json for {run} under {[str(r) for r in ADAPTER_ROOTS]}")


def run(name, sets, sealed=False):
    if SEALED & set(sets) and not (sealed and preregistered()):
        raise PermissionError("The sealed test needs --sealed and a committed pre-registration.")
    if SEALED & set(sets) and not sealed_data_matches():
        raise PermissionError("The v5 data does not match the pinned manifest hash.")
    if SEALED & set(sets) and name not in sealed_models():
        raise PermissionError(f"{name} is not pre-registered for the sealed test.")
    adapter, contract = model_spec(name)  # before any MLX import, so a wrong name fails fast
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from mlx_lm import generate, load
    from mlx_lm.generate import batch_generate
    from mlx_lm.sample_utils import make_sampler

    from groundwork.training.finetune import MODELS, qwen_tokens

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
        tokens = qwen_tokens(tokenizer, messages(contract, source, note), add_generation_prompt=True)
        if len(tokens) > LIMIT:
            raise ValueError(f"Prompt over {LIMIT} tokens: {row.get('case_id') or row['patient_id']}")
        return tokens

    directory = ROOT / name
    directory.mkdir(parents=True, exist_ok=True)
    key = generation_key(name, contract, identity)
    timing = directory / "timing.json"
    if timing.exists() and json.loads(timing.read_text())["key"] != key:
        raise ValueError("Model files or prompt changed. Use a fresh output directory.")
    if not timing.exists():
        probe = _read_jsonl(PROBE if PROBE.exists() else SETS["v1_test"])[:13]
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
            temp.write_text(json.dumps({"key": key, "rows": rows_key, "prompt": prompts_key,
                                        "texts": response.texts, "seconds": elapsed,
                                        "peak": mx.get_peak_memory()}))
            temp.replace(dest)
        print(name, set_name, len(rows), "replies ready", flush=True)


def replies(name, set_name):
    """Load saved replies for one model and set, checking every batch against the rows and prompt."""
    directory = ROOT / name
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
    parser.add_argument("name", help="release, a run directory name, or run-c{step}")
    parser.add_argument("sets", nargs="+", choices=[*SETS, SELECTION_SET])
    parser.add_argument("--sealed", action="store_true")
    args = parser.parse_args()
    run(args.name, args.sets, args.sealed)
