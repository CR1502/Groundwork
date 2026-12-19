"""Benchmark the local Qwen3 adapter on both held-out synthetic splits."""

import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import mean, median

from groundwork.baselines import judge
from groundwork.evaluation.compare import score_replies
from groundwork.evaluation.qwen_baseline import predict_rows
from groundwork.evaluation.qwen_comparison import ADAPTER, categories, category_scores, read_records
from groundwork.local_model import chat_request
from groundwork.schemas import NoteInput
from groundwork.training.prepare import INSTRUCTIONS

SPLITS = {"standard": Path("data/splits/test.jsonl"), "ood": Path("data/ood/test.jsonl")}
CACHE = Path("outputs/qwen3_200_test")


def load_rows(path):
    rows = read_records(path)
    for row in rows:
        judge.check_reply(NoteInput.model_validate(row["input"]), json.dumps(row["output"]))
    return rows


def cache_path(row, directory):
    # Each patient has four notes. Use the full input to distinguish them.
    text = json.dumps(row["input"], sort_keys=True)
    return directory / (hashlib.sha256(text.encode()).hexdigest() + ".json")


def generate_missing(rows, directory):
    directory.mkdir(parents=True, exist_ok=True)
    paths = [cache_path(row, directory) for row in rows]
    if len(set(paths)) != len(rows):
        raise ValueError("Duplicate note inputs")
    pending = [row for row, path in zip(rows, paths) if not path.exists()]
    if not pending:
        return
    predictions = predict_rows(pending, ADAPTER)
    for index, (row, record) in enumerate(zip(pending, predictions, strict=True), 1):
        if record["patient_id"] != row["patient_id"]:
            raise ValueError("Unexpected patient in prediction")
        path = cache_path(row, directory)
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(record))
        temp.replace(path)
        if index % 10 == 0 or index == len(pending):
            print(directory.name, index, "of", len(pending), "new replies saved", flush=True)


def experiment_directory():
    digest = hashlib.sha256(INSTRUCTIONS.encode())
    for filename in ["adapter_config.json", "adapters.safetensors"]:
        digest.update((ADAPTER / filename).read_bytes())
    return CACHE / digest.hexdigest()


def load_cached(rows, directory, model):
    records = []
    for row in rows:
        if model == "lora":
            record = json.loads(cache_path(row, directory).read_text())
            if record["patient_id"] != row["patient_id"] or record["version"] != "lora":
                raise ValueError("Unexpected adapter prediction")
        else:
            note = NoteInput.model_validate(row["input"])
            payload = chat_request(judge.MODELS[model], judge.make_prompt(note))
            path = judge.cache_path(payload, Path("outputs") / model)
            record = json.loads(path.read_text())
        records.append(record)
    return records


def quality(rows, records):
    # Records are loaded in input order by exact cache key, including all variants.
    inputs = [dict(row, note_id=i) for i, row in enumerate(rows)]
    replies = [dict(record, note_id=i) for i, record in enumerate(records)]
    scores, pairs = score_replies(inputs, replies, key="note_id")
    correct = {
        i for i, (gold, predicted) in pairs.items()
        if gold.status == predicted.status and categories(gold) == categories(predicted)
    }
    return {
        **scores,
        "categories_on_scorable_notes": category_scores(pairs.values()),
        "fully_correct_notes": len(correct),
        "end_to_end_accuracy": len(correct) / len(rows),
    }, correct


def summarize(rows, records):
    scores, _ = quality(rows, records)
    times = [record["seconds"] for record in records]
    return {
        **scores,
        "mean_seconds": mean(times),
        "median_seconds": median(times),
        "mlx_peak_bytes": max((r.get("mlx_peak_bytes", 0) for r in records)) or None,
    }


def baseline(rows, name, split):
    previous = json.loads(Path(f"results/{name}_test.json").read_text())[split]
    scores = summarize(rows, load_cached(rows, None, name))
    binary = scores["metrics_on_scorable_notes"]
    if (scores["scorable"] != previous["scorable_notes"]
            or scores["valid_schema"] != previous["schema_valid_notes"]
            or any(binary[k] != previous["metrics_on_scorable_notes"][k]
                   for k in ("tp", "fp", "fn", "tn"))):
        raise ValueError(f"Cached replies disagree with {name} on {split}")
    scores["ollama_size_bytes_after_split"] = previous.get("ollama_size_bytes_after_split")
    return scores


def f1_gap(splits):
    standard, ood = [(splits[key]["metrics_on_scorable_notes"] or {}).get("f1")
                     for key in ("standard", "ood")]
    if standard is not None and ood is not None:
        return 100 * (standard - ood)
    return None


def run():
    directory = experiment_directory()
    datasets = {name: load_rows(path) for name, path in SPLITS.items()}
    seen = set()
    for name, rows in datasets.items():
        patients = Counter(row["patient_id"] for row in rows)
        if len(patients) != 100 or set(patients.values()) != {4} or seen.intersection(patients):
            raise ValueError(f"Unexpected patient split: {name}")
        seen.update(patients)

    report = {
        "experiment": directory.name,
        "adapter": "Qwen3-1.7B BF16 MLX, 200 LoRA steps, temperature 0, 512 token limit, thinking disabled",
        "scoring": (
            "Binary and category metrics use only schema-valid model replies copying every "
            "claim exactly once. End-to-end requires all categories and status correct over "
            "all notes. Explanations and confidence quality are ungraded. The overlap rule "
            "only produces binary flags."
        ),
        "comparison": (
            "Scorable subsets differ. Ollama used different prompts, quantization and "
            "constrained decoding. MLX peak allocation is cumulative within a process. "
            "Ollama resident size is a different measurement. Null means undefined or unavailable."
        ),
        "models": {},
    }
    for name, model in judge.MODELS.items():
        report["models"][model] = {key: baseline(rows, name, key) for key, rows in datasets.items()}

    tuned = {}
    for key, rows in datasets.items():
        generate_missing(rows, directory / key)
        tuned[key] = summarize(rows, load_cached(rows, directory / key, "lora"))
    report["models"]["qwen3_200_mlx"] = tuned

    overlap = json.loads(Path("results/overlap.json").read_text())
    report["models"]["overlap"] = {
        key: {"metrics_on_scorable_notes": overlap[source], "end_to_end_accuracy": None,
              "notes": len(datasets[key]), "scorable": len(datasets[key]), "reliability": 1.0}
        for key, source in [("standard", "test"), ("ood", "ood")]
    }
    for splits in report["models"].values():
        splits["standard_minus_ood_f1_points"] = f1_gap(splits)
    Path("results/benchmark.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    run()
