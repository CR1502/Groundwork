"""Split patients before generating notes and write one JSON object per line."""

import json
from pathlib import Path
from random import Random

from groundwork.data.generate import generate_patients
from groundwork.data.inject_errors import make_examples


def build_dataset(data_dir: Path, seed: int = 42):
    rng = Random(seed)
    patients = list(generate_patients(1000, rng))
    splits = {
        "splits/train.jsonl": patients[:800],
        "splits/validation.jsonl": patients[800:900],
        "splits/test.jsonl": patients[900:],
        "ood/test.jsonl": list(generate_patients(100, rng, ood=True)),
    }

    for filename, group in splits.items():
        path = data_dir / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as file:
            for patient in group:
                for example in make_examples(patient, rng):
                    file.write(json.dumps(example, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    build_dataset(Path("data"))
