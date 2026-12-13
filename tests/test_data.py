"""Check synthetic labels, patient separation and reproducibility."""

import json
from collections import defaultdict

from groundwork.data.generate import COMMON, HELD_OUT
from groundwork.data.split import build_dataset
from groundwork.schemas import NoteInput, NoteOutput


def test_patient_splits_and_labels(tmp_path):
    build_dataset(tmp_path)
    sizes = {
        "splits/train.jsonl": 800,
        "splits/validation.jsonl": 100,
        "splits/test.jsonl": 100,
        "ood/test.jsonl": 100,
    }
    seen_ids = set()
    seen_sources = set()
    for filename, size in sizes.items():
        variants = defaultdict(set)
        sources = {}
        ood = filename == "ood/test.jsonl"
        lines = (tmp_path / filename).read_text().splitlines()
        assert len(lines) == size * 4

        for line in lines:
            example = json.loads(line)
            patient = example["patient_id"]
            note = NoteInput.model_validate(example["input"])
            labels = NoteOutput.model_validate(example["output"])
            assert patient not in seen_ids
            assert note.source not in seen_sources
            assert sources.setdefault(patient, note.source) == note.source
            excluded = COMMON if ood else HELD_OUT
            assert all(word not in note.source + note.generated_note for word in excluded)

            variants[patient].add((len(labels.unsupported_claims), len(labels.contradicted_claims)))
            check_claims(note, labels, ood)

        assert len(variants) == len(set(sources.values())) == size
        for combinations in variants.values():
            assert combinations == {(0, 0), (1, 0), (0, 1), (1, 1)}
        seen_ids.update(variants)
        seen_sources.update(sources.values())


def check_claims(note, labels, ood):
    # Read the evidence from the source, independently of the generator's labels.
    if ood:
        _, symptom, duration, second, finding = note.source.rstrip(".").split(". ")
        symptom = symptom.removeprefix("Presenting concern: ")
        duration = duration.removeprefix("Duration: ")
        supported = [f"Presenting concern: {symptom} for {duration}.", second + ".", finding + "."]
        state, symptom = finding.split(": ")
        reverse = "Present" if state == "Absent" else "Absent"
        opposite = f"{reverse}: {symptom}."
        prefix = "Also present: "
    else:
        first, rest = note.source.rstrip(".").split(". They also report ")
        second, finding = rest.split(". They ")
        verb, symptom = finding.split(" ", 1)
        correct = "denies" if verb == "deny" else "reports"
        reverse = "reports" if verb == "deny" else "denies"
        supported = [
            "The patient reports " + first.split(" reports ")[1] + ".",
            f"The patient reports {second}.",
            f"The patient {correct} {symptom}.",
        ]
        opposite = f"The patient {reverse} {symptom}."
        prefix = "The patient reports "

    claims = list(labels.supported_claims)
    for error in labels.unsupported_claims:
        symptom = error.claim.removeprefix(prefix).rstrip(".")
        assert symptom in (HELD_OUT if ood else COMMON)
        assert symptom not in note.source
        claims.append(error.claim)
        supported.pop(1)
    for conflict in labels.contradicted_claims:
        assert conflict.claim == opposite
        assert conflict.source_says == supported.pop()
        claims.append(conflict.claim)
    assert labels.supported_claims == supported
    assert sorted(claims) == sorted(s + "." for s in note.generated_note[:-1].split(". "))


def test_reproducible_files(tmp_path):
    build_dataset(tmp_path)
    files = {path: path.read_bytes() for path in tmp_path.rglob("*.jsonl")}
    build_dataset(tmp_path)
    for path, contents in files.items():
        assert path.read_bytes() == contents
