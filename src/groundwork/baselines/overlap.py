"""Flag low word overlap and evaluate it on the synthetic note splits."""

import json
import re
from pathlib import Path

from groundwork.evaluation.metrics import classification_metrics
from groundwork.schemas import NoteInput, NoteOutput


def overlap(source: str, claim: str) -> float:
    """Return the fraction of unique claim words found in the source."""
    source_words = set(re.findall(r"\w+", source.lower()))
    claim_words = set(re.findall(r"\w+", claim.lower()))
    if not claim_words:
        raise ValueError("A claim must contain at least one word.")
    return len(source_words & claim_words) / len(claim_words)


def score_file(path: Path) -> list[tuple[float, bool]]:
    """Pair each overlap score with the hand-coded error label."""
    scores = []
    with path.open(encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            note = NoteInput.model_validate(row["input"])
            labels = NoteOutput.model_validate(row["output"])
            errors = [item.claim for item in labels.unsupported_claims]
            errors.extend(item.claim for item in labels.contradicted_claims)

            # The synthetic generator writes one complete sentence per claim.
            claims = re.split(r"(?<=\.)\s+", note.generated_note)
            if sorted(claims) != sorted(labels.supported_claims + errors):
                raise ValueError("The note sentences and labeled claims do not match.")
            for claim in claims:
                scores.append((overlap(note.source, claim), claim in errors))
    if not scores:
        raise ValueError("No claims to evaluate.")
    return scores


def evaluate(scores: list[tuple[float, bool]], threshold: float) -> dict:
    tp = fp = fn = tn = 0
    for score, is_error in scores:
        flagged = score < threshold
        if flagged and is_error:
            tp += 1
        elif flagged:
            fp += 1
        elif is_error:
            fn += 1
        else:
            tn += 1
    return classification_metrics(tp, fp, fn, tn)


def choose_threshold(validation: list[tuple[float, bool]]) -> float:
    """Try steps of 0.05. Keep the lowest threshold when F1 ties."""
    best_f1 = -1
    best_threshold = 0.0
    for step in range(21):
        threshold = step / 20
        f1 = evaluate(validation, threshold)["f1"]
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold
    return best_threshold


if __name__ == "__main__":
    validation = score_file(Path("data/splits/validation.jsonl"))
    threshold = choose_threshold(validation)
    results = {
        "threshold": threshold,
        "validation": evaluate(validation, threshold),
        "test": evaluate(score_file(Path("data/splits/test.jsonl")), threshold),
        "ood": evaluate(score_file(Path("data/ood/test.jsonl")), threshold),
    }
    print(json.dumps(results, indent=2))
