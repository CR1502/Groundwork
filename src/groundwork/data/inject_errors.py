"""Make four notes per history and label each claim as we write it."""

from random import Random

from groundwork.schemas import NoteInput, NoteOutput


def make_examples(patient: dict, rng: Random):
    symptom = patient["symptom"]
    duration = patient["duration"]
    second = patient["second"]
    third = patient["third"]
    unmentioned = patient["unmentioned"]

    if patient["ood"]:
        present = f"Presenting concern: {symptom} for {duration}."
        additional = f"Also present: {second}."
        negative = f"Absent: {third}."
        invented = f"Also present: {unmentioned}."
        positive = f"Present: {third}."
    else:
        present = f"The patient reports {symptom} for {duration}."
        additional = f"The patient reports {second}."
        negative = f"The patient denies {third}."
        invented = f"The patient reports {unmentioned}."
        positive = f"The patient reports {third}."

    if patient["is_denied"]:
        original, reversed_claim = negative, positive
    else:
        original, reversed_claim = positive, negative

    variants = [(False, False), (True, False), (False, True), (True, True)]
    for invent_symptom, reverse_finding in variants:
        supported = [present]
        unsupported = []
        contradicted = []
        claims = [present]

        # Replace the second symptom so every note has the same number of claims.
        if invent_symptom:
            claims.append(invented)
            unsupported.append({
                "claim": invented,
                "reason": f"The source does not mention {unmentioned}.",
            })
        else:
            claims.append(additional)
            supported.append(additional)

        if reverse_finding:
            claims.append(reversed_claim)
            contradicted.append({"claim": reversed_claim, "source_says": original})
        else:
            claims.append(original)
            supported.append(original)

        rng.shuffle(claims)
        note = NoteInput(source=patient["source"], generated_note=" ".join(claims))
        labels = NoteOutput(
            status="requires_review" if unsupported or contradicted else "ok",
            supported_claims=supported,
            unsupported_claims=unsupported,
            contradicted_claims=contradicted,
            confidence="high",
        )
        yield {
            "patient_id": patient["patient_id"],
            "input": note.model_dump(),
            "output": labels.model_dump(),
        }
