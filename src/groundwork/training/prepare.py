"""Convert one split at a time into supervised fine-tuning conversations."""

import json
from pathlib import Path

from groundwork.schemas import NoteInput, NoteOutput

INSTRUCTIONS = """Check each sentence of the generated note against the source only.
Copy each note sentence exactly once, including punctuation, into one category.
Use supported_claims for sentences the source confirms.
Use unsupported_claims for sentences the source neither confirms nor contradicts.
Include the claim and a reason explaining what evidence is missing.
Use contradicted_claims when the source says the opposite.
Include the claim and state the conflicting fact in source_says.
Pay attention to negation. Do not flag omissions or add claims from the source.
Set status to requires_review if any claim is unsupported or contradicted, otherwise ok.
Set confidence to low, medium or high. Return only JSON, with empty lists for unused categories."""


def make_conversation(row: dict) -> dict:
    note = NoteInput.model_validate(row["input"])
    answer = NoteOutput.model_validate(row["output"])
    user_text = f"Source: {note.source}\nGenerated note: {note.generated_note}"

    return {
        "messages": [
            {"role": "system", "content": INSTRUCTIONS},
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": answer.model_dump_json()},
        ]
    }


def convert_split(source: Path, destination: Path) -> None:
    # Validate every row before replacing the previous training file.
    lines = []
    with source.open(encoding="utf-8") as file:
        for line in file:
            conversation = make_conversation(json.loads(line))
            lines.append(json.dumps(conversation, ensure_ascii=False))
    if not lines:
        raise ValueError("The split is empty.")
    destination.write_text("\n".join(lines) + "\n", encoding="utf-8")


def prepare_training_data(splits: Path) -> None:
    convert_split(splits / "train.jsonl", splits / "train_sft.jsonl")


def prepare_validation_data(splits: Path) -> None:
    convert_split(splits / "validation.jsonl", splits / "validation_sft.jsonl")


if __name__ == "__main__":
    prepare_training_data(Path("data/splits"))
    prepare_validation_data(Path("data/splits"))
