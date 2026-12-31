"""Convert one split at a time into supervised fine-tuning conversations."""

import json
from pathlib import Path

from groundwork.contract import COPY_INSTRUCTIONS as INSTRUCTIONS
from groundwork.contract import COPY_V1, IDS_V2, IDS_V3, build_messages, ids_answer, labels_from_copy_output
from groundwork.contract_v4 import IDS_V4, sids_answer
from groundwork.contract_v4 import build_messages as build_messages_v4
from groundwork.schemas import NoteInput, NoteOutput


def make_conversation(row: dict, contract: str = COPY_V1) -> dict:
    """Build one training conversation. The prompt comes from the shared contract module."""
    note = NoteInput.model_validate(row["input"])
    if contract == IDS_V4:
        messages = build_messages_v4(note.source, note.generated_note)
        labels = row.get("labels") or labels_from_copy_output(note.generated_note, row["output"])
        return {"messages": [*messages, {"role": "assistant", "content": sids_answer(labels)}]}
    messages = build_messages(contract, note.source, note.generated_note)
    if contract in (IDS_V2, IDS_V3):
        labels = row.get("labels") or labels_from_copy_output(note.generated_note, row["output"])
        answer = ids_answer(labels)
    else:
        answer = NoteOutput.model_validate(row["output"]).model_dump_json()
    return {"messages": [*messages, {"role": "assistant", "content": answer}]}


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
