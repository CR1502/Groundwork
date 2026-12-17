"""Build reproducible preference pairs from the synthetic training split."""

import json
from pathlib import Path
from random import Random

from groundwork.baselines.judge import check_reply
from groundwork.schemas import NoteInput, NoteOutput
from groundwork.training.prepare import make_conversation

MISTAKES = ("rewritten", "missing", "misclassified")


def make_pair(row: dict, mistake: str, rng: Random) -> dict:
    messages = make_conversation(row)["messages"]
    chosen = messages[2]["content"]
    note = NoteInput.model_validate(row["input"])
    gold = check_reply(note, chosen)

    # Edit an independent copy of one claim, leaving the training label intact.
    answer = gold.model_dump()
    locations = [
        (field, i)
        for field in ("supported_claims", "unsupported_claims", "contradicted_claims")
        for i in range(len(answer[field]))
    ]
    field, index = rng.choice(locations)
    item = answer[field][index]
    claim = item if field == "supported_claims" else item["claim"]

    if mistake == "rewritten":
        # The training templates use "The patient reports/denies ...".
        rewritten = claim.replace("The patient ", rng.choice(["Patient ", "The individual "]), 1)
        if rewritten == claim:
            raise ValueError("Unexpected training claim template")
        if field == "supported_claims":
            answer[field][index] = rewritten
        else:
            item["claim"] = rewritten
    elif mistake == "missing":
        answer[field].pop(index)
    elif mistake == "misclassified":
        answer[field].pop(index)
        if field == "supported_claims":
            symptom = claim.split(" ", 3)[3].split(" for ")[0].rstrip(".")
            answer["unsupported_claims"].append({
                "claim": claim, "reason": f"The source does not mention {symptom}."
            })
        else:
            answer["supported_claims"].append(claim)
    else:
        raise ValueError(f"Unknown mistake: {mistake}")

    # Keep status consistent even when the last flagged claim disappears.
    flagged = answer["unsupported_claims"] or answer["contradicted_claims"]
    answer["status"] = "requires_review" if flagged else "ok"
    rejected = NoteOutput.model_validate(answer).model_dump_json()
    return {"prompt": messages[:2], "chosen": chosen, "rejected": rejected, "mistake": mistake}


def prepare_preferences(splits: Path) -> None:
    rows = (splits / "train.jsonl").read_text(encoding="utf-8").splitlines()
    if not rows:
        raise ValueError("The training split is empty.")
    rng = Random(42)
    lines = []
    for i, line in enumerate(rows):
        pair = make_pair(json.loads(line), MISTAKES[i % len(MISTAKES)], rng)
        lines.append(json.dumps(pair, ensure_ascii=False))
    (splits / "train_dpo.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    prepare_preferences(Path("data/splits"))
