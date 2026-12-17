"""Compare the original SmolLM2 and a LoRA adapter on validation notes."""

import argparse
import json
from collections import Counter
from pathlib import Path

from pydantic import ValidationError

from groundwork.baselines.judge import check_reply, flagged
from groundwork.evaluation.metrics import classification_metrics
from groundwork.schemas import NoteInput, NoteOutput
from groundwork.training.prepare import make_conversation

REPLIES = Path("outputs/smollm2_comparison.jsonl")
REPORT = Path("results/smollm2_comparison.json")


def sample_notes():
    rows = Path("data/splits/validation.jsonl").read_text().splitlines()
    # Patients 833–852 were outside the pilot and training loss checks.
    # Rotate through their four variants, using one note per patient.
    return [json.loads(rows[128 + 4 * i + i % 4]) for i in range(20)]


def generate_replies(rows, steps, destination):
    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler

    from groundwork.training.finetune import MODEL
    from groundwork.training.prototype import adapter_directory

    model, tokenizer = load(str(MODEL))
    prompts = []
    for row in rows:
        messages = make_conversation(row)["messages"][:2]
        prompts.append(tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_dict=False
        ))

    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf-8") as file:
        for version in ("original", "lora"):
            if version == "lora":
                model, tokenizer = load(str(MODEL), adapter_path=str(adapter_directory(steps)))
            model.eval()
            for row, prompt in zip(rows, prompts):
                reply = generate(model, tokenizer, prompt=prompt, max_tokens=512,
                                 sampler=make_sampler(temp=0.0))
                record = {"version": version, "patient_id": row["patient_id"], "reply": reply}
                print(json.dumps(record), file=file, flush=True)
                print(version, row["patient_id"], len(reply), "characters", flush=True)


def score(pairs):
    """Score binary error flags only on complete predictions."""
    if not pairs:
        return None
    tp = fp = fn = tn = 0
    for gold, prediction in pairs:
        expected = flagged(gold)
        actual = flagged(prediction)
        tp += len(actual & expected)
        fp += len(actual - expected)
        fn += len(expected - actual)
        tn += len(set(prediction.supported_claims) - expected)
    metrics = classification_metrics(tp, fp, fn, tn)
    if not tp + fp:
        metrics["precision"] = None
    if not tp + fn:
        metrics["recall"] = None
    if not tp + fp + fn:
        metrics["f1"] = None
    return metrics


def score_replies(rows, replies, key="patient_id"):
    """Validate one set of predictions and keep complete pairs for comparison."""
    notes = {row[key]: row for row in rows}
    if sorted(r[key] for r in replies) != sorted(notes) or len(notes) != len(rows):
        if key != "patient_id":
            raise ValueError("Expected exactly one prediction per note")
        raise ValueError("Expected exactly one prediction per patient per version")
    pairs = {}
    failures = Counter()
    json_valid = schema_valid = 0
    for record in replies:
        identifier = record[key]
        row = notes[identifier]
        note = NoteInput.model_validate(row["input"])
        reply = record["reply"]
        try:
            json.loads(reply)
            json_valid += 1
            NoteOutput.model_validate_json(reply)
            schema_valid += 1
            prediction = check_reply(note, reply)
        except json.JSONDecodeError:
            failures["invalid JSON"] += 1
            continue
        except ValidationError as error:
            for problem in error.errors():
                field = ".".join(map(str, problem["loc"]))
                failures[f"{field} {problem['type']}"] += 1
            continue
        except ValueError:
            failures["claim mismatch"] += 1
            continue
        pairs[identifier] = (NoteOutput.model_validate(row["output"]), prediction)
    return {
        "notes": len(rows), "valid_json": json_valid, "valid_schema": schema_valid,
        "scorable": len(pairs), "reliability": len(pairs) / len(rows),
        "validation_error_counts": dict(failures),
        "metrics_on_scorable_notes": score(list(pairs.values())),
    }, pairs


def compare(rows, records, steps=20):
    results = {"split": "validation", "patient_ids": [row["patient_id"] for row in rows], "max_tokens": 512,
               "temperature": 0, "model": "SmolLM2-360M-Instruct", "adapter_steps": steps}
    scorable = {}
    for version in ("original", "lora"):
        replies = [r for r in records if r["version"] == version]
        results[version], scorable[version] = score_replies(rows, replies)

    shared = sorted(scorable["original"].keys() & scorable["lora"].keys())
    results["shared"] = {"patient_ids": shared}
    for version, pairs in scorable.items():
        results["shared"][version] = score([pairs[patient] for patient in shared])
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, choices=[20, 200], default=20)
    steps = parser.parse_args().steps
    replies = REPLIES if steps == 20 else REPLIES.with_name(f"smollm2_comparison_{steps}.jsonl")
    report = REPORT if steps == 20 else REPORT.with_name(f"smollm2_comparison_{steps}.json")
    rows = sample_notes()
    generate_replies(rows, steps, replies)
    records = [json.loads(line) for line in replies.read_text().splitlines()]
    report.write_text(json.dumps(compare(rows, records, steps), indent=2) + "\n")
