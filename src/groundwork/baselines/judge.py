"""Evaluate a local, zero-shot judge on a small synthetic pilot."""

import hashlib
import json
import re
from pathlib import Path
from time import perf_counter

from pydantic import ValidationError

from groundwork.evaluation.metrics import classification_metrics
from groundwork.local_model import chat, chat_request
from groundwork.schemas import NoteInput, NoteOutput

MODEL = "gemma4:12b"
CACHE = Path("outputs/gemma")


def make_prompt(note: NoteInput) -> str:
    return f"""Check each sentence of the generated note against the source only.
Copy each note sentence exactly once, including punctuation, into one category.
Supported: the source confirms the claim.
Unsupported: the source neither confirms nor contradicts it. Explain why.
Contradicted: the source says the opposite. Quote the conflicting source text.
Pay attention to negation. Do not flag omissions or add claims from the source.
Use requires_review if any claim is unsupported or contradicted, otherwise ok.
Return only JSON. Use empty lists for categories without claims.

Source: {note.source}
Generated note: {note.generated_note}"""


def predict(note: NoteInput, cache: Path) -> dict:
    payload = chat_request(MODEL, make_prompt(note))
    # A different prompt, schema, model or setting gets a different cache entry.
    key = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    path = cache / f"{key}.json"
    if path.exists():
        return json.loads(path.read_text())

    start = perf_counter()
    reply = chat(payload)
    result = {"reply": reply, "seconds": perf_counter() - start}
    cache.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(result))
    temp.replace(path)
    return result


def flagged(output: NoteOutput) -> set[str]:
    errors = output.unsupported_claims + output.contradicted_claims
    return {item.claim for item in errors}


def check_reply(note: NoteInput, reply: str) -> NoteOutput:
    output = NoteOutput.model_validate_json(reply)
    claims = re.split(r"(?<=\.)\s+", note.generated_note)
    returned = output.supported_claims + [
        item.claim for item in output.unsupported_claims + output.contradicted_claims
    ]
    if sorted(returned) != sorted(claims):
        raise ValueError("Missing, repeated or rewritten claim")
    return output


def benchmark(rows: list[dict], cache: Path) -> dict:
    tp = fp = fn = tn = valid = 0
    schema_failures = 0
    times = []
    for row in rows:
        note = NoteInput.model_validate(row["input"])
        result = predict(note, cache)
        times.append(result["seconds"])
        try:
            output = check_reply(note, result["reply"])
        except ValidationError:
            schema_failures += 1
            print(row["patient_id"], "Invalid output schema")
            continue
        except ValueError as error:
            print(row["patient_id"], "Unscorable:", error)
            continue

        valid += 1
        expected = flagged(NoteOutput.model_validate(row["output"]))
        predicted = flagged(output)
        tp += len(predicted & expected)
        fp += len(predicted - expected)
        fn += len(expected - predicted)
        tn += len(set(output.supported_claims) - expected)
        print(row["patient_id"], round(times[-1], 2), "seconds", flush=True)

    return {
        "model": MODEL,
        "notes": len(rows),
        "schema_valid_notes": len(rows) - schema_failures,
        "scorable_notes": valid,
        "mean_seconds": sum(times) / len(times),
        "metrics_on_scorable_notes": classification_metrics(tp, fp, fn, tn) if valid else None,
    }


if __name__ == "__main__":
    lines = Path("data/splits/validation.jsonl").read_text().splitlines()
    # Four variants per patient. Step by five to rotate variants across patients.
    sample = [json.loads(line) for line in lines[:50:5]]
    print(json.dumps(benchmark(sample, CACHE), indent=2))
