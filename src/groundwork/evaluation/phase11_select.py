"""Choose each Phase 11 seed's checkpoint, and the candidate seed, on unseen layouts.

The selection set is the 625 unfamiliar-pool notes of the opened sealed sets. Every
checkpoint of every seed is scored on it with strict ids-v4 parsing. Per seed the chosen
checkpoint has the most fully correct notes, then the fewest false alarms, then the later
step. The candidate is the seed whose chosen checkpoint has the most fully correct notes,
then the fewest false alarms, then the lower seed. Scores come from common_task.score_set
and protocol.summarize on the equivalent ids-v2 reply, so selection and final scoring count
identically. A missing reply file stops the run: there are no partial selections.

    python -m groundwork.evaluation.phase11_select
"""

import json
import shutil
from pathlib import Path

from groundwork.contract import split_sentences
from groundwork.contract_v4 import IDS_V4, to_ids_v2_reply
from groundwork.evaluation import protocol
from groundwork.evaluation.common_task import score_set
from groundwork.training import phase11_train
from groundwork.training.phase8_train import run_name, sha256

SEEDS = (42, 43, 44, 45, 46)
CHECKPOINTS = phase11_train.CHECKPOINTS
SELECTION_CELLS = {"v3_sealed": ("numbered_B_WB", "table_B_WB"),
                   "v4_sealed": ("paren_list_B_WB", "problem_list_B_WB", "shorthand_B_WB")}
SETS = {"v3_sealed": Path("data/v3/sealed/test.jsonl"),
        "v4_sealed": Path("data/v4/sealed/test.jsonl")}
ROOT = phase11_train.ROOT
OUTPUT = Path("outputs/phase11/selection.json")
FILES = ("adapters.safetensors", "adapter_config.json")


def selection_rows():
    """v3_sealed rows, then v4_sealed rows, in file order, in the selection cells only."""
    rows = []
    for name, cells in SELECTION_CELLS.items():
        for line in SETS[name].read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row["cell"] in cells:
                rows.append(row)
    return rows


def choose_checkpoint(scores):
    """scores: step -> (fully_correct, false_alarms). Most correct, fewest false alarms, later step."""
    if not scores:
        raise ValueError("No checkpoint scores.")
    return min(scores, key=lambda step: (-scores[step][0], scores[step][1], -step))


def choose_candidate(selected):
    """selected: seed -> score of its chosen checkpoint. Most correct, fewest false alarms, lower seed."""
    if not selected:
        raise ValueError("No seed scores.")
    return min(selected, key=lambda seed: (-selected[seed][0], selected[seed][1], seed))


def score(rows, texts):
    """(fully_correct, false_alarms) counts for ids-v4 replies, scored as ids-v2."""
    if len(rows) != len(texts):
        raise ValueError("Expected one reply per row.")
    translated = [to_ids_v2_reply(text, len(split_sentences(row["input"]["generated_note"])))
                  for row, text in zip(rows, texts)]
    summary = protocol.summarize(score_set(rows, translated, "ids-v2"))
    return summary["fully_correct"]["count"], summary["false_alarms"]["count"]


def main(root=ROOT, output=OUTPUT):
    from groundwork.evaluation.phase11_generate import model_spec, replies

    expected = [row["case_id"] for row in selection_rows()]
    scores = {}
    for seed in SEEDS:
        for step in CHECKPOINTS:
            name = f"{run_name('v4', IDS_V4, phase11_train.STEPS, seed)}-c{step}"
            if model_spec(name)[1] != IDS_V4:
                raise ValueError(f"{name} is not an ids-v4 model.")
            rows, texts = replies(name, "selection")
            if [row["case_id"] for row in rows] != expected:
                raise ValueError(f"{name}: replies are not for the selection set.")
            scores[seed, step] = score(rows, texts)

    if output.exists():
        raise FileExistsError(f"{output} already exists.")
    for seed in SEEDS:
        for file in FILES:
            target = root / run_name("v4", IDS_V4, phase11_train.STEPS, seed) / file
            if target.exists():
                raise FileExistsError(f"{target} already exists.")

    chosen, runs = {}, {}
    for seed in SEEDS:
        step = choose_checkpoint({s: scores[seed, s] for s in CHECKPOINTS})
        directory = root / run_name("v4", IDS_V4, phase11_train.STEPS, seed)
        report = json.loads((directory / "train_report.json").read_text())
        hashes = {}
        for file in FILES:
            source = directory / "checkpoints" / str(step) / file
            digest = sha256(source)
            shutil.copyfile(source, directory / file)
            hashes[file] = sha256(directory / file)
            if hashes[file] != digest:
                raise ValueError(f"{directory / file} does not match its checkpoint.")
        chosen[seed] = scores[seed, step]
        runs[seed] = {"chosen_step": step, "validation_loss_step": report["validation_loss_step"],
                      "fully_correct": chosen[seed][0], "false_alarms": chosen[seed][1],
                      "adapter_sha256": hashes}
    candidate = choose_candidate(chosen)
    result = {
        "rows": len(expected), "candidate_seed": candidate,
        "candidate": run_name("v4", IDS_V4, phase11_train.STEPS, candidate),
        "seeds": {str(seed): run for seed, run in runs.items()},
        "checkpoints": {f"{seed}-c{step}": {"fully_correct": f, "false_alarms": a}
                        for (seed, step), (f, a) in scores.items()},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("Candidate seed", candidate, "step", runs[candidate]["chosen_step"], flush=True)
    return result


if __name__ == "__main__":
    main()
