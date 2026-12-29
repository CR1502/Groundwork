"""Phase 8 reporting protocol: raw counts with denominators for scored common-task replies.

Input is the list returned by common_task.score_set. Every rate is reported as
{"count", "of", "rate"}, with rate None when the denominator is zero, so the output is plain JSON
with no NaN. Sentences labelled "mixed" are left out of the confusion matrix and the binary
scores, and are reported in their own bucket. Rows with a mixed sentence are left out of the
fully correct count.
"""

from groundwork.contract import LABELS

FLAGGED = ("unsupported", "contradicted")
PREDICTED = LABELS + ("missing",)


def ratio(count: int, of: int) -> dict:
    return {"count": count, "of": of, "rate": count / of if of else None}


def _binary(tp: int, fp: int, fn: int, tn: int) -> dict:
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = (2 * precision * recall / (precision + recall)
          if precision is not None and recall is not None and precision + recall else None)
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": precision, "recall": recall, "f1": f1}


def summarize(scored: list[dict], predictions: str = "predicted") -> dict:
    """Summarise one set or cell. predictions is "predicted" (strict) or "predicted_exact"."""
    confusion = {gold: {pred: 0 for pred in PREDICTED} for gold in LABELS}
    outcomes = {}
    fully_correct = whole_rows = 0
    tp = fp = fn = tn = 0
    mixed = {"all": [0, 0], "usable": [0, 0]}  # [flagged, sentences]
    for record in scored:
        outcomes[record["outcome"]] = outcomes.get(record["outcome"], 0) + 1
        pairs = list(zip(record["gold"], record[predictions]))
        if "mixed" not in record["gold"]:
            whole_rows += 1
            fully_correct += all(gold == pred for gold, pred in pairs)
        for gold, pred in pairs:
            if gold == "mixed":
                flagged = pred in FLAGGED
                mixed["all"][0] += flagged
                mixed["all"][1] += 1
                if record["usable"]:
                    mixed["usable"][0] += flagged
                    mixed["usable"][1] += 1
                continue
            confusion[gold][pred] += 1
            if record["usable"]:
                is_error, is_flagged = gold in FLAGGED, pred in FLAGGED
                tp += is_error and is_flagged
                fp += is_flagged and not is_error
                fn += is_error and not is_flagged
                tn += not is_error and not is_flagged
    attempts = len(scored)
    contradicted = sum(confusion["contradicted"].values())
    supported = sum(confusion["supported"].values())
    caught = confusion["contradicted"]
    return {
        "predictions": predictions,
        "attempts": attempts,
        "outcomes": dict(sorted(outcomes.items())),
        "valid_json": ratio(sum(r["valid_json"] for r in scored), attempts),
        "valid_schema": ratio(sum(r["valid_schema"] for r in scored), attempts),
        "usable": ratio(sum(r["usable"] for r in scored), attempts),
        "fully_correct": ratio(fully_correct, whole_rows),
        "confusion": confusion,
        "missed_contradictions": ratio(caught["supported"] + caught["missing"], contradicted),
        "contradicted_as_unsupported": ratio(caught["unsupported"], contradicted),
        "contradiction_recall": ratio(caught["contradicted"], contradicted),
        "false_alarms": ratio(sum(confusion["supported"][label] for label in FLAGGED), supported),
        "binary_on_usable": _binary(tp, fp, fn, tn),
        "mixed_flag_rate": ratio(*mixed["all"]),
        "mixed_flag_rate_on_usable": ratio(*mixed["usable"]),
    }


def report(scored: list[dict], predictions: str = "predicted") -> dict:
    """Summaries for all records and for each cell, keyed by "all" and the cell name."""
    cells = {}
    for record in scored:
        cells.setdefault(record.get("cell") or "all_rows", []).append(record)
    result = {"all": summarize(scored, predictions)}
    if len(cells) > 1:
        result.update({cell: summarize(records, predictions)
                       for cell, records in sorted(cells.items())})
    return result
