"""Paired comparison of two systems scored on the same rows.

Inputs are two lists from common_task.score_set over the same rows in the same order. Notes are
paired by row position and case ID. Resampling is by cluster (patient ID), so several drafts of
one patient move together. Differences are always system B minus system A. Pure Python.
"""

from fractions import Fraction
from math import ceil, comb, floor
from random import Random

FLAGGED = ("unsupported", "contradicted")
METRICS = {  # name: (numerator column, denominator column)
    "fully_correct_rate": ("fully_correct", "notes"),
    "contradiction_recall": ("contradictions_caught", "gold_contradicted"),
    "false_alarm_rate": ("false_alarms", "gold_supported"),
}


def note_stats(record: dict, predictions: str = "predicted") -> dict:
    pairs = [(g, p) for g, p in zip(record["gold"], record[predictions]) if g != "mixed"]
    whole = "mixed" not in record["gold"]
    return {
        "notes": int(whole),
        "fully_correct": int(whole and all(g == p for g, p in pairs)),
        "gold_contradicted": sum(g == "contradicted" for g, _ in pairs),
        "contradictions_caught": sum(g == p == "contradicted" for g, p in pairs),
        "gold_supported": sum(g == "supported" for g, _ in pairs),
        "false_alarms": sum(g == "supported" and p in FLAGGED for g, p in pairs),
    }


def _pair(a: list[dict], b: list[dict]) -> list[tuple[dict, dict]]:
    if len(a) != len(b):
        raise ValueError("Both systems must be scored on the same rows.")
    for left, right in zip(a, b):
        if (left["case_id"], left.get("row_index")) != (right["case_id"], right.get("row_index")):
            raise ValueError(f"Rows are not aligned at {left['case_id']} / {right['case_id']}.")
    return list(zip(a, b))


def paired_outcomes(a: list[dict], b: list[dict], predictions: str = "predicted") -> dict:
    """Per-note wins and losses on full correctness (rows without mixed sentences)."""
    counts = {"both_correct": 0, "only_a_correct": 0, "only_b_correct": 0, "neither_correct": 0}
    for left, right in _pair(a, b):
        sa, sb = note_stats(left, predictions), note_stats(right, predictions)
        if not sa["notes"]:
            continue
        key = {(1, 1): "both_correct", (1, 0): "only_a_correct", (0, 1): "only_b_correct",
               (0, 0): "neither_correct"}[sa["fully_correct"], sb["fully_correct"]]
        counts[key] += 1
    return counts


def _clusters(a, b, predictions):
    """Sum the note statistics of each system per patient cluster, in a fixed order."""
    clusters = {}
    for left, right in _pair(a, b):
        entry = clusters.setdefault(left["patient_id"], ({}, {}))
        for side, record in zip(entry, (left, right)):
            for key, value in note_stats(record, predictions).items():
                side[key] = side.get(key, 0) + value
    return [clusters[key] for key in sorted(clusters)]


def _rate(columns, indexes, metric):
    top, bottom = METRICS[metric]
    total = sum(map(columns[bottom].__getitem__, indexes))
    return sum(map(columns[top].__getitem__, indexes)) / total if total else None


def bootstrap(a: list[dict], b: list[dict], resamples: int = 10_000, seed: int = 0,
              confidence: float = 0.95, predictions: str = "predicted") -> dict:
    """Cluster bootstrap percentile intervals for B minus A on each metric."""
    clusters = _clusters(a, b, predictions)
    if not clusters:
        raise ValueError("Nothing to compare.")
    columns = {side: {key: [c[i].get(key, 0) for c in clusters]
                      for key in ("notes", "fully_correct", "gold_contradicted",
                                  "contradictions_caught", "gold_supported", "false_alarms")}
               for i, side in enumerate("ab")}
    everything = range(len(clusters))
    differences = {metric: [] for metric in METRICS}
    rng = Random(seed)
    for _ in range(resamples):
        indexes = rng.choices(everything, k=len(clusters))
        for metric in METRICS:
            left = _rate(columns["a"], indexes, metric)
            right = _rate(columns["b"], indexes, metric)
            if left is not None and right is not None:
                differences[metric].append(right - left)
    tail = (1 - confidence) / 2
    result = {"clusters": len(clusters), "resamples": resamples, "seed": seed,
              "confidence": confidence, "metrics": {}}
    for metric in METRICS:
        left = _rate(columns["a"], everything, metric)
        right = _rate(columns["b"], everything, metric)
        values = sorted(differences[metric])
        interval = None
        if values:
            last = len(values) - 1
            interval = [values[floor(tail * last)], values[ceil((1 - tail) * last)]]
        result["metrics"][metric] = {
            "a": left, "b": right,
            "difference": right - left if left is not None and right is not None else None,
            "interval": interval, "valid_resamples": len(values)}
    return result


def mcnemar(a: list[dict], b: list[dict], predictions: str = "predicted") -> dict:
    """Exact two-sided McNemar test on per-note full correctness, one note per cluster only."""
    pairs = _pair(a, b)
    per_cluster = {}
    for left, _ in pairs:
        per_cluster[left["patient_id"]] = per_cluster.get(left["patient_id"], 0) + 1
    if any(count > 1 for count in per_cluster.values()):
        return {"applicable": False,
                "reason": "Some clusters have more than one note; use the cluster bootstrap."}
    counts = paired_outcomes(a, b, predictions)
    only_a, only_b = counts["only_a_correct"], counts["only_b_correct"]
    n = only_a + only_b
    tail = sum(Fraction(comb(n, k), 2 ** n) for k in range(min(only_a, only_b) + 1)) if n else 1
    return {"applicable": True, "only_a_correct": only_a, "only_b_correct": only_b,
            "discordant": n, "p_value": float(min(Fraction(1), 2 * tail))}


def compare(a: list[dict], b: list[dict], resamples: int = 10_000, seed: int = 0,
            predictions: str = "predicted") -> dict:
    """Wins and losses, cluster bootstrap intervals and McNemar for B against A."""
    return {"paired": paired_outcomes(a, b, predictions),
            "bootstrap": bootstrap(a, b, resamples, seed, predictions=predictions),
            "mcnemar": mcnemar(a, b, predictions)}
