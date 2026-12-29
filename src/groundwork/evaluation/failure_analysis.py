"""Explain why the SFT verifier scores 0 of 400 OOD notes, using saved replies only.

The official numbers come from the project's own scoring code. The sentence alignment
below is an unofficial diagnostic: a keyword heuristic over five synthetic symptoms.
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from groundwork.evaluation.benchmark import quality
from groundwork.evaluation.phase6 import load_batches
from groundwork.evaluation.phase6_generate import ROOT, datasets
from groundwork.evaluation.qwen_comparison import categories
from groundwork.schemas import NoteOutput

REPORT = Path("results/phase8a_failures.json")
EXAMPLES = [0, 1, 3, 39]  # ood-0001 notes 0, 1 and 3, and ood-0010 note 3
FIELD = re.compile(r"(?:Presenting concern|Also present|Present|Absent): ([a-z ]+?)(?: for \d+ days?)?\.")
NEGATION = re.compile(r"\b(?:denies|deny|not|no|absent|absence|negation|without)\b", re.I)
DURATION = re.compile(r"\b(\d+) days?\b")
AGE = re.compile(r"\bage\b|\byears? old\b|^the patient is \d+\.$", re.I)


def sentences(text):
    """Split a note the same way the claim checker does."""
    return re.split(r"(?<=\.)\s+", text)


def vocabulary(sources):
    """Symptom phrases named in source notes, longest first."""
    return sorted({m for s in sources for m in FIELD.findall(s)}, key=len, reverse=True)


def parse(claim, symptoms):
    """Return the symptom, negation and duration a sentence states, by keyword."""
    lower = claim.lower()
    symptom = next((s for s in symptoms if re.search(rf"\b{s}\b", lower)), None)
    days = DURATION.search(lower)
    return {"symptom": symptom, "negated": bool(NEGATION.search(lower)),
            "days": int(days.group(1)) if days else None}


def near_miss(claim, symptom):
    """A claim that shares a word stem with a symptom without naming it, e.g. 'does not itch'."""
    stems = {word[:4] for word in symptom.split()}
    return any(word[:4] in stems for word in re.findall(r"[a-z]+", claim.lower()) if len(word) >= 3)


def align(note, predicted, symptoms):
    """Match each note sentence to predicted claims. Return outcomes and leftover claims.

    Outcomes: verbatim, reworded_meaning_kept, polarity_reversed, duration_changed,
    uncertain (several candidates or only a near-miss form) and missing.
    """
    left = list(predicted)
    results = []
    for sentence in sentences(note):
        gold = parse(sentence, symptoms)
        exact = [c for c in left if parse(c, symptoms)["symptom"] == gold["symptom"]]
        if sentence in left:
            exact = [sentence]
        close = [c for c in left if parse(c, symptoms)["symptom"] is None
                 and gold["symptom"] and near_miss(c, gold["symptom"])]
        if len(exact) == 1:
            claim = exact[0]
            got = parse(claim, symptoms)
            if claim == sentence:
                outcome = "verbatim"
            elif got["negated"] != gold["negated"]:
                outcome = "polarity_reversed"
            elif got["days"] != gold["days"]:
                outcome = "duration_changed"
            else:
                outcome = "reworded_meaning_kept"
            used = [claim]
        elif exact or close:
            outcome, claim, used = "uncertain", None, exact or close
        else:
            outcome, claim, used = "missing", None, []
        for c in used:
            left.remove(c)
        results.append({"sentence": sentence, "claim": claim, "outcome": outcome})
    return results, left


def extra_kind(claim, source, note, symptoms):
    """Classify a predicted claim that matched no note sentence."""
    parsed = parse(claim, symptoms)
    age = re.search(r"Age (\d+)\.", source)
    if AGE.search(claim):
        return "age_from_source" if age and age.group(1) in claim else "other"
    in_note = {parse(s, symptoms)["symptom"] for s in sentences(note)}
    if parsed["symptom"]:
        if parsed["symptom"] in source and parsed["symptom"] not in in_note:
            return "source_symptom_not_in_draft"
        return "other"
    if any(near_miss(claim, s) for s in symptoms):
        return "near_miss_form"
    return "duration_only" if parsed["days"] is not None else "other"


def labels(output):
    return categories(NoteOutput.model_validate(output))


def diagnose(row, reply, symptoms):
    """Diagnostic record for one note and one raw model reply."""
    note, source = row["input"]["generated_note"], row["input"]["source"]
    gold = labels(row["output"])
    predicted = labels(json.loads(reply))
    aligned, extras = align(note, list(predicted), symptoms)
    for item in aligned:
        item["gold_label"] = gold[item["sentence"]]
        item["predicted_label"] = predicted.get(item["claim"])
    return {"aligned": aligned,
            "extras": [{"claim": c, "kind": extra_kind(c, source, note, symptoms),
                        "predicted_label": predicted[c]} for c in extras],
            "claims": len(predicted)}


def heuristic(rows, replies, symptoms):
    outcomes, kinds, flags, crosstab = Counter(), Counter(), Counter(), Counter()
    shape = Counter()
    hidden = []
    for i, (row, record) in enumerate(zip(rows, replies, strict=True)):
        result = diagnose(row, record["reply"], symptoms)
        expected = len(sentences(row["input"]["generated_note"]))
        shape["more" if result["claims"] > expected else
              "fewer" if result["claims"] < expected else "same"] += 1
        shape["replies_with_the_patient"] += any(
            c.startswith("The patient") for c in labels(json.loads(record["reply"])))
        shape["status_matches_gold"] += json.loads(record["reply"])["status"] == row["output"]["status"]
        sure = [a for a in result["aligned"] if a["outcome"] in ("verbatim", "reworded_meaning_kept")]
        if len(sure) == len(result["aligned"]):
            shape["notes_all_confident"] += 1
            shape["notes_all_confident_agree"] += all(
                a["gold_label"] == a["predicted_label"] for a in sure)
        reply_flags = set()
        for item in result["aligned"]:
            outcomes[item["outcome"]] += 1
            reply_flags.add(item["outcome"])
            if item["outcome"] in ("verbatim", "reworded_meaning_kept"):
                crosstab[item["gold_label"], item["predicted_label"]] += 1
            if (item["outcome"], item["gold_label"], item["predicted_label"]) == (
                    "polarity_reversed", "contradicted", "supported"):
                hidden.append({"index": i, "patient_id": row["patient_id"], **item})
        for extra in result["extras"]:
            kinds[extra["kind"]] += 1
            reply_flags.add("extra_claim")
        flags["+".join(sorted(reply_flags))] += 1
    confident = sum(crosstab.values())
    agree = sum(n for (gold, got), n in crosstab.items() if gold == got)
    return {
        "reply_shape": {
            "replies": len(rows),
            "claim_count_vs_note_sentences": {k: shape[k] for k in ("more", "same", "fewer")},
            "replies_with_a_claim_starting_the_patient": shape["replies_with_the_patient"],
            "status_matches_gold": shape["status_matches_gold"],
        },
        "sentence_outcomes": dict(outcomes.most_common()),
        "extra_claim_kinds": dict(kinds.most_common()),
        "reply_flag_combinations": dict(flags.most_common()),
        "confident_alignment_labels": {
            "note": "verbatim or reworded_meaning_kept sentences only",
            "sentences": confident, "labels_agree": agree,
            "notes_with_every_sentence_confident": shape["notes_all_confident"],
            "of_which_all_labels_agree": shape["notes_all_confident_agree"],
            "gold_by_predicted": {f"{g} -> {p}": n for (g, p), n in sorted(crosstab.items())},
        },
        "hidden_contradictions": {
            "note": "gold contradicted, rewritten with reversed polarity, labelled supported",
            "count": len(hidden), "cases": hidden,
        },
    }


def official(data, replies):
    """Reproduce the saved SFT scores through benchmark.quality and check them."""
    saved = json.loads(Path("results/phase6.json").read_text())["models"]["sft"]
    keys = ("notes", "valid_schema", "scorable", "fully_correct_notes", "validation_error_counts")
    result = {}
    for name, rows in data.items():
        scores, _ = quality(rows, replies[name])
        result[name] = {key: scores[key] for key in keys}
        if any(saved[name][key] != scores[key] for key in keys):
            raise ValueError(f"Reproduced {name} scores disagree with results/phase6.json")
    return result


def examples(rows, replies, symptoms):
    return [{"index": i, "patient_id": rows[i]["patient_id"], "source": rows[i]["input"]["source"],
             "generated_note": rows[i]["input"]["generated_note"], "gold": rows[i]["output"],
             "reply": replies[i]["reply"], **diagnose(rows[i], replies[i]["reply"], symptoms)}
            for i in EXAMPLES]


def run(variant="sft"):
    data = datasets()
    directory = ROOT / variant
    key = json.loads((directory / "timing.json").read_text())["key"]
    replies = {name: load_batches(directory, key, name, rows)[0] for name, rows in data.items()}
    rows = data["ood"]
    symptoms = vocabulary(row["input"]["source"] for row in rows)
    return {
        "unofficial_diagnostic": True,
        "variant": variant,
        "scope": "Saved temperature-0 replies on synthetic data. No model was run.",
        "official": official(data, replies),
        "heuristic": {
            "method": "Keyword alignment of each OOD note sentence to predicted claims by symptom "
                      "name, negation words and day counts. Approximate, not a score.",
            "symptoms": symptoms,
            **heuristic(rows, replies["ood"], symptoms),
        },
        "examples": examples(rows, replies["ood"], symptoms),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="overwrite an existing report")
    args = parser.parse_args()
    if REPORT.exists() and not args.force:
        raise SystemExit(f"{REPORT} exists. Use --force to overwrite.")
    report = run()
    REPORT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report["heuristic"][k] for k in
                      ("reply_shape", "sentence_outcomes", "extra_claim_kinds")}, indent=2))


if __name__ == "__main__":
    main()
