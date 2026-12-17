"""Test paired scoring without loading model weights."""

import json

import pytest

from groundwork.evaluation.compare import compare


def example(patient):
    return {
        "patient_id": patient,
        "input": {"source": "No cough.", "generated_note": "Cough."},
        "output": {
            "status": "requires_review",
            "supported_claims": [],
            "unsupported_claims": [],
            "contradicted_claims": [{"claim": "Cough.", "source_says": "No cough."}],
            "confidence": "high",
        },
    }


def test_shared_scores_use_only_matched_patients():
    rows = [example("A"), example("B")]
    correct = json.dumps(rows[0]["output"])
    missed = json.dumps(dict(rows[0]["output"], status="ok",
                             supported_claims=["Cough."], contradicted_claims=[]))
    records = [
        {"version": "original", "patient_id": "A", "reply": missed},
        {"version": "original", "patient_id": "B", "reply": "{}"},
        {"version": "lora", "patient_id": "B", "reply": missed},
        {"version": "lora", "patient_id": "A", "reply": correct},
    ]
    result = compare(rows, records)
    assert result["original"]["valid_json"] == 2
    assert result["original"]["valid_schema"] == 1
    assert result["shared"]["patient_ids"] == ["A"]
    assert result["shared"]["original"]["precision"] is None
    assert result["shared"]["original"]["f1"] == 0
    assert result["shared"]["lora"]["f1"] == 1
    assert result["lora"]["metrics_on_scorable_notes"]["recall"] == 0.5


def test_no_shared_notes_means_no_paired_scores():
    row = example("A")
    records = [
        {"version": "original", "patient_id": "A", "reply": "invalid"},
        {"version": "lora", "patient_id": "A", "reply": json.dumps(row["output"])},
    ]
    result = compare([row], records)
    assert result["original"]["valid_json"] == 0
    assert result["shared"] == {"patient_ids": [], "original": None, "lora": None}
    with pytest.raises(ValueError, match="one prediction"):
        compare([row], records[:1])


def test_extended_comparison_records_step_count():
    row = example("A")
    records = [
        {"version": version, "patient_id": "A", "reply": json.dumps(row["output"])}
        for version in ("original", "lora")
    ]
    result = compare([row], records, steps=200)
    assert result["adapter_steps"] == 200
    assert result["shared"]["lora"]["f1"] == 1


def test_untuned_qwen_summary_counts_invalid_replies_and_all_timings():
    from groundwork.evaluation.qwen_baseline import summarize

    rows = [example("A"), example("B"), example("C")]
    replies = [json.dumps(rows[0]["output"]), "{}", "invalid"]
    records = [
        {"patient_id": row["patient_id"], "reply": reply, "seconds": seconds,
         "mlx_peak_bytes": 100 + i}
        for i, (row, reply, seconds) in enumerate(zip(rows, replies, [1, 2, 6]))
    ]
    result = summarize(rows, records)
    assert result["adapter_steps"] == 0
    assert result["valid_json"] == 2
    assert result["valid_schema"] == result["scorable"] == 1
    assert result["reliability"] == 1 / 3
    assert result["metrics_on_scorable_notes"]["tp"] == 1
    assert result["mean_generation_seconds"] == 3
    assert result["median_generation_seconds"] == 2
    assert result["mlx_peak_bytes"] == 102


def test_wrong_error_category_counts_as_detection_but_not_category_match():
    from groundwork.evaluation.qwen_comparison import comparison

    row = example("A")
    wrong = dict(row["output"], contradicted_claims=[],
                 unsupported_claims=[{"claim": "Cough.", "reason": "Missing."}])
    metadata = {"patient_id": "A", "seconds": 1, "mlx_peak_bytes": 100}
    original = [dict(metadata, version="original", reply="{}")]
    tuned = [dict(metadata, version="lora", reply=json.dumps(wrong))]
    report = comparison([row], original, tuned)
    assert report["shared_scorable_patients"] == []
    assert report["original"]["categories_on_scorable_notes"]["accuracy"] is None
    assert report["lora"]["metrics_on_scorable_notes"]["f1"] == 1
    categories = report["lora"]["categories_on_scorable_notes"]
    assert categories["accuracy"] == 0
    assert categories["actual_by_predicted"]["contradicted"]["unsupported"] == 1
    with pytest.raises(ValueError, match="original"):
        comparison([row], tuned, original)


def test_rewritten_claim_excluded_from_category_accuracy():
    from groundwork.evaluation.qwen_comparison import comparison

    rows = [example("A"), example("B")]
    metadata = {"seconds": 1, "mlx_peak_bytes": 100}
    original = [dict(metadata, patient_id=r["patient_id"], version="original",
                     reply=json.dumps(r["output"])) for r in rows]
    tuned = [dict(r, version="lora") for r in original]
    tuned[1]["reply"] = tuned[1]["reply"].replace("Cough.", "Coughing.")
    report = comparison(rows, original, tuned)
    assert report["shared_scorable_patients"] == ["A"]
    assert report["lora"]["reliability"] == 0.5
    assert report["lora"]["categories_on_scorable_notes"]["total"] == 1


def test_benchmark_counts_every_variant_and_requires_correct_category():
    from groundwork.evaluation.benchmark import summarize

    rows = [example("A") for _ in range(4)]
    gold = rows[0]["output"]
    wrong_label = dict(gold, contradicted_claims=[],
                       unsupported_claims=[{"claim": "Cough.", "reason": "Unknown."}])
    rewritten = dict(gold, contradicted_claims=[{"claim": "Coughing.", "source_says": "No cough."}])
    replies = [json.dumps(dict(gold, confidence="low")), json.dumps(wrong_label),
               json.dumps(rewritten), "{"]
    result = summarize(rows, [{"reply": reply, "seconds": 1} for reply in replies])
    assert result["valid_json"] == result["valid_schema"] == 3
    assert result["reliability"] == 0.5
    assert result["metrics_on_scorable_notes"]["f1"] == 1
    assert result["categories_on_scorable_notes"]["accuracy"] == 0.5
    assert result["end_to_end_accuracy"] == 0.25


def test_benchmark_no_scorable_notes():
    from groundwork.evaluation.benchmark import f1_gap, summarize

    result = summarize([example("A")], [{"reply": "{}", "seconds": 1}])
    assert result["metrics_on_scorable_notes"] is None
    assert result["categories_on_scorable_notes"]["accuracy"] is None
    assert result["end_to_end_accuracy"] == 0
    assert f1_gap({"standard": result, "ood": result}) is None


def test_benchmark_resumes_by_input(tmp_path, monkeypatch):
    from groundwork.evaluation import benchmark

    rows = [example("A"), example("A")]
    rows[1]["input"]["source"] = "Denies cough."
    calls = []

    def predict(rows, adapter):
        for row in rows:
            calls.append(row)
            yield {"patient_id": "A", "version": "lora", "reply": row["input"]["source"]}

    monkeypatch.setattr(benchmark, "predict_rows", predict)
    benchmark.generate_missing(rows[:1], tmp_path)
    benchmark.generate_missing(rows, tmp_path)
    benchmark.generate_missing(rows, tmp_path)
    assert calls == rows
    records = benchmark.load_cached(rows, tmp_path, "lora")
    assert [r["reply"] for r in records] == ["No cough.", "Denies cough."]
