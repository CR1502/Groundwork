"""Keep public metrics and the saved case explorer aligned with the benchmark."""

import json
from pathlib import Path

from groundwork.evaluation.export_dashboard import DESTINATION, outcome


def test_exported_report_matches_experiments():
    saved = json.loads(DESTINATION.read_text())
    report = json.loads(Path("results/phase6.json").read_text())
    for split in ("standard", "ood"):
        for variant, model in report["models"].items():
            summary = saved["models"][variant][split]
            assert summary["invalid_json"] == model[split]["notes"] - model[split]["valid_json"]
            assert summary["valid"] == model[split]["valid_schema"]
            assert summary["high_confidence"] == model[split]["confidence"]["high"]["notes"]
            assert summary["accuracy"] == model[split]["end_to_end_accuracy"]
            assert summary["scorable"] == model[split]["scorable"]
            assert summary.get("f1") == (model[split]["metrics_on_scorable_notes"] or {}).get("f1")
        assert len(saved["cases"][split]) == 25
        for case in saved["cases"][split]:
            row = {"input": case["input"], "output": case["gold"]}
            assert case["predictions"].keys() == report["models"].keys()
            for prediction in case["predictions"].values():
                assert outcome(row, prediction["text"]) == prediction["status"]


def test_dashboard_diagnostic_uses_matched_subset():
    saved = json.loads(DESTINATION.read_text())
    report = json.loads(Path("results/phase6.json").read_text())
    for variant, model in report["models"].items():
        summary = saved["models"][variant]
        assert summary["original"] == model["original_ood_subset"]["fully_correct_notes"]
        assert summary["rephrased"] == model["rephrased"]["fully_correct_notes"]
