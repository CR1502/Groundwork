"""Keep public metrics and the saved case explorer aligned with the benchmark."""

import json
from pathlib import Path

import pytest

from groundwork.evaluation.export_dashboard import CRITERIA, DESTINATION, PHASE8, outcome, phase8_export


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


# Phase 8 rows: (set, cells, metric). Pooled rows sum counts and denominators over the cells.
PHASE8_ROWS = {
    "A_WA": ("v2_sealed", ["A_WA"], "fully_correct"),
    "A_WB": ("v2_sealed", ["A_WB"], "fully_correct"),
    "B_WA": ("v2_sealed", ["B_WA"], "fully_correct"),
    "B_WB": ("v2_sealed", ["B_WB"], "fully_correct"),
    "unfamiliar": ("v2_sealed", ["A_WB", "B_WA", "B_WB"], "fully_correct"),
    "style": ("v2_sealed", ["style"], "fully_correct"),
    "mixed_flagged": ("v2_sealed", ["mixed"], "mixed_flag_rate"),
    "usable": ("v2_sealed", ["all"], "usable"),
    "recall_familiar": ("v2_sealed", ["A_WA"], "contradiction_recall"),
    "recall_unfamiliar": ("v2_sealed", ["A_WB", "B_WA", "B_WB"], "contradiction_recall"),
    "false_alarms_familiar": ("v2_sealed", ["A_WA"], "false_alarms"),
    "false_alarms_unfamiliar": ("v2_sealed", ["A_WB", "B_WA", "B_WB"], "false_alarms"),
    "v1_test": ("v1_test", ["all"], "fully_correct"),
    "v1_ood": ("v1_ood", ["all"], "fully_correct"),
}


def expected_row(report, model, set_name, cells, metric):
    try:
        parts = [report["sets"][set_name][model]["common_task"][cell][metric] for cell in cells]
    except KeyError:
        return None
    count, of = sum(p["count"] for p in parts), sum(p["of"] for p in parts)
    rate = parts[0]["rate"] if len(parts) == 1 else (count / of if of else None)
    return {"count": count, "of": of, "rate": rate}


def check_phase8(saved, report):
    """Every Phase 8 number on the dashboard equals the one in results/phase8.json."""
    assert "synthetic" in saved["label"].lower() and "MLX" in saved["label"] and "not on the hosted" in saved["label"]
    assert saved["release_reproduces_phase6_v1_test"] == report.get("release_reproduces_phase6_v1_test")
    rows = {name: {key: expected_row(report, name, *spec) for key, spec in PHASE8_ROWS.items()}
            for name in ["release"] + [f"{c}_{d}_400_s{s}" for d in ("v1", "v2")
                                       for c in ("copy-v1", "ids-v2") for s in (42, 43, 44)]}
    release = rows["release"]
    assert saved["release"] == (release if any(release.values()) else None)
    assert [(c["contract"], c["data"]) for c in saved["configs"]] == [
        ("copy-v1", "v1"), ("ids-v2", "v1"), ("copy-v1", "v2"), ("ids-v2", "v2")]
    for config in saved["configs"]:
        runs = {s: rows[f"{config['contract']}_{config['data']}_400_s{s}"] for s in (42, 43, 44)}
        assert config["seed_42"] == (runs[42] if any(runs[42].values()) else None)
        for key in PHASE8_ROWS:
            values = [runs[s][key] for s in (42, 43, 44) if runs[s][key] and runs[s][key]["rate"] is not None]
            span = config["range"][key]
            if not values:
                assert span is None
                continue
            assert span["min"]["rate"] == min(v["rate"] for v in values)
            assert span["max"]["rate"] == max(v["rate"] for v in values)
            assert span["min"] in values and span["max"] in values
            assert len(span["seeds"]) == len(values)
    criteria = report.get("criteria")
    if criteria is None:
        assert saved["criteria"] is None
    else:
        assert saved["criteria"]["verdict"] == criteria["verdict"]
        assert {r["id"]: r["result"] for r in saved["criteria"]["results"]} == criteria["results"]


def test_dashboard_phase8_matches_results():
    if not PHASE8.exists():
        pytest.skip("results/phase8.json not written yet")
    saved = json.loads(DESTINATION.read_text())
    assert "phase8" in saved, "Regenerate research.json with export_dashboard"
    check_phase8(saved["phase8"], json.loads(PHASE8.read_text()))


def summary(count, of):
    return {"count": count, "of": of, "rate": count / of if of else None}


def fake_model(scale):
    cells = {cell: {"fully_correct": summary(scale + i, 125), "usable": summary(120, 125),
                    "contradiction_recall": summary(scale, 80 + i), "false_alarms": summary(i, 300),
                    "mixed_flag_rate": summary(scale, 140)}
             for i, cell in enumerate(["all", "A_WA", "A_WB", "B_WA", "B_WB", "style"])}
    cells["mixed"] = {key: summary(0, 0) if key == "fully_correct" else value
                      for key, value in cells["style"].items()}
    return {"common_task": cells}


def test_phase8_export_skips_and_pools(tmp_path):
    assert phase8_export(tmp_path / "missing.json") is None
    names = ["release"] + [f"ids-v2_v2_400_s{s}" for s in (42, 43, 44)]
    report = {
        "settings": {"hardware": "Test Mac, MLX", "steps": 400, "candidate": "ids-v2_v2_400_s42"},
        "release_reproduces_phase6_v1_test": {"identical": 400, "of": 400},
        "models": {name: {} for name in names},
        "sets": {"v2_sealed": {name: fake_model(10 * i) for i, name in enumerate(names)},
                 "v1_test": {"release": {"common_task": {"all": {"fully_correct": summary(310, 400)}}}}},
        "criteria": {"verdict": "do not promote",
                     "results": {"1_unfamiliar_gain": "fail", "9_hosted_parity": "pending"}},
    }
    path = tmp_path / "phase8.json"
    path.write_text(json.dumps(report))
    saved = phase8_export(path)
    check_phase8(saved, report)
    assert saved["release"]["unfamiliar"] == {"count": 2 + 3 + 4, "of": 375, "rate": 9 / 375}
    assert saved["release"]["v1_test"]["count"] == 310 and saved["release"]["v1_ood"] is None
    candidate = saved["configs"][3]
    assert candidate["range"]["unfamiliar"]["min"]["count"] == 10 * 3 + 9
    assert candidate["range"]["unfamiliar"]["max"]["count"] == 30 * 3 + 9
    assert candidate["range"]["v1_test"] is None and saved["configs"][0]["seed_42"] is None
    assert saved["criteria"]["results"][0] == {"id": "1_unfamiliar_gain", "label": CRITERIA["1_unfamiliar_gain"],
                                               "result": "fail"}
