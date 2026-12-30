"""Check the Phase 9 generator logic that does not need model weights."""

import json

import pytest

from groundwork.contract import COPY_V1, IDS_V2
from groundwork.evaluation import phase8_generate
from groundwork.evaluation import phase9_generate as gen
from groundwork.training import phase8_train


def row(note):
    return {"input": {"source": "Cough for 2 days.", "generated_note": note}, "labels": ["supported"]}


def test_sealed_sets_need_flag_and_preregistration(monkeypatch):
    for name in sorted(gen.SEALED):
        monkeypatch.setattr(gen, "preregistered", lambda: False)
        with pytest.raises(PermissionError):
            gen.run("release", [name], sealed=True)
        monkeypatch.setattr(gen, "preregistered", lambda: True)
        with pytest.raises(PermissionError):
            gen.run("release", ["v1_test", name], sealed=False)


def test_sets_and_constants():
    assert gen.SEALED == {"v2_sealed", "v3_sealed"}
    assert set(gen.SETS) == {"v1_test", "v1_ood", "v3_validation", "v3_dev", "v3_dev_style",
                             "v2_sealed", "v3_sealed"}
    assert str(gen.SETS["v3_dev"]) == "data/v3/dev_unfamiliar.jsonl"
    assert str(gen.SETS["v3_sealed"]) == "data/v3/sealed/test.jsonl"
    assert str(gen.PREREGISTRATION) == "results/phase9_preregistration.md"
    assert gen.BATCH == phase8_generate.BATCH == 8


def test_model_spec_prefers_phase9_and_maps_release(tmp_path, monkeypatch):
    nine, eight = tmp_path / "nine", tmp_path / "eight"
    monkeypatch.setattr(gen, "ADAPTER_ROOTS", (nine, eight))
    for root, name, contract in ((nine, "both", IDS_V2), (eight, "both", COPY_V1),
                                 (eight, "old", COPY_V1)):
        (root / name).mkdir(parents=True)
        (root / name / "train_report.json").write_text(json.dumps({"contract": contract}))
    assert gen.model_spec("both") == (nine / "both", IDS_V2)
    assert gen.model_spec("old") == (eight / "old", COPY_V1)
    assert gen.model_spec("release") == (gen.RELEASE, COPY_V1)
    with pytest.raises(FileNotFoundError):
        gen.model_spec("unknown")


def test_replies_detect_stale_batches(tmp_path, monkeypatch):
    rows = [row(f"Cough {i}.") for i in range(10)]
    data = tmp_path / "rows.jsonl"
    data.write_text("".join(json.dumps(r) + "\n" for r in rows))
    monkeypatch.setattr(gen, "SETS", {"tiny": data})
    monkeypatch.setattr(gen, "ROOT", tmp_path / "gen")
    directory = tmp_path / "gen" / "model"
    directory.mkdir(parents=True)
    (directory / "timing.json").write_text(json.dumps({"key": "k"}))
    for i in (0, 8):
        group = rows[i:i + 8]
        (directory / f"tiny_{i}.json").write_text(json.dumps(
            {"key": "k", "rows": gen.digest([r["input"] for r in group]),
             "texts": [str(j) for j in range(i, i + len(group))]}))
    loaded, texts = gen.replies("model", "tiny")
    assert loaded == rows and texts == [str(i) for i in range(10)]

    rows[9]["input"]["generated_note"] = "Changed."
    data.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(ValueError, match="Stale"):
        gen.replies("model", "tiny")


def test_v3_training_data_is_registered():
    train, validation = phase8_train.DATA["v3"]
    assert str(train) == "data/v3/train.jsonl" and str(validation) == "data/v3/validation.jsonl"
