"""Check the Phase 8 trainer and generator logic that does not need model weights."""

import json

import pytest

from groundwork.contract import IDS_V2
from groundwork.evaluation import phase8_generate as gen
from groundwork.training import phase8_train


def row(note, labels):
    return {"input": {"source": "Cough for 2 days. Denies fever.", "generated_note": note},
            "labels": labels}


def test_run_names_are_unique_per_setting():
    names = {phase8_train.run_name(d, c, s, seed)
             for d in ("v1", "v2") for c in ("copy-v1", "ids-v2")
             for s in (200, 400) for seed in (42, 43)}
    assert len(names) == 16


def test_write_conversations_skips_mixed_rows(tmp_path):
    source = tmp_path / "rows.jsonl"
    rows = [row("Cough. Fever.", ["supported", "contradicted"]),
            row("Cough and fever.", ["mixed"])]
    source.write_text("".join(json.dumps(r) + "\n" for r in rows))
    destination = tmp_path / "conversations.jsonl"
    assert phase8_train.write_conversations(source, destination, IDS_V2) == 1
    conversation = json.loads(destination.read_text())
    assert conversation["messages"][1]["content"].endswith("[1] Cough.\n[2] Fever.")
    assert conversation["messages"][2]["content"] == (
        '{"claims":[{"id":1,"label":"supported"},{"id":2,"label":"contradicted"}]}')


def test_sealed_test_needs_flag_and_preregistration(monkeypatch):
    monkeypatch.setattr(gen, "preregistered", lambda: False)
    with pytest.raises(PermissionError):
        gen.run("release", ["v2_sealed"], sealed=True)
    monkeypatch.setattr(gen, "preregistered", lambda: True)
    with pytest.raises(PermissionError):
        gen.run("release", ["v2_sealed"], sealed=False)


def test_replies_detect_stale_batches(tmp_path, monkeypatch):
    rows = [row(f"Cough {i}.", ["supported"]) for i in range(10)]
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
