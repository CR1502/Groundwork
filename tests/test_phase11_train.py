"""Check the Phase 11 run guards, validation-loss step and ids-v4 conversation file.

None of these tests loads the Qwen model.
"""

import json

import pytest

from groundwork.training import phase11_train as p11
from groundwork.training.phase8_train import sha256


def row(source, labels):
    return {"input": {"source": source, "generated_note": "Cough. Fever."},
            "output": {"supported_claims": [], "unsupported_claims": [], "contradicted_claims": []},
            "labels": labels}


@pytest.fixture
def data(tmp_path, monkeypatch):
    train, valid = tmp_path / "train.jsonl", tmp_path / "validation.jsonl"
    rows = [row("1. cough\n2. fever", ["supported", "unsupported"]),
            row("Plain source.", ["contradicted", "supported"]),
            row("x", ["mixed", "supported"])]
    for path in (train, valid):
        path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    monkeypatch.setitem(p11.DATA, "v4", (train, valid))
    monkeypatch.setattr(p11, "V4_TRAIN_SHA256", sha256(train))
    return train, valid


def test_pinned_hash_matches_the_repository_file():
    assert sha256("data/v4/train.jsonl") == p11.V4_TRAIN_SHA256


def test_validation_loss_step_takes_lowest_and_ties_go_to_the_later_step():
    assert p11.validation_loss_step({400: .03, 600: .02, 800: .02}) == 800
    assert p11.validation_loss_step({400: .01, 600: .02, 800: .02}) == 400
    with pytest.raises(ValueError):
        p11.validation_loss_step({})


def test_missing_data_file_is_refused_and_leaves_nothing(tmp_path, monkeypatch):
    monkeypatch.setitem(p11.DATA, "v4", (tmp_path / "a.jsonl", tmp_path / "b.jsonl"))
    with pytest.raises(FileNotFoundError):
        p11.train(42, tmp_path / "runs")
    assert not (tmp_path / "runs").exists()


def test_wrong_train_hash_is_refused_and_leaves_nothing(data, tmp_path, monkeypatch):
    monkeypatch.setattr(p11, "V4_TRAIN_SHA256", "0" * 64)
    with pytest.raises(ValueError, match="pinned"):
        p11.train(42, tmp_path / "runs")
    assert not (tmp_path / "runs").exists()


def test_existing_run_directory_is_refused(data, tmp_path):
    (tmp_path / "runs" / "ids-v4_v4_1200_s42").mkdir(parents=True)
    with pytest.raises(FileExistsError):
        p11.train(42, tmp_path / "runs")


def test_conversation_file_uses_s_ids(data, tmp_path):
    from groundwork.training.phase8_train import write_conversations

    out = tmp_path / "conv.jsonl"
    assert write_conversations(data[0], out, "ids-v4") == 2  # the "mixed" row is dropped
    first, second = [json.loads(line)["messages"] for line in out.read_text().splitlines()]
    assert first[1]["content"] == "Source: cough\nfever\nGenerated note:\n[S1] Cough.\n[S2] Fever."
    assert first[2]["content"] == ('{"claims":[{"id":"S1","label":"supported"},'
                                   '{"id":"S2","label":"unsupported"}]}')
    assert second[1]["content"].startswith("Source: Plain source.\n")


def test_recipe_is_phase_10s():
    from groundwork.training import phase10_train as p10

    assert (p11.STEPS, p11.CHECKPOINTS) == (1200, (400, 600, 800, 1000, 1200))
    assert (p11.WARMUP, p11.PEAK, p11.FLOOR) == (p10.WARMUP, p10.PEAK, p10.FLOOR)
    assert p11.ROOT.as_posix() == "outputs/phase11/adapters"
