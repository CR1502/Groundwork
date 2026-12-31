"""Check the Phase 10 schedule, checkpoint selection, validation order and run guards.

None of these tests loads the Qwen model.
"""

import json

import pytest

from groundwork.training import phase10_train as p10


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
    monkeypatch.setitem(p10.DATA, "v4", (train, valid))
    return train, valid


def test_schedule_warms_up_then_decays():
    rate = p10.schedule()
    assert float(rate(0)) == 0
    assert float(rate(25)) == pytest.approx(0.00005)
    assert float(rate(50)) == pytest.approx(0.0001)
    assert float(rate(1200)) == pytest.approx(0.00001)
    values = [float(rate(i)) for i in range(50, 1201)]
    assert all(a > b for a, b in zip(values, values[1:]))


def test_select_takes_lowest_and_ties_go_to_the_later_step():
    assert p10.select({400: .03, 600: .02, 800: .02}) == 800
    assert p10.select({400: .01, 600: .02, 800: .02}) == 400
    with pytest.raises(ValueError):
        p10.select({})


def test_whole_set_batches_cover_every_row_once_in_file_order():
    import mlx.core as mx

    dataset = [(list(range(1, n + 1)), 2) for n in (70, 5, 600, 33)]
    batches = list(p10.whole_set_batches(dataset, 512))
    assert [b.shape for b, _ in batches] == [(1, 97), (1, 33), (1, 512), (1, 65)]
    assert [l.tolist() for _, l in batches] == [[[2, 70]], [[2, 5]], [[2, 512]], [[2, 33]]]
    assert mx.array_equal(batches[0][0][0, :70], mx.array(list(range(1, 71)), dtype=mx.int32))


def test_missing_data_file_is_refused_and_leaves_nothing(tmp_path, monkeypatch):
    monkeypatch.setitem(p10.DATA, "v4", (tmp_path / "a.jsonl", tmp_path / "b.jsonl"))
    with pytest.raises(FileNotFoundError):
        p10.train("ids-v3", 42, tmp_path / "runs")
    assert not (tmp_path / "runs").exists()


def test_existing_run_directory_is_refused(data, tmp_path):
    (tmp_path / "runs" / "ids-v3_v4_1200_s42").mkdir(parents=True)
    with pytest.raises(FileExistsError):
        p10.train("ids-v3", 42, tmp_path / "runs")


def test_unknown_contract_is_refused(data, tmp_path):
    with pytest.raises(ValueError):
        p10.train("ids-v9", 42, tmp_path / "runs")


def test_ids_v3_conversation_file_uses_normalised_sources(data, tmp_path):
    from groundwork.training.phase8_train import write_conversations

    out = tmp_path / "conv.jsonl"
    assert write_conversations(data[0], out, "ids-v3") == 2  # the "mixed" row is dropped
    first, second = [json.loads(line)["messages"] for line in out.read_text().splitlines()]
    assert first[1]["content"].startswith("Source: cough\nfever\nGenerated note:")
    assert second[1]["content"].startswith("Source: Plain source.\n")
    write_conversations(data[0], tmp_path / "v2.jsonl", "ids-v2")
    assert "Source: 1. cough\\n2. fever" in (tmp_path / "v2.jsonl").read_text()
