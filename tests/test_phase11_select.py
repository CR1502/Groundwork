"""Check Phase 11 checkpoint and candidate selection with fake replies. No model is loaded."""

import json
import sys
import types
from collections import Counter

import pytest

from groundwork.contract_v4 import sids_answer
from groundwork.evaluation import phase11_select as sel
from groundwork.training.phase8_train import sha256

LABELS = ["supported", "contradicted", "unsupported"]


def test_choose_checkpoint_rules():
    assert sel.choose_checkpoint({400: (5, 9), 600: (6, 9), 800: (4, 0)}) == 600
    assert sel.choose_checkpoint({400: (6, 3), 600: (6, 2), 800: (6, 5)}) == 600
    assert sel.choose_checkpoint({400: (6, 2), 600: (6, 2), 800: (5, 2)}) == 600
    assert sel.choose_checkpoint({1200: (6, 2), 1000: (6, 2)}) == 1200
    with pytest.raises(ValueError):
        sel.choose_checkpoint({})


def test_choose_candidate_rules():
    assert sel.choose_candidate({42: (5, 1), 43: (6, 9), 44: (4, 0)}) == 43
    assert sel.choose_candidate({42: (6, 3), 43: (6, 2), 44: (6, 5)}) == 43
    assert sel.choose_candidate({44: (6, 2), 43: (6, 2), 42: (5, 0)}) == 43
    with pytest.raises(ValueError):
        sel.choose_candidate({})


def test_selection_rows_are_the_625_unfamiliar_notes_in_file_order():
    rows = sel.selection_rows()
    assert len(rows) == 625
    counts = Counter((row["case_id"].split("-")[0], row["cell"]) for row in rows)
    assert counts == {("v3", "numbered_B_WB"): 125, ("v3", "table_B_WB"): 125,
                      ("v4", "paren_list_B_WB"): 125, ("v4", "problem_list_B_WB"): 125,
                      ("v4", "shorthand_B_WB"): 125}
    assert all(row["case_id"].startswith("v3") for row in rows[:250])
    assert all(row["case_id"].startswith("v4") for row in rows[250:])
    assert len({row["case_id"] for row in rows}) == 625


def test_score_counts_like_the_final_scoring_and_ignores_invalid_replies():
    def row(labels):
        return {"case_id": "x", "cell": "c", "input": {"source": "s", "generated_note": "Cough. Fever. Rash."},
                "labels": labels}
    rows = [row(LABELS), row(LABELS), row(LABELS), row(["supported"] * 3)]
    texts = [sids_answer(LABELS),                                   # correct
             sids_answer(["unsupported", "contradicted", "unsupported"]),  # one false alarm
             "garbage",                                              # invalid: no false alarm
             sids_answer(["supported", "supported", "contradicted"])]  # one false alarm
    assert sel.score(rows, texts) == (1, 2)
    with pytest.raises(ValueError):
        sel.score(rows, texts[:2])


# ---- main() with fake replies and a temporary root -----------------------------------

def tiny_rows(count=4):
    return [{"case_id": f"r{i}", "cell": "c", "input": {"source": "s", "generated_note": "Cough. Fever. Rash."},
             "labels": LABELS} for i in range(count)]


@pytest.fixture
def run(tmp_path, monkeypatch):
    rows = tiny_rows()
    monkeypatch.setattr(sel, "selection_rows", lambda: rows)
    root = tmp_path / "adapters"
    for seed in sel.SEEDS:
        directory = root / f"ids-v4_v4_1200_s{seed}"
        for step in sel.CHECKPOINTS:
            saved = directory / "checkpoints" / str(step)
            saved.mkdir(parents=True)
            (saved / "adapters.safetensors").write_bytes(f"w{seed}-{step}".encode())
            (saved / "adapter_config.json").write_text("{}")
        (directory / "train_report.json").write_text(json.dumps({"validation_loss_step": 800}))
    good, bad = sids_answer(LABELS), sids_answer(["unsupported"] * 3)
    # seed -> step -> number of correct notes; seed 43 is best at step 600, seed 42 ties at 1000.
    correct = {(s, c): 1 for s in sel.SEEDS for c in sel.CHECKPOINTS}
    correct.update({(42, 1000): 3, (43, 600): 3, (44, 400): 2})
    missing = set()

    def fake_replies(name, set_name):
        assert set_name == "selection"
        seed, step = name.removeprefix("ids-v4_v4_1200_s").split("-c")
        if name in missing:
            raise FileNotFoundError(name)
        n = correct[int(seed), int(step)]
        return rows, [good] * n + [bad] * (len(rows) - n)

    fake = types.ModuleType("groundwork.evaluation.phase11_generate")
    fake.replies = fake_replies
    fake.model_spec = lambda name: (None, "ids-v4")
    monkeypatch.setitem(sys.modules, "groundwork.evaluation.phase11_generate", fake)
    return root, tmp_path / "out" / "selection.json", missing


def test_main_chooses_copies_and_records(run):
    root, output, _ = run
    result = sel.main(root, output)
    assert result["candidate_seed"] == 42 and result["candidate"] == "ids-v4_v4_1200_s42"
    # Seeds 42 and 43 both reach 3 correct with 1 false alarm: the lower seed wins.
    assert result["seeds"]["42"]["chosen_step"] == 1000
    assert result["seeds"]["43"]["chosen_step"] == 600
    assert result["seeds"]["44"]["chosen_step"] == 400
    assert result["seeds"]["45"]["chosen_step"] == 1200      # all tied: the later step
    assert result["seeds"]["42"]["validation_loss_step"] == 800
    assert result["checkpoints"]["42-c1000"] == {"fully_correct": 3, "false_alarms": 1}
    assert len(result["checkpoints"]) == 25 and result["rows"] == 4
    directory = root / "ids-v4_v4_1200_s42"
    for file in sel.FILES:
        assert (directory / file).read_bytes() == (directory / "checkpoints" / "1000" / file).read_bytes()
        assert result["seeds"]["42"]["adapter_sha256"][file] == sha256(directory / file)
    assert json.loads(output.read_text()) == result


def test_main_refuses_when_one_checkpoint_has_no_replies_and_writes_nothing(run):
    root, output, missing = run
    missing.add("ids-v4_v4_1200_s46-c1200")
    with pytest.raises(FileNotFoundError):
        sel.main(root, output)
    assert not output.exists()
    assert not (root / "ids-v4_v4_1200_s42" / "adapters.safetensors").exists()


def test_main_refuses_replies_for_other_rows_and_existing_top_level_files(run, monkeypatch):
    root, output, _ = run
    (root / "ids-v4_v4_1200_s44" / "adapters.safetensors").write_bytes(b"old")
    with pytest.raises(FileExistsError):
        sel.main(root, output)
    assert not output.exists()
    for seed in sel.SEEDS:
        for file in sel.FILES:
            assert (root / f"ids-v4_v4_1200_s{seed}" / file).exists() == (
                seed == 44 and file == "adapters.safetensors")
    monkeypatch.setattr(sel, "selection_rows", lambda: tiny_rows(5))
    with pytest.raises(ValueError, match="selection set"):
        sel.main(root, output)


def test_main_refuses_an_existing_selection_before_any_copy(run):
    root, output, _ = run
    output.parent.mkdir(parents=True)
    output.write_text("{}")
    with pytest.raises(FileExistsError):
        sel.main(root, output)
    assert output.read_text() == "{}"
    for seed in sel.SEEDS:
        for file in sel.FILES:
            assert not (root / f"ids-v4_v4_1200_s{seed}" / file).exists()
