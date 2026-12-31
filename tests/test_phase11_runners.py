"""Check the Phase 11 generator logic that does not need model weights. MLX is never imported."""

import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

import pytest

from groundwork import contract, contract_v4
from groundwork.contract import COPY_V1, IDS_V2, IDS_V3
from groundwork.evaluation import phase8_generate, phase11_select
from groundwork.evaluation import phase11_generate as gen

BASE = {"release", "copy-v1_v2_400_s42", "ids-v3_v4_1200_s42"}
NEW = {f"ids-v4_v4_1200_s{s}" for s in (42, 43, 44, 45, 46)}


def row(note):
    return {"input": {"source": "Cough for 2 days.", "generated_note": note}, "labels": ["supported"]}


def make_run(root, name, contract_name, **report):
    (root / name).mkdir(parents=True)
    (root / name / "train_report.json").write_text(json.dumps({"contract": contract_name, **report}))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.fixture
def no_mlx(monkeypatch):
    """Any MLX import fails, so a test that passes proves run() stopped before MLX."""
    for module in ("mlx", "mlx.core", "mlx.utils", "mlx_lm"):
        monkeypatch.setitem(sys.modules, module, None)


def selected(tmp_path, monkeypatch, steps=None, loss_steps=None):
    """Five Phase 11 runs with all checkpoints, top-level copies of each chosen step, and
    selection.json in the shape phase11_select.main writes."""
    root = tmp_path / "eleven"
    monkeypatch.setattr(gen, "ADAPTER_ROOTS", (root, tmp_path / "ten", tmp_path / "eight"))
    monkeypatch.setattr(gen, "SELECTION_FILE", tmp_path / "selection.json")
    steps = steps or {seed: 1200 for seed in gen.SEEDS}
    loss_steps = loss_steps or steps
    seeds = {}
    for seed in gen.SEEDS:
        name = f"ids-v4_v4_1200_s{seed}"
        make_run(root, name, "ids-v4", validation_loss_step=loss_steps[seed])
        for step in phase11_select.CHECKPOINTS:
            saved = root / name / "checkpoints" / str(step)
            saved.mkdir(parents=True)
            (saved / "adapters.safetensors").write_bytes(f"w{seed}-{step}".encode())
            (saved / "adapter_config.json").write_text("{}")
        for file in gen.ADAPTER_FILES:
            shutil.copyfile(root / name / "checkpoints" / str(steps[seed]) / file, root / name / file)
        seeds[str(seed)] = {"chosen_step": steps[seed], "validation_loss_step": loss_steps[seed],
                            "fully_correct": 1, "false_alarms": 0,
                            "adapter_sha256": {f: sha(root / name / f) for f in gen.ADAPTER_FILES}}
    (tmp_path / "selection.json").write_text(json.dumps({
        "rows": 625, "candidate_seed": 42, "candidate": "ids-v4_v4_1200_s42", "seeds": seeds,
        "checkpoints": {f"{s}-c{c}": {"fully_correct": 1, "false_alarms": 0}
                        for s in gen.SEEDS for c in phase11_select.CHECKPOINTS}}))
    return root


def test_only_v5_sealed_needs_flag_and_preregistration(monkeypatch, no_mlx):
    assert gen.SEALED == {"v5_sealed"}
    monkeypatch.setattr(gen, "preregistered", lambda: False)
    with pytest.raises(PermissionError):
        gen.run("release", ["v5_sealed"], sealed=True)
    monkeypatch.setattr(gen, "preregistered", lambda: True)
    with pytest.raises(PermissionError):
        gen.run("release", ["v1_test", "v5_sealed"], sealed=False)


def test_unsealed_sets_are_not_gated_and_stop_before_mlx(monkeypatch, no_mlx):
    monkeypatch.setattr(gen, "preregistered", lambda: False)
    for set_name in ("v1_test", "v1_ood", "v2_sealed", "selection"):
        with pytest.raises(FileNotFoundError):  # the missing adapter, found before any MLX import
            gen.run("no-such-run", [set_name])


def test_sealed_gate_refuses_placeholder_or_mismatched_pin(tmp_path, monkeypatch, no_mlx):
    monkeypatch.setattr(gen, "preregistered", lambda: True)
    manifest, sealed = tmp_path / "manifest.json", tmp_path / "test.jsonl"
    sealed.write_text("sealed")
    manifest.write_text(json.dumps({"files": {"sealed/test.jsonl": hashlib.sha256(b"sealed").hexdigest()}}))
    monkeypatch.setattr(gen, "MANIFEST", manifest)
    monkeypatch.setitem(gen.SETS, "v5_sealed", sealed)
    for pin in ("UNSET: pin from results/phase11_preregistration.md", "0" * 64):
        monkeypatch.setattr(gen, "MANIFEST_SHA256", pin)
        assert not gen.sealed_data_matches()
        with pytest.raises(PermissionError, match="pinned manifest"):
            gen.run("release", ["v5_sealed"], sealed=True)
    monkeypatch.setattr(gen, "MANIFEST_SHA256", sha(manifest))
    assert gen.sealed_data_matches()
    sealed.write_text("changed")  # the sealed file no longer matches the manifest's table
    assert not gen.sealed_data_matches()


def test_every_name_is_refused_before_selection_exists(tmp_path, monkeypatch, no_mlx):
    monkeypatch.setattr(gen, "SELECTION_FILE", tmp_path / "selection.json")
    monkeypatch.setattr(gen, "preregistered", lambda: True)
    monkeypatch.setattr(gen, "sealed_data_matches", lambda: True)
    assert gen.sealed_models() == set()
    # The release, the comparator and the Phase 10 candidate wait for selection too.
    for name in (*sorted(BASE), "ids-v4_v4_1200_s42", "ids-v4_v4_1200_s42-c1200",
                 "ids-v3_v4_1200_s43", "ids-v2_v2_400_s42", "ids-v3_v4_1200_s42@ids-v4"):
        with pytest.raises(PermissionError, match="not pre-registered"):
            gen.run(name, ["v5_sealed"], sealed=True)


def test_sealed_models_after_selection_without_differing_validation_loss_steps(tmp_path, monkeypatch):
    selected(tmp_path, monkeypatch)
    assert gen.sealed_models() == BASE | NEW


def test_sealed_models_add_only_differing_validation_loss_checkpoints(tmp_path, monkeypatch, no_mlx):
    steps = {42: 1000, 43: 600, 44: 1200, 45: 1200, 46: 800}
    loss = {42: 1200, 43: 600, 44: 1000, 45: 1200, 46: 1200}
    selected(tmp_path, monkeypatch, steps, loss)
    allowed = gen.sealed_models()
    assert allowed == BASE | NEW | {"ids-v4_v4_1200_s42-c1200", "ids-v4_v4_1200_s44-c1000",
                                    "ids-v4_v4_1200_s46-c1200"}
    monkeypatch.setattr(gen, "preregistered", lambda: True)
    monkeypatch.setattr(gen, "sealed_data_matches", lambda: True)
    # The chosen step under its checkpoint name, and any other step, stay closed.
    for name in ("ids-v4_v4_1200_s42-c1000", "ids-v4_v4_1200_s43-c600", "ids-v4_v4_1200_s42-c400"):
        with pytest.raises(PermissionError, match="not pre-registered"):
            gen.run(name, ["v5_sealed"], sealed=True)


@pytest.mark.parametrize("file", ["adapters.safetensors", "adapter_config.json"])
def test_gate_closes_to_every_name_when_an_adapter_hash_differs(tmp_path, monkeypatch, no_mlx, file):
    root = selected(tmp_path, monkeypatch, loss_steps={s: 800 for s in gen.SEEDS})
    assert "ids-v4_v4_1200_s44-c800" in gen.sealed_models()
    (root / "ids-v4_v4_1200_s44" / file).write_text("swapped")
    assert gen.sealed_models() == set()
    monkeypatch.setattr(gen, "preregistered", lambda: True)
    monkeypatch.setattr(gen, "sealed_data_matches", lambda: True)
    for name in ("release", "copy-v1_v2_400_s42", "ids-v3_v4_1200_s42", "ids-v4_v4_1200_s42",
                 "ids-v4_v4_1200_s44-c800"):
        with pytest.raises(PermissionError, match="not pre-registered"):
            gen.run(name, ["v5_sealed"], sealed=True)
    (root / "ids-v4_v4_1200_s44" / file).unlink()  # a missing top-level file also closes the gate
    assert gen.sealed_models() == set()


@pytest.mark.parametrize("edited", ["selection.json", "train_report.json"])
def test_gate_closes_when_validation_loss_step_disagrees_with_train_report(tmp_path, monkeypatch, edited):
    root = selected(tmp_path, monkeypatch, loss_steps={s: 800 for s in gen.SEEDS})
    assert "ids-v4_v4_1200_s45-c800" in gen.sealed_models()
    if edited == "selection.json":
        saved = json.loads((tmp_path / "selection.json").read_text())
        saved["seeds"]["45"]["validation_loss_step"] = 400  # would open s45-c400 instead
        (tmp_path / "selection.json").write_text(json.dumps(saved))
    else:
        report = root / "ids-v4_v4_1200_s45" / "train_report.json"
        report.write_text(json.dumps({"contract": "ids-v4", "validation_loss_step": 400}))
    assert gen.sealed_models() == set()


def test_gate_closes_when_the_top_level_adapter_is_not_the_chosen_checkpoint(tmp_path, monkeypatch):
    selected(tmp_path, monkeypatch)  # every top-level adapter is the step-1200 copy
    saved = json.loads((tmp_path / "selection.json").read_text())
    saved["seeds"]["43"]["chosen_step"] = 600  # the hashes still name the step-1200 files
    (tmp_path / "selection.json").write_text(json.dumps(saved))
    assert gen.sealed_models() == set()


def test_read_selection_keys_match_phase11_select_output(tmp_path, monkeypatch):
    selected(tmp_path, monkeypatch, {s: 1000 for s in gen.SEEDS}, {s: 1200 for s in gen.SEEDS})
    saved = gen.read_selection()
    assert saved["rows"] == 625 and saved["candidate_seed"] == 42
    assert saved["candidate"] == "ids-v4_v4_1200_s42"
    assert set(saved["seeds"]) == set(gen.SEEDS)
    assert saved["seeds"][43]["step"] == 1000 and saved["seeds"][43]["validation_loss_step"] == 1200
    assert saved["seeds"][43]["score"] == (1, 0)
    assert set(saved["seeds"][43]["adapter_sha256"]) == set(gen.ADAPTER_FILES)
    assert saved["checkpoints"][44, 600] == (1, 0) and len(saved["checkpoints"]) == 25
    assert gen.read_selection(tmp_path / "absent.json") is None


def test_sets_and_constants():
    assert set(gen.SETS) == {"v1_test", "v1_ood", "v2_sealed", "v5_sealed"}
    assert gen.SELECTION_SET == "selection"
    assert str(gen.SETS["v5_sealed"]) == "data/v5/sealed/test.jsonl"
    assert str(gen.SETS["v2_sealed"]) == "data/v2/sealed/test.jsonl"
    assert str(gen.ROOT) == "outputs/phase11/generations"
    assert [str(r) for r in gen.ADAPTER_ROOTS] == [
        "outputs/phase11/adapters", "outputs/phase10/adapters", "outputs/phase8/adapters"]
    assert gen.ADAPTER_ROOTS[0] == phase11_select.ROOT
    assert gen.SELECTION_FILE == phase11_select.OUTPUT
    assert gen.ADAPTER_FILES == phase11_select.FILES
    assert gen.SEEDS == phase11_select.SEEDS
    assert str(gen.PREREGISTRATION) == "results/phase11_preregistration.md"
    assert str(gen.MANIFEST) == "data/v5/manifest.json"
    assert gen.BATCH == phase8_generate.BATCH == 8 and gen.LIMIT == 512
    assert gen.IDS_V4 == contract_v4.IDS_V4 == "ids-v4"


def preregistered_hash(path):
    text = gen.PREREGISTRATION.read_text()
    found = [line for line in text.splitlines()
             if f"`{path}`" in line and re.search(r"[0-9a-f]{64}", line)]
    return re.search(r"[0-9a-f]{64}", found[0]).group(0) if found else None


def test_manifest_pin_is_a_marked_placeholder_or_matches_preregistration_and_file():
    if gen.MANIFEST_SHA256.startswith("UNSET"):
        assert not gen.sealed_data_matches()  # a placeholder can never open the sealed test
    else:
        assert gen.MANIFEST_SHA256 == preregistered_hash("data/v5/manifest.json")
        assert gen.MANIFEST_SHA256 == sha(gen.MANIFEST)


def test_model_spec_maps_release_old_runs_top_level_and_checkpoints(tmp_path, monkeypatch):
    eleven, ten, eight = tmp_path / "eleven", tmp_path / "ten", tmp_path / "eight"
    monkeypatch.setattr(gen, "ADAPTER_ROOTS", (eleven, ten, eight))
    make_run(eleven, "ids-v4_v4_1200_s42", "ids-v4")
    (eleven / "ids-v4_v4_1200_s42" / "checkpoints" / "800").mkdir(parents=True)
    make_run(ten, "ids-v3_v4_1200_s42", IDS_V3)
    make_run(eight, "copy-v1_v2_400_s42", COPY_V1)
    make_run(eight, "ids-v2_v2_400_s42", IDS_V2)
    run = eleven / "ids-v4_v4_1200_s42"
    assert gen.model_spec("ids-v4_v4_1200_s42") == (run, "ids-v4")
    assert gen.model_spec("ids-v4_v4_1200_s42-c800") == (run / "checkpoints" / "800", "ids-v4")
    assert gen.checkpoint_name(42, 800) == "ids-v4_v4_1200_s42-c800"
    assert gen.model_spec("ids-v3_v4_1200_s42") == (ten / "ids-v3_v4_1200_s42", IDS_V3)
    assert gen.model_spec("copy-v1_v2_400_s42") == (eight / "copy-v1_v2_400_s42", COPY_V1)
    assert gen.model_spec("ids-v2_v2_400_s42") == (eight / "ids-v2_v2_400_s42", IDS_V2)
    assert gen.model_spec("release") == (gen.RELEASE, COPY_V1)
    for name in ("ids-v4_v4_1200_s42-c600", "ids-v4_v4_1200_s42-c0800", "ids-v4_v4_1200_s47-c800",
                 "ids-v4_v4_1200_s47", "unknown"):
        with pytest.raises(FileNotFoundError):
            gen.model_spec(name)


def test_ids_v4_prompt_comes_from_contract_v4_and_changes_digest_and_key():
    source, note = "Cough for 2 days.", "Cough. Fever."
    assert gen.messages("ids-v4", source, note) == contract_v4.build_messages(source, note)
    assert "[S1] Cough.\n[S2] Fever." in gen.messages("ids-v4", source, note)[1]["content"]
    for name in (IDS_V3, IDS_V2, COPY_V1):
        assert gen.messages(name, source, note) == contract.build_messages(name, source, note)
    rows = [row(note)]
    assert gen.prompt_digest("ids-v4", rows) != gen.prompt_digest(IDS_V3, rows)
    identity = {"f": "1"}
    assert gen.generation_key("x", "ids-v4", identity) != gen.generation_key("x", IDS_V3, identity)
    assert gen.generation_key("x", "ids-v4", identity) == gen.generation_key("x", "ids-v4", identity)


def write_batches(directory, rows, contract_name, set_name="tiny", key="k"):
    for i in range(0, len(rows), 8):
        group = rows[i:i + 8]
        (directory / f"{set_name}_{i}.json").write_text(json.dumps(
            {"key": key, "rows": gen.digest([r["input"] for r in group]),
             "prompt": gen.prompt_digest(contract_name, group),
             "texts": [str(j) for j in range(i, i + len(group))]}))


def tiny(tmp_path, monkeypatch, rows):
    data = tmp_path / "rows.jsonl"
    data.write_text("".join(json.dumps(r) + "\n" for r in rows))
    monkeypatch.setattr(gen, "SETS", {"tiny": data})
    monkeypatch.setattr(gen, "ROOT", tmp_path / "gen")
    monkeypatch.setattr(gen, "model_spec", lambda name: (None, "ids-v4"))
    directory = tmp_path / "gen" / "model"
    directory.mkdir(parents=True)
    (directory / "timing.json").write_text(json.dumps({"key": "k"}))
    return data, directory


def test_replies_detect_stale_batches(tmp_path, monkeypatch):
    rows = [row(f"Cough {i}.") for i in range(10)]
    data, directory = tiny(tmp_path, monkeypatch, rows)
    write_batches(directory, rows, "ids-v4")
    loaded, texts = gen.replies("model", "tiny")
    assert loaded == rows and texts == [str(i) for i in range(10)]
    rows[9]["input"]["generated_note"] = "Changed."
    data.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(ValueError, match="Stale"):
        gen.replies("model", "tiny")


def test_replies_refuse_batches_made_with_another_prompt(tmp_path, monkeypatch):
    rows = [row(f"Cough {i}.") for i in range(10)]
    _, directory = tiny(tmp_path, monkeypatch, rows)
    write_batches(directory, rows, IDS_V3)  # an ids-v3 prompt can never serve an ids-v4 model
    with pytest.raises(ValueError, match="Stale"):
        gen.replies("model", "tiny")
    write_batches(directory, rows, "ids-v4")
    assert gen.replies("model", "tiny")[1][0] == "0"
    original = contract_v4.build_messages
    monkeypatch.setattr(contract_v4, "build_messages", lambda source, note: original(source + " x", note))
    with pytest.raises(ValueError, match="Stale"):
        gen.replies("model", "tiny")


def test_selection_set_is_loaded_through_phase11_select(tmp_path, monkeypatch):
    rows = [dict(row(f"Cough {i}."), case_id=f"c{i}", cell="table_B_WB") for i in range(10)]
    monkeypatch.setattr(phase11_select, "selection_rows", lambda: rows)
    assert gen.load_rows("selection") == rows
    _, directory = tiny(tmp_path, monkeypatch, [])
    write_batches(directory, rows, "ids-v4", set_name="selection")
    loaded, texts = gen.replies("model", "selection")
    assert loaded == rows and len(texts) == 10
