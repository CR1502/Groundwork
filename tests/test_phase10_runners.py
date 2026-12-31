"""Check the Phase 10 generator logic that does not need model weights."""

import json

import pytest

from groundwork.contract import COPY_V1, IDS_V2
from groundwork.evaluation import phase10_generate as gen
from groundwork.evaluation import phase8_generate


def row(note):
    return {"input": {"source": "Cough for 2 days.", "generated_note": note}, "labels": ["supported"]}


def make_run(root, name, contract):
    (root / name).mkdir(parents=True)
    (root / name / "train_report.json").write_text(json.dumps({"contract": contract}))


def test_only_v4_sealed_needs_flag_and_preregistration(monkeypatch):
    assert gen.SEALED == {"v4_sealed"}
    monkeypatch.setattr(gen, "preregistered", lambda: False)
    with pytest.raises(PermissionError):
        gen.run("release", ["v4_sealed"], sealed=True)
    monkeypatch.setattr(gen, "preregistered", lambda: True)
    with pytest.raises(PermissionError):
        gen.run("release", ["v1_test", "v4_sealed"], sealed=False)
    # The opened sealed sets pass the gate (they stop later, at the missing MLX or adapter).
    monkeypatch.setattr(gen, "preregistered", lambda: False)
    for name in ("v2_sealed", "v3_sealed"):
        try:
            gen.run("no-such-run", [name])
        except PermissionError:
            pytest.fail(f"{name} must not be gated")
        except Exception:
            pass


def test_sealed_gate_refuses_placeholder_or_mismatched_pin_before_mlx(tmp_path, monkeypatch):
    import hashlib
    monkeypatch.setattr(gen, "preregistered", lambda: True)
    manifest, sealed = tmp_path / "manifest.json", tmp_path / "test.jsonl"
    sealed.write_text("sealed")
    manifest.write_text(json.dumps({"files": {"sealed/test.jsonl": hashlib.sha256(b"sealed").hexdigest()}}))
    monkeypatch.setattr(gen, "MANIFEST", manifest)
    monkeypatch.setitem(gen.SETS, "v4_sealed", sealed)
    for pin in ("UNSET: pin from results/phase10_preregistration.md", "0" * 64):
        monkeypatch.setattr(gen, "MANIFEST_SHA256", pin)
        assert not gen.sealed_data_matches()
        with pytest.raises(PermissionError, match="pinned manifest"):
            gen.run("release", ["v4_sealed"], sealed=True)
    monkeypatch.setattr(gen, "MANIFEST_SHA256", hashlib.sha256(manifest.read_bytes()).hexdigest())
    assert gen.sealed_data_matches()
    sealed.write_text("changed")  # sealed file no longer matches the manifest's table
    assert not gen.sealed_data_matches()


def test_sealed_test_opens_only_for_the_nine_preregistered_models(monkeypatch):
    from groundwork.evaluation import phase10
    assert gen.SEALED_MODELS == {
        "release", "copy-v1_v2_400_s42", "ids-v2_v3_400_s42", "ids-v2_v3_400_s42@ids-v3",
        *(f"ids-v3_v4_1200_s{s}" for s in (42, 43, 44, 45, 46))}
    assert gen.SEALED_MODELS == set(phase10.MODELS) - {phase10.PHASE8_CANDIDATE}
    monkeypatch.setattr(gen, "preregistered", lambda: True)
    monkeypatch.setattr(gen, "sealed_data_matches", lambda: True)
    for name in ("ids-v3_v4_1200_s47", "ids-v3_v4_1200_s42@copy-v1", "ids-v2_v2_400_s42"):
        with pytest.raises(PermissionError, match="not pre-registered"):
            gen.run(name, ["v4_sealed"], sealed=True)
    # Unsealed sets are not limited (this stops later, at the missing adapter).
    with pytest.raises(FileNotFoundError):
        gen.run("ids-v3_v4_1200_s47", ["v3_dev"])


def test_sets_and_constants():
    assert set(gen.SETS) == {"v1_test", "v1_ood", "v4_validation", "v3_dev", "v3_dev_style",
                             "v3_sealed", "v2_sealed", "v4_sealed"}
    assert str(gen.SETS["v4_validation"]) == "data/v4/validation.jsonl"
    assert str(gen.SETS["v4_sealed"]) == "data/v4/sealed/test.jsonl"
    assert str(gen.ROOT) == "outputs/phase10/generations"
    assert [str(r) for r in gen.ADAPTER_ROOTS] == [
        "outputs/phase10/adapters", "outputs/phase9/adapters", "outputs/phase8/adapters"]
    assert str(gen.PREREGISTRATION) == "results/phase10_preregistration.md"
    assert gen.BATCH == phase8_generate.BATCH == 8 and gen.LIMIT == 512


def test_model_spec_prefers_newest_root_and_maps_release(tmp_path, monkeypatch):
    ten, nine, eight = tmp_path / "ten", tmp_path / "nine", tmp_path / "eight"
    monkeypatch.setattr(gen, "ADAPTER_ROOTS", (ten, nine, eight))
    make_run(ten, "both", "ids-v3")
    make_run(nine, "both", IDS_V2)
    make_run(nine, "mid", IDS_V2)
    make_run(eight, "old", COPY_V1)
    assert gen.model_spec("both") == (ten / "both", "ids-v3")
    assert gen.model_spec("mid") == (nine / "mid", IDS_V2)
    assert gen.model_spec("old") == (eight / "old", COPY_V1)
    assert gen.model_spec("release") == (gen.RELEASE, COPY_V1)
    with pytest.raises(FileNotFoundError):
        gen.model_spec("unknown")


def test_model_spec_runs_an_adapter_with_another_contract(tmp_path, monkeypatch):
    nine = tmp_path / "nine"
    monkeypatch.setattr(gen, "ADAPTER_ROOTS", (tmp_path / "ten", nine))
    make_run(nine, "ids-v2_v3_400_s42", IDS_V2)
    assert gen.model_spec("ids-v2_v3_400_s42@ids-v3") == (nine / "ids-v2_v3_400_s42", "ids-v3")
    assert gen.model_spec("ids-v2_v3_400_s42")[1] == IDS_V2
    with pytest.raises(ValueError):
        gen.model_spec("ids-v2_v3_400_s42@made-up")
    with pytest.raises(FileNotFoundError):
        gen.model_spec("missing@ids-v3")


def test_override_replies_have_their_own_safe_directory():
    assert gen.directory_name("ids-v2_v3_400_s42@ids-v3") == "ids-v2_v3_400_s42_as_ids-v3"
    assert "@" not in gen.directory_name("a@b")
    assert gen.directory_name("release") == "release"


def test_generation_key_separates_contracts_and_files():
    identity = {"f": "1"}
    assert gen.generation_key("x", "ids-v2", identity) != gen.generation_key("x@ids-v3", "ids-v3", identity)
    assert gen.generation_key("x", "ids-v2", identity) != gen.generation_key("x", "ids-v3", identity)
    assert gen.generation_key("x", "ids-v2", identity) != gen.generation_key("x", "ids-v2", {"f": "2"})
    assert gen.generation_key("x", "ids-v2", identity) == gen.generation_key("x", "ids-v2", identity)


def write_batches(directory, rows, contract, key="k"):
    for i in (0, 8):
        group = rows[i:i + 8]
        (directory / f"tiny_{i}.json").write_text(json.dumps(
            {"key": key, "rows": gen.digest([r["input"] for r in group]),
             "prompt": gen.prompt_digest(contract, group),
             "texts": [str(j) for j in range(i, i + len(group))]}))


def test_replies_detect_stale_batches_and_use_the_override_directory(tmp_path, monkeypatch):
    rows = [row(f"Cough {i}.") for i in range(10)]
    data = tmp_path / "rows.jsonl"
    data.write_text("".join(json.dumps(r) + "\n" for r in rows))
    monkeypatch.setattr(gen, "SETS", {"tiny": data})
    monkeypatch.setattr(gen, "ROOT", tmp_path / "gen")
    monkeypatch.setattr(gen, "model_spec", lambda name: (None, "ids-v3"))
    directory = tmp_path / "gen" / "model_as_ids-v3"
    directory.mkdir(parents=True)
    (directory / "timing.json").write_text(json.dumps({"key": "k"}))
    write_batches(directory, rows, "ids-v3")
    loaded, texts = gen.replies("model@ids-v3", "tiny")
    assert loaded == rows and texts == [str(i) for i in range(10)]
    with pytest.raises(FileNotFoundError):  # the plain name never reads the override's batches
        gen.replies("model", "tiny")

    rows[9]["input"]["generated_note"] = "Changed."
    data.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(ValueError, match="Stale"):
        gen.replies("model@ids-v3", "tiny")


def test_replies_detect_a_changed_prompt(tmp_path, monkeypatch):
    rows = [row(f"Cough {i}.") for i in range(10)]
    data = tmp_path / "rows.jsonl"
    data.write_text("".join(json.dumps(r) + "\n" for r in rows))
    monkeypatch.setattr(gen, "SETS", {"tiny": data})
    monkeypatch.setattr(gen, "ROOT", tmp_path / "gen")
    directory = tmp_path / "gen" / "model"
    directory.mkdir(parents=True)
    (directory / "timing.json").write_text(json.dumps({"key": "k"}))
    monkeypatch.setattr(gen, "model_spec", lambda name: (None, "ids-v3"))
    write_batches(directory, rows, "ids-v3")
    assert gen.replies("model", "tiny")[1][0] == "0"
    # The prompt builder changes after the batches were saved (for example the normaliser).
    original = gen.build_messages
    monkeypatch.setattr(gen, "build_messages",
                        lambda contract, source, note: original(contract, source + " x", note))
    with pytest.raises(ValueError, match="Stale"):
        gen.replies("model", "tiny")
    # A batch saved before prompt digests existed is also refused.
    monkeypatch.setattr(gen, "build_messages", original)
    saved = json.loads((directory / "tiny_0.json").read_text())
    del saved["prompt"]
    (directory / "tiny_0.json").write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="Stale"):
        gen.replies("model", "tiny")
