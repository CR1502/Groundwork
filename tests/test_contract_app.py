"""Exercise verifier contract selection and the ids-v2 check flow without loading weights."""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from groundwork import checker, cloud_model, server
from groundwork.contract import COPY_INSTRUCTIONS, COPY_V1, IDS_V2
from groundwork.schemas import NoteInput

ROOT = Path(__file__).parents[1]
PINNED = checker.verifiers()
PINS = {"adapters.safetensors": "0" * 64, "adapter_config.json": "1" * 64}
NOTE = {"source": "The patient reports cough. No fever.", "generated_note": "Cough. Cough.\nFever."}


@pytest.fixture
def post():
    with TestClient(server.app, client=("127.0.0.1", 50000),
                    base_url=f"http://127.0.0.1:{server.PORT}") as client:
        def call(body=NOTE):
            response = client.post("/api/check", content=json.dumps(body),
                                   headers={"Content-Type": "application/json"})
            return response.status_code, response.json()
        yield call


@pytest.fixture
def ids(monkeypatch):
    """Pretend an ids-v2 adapter has been pinned and select it."""
    pinned = {**checker.verifiers(), IDS_V2: checker.Release(
        Path("/nonexistent/ids"), Path("/opt/adapter-ids"), PINS, 112)}
    monkeypatch.setattr(checker, "verifiers", lambda: pinned)
    monkeypatch.setenv("GROUNDWORK_VERIFIER", IDS_V2)


def reply(*pairs):
    return json.dumps({"claims": [{"id": i, "label": label} for i, label in pairs]})


def model(monkeypatch, text, calls=None):
    def infer(note, contract=COPY_V1):
        assert contract == IDS_V2 and note.generated_note == NOTE["generated_note"]
        if calls is not None:
            calls.append(note)
        return text, 0.5
    monkeypatch.setattr(checker, "infer", infer)


def test_ids_reply_keeps_repeated_sentences_and_server_text(post, ids, monkeypatch):
    # Any order is accepted. Text and offsets come from the split, never from the model.
    model(monkeypatch, reply((3, "contradicted"), (1, "supported"), (2, "unsupported")))
    code, body = post()
    assert code == 200
    assert body == {"output": {"contract": IDS_V2, "status": "requires_review", "claims": [
        {"id": 1, "text": "Cough.", "label": "supported", "start": 0, "end": 6},
        {"id": 2, "text": "Cough.", "label": "unsupported", "start": 7, "end": 13},
        {"id": 3, "text": "Fever.", "label": "contradicted", "start": 14, "end": 20},
    ]}, "seconds": 0.5}


def test_status_is_derived_in_code(post, ids, monkeypatch):
    model(monkeypatch, reply((1, "supported"), (2, "supported"), (3, "supported")))
    code, body = post()
    assert code == 200 and body["output"]["status"] == "ok"
    assert "confidence" not in json.dumps(body)


@pytest.mark.parametrize("text", [
    reply((1, "supported"), (2, "supported")),                                   # missing id
    reply((1, "supported"), (2, "supported"), (3, "supported"), (4, "supported")),  # invented id
    reply((0, "supported"), (1, "supported"), (2, "supported")),
    reply((1, "supported"), (1, "supported"), (2, "supported"), (3, "supported")),  # duplicate
    reply((True, "supported"), (2, "supported"), (3, "supported")),
    reply((1.0, "supported"), (2, "supported"), (3, "supported")),
    reply(("1", "supported"), (2, "supported"), (3, "supported")),
    reply((1, "maybe"), (2, "supported"), (3, "supported")),
    reply((1, "Supported"), (2, "supported"), (3, "supported")),
    json.dumps({"claims": [{"id": 1, "label": "supported", "text": "Rewritten."},
                           {"id": 2, "label": "supported"}, {"id": 3, "label": "supported"}]}),
    json.dumps({"claims": [{"id": i, "label": "supported"} for i in (1, 2, 3)], "status": "ok"}),
    reply((1, "supported"), (2, "supported"), (3, "supported")) + " Done.",
    reply((1, "supported"), (2, "supported"), (3, "supported"))[:-5],
    "", "null", "[]", '{"claims": NaN}', "<think></think>",
])
def test_invalid_ids_reply_gives_no_verdict(post, ids, monkeypatch, text):
    model(monkeypatch, text)
    code, body = post()
    assert code == 422
    assert body == {"error": "The model returned an invalid response. No verdict is available."}


@pytest.mark.parametrize("note", ["Seen by Dr. Smith today. Fever.", "Cough... no fever.",
                                  "1. 2. Cough.", " ".join(["Cough."] * 21)])
def test_split_error_stops_before_the_model(post, ids, monkeypatch, note):
    monkeypatch.setattr(checker, "infer", lambda *args: pytest.fail("model called"))
    monkeypatch.setattr(checker, "load_local", lambda *args: pytest.fail("model loaded"))
    code, body = post({**NOTE, "generated_note": note})
    assert code == 422 and body["stage"] == "split"
    assert body["error"].startswith("Groundwork could not split this draft into sentences: ")
    assert "No verdict" not in body["error"]


def test_copy_v1_never_splits_and_keeps_its_shape(post, monkeypatch):
    answer = dict(status="ok", supported_claims=["Seen by Dr.", "Smith today."],
                  contradicted_claims=[], unsupported_claims=[], confidence="high")
    seen = []
    monkeypatch.setattr(checker, "infer", lambda note: (seen.append(note), (json.dumps(answer), 1))[1])
    for value in (None, COPY_V1):
        if value:
            monkeypatch.setenv("GROUNDWORK_VERIFIER", value)
        else:
            monkeypatch.delenv("GROUNDWORK_VERIFIER", raising=False)
        code, body = post({**NOTE, "generated_note": "Seen by Dr. Smith today."})
        assert code == 200 and body == {"output": answer, "seconds": 1}
    assert len(seen) == 2


@pytest.mark.parametrize("name", [IDS_V2, "copy-v3", ""])
def test_unpinned_verifier_fails_closed(post, monkeypatch, name):
    monkeypatch.setenv("GROUNDWORK_VERIFIER", name)
    for target in ("infer", "load_local", "verify_files"):
        monkeypatch.setattr(checker, target, lambda *args: pytest.fail("loader called"))
    code, body = post()
    assert code == 503 and "not available" in body["error"] and "stage" not in body


def test_partly_pinned_release_fails_closed(monkeypatch):
    partial = checker.Release(Path("/x"), Path("/y"), {"adapters.safetensors": "0" * 64}, 112)
    monkeypatch.setattr(checker, "verifiers", lambda: {**PINNED, IDS_V2: partial})
    with pytest.raises(checker.CheckError) as error:
        checker.release(IDS_V2)
    assert error.value.code == 503


def test_unpinned_release_never_reads_files(monkeypatch):
    monkeypatch.setattr(checker, "verify_files", lambda *args: pytest.fail("files read"))
    checker.load_local.cache_clear()
    for load in (checker.load_local, cloud_model.load):
        with pytest.raises(checker.CheckError) as error:
            load(IDS_V2)
        assert error.value.code == 503
    with pytest.raises(checker.CheckError):
        checker.check(json.dumps(NOTE), predictor=lambda note: pytest.fail("called"), contract=IDS_V2)


def test_worker_check_uses_its_bound_contract(ids, monkeypatch):
    monkeypatch.delenv("GROUNDWORK_VERIFIER")
    calls = []
    result = checker.check(json.dumps(NOTE), contract=IDS_V2, predictor=lambda note: (
        calls.append(note), (reply((1, "supported"), (2, "supported"), (3, "supported")), 2))[1])
    assert len(calls) == 1 and result["output"]["status"] == "ok"
    assert [c["text"] for c in result["output"]["claims"]] == ["Cough.", "Cough.", "Fever."]


class Module:
    def __init__(self):
        self.weight = SimpleNamespace(shape=(4, 3))
        self.hooks = []

    def register_forward_hook(self, hook):
        self.hooks.append(hook)


def fake_model(count):
    modules = [(f"layers.{i}.q_proj", Module()) for i in range(count)]
    weights = {}
    for name, _ in modules:
        weights[name + ".lora_a"] = SimpleNamespace(shape=(3, 8))
        weights[name + ".lora_b"] = SimpleNamespace(shape=(8, 4))
    return SimpleNamespace(named_modules=lambda: [("", Module()), *modules]), weights


def test_cloud_adapter_count_comes_from_the_registry():
    expected = checker.release(COPY_V1).lora_layers
    assert expected == 112
    cloud_model.attach(*fake_model(expected), 20.0, expected)
    for count in (expected - 1, 2):
        with pytest.raises(ValueError, match="Incomplete"):
            cloud_model.attach(*fake_model(count), 20.0, expected)
    model_, weights = fake_model(expected)
    weights["extra.lora_a"] = weights["layers.0.q_proj.lora_a"]
    with pytest.raises(ValueError, match="Incomplete"):
        cloud_model.attach(model_, weights, 20.0, expected)


@pytest.mark.parametrize("contract", [COPY_V1, IDS_V2])
def test_cloud_and_local_prompts_match(contract):
    note = NoteInput.model_validate(NOTE)
    local, cloud = Mock(), Mock()
    local.apply_chat_template.return_value = [1] * 10
    cloud.apply_chat_template.return_value = SimpleNamespace(shape=(1, 10))
    checker.prompt_tokens(local, contract, note)
    cloud_model.encode(cloud, contract, note)
    (local_chat,), local_options = local.apply_chat_template.call_args
    (cloud_chat,), cloud_options = cloud.apply_chat_template.call_args
    assert local_chat == cloud_chat
    for option in ("enable_thinking", "add_generation_prompt", "return_dict"):
        assert local_options[option] == cloud_options[option]
    if contract == COPY_V1:  # The released prompt, byte for byte.
        assert cloud_chat == [{"role": "system", "content": COPY_INSTRUCTIONS}, {"role": "user", "content":
            f"Source: {note.source}\nGenerated note: {note.generated_note}\n/no_think"}]
    else:
        assert cloud_chat[1]["content"].endswith("[1] Cough.\n[2] Cough.\n[3] Fever.\n/no_think")


@pytest.mark.parametrize("contract", [COPY_V1, IDS_V2])
def test_long_prompts_are_rejected_before_generation(monkeypatch, contract):
    import mlx_lm

    note = NoteInput.model_validate(NOTE)
    local, cloud = Mock(), Mock()
    local.apply_chat_template.return_value = [1] * 513
    cloud.apply_chat_template.return_value = SimpleNamespace(shape=(1, 513))
    monkeypatch.setattr(checker, "load_local", lambda contract: (object(), local))
    monkeypatch.setattr(mlx_lm, "generate", lambda *args, **kwargs: pytest.fail("generated"))
    for run in (lambda: checker.infer(note, contract), lambda: cloud_model.encode(cloud, contract, note)):
        with pytest.raises(checker.CheckError, match="512 tokens"):
            run()


@pytest.mark.parametrize("contract", [COPY_V1, IDS_V2])
def test_real_tokenizer_limit(contract):
    path = ROOT / "models/Qwen3-1.7B"
    if not (path / "tokenizer.json").exists():
        pytest.skip("Qwen3 tokenizer is only stored locally")
    from mlx_lm.utils import load_tokenizer

    tokenizer = load_tokenizer(path)
    short = NoteInput.model_validate(NOTE)
    assert len(checker.prompt_tokens(tokenizer, contract, short)) <= checker.MAX_PROMPT
    long = NoteInput(source="The patient reports a mild dry cough. " * 30,
                     generated_note=" ".join(["The patient reports a mild dry cough."] * 20))
    with pytest.raises(checker.CheckError, match="512 tokens"):
        checker.prompt_tokens(tokenizer, contract, long)
