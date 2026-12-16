"""Check conversation formatting and separation of the training split."""

import json

import pytest
from pydantic import ValidationError

from groundwork.training.prepare import (
    make_conversation,
    prepare_training_data,
    prepare_validation_data,
)


@pytest.fixture
def row():
    return {
        "patient_id": "patient-0001",
        "input": {"source": "No fever.", "generated_note": "Fever."},
        "output": {
            "status": "requires_review",
            "unsupported_claims": [],
            "contradicted_claims": [{"claim": "Fever.", "source_says": "No fever."}],
            "supported_claims": [],
            "confidence": "high",
        },
    }


def test_conversation_keeps_answer_separate(row):
    conversation = make_conversation(row)
    system, user, assistant = conversation["messages"]
    assert system["role"] == "system"
    assert user == {"role": "user", "content": "Source: No fever.\nGenerated note: Fever."}
    assert assistant["role"] == "assistant"
    assert json.loads(assistant["content"]) == row["output"]
    assert row["patient_id"] not in json.dumps(conversation)


def test_only_training_rows_are_converted_once(tmp_path, row):
    (tmp_path / "train.jsonl").write_text(json.dumps(row) + "\n")
    (tmp_path / "validation.jsonl").write_text("excluded")
    (tmp_path / "test.jsonl").write_text("excluded")
    prepare_training_data(tmp_path)
    prepare_training_data(tmp_path)
    lines = (tmp_path / "train_sft.jsonl").read_text().splitlines()
    assert [json.loads(line) for line in lines] == [make_conversation(row)]


def test_inconsistent_status_rejected(row):
    row["output"]["status"] = "ok"
    with pytest.raises(ValidationError, match="requires_review"):
        make_conversation(row)


def test_validation_stays_separate(tmp_path, row):
    (tmp_path / "validation.jsonl").write_text(json.dumps(row) + "\n")
    train = tmp_path / "train_sft.jsonl"
    train.write_text("unchanged")
    prepare_validation_data(tmp_path)
    assert train.read_text() == "unchanged"
    assert json.loads((tmp_path / "validation_sft.jsonl").read_text()) == make_conversation(row)


def test_loss_ignores_prompt_and_padding():
    import mlx.core as mx

    from groundwork.training.finetune import response_loss

    # All targets are token 0. Positions 2 and 3 are the response.
    batch = mx.array([[0, 0, 0, 0, 0]])
    lengths = mx.array([[2, 4]])
    right = [10.0, 0.0]
    wrong = [0.0, 10.0]

    def score(predictions):
        logits = mx.array([predictions])
        loss, count = response_loss(lambda inputs: logits, batch, lengths)
        assert count.item() == 2
        return loss.item()

    baseline = score([right, right, right, right])
    assert score([wrong, right, right, wrong]) == pytest.approx(baseline)
    assert score([right, wrong, right, right]) > baseline
    assert score([right, right, wrong, right]) > baseline


def test_validation_loss_weights_each_response_token_equally(monkeypatch):
    from unittest.mock import Mock

    import mlx.core as mx

    from groundwork.training import prototype

    model = Mock()
    batches = [(mx.array(1.0), mx.array(3)), (mx.array(3.0), mx.array(1))]
    monkeypatch.setattr(prototype, "response_loss", lambda model, loss, count: (loss, count))
    assert prototype.validation_loss(model, batches) == pytest.approx(1.5)
    model.eval.assert_called_once()
    model.train.assert_called_once()


def test_prototype_preserves_existing_report(tmp_path, monkeypatch):
    from groundwork.training import prototype

    report = tmp_path / "results.json"
    report.write_text("previous run")
    monkeypatch.setattr(prototype, "REPORT", report)
    with pytest.raises(FileExistsError):
        prototype.run()
    assert report.read_text() == "previous run"


def test_extended_adapter_has_separate_directory():
    from groundwork.training.prototype import ADAPTERS, adapter_directory

    assert adapter_directory(20) == ADAPTERS
    assert adapter_directory(200) == ADAPTERS.parent / "smollm2_200"


def test_qwen_disables_thinking_without_changing_shared_messages(row):
    from unittest.mock import Mock

    from groundwork.training.finetune import qwen_tokens

    messages = make_conversation(row)["messages"]
    tokenizer = Mock()
    for generation in (True, False):
        chat = messages[:-1] if generation else messages
        qwen_tokens(tokenizer, chat, add_generation_prompt=generation)
        call = tokenizer.apply_chat_template.call_args
        assert call.kwargs["enable_thinking"] is False
        assert call.kwargs["add_generation_prompt"] is generation
        assert call.args[0][1]["content"] == messages[1]["content"] + "\n/no_think"
    assert messages == make_conversation(row)["messages"]


def test_qwen_rejects_mismatched_prompt_tokens(row):
    from unittest.mock import Mock

    from groundwork.training.finetune import QwenDataset

    tokenizer = Mock()
    tokenizer.apply_chat_template.side_effect = [[1, 2], [1, 3, 4]]
    chat = make_conversation(row)
    dataset = QwenDataset([chat], tokenizer, mask_prompt=True)
    with pytest.raises(ValueError, match="prompts differ"):
        dataset.process(chat)


def test_local_qwen_masks_empty_thinking_block(row):
    from mlx_lm.utils import load_tokenizer

    from groundwork.training.finetune import MODELS, QwenDataset

    path = MODELS["qwen3"]
    if not (path / "tokenizer.json").exists():
        pytest.skip("Qwen3 tokenizer is only stored locally")
    tokenizer = load_tokenizer(path)
    chat = make_conversation(row)
    dataset = QwenDataset([chat], tokenizer, mask_prompt=True)
    tokens, start = dataset.process(chat)
    prompt = tokenizer.decode(tokens[:start])
    assert prompt.count("/no_think") == 1
    assert prompt.endswith("<think>\n\n</think>\n\n")
    assert tokenizer.decode(tokens[start:]) == chat["messages"][-1]["content"] + "<|im_end|>\n"


def test_qwen_run_keeps_smollm2_outputs_separate(tmp_path, monkeypatch):
    from groundwork.training import prototype

    monkeypatch.setattr(prototype, "ADAPTERS", tmp_path / "smollm2")
    monkeypatch.setattr(prototype, "REPORT", tmp_path / "smollm2_prototype.json")
    assert prototype.adapter_directory(200, "qwen3") == tmp_path / "qwen3_200"
    report = tmp_path / "qwen3_prototype_200.json"
    report.write_text("previous run")
    with pytest.raises(FileExistsError):
        prototype.run(200, "qwen3")
    assert report.read_text() == "previous run"
