"""Check frozen reference scoring with a tiny fake tokenizer and model."""

import math

import mlx.core as mx
import pytest

from groundwork.training.reference import score_pair


class Tokenizer:
    eos_token = "!"

    def apply_chat_template(self, messages, *, add_generation_prompt, **kwargs):
        if add_generation_prompt:
            return [0, 1]
        return [0, 1] + [0] * (len(messages[-1]["content"]) + 2)

    def decode(self, tokens):
        return "x" * (len(tokens) - 2) + "!\n"


def test_reference_scores_both_answers_and_tracks_pair_identity():
    def model(inputs):
        return mx.zeros((*inputs.shape, 2))

    pair = {"prompt": [], "chosen": "x", "rejected": "xx", "mistake": "rewritten"}
    scores = score_pair(model, Tokenizer(), pair)
    assert scores["chosen"] == pytest.approx(-3 * math.log(2))
    assert scores["rejected"] == pytest.approx(-4 * math.log(2))
    changed = score_pair(model, Tokenizer(), dict(pair, rejected="xxx"))
    assert changed["pair_sha256"] != scores["pair_sha256"]


def test_wrong_response_boundary_stops_scoring():
    pair = {"prompt": [], "chosen": "y", "rejected": "xx", "mistake": "rewritten"}
    with pytest.raises(ValueError, match="boundary"):
        score_pair(None, Tokenizer(), pair)
