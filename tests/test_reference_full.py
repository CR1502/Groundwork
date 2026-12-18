"""Exercise checkpoint recovery without loading Qwen3."""

import hashlib
import json

import mlx.core as mx
import pytest

from groundwork.training import reference_full as full


def example_score(pair):
    return {
        "pair_sha256": hashlib.sha256(json.dumps(pair, sort_keys=True).encode()).hexdigest(),
        "mistake": pair["mistake"], "chosen": -1.0, "rejected": -2.0,
    }


def test_resume_after_interruption(tmp_path, monkeypatch):
    cache = tmp_path / "scores.json"
    pairs = [{"chosen": str(i), "mistake": "missing"} for i in range(28)]
    calls = []

    class Model:
        def eval(self):
            pass

        def freeze(self):
            pass

        def parameters(self):
            return mx.array([0])

    def score(model, tokenizer, pair):
        if len(calls) == 25:
            raise InterruptedError
        calls.append(pair)
        return example_score(pair)

    monkeypatch.setattr(full, "load", lambda *args, **kwargs: (Model(), None))
    monkeypatch.setattr(full, "score_pair", score)
    with pytest.raises(InterruptedError):
        full.compute(pairs, "original", cache, tmp_path)
    assert len(json.loads(cache.read_text())["scores"]) == 25
    with pytest.raises(ValueError, match="changed"):
        full.compute(pairs, "changed", cache, tmp_path)

    def resume(model, tokenizer, pair):
        calls.append(pair)
        return example_score(pair)

    monkeypatch.setattr(full, "score_pair", resume)
    result = full.compute(pairs, "original", cache, tmp_path)
    assert calls == pairs
    assert result["scores"] == [example_score(pair) for pair in pairs]
    monkeypatch.setattr(full, "load", lambda *args, **kwargs: pytest.fail("reloaded model"))
    assert full.compute(pairs, "original", cache, tmp_path) == result


@pytest.mark.parametrize("bad", [float("nan"), float("-inf"), 1.0])
def test_reject_invalid_scores_and_wrong_pairs(bad):
    pair = {"mistake": "rewritten"}
    score = example_score(pair)
    with pytest.raises(ValueError, match="Wrong pair"):
        full.verify([dict(pair, chosen="changed")], [score])
    with pytest.raises(ValueError, match="Invalid"):
        full.verify([pair], [dict(score, rejected=bad)])
