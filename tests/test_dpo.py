"""Check response scoring and DPO against hand-calculated examples."""

import math

import mlx.core as mx
import pytest

from groundwork.training.dpo import dpo_loss, response_log_probs


def test_response_log_probs_sum_only_answer_tokens_per_row():
    batch = mx.array([[0, 0, 1, 0, 0], [0, 0, 0, 1, 0]])
    lengths = mx.array([[2, 4], [3, 4]])
    # Token 1 has probability 3/4 and token 0 has probability 1/4.
    logits = mx.array([[[0.0, math.log(3)]] * 4] * 2)
    scores = response_log_probs(lambda inputs: logits, batch, lengths)
    assert scores.tolist() == pytest.approx([math.log(0.75 * 0.25), math.log(0.75)])


@pytest.mark.parametrize("gap_change, expected", [
    (-2, 1.31326169), (0, math.log(2)), (2, 0.31326169),
])
def test_loss_tracks_change_in_preference(gap_change, expected):
    chosen = mx.array([-5.0 + gap_change])
    rejected = mx.array([-8.0])
    loss = dpo_loss(chosen, rejected, mx.array([-5.0]), rejected, beta=0.5)
    assert loss.item() == pytest.approx(expected)


def test_extreme_margins_are_finite_and_averaged():
    a = mx.array([-1001.0, -1.0])
    b = mx.array([-1.0, -1001.0])
    assert dpo_loss(a, b, b, b, beta=1).item() == pytest.approx(500)


def test_only_policy_scores_receive_gradients():
    def loss(scores):
        return dpo_loss(*[scores[i] for i in range(4)], beta=0.2)

    gradients = mx.grad(loss)(mx.array([-2.0, -3.0, -2.0, -3.0]))
    assert gradients.tolist() == pytest.approx([-0.1, 0.1, 0, 0])


def test_beta_must_be_positive():
    scores = mx.array([-1.0])
    with pytest.raises(ValueError, match="beta"):
        dpo_loss(scores, scores, scores, scores, beta=0)
