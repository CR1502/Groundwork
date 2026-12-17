"""Score preference pairs without updating weights."""

import mlx.core as mx

from groundwork.training.finetune import response_token_losses


def response_log_probs(model, batch, lengths):
    """Sum the log probabilities of the assistant tokens in each row."""
    losses, _ = response_token_losses(model, batch, lengths)
    return -losses.sum(axis=1)


def dpo_loss(chosen, rejected, ref_chosen, ref_rejected, *, beta):
    """Return the mean DPO loss for a batch of paired response log probabilities."""
    if beta <= 0:
        raise ValueError("beta must be positive")
    policy_gap = chosen - rejected
    reference_gap = mx.stop_gradient(ref_chosen - ref_rejected)
    margin = beta * (policy_gap - reference_gap)
    # log(1 + exp(-margin)) is the stable form of -log(sigmoid(margin)).
    return mx.logaddexp(0.0, -margin).mean()
