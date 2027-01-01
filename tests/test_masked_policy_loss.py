"""The policy loss over the legal moves only (`--mask-illegal`).

The search softmaxes the logits over the legal moves, so a net trained with the
softmax over every output pays for something play never uses. What these tests
protect: the masked loss is the cross-entropy over exactly the legal moves, it
ignores what the net says about illegal ones, and padding never produces a NaN.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from chessbot.train_supervised import sparse_losses


def batch():
    torch.manual_seed(0)
    logits = torch.randn(3, 50)
    wdl_logits = torch.randn(3, 3)
    # Three positions with 4, 2 and 1 legal moves, padded with index 0 and p 0.
    idx = torch.tensor([[5, 9, 17, 33], [2, 40, 0, 0], [7, 0, 0, 0]])
    p = torch.tensor([[0.5, 0.0, 0.25, 0.25], [0.9, 0.1, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]])
    wdl = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    return logits, wdl_logits, idx, p, wdl


def test_masked_loss_is_cross_entropy_over_the_legal_moves() -> None:
    logits, wl, idx, p, wdl = batch()
    got, _ = sparse_losses(logits, wl, idx, p, wdl, mask_illegal=True)
    want = 0.0
    for row, n in enumerate([4, 2, 1]):
        logp = F.log_softmax(logits[row, idx[row, :n]], dim=-1)
        want += -(p[row, :n] * logp).sum()
    assert torch.isfinite(got)
    assert abs(got.item() - want.item() / 3) < 1e-5


def test_masked_loss_ignores_illegal_logits_and_the_plain_one_does_not() -> None:
    logits, wl, idx, p, wdl = batch()
    moved = logits.clone()
    moved[:, 45] += 8.0  # index 45 is legal nowhere
    masked = [sparse_losses(x, wl, idx, p, wdl, mask_illegal=True)[0].item() for x in (logits, moved)]
    plain = [sparse_losses(x, wl, idx, p, wdl)[0].item() for x in (logits, moved)]
    assert abs(masked[0] - masked[1]) < 1e-6
    assert plain[1] > plain[0] + 1.0


def test_masked_loss_is_never_above_the_plain_one_and_has_gradients() -> None:
    logits, wl, idx, p, wdl = batch()
    logits.requires_grad_(True)
    masked, value_m = sparse_losses(logits, wl, idx, p, wdl, mask_illegal=True)
    plain, value_p = sparse_losses(logits, wl, idx, p, wdl)
    assert masked.item() <= plain.item()
    assert value_m.item() == value_p.item()
    masked.backward()
    assert torch.isfinite(logits.grad).all()
    assert logits.grad[:, 45].abs().sum() == 0  # nothing flows to an illegal move
    assert logits.grad[2].abs().sum() < 1e-6    # one legal move: nothing to learn
