"""ICLR 2021 Trusted Multi-View Classification, with optional missing views."""

import math

import torch
from torch.nn import functional as F


def _loss(alpha, targets, epoch):
    """Per-sample, per-opinion expected CE and annealed Dirichlet KL."""
    target_alpha = alpha.gather(-1, targets)
    ce = alpha.sum(-1).digamma() - target_alpha.squeeze(-1).digamma()
    # The correct class is reset to the uniform prior for the KL term only.
    adjusted = alpha.scatter(-1, targets, 1.0)
    total = adjusted.sum(-1)
    kl = total.lgamma() - adjusted.lgamma().sum(-1) - math.lgamma(alpha.size(-1))
    kl = kl + (
        (adjusted - 1) * (adjusted.digamma() - total.digamma().unsqueeze(-1))
    ).sum(-1)
    return ce + min(1.0, epoch / 50.0) * kl


def forward(logits, hidden, mask, y, epoch, training, extra=None):
    """Use raw classifier logits [batch, views, classes] and a binary view mask.

    Epochs start at 1. Each sample must contain at least one observed view.
    The shared harness supplies hidden and extra, which TMC does not require.
    """
    k = logits.size(-1)
    evidence = F.softplus(logits).masked_fill(mask.unsqueeze(-1) == 0, 0)
    # Dempster's rule yields e12 = e1 + e2 + e1*e2/K. Thus (1 + e/K)
    # multiplies across views. Zero evidence is the neutral element.
    fused = 1 + k * torch.expm1(torch.log1p(evidence / k).sum(1))
    probs = fused / fused.sum(-1, keepdim=True)
    if not training:
        return probs, None
    opinions = torch.cat((1 + evidence, fused.unsqueeze(1)), dim=1)
    targets = y[:, None, None].expand(-1, opinions.size(1), 1)
    terms = _loss(opinions, targets, epoch)
    # Sum the observed single-view losses plus one joint loss per sample.
    return probs, ((terms[:, :-1] * mask).sum(1) + terms[:, -1]).mean()
