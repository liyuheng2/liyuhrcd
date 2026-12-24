"""CoRiM, following Z-yolo/CoRiM-main's public latefusion_fw implementation.

Each sample has at least one valid modality and two classes (checked upstream).
The paper describes a different fusion rule. See README.md for the distinction.
"""

import torch
from torch.nn import functional as F


EPS = 1e-8


def _risk(z, view_p, w, valid, gamma):
    """Return the per-example risk in the reference implementation."""
    mixed = (z * w.unsqueeze(-1)).sum(1)
    p = mixed.softmax(-1)
    entropy = -(p * p.clamp_min(EPS).log()).sum(-1)
    top = p.topk(2, dim=-1).values
    inverse_margin = (top[:, 0] - top[:, 1] + EPS).reciprocal()
    energy = -torch.logsumexp(mixed, -1)
    q = p.unsqueeze(1).clamp(EPS, 1.0)
    log_middle = ((view_p + q) * 0.5).clamp(EPS, 1.0).log()
    js = 0.5 * (
        (view_p * (view_p.log() - log_middle)).sum(-1)
        + (q * (q.log() - log_middle)).sum(-1)
    )
    conflict = (js * valid).sum(1) / valid.sum(1)
    return entropy + 0.5 * inverse_margin + gamma * conflict + 0.2 * energy


@torch.inference_mode(False)
@torch.enable_grad()
def weights(logits, mask, training):
    """Optimize only the simplex weights, including during unlabelled evaluation."""
    z = logits.detach()
    if z.is_inference():
        z = z.clone()
    valid = mask.to(z.dtype).detach()
    if valid.is_inference():
        valid = valid.clone()
    gamma = 0.5 if training else 0.3  # train_fw.py and test_fw.py defaults
    # Reference temperatures start at 1 and have no path to the outer loss.
    view_p = (z / (1.0 + 1e-6)).softmax(-1).clamp(EPS, 1.0)
    w = valid / valid.sum(1, keepdim=True)
    for k in range(2):
        risk = _risk(z, view_p, w.requires_grad_(), valid, gamma).mean()
        (gradient,) = torch.autograd.grad(risk, w)
        w = w.detach()
        best = gradient.masked_fill(valid == 0, torch.inf).argmin(1, keepdim=True)
        vertex = torch.zeros_like(w).scatter_(1, best, 1.0)
        step = 2.0 / (k + 2.0)
        fw = (1.0 - step) * w + step * vertex
        candidate = (0.5 * w + 0.5 * fw).clamp_min(0)
        candidate = candidate / (candidate.sum(1, keepdim=True) + EPS)
        w = (w + (candidate - w).clamp(-0.2, 0.2)).clamp_min(0)
        w = w / (w.sum(1, keepdim=True) + EPS)
    return w


def forward(logits, hidden, mask, y, epoch, training, extra=None):
    """Use frozen inner weights for logit fusion and the outer CE objectives."""
    w = weights(logits, mask, training)
    fused = (logits * w.unsqueeze(-1)).sum(1)
    probs = fused.softmax(-1)
    if not training or y is None:
        return probs, None
    view_loss = F.cross_entropy(
        logits.transpose(1, 2), y[:, None].expand_as(mask), reduction="none"
    )
    loss = F.cross_entropy(fused, y) + (mask * view_loss).sum(1).mean()
    return probs, loss
