"""Predictive Dynamic Fusion in the common feature benchmark. See README.md."""

import torch
from torch import nn
from torch.nn import functional as F


def make_extra(dims, hidden_dim, classes):
    """One independent confidence regressor per modality, as in Yinan-Xia/PDF."""
    d = hidden_dim
    return nn.ModuleList(
        nn.Sequential(
            nn.Linear(d, 2 * d),
            nn.Linear(2 * d, d),
            nn.Linear(d, 1),
            nn.Sigmoid(),
        )
        for _ in dims
    )


@torch.no_grad()
def fusion_weights(logits, confidence, mask, training):
    """Equations 5–11 and 26–27. Official pdf_train omits relative calibration."""
    valid = mask.bool()
    tiny = torch.finfo(confidence.dtype).tiny
    cost = -confidence.clamp_min(tiny).log() * mask
    total = cost.sum(1, keepdim=True)
    holo = (total - cost) / total.clamp_min(tiny)
    scores = confidence + holo
    if not training:
        du = (logits.softmax(-1) - 1 / logits.size(-1)).abs().mean(-1) * mask
        other = du.sum(1, keepdim=True) - du
        ratio = du * (mask.sum(1, keepdim=True) - 1) / other.clamp_min(tiny)
        scores = scores * torch.where(other > 0, ratio.clamp_max(1), 1.0)
    # A lone view receives unit weight. No views gives zero logits (uniform).
    scores = scores.masked_fill(~valid, torch.finfo(scores.dtype).min)
    return scores.softmax(1) * mask


def forward(logits, hidden, mask, y, epoch, training, extra=None):
    """Classify from per-view logits and disconnected TCP regressors."""
    if extra is None or len(extra) != logits.size(1):
        raise ValueError("PDF requires one TCP regressor for each input view")
    features = hidden.detach()
    confidence = torch.cat([head(features[:, i]) for i, head in enumerate(extra)], 1)
    weights = fusion_weights(logits, confidence, mask, training)
    fused = (logits * weights.unsqueeze(-1)).sum(1)
    probs = fused.softmax(-1)
    if y is None:
        return probs, None

    index = y[:, None, None].expand(-1, logits.size(1), 1)
    ce = -logits.log_softmax(-1).gather(-1, index).squeeze(-1)
    true_probability = (-ce.detach()).exp()
    # train_pdf.py uses L1 even though Appendix C.6 describes MSE.
    per_view = ce + (confidence - true_probability).abs()
    view_loss = ((per_view * mask).sum(0) / mask.sum(0).clamp_min(1)).sum()
    return probs, F.cross_entropy(fused, y) + view_loss
