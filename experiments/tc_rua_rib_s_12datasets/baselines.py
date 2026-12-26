"""Shared-backbone TMC, PDF and CoRiM from the recovery-ib-release benchmark."""

import math

import torch
from torch import nn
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


def _tmc(logits, hidden, mask, y, epoch, training, extra=None):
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


def _pdf(logits, hidden, mask, y, epoch, training, extra=None):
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


def _corim(logits, hidden, mask, y, epoch, training, extra=None):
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


FUSION = {"tmc": _tmc, "pdf": _pdf, "corim": _corim}
MODES = tuple(FUSION)


class Baseline(nn.Module):
    """Inputs are a list of [B,D] views and a binary [B,V] mask, >=1 view per row."""

    def __init__(self, dims, k, mode):
        super().__init__()
        self.fuse = FUSION[mode]
        h = 64
        self.adapters = nn.ModuleList(
            nn.Sequential(nn.Linear(d, h), nn.LayerNorm(h), nn.GELU()) for d in dims
        )
        self.emb = nn.Parameter(torch.zeros(len(dims), h))
        self.enc = nn.Sequential(nn.Linear(h, h), nn.GELU(), nn.Linear(h, h))
        self.cls = nn.Linear(h, k)
        self.extra = None
        if mode == "pdf":
            # The old wrapper initialized then discarded V2-specific layers before
            # creating the regressors. Preserve their RNG offset for seed parity.
            for n_in, n_out in [(h, h), (2*h+6, h), (h, 32), (19, h), (h, 1)]:
                torch.rand(n_out, n_in)
                torch.rand(n_out)
            torch.rand(1, 50)
            self.extra = make_extra(dims, h, k)

    def forward(self, x, m, y=None, epoch=1):
        h = self.enc(torch.stack([a(v) for a, v in zip(self.adapters, x)], 1) + self.emb)
        p, loss = self.fuse(self.cls(h), h, m, y, epoch, self.training, self.extra)
        return p, loss, {}
