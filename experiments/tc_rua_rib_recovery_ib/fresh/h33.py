"""TC-RUA-RIB v2. All coefficients fixed, no sample-dependent KL weighting."""

import math

import torch as t
from torch import nn
import torch.nn.functional as F

EPS = 1e-8


def log(x):
    return x.clamp_min(EPS).log()


def norm(x):
    return x / x.sum(1, keepdim=True).clamp_min(EPS)


def avg(x, mask):
    return (x * mask).sum() / mask.sum().clamp_min(1)


def dual(p, l, w):
    return ((p * w[..., None]).sum(1) + (l * w[..., None]).sum(1).softmax(-1)) / 2


@t.no_grad()
def utility(p, l, m, y):
    """Per-example target from uniform fusion before/after leaving out one view."""
    n = m.sum(1, True).unsqueeze(-1)

    def leave(x):
        return ((x * m[..., None]).sum(1, True) - x * m[..., None]) / (n - 1).clamp_min(
            1
        )

    minus = (leave(p) + leave(l).softmax(-1)) / 2
    ref = dual(p, l, norm(m))
    gain = log(ref.gather(1, y[:, None])) - log(
        minus.gather(2, y[:, None, None].expand(-1, m.size(1), 1)).squeeze(-1)
    )
    return norm(gain.tanh().exp() * m)


def risk_term(kl, err, mask):
    return avg(kl + err.square(), mask)


# Removing E cuts only the duplicate posterior input. The classifier keeps emb.
# Removing P passes the pre-LayerNorm projection directly into the bottleneck.
# Compact gates use the same O->A, (O,A)->C hierarchy and all three risk losses.
MODES = ("F50", "R49", "H33", "R49E", "R49P", "R49EP", "H33E", "H33P", "H33EP", "F50EP")


class Model(nn.Module):
    """One shared classifier, one task-conditioned bottleneck and a residual readout."""

    def __init__(self, dims, k, mode):
        super().__init__()
        if k < 2 or not dims:
            raise ValueError("Use at least two classes and one input view")
        if mode not in MODES:
            raise ValueError(mode)
        self.mode = mode
        self.width = int(mode[1:3])
        self.use_emb = "E" not in mode
        h = 64
        self.adapters = nn.ModuleList(
            nn.Sequential(nn.Linear(d, h), nn.LayerNorm(h), nn.GELU()) for d in dims
        )
        self.emb = nn.Parameter(t.zeros(len(dims), h))
        self.enc = nn.Sequential(nn.Linear(h, h), nn.GELU(), nn.Linear(h, h))
        self.cls = nn.Linear(h, k)
        self.obs = nn.Linear(h, h)
        self.q = nn.Sequential(nn.Linear(2 * h + 6, h), nn.GELU(), nn.Linear(h, 32))
        self.head = nn.Sequential(nn.Linear(19, h), nn.GELU(), nn.Linear(h, 1))
        self.register_buffer("tasks", t.eye(3))
        self.register_buffer("pairs", t.triu_indices(len(dims), len(dims), 1))
        self.readout = nn.Linear(50, 1, bias=False)
        nn.init.zeros_(self.readout.weight)
        # Match initialization across trials, then physically discard unused blocks.
        if "P" in mode:
            self.obs = nn.Identity()
        if not self.use_emb:
            first = self.q[0]
            first.weight = nn.Parameter(
                t.cat([first.weight[:, :h], first.weight[:, 2 * h :]], 1).detach()
            )
            first.in_features = h + 6
        if self.width != 50:
            self.readout.weight = nn.Parameter(
                self.readout.weight[:, : self.width].detach().clone()
            )
            self.readout.in_features = self.width

    def set_stage(self, stage):
        if stage not in (1, 2, 3):
            raise ValueError("Unknown training stage")
        for module in (self.adapters, self.enc, self.cls):
            module.requires_grad_(stage != 2)
        self.emb.requires_grad_(stage != 2)

    def encode(self, x, skip_pairs=False):
        # The observation branch uses the same projection before LayerNorm.
        raw = [a[0](v) for a, v in zip(self.adapters, x)]
        hidden = [a[2](a[1](v)) for a, v in zip(self.adapters, raw)]
        z = self.enc(t.stack(hidden, 1) + self.emb)
        l = self.cls(z)
        p = l.softmax(-1)
        h = -(p * log(p)).sum(-1) / math.log(p.size(-1))
        if skip_pairs:
            return t.stack(raw, 1), z, l, p, h, None
        i, j = self.pairs
        a, b = p[:, i], p[:, j]
        d = (
            (a * log(a) + b * log(b) - (a + b) * log((a + b) / 2)).sum(-1)
            / (2 * math.log(2))
        ).clamp(0, 1)
        return t.stack(raw, 1), z, l, p, h, d

    def ib(self, task, features, embedding, *scalars, diagnostic=False):
        tag = self.tasks[task].expand(*features.shape[:2], -1)
        v = t.cat(
            [features]
            + ([embedding] if self.use_emb else [])
            + [tag, t.stack(scalars, -1)],
            -1,
        )
        if self.training:
            mu, lv = self.q(v).chunk(2, -1)
            kl = (mu.square() + lv.exp() - lv - 1).mean(-1) / 2
            u = mu + t.randn_like(mu) * (lv / 2).exp()
        else:
            layer = self.q[2]
            u = F.linear(self.q[1](self.q[0](v)), layer.weight[:16], layer.bias[:16])
            kl = None
            if task == 2 and self.width != 50 and not diagnostic:
                return None, None, u
        r = self.head(t.cat([u, tag], -1)).squeeze(-1)
        return (r.tanh() if task == 1 else r.sigmoid()), kl, u

    def forward(self, x, m, y=None, clean=None, noise=None, stage=3, diagnostic=False):
        """m is a binary mask with at least one valid view per sample.
        Use set_stage(stage) before training and eval() before predicting.
        """
        if len(x) != len(self.adapters) or m.ndim != 2 or m.size(1) != len(x):
            raise ValueError("Mismatched number of input views")
        m = m.to(dtype=x[0].dtype)
        if not self.training and (
            not ((m == 0) | (m == 1)).all() or (m.sum(1) < 1).any()
        ):
            raise ValueError("Each sample must have a binary mask and a valid view")
        if self.training and (
            y is None or (stage != 1 and (clean is None or noise is None))
        ):
            raise ValueError(
                "Provide labels and, for risk training, clean features and noise levels"
            )
        skip = not self.training and self.width == 33 and not diagnostic
        raw, z, l, p, H, D = self.encode(x, skip)
        w = norm(m)
        q = w
        aux = {}
        if stage != 1:
            h, d = H.detach(), D.detach() if D is not None else None
            e = self.emb.detach().expand_as(z) if self.use_emb else None
            o = self.obs(raw.detach() if stage == 2 else raw)
            zero = t.zeros_like(h)
            ro, ko, uo = self.ib(0, o, e, h, zero, zero)
            dh, ka, ua = self.ib(1, o, e, h, ro.detach(), zero)
            ra = (h - dh).clamp(0, 1)
            i, j = self.pairs

            def pair(v):
                return (v[:, i] + v[:, j]) / 2

            pm = m[:, i] * m[:, j]
            cols = [uo, ua]
            if not skip:
                ds = (z[:, i] - z[:, j]).abs()
                normal, kc, uc = self.ib(
                    2,
                    ds.detach() if stage == 2 else ds,
                    pair(e) if self.use_emb else None,
                    d,
                    pair(ro).detach(),
                    pair(ra).detach(),
                    diagnostic=diagnostic,
                )
                if self.width == 50 or diagnostic:
                    rc = ((1 - ra[:, i]) * (1 - ra[:, j]) * d - normal).relu()
                if self.width != 33:
                    factor = pm * (1 + rc.detach()) if self.width == 50 else pm
                    edge = uc * factor[..., None]
                    ctx = t.zeros_like(ua).index_add(1, i, edge).index_add(1, j, edge)
                    ctx = ctx / (m.sum(1, True) - 1).clamp_min(1)[..., None]
                    cols.append(ua * ctx)
            if self.width == 50:
                cols.append(ro.detach()[..., None])
            cols.append(ra.detach()[..., None])
            f = t.cat(cols, -1)
            q = self.readout(f).squeeze(-1).masked_fill(m == 0, -t.inf).softmax(1)
            w = (w + q) / 2
            if diagnostic:
                aux.update(ro=ro, ra=ra, normal=normal, rc=rc, dh=dh, pair_mask=pm)
            if self.training:
                with t.no_grad():
                    h0, d0 = self.encode(clean)[-2:]
                    conf = (1 - h0[:, i]) * (1 - h0[:, j])
                    delta = H - h0
                loss_o = risk_term(ko, ro - noise, m)
                loss_a = risk_term(ka, (dh - delta) / 2, m)
                loss_c = risk_term(kc, normal - conf * d0, pm)
                aux["risk"] = (loss_o + loss_a + loss_c) / (2 + (pm.sum() > 0).float())
                target = utility(p, l, m, y)
                aux["rua"] = avg((target * (log(target) - log(q))).sum(1), m.sum(1) > 1)
        out = dual(p, l, w)
        aux.update(w=w, qu=q, confidence=out.max(1).values)
        loss = None
        if self.training:
            if stage == 2:
                loss = aux["risk"]
            else:
                index = y[:, None, None].expand(-1, m.size(1), 1)
                uni = -(log(p).gather(-1, index).squeeze(-1) * norm(m)).sum(1).mean()
                loss = F.nll_loss(log(out), y) + uni
                if stage == 3:
                    loss = loss + aux["risk"] + aux["rua"]
        return out, loss, aux
