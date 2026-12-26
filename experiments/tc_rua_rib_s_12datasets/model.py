"""TC-RUA-RIB-S — 反事实贡献估计、条件瓶颈和可信动态融合。

兼容 recovery-slim 中的 no_entropy 权重。依赖 torch 和 numpy。
输入为未标准化的预提取特征 x0、x1、…，二值 mask [样本, 模态]，训练时还需 y。
类别下标从零开始。fit() 只读训练数据，输出使用第 40 轮参数的检查点。

    python model.py train train.npz model.pt --seed 42 --device cuda
    python model.py predict model.pt test.npz results.npz --device cpu

直接调用 Model 时输入应已标准化。predict 默认把后验末层折叠为每模态一个分数。
"""

import argparse
import copy
import math
from pathlib import Path

import numpy as np
import torch as t
from torch import nn
from torch.nn import functional as F


def logp(p):
    return p.clamp_min(1e-8).log()


def dual(p, logits, w):
    """两条聚合路径共用同一组模态权重。"""
    prob = (p * w[..., None]).sum(1)
    score = (logits * w[..., None]).sum(1)
    return (prob + score.softmax(-1)) / 2


def others(v, m):
    valid = v * m[..., None]
    return (valid.sum(1, True) - valid) / (m.sum(1, True) - 1).clamp_min(1)[..., None]


@t.no_grad()
def contributions(p, logits, p0, logits0, m, y):
    """训练期的留一对照。只恢复第 i 路，其他路保持当前观测。"""
    n = m.sum(1, True)
    eligible = m * (n > 1)
    idx = y[:, None, None].expand(-1, m.shape[1], 1)

    def restore(v, v0):
        total = (v * m[..., None]).sum(1, True)
        return (total + (v0 - v) * m[..., None]) / n[..., None]

    def truth(a, b):
        pred = (a + b.softmax(-1)) / 2
        return logp(pred.gather(2, idx).squeeze(-1))

    now = logp(dual(p, logits, m / n).gather(1, y[:, None]))
    minus = truth(others(p, m), others(logits, m))
    repaired = truth(restore(p, p0), restore(logits, logits0))
    return (repaired - minus).tanh() * eligible, (now - minus).tanh() * eligible


@t.no_grad()
def risk_inputs(p, m):
    """保留熵与分歧两个统计量，不训练熵差预测头。"""
    h = -(p * logp(p)).sum(-1) / math.log(p.shape[-1])
    rest = others(p, m).clamp_min(0)
    mix = (p + rest) / 2
    js = (p * (logp(p) - logp(mix)) + rest * (logp(rest) - logp(mix))).sum(-1)
    js = (js / (2 * math.log(2))).clamp(0, 1) * m * (m.sum(1, True) > 1)
    return h, js


MODES = ("full", "g_prior", "zero_prior", "b_target", "no_ib", "no_rua", "no_h", "no_j",
         "no_res", "prob_only", "logits_only", "uniform")


class Model(nn.Module):
    def __init__(self, dims, k, beta=1., gamma=1., mode="full"):
        super().__init__()
        if not dims or min(dims) < 1 or k < 2 or min(beta, gamma) < 0:
            raise ValueError("检查模态维度、类别数和损失系数")
        if mode not in MODES:
            raise ValueError(mode)
        self.mode = mode
        self.checked = False
        self.beta, self.gamma = beta, gamma
        self.adapters = nn.ModuleList(
            nn.Sequential(nn.Linear(d, 64), nn.LayerNorm(64), nn.GELU()) for d in dims
        )
        self.emb = nn.Parameter(t.zeros(len(dims), 64))
        self.enc = nn.Sequential(nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 64))
        self.cls = nn.Linear(64, k)
        self.posterior = nn.Sequential(nn.Linear(130, 64), nn.GELU(), nn.Linear(64, 32))
        self.folded = False

    def set_stage(self, stage):
        if self.folded or stage not in (1, 2, 3):
            raise ValueError("仅训练模型支持 1、2、3 三个阶段")
        for part in (self.adapters, self.enc, self.cls, self.emb):
            part.requires_grad_(stage != 2)

    def encode(self, x):
        raw = [a[0](v) for a, v in zip(self.adapters, x)]
        hidden = [a[2](a[1](v)) for a, v in zip(self.adapters, raw)]
        z = self.enc(t.stack(hidden, 1) + self.emb)
        logits = self.cls(z)
        return t.stack(raw, 1), z, logits, logits.softmax(-1)

    def forward(self, x, m, y=None, clean=None, stage=3):
        if self.folded and (self.training or stage != 3):
            raise ValueError("折叠版仅用于推理")
        if stage not in (1, 2, 3) or (self.training and (y is None or (stage > 1 and clean is None))):
            raise ValueError("训练需提供标签，阶段 2、3 还需参考输入")
        if len(x) != len(self.adapters) or m.shape != (len(x[0]), len(x)):
            raise ValueError("缺少模态特征或掩码维度不匹配")
        if not self.checked and (not ((m == 0) | (m == 1)).all() or (m.sum(1) < 1).any()):
            raise ValueError("二值掩码每行至少有一路有效")
        if self.mode == "uniform":
            stage = 1
        m = m.to(x[0])
        n = m.sum(1, True)
        eq = m / n
        raw, z, logits, p = self.encode(x)
        q = w = eq
        aux = {}
        if stage > 1:
            h, js = risk_inputs(p, m)
            if self.mode == "no_h":
                h = t.zeros_like(h)
            if self.mode == "no_j":
                js = t.zeros_like(js)
            v = t.cat((raw, z, h[..., None], js[..., None]), -1)
            pars = self.posterior(v.detach() if stage == 2 else v)
            if self.folded:
                score = pars.squeeze(-1)
            else:
                mu, lv = pars.chunk(2, -1)
                u = mu + (lv / 2).exp() * t.randn_like(mu) if self.training else mu
                score = u.mean(-1)
            s = score.clamp(-1, 1)
            q = s.masked_fill(m == 0, -t.inf).softmax(1)
            w = q if self.mode == "no_res" else (eq + q) / 2
            aux.update(score=s * m * (n > 1), H=h * m, J=js)
            if self.training:
                with t.no_grad():
                    _, _, l0, p0 = self.encode(clean)
                    b, g = contributions(p, logits, p0, l0, m, y)
                    prior = g if self.mode == "g_prior" else t.zeros_like(b) if self.mode == "zero_prior" else b
                    target = b if self.mode == "b_target" else g
                    pi = target.masked_fill(m == 0, -t.inf).softmax(1)
                kl = ((mu - prior[..., None]).square() + lv.exp() - 1 - lv).mean(-1) / 2
                ib = (kl * m).sum() / m.sum()
                active = n[:, 0] > 1
                div = (pi * (logp(pi) - logp(q))).sum(1)
                rua = (div * active).sum() / active.sum().clamp_min(1)
                aux.update(B=b, G=g, ib=ib, rua=rua)

        pred = dual(p, logits, w)
        if self.mode == "prob_only":
            pred = (p * w[..., None]).sum(1)
        elif self.mode == "logits_only":
            pred = (logits * w[..., None]).sum(1).softmax(-1)
        aux.update(q=q, w=w, confidence=pred.max(1).values)
        loss = None
        if self.training:
            if stage == 2:
                loss = None if self.mode == "no_ib" else aux["ib"]
            else:
                idx = y[:, None, None].expand(-1, m.shape[1], 1)
                uni = -(logp(p).gather(2, idx).squeeze(-1) * eq).sum(1).mean()
                loss = F.nll_loss(logp(pred), y) + uni
                aux["cls"] = loss
                if stage == 3:
                    if self.mode != "no_ib":
                        loss = loss + self.beta * aux["ib"]
                    if self.mode != "no_rua":
                        loss = loss + self.gamma * aux["rua"]
        return pred, loss, aux

    @t.no_grad()
    def for_inference(self):
        """复制模型，丢弃方差输出并在裁剪之前合并均值层，训练参数保持原样。"""
        net = copy.deepcopy(self).eval().requires_grad_(False)
        if not net.folded:
            last = net.posterior[-1]
            last.weight = nn.Parameter(last.weight[:16].mean(0, True), requires_grad=False)
            last.bias = nn.Parameter(last.bias[:16].mean(0, True), requires_grad=False)
            last.out_features = 1
            net.folded = True
        return net


def features(path, device, stats=None):
    train = stats is None
    with np.load(path, allow_pickle=False) as data:
        m = t.as_tensor(data["mask"], dtype=t.float32, device=device)
        if m.ndim != 2 or not len(m) or not ((m == 0) | (m == 1)).all() or (m.sum(1) < 1).any():
            raise ValueError("检查二值掩码，每个样本至少有一个有效模态")
        y = t.as_tensor(data["y"], dtype=t.long, device=device) if train else None
        if train:
            stats = []
        elif len(stats) != m.shape[1]:
            raise ValueError("检查点和输入的模态数不同")
        x = []
        for i in range(m.shape[1]):
            v = t.as_tensor(data[f"x{i}"], dtype=t.float32, device=device)
            if v.ndim != 2 or len(v) != len(m):
                raise ValueError("输入特征须为二维数组，每行对应一个样本")
            valid = m[:, i].bool()
            if train:
                if valid.sum() < 2:
                    raise ValueError("每路至少需要两个有效训练观测来计算样本标准差")
                std, mean = t.std_mean(v[valid], 0)
                stats.append((mean.cpu(), std.clamp_min(1e-6).cpu()))
            a, b = stats[i]
            if v.shape[1] != a.numel():
                raise ValueError("检查点和输入的模态特征维数不同")
            z = t.where(valid[:, None], (v - a.to(device)) / b.to(device), 0.)
            if not t.isfinite(z).all():
                raise ValueError("有效位置存在非有限数值")
            x.append(z)
    return x, m, y, stats


def fit(train_npz, seed=42, device="cpu", beta=1., gamma=1.):
    x, m, y, stats = features(train_npz, device)
    if y.shape != (len(m),) or y.min() < 0 or y.unique().numel() != int(y.max()) + 1:
        raise ValueError("y 须为从零开始的连续类别编号，形状为 [N]")
    t.manual_seed(seed)
    dims, k = [v.shape[1] for v in x], int(y.max()) + 1
    net = Model(dims, k, beta, gamma).to(device)
    opt = t.optim.Adam(net.parameters(), lr=.001)
    main = t.Generator(device=device).manual_seed(seed)
    warm = t.Generator(device=device).manual_seed(seed + 5000)
    levels = t.tensor([0., .2, .5, .9], device=device)
    batch = 256 if len(m) < 2000 else 1024
    for epoch in range(1, 41):
        stage = 1 if epoch <= 5 else 2 if epoch <= 10 else 3
        net.set_stage(stage)
        rng = warm if stage == 2 else main
        for b in t.randperm(len(y), device=device, generator=rng).split(batch):
            ref, mask = [v[b] for v in x], m[b]
            noise = levels[t.randint(4, mask.shape, device=device, generator=rng)] * mask
            now = [v + t.randn(v.shape, device=device, generator=rng) * noise[:, i, None]
                   for i, v in enumerate(ref)]
            opt.zero_grad(set_to_none=True)
            _, loss, _ = net(now, mask, y[b], ref, stage)
            if not t.isfinite(loss):
                raise FloatingPointError(f"第 {epoch} 轮的损失出现非有限数值")
            loss.backward()
            opt.step()
    return dict(mode="no_entropy", state=net.cpu().state_dict(), stats=stats, dims=dims,
                classes=k, seed=seed, beta=beta, gamma=gamma, epochs=40)


def load_model(checkpoint, device="cpu", fold=True):
    ck = t.load(checkpoint, map_location="cpu", weights_only=True)
    if ck["mode"] not in ("no_entropy", "full"):
        raise ValueError("请使用 recovery-slim 的 no_entropy 权重或本脚本训练的权重")
    net = Model(ck["dims"], ck["classes"], ck.get("beta", 1.), ck.get("gamma", 1.))
    net.load_state_dict(ck["state"], strict=True)
    net = net.to(device).eval()
    return (net.for_inference() if fold else net), ck["stats"]


@t.no_grad()
def predict(checkpoint, input_npz, device="cpu", fold=True):
    net, stats = load_model(checkpoint, device, fold)
    x, m, _, _ = features(input_npz, device, stats)
    pred, _, aux = net(x, m)
    return {k: v.cpu().numpy() for k, v in dict(prob=pred, label=pred.argmax(1), **aux).items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    tasks = parser.add_subparsers(dest="task", required=True)
    tr = tasks.add_parser("train")
    tr.add_argument("input", type=Path)
    tr.add_argument("output", type=Path)
    tr.add_argument("--seed", type=int, default=42)
    tr.add_argument("--beta", type=float, default=1.)
    tr.add_argument("--gamma", type=float, default=1.)
    pr = tasks.add_parser("predict")
    pr.add_argument("checkpoint", type=Path)
    pr.add_argument("input", type=Path)
    pr.add_argument("output", type=Path)
    pr.add_argument("--no-fold", action="store_true")
    for sub in (tr, pr):
        sub.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("输出文件已存在，请换一个文件名")
    if args.task == "train":
        state = fit(args.input, args.seed, args.device, args.beta, args.gamma)
        with args.output.open("xb") as f:
            t.save(state, f)
    else:
        results = predict(args.checkpoint, args.input, args.device, not args.no_fold)
        with args.output.open("xb") as f:
            np.savez_compressed(f, **results)
