"""TC-RUA-RIB — 保留有符号损害 O，移除熵差头及其损失。仅依赖 PyTorch。

输入 x 为 M 个 [N,d_i] 浮点张量的列表，mask 为 [N,M] 二值矩阵，
y 为 [N] 从 0 开始的连续整数类别。张量应位于同一设备。

    model, stats = fit(train_x, train_mask, train_y, seed=42)
    predictor = model.for_inference()
    p, aux = predict(predictor, stats, test_x, test_mask)
    # 读取实验目录中的 *-no_delta-*.pt 也可以直接部署
    predictor, stats = load_no_delta(path, device="cpu", deploy=True)

forward 接受已标准化的特征。predict 接受原始特征。原实验为保持随机数顺序
保留全零的熵差行。本实现物理删除该行，重新训练时无逐位复现保证。
"""
import copy
import math

import torch
from torch import nn
from torch.nn import functional as F


def logp(p):
    return p.clamp_min(1e-8).log()


def masked_average(v, mask):
    return (v * mask).sum() / mask.sum().clamp_min(1)


def check_mask(x, mask):
    if not x or mask.ndim != 2 or mask.size(1) != len(x):
        raise ValueError("每路特征需要对应一列掩码")
    if any(a.ndim != 2 or a.size(0) != len(mask) for a in x):
        raise ValueError("各路输入应为相同批量的二维张量")
    if not ((mask == 0) | (mask == 1)).all() or (mask.sum(1) < 1).any():
        raise ValueError("掩码须为二值，每个样本至少有一路有效模态")
    return mask.to(x[0])


def masked_softmax(s, m):
    return s.masked_fill(m == 0, -torch.inf).softmax(1)


def fuse(p, logits, w):
    prob = (p * w[..., None]).sum(1)
    joint = (logits * w[..., None]).sum(1).softmax(-1)
    return (prob + joint) / 2


def others(v, m):
    mv = v * m[..., None]
    return (mv.sum(1, True) - mv) / (m.sum(1, True) - 1).clamp_min(1)[..., None]


@torch.no_grad()
def disagreement(p, m):
    other = others(p, m).clamp_min(0)
    mix = (p + other) / 2
    js = (p * (logp(p) - logp(mix)) + other * (logp(other) - logp(mix))).sum(-1)
    return (js / (2 * math.log(2))).clamp(0, 1) * m * (m.sum(1, True) > 1)


@torch.no_grad()
def targets(p, logits, p0, logits0, m, y):
    """当前、移除、仅恢复一路三种等权参照。无需对每路重复编码。"""
    n = m.sum(1, True)
    eligible = m * (n > 1)
    idx = y[:, None, None].expand(-1, m.size(1), 1)

    def truth(prob, score):
        out = (prob + score.softmax(-1)) / 2
        return logp(out.gather(2, idx).squeeze(-1))

    def repaired(v, ref):
        total = (v * m[..., None]).sum(1, True)
        return (total + (ref - v) * m[..., None]) / n[..., None]

    now = logp(fuse(p, logits, m / n).gather(1, y[:, None]))
    leave = truth(others(p, m), others(logits, m))
    restore = truth(repaired(p, p0), repaired(logits, logits0))
    g = (now - leave).tanh() * eligible
    b = (restore - leave).tanh() * eligible
    return b, g, b - g


class Model(nn.Module):
    """分类主干、共享条件信息瓶颈和效用融合。无独立 A、C 预测头。"""

    def __init__(self, dims, k, beta=1.0, gamma=1.0):
        super().__init__()
        if not dims or min(dims) <= 0 or k < 2 or min(beta, gamma) < 0:
            raise ValueError("请检查输入维度、类别数和损失系数")
        self.beta, self.gamma = beta, gamma
        self.deployed = False
        self.adapters = nn.ModuleList(
            nn.Sequential(nn.Linear(d, 64), nn.LayerNorm(64), nn.GELU()) for d in dims
        )
        self.emb = nn.Parameter(torch.zeros(len(dims), 64))
        self.enc = nn.Sequential(nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 64))
        self.cls = nn.Linear(64, k)
        self.posterior = nn.Sequential(nn.Linear(130, 64), nn.GELU(), nn.Linear(64, 32))
        self.read = nn.Linear(16, 1)
        nn.init.zeros_(self.read.weight)
        nn.init.zeros_(self.read.bias)
        self.entropy_weight = nn.Parameter(torch.zeros(()))

    def set_stage(self, stage):
        if self.deployed or stage not in (1, 2, 3):
            raise ValueError("请使用训练模型，阶段应为 1、2 或 3")
        for part in (self.adapters, self.enc, self.cls, self.emb):
            part.requires_grad_(stage != 2)

    def encode(self, x):
        raw = [a[0](v) for a, v in zip(self.adapters, x)]
        hidden = [a[2](a[1](r)) for a, r in zip(self.adapters, raw)]
        z = self.enc(torch.stack(hidden, 1) + self.emb)
        logits = self.cls(z)
        return torch.stack(raw, 1), z, logits, logits.softmax(-1)

    def forward(self, x, mask, y=None, clean=None, stage=3):
        if len(x) != len(self.adapters) or stage not in (1, 2, 3):
            raise ValueError("输入路数或训练阶段有误")
        if self.deployed and (self.training or stage != 3):
            raise ValueError("已合并的模型只用于 eval 模式推理")
        if self.training and (y is None or (stage > 1 and clean is None)):
            raise ValueError("训练须提供标签，阶段二、三还需要参考输入")
        m = check_mask(x, mask)
        n = m.sum(1, True)
        u0 = m / n
        eligible = m * (n > 1)
        a, z, logits, p = self.encode(x)
        w = q = u0
        aux = {}
        if stage > 1:
            h = (-(p * logp(p)).sum(-1) / math.log(p.size(-1))).detach()
            js = disagreement(p, m)
            v = torch.cat([a, z, h[..., None], js[..., None]], -1)
            posterior = self.posterior(v.detach() if stage == 2 else v)
            if self.deployed:
                u = posterior
            else:
                mu, lv = posterior.chunk(2, -1)
                u = mu + (lv / 2).exp() * torch.randn_like(mu) if self.training else mu
            center = u.mean(-1)
            base = center.clamp(-1, 1)
            residual = u if self.deployed else u - center[..., None]
            obs = (self.read(residual).squeeze(-1)
                   + self.entropy_weight * h.clamp(0, 1)).clamp(-2, 2)
            score = (base - obs.detach()).clamp(-1, 1)
            q = masked_softmax(score, m)
            w = (u0 + q) / 2
            aux.update(base=base * eligible, O=obs * eligible, H=h * m,
                       J=js, score=score * eligible)
            if self.training:
                with torch.no_grad():
                    _, _, logits0, p0 = self.encode(clean)
                    b, g, damage = targets(p, logits, p0, logits0, m, y)
                    target = masked_softmax(g, m)
                kl_i = ((mu - b[..., None]).square() + lv.exp() - 1 - lv).mean(-1) / 2
                kl = masked_average(kl_i, m)
                err = masked_average((obs - damage).square(), eligible)
                rua = masked_average((target * (logp(target) - logp(q))).sum(1), n[:, 0] > 1)
                aux.update(kl=kl, damage=err, ib=kl + err, rua=rua)
        out = fuse(p, logits, w)
        aux.update(q=q, w=w, confidence=out.max(1).values)
        loss = None
        if self.training:
            if stage == 2:
                loss = aux["ib"]
            else:
                idx = y[:, None, None].expand(-1, m.size(1), 1)
                uni = -(logp(p).gather(2, idx).squeeze(-1) * u0).sum(1).mean()
                loss = F.nll_loss(logp(out), y) + uni
                aux["cls"] = loss
                if stage == 3:
                    loss = loss + self.beta * aux["ib"] + self.gamma * aux["rua"]
        return out, loss, aux

    @torch.no_grad()
    def for_inference(self):
        """在副本上裁剪方差，折叠正交投影。偏置与熵系数均保持不变。"""
        out = copy.deepcopy(self).eval().requires_grad_(False)
        if not self.deployed:
            last = out.posterior[-1]
            last.weight = nn.Parameter(last.weight[:16].clone(), requires_grad=False)
            last.bias = nn.Parameter(last.bias[:16].clone(), requires_grad=False)
            last.out_features = 16
            weight = out.read.weight
            weight.sub_(weight.mean(1, keepdim=True))
            out.deployed = True
        return out


def load_no_delta(path, device="cpu", deploy=True):
    """加载本轮 no_delta 实验权重。禁止把完整版的非零熵差行静默丢弃。"""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if ckpt.get("mode") != "no_delta":
        raise ValueError("仅接受 no_delta 实验的检查点")
    state = dict(ckpt["state"])
    if state["read.weight"].shape == (2, 16):
        for key in ("read.weight", "read.bias"):
            if state[key][0].count_nonzero():
                raise ValueError("熵差行非零，无法按 no_delta 转换")
            state[key] = state[key][1:].clone()
    net = Model(ckpt["dims"], ckpt["classes"], ckpt["beta"], ckpt["gamma"])
    net.load_state_dict(state, strict=True)
    net.to(device).eval()
    return (net.for_inference() if deploy else net), ckpt["stats"]


def standardize(x, mask, stats):
    m = check_mask(x, mask)
    if len(stats) != len(x):
        raise ValueError("统计量与模态数不匹配")
    out = []
    for i, (v, (mu, sd)) in enumerate(zip(x, stats)):
        norm = (v - mu.to(v)) / sd.to(v).clamp_min(1e-6)
        out.append(torch.where(m[:, i, None].bool(), norm, torch.zeros_like(norm)))
    return out


@torch.no_grad()
def predict(net, stats, x, mask):
    """输入原始特征，返回类别分布和权重等中间量。预测标签为 p.argmax(1)。"""
    net.eval()
    p, _, aux = net(standardize(x, mask, stats), mask)
    return p, aux


def fit(x, mask, y, seed=42, beta=1.0, gamma=1.0):
    """在一套训练集上执行 5 + 5 + 30 轮，不访问验证集和测试集。"""
    m = check_mask(x, mask)
    dev = x[0].device
    if y.ndim != 1 or len(y) != len(m) or y.dtype != torch.long:
        raise ValueError("标签须为长度 N 的 torch.long 张量")
    if (m.sum(0) < 2).any():
        raise ValueError("每路至少需要两个有效训练观测来估计样本标准差")
    stats = []
    for i, v in enumerate(x):
        sd, mean = torch.std_mean(v[m[:, i].bool()], dim=0)
        stats.append((mean.cpu(), sd.clamp_min(1e-6).cpu()))
    data = standardize(x, m, stats)
    torch.manual_seed(seed)
    net = Model([v.shape[1] for v in data], int(y.max()) + 1, beta, gamma).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=0.001)
    main = torch.Generator(device=dev).manual_seed(seed)
    warm = torch.Generator(device=dev).manual_seed(seed + 5000)
    levels = m.new_tensor([0., .2, .5, .9])
    batch = 256 if len(y) < 2000 else 1024
    for epoch in range(1, 41):
        stage = 1 if epoch <= 5 else (2 if epoch <= 10 else 3)
        net.set_stage(stage)
        rng = warm if stage == 2 else main
        for rows in torch.randperm(len(y), generator=rng, device=dev).split(batch):
            ref = [v[rows] for v in data]
            valid = m[rows]
            rho = levels[torch.randint(4, valid.shape, generator=rng, device=dev)] * valid
            curr = [v + torch.randn(v.shape, generator=rng, device=dev, dtype=v.dtype)
                    * rho[:, i, None] for i, v in enumerate(ref)]
            opt.zero_grad(set_to_none=True)
            _, loss, _ = net(curr, valid, y[rows], ref, stage)
            if not torch.isfinite(loss):
                raise FloatingPointError("训练损失非有限值")
            loss.backward()
            opt.step()
    return net.eval(), stats
