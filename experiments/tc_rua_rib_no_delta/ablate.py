"""Single-factor controls on the physical one-output architecture, seeds 42–47."""
import json
import math
import runpy

import torch as t
from torch.nn import functional as F

import protocol as p
from train import ROOT, sources, path_for, read_checked
from model import Model, disagreement, targets, fuse, logp, masked_average, masked_softmax
from evaluate import independent, save

MODES = ("nd_g", "nd_zero", "nd_no_damage", "nd_no_rua", "nd_no_orth")
OUT = ROOT / "controls"


class Control(Model):
    """Same layer shapes, initialization and sampled representations for each control."""

    def __init__(self, dims, k, mode):
        super().__init__(dims, k)
        if mode not in (*MODES, "reference"):
            raise ValueError(mode)
        self.mode = mode

    def forward(self, x, m, y=None, clean=None, stage=3):
        # Inputs are already standardized and validated by protocol.load.
        n = m.sum(1, True)
        eligible = m * (n > 1)
        equal = m / n
        a, z, logits, prob = self.encode(x)
        w = equal
        if stage > 1:
            h = (-(prob * logp(prob)).sum(-1) / math.log(prob.size(-1))).detach()
            js = disagreement(prob, m)
            inputs = t.cat([a, z, h[..., None], js[..., None]], -1)
            mu, lv = self.posterior(inputs.detach() if stage == 2 else inputs).chunk(2,-1)
            u = mu + (lv / 2).exp()*t.randn_like(mu) if self.training else mu
            center = u.mean(-1)
            residual = u if self.mode == "nd_no_orth" else u - center[..., None]
            damage = (self.read(residual).squeeze(-1) +
                      self.entropy_weight*h.clamp(0,1)).clamp(-2,2)
            score = center.clamp(-1,1)
            if self.mode != "nd_no_damage":
                score = (score-damage.detach()).clamp(-1,1)
            q = masked_softmax(score,m)
            w = (equal+q)/2
            if self.training:
                with t.no_grad():
                    _, _, logits0, prob0 = self.encode(clean)
                    b, g, target = targets(prob, logits, prob0, logits0, m, y)
                    prior = g if self.mode == "nd_g" else b
                    if self.mode == "nd_zero":
                        prior = t.zeros_like(b)
                    gate = masked_softmax(g,m)
                kld = ((mu-prior[...,None]).square()+lv.exp()-1-lv).mean(-1)/2
                ib = masked_average(kld,m)
                if self.mode != "nd_no_damage":
                    ib = ib + masked_average((damage-target).square(),eligible)
                rua = masked_average((gate*(logp(gate)-logp(q))).sum(1), n[:,0]>1)
        out = fuse(prob, logits, w)
        if not self.training:
            return out, None, {}
        if stage == 2:
            return out, ib, {}
        ind = y[:,None,None].expand(-1,m.size(1),1)
        uni = -(logp(prob).gather(2,ind).squeeze(-1)*equal).sum(1).mean()
        loss = F.nll_loss(logp(out),y) + uni
        if stage == 3:
            loss = loss + ib
            if self.mode != "nd_no_rua":
                loss = loss + rua
        return out, loss, {}


def fit_control(data, mode, seed):
    x, mask, y = data
    t.manual_seed(seed)
    net = Control([v.size(1) for v in x], int(y.max())+1, mode).to(p.DEV)
    opt = t.optim.Adam(net.parameters(),lr=.001)
    main = t.Generator(device=p.DEV).manual_seed(seed)
    warm = t.Generator(device=p.DEV).manual_seed(seed+5000)
    levels = mask.new_tensor([0.,.2,.5,.9])
    batch = 256 if len(y)<2000 else 1024
    for epoch in range(1,41):
        stage = 1 if epoch<=5 else 2 if epoch<=10 else 3
        net.set_stage(stage)
        rng = warm if stage==2 else main
        for b in t.randperm(len(y),generator=rng,device=p.DEV).split(batch):
            clean, valid = [v[b] for v in x], mask[b]
            rho = levels[t.randint(4,valid.shape,generator=rng,device=p.DEV)]*valid
            obs = [v+t.randn(v.shape,generator=rng,device=p.DEV,dtype=v.dtype)
                   *rho[:,i,None] for i,v in enumerate(clean)]
            opt.zero_grad(set_to_none=True)
            _, loss, _ = net(obs, valid, y[b], clean, stage)
            if not t.isfinite(loss):
                raise FloatingPointError((mode,seed,epoch))
            loss.backward()
            opt.step()
    return net.eval()


class Scorer:
    def __init__(self, model, ref, part, meta, rows):
        self.model, self.ref = model, ref
        self.y, self.meta, self.rows = part[2], meta, rows
        self.i = 0

    def eval(self):
        return self

    def __call__(self, x, mask):
        out = self.model(x,mask)[0]
        ref = self.ref(x,mask)[0]
        v = independent(out,self.y)
        self.rows.append(dict(**self.meta,condition=p.CONDITIONS[self.i],n=len(out),
                              changed=int((out.argmax(1)!=ref.argmax(1)).sum()),
                              **{k:float(a)*(1 if k in ("nll","brier") else 100)
                                 for k,a in v.items()}))
        self.i+=1
        return out, None, {}


def main():
    if not __debug__:
        raise RuntimeError("Checks require assertions")
    runpy.run_path(str(ROOT/"audit.py"))
    signature = sources()
    record = json.loads((ROOT/"training.json").read_text())
    hashes = {(r["dataset"],r["seed"]):r["sha256"] for r in record["runs"]}
    version = {**signature, **{f:p.digest(ROOT/f) for f in ("ablate.py","evaluate.py")}}
    OUT.mkdir(exist_ok=True)
    result, maximum = [], {}
    for d in p.SETS:
        tr, val, _ = p.load(d)
        test = p.load(d,"test")[1]
        for seed in p.SEEDS:
            ck = read_checked(d,seed,signature)
            key = hashes[d,seed]
            assert key == p.digest(path_for(d,seed))
            ref = Model(ck["dims"],ck["classes"]).to(p.DEV).eval()
            ref.load_state_dict(ck["state"])
            if seed==p.SEEDS[0]:
                # Validate the independent training path before interpreting a change.
                same = fit_control(tr,"reference",seed)
                maximum[d] = max((ck["state"][k]-v.cpu()).abs().max().item()
                                 for k,v in same.state_dict().items())
                print("reference check",d,maximum[d],flush=True)
                assert maximum[d]<1e-5
            for mode in MODES:
                path = OUT / f"{d}-{seed}-{mode}.pt"
                if not path.exists():
                    net = fit_control(tr,mode,seed)
                    rows = []
                    for sp,part in (("val",val),("test",test)):
                        meta = dict(dataset=d,seed=seed,mode=mode,split=sp,
                                    params=sum(v.numel() for v in net.parameters()))
                        p.evaluate(Scorer(net,ref,part,meta,rows),part,seed)
                    tmp=path.with_suffix(".tmp")
                    t.save(dict(state=net.state_dict(),rows=rows,source=version,reference=key),tmp)
                    tmp.replace(path)
                item = t.load(path,map_location="cpu",weights_only=True)
                assert item["source"]==version and key==item["reference"]
                assert len(item["rows"])==16
                assert all((r["dataset"],r["seed"],r["mode"])==(d,seed,mode) for r in item["rows"])
                result.extend(item["rows"])
                print(len(result)//16,d,seed,mode,flush=True)
    assert len(result)==6*6*len(MODES)*2*8
    save("controls.csv",result)
    (ROOT/"control_checks.json").write_text(json.dumps(maximum,indent=2))


if __name__=="__main__":
    main()
