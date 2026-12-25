"""Evaluate the 54 single-output runs, independently check scores and replay compact exports."""
import csv
import json
import runpy
import numpy as np
import torch

import protocol as p
from model import Model, predict
from predict import export, load_deployed
from train import ROOT, SEEDS, sources, path_for, read_checked, raw_data

KEYS = ("acc", "f1", "ece", "nll", "brier", "aurc")


def independent(prob, labels):
    a = prob.cpu().numpy()
    y = labels.cpu().numpy()
    n, k = a.shape
    c = a.max(1)
    hit = a.argmax(1) == y
    order = np.argsort(-c, kind="stable")
    cm = np.bincount(y*k+a.argmax(1), minlength=k*k).reshape(k, k)
    bins = np.minimum((10*c).astype(int), 9)
    return dict(acc=hit.mean(),
                f1=np.mean(2*cm.diagonal()/np.maximum(1, cm.sum(1)+cm.sum(0))),
                ece=np.abs(np.bincount(bins, weights=c.astype(float)-hit)).sum()/n,
                nll=-np.log(a[np.arange(n), y].astype(float).clip(1e-8)).mean(),
                brier=np.square(a-np.eye(k)[y]).sum(1).mean(),
                aurc=np.mean(np.cumsum(~hit[order])/np.arange(1,n+1)))


def save(name, rows):
    path = ROOT / name
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


class Replay:
    def __init__(self, net, compact, raw, stats, meta, rows):
        self.net = net
        self.compact = compact
        self.raw = raw
        self.stats = stats
        self.meta = meta
        self.rows = rows
        self.i = 0
        self.reference = {}

    def eval(self):
        return self

    @torch.no_grad()
    def __call__(self, x, mask):
        c = p.CONDITIONS[self.i]
        self.i += 1
        out, _, aux = self.net(x, mask)
        folded, _, diag = self.compact(x, mask)
        if c == "clean":
            q, _ = predict(self.compact, self.stats, *self.raw[:2])
            torch.testing.assert_close(q, folded, atol=1e-6, rtol=0)
        for pr, vals in [(out, aux), (folded, diag)]:
            assert pr.isfinite().all() and (pr >= 0).all()
            assert (pr.sum(1)-1).abs().max() < 1e-5
            assert (vals["w"].sum(1)-1).abs().max() < 1e-5
            assert (vals["w"][mask == 0] == 0).all()
            assert torch.equal(pr.max(1).values, vals["confidence"])
            assert "C" not in vals
        diff = (out-folded).abs().amax(1)
        self.rows.append(dict(**self.meta, condition=c, n=len(out),
                              label_changes=int((out.argmax(1)!=folded.argmax(1)).sum()),
                              prob_changes=int((diff>0).sum()),
                              max_abs_diff=diff.max().item(),
                              max_weight_diff=(aux["w"]-diag["w"]).abs().max().item()))
        self.reference[c] = independent(out, self.raw[2])
        return out, None, aux


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    runpy.run_path(str(ROOT/"audit.py"))
    signature = sources()
    record = json.loads((ROOT/"training.json").read_text(encoding="utf8"))
    assert record["source"] == signature
    hashes = {(r["dataset"],r["seed"]):r["sha256"] for r in record["runs"]}
    dest = ROOT/"deploy"
    dest.mkdir(exist_ok=True)
    runs, scores, checks = [], [], []
    max_err = 0.
    for name in p.SETS:
        parts = {sp:(p.load(name,sp)[1],raw_data(name,sp)) for sp in ("val","test")}
        for seed in SEEDS:
            path = path_for(name,seed)
            assert hashes[name,seed] == p.digest(path)
            ck = read_checked(name,seed,signature)
            net = Model(ck["dims"],ck["classes"])
            net.load_state_dict(ck["state"],strict=True)
            net.to(p.DEV).eval()
            file = dest/path.name
            export(net,ck,file)
            compact,stats = load_deployed(file,p.DEV)
            n_train = sum(a.numel() for a in net.parameters())
            n_deploy = sum(a.numel() for a in compact.parameters())
            assert n_train-n_deploy == 1040
            runs.append(dict(dataset=name,seed=seed,params=n_train,deployed=n_deploy,
                             sha256=hashes[name,seed],deployment_sha256=p.digest(file)))
            for split,(part,raw) in parts.items():
                meta = dict(dataset=name,seed=seed,mode="no_delta",split=split)
                replay = Replay(net,compact,raw,stats,meta,checks)
                metrics = p.evaluate(replay,part,seed)
                n = len(part[2])
                for c,v in metrics.items():
                    max_err = max(max_err,*(abs(v[k]-replay.reference[c][k]) for k in KEYS))
                    ref = replay.reference[c]
                    scores.append(dict(**meta,condition=c,n=n,params=n_train,
                                       **{k:float(ref[k])*(1 if k in ("nll","brier") else 100)
                                          for k in KEYS}))
        print(name,len(runs),"models checked",flush=True)
    assert len(scores)==len(checks)==len(p.SETS)*len(SEEDS)*2*len(p.CONDITIONS)
    assert max_err < 1e-5
    save("scores.csv",scores)
    save("deployment.csv",checks)
    save("manifest.csv",runs)
    audit = dict(torch=str(torch.__version__), device=p.DEV, models=len(runs), rows=len(scores),
                 max_metric_error=float(max_err),
                 params=np.mean([r["params"] for r in runs]),
                 deployed=np.mean([r["deployed"] for r in runs]))
    for part in ("test","val"):
        for group,subset in (("main",p.SEEDS), ("fresh",SEEDS[6:])):
            rr = [r for r in checks if r["split"]==part and r["seed"] in subset]
            audit[group+"_"+part] = dict(
                **{k:sum(r[k] for r in rr) for k in ("n","label_changes","prob_changes")},
                **{k:max(r[k] for r in rr) for k in ("max_abs_diff","max_weight_diff")})
    (ROOT/"verification.json").write_text(json.dumps(audit,indent=2,allow_nan=False),encoding="utf8")
    print(audit)
    assert max(r["max_abs_diff"] for r in checks)<1e-5


if __name__ == "__main__":
    main()
