import os
import sys
import csv
import json
from pathlib import Path
os.environ["PATH"]=str(Path(sys.base_prefix)/"bin")+os.pathsep+os.environ["PATH"]
import torch
from data import DEV, load, perturb, scores
from model import Model
from previous import Model as PreviousModel
from baselines import Baseline
from ranks import binary_scores
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parent
SETS="ch_sims cmu_mosi mintrec meld_small iemocap".split()
BASE={"pdf","filtered_tmc","tmc"}
MODES="full uniform pdf filtered_tmc no_kl no_energy no_rua fixed_uniform no_ib previous_direct tmc".split()
@torch.no_grad()
def fit_filter(net, val):
    import math
    x, mask, _ = val
    h = net.encoder(torch.stack([torch.nn.functional.gelu(layer(v)) for layer,v in zip(net.adapters,x)],1))
    evidence = torch.nn.functional.softplus(net.cls(h))
    k = evidence.size(-1)
    uncertainty = k / (evidence.sum(-1) + k)
    cutoff = []
    for j in range(mask.size(1)):
        values = uncertainty[:,j][mask[:,j].bool()]
        order = math.ceil(.95 * (len(values)+1))
        cutoff.append(values.kthvalue(order).values if order <= len(values) else values.new_tensor(float("inf")))
    net.register_buffer("cutoff", torch.stack(cutoff))


def probability(net,x,m):
    return net(x,m)[0]

def temperature(prob,y):
    # NLL is convex in inverse temperature. Locate its minimum by bisection.
    logits=prob.double().clamp_min(1e-12).log()
    selected=logits.gather(1,y[:,None]).mean()
    def derivative(scale):
        return ((logits*torch.softmax(scale*logits,1)).sum(1).mean()-selected).item()
    lo,hi=0.,1.
    while hi<65536 and derivative(hi)<0:
        hi*=2
    for _ in range(40):
        mid=(lo+hi)/2
        if derivative(mid)<0: lo=mid
        else: hi=mid
    return (lo+hi)/2

def train(parts,mode,seed,model_class=None,native_mode=None):
    (x,m,y),test,val=parts
    torch.manual_seed(seed)
    cls=Baseline if mode in BASE else PreviousModel if mode=="previous_direct" else Model
    cls=model_class or cls
    model=cls([v.shape[1] for v in x],int(y.max())+1,"no_residual" if mode=="previous_direct" else (native_mode or mode)).to(DEV)
    opt=torch.optim.Adam(model.parameters())
    levels=m.new_tensor([0,.2,.5,.9])
    for epoch in range(40):
        stage=1 if epoch<5 else 2 if epoch<10 else 3
        if stage==2 and mode in BASE|{"uniform"}: continue
        gen=torch.Generator(device=DEV).manual_seed(seed*100+epoch)
        for b in torch.randperm(len(y),generator=gen,device=DEV).split(256 if len(y)<2000 else 1024):
            mask=m[b]
            ref=[v[b] for v in x]
            noise=levels[torch.randint(4,mask.shape,device=DEV,generator=gen)]*mask
            xx=[v+torch.randn(v.shape,generator=gen,device=DEV)*noise[:,i,None] for i,v in enumerate(ref)]
            if mode in BASE:
                _,loss=model(xx,mask,y[b],y[b,None].expand_as(mask))
            else:
                _,loss,_=model(xx,mask,y[b],ref,noise,stage)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    model.eval()
    if mode=="filtered_tmc": fit_filter(model,val)
    results=[]
    with torch.no_grad():
        scale=temperature(probability(model,*val[:2]),val[2])
        for cond in ["clean","noise20","noise50","noise90","missing","cross"]:
            xx,_,mask,yy,_,noise=perturb(test,seed+10000,cond)
            output=model(xx,mask)
            p=output[0]
            row=dict(condition=cond,inv_temperature=scale,**scores(p,yy))
            cal=(p.clamp_min(1e-12).log()*scale).softmax(1)
            assert torch.isfinite(cal).all()
            for key,value in scores(cal,yy).items(): row["cal_"+key]=value
            if mode=="full":
                model.mode="fixed_uniform"
                row["switch_uniform_f1"]=scores(probability(model,xx,mask),yy)["f1"]
                model.mode=mode
                if cond.startswith("noise"):
                    valid=mask.bool()
                    truth=(noise[valid]>0).cpu().numpy()
                    for key,detect in [("risk",output[2]["ro"]),("energy",torch.stack([v.square().mean(1) for v in xx],1))]:
                        row[key+"_auc"],row[key+"_ap"]=binary_scores(truth,detect[valid].cpu().numpy())
            results.append(row)
    return results

def main(methods=MODES):
    folder=ROOT/"results"
    folder.mkdir(exist_ok=True)
    for seed in [42,43,44]:
        for name in SETS:
            parts=load(name,True)
            for mode in methods:
                file=folder/f"{name}-{mode}-{seed}.json"
                if file.exists(): continue
                rows=train(parts,mode,seed)
                tmp=file.with_suffix(".tmp")
                tmp.write_text(json.dumps(rows,allow_nan=False))
                tmp.replace(file)
                print(name,mode,seed,flush=True)

if __name__=="__main__": main()
