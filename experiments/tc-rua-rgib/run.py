"""Fixed protocol. Dataset and method arguments select experiments, never tune them."""
import argparse
import copy
import json
import time
from pathlib import Path
import numpy as np
import os
import sys
if os.name == "nt":
    os.environ["PATH"] = str(Path(sys.base_prefix)/"bin") + os.pathsep + os.environ["PATH"]
import torch
from ranks import correlation, binary_scores

from data import DEV, load, scores, perturb
from rgib import RGIB
from baselines import Baseline
from v2 import Model

ROOT=Path(__file__).resolve().parent
SETS="ch_sims cmu_mosi mintrec meld_small iemocap".split()
BASE=["early","tmc","pdf","filtered_tmc"]
MODES=["full","fixed","fixed_cond","no_ib","only_o","shuffle","no_condition","no_c",
       "uniform","prior","teacher_u","no_stop","no_rua","v2"]+BASE
SEEDS=[42,43,44]
CONDITIONS="clean noise20 noise50 noise90 same cross missing".split()


def diagnostics(d,mask):
    result={}
    for key, valid in [('o',mask),('a',mask),('u',d['valid_u']),('c',d['pairs'])]:
        valid=valid.bool()
        pred=d[key][valid].cpu().numpy()
        truth=d[key+'t'][valid].cpu().numpy()
        if not len(pred):
            continue
        result[key+'_mae']=float(np.abs(pred-truth).mean())
        if np.ptp(truth)>0 and np.ptp(pred)>0:
            result[key+'_rho']=float(correlation(pred,truth))
        if key=='c' and np.unique(truth).size==2:
            result['c_auc'], result['c_ap']=binary_scores(truth,pred)

        if key=='u':
            result['u_sign']=float(((pred>.5)==(truth>.5)).mean())
            result['u_positive']=float((truth>.5).mean())
    result['kl']=float(d['base'][mask.bool()].mean())
    return result


@torch.no_grad()
def evaluate(net, teacher, test, seed, mode):
    net.eval()
    results={}
    for condition in CONDITIONS:
        xx,ref,mask,y,src,noise=perturb(test, 10000+seed, condition)
        if mode in BASE:
            pred,_=net(xx,mask)
        elif mode=='v2':
            pred,_,_=net(xx,mask)
        else:
            pred,_=net(xx,mask)
        assert pred.isfinite().all() and (pred.sum(1)-1).abs().max()<1e-4
        s=scores(pred,y)
        s['brier']=float((pred-torch.nn.functional.one_hot(y,pred.size(-1))).square().sum(1).mean())
        order=pred.max(1).values.argsort(descending=True,stable=True)
        errors=(pred.argmax(1)!=y)[order]
        s['aurc']=float((errors.cumsum(0)/torch.arange(1,len(y)+1,device=DEV)).mean())
        if mode=='full':
            _,diag=net.objective(xx,ref,mask,y,src,teacher,3)
            s.update(diagnostics(diag,mask))
        results[condition]=s
    return results


def train(train_set,test,mode,seed,val=None,return_net=False):
    start=time.perf_counter()
    x,m,y=train_set
    dims=[v.size(1) for v in x]
    k=int(y.max())+1
    torch.manual_seed(seed)
    if mode in BASE:
        net=Baseline(dims,k,mode)
    elif mode=='v2':
        net=Model(dims,k,'full')
    else:
        net=RGIB(dims,k,'full')
    net.to(DEV)
    opt=torch.optim.Adam(net.parameters())
    teacher=None
    for epoch in range(30):
        stage=1 if epoch<5 else 2 if epoch<10 else 3
        if epoch==5 and isinstance(net,RGIB):
            teacher=copy.deepcopy(net).eval().requires_grad_(False)
            net.mode=mode
        if stage==2 and mode in BASE:
            continue
        epoch_seed=seed*100+epoch
        xx,refs,mask,yy,src,noise=perturb(train_set,epoch_seed,'clean' if stage==1 else 'train')
        gen=torch.Generator(device=DEV).manual_seed(epoch_seed)
        for b in torch.randperm(len(y),device=DEV,generator=gen).split(256 if len(y)<2000 else 1024):
            batch=[v[b] for v in xx]
            ref=[v[b] for v in refs]
            if mode in BASE:
                _,loss=net(batch,mask[b],yy[b],src[b])
            elif mode=='v2':
                _,loss,_=net(batch,mask[b],yy[b],ref,noise[b],stage,source=src[b])
            else:
                loss,_=net.objective(batch,ref,mask[b],yy[b],src[b],teacher,stage)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    if mode == "filtered_tmc":
        fit_filter(net, val)
    if DEV=='cuda':
        torch.cuda.synchronize()
    seconds=time.perf_counter()-start
    if return_net:
        return net.eval(), teacher
    return dict(metrics=evaluate(net,teacher,test,seed,mode),seconds=seconds,
                parameters=sum(p.numel() for p in net.parameters()))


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

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--datasets',nargs='+',choices=SETS,default=SETS)
    parser.add_argument('--methods',nargs='+',choices=MODES,default=MODES)
    parser.add_argument('--seeds',nargs='+',type=int,default=SEEDS)
    args=parser.parse_args()
    dest=ROOT/'results'
    dest.mkdir(exist_ok=True)
    for ds in args.datasets:
        train_set,test,val=load(ds, include_val=True)
        for seed in args.seeds:
            for mode in args.methods:
                path=dest/f'{ds}-{mode}-{seed}.json'
                if path.exists():
                    continue
                result=train(train_set,test,mode,seed,val)
                result.update(dataset=ds,method=mode,seed=seed)
                temp=path.with_suffix('.tmp')
                temp.write_text(json.dumps(result,allow_nan=False))
                temp.replace(path)
                print(ds,seed,mode,round(result['seconds'],1),flush=True)

if __name__=='__main__':
    main()





