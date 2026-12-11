import os
from pathlib import Path
import numpy as np
import torch as t

DATA=Path(os.environ.get("RUA_DATA","data/features"))
DEV="cuda" if t.cuda.is_available() else "cpu"
log=lambda x:x.clamp_min(1e-8).log()

def load(name, include_val=False):
    parts=[]
    ids=[]
    for split in ('train','test','val'):
        with np.load((Path(os.environ.get("MINT_DATA",DATA)) if name=="mintrec" else DATA)/name/(split+'.npz')) as d:
            ids.append(set(d['ids'].tolist()))
            if split=='val' and not include_val: continue
            m=t.tensor(d['mask'],device=DEV).float()
            y=t.tensor(d['y'],device=DEV).long()
            assert m.sum(1).min()>0 and len(ids[-1])==len(y)
            x=[t.tensor(d['x'+str(i)],device=DEV).float() for i in range(m.size(1))]
            parts.append((x,m,y))
    assert sum(map(len,ids))==len(set.union(*ids)), 'split ID overlap'
    for i,v in enumerate(parts[0][0]):
        sd,mu=t.std_mean(v[parts[0][1][:,i].bool()],0)
        for xx,mm,_ in parts:
            xx[i]=((xx[i]-mu)/sd.clamp_min(1e-6))*mm[:,i,None]
            assert xx[i].isfinite().all()
    return parts

def scores(p,y):
    k=p.size(1)
    conf,pred=p.max(1)
    cm=t.bincount(y*k+pred,minlength=k*k).view(k,k)
    ok=(y==pred).float()
    bins=(conf*10).long().clamp_max(9)
    ece=t.zeros(10,device=DEV).scatter_add_(0,bins,conf-ok).abs().sum()/len(y)
    return dict(acc=ok.mean().item(),f1=(2*cm.diag()/(cm.sum(0)+cm.sum(1)).clamp_min(1)).mean().item(),
                nll=-log(p.gather(1,y[:,None])).mean().item(),ece=ece.item())

def perturb(parts, seed, condition):
    x, mask, labels = parts
    rng=np.random.default_rng(seed)
    y=labels.cpu().numpy()
    available=mask.cpu().numpy().astype(bool)
    n, views=available.shape
    rows=np.arange(n)
    col=np.where(available,rng.random(available.shape),-1).argmax(1)
    eligible=available.sum(1)>1
    kinds=(rng.choice(['clean','noise','same','cross','missing'],n)
           if condition=='train' else np.full(n,condition))
    source=np.tile(y[:,None],(1,views))
    refs=list(x)
    masks=available.copy()
    tensors=[]
    levels=np.array([.2,.5,.9])
    noise=np.zeros_like(source,dtype=np.float32)
    for j,v in enumerate(x):
        indices=rows.copy()
        chosen=(j==col)&eligible
        masks[chosen & (kinds=='missing'),j]=False
        for label in np.unique(y):
            for kind in ('same','cross'):
                subset=rows[chosen & (kinds==kind) & (y==label)]
                pool=rows[available[:,j] & ((y==label) if kind=='same' else (y!=label))]
                if not len(subset) or len(pool)<(2 if kind=='same' else 1):
                    continue
                if kind=='same':
                    own=np.searchsorted(pool,subset)
                    picks=(own+rng.integers(1,len(pool),len(subset)))%len(pool)
                    indices[subset]=pool[picks]
                else:
                    indices[subset]=rng.choice(pool,len(subset))
        source[:,j]=y[indices]
        refs[j]=v[t.as_tensor(indices,device=DEV)]
        strength=np.zeros(n,dtype=np.float32)
        selected=(j==col)&np.isin(kinds,['noise','noise20','noise50','noise90'])
        strength[selected]=(rng.choice(levels,selected.sum()) if condition=='train'
                            else {'noise20':.2,'noise50':.5,'noise90':.9}.get(condition,0))
        noise[:,j]=strength
        g=t.Generator(device=DEV).manual_seed(seed*31+j)
        eps=t.randn(v.shape,device=DEV,generator=g)
        tensors.append((refs[j]+eps*t.as_tensor(strength,device=DEV)[:,None])
                       *t.as_tensor(masks[:,j],device=DEV)[:,None])
    return tensors,refs,t.as_tensor(masks,device=DEV).float(),labels,t.as_tensor(source,device=DEV),t.as_tensor(noise,device=DEV)


