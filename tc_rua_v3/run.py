import os, json, time, sys
from pathlib import Path
import numpy as np
from model import V3
from v2 import Model, t, log

ROOT=Path(__file__).resolve().parent
DATA=Path(os.environ.get('RUA_DATA', ROOT/'data/features'))
DEV='cuda' if t.cuda.is_available() else 'cpu'
SETS='ch_sims cmu_mosi mintrec meld_small iemocap'.split()
MODES='v2 uniform early prob logit entropy tmc'.split()
BASE=MODES[1:7]
NEW='full no_kl det standard no_rua no_context fixed_mix direct no_energy conditions swap'.split()
MODES=NEW+MODES

def load(name):
    parts=[]
    ids=[]
    for split in ('train','test','val'):
        with np.load((Path(os.environ.get("MINT_DATA",DATA)) if name=="mintrec" else DATA)/name/(split+'.npz')) as d:
            ids.append(set(d['ids'].tolist()))
            if split=='val': continue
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

@t.no_grad()
def evaluate(net,test,seed):
    net.eval()
    x,m,y=test
    t.manual_seed(seed+10000)
    eps=[t.randn_like(v) for v in x]
    idx=t.multinomial(m,1)
    one=t.zeros_like(m).scatter_(1,idx,1)*(m.sum(1,True)>1)
    results={}
    for condition,a in [('clean',0),('noise20',.2),('noise50',.5),('noise90',.9),('missing',0),('all90',.9)]:
        mask=m-one if condition=='missing' else m
        noise=(m if condition=='all90' else one)*a
        xx=[(v+e*noise[:,i,None])*mask[:,i,None] for i,(v,e) in enumerate(zip(x,eps))]
        p,_,aux=net(xx,mask,y,x if net.mode in ('full','swap') else None,noise)
        assert p.isfinite().all() and (p.sum(1)-1).abs().max()<1e-4
        s=scores(p,y)
        if net.mode in ('full','swap'):
            s.update({k:v if isinstance(v,list) else v.item() for k,v in aux.items()})
            original=net.mode
            net.mode='shuffle'
            ps,_,aa=net(xx,mask,y,x,noise)
            net.mode=original
            s.update(shuffle_acc=scores(ps,y)['acc'],shuffle_rua=aa['rua'].item())
        results[condition]=s
    return results

def run(name,parts,mode,seed):
    start=time.time()
    (x,m,y),test=parts
    t.manual_seed(seed)
    net=(V3 if mode in NEW else Model)([v.size(1) for v in x],int(y.max())+1,mode).to(DEV)
    opt=t.optim.Adam(net.parameters())
    rng=t.Generator(device=DEV).manual_seed(seed)
    levels=t.tensor([0.,.2,.5,.9],device=DEV)
    batch=256 if len(y)<2000 else (1024 if len(y)<20000 else 4096)
    for epoch in range(40):
        stage=1 if epoch<5 else 2 if epoch<10 else 3
        if mode in BASE and stage==2: continue
        for b in t.randperm(len(y),generator=rng,device=DEV).split(batch):
            clean=[v[b] for v in x]
            mask=m[b]
            kw={}
            if mode=='swap' and stage>1:
                src=y[b,None].expand_as(mask).clone()
                chosen=t.multinomial(mask,1,generator=rng).flatten()
                active=(t.arange(len(b),device=DEV)%2==0)&(mask.sum(1)>1)
                for col,v in enumerate(clean):
                    valid=(y[b,None]!=y[b][None,:]) & mask[:,col].bool()[None,:]
                    use=active & (chosen==col) & valid.any(1)
                    donor=t.rand(valid.shape,device=DEV,generator=rng).masked_fill(~valid,-1).argmax(1)
                    clean[col]=t.where(use[:,None],v[donor],v)
                    src[:,col]=t.where(use,y[b][donor],y[b])
                kw['src']=src
            noise=levels[t.randint(4,mask.shape,generator=rng,device=DEV)]*mask
            xx=[v+t.randn(v.shape,device=DEV,generator=rng)*noise[:,i,None] for i,v in enumerate(clean)]
            opt.zero_grad(set_to_none=True)
            _,loss,_=net(xx,mask,y[b],clean,noise,stage,**kw)
            loss.backward()
            opt.step()
    result=evaluate(net,test,seed)
    print(name,mode,seed,round((result['clean']['acc'] if 'clean' in result else result['auc']),4),round(time.time()-start,2),flush=True)
    return result

if __name__=='__main__':
    print(t.__version__,DEV,flush=True)
    dest=ROOT/'results'
    dest.mkdir(exist_ok=True)
    for name in SETS:
        parts=load(name)
        for seed in (list(map(int,sys.argv[1:])) or [42]):
            for mode in MODES:
                path=dest/f'{name}-{mode}-{seed}.json'
                if not path.exists():
                    result=run(name,parts,mode,seed)
                    path.write_text(json.dumps(result,allow_nan=False))
        del parts



