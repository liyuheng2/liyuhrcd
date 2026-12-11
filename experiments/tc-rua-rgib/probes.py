"""Fixed linear probes on frozen encoders. Fit on train, score on test."""
from run import SETS, SEEDS, ROOT, train
from data import load
import torch
from torch.nn import functional as F
import csv
import numpy as np


@torch.no_grad()
def features(net, parts, seed):
    x,mask,y=parts
    noisy=[]
    for j,v in enumerate(x):
        generator=torch.Generator(device=v.device).manual_seed(seed*100+j)
        noisy.append(v+.9*torch.randn(v.shape,device=v.device,generator=generator))
    def encode(values):
        b=torch.stack([F.gelu(layer(v)) for layer,v in zip(net.adapters,values)],1)
        return net.semantic(b),net.encode(values)[0]
    pairs=list(zip(encode(x),encode(noisy)))
    return [(a[mask.bool()].cpu().numpy(),b[mask.bool()].cpu().numpy()) for a,b in pairs],y[:,None].expand_as(mask)[mask.bool()].cpu().numpy()


def design(x):
    return np.column_stack([x,np.ones(len(x))])


def probe_rows():
    for dataset in SETS:
        tr,te=load(dataset)
        for seed in SEEDS:
            for mode in ('full','fixed','fixed_cond','no_ib'):
                net,_=train(tr,te,mode,seed,return_net=True)
                train_pairs,yt=features(net,tr,seed)
                test_pairs,y=features(net,te,seed+10000)
                for layer,(a,b),(c,d) in zip(('semantic','posterior_mean'),train_pairs,test_pairs):
                    k=int(yt.max())+1
                    weights=np.linalg.lstsq(design(a),np.eye(k)[yt],rcond=None)[0]
                    detector=np.linalg.lstsq(design(np.vstack([a,b])),np.repeat([0.,1.],len(a)),rcond=None)[0]
                    acc=((design(c)@detector<.5).mean()+(design(d)@detector>=.5).mean())/2
                    spread=((c-c.mean(0))**2).sum(1).mean()
                    yield dict(dataset=dataset,seed=seed,method=mode,layer=layer,
                               clean_acc=((design(c)@weights).argmax(1)==y).mean(),
                               noisy_acc=((design(d)@weights).argmax(1)==y).mean(),
                               noise_acc=acc,relative_drift=np.sqrt(((c-d)**2).sum(1).mean()/max(spread,1e-12)))


if __name__=='__main__':
    path=ROOT/'probes.csv'
    temp=path.with_suffix('.tmp')
    with temp.open('w',newline='') as f:
        writer=None
        for row in probe_rows():
            if writer is None:
                writer=csv.DictWriter(f,fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            f.flush()
    temp.replace(path)

