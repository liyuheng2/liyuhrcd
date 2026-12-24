"""For raw (not standardized), pre-extracted features; mask must be binary."""
import argparse
from pathlib import Path
import numpy as np
import torch
from experiment import restore

@torch.inference_mode()
def predict(checkpoint,features,mask,device="cpu"):
    net,obj=restore(Path(checkpoint),device)
    m=torch.as_tensor(mask,device=device,dtype=torch.float32)
    if m.ndim!=2 or len(features)!=len(obj['dims']) or m.size(1)!=len(features):
        raise ValueError("Check the feature list and B x M mask against the saved model")
    normed=[]
    for i,(x,(mu,sd),d) in enumerate(zip(features,obj['stats'],obj['dims'])):
        val=torch.as_tensor(x,device=device,dtype=torch.float32)
        if val.shape!=(m.size(0),d):
            raise ValueError(f"Bad input dimensions in modality {i}")
        z=torch.where(m[:,i,None].bool(),(val-mu)/sd,0.)
        if not torch.isfinite(z).all():
            raise ValueError("Observed features must be finite")
        normed.append(z)
    prob,_,aux=net(normed,m)
    return {k:v.cpu().numpy() for k,v in dict(prob=prob,label=prob.argmax(-1),**aux).items()}

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint',type=Path)
    p.add_argument('input_npz',type=Path)
    p.add_argument('output_npz',type=Path)
    p.add_argument('--device',default='cpu')
    args=p.parse_args()
    with np.load(args.input_npz,allow_pickle=False) as r:
        m=r['mask']
        pred=predict(args.checkpoint,[r[f'x{i}'] for i in range(m.shape[1])],m,args.device)
    with args.output_npz.open('xb') as fp:
        np.savez_compressed(fp,**pred)
