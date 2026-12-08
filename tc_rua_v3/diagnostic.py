import run as r
from run import t, DEV, ROOT, scores, json
import numpy as np
def ranks(x):
    _,inv,n=np.unique(x,return_inverse=True,return_counts=True)
    return (n.cumsum()-(n-1)/2)[inv]
def spearmanr(a,b):
    return [np.corrcoef(ranks(a),ranks(b))[0,1]]
def roc_auc_score(y,x):
    y=np.asarray(y,dtype=bool)
    n=y.sum()
    return (ranks(x)[y].sum()-n*(n+1)/2)/(n*(len(y)-n))


@t.no_grad()
def diagnostic(net,test,seed):
    net.eval()
    x,m,y=test
    t.manual_seed(seed+20000)
    idx=t.multinomial(m,1).flatten()
    xx=[]
    src=y[:,None].expand_as(m).clone()
    for i,v in enumerate(x):
        valid=(y[:,None]!=y[None,:]) & m[:,i].bool()[None,:]
        donor=t.rand(valid.shape,device=DEV).masked_fill(~valid,-1).argmax(1)
        use=(idx==i)&(m.sum(1)>1)&valid.any(1)
        xx.append(t.where(use[:,None],v[donor],v))
        src[:,i]=t.where(use,y[donor],y)
    pred,_,a=net(xx,m,y,xx,t.zeros_like(m),src=src)
    i,j=net.pairs
    mask=(m[:,i]*m[:,j]).bool()

    pos=net.last_c[mask & (src[:,i]!=src[:,j])]
    net(x,m)
    normal=net.last_c[mask]
    auc=roc_auc_score([0]*len(normal)+[1]*len(pos),t.cat([normal,pos]).cpu().numpy())
    noise=net.levels[t.randint(4,m.shape,device=DEV)]*m
    noisy=[v+t.randn_like(v)*noise[:,i,None] for i,v in enumerate(x)]
    _,_,aux=net(noisy,m,y,x,noise)
    rho=spearmanr(noise[m.bool()].cpu().numpy(),net.last_o[m.bool()].cpu().numpy())[0]
    return dict(mismatch_acc=scores(pred,y)['acc'],auc=float(auc),rho=float(rho),o_acc=aux['o_acc'].item(),c_gain=a['c_gain'].item())

if __name__=='__main__':
    r.evaluate=diagnostic
    dest=ROOT/'diagnostics'
    dest.mkdir(exist_ok=True)
    for name in r.SETS:
        parts=r.load(name)
        for seed in (42,43,44):
            for mode in ('full','swap'):
                path=dest/f'{name}-{mode}-{seed}.json'
                if path.exists(): continue
                data=r.run(name,parts,mode,seed)
                path.write_text(json.dumps(data,allow_nan=False))


