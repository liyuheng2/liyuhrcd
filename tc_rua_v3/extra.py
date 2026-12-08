"""Feature-level QMF and trainable gate controls."""
import run
from model import Model, nn, t, F, log, avg, norm

class Dynamic(Model):
    def __init__(self,dims,k,mode):
        super().__init__(dims,k,mode)
        self.gate=nn.Linear(64,1)
        self.register_buffer('history',t.zeros(self.rows,len(dims)))

    def forward(self,x,m,y=None,clean=None,noise=None,stage=3):
        z,l,p,_,_=self.encode(x)
        quality=l.logsumexp(-1)/10
        if self.mode=='gate':
            w=self.gate(z).squeeze(-1).masked_fill(m==0,-t.inf).softmax(1)
            out=(w[...,None]*p).sum(1)
        else:
            out=((quality.detach()*m)[...,None]*l).sum(1).softmax(-1)
        if not self.training:
            return out,None,{}
        nll=-l.log_softmax(-1).gather(-1,y[:,None,None].expand(-1,m.size(1),1)).squeeze(-1)
        loss=F.nll_loss(log(out),y)+(nll*norm(m)).sum(1).mean()
        if self.mode=='qmf':
            self.history[self.idx]+=nll.detach()*m
            hist=self.history[self.idx]
            span=(self.history.amax(0)-self.history.amin(0)).clamp_min(1e-8)
            gap=(hist.roll(-1,0)-hist)/span
            rank=(gap.abs()-gap.sign()*(quality-quality.roll(-1,0))).relu()
            loss=loss+avg(rank,m*m.roll(-1,0)*(gap!=0))
        return out,loss,{}

if __name__=='__main__':
    import json, sys
    dest=run.ROOT/'results'
    dest.mkdir(exist_ok=True)
    for name in run.SETS:
        (x,m,y),test=run.load(name)
        for seed in list(map(int,sys.argv[1:])) or [42]:
            for mode in ['gate','qmf']:
                path=dest/f'{name}-{mode}-{seed}.json'
                if path.exists(): continue
                t.manual_seed(seed)
                Dynamic.rows=len(y)
                net=Dynamic([v.size(1) for v in x],int(y.max())+1,mode).to(run.DEV)
                opt=t.optim.Adam(net.parameters())
                rng=t.Generator(device=run.DEV).manual_seed(seed)
                levels=t.tensor([0.,.2,.5,.9],device=run.DEV)
                batch=256 if len(y)<2000 else (1024 if len(y)<20000 else 4096)
                for epoch in range(35):
                    for b in t.randperm(len(y),generator=rng,device=run.DEV).split(batch):
                        mask=m[b]
                        noise=levels[t.randint(4,mask.shape,generator=rng,device=run.DEV)]*mask
                        xx=[v[b]+t.randn(v[b].shape,device=run.DEV,generator=rng)*noise[:,i,None] for i,v in enumerate(x)]
                        net.idx=b
                        opt.zero_grad(set_to_none=True)
                        _,loss,_=net(xx,mask,y[b])
                        loss.backward()
                        opt.step()
                result=run.evaluate(net,test,seed)
                path.write_text(json.dumps(result,allow_nan=False))
                print(name,mode,seed,result['clean']['acc'],flush=True)

