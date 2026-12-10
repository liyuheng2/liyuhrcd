"""Shared classifier, hierarchical risk bottleneck and fusion."""
import math
import torch as t
from torch import nn
import torch.nn.functional as F

EPS = 1e-8

def log(x):
    return x.clamp_min(EPS).log()

def norm(x):
    return x / x.sum(1, keepdim=True).clamp_min(EPS)

def avg(x, mask):
    return (x * mask).sum() / mask.sum().clamp_min(1)

def dual(p, l, w):
    return ((p*w[...,None]).sum(1)+(l*w[...,None]).sum(1).softmax(-1))/2

def utility(p,l,m,y):
    w=norm(m)[...,None]
    a=(p*w).sum(1,True)
    b=(l*w).sum(1,True).softmax(-1)
    true=F.one_hot(y,p.size(-1))[:,None,:]
    h=((p+b*(l-(b*l).sum(-1,True)))*true).sum(-1)/((a+b)*true).sum(-1).clamp_min(EPS)
    u=(h-(w.squeeze(-1)*h).sum(1,True)).tanh()*m
    return norm(u.exp()*m),u.abs()

def previous(p,l,m,y):
    n=m.sum(1,True).unsqueeze(-1)
    def leave(x):
        return ((x*m[...,None]).sum(1,True)-x)/(n-1).clamp_min(1)
    minus=(leave(p)+leave(l).softmax(-1))/2
    ref=dual(p,l,norm(m))
    gain=log(ref.gather(1,y[:,None]))-log(minus.gather(2,y[:,None,None].expand(-1,m.size(1),1)).squeeze(-1))
    return norm(gain.tanh().exp()*m)

def edl(a,y):
    # Expected cross entropy plus KL to uniform after removing true evidence.
    k=a.shape[-1]
    b=1+(a-1)*(1-y)
    s=b.sum(-1)
    kl=s.lgamma()-b.lgamma().sum(-1)-math.lgamma(k)
    kl+=((b-1)*(b.digamma()-s.digamma()[...,None])).sum(-1)
    return a.sum(-1).digamma()-(a.digamma()*y).sum(-1)+kl

class Model(nn.Module):
    def __init__(self,dims,k,mode):
        super().__init__()
        h=64
        self.mode=mode
        self.adapters=nn.ModuleList(nn.Sequential(nn.Linear(d,h),nn.LayerNorm(h),nn.GELU()) for d in dims)
        self.emb=nn.Parameter(t.zeros(len(dims),h))
        self.enc=nn.Sequential(nn.Linear(h,h),nn.GELU(),nn.Linear(h,h))
        self.cls=nn.Linear(h,k)
        self.obs=nn.Linear(h,h)
        self.q=nn.Sequential(nn.Linear(2*h+6,h),nn.GELU(),nn.Linear(h,32))
        self.head=nn.Sequential(nn.Linear(19,h),nn.GELU(),nn.Linear(h,1))
        self.register_buffer('tasks',t.eye(3))
        self.register_buffer('pairs',t.triu_indices(len(dims),len(dims),1))
        if mode=='early':
            self.early=nn.Sequential(nn.Linear(sum(dims),h),nn.LayerNorm(h),nn.GELU(),nn.Linear(h,k))

        self.readout=nn.Linear(50,1,bias=False)
        nn.init.zeros_(self.readout.weight)

    def encode(self,x):
        z=self.enc(t.stack([a(v) for a,v in zip(self.adapters,x)],1)+self.emb)
        l=self.cls(z)
        p=l.softmax(-1)
        H=-(p*log(p)).sum(-1)/math.log(p.size(-1))
        i,j=self.pairs
        a,b=p[:,i],p[:,j]
        D=((a*log(a)+b*log(b)-(a+b)*log((a+b)/2)).sum(-1)/(2*math.log(2))).clamp(0,1)
        return z,l,p,H,D

    def ib(self,task,z,e,*scalars):
        tag=self.tasks[task].expand(*z.shape[:2],-1)
        v=t.cat([z,e,tag,t.stack(scalars,-1)],-1)
        hidden=self.q[:2](v)
        mu,lv=self.q[2](hidden).chunk(2,-1)
        u=mu
        kl=(mu.square()+lv.exp()-lv-1).mean(-1)/2
        if self.mode=='no_ib':
            kl=kl*0
        elif self.training:
            u=mu+t.randn_like(mu)*(lv/2).exp()
        risk_input=u
        if self.mode=='no_kl': kl=kl*0
        r=self.head(t.cat([risk_input,tag],-1)).squeeze(-1)
        return (r.tanh() if task==1 else r.sigmoid()),kl,u

    def forward(self,x,m,y=None,clean=None,noise=None,stage=3):
        mode=self.mode
        if mode=='early':
            l=self.early(t.cat([v*m[:,i,None] for i,v in enumerate(x)],1))
            return l.softmax(-1),F.cross_entropy(l,y) if self.training else None,{}
        z,l,p,H,D=self.encode(x)
        if mode=='tmc':
            k=l.size(-1)
            evidence=F.softplus(l)*m[...,None]
            joint=k*((1+evidence/k).prod(1)-1)+1
            loss=None
            if self.training:
                target=F.one_hot(y,k).float()
                loss=edl(joint,target).mean()+avg(edl(evidence+1,target[:,None]),m)
            return joint/joint.sum(-1,True),loss,{}
        w=norm(m)
        aux={}
        if stage==1 or mode in ('uniform','prob','logit','entropy'):
            if mode=='entropy':
                w=norm(m*(1-H.detach()+EPS))
            if mode=='prob':
                out=(p*w[...,None]).sum(1)
            elif mode=='logit':
                out=(l*w[...,None]).sum(1).softmax(-1)
            else:
                out=dual(p,l,w)
        else:
            h,d=H.detach(),D.detach()
            e=self.emb.detach().expand_as(z)
            isolate=stage==2
            b=t.stack([a[0](v) for a,v in zip(self.adapters,x)],1)
            o=self.obs(b.detach() if isolate else b)
            zero=t.zeros_like(h)
            ro,ko,uo=self.ib(0,o,e,h,zero,zero)
            if mode=='no_o': ro,uo=zero,uo*0
            dh,ka,ua=self.ib(1,o,e,h,ro.detach(),zero)
            ra=dh if mode=='E6' else (h-dh).clamp(0,1)
            i,j=self.pairs
            if mode=='no_a': ra,ua=zero,ua*0
            pair=lambda v:(v[:,i]+v[:,j])/2
            pm=m[:,i]*m[:,j]
            ds=(z[:,i]-z[:,j]).abs()
            normal,kc,uc=self.ib(2,ds.detach() if isolate else ds,pair(e),d,pair(ro).detach(),pair(ra).detach())
            rc=((1-ra[:,i])*(1-ra[:,j])*d-normal).relu()
            edge=uc*((1+rc.detach())*pm)[...,None]
            ctx=t.zeros_like(ua).index_add(1,i,edge).index_add(1,j,edge)
            ctx=ctx/(m.sum(1,True)-1).clamp_min(1)[...,None]
            cross=ctx if mode=='no_a' else ua*ctx
            if mode=='no_context': cross=cross*0
            features=t.cat([uo,ua,cross,ro.detach()[...,None],ra.detach()[...,None]],-1)
            if mode=='risk_only': features=t.cat([features[...,:48]*0,features[...,48:]],-1)
            if mode=='latent': features=t.cat([features[...,:48],features[...,48:]*0],-1)
            score=self.readout(features).squeeze(-1)
            q=(score.tanh() if mode=='E5' else score).masked_fill(m==0,-t.inf).softmax(1)
            w=(norm(m)+q)/2 if mode=='legacy' else q
            out=dual(p,l,w.detach() if mode in ('stop',) else w)
            aux=dict(ro=ro,ra=ra,dh=dh,normal=normal,w=w,rc=rc,qu=q,confidence=out.max(1).values)
            if clean is not None:
                with t.no_grad():
                    _,_,p0,h0,d0=self.encode(clean)
                    conf=(1-h0[:,i])*(1-h0[:,j])
                    target,impact=utility(p,l,m,y)
                    if mode in ('legacy','loo'):
                        target=previous(p,l,m,y)
                    if mode=='E4':
                        def step(a): return (a+(a*norm(m)[...,None]).sum(1,True))/2
                        true=F.one_hot(y,p.size(-1)).float()
                        gain=2*(log((((step(p)+step(l).softmax(-1))/2)*true[:,None]).sum(-1))-log((dual(p,l,norm(m))*true).sum(-1))[:,None])
                        target=t.where((gain*m).max(1,True).values>0,norm(gain.tanh().exp()*m),norm(m))
                    delta=H-h0
                    dc=conf*(D-d0).relu()
                def term(kl,err,ev,mask):
                    if True:
                        ev=ev*0
                    if mode=='shuffle_e':
                        ev=ev.roll(1,0)
                    omega=1/(1+ev)
                    return avg(kl*omega/avg(omega,mask).clamp_min(EPS)+err.square(),mask)
                ea=(dh-delta)/2
                if mode=='E6':
                    true=F.one_hot(y,p.size(-1))[:,None]
                    ref=(p0*true).sum(-1)
                    noise=1-(-(log(ref)-log((p.detach()*true).sum(-1))).relu()).exp()
                    ea=dh-(1-ref)
                if mode=='no_context': pm=pm*0
                ec=normal-conf*d0
                eo,ea_ev= noise,delta.abs()
                if mode not in ('risk_evidence','legacy'):
                    valid=m.sum(1,True)>1
                    eo=t.where(valid,(noise+impact)/2,noise)
                    ea_ev=t.where(valid,(ea_ev+impact)/2,ea_ev)
                    dc=(dc+t.maximum(impact[:,i],impact[:,j]))/2
                risk=((mode!='no_o')*term(ko,ro-noise,eo,m)+(mode!='no_a')*term(ka,ea,ea_ev,m)+term(kc,ec,dc,pm))/(2-int(mode in ('no_o','no_a'))+(pm.sum()>0).float())
                if mode=='shuffle_u':
                    target=norm((target.roll(1,0)+EPS)*m)
                rua=avg((target*(log(target)-log(q))).sum(1),m.sum(1)>1)
                aux.update(risk=risk,rua=rua,mae_o=avg((ro-noise).abs(),m),
                           mae_dh=avg((dh-delta).abs(),m),mae_c=avg(ec.abs(),pm),
                           top=avg((target.argmax(1)==q.argmax(1)).float(),m.sum(1)>1))
        loss=None
        if self.training:
            uni=-(log(p).gather(-1,y[:,None,None].expand(-1,m.size(1),1)).squeeze(-1)*norm(m)).sum(1).mean()
            loss=F.nll_loss(log(out),y)+uni
            if 'risk' in aux:
                loss=aux['risk'] if stage==2 else loss+aux['risk']+(0 if mode=='no_rua' else aux['rua'])
        return out,loss,aux




