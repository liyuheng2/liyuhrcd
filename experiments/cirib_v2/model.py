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
        mu,lv=self.q(v).chunk(2,-1)
        u=mu
        mp,lp=self.q(t.cat([t.zeros_like(z),v[...,z.size(-1):]],-1)).chunk(2,-1)
        if self.mode=='fixed': mp,lp=0*mp,0*lp
        if self.mode=='shuffle': mp,lp=mp.roll(1,0),lp.roll(1,0)
        kl=(lp-lv+(lv-lp).exp()+(mu-mp).square()*(-lp).exp()-1).mean(-1)/2
        if self.mode=='no_ib':
            kl=kl*0
        elif self.training:
            u=mu+t.randn_like(mu)*(lv/2).exp()
        r=self.head(t.cat([u,tag],-1)).squeeze(-1)
        return r.sigmoid(),kl*0 if self.mode=="no_kl" else kl,u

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
            b=t.stack([a[0](v) for a,v in zip(self.adapters,x)],1)
            if stage==2: b,z=b.detach(),z.detach()
            o=self.obs(b)
            zero=h*0
            ro,ko,uo=self.ib(0,o,e,h,zero,zero)
            ra,ka,ua=self.ib(1,o,e,h,ro.detach(),zero)
            pair=m[:,:,None]*m[:,None,:]*(1-t.eye(m.size(1),device=m.device))
            pair=pair/pair.sum(-1,True).clamp_min(1)
            valid=m*(m.sum(1,True)>1)
            mat=pair.new_zeros(pair.shape)
            i,j=self.pairs
            mat[:,i,j]=mat[:,j,i]=d
            rc,kc,uc=self.ib(2,z-pair@z,e,(pair*mat).sum(-1),ro.detach(),ra.detach())
            uc=uc*valid[...,None]
            if mode=='no_c': uc=uc*0
            feat=t.cat([uo,ua,uc,ro.detach()[...,None],ra.detach()[...,None]],-1)
            score=self.readout(feat).squeeze(-1)
            if mode not in ('unbounded','E7'): score=score.tanh()
            q=score.masked_fill(m==0,-t.inf).softmax(1)
            out=dual(p,l,q)
            if clean is not None:
                with t.no_grad():
                    _,l0,p0,_,_=self.encode(clean)
                    truth=F.one_hot(y,p.size(-1)).float()
                    def ll(a):
                        return log((a*truth.view(len(y),*([1]*(a.ndim-2)),-1)).sum(-1))
                    def damage(a,b):
                        both=((a[:,:,None]+a[:,None,:])/2+((b[:,:,None]+b[:,None,:])/2).softmax(-1))/2
                        return ll(a)[:,None,:]-ll(both)
                    def g(x): return 1-(-x.relu()).exp()
                    O=g(ll(p0)-ll(p))
                    A=1-ll(p0).exp()
                    C=(pair*g(damage(p,l)-damage(p0,l0))).sum(-1)
                    def step(a): return (a+(a*w[...,None]).sum(1,True))/2
                    gain=2*(ll((step(p)+step(l).softmax(-1))/2)-ll(dual(p,l,w))[:,None])
                    target=norm(gain.tanh().exp()*m)
                    target=t.where((gain*m).max(1,True).values>0,target,w)
                    if mode in ('local','E7'): target=utility(p,l,m,y)[0]
                risk=(avg(ko+(ro-O)**2,m)+avg(ka+(ra-A)**2,m)+(0 if mode=='no_c' else avg(kc+(rc-C)**2,valid)))/3
                rua=avg((target*(log(target)-log(q))).sum(1),valid.sum(1)>0)
                aux=dict(mae_o=avg(abs(ro-O),m),mae_a=avg(abs(ra-A),m),mae_c=avg(abs(rc-C),valid),rua=rua,top=avg((target.argmax(1)==q.argmax(1)).float(),valid.sum(1)>0))
        loss=None
        if self.training:
            uni=-(log(p).gather(-1,y[:,None,None].expand(-1,m.size(1),1)).squeeze(-1)*norm(m)).sum(1).mean()
            loss=F.nll_loss(log(out),y)+uni
            if aux: loss=risk if stage==2 else loss+risk+(0 if mode=='no_rua' else rua)
        return out,loss,aux

