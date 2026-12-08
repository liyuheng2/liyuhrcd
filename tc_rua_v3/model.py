from v2 import Model, t, nn, F, math, log, norm, avg, dual, utility

class V3(Model):
    def __init__(self,dims,k,mode):
        super().__init__(dims,k,mode)
        self.level=nn.Linear(19,4)
        self.readout=nn.Linear(35,1,bias=False)
        nn.init.zeros_(self.readout.weight)
        self.register_buffer('levels',t.tensor([0.,.2,.5,.9]))

    def latent(self,index,z,e,*values):
        tag=self.tasks[index].expand(*z.shape[:2],-1)
        mu,lv=self.q(t.cat([z,e,tag,t.stack(values,-1)],-1)).chunk(2,-1)
        sd=(lv/2).exp()
        kl=(mu.square()+lv.exp()-lv-1)/2
        u=mu
        if self.training and self.mode!='det':
            u=mu+t.randn_like(mu)*sd
        if self.mode=='conditions': u=u*0
        if not self.training:
            self.stats.append((kl,mu,sd))
        a=t.cat([u,tag],-1)
        return (self.level(a) if index==0 else self.head(a).squeeze(-1)),kl.mean(-1),u

    def forward(self,x,m,y=None,clean=None,noise=None,stage=3,src=None):
        if stage==1: return super().forward(x,m,y,clean,noise,stage)
        self.stats=[]
        mode=self.mode
        z,l,p,H,D=self.encode(x)
        e=self.emb.detach().expand_as(z)
        h,d=H.detach(),D.detach()
        b=t.stack([a[0](v) for a,v in zip(self.adapters,x)],1)
        o=self.obs(b.detach() if stage==2 else b)
        g=t.stack([v.square().mean(1).log1p() for v in x],1)
        if mode=='no_energy': g=g*0
        logits,ko,uo=self.latent(0,o,e,h,g,g*0)
        ro=(logits.softmax(-1)*self.levels).sum(-1).detach()
        da,ka,ua=self.latent(1,o,e,h,g,ro)
        ba,bc=2*h-1,2*d-1
        a=da if mode=='standard' else da+ba
        ra=a.sigmoid().detach()
        i,j=self.pairs
        pm=m[:,i]*m[:,j]
        pair=lambda v:(v[:,i]+v[:,j])/2
        dc,kc,_=self.latent(2,(z[:,i]-z[:,j]).abs().detach(),pair(e),d,pair(ro),pair(ra))
        c=dc if mode=='standard' else dc+bc
        if not self.training: self.last_c,self.last_o=c.sigmoid(),ro
        edge=c.sigmoid().detach()*pm*(ra[:,i]-ra[:,j])
        ctx=t.zeros_like(h).index_add(1,i,edge).index_add(1,j,-edge)/(m.sum(1,True)-1).clamp_min(1)
        if mode=='no_context': ctx=ctx*0
        u=t.cat([uo,ua],-1)
        if mode=='shuffle': u=u.roll(1,0)
        q=self.readout(t.cat([u,t.stack([ro,ra,ctx],-1)],-1)).squeeze(-1).masked_fill(m==0,-t.inf).softmax(1)
        spread=q.amax(1,True)-q.masked_fill(m==0,1).amin(1,True)
        lam=1 if mode=='direct' else .5 if mode=='fixed_mix' else (1+spread.detach())/2
        w=norm(m)+lam*(q-norm(m))
        out=dual(p,l,w)
        if clean is None: return out,None,{}
        if src is None: src=y[:,None].expand_as(m)
        with t.no_grad():
            ta=1-self.encode(clean)[2].gather(2,src[...,None]).squeeze(-1)
            tc=(src[:,i]!=src[:,j]).float()
            target=utility(p,l,m,y)
            level=(noise[...,None]-self.levels).abs().argmin(-1)
        bce=lambda r,v,mask:avg(F.binary_cross_entropy_with_logits(r,v,reduction='none'),mask)/math.log(2)
        eo=avg(F.cross_entropy(logits.transpose(1,2),level,reduction='none'),m)/math.log(4)
        ea,ec=bce(a,ta,m),bce(c,tc,pm)
        kl=avg(ko,m)+avg(ka,m)+avg(kc,pm)
        risk=(eo+ea+ec+(0 if mode in ('det','no_kl') else kl))/3
        rua=avg((target*(log(target)-log(q))).sum(1),m.sum(1)>1)
        uni=-(log(p).gather(2,src[...,None]).squeeze(-1)*norm(m)).sum(1).mean()
        loss=risk if stage==2 else risk+uni+F.nll_loss(log(out),y)+(0 if mode=='no_rua' else rua)
        aux={}
        if not self.training:
            aux=dict(o_acc=avg((logits.argmax(-1)==level).float(),m),ro=avg(ro,m),rua=rua,
                     a_gain=bce(ba,ta,m)-ea,c_gain=bce(bc,tc,pm)-ec,spread=spread.mean())
            for key,(k,v,s),mask in zip('OAC',self.stats,[m,m,pm]):
                if mask.sum()<2: continue
                aux[key]=[k[mask.bool()].mean(0).tolist(),v[mask.bool()].var(0).mean().item(),avg(s.mean(-1),mask).item()]
        return out,loss,aux



