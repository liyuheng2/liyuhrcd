"""CPU checks. No input features required."""
import itertools
import torch as t
from model import Model, norm, log, dual, targets, disagreement, MODES

def main():
    t.manual_seed(8403)
    t.set_num_threads(1)
    for M in [1,2,3,5]:
        k=5
        m=t.tensor(list(itertools.product([0.,1.],repeat=M))[1:])
        n=len(m)
        y=t.randint(k,(n,))
        dims=[7+i for i in range(M)]
        x=[t.randn(n,u) for u in dims]
        clean=[t.randn_like(v) for v in x]
        reference=Model(dims,k).eval()
        _,_,l,p,_=reference.encode(x)
        _,_,l0,p0,_=reference.encode(clean)
        tg=targets(p,l,p0,l0,m,y)
        assert all(not a.requires_grad for a in tg.values())
        assert t.allclose(tg['g'],tg['b']-tg['O'],atol=1e-7)
        same=targets(p,l,p,l,m,y)
        assert same['O'].abs().max()<1e-6
        for i in range(M):
            idx=(m[:,i]>0)&(m.sum(1)>1)
            if not idx.any():
                continue
            mm=m.clone()
            mm[:,i]=0
            p1,l1=p.clone(),l.clone()
            p1[:,i]=p0[:,i]
            l1[:,i]=l0[:,i]
            def label_log(x):
                return log(x.gather(1,y[:,None])).flatten()
            keep=label_log(dual(p,l,norm(m)))
            remove=label_log(dual(p,l,norm(mm)))
            restore=label_log(dual(p1,l1,norm(m)))
            assert t.allclose(tg['b'][idx,i],(restore-remove).tanh()[idx],atol=1e-6)
            assert t.allclose(tg['g'][idx,i],(keep-remove).tanh()[idx],atol=1e-6)
        for mode in MODES:
            model=Model(dims,k,mode,beta=.31,gamma=1.3)
            for stage in [1,2,3]:
                model.train()
                model.set_stage(stage)
                model.zero_grad(set_to_none=True)
                p1,loss,aux=model(x,m,y,clean=clean,stage=stage)
                assert loss.isfinite()
                loss.backward()
                assert all(a.grad is None or t.isfinite(a.grad).all() for a in model.parameters())
                assert (model.cls.weight.grad is None)==(stage==2)
                assert (model.posterior[0].weight.grad is None)==(stage==1)
                if stage>1:
                    assert aux['risk'].isfinite()
                    assert t.allclose(aux['risk'],aux['kl']+aux['err_a']+aux['err_o'])
                    if M==1:
                        assert aux['rua']==0 and aux['err_o']==0
                if stage==3:
                    assert t.allclose(loss,aux['cls']+.31*aux['risk']+1.3*aux['rua'])
            model.eval()
            with t.no_grad():
                model.read.weight.normal_(std=.08)
                model.entropy_weight.fill_(.3)
                pr,_,aux=model(x,m)
                pr2,_,aux2=model([t.where(m[:,i,None]>0,v,99*t.ones_like(v)) for i,v in enumerate(x)],m)
                assert t.allclose(pr,pr2,atol=1e-6)
                assert t.allclose(pr.sum(1),t.ones(n),atol=1e-6)
                assert (aux['w'][m==0]==0).all()
                assert t.allclose(aux['w'].sum(1),t.ones(n))
                unis=m.sum(1)==1
                assert t.allclose(pr[unis],dual(model.encode(x)[3],model.encode(x)[2],norm(m))[unis])
                assert t.equal(pr,model(x,m)[0])
                try:
                    model(x,t.zeros_like(m))
                    raise AssertionError('All-missing row was accepted')
                except ValueError:
                    pass
                assert t.allclose(aux['score'],(aux['base']-aux['O']).clamp(-1,1))
                assert aux['score'].abs().max()<=1 and aux['O'].abs().max()<=2
                assert t.allclose(aux['C'],(-aux['base']).clamp_min(0))
                mu,lv=t.randn(n,M,16,dtype=t.float64),t.randn(n,M,16,dtype=t.float64)
                b=tg['b'].double()
                same_prior=((mu-b[...,None]).square()+lv.exp()-1-lv).mean(-1)/2
                along=(mu.mean(-1)-b).square()
                orth=(mu-mu.mean(-1,True)).square().mean(-1)
                assert t.allclose(2*same_prior,along+orth+(lv.exp()-1-lv).mean(-1),atol=1e-12)
                assert t.allclose((mu-mu.mean(-1,True)).sum(-1),t.zeros_like(b),atol=1e-12)
    print('Passed: explicit interventions, sign identity, masks, single-view, gradients, three losses, conditional KL decomposition and deterministic inference.')

if __name__=='__main__':
    main()
