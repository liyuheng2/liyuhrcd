import torch as t
from model import Model, norm, dual, utility

t.manual_seed(42)
x=[t.randn(4,d) for d in (3,5,7)]
m=t.tensor([[1.,1,1],[1,0,0],[0,1,1],[1,0,1]])
y=t.tensor([0,1,2,0])
for mode in ('full','isolated','cls_only','risk_only'):
    net=Model([3,5,7],3,mode)
    p,loss,a=net(x,m,y,x,m*.2,2)
    loss.backward()
    assert net.obs.weight.grad is not None
    assert all(v.grad is None for v in list(net.adapters.parameters())+list(net.enc.parameters())+[net.emb]+list(net.cls.parameters()))
    net.zero_grad(set_to_none=True)
    net.eval()
    p,_,a=net(x,m)
    assert t.allclose(a['w'],norm(m))
    assert t.allclose(p,net(x,m,y,x,m)[0])
    (-p[:,0].log().mean()).backward()
    assert (net.readout.weight.grad is not None)==(mode in ('full','cls_only'))
    net.zero_grad(set_to_none=True)
    _,_,a=net(x,m,y,x,m*.2)
    a['risk'].backward()
    assert (net.adapters[0][0].weight.grad is not None)==(mode in ('full','risk_only'))
    with t.no_grad():
        net.readout.weight.normal_()
        p,_,a=net(x,m)
        assert (a['w']>=norm(m)/2).all() and (a['w'][m==0]==0).all()
        assert t.allclose(p.sum(1),t.ones(4))
        assert t.allclose(p,net([v+100*(1-m[:,i,None]) for i,v in enumerate(x)],m)[0])
print('Gradient, inference, residual and mask checks passed')
