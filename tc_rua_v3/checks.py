from model import V3,t
from diagnostic import ranks,roc_auc_score
import numpy as np
t.manual_seed(42)
net=V3([3,5],3,'full').eval()
x=[t.randn(8,d) for d in [3,5]]
m=t.ones(8,2)
y=t.arange(8)%3
p=net(x,m)[0]
assert t.equal(p,net(x,m,y,x,m*0)[0])
assert t.equal(p,net(x,m,y.roll(1),x,m*.9)[0])
m[:,1]=0
q=net(x,m)[0]
assert t.allclose(q,net([x[0],x[1]*50],m)[0])
assert t.allclose(q.sum(1),t.ones(8))
assert np.allclose(ranks([2,1,2]),[2.5,1,2.5])
assert roc_auc_score([0,1],np.array([0.,1.]))==1
assert roc_auc_score([0,1],np.array([1.,1.]))==.5
net.train()
_,loss,_=net(x,m,y,x,m*0,2)
loss.backward()
assert net.cls.weight.grad is None and net.adapters[0][0].weight.grad is None
assert net.q[0].weight.grad.abs().sum()>0
print('OK')

