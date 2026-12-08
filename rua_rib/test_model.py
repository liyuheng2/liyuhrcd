import unittest
from model import Model, dual, norm, utility, log, t

class Checks(unittest.TestCase):
    def setUp(self):
        t.manual_seed(12)
        t.set_num_threads(1)
        self.net=Model([4,5,6],3,'full')
        self.x=[t.randn(4,d) for d in [4,5,6]]
        self.m=t.tensor([[1.,1,1],[1,0,1],[0,0,1],[1,1,0]])
        self.y=t.tensor([0,1,2,0])

    def test_masks_and_reference_independence(self):
        self.net.eval()
        p,_,a=self.net(self.x,self.m)
        other=[v+100*(1-self.m[:,i,None]) for i,v in enumerate(self.x)]
        q,_,_=self.net(other,self.m,self.y.flip(0),other,self.m)
        t.testing.assert_close(p,q)
        t.testing.assert_close(a['w'].sum(1),t.ones(4))
        self.assertTrue((a['w'][self.m==0]==0).all())
        t.testing.assert_close(p[2],self.net.encode(self.x)[2][2,2])

    def test_leave_one_out(self):
        _,l,p,_,_=self.net.encode(self.x)
        u=utility(p,l,self.m,self.y)
        ref=dual(p,l,norm(self.m))
        gains=[]
        for i in range(3):
            m=self.m.clone()
            m[:,i]=0
            alt=dual(p,l,norm(m))
            gains.append((log(ref)-log(alt))[t.arange(4),self.y])
        t.testing.assert_close(u,norm(t.stack(gains,1).tanh().exp()*self.m))

    def test_gradients(self):
        _,loss,a=self.net(self.x,self.m,self.y,self.x,t.zeros_like(self.m))
        for key in ['risk','rua']:
            self.net.zero_grad(set_to_none=True)
            a[key].backward(retain_graph=True)
            self.assertIsNone(self.net.cls.weight.grad)
            self.assertIsNone(self.net.enc[0].weight.grad)
            self.assertGreater(self.net.q[0].weight.grad.abs().sum(),0)
        self.net.zero_grad(set_to_none=True)
        (loss-a['risk']-a['rua']).backward()
        self.assertEqual(self.net.q[0].weight.grad.abs().sum(),0)
        self.assertGreater(self.net.cls.weight.grad.abs().sum(),0)

    def test_all_single(self):
        m=t.eye(3)[[0,1,2,1]]
        p,loss,a=self.net(self.x,m,self.y,self.x,m*0)
        self.assertTrue(loss.isfinite())
        self.assertEqual(a['rua'],0)
        t.testing.assert_close(a['w'],m)

if __name__=='__main__':
    unittest.main()
