import copy
from torch import nn
from .a5 import RUARIB
from .a5_base import classification_loss
from .rgib import RGIB

class A5(nn.Module):
    def __init__(self,dims,k,mode):
        super().__init__()
        self.net=RUARIB(dims,k,"rua_rib",width=64 if mode=="width64" else 128)
    def forward(self,x,mask,y=None,clean=None,noise=None,stage=3):
        m=mask.bool()
        if self.training:
            for part in (self.net.adapters,self.net.identity,self.net.shared,self.net.semantic,self.net.classifier):
                part.requires_grad_(stage!=2)
        out=self.net(x,m,uniform=stage==1)
        loss=None
        if self.training:
            loss=classification_loss(out,y,m) if stage!=2 else 0
            if stage!=1:
                targets,evidence=self.net.references(clean,out,noise)
                loss=loss+self.net.ib_loss(out,targets,evidence,None)[0]
            if stage==3:
                loss=loss+self.net.alignment_loss(out,m,y,None)
        return out["p"],loss,{}

class RGIBAdapter(nn.Module):
    def __init__(self,dims,k,mode):
        super().__init__()
        self.net=RGIB(dims,k,mode)
        self.teacher=None
    def forward(self,x,m,y=None,clean=None,noise=None,stage=3):
        if not self.training:
            return self.net(x,m)[0],None,{}
        if stage==2 and self.teacher is None:
            self.teacher=copy.deepcopy(self.net).eval().requires_grad_(False)
        loss,_=self.net.objective(x,clean,m,y,y[:,None].expand_as(m),self.teacher,stage)
        return None,loss,{}
