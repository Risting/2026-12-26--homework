import torch
from torch import nn
from torch.nn import functional as F
from kcl_mri.models import UNet

class Residual(nn.Module):
 def __init__(self,c):
  super().__init__()
  self.block=nn.Sequential(nn.Conv2d(c,c,3,padding=1),nn.GroupNorm(8,c),nn.SiLU(),nn.Conv2d(c,c,3,padding=1))
 def forward(self,x):return x+self.block(x)

class Gate(nn.Module):
 def forward(self,x):
  a,b=x.chunk(2,1)
  return a*b

class ChannelNorm(nn.LayerNorm):
 def forward(self,x):return super().forward(x.permute(0,2,3,1)).permute(0,3,1,2)

class NAFBlock(nn.Module):
 def __init__(self,c):
  super().__init__()
  self.first=nn.Sequential(ChannelNorm(c),nn.Conv2d(c,2*c,1),nn.Conv2d(2*c,2*c,3,padding=1,groups=2*c),Gate())
  self.att=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Conv2d(c,c,1))
  self.out=nn.Conv2d(c,c,1)
  self.ff=nn.Sequential(ChannelNorm(c),nn.Conv2d(c,2*c,1),Gate(),nn.Conv2d(c,c,1))
  self.beta=nn.Parameter(torch.zeros(1,c,1,1)); self.gamma=nn.Parameter(torch.zeros(1,c,1,1))
 def forward(self,x):
  y=self.first(x)
  x=x+self.beta*self.out(y*self.att(y))
  return x+self.gamma*self.ff(x)

class Restore(nn.Module):
 def __init__(self,n,naf):
  super().__init__()
  layer=NAFBlock if naf else Residual
  c=24
  self.start=nn.Conv2d(n,c,3,padding=1)
  self.enc=nn.ModuleList();self.down=nn.ModuleList()
  self.up=nn.ModuleList();self.dec=nn.ModuleList()
  for i in range(3):
   self.enc.append(layer(c));self.down.append(nn.Conv2d(c,c*2,2,stride=2))
   self.up.append(nn.Sequential(nn.Conv2d(c*2,c*4,1),nn.PixelShuffle(2)))
   self.dec.append(layer(c));c*=2
  self.mid=nn.Sequential(layer(c),layer(c))
  self.end=nn.Conv2d(24,1,3,padding=1)
 def forward(self,x):
  a=self.start(x);sk=[]
  for block,down in zip(self.enc,self.down):
   a=block(a);sk.append(a);a=down(a)
  a=self.mid(a)
  for i in (2,1,0):a=self.dec[i](self.up[i](a)+sk[i])
  return (x[:,x.size(1)//2:x.size(1)//2+1]+self.end(a)).clamp(0,1)

def build(arm):
 if arm in ['R','N','R3']:return Restore(3 if arm=='R3' else 1,arm=='N')
 model=UNet()
 if arm in ['C3','S3']:
  old=model.down[0][0];new=nn.Conv2d(3,64,4,2,1)
  with torch.no_grad():
   new.weight.copy_(old.weight.repeat(1,3,1,1)/3)
   new.bias.copy_(old.bias)
  model.down[0][0]=new
 return model

def objective(arm,p,y,m,struct,frac):
 p=p.float();y=y.float();m=m.float()
 l1=F.l1_loss(p,y)
 if arm in ['W','A']:return 100*l1
 s=struct(p,y,m)
 if arm=='D':return 100*l1+10*s
 # Match the original global L1 scale by using a fixed training foreground fraction.
 masked=lambda a:(a.abs()*m).sum()/m.sum().clamp_min(1)
 loss=100*frac*masked(p-y)+10*s
 if arm in ['L','F']:
  count=F.avg_pool2d(m,9,1,4)
  low=F.avg_pool2d((p-y)*m,9,1,4)/count.clamp_min(1e-5)
  loss=loss+30*frac*masked(low)
 if arm=='F':
  grad=0
  for dim in (2,3):
   pair=m.narrow(dim,1,255)*m.narrow(dim,0,255)
   grad=grad+((p-y).diff(dim=dim).abs()*pair).sum()/pair.sum().clamp_min(1)
  loss=loss+5*frac*grad
 return loss
