"""Conditional restoration baselines and continuous scale-by-scale residual flow."""
import math
import torch
from torch.nn import functional as F
from models import Restore,objective

ARMS='reg flow ddim bridge resreg resflow pyr_ind pyr_ar'.split()
PYR={'pyr_ind','pyr_ar'}
COARSE={'resreg','resflow'}|PYR
STOCH={'ddim','bridge'}
SIGMA=.18
SCALES=(64,128,256)

class Field(Restore):
 """Shared residual U-Net. Output is unconstrained and may have either sign."""
 def __init__(self):
  super().__init__(8,False)
  torch.nn.init.zeros_(self.end.weight)
  torch.nn.init.zeros_(self.end.bias)
 def forward(self,x,start,state,t,prev,size):
  cond=torch.cat([x,start,state,t.expand_as(state),prev,torch.full_like(state,size/256)],1)
  a=self.start(cond);sk=[]
  for block,down in zip(self.enc,self.down):
   a=block(a);sk.append(a);a=down(a)
  a=self.mid(a)
  for i in (2,1,0):a=self.dec[i](self.up[i](a)+sk[i])
  return self.end(a).float()

def resize(x,n):
 if x.shape[-1]==n:return x
 if x.shape[-1]>n:return F.avg_pool2d(x,x.shape[-1]//n)
 return F.interpolate(x,size=(n,n),mode='bilinear',align_corners=False)

def clock(u,arm):
 a=torch.rand_like(u[:,:,:1,:1])
 if arm in ('reg','resreg'):return a*0
 # Include the actual inference boundary to reduce the train/sample gap.
 return torch.where(a<.25,0.,(a-.25)/.75)

def losses(net,arm,inputs,y,m,st,frac):
 x=inputs[:,:3];base=inputs[:,3:4] if arm in COARSE else x[:,1:2]
 prev=None
 for n in (SCALES if arm in PYR else (256,)):
  b=resize(base,n);truth=resize(y,n)
  mask=(resize(m,n)>.999).float()
  past=torch.zeros_like(b) if prev is None else resize(prev,n)
  target=truth-b-past
  context=past if arm=='pyr_ar' else torch.zeros_like(b)
  time=clock(b,arm)
  if arm=='ddim':
   # Reverse VP diffusion clock: t=0 is white noise, t=1 is clean.
   a=(time*math.pi/2).sin()
   state=a*truth+(1-a.square()).clamp_min(0).sqrt()*torch.randn_like(b)
  elif arm=='bridge':
   state=b+time*target+SIGMA*(time*(1-time)).sqrt()*torch.randn_like(b)
  elif arm in PYR:state=time*target
  else:state=b+time*target
  with torch.autocast(device_type='cuda'):
   v=net(resize(x,n),b,state,time,context,n)
  # L1 on the reconstructed endpoint equals L1 on target velocity for linear paths.
  loss=objective('M',b+past+v,truth,mask,st,frac)
  yield loss/(3 if arm in PYR else 1)
  prev=truth-b

def nfe(arm,steps):
 return int(arm in COARSE)+(3 if arm in PYR else 1)*steps

def sample(net,arm,inputs,steps,gen=None,ancestral=False,teacher=None,levels=None):
 """Euler for straight flows, exact Brownian conditional kernel or VP reverse step.
 teacher is restricted to the separate validation exposure diagnostic.
 """
 assert arm in ARMS and steps in [1,2,4,8]
 if arm in ('reg','resreg'):assert steps==1
 if teacher is not None:assert arm=='pyr_ar' and levels is not None
 if ancestral:assert arm=='ddim'
 x=inputs[:,:3];base=inputs[:,3:4] if arm in COARSE else x[:,1:2]
 def noise(b):return torch.randn(b.shape,device=b.device,generator=gen)
 prev=None
 for n in (SCALES if arm in PYR else (256,)):
  b=resize(base,n);low=resize(x,n)
  past=torch.zeros_like(b) if prev is None else resize(prev,n)
  context=past if arm=='pyr_ar' else torch.zeros_like(b)
  state=noise(b) if arm=='ddim' else (torch.zeros_like(b) if arm in PYR else b)
  for i in range(steps):
   t=i/steps;s=(i+1)/steps
   time=b.new_full((len(b),1,1,1),t)
   v=net(low,b,state,time,context,n)
   if arm=='bridge':
    w=(s-t)/(1-t)
    state=(1-w)*state+w*(b+v).clamp(0,1)
    if s<1:state=state+SIGMA*math.sqrt(w*(1-s))*noise(b)
   elif arm=='ddim':
    a=math.sin(t*math.pi/2);c=math.sin(s*math.pi/2)
    clean=(b+v).clamp(0,1)
    eps=(state-a*clean)/math.sqrt(1-a*a)
    var=(1-c*c)/(1-a*a)*(1-(a/c)**2) if ancestral else 0.
    state=c*clean+math.sqrt(max(0.,1-c*c-var))*eps
    if var>0:state=state+math.sqrt(var)*noise(b)
   else:state=state+v/steps
  if arm in PYR:
   pred=(b+past+state).clamp(0,1)
   if levels is not None:levels.append(pred)
   prev=(resize(teacher,n) if teacher is not None else pred)-b
  else:pred=state.clamp(0,1)
 return pred
