"""Analytic endpoint test and small finite-gradient check. No subject input."""
import torch
from dynamics import sample,resize,ARMS,PYR,COARSE,Field,nfe
torch.manual_seed(42)
x=torch.rand(2,4,256,256);y=torch.rand_like(x[:,:1])
class Oracle:
 def __init__(self,arm):self.arm=arm;self.count=0
 def __call__(self,low,b,state,time,context,n):
  self.count+=1
  delta=y-(x[:,3:4] if self.arm in COARSE else x[:,1:2])
  target=resize(delta,n)
  if self.arm in PYR and n>64:
   prev=resize(resize(delta,n//2),n)
   target=target-prev
   if self.arm=='pyr_ar':assert (prev-context).abs().max()<2e-6
  return target
for arm in ARMS:
 for k in ([1] if arm in ('reg','resreg') else [1,2,4,8]):
  for ancestral in ([False,True] if arm=='ddim' else [False]):
   net=Oracle(arm)
   pred=sample(net,arm,x,k,ancestral=ancestral)
   assert net.count+int(arm in COARSE)==nfe(arm,k)
   assert (pred-y).abs().max()<2e-6,arm
 print(arm,'endpoint ok')
net=Field()
for n in [64,128,256]:
 a=resize(x[:1,:3],n);b=a[:,:1]
 v=net(a,b,b,b[:,:,:1,:1],b,n)
 assert v.shape==b.shape
 (v-b).abs().mean().backward()
 assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
print('PASS')
