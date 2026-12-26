"""OOF predictions for training, fixed train-only fit for val and later inference."""
import json,sys,time,fcntl,os
from pathlib import Path as P
import torch,numpy as np
from trial import read,batches,build,objective,t,atomic,optimizer
BASE=P('runs/extend/coarse')
def groups(k):
 split=t.get_split();train=split['train'];held=train[k::4] if k<4 else split['val']
 fit=[s for s in train if s not in held]
 assert set(fit).isdisjoint(held) and set(fit)<=set(train) and not set(held)&set(split['test'])
 return fit,held
def fit(k,cap):
 train,held=groups(k);out=BASE/str(k);out.mkdir(parents=True,exist_ok=True)
 lock=open(out/'lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 if (out/'done.json').exists():return
 assert t.AMP and cap in (2,56)
 torch.cuda.set_per_process_memory_fraction(.15)
 t.seed_all(42);net=t.network(build('R3'));opt,sc=optimizer(net,1e-4)
 st=t.StructuralLoss().cuda();data=torch.from_numpy(np.concatenate([read('R3',s) for s in train])).cuda()
 frac=float(data[:,-1].mean());cfg=dict(train=train,held=held,seed=42,epochs=56,fold=k,arm='R3',lr=.0001,batch=4)
 path=out/'last.pth';hist=[]
 if path.exists():
  ck=t.load(path);assert ck['cfg']==cfg
  net.load_state_dict(ck['model']);opt.load_state_dict(ck['opt']);sc.load_state_dict(ck['sc']);hist=ck['hist'];del ck
 print('begin',time.ctime(),k,len(hist),len(data),str(torch.__version__),os.getenv('CUDA_VISIBLE_DEVICES'),flush=True)
 for e in range(len(hist)+1,cap+1):
  t.seed_all(1000+e);net.train();total=torch.zeros((),device='cuda')
  for x,y,m in batches(data,e,'R3'):
   opt.zero_grad(set_to_none=True)
   with torch.autocast(device_type='cuda'):p=net(x)
   loss=objective('M',p,y,m,st,frac);sc.scale(loss).backward();sc.step(opt);sc.update()
   total+=len(x)*loss.detach()
  assert total.isfinite()
  hist.append(float(total)/len(data));print(time.ctime(),k,e,hist[-1],flush=True)
  if e%8==0 or e==cap:t.save(dict(cfg=cfg,model=net.state_dict(),opt=opt.state_dict(),sc=sc.state_dict(),hist=hist),path)
 if cap==2:
  assert hist[-1]<hist[0] and len(t.load(path)['hist'])==2
  print('PILOT PASS',flush=True);return
 net.eval()
 with torch.inference_mode():
  for sid in held:
   # derive the input from x and z only
   with np.load('prep/cache/T1/'+sid+'.npz') as f:x,z=f['x'],f['z']
   a=np.repeat(x[:,None],3,axis=1);ii=np.flatnonzero(np.diff(z)==1)
   a[ii,2]=x[ii+1];a[ii+1,0]=x[ii]
   preds=torch.cat([net(xb) for xb in torch.from_numpy(a).cuda().split(4)]).cpu().numpy()[:,0]
   assert preds.shape==x.shape and np.isfinite(preds).all() and preds.std()>.01
   np.save(out/(sid+'.npy'),preds)
 atomic(out/'done.json',dict(**cfg,history=hist));print('complete',k)
if __name__=='__main__':fit(int(sys.argv[1]),int(sys.argv[2]))
