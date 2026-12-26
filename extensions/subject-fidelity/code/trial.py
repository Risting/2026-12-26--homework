"""T1 controlled study. Validation only. No test examples reach this process."""
import json,sys,os,socket,time,fcntl,copy,random
from pathlib import Path as P
import numpy as np, torch
from torch.nn import functional as F
from kcl_mri.training import train as t
from kcl_mri.metrics import subject_metrics
from models import build,objective
t.CACHE=P('prep/cache'); t.SPLIT=P('split.json')
def atomic(path,obj):
 tmp=path.with_suffix('.partial')
 tmp.write_text(json.dumps(obj,indent=2,allow_nan=False));tmp.replace(path)
def read(arm,sid):
 row=t.read_subject('T1',sid)
 if arm not in ('C3','S3','R3'):return row
 x=row[:,:1]
 ctx=np.repeat(x,3,axis=1)
 if arm!='C3':
  with np.load(t.CACHE/'T1'/(sid+'.npz')) as z:idx=z['z']
  adj=np.nonzero(np.diff(idx)==1)[0]
  ctx[adj,2]=x[adj+1,0];ctx[adj+1,0]=x[adj,0]
 return np.concatenate([ctx,row[:,1:]],axis=1)
def batches(data,epoch,arm):
 if data.shape[1]==3:
  yield from t.batches(data,epoch,arm)
  return
 rng=torch.Generator(device=t.DEVICE).manual_seed(42+10+epoch)
 for ids in torch.randperm(len(data),generator=rng,device=t.DEVICE).split(4):
  b=data[ids]
  r=2*torch.rand(len(b),4,device=t.DEVICE,generator=rng)-1
  a=r[:,0]*(5*np.pi/180);q=1/(1+.03*r[:,1]);c,s=q*a.cos(),q*a.sin()
  mat=torch.stack((c,-s,r[:,2]/32,s,c,r[:,3]/32),dim=1).view(-1,2,3)
  grid=F.affine_grid(mat,b.shape,align_corners=False)
  im=F.grid_sample(b[:,:-1],grid,align_corners=False)
  yield im[:,:-1],im[:,-1:],F.grid_sample(b[:,-1:],grid,mode='nearest',align_corners=False)
@torch.inference_mode()
def evaluate(net,val,save=None):
 net.eval();scores={}
 for sid,a in val.items():
  x=torch.from_numpy(a[:,:-2]).to(t.DEVICE)
  p=torch.cat([net(b) for b in x.split(4)]).cpu().numpy()[:,0]
  assert np.isfinite(p).all() and p.std()>1e-6
  scores[sid]=subject_metrics(p,a[:,-2],a[:,-1]>0)
  if save is not None:np.save(save/(sid+'.npy'),p)
 net.train()
 return {k:float(np.mean([r[k] for r in scores.values()])) for k in ['ssim','mae','psnr']},scores
def optimizer(net,lr):
 if hasattr(torch.amp,'GradScaler'):return t.adam(net,lr),torch.amp.GradScaler('cuda',init_scale=128)
 return torch.optim.Adam(net.parameters(),lr=lr,betas=(.5,.999),fused=False),torch.cuda.amp.GradScaler(init_scale=128)
def execute(arm,mode):
 assert t.AMP and arm in ['W','A','D','M','L','F','C3','S3','R','R3','N']
 torch.cuda.set_per_process_memory_fraction(.15)
 split=t.get_split();host=os.environ.get('RUN_GROUP','group-1');out=P('runs')/mode/host/arm
 out.mkdir(parents=True,exist_ok=True)
 lock=open(out/'lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 if (out/'done.json').exists():return
 if mode=='main':
  train,val=split['train'],split['val']
  cap=10 if arm=='W' else 100
 elif mode=='tiny':
  # pipeline check with disjoint training subjects only
  train,val=[split['train'][10]],[split['train'][1]];cap=2
 elif mode=='check':
  train,val=['toy1'],['toy2'];cap=2
  t.CACHE=P('toy/cache')
 else:raise ValueError(mode)
 assert not set(train)&set(val) and not set(train+val)&set(split['test'])
 if mode!='check':
  assert all(json.loads(P('prep/status/'+k+'.json').read_text())['status']=='ok' for k in train+val)
 lr=2e-4 if arm=='W' else 1e-4
 t.seed_all(42)
 net=t.network(build(arm)); opt,sc=optimizer(net,lr);st=t.StructuralLoss().cuda()
 data=torch.from_numpy(np.concatenate([read(arm,k) for k in train])).cuda()
 valid={k:read(arm,k) for k in val}
 frac=float(data[:,-1].mean());assert 0<frac<1
 if mode=='main':assert (len(data),sum(map(len,valid.values())))==(548,107)
 cfg=dict(mode=mode,host=host,arm=arm,epochs=cap,train=train,val=val,seed=42,batch=4,lr=lr,adam_betas=[.5,.999],torch=str(torch.__version__),gpu=os.getenv('CUDA_VISIBLE_DEVICES'),foreground=frac,parameters=sum(p.numel() for p in net.parameters()))
 hist=[];last=out/'last.pth';best=None
 if last.exists():
  ck=t.load(last);assert ck['config']=={k:v for k,v in cfg.items() if k!='gpu'}
  net.load_state_dict(ck['net']);opt.load_state_dict(ck['opt']);sc.load_state_dict(ck['scaler'])
  hist,best=ck['hist'],ck['best'];del ck
 elif arm in ('A','D','M','L','F','C3','S3'):
  parent=out.parent/'W';assert (parent/'done.json').exists()
  state=t.load(parent/'final.pth')
  if arm in ('C3','S3'):state['down.0.0.weight']=state['down.0.0.weight'].repeat(1,3,1,1)/3
  net.load_state_dict(state);del state
 atomic(out/'config.json',cfg)
 print('START',cfg,flush=True)
 # Epoch seeds make resumption independent of the global RNG state.
 for e in range(len(hist)+1,cap+1):
  tick=time.time();t.seed_all(1000+e);net.train()
  total=torch.zeros((),device='cuda')
  for x,y,m in batches(data,e,arm):
   opt.zero_grad(set_to_none=True)
   with torch.autocast(device_type='cuda'):p=net(x)
   loss=objective(arm,p,y,m,st,frac)
   sc.scale(loss).backward();sc.step(opt);sc.update()
   total+=loss.detach()*len(x)
  rec=dict(epoch=e,loss=float(total)/len(data),lr=lr,scale=float(sc.get_scale()))
  if e%2==0:
   agg,sub=evaluate(net,valid);rec.update(agg);rec['subjects']=sub
   if best is None or agg['ssim']>best['metrics']['ssim'] or (agg['ssim']==best['metrics']['ssim'] and agg['mae']<best['metrics']['mae']):
    best=dict(epoch=e,metrics=agg,net={k:v.detach().cpu().clone() for k,v in net.state_dict().items()})
  rec['seconds']=round(time.time()-tick,2);hist.append(rec)
  atomic(out/'history.json',hist);print(arm,rec,flush=True)
  stop=e>=40 and e%2==0 and arm not in ['A','D'] and best and e-best['epoch']>=20
  if e%20==0 or e==cap or stop:
   t.save(dict(config={k:v for k,v in cfg.items() if k!='gpu'},hist=hist,net=net.state_dict(),opt=opt.state_dict(),scaler=sc.state_dict(),best=best),last)
  if stop:break
 if arm=='W':t.save(net.state_dict(),out/'final.pth')
 t.save(best['net'],out/'best.pth');net.load_state_dict(t.load(out/'best.pth'))
 agg,sub=evaluate(net,valid,out)
 assert abs(agg['ssim']-best['metrics']['ssim'])<1e-5
 atomic(out/'done.json',dict(epoch=best['epoch'],ran=len(hist),scores=agg,subjects=sub,peak_mib=torch.cuda.max_memory_allocated()/2**20))
 print('DONE',arm,agg,flush=True)
if __name__=='__main__':execute(*sys.argv[1:])
