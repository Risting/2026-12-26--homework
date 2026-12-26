"""Eight matched restoration arms. Train and select using KCL train/val only."""
import sys,os,time,json,fcntl,socket
from pathlib import Path as P
import torch,numpy as np
from trial import read,batches,optimizer,atomic,t,subject_metrics
from coarse import groups
from dynamics import ARMS,COARSE,PYR,Field,losses,sample,nfe
ROOT=P('runs/extend')
def get_data(use_coarse):
 split=t.get_split()
 train=split['train'];val=split['val']
 paths={}
 if use_coarse:
  for k in range(5):
   folder=ROOT/'coarse'/str(k)
   meta=json.loads((folder/'done.json').read_text())
   assert (meta['train'],meta['held'])==groups(k) and len(meta['history'])==56
   for sid in meta['held']:
    assert sid not in paths and sid not in meta['train']
    paths[sid]=folder/(sid+'.npy')
  assert set(paths)==set(train+val)
 def pack(s):
  assert s in train+val and s not in split['test']
  a=read('S3',s)
  if use_coarse:
   b=np.load(paths[s]);assert b.shape==a[:,1].shape and np.isfinite(b).all()
   a=np.concatenate([a[:,:3],b[:,None],a[:,3:]],axis=1)
  return a
 data=torch.from_numpy(np.concatenate([pack(s) for s in train])).cuda()
 valid={s:pack(s) for s in val}
 assert len(data)==548 and sum(map(len,valid.values()))==107
 return data,valid

@torch.inference_mode()
def validate(net,arm,valid,steps,save=None):
 net.eval();scores={}
 for j,(sid,a) in enumerate(valid.items()):
  gen=torch.Generator(device='cuda').manual_seed(373+j)
  x=torch.from_numpy(a[:,:-2]).cuda()
  p=torch.cat([sample(net,arm,b,steps,gen) for b in x.split(4)]).cpu().numpy()[:,0]
  assert p.shape==a[:,-2].shape and np.isfinite(p).all() and p.std()>.01
  scores[sid]=subject_metrics(p,a[:,-2],a[:,-1]>0)
  if save is not None:np.save(save/(sid+'.npy'),p)
 return {k:float(np.mean([r[k] for r in scores.values()])) for k in ['ssim','mae','psnr']},scores

def run(arm,data,valid):
 out=ROOT/arm;out.mkdir(parents=True,exist_ok=True)
 lock=open(out/'lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 if (out/'done.json').exists():return
 assert (arm in COARSE)==(data.shape[1]==6)
 steps=1 if arm in ('reg','resreg') else 4
 t.seed_all(42);net=t.network(Field());opt,sc=optimizer(net,.0001);st=t.StructuralLoss().cuda()
 frac=float(data[:,-1].mean());split=t.get_split()
 cfg=dict(arm=arm,epochs=64,train=split['train'],val=split['val'],seed=42,batch=4,lr=.0001,betas=[.5,.999],torch=str(torch.__version__),foreground=frac,parameters=sum(p.numel() for p in net.parameters()),steps=steps,nfe=nfe(arm,steps),eval_seed=373)
 hist=[];last=out/'last.pth';best=None
 if last.exists():
  ck=t.load(last);assert ck['cfg']==cfg
  net.load_state_dict(ck['net']);opt.load_state_dict(ck['opt']);sc.load_state_dict(ck['scaler'])
  hist,best=ck['hist'],ck['best'];del ck
 atomic(out/'config.json',cfg)
 torch.cuda.reset_peak_memory_stats()
 print(time.ctime(),arm,'start',len(hist),os.environ.get('RUN_GROUP','group-1'),os.getenv('CUDA_VISIBLE_DEVICES'))
 for e in range(len(hist)+1,65):
  tick=time.perf_counter();t.seed_all(1000+e);net.train()
  total=torch.zeros((),device='cuda')
  for x,y,m in batches(data,e,'S3'):
   opt.zero_grad(set_to_none=True)
   for loss in losses(net,arm,x,y,m,st,frac):
    sc.scale(loss).backward();total+=loss.detach()*len(x)
   sc.step(opt);sc.update()
  rec=dict(epoch=e,loss=float(total)/len(data),scale=float(sc.get_scale()),train_sec=time.perf_counter()-tick)
  assert np.isfinite(rec['loss']) and rec['scale']>0
  if e==2 or e%4==0:
   agg,sub=validate(net,arm,valid,steps);rec.update(agg);rec['subjects']=sub
   if best is None or (agg['ssim'],-agg['mae'])>(best['metrics']['ssim'],-best['metrics']['mae']):
    best=dict(epoch=e,metrics=agg,net={k:v.detach().cpu().clone() for k,v in net.state_dict().items()})
  rec['seconds']=time.perf_counter()-tick;hist.append(rec)
  atomic(out/'history.json',hist);print(time.ctime(),arm,e,rec['loss'],rec.get('ssim'),rec['seconds'])
  if e==2 or e%8==0:
   t.save(dict(cfg=cfg,hist=hist,net=net.state_dict(),opt=opt.state_dict(),scaler=sc.state_dict(),best=best),last)
  if e==2:
   assert hist[1]['loss']<hist[0]['loss'] and len(t.load(last)['hist'])==2 and 0<agg['ssim']<1
   atomic(out/'pilot.json',dict(status='ok',epoch=e,metrics=agg))
   print('PILOT PASS',arm)
 assert (out/'pilot.json').exists()
 t.save(best['net'],out/'best.pth');net.load_state_dict(t.load(out/'best.pth'))
 agg,sub=validate(net,arm,valid,steps,out)
 assert abs(agg['ssim']-best['metrics']['ssim'])<1e-5
 atomic(out/'done.json',dict(epoch=best['epoch'],ran=len(hist),scores=agg,subjects=sub,peak_mib=torch.cuda.max_memory_allocated()/2**20))
 print('DONE',arm,best['epoch'],agg)
if __name__=='__main__':
 import shutil
 arms=sys.argv[1:];assert arms and set(arms)<=set(ARMS) and len({a in COARSE for a in arms})==1
 assert t.AMP
 torch.cuda.set_per_process_memory_fraction(.15)
 data,valid=get_data(arms[0] in COARSE)
 for arm in arms:
  assert shutil.disk_usage('.').free>64*2**30
  run(arm,data,valid);torch.cuda.empty_cache()
