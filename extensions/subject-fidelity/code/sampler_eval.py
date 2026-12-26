"""Validation diagnostics only. Run after extension training, on one device sequentially."""
from pathlib import Path as P
import csv,json,fcntl,time,sys
import torch,numpy as np
from dynamics import Field,ARMS,PYR,COARSE,STOCH,nfe,sample,resize
from trial import t,subject_metrics,build,atomic,read
from extend_train import ROOT
from individual import export

def cases():
 for j,s in enumerate(t.get_split()['val']):
  a=read('S3',s);b=np.load(ROOT/'coarse'/'4'/(s+'.npy'))
  assert b.shape==a[:,1].shape
  yield s,torch.from_numpy(np.concatenate([a[:,:3],b[:,None]],1)).cuda(),a[:,-2],a[:,-1]>0,373+j

def modes(arm):
 for steps in ([1] if arm in ('reg','resreg') else [1,2,4,8]):
  for anc in ([False,True] if arm=='ddim' and steps>1 else [False]):
   yield steps,anc
def draw(net,x,arm,steps,seed,anc):
 gen=torch.Generator(device='cuda').manual_seed(seed)
 return torch.cat([sample(net,arm,b,steps,gen,anc) for b in x.split(4)])
def cost(fn):
 # Host-visible wall time for an already resident FP32 volume. Excludes metrics and disk transfers.
 torch.cuda.synchronize()
 start=time.perf_counter();p=fn();torch.cuda.synchronize()
 return p,1000*(time.perf_counter()-start)
def compare(arm,net,items,coarse_cost):
 rows=[];exposure=[]
 for steps,anc in modes(arm):
  solver='ddpm' if anc else ('ddim' if arm=='ddim' else ('brownian' if arm=='bridge' else ('direct' if arm.endswith('reg') else 'euler')))
  repeats=4 if arm=='ddim' or (arm=='bridge' and steps>1) else 1
  for sid,x,y,m,seed in items:
   arr=[];ms=0
   for k in range(repeats):
    pred,elapsed=cost(lambda:draw(net,x,arm,steps,seed+100*k,anc))
    arr.append(pred);ms+=elapsed
    if k+1 not in (1,repeats):continue
    out=torch.stack(arr).mean(0)[:,0].cpu().numpy()
    metrics=subject_metrics(out,y,m)
    if steps==(1 if arm.endswith('reg') else 4) and not anc and k==0:
     saved=np.load(ROOT/arm/(sid+'.npy'))
     diff=float(np.abs(out-saved).max())
     # On the same training hardware the fixed seed must reproduce validation.
     if str(torch.__version__)==json.loads((ROOT/arm/'config.json').read_text())['torch']:
      assert diff<.0005,(sid,arm,diff)
    first=int(arm in COARSE)
    rows.append(dict(subject=sid,arm=arm,solver=solver,steps=steps,draws=k+1,
       nfe=first+(k+1)*(nfe(arm,steps)-first),layers=len(x),
       coarse_ms=coarse_cost[sid]*first,total_ms=ms+coarse_cost[sid]*first,**metrics))
   if arm in PYR and steps==4:
    for forced in ([False,True] if arm=='pyr_ar' else [False]):
     levels=[[],[],[]];truth=torch.from_numpy(y[:,None]).cuda()
     for b,c in zip(x.split(4),truth.split(4)):
      vals=[];sample(net,arm,b,steps,teacher=c if forced else None,levels=vals)
      for l,v in enumerate(vals):levels[l].append(v)
     for n,parts in zip((64,128,256),levels):
      target=resize(truth,n)[:,0].cpu().numpy()
      valid=resize(torch.from_numpy(m[:,None]).float(),n)[:,0].numpy()>.999
      result=torch.cat(parts)[:,0].cpu().numpy()
      exposure.append(dict(subject=sid,arm=arm,level=n,previous='oracle' if forced else 'predicted',**subject_metrics(result,target,valid)))
 return rows,exposure
@torch.inference_mode()
def run(arms):
 assert arms and set(arms)<=set(ARMS) and t.AMP
 torch.cuda.set_per_process_memory_fraction(.15)
 dest=ROOT/'sampling';dest.mkdir(exist_ok=True)
 lock=open(dest/'lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 items=list(cases())
 coarse=t.network(build('R3')).eval()
 coarse.load_state_dict(t.load(ROOT/'coarse/4/last.pth')['model'])
 coarse(items[0][1][:4,:3]);coarse_cost={}
 for s,x,y,m,seed in items:
  pred,ms=cost(lambda:torch.cat([coarse(b) for b in x[:,:3].split(4)]))
  assert (pred-x[:,3:4]).abs().max()<.001
  coarse_cost[s]=ms
 del coarse
 for arm in arms:
  mark=dest/(arm+'.json')
  if mark.exists():continue
  assert (ROOT/arm/'done.json').is_file()
  net=t.network(Field()).eval();net.load_state_dict(t.load(ROOT/arm/'best.pth'))
  draw(net,items[0][1][:4],arm,1,373,False)
  rows,exposure=compare(arm,net,items,coarse_cost)
  assert len(rows)==3*dict(reg=1,resreg=1,ddim=14,bridge=7).get(arm,4)
  export(dest/(arm+'.csv'),rows)
  if exposure:export(dest/(arm+'_exposure.csv'),exposure)
  atomic(mark,dict(arm=arm,rows=len(rows),exposure=len(exposure),version=str(torch.__version__),gpu=torch.cuda.get_device_name()))
  print(arm,len(rows),len(exposure));del net
if __name__=='__main__':run(sys.argv[1:] or ARMS)
