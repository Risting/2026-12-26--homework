"""BUPT development LOO. Start only after validating all 10 pairs and source checkpoints."""
import sys, json,time,fcntl
from pathlib import Path as P
import numpy as np,torch
from trial import t,read,build,optimizer,batches,objective,evaluate,atomic
t.CACHE=P('bupt-r2/cache')
def cohort():
 ids=sorted(p.stem for p in P('bupt-r2/status').glob('BUPT*.json'))
 assert len(ids)==10
 for sid in ids:
  r=json.loads(P('bupt-r2/status/'+sid+'.json').read_text())
  assert r['status']=='ok' and r['slices']>=10 and 8<=r['spacing'][2]<=10
 return ids
@torch.inference_mode()
def evaluate_prediction(net,data):
 net.eval()
 return torch.cat([net(b) for b in torch.from_numpy(data[:,:1]).cuda().split(4)]).cpu().numpy()[:,0]
def run(k):
 assert t.AMP and 0<=k<10
 torch.cuda.set_per_process_memory_fraction(.15)
 ids=cohort();held=ids[k];others=[s for s in ids if s!=held]
 out=P('runs/bupt-r2-M')/held;out.mkdir(parents=True,exist_ok=True)
 lock=open(out/'lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 res=out/'scores.json'
 if res.exists():return
 init=P('runs/main/group-1/M')
 assert (init/'done.json').exists()
 data=torch.from_numpy(np.concatenate([read('M',s) for s in others])).cuda()
 val={held:read('M',held)};frac=float(data[:,-1].mean())
 st=t.StructuralLoss().cuda()
 results={}
 for label in ['zero','scratch','adapt']:
  mark=out/(label+'.json')
  if mark.exists():
   results[label]=json.loads(mark.read_text());continue
  t.seed_all(42);net=t.network(build('M'))
  if label!='scratch':net.load_state_dict(t.load(init/'best.pth'))
  history=[]
  if label!='zero':
   opt,sc=optimizer(net,1e-4)
   for e in range(1,41):
    t.seed_all(1000+e);net.train();total=torch.zeros((),device='cuda')
    for x,y,m in batches(data,e,'M'):
     opt.zero_grad(set_to_none=True)
     with torch.autocast(device_type='cuda'):pred=net(x)
     loss=objective('M',pred,y,m,st,frac)
     sc.scale(loss).backward();sc.step(opt);sc.update()
     total+=loss.detach()*len(x)
    assert torch.isfinite(total)
    history.append(float(total)/len(data))
    if e%10==0:print('progress',k,label,e,history[-1],flush=True)
   del opt,sc
  agg,_=evaluate(net,val)
  results[label]={'metrics':agg,'loss':history};print(k,label,agg,flush=True)
  np.save(out/(label+'.npy'),evaluate_prediction(net,val[held]));atomic(mark,results[label]);del net
 atomic(res,dict(train=others,holdout=held,seed=42,lr=.0001,epochs=40,results=results))
if __name__=='__main__':run(int(sys.argv[1]))
