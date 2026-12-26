"""One locked comparison. No selection or parameter search on held-out data."""
import argparse,csv,fcntl,json,hashlib,os,time
from pathlib import Path as P
import numpy as np
import torch
from trial import t,build,atomic
from dynamics import Field,COARSE
from sampler_eval import draw
from select_val import folder,BASE,EXT
from individual import export
from check_loo import measure
ARMS=list(BASE)+EXT
ROOT=P('runs/final')
SELECT=P('runs/selection/all/selection.json')
def weight(a):
 if a=='coarse':return P('runs/extend/coarse/4/last.pth')
 return folder(a)/'best.pth'
def digest(p):
 with p.open('rb') as f:
  h=hashlib.sha256()
  for block in iter(lambda:f.read(1<<20),b''):h.update(block)
  return h.hexdigest()
def manifest():
 sel=json.loads(SELECT.read_text())
 assert set(sel['weights'])<=set(ARMS) and abs(sum(sel['weights'].values())-1)<1e-8
 split=t.get_split()
 for a in ARMS:
  d=folder(a);cfg=json.loads((d/'config.json').read_text())
  done=json.loads((d/'done.json').read_text())
  assert cfg['train']==split['train'] and cfg['val']==split['val']
  assert set(done['subjects'])==set(split['val'])
  if a in EXT:assert cfg['steps']==(1 if a in ('reg','resreg') else 4) and cfg['eval_seed']==373
 coarse=json.loads(P('runs/extend/coarse/4/done.json').read_text())
 assert coarse['train']==split['train'] and coarse['held']==split['val']
 files=[SELECT,t.SPLIT,P('runs/extend/sampling/summary.csv'),P('runs/extend/sampling/exposure_summary.csv')]
 files+=[P(k+'.py') for k in ['dynamics','models','sampler_eval','trial','final_eval','select_val']]
 files+=[weight(a) for a in ARMS+['coarse']]
 return dict(version=1,methods=ARMS,selection=sel,steps={a:4 if a in EXT and a not in ('reg','resreg') else 1 for a in ARMS},
             seed_base=373,draws=1,sampler='DDIM / Brownian / Euler',torch=str(torch.__version__),
             sha256={str(p):digest(p) for p in files})
def lock_selection():
 assert not (ROOT/'manifest.json').exists() and not (ROOT/'test').exists()
 assert len(list(csv.DictReader(open('runs/extend/sampling/summary.csv'))))==43
 assert len(list(csv.DictReader(open('runs/extend/sampling/exposure_summary.csv'))))==9
 doc=manifest();atomic(ROOT/'manifest.json',doc)
 print('locked',doc['selection']['choice'],doc['selection']['weights'])
def load_inputs(sid):
 with np.load(t.CACHE/'T1'/(sid+'.npz')) as f:x,z=f['x'],f['z']
 triplet=np.repeat(x[:,None],3,axis=1);adj=np.flatnonzero(np.diff(z)==1)
 triplet[adj,2]=x[adj+1];triplet[adj+1,0]=x[adj]
 return torch.from_numpy(triplet).cuda()
def load_net(a):
 net=Field() if a in EXT else build('R3' if a=='coarse' else a)
 ck=t.load(weight(a));net.load_state_dict(ck['model'] if a=='coarse' else ck)
 return t.network(net).eval()
def predict(net,a,low,coarse,seed):
 if a in EXT:
  x=torch.cat([low,coarse],1) if a in COARSE else low
  return draw(net,x,a,1 if a in ('reg','resreg') else 4,seed,False)
 x=low if a in ('S3','R3','coarse') else low[:,1:2].contiguous()
 if a=='C3':x=x.repeat(1,3,1,1)
 return torch.cat([net(b) for b in x.split(4)])
def save(path,arr):
 assert np.isfinite(arr).all() and arr.min()>=0 and arr.max()<=1 and arr.std()>.005
 tmp=path.with_suffix('.part')
 with tmp.open('wb') as fp:np.save(fp,arr)
 tmp.replace(path)
@torch.inference_mode()
def generate(pilot):
 assert t.AMP
 torch.cuda.set_per_process_memory_fraction(.15)
 split=t.get_split()
 if pilot:
  dest=ROOT/'pilot';ids=split['val'][:1]
  assert not set(ids)&set(split['test'])
 else:
  assert json.loads((ROOT/'manifest.json').read_text())==manifest()
  dest=ROOT/'test';ids=split['test']
 dest.mkdir(exist_ok=True)
 low={s:load_inputs(s) for s in ids}
 assert pilot or sum(map(len,low.values()))==134
 coarse={}
 for a in ['coarse']+ARMS:
  p=dest/a;p.mkdir(exist_ok=True);net=None;maxdiff=0.
  for j,s in enumerate(ids):
   path=p/(s+'.npy')
   if not path.is_file():
    if net is None:net=load_net(a)
    pred=predict(net,a,low[s],coarse.get(s),373+j)
    save(path,pred[:,0].cpu().numpy())
   v=np.load(path)
   assert v.shape==low[s][:,1].shape and np.isfinite(v).all()
   if a=='coarse':coarse[s]=torch.from_numpy(v[:,None]).cuda()
   if pilot:
    orig=weight(a).parent/(s+'.npy')
    delta=np.abs(v-np.load(orig))
    maxdiff=max(maxdiff,float(delta.mean()))
    assert maxdiff<.0002,(a,maxdiff,delta.max())
  print(time.ctime(),a,len(ids),'validation mean abs delta',maxdiff) if pilot else print(time.ctime(),a,len(ids))
  del net
 if pilot:
  atomic(dest/'pass.json',dict(arms=ARMS,validation_only=True));return
 sel=json.loads((ROOT/'manifest.json').read_text())['selection']
 for s in ids:
  p=dest/'selected';p.mkdir(exist_ok=True)
  out=p/(s+'.npy')
  if not out.exists():save(out,sum(w*np.load(dest/a/(s+'.npy')) for a,w in sel['weights'].items()))
 atomic(dest/'predictions.json',dict(arms=ARMS,n=len(ids),selected=sel['choice']))
def scores():
 doc=json.loads((ROOT/'manifest.json').read_text());assert doc==manifest()
 d=ROOT/'test';assert (d/'predictions.json').exists()
 if (ROOT/'complete.json').exists():print('already scored');return
 ids=t.get_split()['test'];rows=[]
 for s in ids:
  receipt=d/(s+'.json')
  if not receipt.exists():
   with np.load(t.CACHE/'T1'/(s+'.npz')) as f:x,y,m=f['x'],f['y'],f['mask']
   items={}
   for a in ['input']+ARMS+['selected']:
    v=x if a=='input' else np.load(d/a/(s+'.npy'))
    items[a]=measure(v,y,m)
   atomic(receipt,items)
  results=json.loads(receipt.read_text())
  assert set(results)==set(ARMS+['selected','input'])
  for a,metrics in results.items():
   rows.append(dict(subject=s,arm=a,**metrics,**{'vs_S3_'+k:v-results['S3'][k] for k,v in metrics.items()}))
  print('finished held-out subject',len(rows)//(len(ARMS)+2))
 summary=[]
 for a in ['input']+ARMS+['selected']:
  subset=[r for r in rows if r['arm']==a];assert len(subset)==4 and {r['subject'] for r in subset}==set(ids)
  avgs={k:float(np.mean([r[k] for r in subset])) for k in list(subset[0])[2:]}
  summary.append(dict(arm=a,n=len(subset),**avgs,ssim_wins=sum(r['vs_S3_ssim']>0 for r in subset)))
 export(ROOT/'subjects.csv',rows);export(ROOT/'summary.csv',summary)
 atomic(ROOT/'complete.json',dict(n=len(ids),methods=len(summary),choice=doc['selection']['choice']))
 print('complete',len(rows),'records')
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['pilot','lock','predict','score']);args=ap.parse_args()
 ROOT.mkdir(exist_ok=True,parents=True)
 lock=open(ROOT/'lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 if args.stage=='pilot':generate(True)
 elif args.stage=='lock':
  assert json.loads((ROOT/'pilot/pass.json').read_text())['arms']==ARMS
  lock_selection()
 elif args.stage=='predict':generate(False)
 else:scores()
