"""Validation-only selection. Does not run inference or freeze a test manifest."""
from pathlib import Path as P
from check_loo import measure
from individual import export
import json,sys,numpy as np
ROOT=P('runs/selection')
BASE={'A':1,'D':1,'M':2,'C3':2,'S3':2,'R3':2}
EXT='reg flow ddim bridge resreg resflow pyr_ind pyr_ar'.split()
KEYS=['ssim','mae','psnr']
def folder(a):
 return P('runs/main/group-'+str(BASE[a]))/a if a in BASE else P('runs/extend')/a
def summarize(name,results):
 return dict(arm=name,**{k:np.mean([r[k] for r in results.values()]) for k in KEYS})
def order(row):
 return (-row['ssim'],row['mae'])
def run(full):
 dest=ROOT/('all' if full else 'baseline');dest.mkdir(parents=True,exist_ok=True)
 split=json.load(open('split.json'));ids=split['val']
 assert len(ids)==3 and not set(ids)&set(split['train']+split['test'])
 arms=list(BASE)+(EXT if full else [])
 targets={}
 for sid in ids:
  with np.load('prep/cache/T1/'+sid+'.npz') as z:targets[sid]=(z['y'],z['mask'])
 results={};summary={}
 for a in arms:
  done=json.loads((folder(a)/'done.json').read_text())
  assert set(done['subjects'])==set(ids)
  results[a]=done['subjects']
  summary[a]=summarize(a,results[a])
  assert all(abs(summary[a][k]-done['scores'][k])<1e-6 for k in KEYS)
 best=min(arms,key=lambda a:order(summary[a]))
 combos=[('R3',w) for w in (.25,.5,.75)]
 if full:combos.append((min(EXT,key=lambda a:order(summary[a])),.5))
 specs={}
 for other,w in combos:
  name='S3_'+str(int(100*w))+'_'+other
  specs[name]={'S3':w,other:1-w}
  results[name]={}
  for sid,(y,m) in targets.items():
   p=sum(alpha*np.load(folder(model)/(sid+'.npy')) for model,alpha in specs[name].items())
   results[name][sid]=measure(p,y,m)
  summary[name]=summarize(name,results[name])
 rows=[];agg=[]
 for a,stats in results.items():
  diffs=[]
  for sid,m in stats.items():
   ds={'diff_'+k:m[k]-results[best][sid][k] for k in KEYS}
   rows.append(dict(subject=sid,arm=a,reference=best,**m,**ds))
   diffs.append(ds['diff_ssim'])
  agg.append(dict(**summary[a],reference=best,delta_ssim=np.mean(diffs),wins=sum(d>0 for d in diffs)))
 ranked=sorted(agg,key=order)
 eligible=[r for r in ranked if r['arm'] in specs and r['delta_ssim']>=.001 and r['wins']>=2]
 choice=eligible[0]['arm'] if eligible else best
 export(dest/'subject.csv',rows);export(dest/'summary.csv',ranked)
 print('best single',best,'best eligible',choice)
 print([(r['arm'],round(r['ssim'],6),r['wins']) for r in ranked])
 if full:
  with (dest/'selection.json').open('w') as f:
   json.dump(dict(best_single=best,choice=choice,weights=specs.get(choice,{choice:1.}),candidates=specs,validation_subjects=len(ids)),f,indent=2)
if __name__=='__main__':run('--full' in sys.argv)
