"""Does disagreement identify high-error pixels? Keep thresholds fixed and report per subject."""
from pathlib import Path as P
import numpy as np,json,csv
from scipy.ndimage import minimum_filter
from individual import export,gradients
def rank10(a):
 assert np.isfinite(a).all() and a.std()>0
 n=len(a)//10
 ids=np.argpartition(a,len(a)-n)[-n:]
 hit=np.zeros(len(a),dtype=bool);hit[ids]=True
 return hit
def check(sid,context,region,proxy,error,score):
 bad=rank10(error);flag=rank10(score)
 return dict(subject=sid,context=context,region=region,proxy=proxy,voxels=len(error),prevalence=bad.mean(),
             precision=bad[flag].mean(),lift=bad[flag].mean()/bad.mean(),mae=error.mean(),
             flagged_mae=error[flag].mean(),retained_mae=error[~flag].mean())
def run():
 groups={'neighbors':('runs/main/group-2/S3','runs/main/group-2/C3'),
         'backbone':('runs/main/group-2/S3','runs/main/group-2/R3'),
         'flow_start':('runs/extend/resflow','runs/extend/flow'),
         'flow_vs_bridge':('runs/extend/resflow','runs/extend/bridge'),
         'pyramid':('runs/extend/pyr_ar','runs/extend/pyr_ind')}
 ids=json.load(open('split.json'))['val']
 for key,(a,b) in groups.items():
  if not all((P(p)/'done.json').exists() for p in [a,b]):continue
  dest=P('runs/identity')/('risk_'+key+'.csv')
  if dest.exists():continue
  rows=[]
  for sid in ids:
   with np.load('prep/cache/T1/'+sid+'.npz') as z:x,y,m=z['x'],z['y'],z['mask']
   primary=np.load(P(a)/(sid+'.npy'));reference=np.load(P(b)/(sid+'.npy'))
   d=np.abs(primary-reference);err=np.abs(primary-y)
   # No label-derived edge regions are used for the proxy.
   for region,width in [('valid',1),('inner',23)]:
    valid=minimum_filter(m,(1,width,width),mode='constant')>0
    for proxy,signal in [('disagreement',d),('input_gradient',gradients(x)),('output_gradient',gradients(primary))]:
     rows.append(check(sid,key,region,proxy,err[valid],signal[valid]))
  assert len(rows)==18
  export(dest,rows)
  print(key,[(p,round(np.mean([r['lift'] for r in rows if r['region']=='inner' and r['proxy']==p]),3)) for p in ('disagreement','input_gradient','output_gradient')])
if __name__=='__main__':run()
