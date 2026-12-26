"""Check completeness, cost accounting and validation-only comparisons."""
import csv,json,math
from pathlib import Path as P
from statistics import mean
from individual import export
root=P('runs/extend');d=root/'sampling'
ids=set(json.load(open('split.json'))['val'])
def read(name):return list(csv.DictReader((d/(name+'.csv')).open()))
def checkrows(rows):
 assert len(rows)==3 and set(r['subject'] for r in rows)==ids
 assert sum(int(r['layers']) for r in rows)==107
 assert all(0<float(r['total_ms'])<1e6 for r in rows)
def reduce(rows):
 checkrows(rows);n={int(r['nfe']) for r in rows};assert len(n)==1
 return dict(nfe=n.pop(),ms_per_slice=sum(float(r['total_ms']) for r in rows)/107)
def metrics(rows):
 out={k:mean(float(r[k]) for r in rows) for k in ['ssim','psnr','mae']}
 assert all(math.isfinite(v) for v in out.values())
 return out
def main():
 summary=[];profiles=[];total=0
 ref=read('reference');assert len(ref)==12
 for a in ['M','C3','S3','R3']:
  values=json.loads((P('runs/main/group-2')/a/'done.json').read_text())['scores']
  summary.append(dict(arm=a,solver='direct',steps=1,draws=1,**reduce([r for r in ref if r['arm']==a]),**values))
 for a in ['reg','flow','ddim','bridge','resreg','resflow','pyr_ind','pyr_ar']:
  rows=read(a);meta=json.loads((d/(a+'.json')).read_text());assert len(rows)==meta['rows']
  total+=len(rows)
  done=json.loads((root/a/'done.json').read_text())
  cfg=json.loads((root/a/'config.json').read_text())
  groups={}
  for r in rows:
   assert r['arm']==a
   k=int(r['steps']);q=int(r['draws']);sol=r['solver']
   assert k in [1,2,4,8] and q in [1,4]
   assert int(r['nfe'])==int(a in ('resreg','resflow','pyr_ind','pyr_ar'))+q*k*(3 if a.startswith('pyr_') else 1)
   groups.setdefault((sol,k,q),[]).append(r)
  expected=set()
  for k in ([1] if a.endswith('reg') else [1,2,4,8]):
   sol='direct' if a.endswith('reg') else 'ddim' if a=='ddim' else 'brownian' if a=='bridge' else 'euler'
   for q in ([1,4] if (a=='ddim' or (a=='bridge' and k>1)) else [1]):
    expected.add((sol,k,q))
    if a=='ddim' and k>1:expected.add(('ddpm',k,q))
  assert set(groups)==expected
  for (sol,k,q),rr in groups.items():
   agg=metrics(rr)
   summary.append(dict(arm=a,solver=sol,steps=k,draws=q,**reduce(rr),**agg))
   if k==cfg['steps'] and sol!='ddpm' and q==1:
    for r in rr:
     prev=done['subjects'][r['subject']]
     for key in agg:
      err=abs(float(r[key])-prev[key])
      assert err<(.01 if key=='psnr' else .0005),(a,key,err)
  if a.startswith('pyr_'):
   aux=read(a+'_exposure')
   assert len(aux)==meta['exposure']==(18 if a=='pyr_ar' else 9)
   for size in (64,128,256):
    for mode in (['oracle','predicted'] if a=='pyr_ar' else ['predicted']):
     rr=[r for r in aux if int(r['level'])==size and r['previous']==mode]
     assert len(rr)==3 and {r['subject'] for r in rr}==ids
     profiles.append(dict(arm=a,level=size,previous=mode,**metrics(rr)))
 assert total==117 and len(summary)==43 and len(profiles)==9,(total,len(summary),len(profiles))
 export(d/'summary.csv',summary);export(d/'exposure_summary.csv',profiles)
 print('checked',total,'sampling rows,',len(summary),'settings including regressors,',len(profiles),'pyramid diagnostics')
if __name__=='__main__':main()
