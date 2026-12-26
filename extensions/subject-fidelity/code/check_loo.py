"""Recompute held-out metrics with a second implementation (CPU FP64)."""
import csv,json
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter,minimum_filter

def measure(x,y,m):
 x=x.astype(float);y=y.astype(float);m=m.astype(bool)
 assert x.shape==y.shape==m.shape and np.isfinite(x).all() and m.any()
 v=minimum_filter(m,(1,11,11),mode='constant',cval=0)
 assert v.any()
 def g(a):return gaussian_filter(a,(0,1.5,1.5),truncate=5/1.5)[v]
 a,b=g(x),g(y);c,d,e=g(x*x),g(y*y),g(x*y)
 ss=(2*a*b+.0001)*(2*(e-a*b)+.0009)/((a*a+b*b+.0001)*(np.maximum(c-a*a,0)+np.maximum(d-b*b,0)+.0009))
 err=x[m]-y[m]
 return dict(ssim=ss.mean(),mae=np.abs(err).mean(),psnr=-10*np.log10((err**2).mean()))
def main():
 root=Path('runs/bupt-r2-M');ids=sorted(p.name for p in root.glob('BUPT*') if p.is_dir())
 assert len(ids)==10
 rows=[];worst=0
 for sid in ids:
  d=root/sid;score=json.loads((d/'scores.json').read_text())
  assert score['holdout']==sid and sorted(score['train'])==[q for q in ids if q!=sid] and score['epochs']==40
  with np.load('bupt-r2/cache/T1/'+sid+'.npz') as z:y,m=z['y'],z['mask']
  row=dict(subject=sid,layers=len(y))
  for label,n in [('zero',0),('scratch',40),('adapt',40)]:
   assert len(score['results'][label]['loss'])==n
   metrics=measure(np.load(d/(label+'.npy')),y,m)
   for k,u in metrics.items():
    delta=abs(u-score['results'][label]['metrics'][k]);worst=max(delta,worst)
    assert delta<(5e-5 if k=='ssim' else 1e-6),(sid,label,k,delta)
    row[label+'_'+k]=u
    if label=='adapt':row['diff_'+k]=u-row['scratch_'+k]
  rows.append(row)
 with (root/'heldout.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 print('max discrepancy',worst)
 for key in list(rows[0])[2:]:
  s=np.array([r[key] for r in rows]);print(key,s.mean(),s.std(ddof=1),sum(s>0) if key.startswith('diff') else '')
 print('failures',[(r['subject'],r['diff_ssim']) for r in rows if r['diff_ssim']<0])
if __name__=='__main__':main()
