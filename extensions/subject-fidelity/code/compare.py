"""Subject-level validation only. Start when A and D have been saved on host 1."""
import json,csv,time,sys
from pathlib import Path as P
import numpy as np
from kcl_mri.metrics import subject_metrics
from scipy.ndimage import shift,binary_erosion
def evaluation(sid,x,y,m,kind,param):
 r=subject_metrics(x,y,m)
 assert np.isfinite(list(r.values())).all()
 return dict(subject=sid,analysis=kind,setting=param,**r)
def compare(x,a,d,y,m,sid):
 rows=[]
 for weight in [0.,.25,.5,.75,1.]:
  rows.append(evaluation(sid,weight*a+(1-weight)*d,y,m,'mix_A',weight))
 # One common support for every direction and all shifts. Axial pixel spacing = 1 mm.
 common=binary_erosion(m,structure=np.ones((1,7,7)))
 for mm in [0,.5,1,2,3]:
  for dx,dy in ([(0,0)] if mm==0 else [(mm,0),(-mm,0),(0,mm),(0,-mm)]):
   ref=shift(y,(0,dy,dx),order=1,mode='constant',prefilter=False) if mm else y
   for k,p in [('A',a),('D',d)]:
    r=evaluation(sid,p,ref,common,'offset_'+k,mm);r.update(dx=dx,dy=dy);rows.append(r)
 for k,p in [('input',x),('A',a),('D',d)]:
  inner=binary_erosion(m,structure=np.ones((1,15,15)))
  for area,region in [('head',m),('interior',inner),('outer7',m&~inner)]:
   err=p[region].astype(np.float64)-y[region]
   rows.append(dict(subject=sid,analysis='mae_'+area,setting=k,mae=float(np.mean(abs(err))),pixels=len(err)))
 return rows
if __name__=='__main__':
 test='--check' in sys.argv
 root=P('runs/main/group-1')
 if test:
  a=np.load('pilot_low.npy')[:,0];rows=compare(a,a*.98,a*.96,a,a>0,'toy')
  assert len(rows)==48;print('compare check',len(rows));sys.exit(0)
 if '--wait' in sys.argv:
  for _ in range(2160):
   if all((root/k/'done.json').is_file() for k in ['A','D']):break
   time.sleep(60)
 assert all((root/k/'done.json').is_file() for k in ['A','D'])
 rows=[]
 for sid in json.load(open('split.json'))['val']:
  with np.load('prep/cache/T1/'+sid+'.npz') as z:
   a,d=[np.load(root/k/(sid+'.npy')) for k in ['A','D']]
   rows+=compare(z['x'],a,d,z['y'],z['mask'].astype(bool),sid)
 assert len(rows)==144
 dest=P('runs/main/validation.csv')
 with dest.with_suffix('.tmp').open('w') as f:
  w=csv.DictWriter(f,fieldnames='subject analysis setting dx dy ssim psnr mae pixels'.split());w.writeheader();w.writerows(rows)
 dest.with_suffix('.tmp').replace(dest)
 print('validation complete',len(rows))
