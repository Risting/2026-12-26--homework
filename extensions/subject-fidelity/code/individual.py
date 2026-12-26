"""Validation-only subject matching with common spatial support, no fitting to a 3T target."""
from pathlib import Path as P
import json,csv,sys
import numpy as np
from scipy.ndimage import gaussian_filter,minimum_filter,center_of_mass
def bandpass(a):
 f1=gaussian_filter(a,(0,1.,1.),truncate=3.)
 f3=gaussian_filter(a,(0,3.,3.),truncate=3.)
 return [f3,f1-f3,a-f1]
def center(mask,z):
 # Restrict to a fixed 17-slice slab (5 mm sampling). Keep the native in-plane grid.
 iz,iy,ix=np.rint(center_of_mass(mask)).astype(int)
 assert iz>=8 and iz+8<len(z) and (np.diff(z[iz-8:iz+9])==1).all()
 assert 96<=ix<=160 and 96<=iy<=160
 return np.s_[iz-8:iz+9,iy-96:iy+96,ix-96:ix+96]
def standardized(a):
 a=a.astype(np.float64);a-=a.mean()
 return a/max(1e-15,np.sqrt((a*a).sum()))
def export(p,rows):
 assert rows
 with p.with_suffix('.tmp').open('w') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 p.with_suffix('.tmp').replace(p)
def gradients(a):
 return np.hypot(np.diff(a,axis=1,prepend=a[:,:1]),np.diff(a,axis=2,prepend=a[:,:,:1]))
def anatomy(pred,y,m,z):
 support=minimum_filter(m,size=(1,7,7),mode='constant')>0
 gy=gradients(y);gp=gradients(pred);threshold=np.quantile(gy[support],.8)
 edge=support&(gy>=threshold);interior=support&~edge
 pair=support[:-1]&support[1:]&(np.diff(z)==1)[:,None,None]
 dy=np.diff(y,axis=0)[pair];dp=np.diff(pred,axis=0)[pair]
 return dict(edge_mae=np.abs(pred-y)[edge].mean(),interior_mae=np.abs(pred-y)[interior].mean(),
             grad_mae=np.abs(gp-gy)[support].mean(),adj_diff_mae=np.abs(dp-dy).mean(),
             adj_ratio=np.abs(dp).mean()/np.abs(dy).mean())
def main():
 dest=P('runs/identity');dest.mkdir(exist_ok=True)
 split=json.load(open('split.json'));ids=split['val']
 assert len(ids)==3 and not set(ids)&set(split['test'])
 data={};crops={}
 for sid in ids:
  with np.load('prep/cache/T1/'+sid+'.npz') as d:
   x,y,m,z=[d[k] for k in ['x','y','mask','z']]
  data[sid]=(x,y,m,z);crops[sid]=center(m,z)
 support=np.logical_and.reduce([data[s][2][crops[s]] for s in ids])
 # Allow a 9 mm filter radius and up to 2 mm shift, exclude boundaries.
 support=minimum_filter(support,(1,23,23),mode='constant')
 assert support.sum()>50000
 print('common voxels',support.sum())
 refs=[bandpass(data[s][1][crops[s]]) for s in ids]
 anchors=[[standardized(b[support]) for b in r] for r in refs]
 methods=dict(input=None,self=None,wrong=None)
 for model in sys.argv[1:]:
  name,folder=model.split('=',1)
  assert name not in methods and (P(folder)/'done.json').exists()
  methods[name]=P(folder)
 for name,root in methods.items():
  rows=[];structure=[]
  for i,sid in enumerate(ids):
   x,y,m,z=data[sid]
   if name=='wrong':bands=refs[(i+1)%len(ids)]
   elif name=='self':bands=refs[i]
   else:
    p=x if name=='input' else np.load(root/(sid+'.npy'))
    assert p.shape==y.shape and np.isfinite(p).all()
    structure.append(dict(subject=sid,method=name,**anatomy(p,y,m,z)))
    bands=bandpass(p[crops[sid]])
   for j,b in enumerate(bands):
    for step in [0,1,2]:
     shifts=[(0,0)] if step==0 else [(step,0),(-step,0),(0,step),(0,-step)]
     for dx,dy in shifts:
      a=standardized(np.roll(b,(dy,dx),axis=(1,2))[support])
      cs=[float(np.sum(a*r[j])) for r in anchors]
      others=[v for k,v in enumerate(cs) if k!=i];gap=cs[i]-np.mean(others)
      assert np.isfinite(cs).all()
      if name=='self' and not step:assert abs(cs[i]-1)<1e-6
      if name=='wrong' and not step:assert abs(max(others)-1)<1e-6
      rows.append(dict(subject=sid,method=name,band=['low','mid','high'][j],offset_mm=step,dx=dx,dy=dy,
                       voxels=int(support.sum()),own=cs[i],other_mean=np.mean(others),gap=gap,rank1=int(cs[i]>max(others))))
  assert len(rows)==len(ids)*3*(1+4+4)
  export(dest/(name+'.csv'),rows)
  if structure:export(dest/(name+'_anatomy.csv'),structure)
  print(name,[round(np.mean([r['gap'] for r in rows if r['band']==b and not r['offset_mm']]),5) for b in ['low','mid','high']])
if __name__=='__main__':main()
