"""Rigid 3T sampling on acquired low-field planes. Keep first pass intact."""
import sys,json,os
from pathlib import Path as P
import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation
from kcl_mri.data import prepare as pre
base=P('bupt-r2')
def rigid(l,h,al,ah):
 cl=(np.array(l.shape)-1)/2;ch=(np.array(h.shape)-1)/2
 def transform(p):
  a=np.eye(4);r=Rotation.from_rotvec(np.deg2rad(p[:3])).as_matrix()
  a[:3,:3]=np.linalg.solve(al[:3,:3],r@ah[:3,:3])
  a[:3,3]=cl+np.linalg.solve(al[:3,:3],p[3:])-a[:3,:3]@ch
  return a
 starts=[np.array([0.,0,0,0,-10,-30]),np.array([0.,0,0,0,-25,-35]),np.zeros(6)]
 rng=np.random.default_rng(17)
 for sigma,count in [(3,13000),(1.35,30000),(.7,45000)]:
  ls=ndi.gaussian_filter(l,[sigma,sigma,0])
  hs=ndi.gaussian_filter(h,sigma/np.linalg.norm(ah[:3,:3],axis=0))
  xyz=np.stack([rng.uniform(28,l.shape[0]-28,count),rng.uniform(20,l.shape[1]-20,count),rng.integers(0,l.shape[2],count)])
  fixed=ndi.map_coordinates(ls,xyz,order=1)
  ids=(fixed*31).astype(np.int32)*32
  def cost(p):
   a=np.linalg.inv(transform(p));coords=a[:3,:3]@xyz+a[:3,3:4]
   vals=ndi.map_coordinates(hs,coords,order=1)
   table=np.bincount(ids+(vals*31).astype(np.int32),minlength=1024).reshape(32,32)/count
   denom=table.sum(0)[None,:]*table.sum(1)[:,None]
   nz=table>0
   return -np.dot(table[nz],np.log(table[nz]/denom[nz]))
  if sigma==3:
   # Coarse translation search, followed by local rigid refinement.
   grid=[np.array([0.,0,0,0,y,z]) for y in range(-40,16,8) for z in range(-54,5,9)]
   starts=sorted(grid,key=cost)[:2]+starts[:1]
  cand=[]
  for p in starts:
   res=minimize(cost,p,method='Powell',options={'maxiter':8,'xtol':.08,'ftol':.0004})
   for q in (p,res.x):
    if np.linalg.norm(q[:3])<30 and abs(q[3])<45 and abs(q[4])<55 and abs(q[5])<65:cand.append((cost(q),q))
  v,best=min(cand,key=lambda x:x[0]);starts=[best]
  print(sigma,round(-v,5),np.round(best,2),flush=True)
 return transform(np.zeros(6)),transform(best),best,-cost(np.zeros(6)),-cost(best)
if __name__=='__main__':
 pre.rigid=rigid
 for d in ['cache/T1','qc/T1','status']: (base/d).mkdir(parents=True,exist_ok=True)
 for s in sys.argv[1:]:
  assert s in ['BUPT%03d'%k for k in (2,5,6)]
  if (base/'status'/(s+'.json')).exists():continue
  print('BEGIN',s,flush=True)
  r=pre.process((P('input')/s,'T1',base,True))
  r.update(spacing=json.loads(P('prep/status/'+s+'.json').read_text())['spacing'],registration='low-plane-mi-v2')
  print(r,flush=True)
  (base/'status'/(s+'.json')).write_text(json.dumps(r,indent=2))
