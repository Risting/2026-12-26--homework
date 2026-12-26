"""Out-of-domain check on packaged LUMC derivatives. The 3T mask was propagated
by the data provider. Never use these pairs for selection, training or a deployment claim.
See https://github.com/PeirongLiL/MRI-PairedField/blob/main/docs/PROCESSING.md .
"""
from pathlib import Path as P
import os,json,sys,fcntl,csv,time
import nibabel as nib
import numpy as np
import scipy.ndimage as ndi
from kcl_mri.data.prepare import normalize
from check_loo import measure
from individual import export
ROOT=P('runs/leiden-derived')
SOURCE=P('Leiden')
def read_pair(folder):
 def volume(field):
  im=nib.load(folder/(folder.name+'_T1W_'+field+'.nii.gz'))
  assert im.shape==(364,436,364)
  assert np.allclose(im.affine,[[.5,0,0,-91.5],[0,.5,0,-126],[0,0,.5,-72],[0,0,0,1]])
  v=im.get_fdata(dtype=np.float32,caching='unchanged')
  assert 0<=v.min()<v.max()<=1 and np.isfinite(v).all()
  # Center of each five-mm interval, average 2x2 in plane. No claim of native thick slices.
  s=v[:,:,5:360:10].transpose(2,1,0)[:,::-1,:]
  s=s.reshape(len(s),218,2,182,2).mean(axis=(2,4))
  return np.pad(s,((0,0),(19,19),(37,37)))
 low=volume('64mT');high=volume('3T')
 m=low>0;h=high>0
 dice=2*(m&h).sum()/(m.sum()+h.sum())
 assert dice>.88,dice
 x,_=normalize(low,m);x[~m]=0
 y,_=normalize(high,h);y[~h]=0
 keep=np.flatnonzero(m.mean(axis=(1,2))>=.06)
 assert len(keep)>=15 and (np.diff(keep)==1).all()
 return x[keep],y[keep],m[keep],float(dice)
def evaluate(folder,models):
 import torch
 tick=time.time()
 x,y,m,dice=read_pair(folder)
 triplet=np.repeat(x[:,None],3,axis=1)
 triplet[1:,0]=x[:-1];triplet[:-1,2]=x[1:]
 valid=ndi.minimum_filter(m,(1,17,17),mode='constant')
 assert valid.sum()>50000
 preds={'input':x}
 with torch.inference_mode():
  for name,net in models.items():
   data=triplet if name=='S3' else x[:,None]
   preds[name]=torch.cat([net(b) for b in torch.from_numpy(data).split(4)]).numpy()[:,0]
 rows=[]
 for label,p in preds.items():
  assert p.shape==x.shape and np.isfinite(p).all()
  for region,mask in [('mask',m),('inner8',valid)]:
   rows.append(dict(subject=folder.name,method=label,region=region,slices=len(x),support_dice=dice,**measure(p,y,mask)))
 print(folder.name,'slices',len(x),'dice',round(dice,5),'time',round(time.time()-tick,1))
 return rows
def main():
 import torch
 from trial import build,t,atomic
 assert not torch.cuda.is_available()
 torch.set_num_threads(2)
 ROOT.mkdir(parents=True,exist_ok=True)
 lock=open(ROOT/'lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 cases=sorted(SOURCE.glob('ZN_PAIR_*'))
 assert len(cases)==11 and all(len(list(p.glob('*_T1W_*.nii.gz')))==2 for p in cases)
 models={}
 for a in ['M','S3']:
  folder=P('runs/main/group-2')/a
  assert (folder/'done.json').exists()
  net=build(a);net.load_state_dict(t.load(folder/'best.pth'))
  models[a]=net.eval().to(memory_format=torch.channels_last)
 allrows=[]
 for folder in cases:
  dst=ROOT/(folder.name+'.json')
  if not dst.exists():
   rows=evaluate(folder,models)
   atomic(dst,rows)
  rows=json.loads(dst.read_text())
  assert len(rows)==6 and all(r['subject']==folder.name for r in rows)
  allrows.extend(rows)
  if '--pilot' in sys.argv:
   print('PILOT PASS');return
 assert len(allrows)==66
 export(ROOT/'scores.csv',allrows)
 results=[]
 for region in ['mask','inner8']:
  for method in ['input','M','S3']:
   subset=[r for r in allrows if r['region']==region and r['method']==method]
   assert len(set(r['subject'] for r in subset))==11
   results.append(dict(region=region,method=method,n=11,**{key:np.mean([r[key] for r in subset]) for key in ['ssim','mae','psnr']}))
   print(results[-1])
 export(ROOT/'summary.csv',results)
if __name__=='__main__':main()
