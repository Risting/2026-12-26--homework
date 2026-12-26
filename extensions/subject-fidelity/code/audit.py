import json,csv,sys
from pathlib import Path as P
import numpy as np
s=json.load(open('split.json'));assert len(set(sum(s.values(),[])))==23
def audit(h,arms):
 for k in arms:
  p=P('runs/main/group-'+h)/k
  if not (p/'done.json').exists():
   print('pending',h,k);continue
  end=json.loads((p/'done.json').read_text());cfg=json.loads((p/'config.json').read_text());hist=json.loads((p/'history.json').read_text())
  assert cfg['train']==s['train'] and cfg['val']==s['val']
  assert [r['epoch'] for r in hist]==list(range(1,end['ran']+1))
  assert set(end['subjects'])==set(s['val'])
  assert (p/'best.pth').stat().st_size>100000 and (p/'last.pth').stat().st_size>100000
  assert abs(max(r['ssim'] for r in hist if 'ssim' in r)-end['scores']['ssim'])<1e-5
  for sid in s['val']:
   with np.load('prep/cache/T1/'+sid+'.npz') as z:
    pred=np.load(p/(sid+'.npy')); mask=z['mask'].astype(bool)
    assert pred.shape==z['y'].shape and np.isfinite(pred).all()
    e=pred[mask].astype(float)-z['y'][mask];a=end['subjects'][sid]
    assert abs(np.mean(abs(e))-a['mae'])<1e-6 and abs(-10*np.log10(np.mean(e**2))-a['psnr'])<1e-5
  for key in ['ssim','mae','psnr']:
   assert abs(np.mean([a[key] for a in end['subjects'].values()])-end['scores'][key])<1e-5
  print('OK',h,k,end['epoch'],end['scores'])
audit('1','W D A M L F'.split());audit('2','W D M S3 C3 R R3 N'.split())
f=P('runs/main/validation.csv')
if f.exists():
 rows=list(csv.DictReader(f.open()))
 assert len(rows)==144 and set(r['subject'] for r in rows)==set(s['val'])
 assert len(set((r['subject'],r['analysis'],r['setting'],r['dx'],r['dy']) for r in rows))==144
 print('OK validation',len(rows))
