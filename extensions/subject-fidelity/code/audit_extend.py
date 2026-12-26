"""Independent CPU audit of the extension cohort, training protocol and saved predictions."""
from pathlib import Path as P
import json,sys,numpy as np
from check_loo import measure
split=json.load(open('split.json'))
train,val,test=map(split.get,['train','val','test'])
assert len(set(train+val+test))==23 and (len(train),len(val),len(test))==(16,3,4)
root=P('runs/extend')
def get(p):return json.loads(p.read_text())
def main():
 pending=[];held=[]
 for i in range(5):
  p=root/'coarse'/str(i);flag=p/'done.json'
  if not flag.is_file():pending.append('coarse'+str(i));continue
  meta=get(flag);ids=train[i::4] if i<4 else val
  assert meta['held']==ids and meta['train']==[s for s in train if s not in ids]
  assert len(meta['history'])==56 and np.isfinite(meta['history']).all()
  assert set(q.stem for q in p.glob('*.npy'))==set(ids)
  for sid in ids:
   a=np.load(p/(sid+'.npy'));s=get(P('prep/status')/(sid+'.json'))
   assert a.shape==(s['slices'],256,256) and np.isfinite(a).all() and a.min()>=0 and a.max()<=1
  held+=ids
  print('OK coarse',i,len(ids))
 assert len(held)==len(set(held)) and not set(held)&set(test)
 for arm in 'reg flow ddim bridge resreg resflow pyr_ind pyr_ar'.split():
  p=root/arm
  if not (p/'done.json').exists():pending.append(arm);continue
  assert get(p/'pilot.json')['status']=='ok'
  d=get(p/'done.json');cfg=get(p/'config.json');h=get(p/'history.json')
  assert cfg['train']==train and cfg['val']==val and cfg['epochs']==len(h)==64
  assert [r['epoch'] for r in h]==list(range(1,65))
  assert [r['epoch'] for r in h if 'ssim' in r]==[2]+list(range(4,65,4))
  assert d['epoch']==max((r for r in h if 'ssim' in r),key=lambda r:(r['ssim'],-r['mae']))['epoch']
  assert set(q.stem for q in p.glob('*.npy'))==set(val)
  for sid in val:
   with np.load('prep/cache/T1/'+sid+'.npz') as z:
    stats=measure(np.load(p/(sid+'.npy')),z['y'],z['mask'])
   for k,v in stats.items():assert abs(d['subjects'][sid][k]-v)<(5e-5 if k=='ssim' else 1e-6)
  for key,v in d['scores'].items():assert abs(v-np.mean([d['subjects'][s][key] for s in val]))<1e-6
  print('OK',arm,d['epoch'],d['scores'])
 print('pending',pending)
 if '--final' in sys.argv:assert not pending
if __name__=='__main__':main()
