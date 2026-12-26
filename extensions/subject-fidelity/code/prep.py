import json,csv,fcntl,time,traceback
from pathlib import Path as P
from sources import pairs
from kcl_mri.data.prepare import process
import nibabel as nib,numpy as np
lock=open('logs/prep.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
split=json.load(open('split.json')); cases={}
for u,p in pairs('bupt'):
 k='BUPT'+p.split('/')[2]
 cases.setdefault(k,{})['HFC' if p.startswith('BUPT/0') else 'GE']=P(p)
for group in ['train','val','test']:
 for k in split[group]:
  cases[k]={s:P(p) for _,p in pairs('kcl') for s in ['GE','HFC'] if p.startswith('KCL/'+k+'/ses-'+s) and p.endswith('gz')}
assert len(cases)==33 and all(len(r)==2 for r in cases.values())
source={r['subject']:r for r in csv.DictReader(open('../../../artifacts/qc/T1/summary.csv',encoding='utf-8-sig'))}
for path in ['prep/cache/T1','prep/qc/T1','prep/status']:P(path).mkdir(exist_ok=True,parents=True)
assert all(p.exists() for pair in cases.values() for p in pair.values()), 'Missing input. Run data.py fetch first.'
remaining=set(cases);deadline=time.time()+86400
while remaining and time.time()<deadline:
 for sid in list(sorted(remaining)):
  rows=cases[sid]
  if not all(p.exists() for p in rows.values()):continue
  try:
   subject=P('input')/sid
   for s,p in rows.items():
    link=subject/('ses-'+s)/'anat'/(sid+'_'+s+'_T1w.nii.gz')
    link.parent.mkdir(exist_ok=True,parents=True)
    if not link.exists():link.symlink_to(p.resolve())
    assert link.resolve()==p.resolve()
   m=nib.as_closest_canonical(nib.load(rows['HFC']))
   result=process((subject,'T1',P('prep'),False))
   result['spacing']=np.round(m.header.get_zooms(),3).tolist()
   if sid in source:
    ref=source[sid]
    result['dice_delta']=round(result['foreground_dice']-float(ref['foreground_dice']),5)
    if int(ref['slices'])!=result['slices'] or abs(result['dice_delta'])>.015:result['status']='review'
   with np.load('prep/cache/T1/'+sid+'.npz') as z:
    assert z['x'].shape==z['y'].shape==z['mask'].shape==(result['slices'],256,256)
    assert np.isfinite(z['x']).all() and np.isfinite(z['y']).all() and z['mask'].sum()>1000
   print(json.dumps(result),flush=True)
   tmp=P('prep/status/'+sid+'.tmp');tmp.write_text(json.dumps(result));tmp.replace(tmp.with_suffix('.json'))
  except Exception:
   raise
  remaining.remove(sid)
 if remaining:time.sleep(15)
print('ended',len(remaining),'missing')

assert not remaining
