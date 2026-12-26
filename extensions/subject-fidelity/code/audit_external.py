"""Check every derived-domain receipt, independent validation blend, and paired signs."""
import csv,json
from pathlib import Path as P
import numpy as np
from kcl_mri.metrics import subject_metrics
from select_val import folder
from individual import export
root=P('runs/leiden-derived')
r=list(csv.DictReader((root/'scores.csv').open()))
files=sorted(P('Leiden').glob('ZN_PAIR_*'))
assert len(files)==11 and len(r)==66
assert not set(p.name for p in files)&set(sum(json.load(open('split.json')).values(),[]))
pairs=[]
for f in files:
 sub=[a for a in r if a['subject']==f.name]
 assert len(sub)==6
 assert {tuple(a[k] for k in ['method','region']) for a in sub}=={(a,b) for a in ['M','S3','input'] for b in ['mask','inner8']}
 raw=json.load((root/(f.name+'.json')).open())
 for a,b in zip(sub,raw):
  assert a=={k:str(v) for k,v in b.items()}
  assert int(a['slices'])>=15 and .88<float(a['support_dice'])<=1
 for region in ['mask','inner8']:
  q={a['method']:a for a in sub if a['region']==region}
  for ref in ['input','M']:
   d={k:float(q['S3'][k])-float(q[ref][k]) for k in ['ssim','mae','psnr']}
   pairs.append(dict(subject=f.name,region=region,ref=ref,**d))
for z in csv.DictReader((root/'summary.csv').open()):
 subset=[a for a in r if a['region']==z['region'] and a['method']==z['method']]
 for k in ['ssim','mae','psnr']:assert abs(np.mean([float(a[k]) for a in subset])-float(z[k]))<1e-8
export(root/'differences.csv',pairs)
for reg in ['mask','inner8']:
 for ref in ['input','M']:
  s=[a for a in pairs if a['ref']==ref and a['region']==reg]
  print(reg,ref,'S3 wins SSIM/MAE/PSNR',sum(a['ssim']>0 for a in s),sum(a['mae']<0 for a in s),sum(a['psnr']>0 for a in s))
rows=list(csv.DictReader(open('runs/selection/baseline/subject.csv')))
err=[]
for sid in json.load(open('split.json'))['val']:
 a,b=[np.load(folder(model)/(sid+'.npy')) for model in ['S3','R3']]
 ref=next(v for v in rows if v['subject']==sid and v['arm']=='S3_50_R3')
 with np.load('prep/cache/T1/'+sid+'.npz') as z:
  m=subject_metrics((a+b)/2,z['y'],z['mask'])
 err.extend(abs(float(ref[k])-m[k]) for k in m)
 assert float(ref['diff_ssim'])>0 and float(ref['diff_mae'])<0 and float(ref['diff_psnr'])>0
print('max blend discrepancy',max(err));assert max(err)<5e-5
