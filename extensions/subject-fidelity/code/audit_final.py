"""Independent post-lock audit. Reads existing predictions only. Does not select models."""
from pathlib import Path as P
import csv,json
import numpy as np
from final_eval import ROOT,ARMS,manifest
from trial import t,subject_metrics
from individual import export

def audit():
 doc=json.loads((ROOT/'manifest.json').read_text());assert doc==manifest()
 complete=json.loads((ROOT/'complete.json').read_text())
 selection=doc['selection'];assert complete['choice']==selection['choice']
 ids=t.get_split()['test']
 root=ROOT/'test';methods=['input']+ARMS+['selected']
 rows=list(csv.DictReader((ROOT/'subjects.csv').open()))
 summary=list(csv.DictReader((ROOT/'summary.csv').open()))
 assert len(rows)==64 and len(summary)==16 and len(ids)==4
 assert {(r['arm'],r['subject']) for r in rows}=={(a,s) for s in ids for a in methods}
 for a in ARMS+['coarse','selected']:
  assert {p.stem for p in (root/a).glob('*.npy')}==set(ids)
 diffs=[];details=[]
 for s in ids:
  with np.load(t.CACHE/'T1'/(s+'.npz')) as f:x,y,m=f['x'],f['y'],f['mask']
  def load(a):return x if a=='input' else np.load(root/a/(s+'.npy'))
  expected=sum(w*load(a) for a,w in selection['weights'].items())
  assert np.max(np.abs(expected-load('selected')))<1e-6
  ref={r['arm']:r for r in rows if r['subject']==s}
  for a in methods:
   v=load(a);assert np.isfinite(v).all() and v.shape==y.shape
   check=subject_metrics(v,y,m)
   for k,val in check.items():
    err=abs(val-float(ref[a][k]));diffs.append(err)
    assert err<(5e-5 if k=='ssim' else 1e-6),(s,a,k,err)
    assert abs(float(ref[a]['vs_S3_'+k])-(float(ref[a][k])-float(ref['S3'][k])))<1e-8
  per=np.abs(expected-y)
  mae=np.sum(per*m,axis=(1,2))/np.maximum(m.sum(axis=(1,2)),1)
  details.append(dict(subject=s,layers=len(x),worst_slice_index=int(np.argmax(mae)),worst_slice_mae=float(mae.max()),ssim=float(ref['selected']['ssim']),delta=float(ref['selected']['vs_S3_ssim'])))
  print('audited',len(details),len(ids))
 for a in methods:
  g=next(r for r in summary if r['arm']==a)
  assert int(g['n'])==4
  for k in ['ssim','psnr','mae','vs_S3_ssim','vs_S3_psnr','vs_S3_mae']:
   assert abs(float(g[k])-np.mean([float(r[k]) for r in rows if r['arm']==a]))<1e-8
 export(ROOT/'failures.csv',details)
 (ROOT/'audit.ok').write_text('verified '+str(len(rows))+' comparisons\n')
 print('PASS',len(rows),'subject-method comparisons, max discrepancy',max(diffs))
if __name__=='__main__':audit()
