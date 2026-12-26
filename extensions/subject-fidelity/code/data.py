"""Obtain only the specified public pairs, or use an existing local dataset tree."""
from pathlib import Path as P
import argparse,csv,json
from sources import pairs,fetch

def init():
 for d in ('logs','runs','prep','bupt-r2'):P(d).mkdir(exist_ok=True)
 original=json.loads(P('../../../splits/kcl_v1.json').read_text(encoding='utf-8-sig'))
 assert [len(original[s]) for s in ('train','val','test')]==[16,3,4]
 assert len(set(sum(original.values(),[])))==23
 p=P('split.json')
 if p.exists():assert json.loads(p.read_text())==original
 else:p.write_text(json.dumps(original,indent=2))
def download():
 for data,n in [('kcl',46),('bupt',20)]:
  files=[(url,path) for url,path in pairs(data) if path.endswith('.nii.gz')]
  assert len(set(path for url,path in files))==n
  for row in files:fetch(row)
def link():
 # Preserve the original first pass. Only three public case numbers use the revised rigid fit.
 for folder,ext in [('cache/T1','.npz'),('qc/T1','.json'),('status','.json')]:
  (P('bupt-r2')/folder).mkdir(parents=True,exist_ok=True)
  for k in range(1,11):
   filename='BUPT%03d'%k+ext;target=P('bupt-r2')/folder/filename
   if k not in (2,5,6):
    src=(P('prep')/folder/filename).resolve()
    if not target.exists():target.symlink_to(src)
    assert target.resolve()==src
   assert target.exists(),target
def qc():
 for c,n in [('prep',23),('bupt-r2',10)]:
  paths=list((P(c)/'status').glob(('sub-*' if c=='prep' else 'BUPT*')+'.json'))
  assert len(paths)==n and all(json.loads(p.read_text())['status']=='ok' for p in paths)
 for filename in ['bupt.csv','edges.csv']:
  rows=list(csv.DictReader(open('bupt-r2/geometry/'+filename)))
  assert len(rows)==10
  for r in rows:
   if filename=='bupt.csv':
    assert r['precheck']=='ok' and float(r['mi_minus_best_4mm'])>0 and float(r['mi_minus_mirror'])>0
   else:assert float(r['mean_delta'])>0
 print('Pair and geometry checks passed')
if __name__=='__main__':
 ap=argparse.ArgumentParser()
 ap.add_argument('command',choices=['init','fetch','link','qc'])
 args=ap.parse_args()
 init()
 if args.command=='fetch':download()
 if args.command=='link':link()
 if args.command=='qc':qc()
