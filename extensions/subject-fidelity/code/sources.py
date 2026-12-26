"""Download and verify the exact public inputs without distributing images."""
from pathlib import Path
import hashlib,csv,subprocess,os,sys,tempfile
ROOT=Path(__file__).resolve().parent
def catalog():
 with (ROOT.parent/'data/files.csv').open() as stream:
  for r in csv.DictReader(stream):
   ds=r['dataset'];url=r['url']
   key={'KCL':'/ds006557/','BUPT':'/5d17c8112d08837dd93f9c81df8ad1826e5024e6/','Leiden':'/zenodo_20281403/'}[ds]
   rel=url.split(key,1)[1]
   if '..' in Path(rel).parts or rel.startswith('/') or not rel.endswith('.nii.gz'):raise ValueError(rel)
   yield ds,url,ds+'/'+rel,int(r['bytes']),r['sha256']
FILES={(u,p):(size,sha) for ds,u,p,size,sha in catalog()}
def pairs(ds):
 for u,p in FILES:
  if p.split('/')[0].lower()==ds.lower():yield u,p
def verify(row,p):
 size,sha=FILES[row]
 if p.stat().st_size!=size:raise ValueError('Wrong size: '+str(p))
 h=hashlib.sha256()
 with p.open('rb') as f:
  for chunk in iter(lambda:f.read(1024**2),b''):h.update(chunk)
 if h.hexdigest()!=sha:raise ValueError('SHA-256 mismatch: '+str(p))
def fetch(row):
 url,local=row;p=Path(local);p.parent.mkdir(exist_ok=True,parents=True)
 if p.exists():return verify(row,p)
 mirror=os.getenv('MRI_HF_MIRROR','').rstrip('/')
 urls=[url]
 if mirror and url.startswith('https://huggingface.co/'):
  if not mirror.startswith('https://'):raise ValueError('Use an HTTPS mirror')
  urls.insert(0,mirror+url[len('https://huggingface.co'):])
 for u in urls:
  try:
   with tempfile.NamedTemporaryFile(dir=p.parent,delete=False) as f:tmp=Path(f.name)
   try:
    subprocess.run(['curl','--proto','=https','--proto-redir','=https','-fsSL','--retry','3','--connect-timeout','20','--max-time','600',u,'-o',str(tmp)],check=True)
    verify(row,tmp);tmp.replace(p);return
   finally:tmp.unlink(missing_ok=True)
  except (ValueError,subprocess.CalledProcessError):
   if u==url:raise
if __name__=='__main__':
 import argparse
 a=argparse.ArgumentParser();a.add_argument('mode',choices=['fetch','verify'])
 a.add_argument('dataset',choices=['KCL','BUPT','Leiden','all'],default='all',nargs='?')
 args=a.parse_args()
 for ds,n in [('KCL',46),('BUPT',20),('Leiden',22)]:
  if args.dataset not in ['all',ds]:continue
  items=list(pairs(ds))
  if len(items)!=n:raise ValueError(ds)
  for row in items:
   if args.mode=='fetch':fetch(row)
   else:verify(row,Path(row[1]))
  print(ds,n,'SHA-256 verified')
