"""Generate validation diagnostics for the already selected model without accessing the test split."""
import csv,json,sys,subprocess
from pathlib import Path as P
import numpy as np
from select_val import folder,ROOT
from trial import t,atomic,subject_metrics
def main():
 sel=json.loads((ROOT/'all/selection.json').read_text())
 target=ROOT/'chosen';target.mkdir(exist_ok=True)
 rows=list(csv.DictReader((ROOT/'all/subject.csv').open()))
 ids=t.get_split()['val'];delta=[]
 for sid in ids:
  result=next(r for r in rows if r['subject']==sid and r['arm']==sel['choice'])
  pred=sum(w*np.load(folder(a)/(sid+'.npy')) for a,w in sel['weights'].items())
  with np.load(t.CACHE/'T1'/(sid+'.npz')) as z:q=subject_metrics(pred,z['y'],z['mask'])
  delta.extend(abs(v-float(result[k])) for k,v in q.items())
  np.save(target/(sid+'.npy'),pred)
 assert max(delta)<5e-5
 print('validated blend, max discrepancy',max(delta))
 atomic(target/'done.json',dict(weights=sel['weights'],split='val'))
 subprocess.run([sys.executable,'individual.py','selected='+str(target)],check=True)
if __name__=='__main__':main()
