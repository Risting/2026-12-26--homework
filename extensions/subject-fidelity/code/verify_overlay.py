"""Automated visual overlay checks on the evaluation machine, independent of the MI optimisation."""
import csv
from pathlib import Path as P
import numpy as np
from scipy.ndimage import gaussian_gradient_magnitude,binary_erosion
from PIL import Image
root=P('bupt-r2/geometry')
out=[]
for q in csv.DictReader((root/'bupt.csv').open()):
 sid=q['subject']
 a=np.array(Image.open(root/(sid+'.png')))
 assert a.shape==(288,1280,3) and q['precheck']=='ok'
 assert float(q['mi_minus_best_4mm'])>0 and float(q['mi_minus_mirror'])>0
 vals=[]
 for n in range(5):
  tile=a[26:282,256*n:256*n+256,:]
  x=tile[:,:,0].astype('f');y=tile[:,:,1].astype('f')
  assert np.array_equal(tile[:,:,1],tile[:,:,2]) and min(x.std(),y.std())>5
  xx,yy=[gaussian_gradient_magnitude(im,1.7) for im in [x,y]]
  m=binary_erosion((x>1)&(y>1),iterations=9)
  assert m.sum()>1000
  c=lambda im:np.corrcoef(xx[m],im[m])[0,1]
  vals.append((c(yy),np.mean([c(np.roll(yy,v,d)) for v in [-5,5] for d in [0,1]])))
 v=np.array(vals)
 row=[sid,*np.round(v[:,0]-v[:,1],4),round(float((v[:,0]-v[:,1]).mean()),4)]
 out.append(row);print(row)
assert len(out)==10
with (root/'edges.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['subject','ax25','ax50','ax75','cor','sag','mean_delta']);w.writerows(out)
