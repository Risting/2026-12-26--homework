"""Match bilinear interpolation in the 0 and 0.5 mm offset arms."""
from compare import *
rows=[]
for sid in json.load(open('split.json'))['val']:
 with np.load('prep/cache/T1/'+sid+'.npz') as z:
  y=z['y'];m=binary_erosion(z['mask'],structure=np.ones((1,7,7)))
  for a in ['A','D']:
   p=np.load('runs/main/group-1/'+a+'/'+sid+'.npy')
   for dx,dy in [(1,0),(-1,0),(0,1),(0,-1)]:
    def move(x,d):return shift(x,(0,d*dy,d*dx),order=1,mode='constant',prefilter=False)
    for kind,dist in [('matched',.25),('opposed',-.25)]:
     r=evaluation(sid,move(p,dist),move(y,.25),m,a,kind)
     r.update(dx=dx,dy=dy);rows.append(r)
assert len(rows)==48
dest=P('runs/main/half_pixel.csv')
with dest.with_suffix('.tmp').open('w') as f:
 w=csv.DictWriter(f,fieldnames='subject analysis setting dx dy ssim psnr mae'.split());w.writeheader();w.writerows(rows)
dest.with_suffix('.tmp').replace(dest)
for k in ['A','D']:
 for s in ['matched','opposed']:
  print(k,s,np.mean([r['ssim'] for r in rows if r['analysis']==k and r['setting']==s]))
