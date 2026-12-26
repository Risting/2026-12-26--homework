"""Registration diagnostics only, independent of model scores. Run after preprocessing."""
import json,csv,sys
from pathlib import Path
import numpy as np,nibabel as nib
from PIL import Image,ImageDraw
from scipy.ndimage import binary_erosion,gaussian_filter
def mi(x,y,m):
 a=np.minimum((x[m]*32).astype('i'),31)
 b=np.minimum((y[m]*32).astype('i'),31)
 h=np.bincount(32*a+b,minlength=1024).reshape(32,32).astype(float)
 h/=h.sum(); ij=h.sum(1)[:,None]*h.sum(0)[None,:];p=h>0
 return float((h[p]*np.log(h[p]/ij[p])).sum())
def make(sid,dest):
 cfg=json.loads(Path('bupt-r2/qc/T1/'+sid+'.json').read_text())
 files=[next((Path('input')/sid/('ses-'+s)/'anat').glob('*nii.gz')).resolve() for s in ('HFC','GE')]
 ims=[nib.as_closest_canonical(nib.load(p)) for p in files]
 for im in ims: assert nib.aff2axcodes(im.affine)==('R','A','S')
 if sid.startswith('BUPT'):
  assert files[0].parts[-3]==files[1].parts[-3]==sid[-3:] and 'MSSE' in str(files[0]) and 'mpr' in str(files[1]).lower() and '_ND' not in str(files[1])
 a,b=[np.asarray(cfg[k]) for k in ['low_affine','high_affine']]
 assert np.allclose(a,ims[0].affine) and np.allclose(b,ims[1].affine)
 lo=a@np.asarray(cfg['output_xyz_to_low_voxel'])
 hi=b@np.asarray(cfg['output_xyz_to_high_voxel'])
 transform=np.asarray(cfg['low_to_high_RAS_mm'])
 assert np.allclose(hi,transform@lo,atol=1e-5)
 assert np.isclose(np.linalg.det(transform[:3,:3]),1.,atol=.0001)
 sx,sy,sz=np.linalg.norm(lo[:3,:3],axis=0)
 assert abs(sx-1)<1e-4 and abs(sy-1)<1e-4
 with np.load('bupt-r2/cache/T1/'+sid+'.npz') as f:x,y,m,z=[f[k] for k in ('x','y','mask','z')]
 assert list(z)==cfg['slice_indices'] and (np.diff(z)>0).all()
 # Compare the aligned pair with fixed perturbations on the exact same interior support.
 m=binary_erosion(m,structure=np.ones((1,17,17))) & (y>0)
 m[:2]=False;m[-2:]=False
 yy=gaussian_filter(y,(0,1,1))
 shifted=[np.roll(yy,v,axis=d) for d in (1,2) for v in (-4,4)]
 mirror=yy[:,:,::-1]
 common=m & (mirror>0)
 for q in shifted:common&=q>0
 assert common.sum()>1000
 base=mi(x,yy,common);flip=mi(x,mirror,common)
 shift=max(mi(x,q,common) for q in shifted)
 r=dict(subject=sid,precheck=cfg['summary']['status'],layers=len(z),input_xy_mm=round(float(ims[0].header.get_zooms()[0]),4),through_mm=round(float(sz),2),dice=cfg['summary']['foreground_dice'],mi_inside=round(base,5),mi_minus_best_4mm=round(base-shift,5),mi_minus_mirror=round(base-flip,5))
 rgb=(np.stack([x,y,y],axis=-1).clip(0,1)*255).astype('uint8')
 # Preserve acquisition gaps on coronal and sagittal panels.
 vol=np.zeros((ims[0].shape[2],256,256,3),dtype='uint8');vol[z]=rgb
 out=Image.new('RGB',(5*256,288));draw=ImageDraw.Draw(out)
 for j,k in enumerate([round((len(z)-1)*v) for v in (.25,.5,.75)]):
  out.paste(Image.fromarray(rgb[k]),(j*256,26));draw.text((j*256+7,5),sid+'  axial '+str(z[k]),fill='white')
 for j,(img,title) in enumerate([(vol[::-1,128],'coronal'),(vol[::-1,:,128],'sagittal')],3):
  h=round(sz*len(vol));tile=Image.fromarray(img).resize((256,h))
  out.paste(tile,(j*256,26+(256-h)//2));draw.text((j*256+7,5),title+'  %.2f mm spacing'%sz,fill='white')
 out.save(dest/(sid+'.png'));return r
if __name__=='__main__':
 check='--check' in sys.argv
 ids=[json.load(open('split.json'))['train'][1]] if check else sorted(p.stem for p in Path('bupt-r2/status').glob('BUPT*.json'))
 if not check:assert len(ids)==10
 dest=Path('bupt-r2/geometry');dest.mkdir(exist_ok=True)
 rows=[make(s,dest) for s in ids]
 with (dest/('sanity.csv' if check else 'bupt.csv')).open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 for r in rows:print(r)
