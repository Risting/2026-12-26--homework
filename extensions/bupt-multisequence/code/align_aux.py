"""Construct low-field-only auxiliary channels on the exact group MSSE grid.

No high-field images, targets or reference masks are accessed. Physical RAS pull
maps encode six-DOF motion; prune implausible or inferior fits by low-field QC.
"""
import hashlib, json, csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation
from kcl_mri.data import prepare as prep
OUT=Path('aux')
def mi(x,y,bins=32):
    a=np.minimum((x*bins).astype('i'),bins-1);b=np.minimum((y*bins).astype('i'),bins-1)
    h=np.bincount(bins*a+b,minlength=bins*bins).reshape(bins,bins).astype(float)
    h/=h.sum();p=h.sum(1)[:,None]*h.sum(0)[None,:];nz=h>0
    return float(np.sum(h[nz]*np.log(h[nz]/p[nz])))
def dice(a,b):return float(2*np.logical_and(a,b).sum()/(a.sum()+b.sum()))
def resample(v,matrix,shape,mask=False):
    # A voxel extends half a spacing beyond its centre. The nearest-sample
    # mask rejects support beyond that extent, including outside the stack.
    a=v.astype('u1') if mask else v
    return ndi.affine_transform(a,matrix[:3,:3],matrix[:3,3],output_shape=shape,
        prefilter=False,order=0 if mask else 1,mode='grid-constant' if mask else 'nearest')
def register(x,m,af,y,n,am):
    # The recorded geometries coincide. Limit motion, especially in the coarse through-plane direction.
    assert x.shape==y.shape and np.allclose(af,am,atol=1e-3)
    center=af[:3,:3]@((np.asarray(x.shape)-1)*.5)+af[:3,3]
    ia=np.linalg.inv(am)
    def mat(p):
        phys=np.eye(4);phys[:3,:3]=Rotation.from_rotvec(np.deg2rad(p[:3])).as_matrix()
        phys[:3,3]=center-phys[:3,:3]@center+p[3:]
        return ia@phys@af
    def points(mask):
        return np.stack(np.nonzero(mask),axis=0).astype('f8')
    fit=ndi.binary_erosion(m,structure=np.ones((5,5,1)))
    fit[:,:,:1]=False;fit[:,:,-1:]=False
    coords=points(fit);rng=np.random.default_rng(261227);perm=rng.permutation(coords.shape[1])
    assert len(perm)>60000
    qc=coords[:,perm[:30000]]
    def evalp(p,src,aux,xyz):
        h=mat(p)
        a=src[tuple(xyz.astype(int))]
        b=ndi.map_coordinates(aux,h[:3,:3]@xyz+h[:3,3:4],order=1,mode='nearest',prefilter=False)
        return mi(a.clip(0,1),b.clip(0,1))
    p=np.zeros(6);tries=[p]
    bounds=[(-5,5)]*3+[(-9,9),(-9,9),(-4.5,4.5)]
    for sig,count in ((2.,16000),(.8,30000)):
        xs,ys=[ndi.gaussian_filter(q,(sig,sig,0)) for q in (x,y)]
        loc=coords[:,perm[30000:30000+count]]
        def fun(v):
            return -evalp(v,xs,ys,loc)+.0003*((v[:3]**2).sum()+.2*(v[3:]**2).sum())
        r=minimize(fun,p,method='Powell',bounds=bounds,options={'maxiter':10,'xtol':.025,'ftol':.0005})
        if fun(r.x)<fun(p):p=r.x.copy()
        tries.append(p)
    candidates=[]
    for v in tries:
        a=mat(v)
        value=evalp(v,x,y,qc)
        w=resample(n,a,x.shape,mask=True)>0
        ov=dice(m,w)
        edge_fraction=(w.sum((0,1))[[0,-1]]/n.sum((0,1))[[0,-1]].clip(1)).min()
        candidates.append((value,ov,float(edge_fraction)))
    ok=[k for k,(a,b,frac) in enumerate(candidates) if b>=candidates[0][1]-.02 and frac>=.5]
    j=max(ok,key=lambda k:candidates[k][0])
    if candidates[j][0]<candidates[0][0]+.001:j=0
    best=tries[j];transform=mat(best)
    assert abs(np.linalg.det(transform[:3,:3])-1)<1e-5
    return transform,dict(stage=j,mi_before=candidates[0][0],mi_after=candidates[j][0],
      dice_before=candidates[0][1],dice_after=candidates[j][1],min_edge_coverage=candidates[j][2],
      **dict(zip(['rx_deg','ry_deg','rz_deg','tx_mm','ty_mm','tz_mm'],best.tolist())))
def one(i):
    sid='BUPT%03d'%i
    low=next((Path('input')/sid/'ses-HFC'/'anat').glob('*_T1w.nii.gz'))
    raw,af=prep.load(low)
    x,roi,z,grid,xf,stats=prep.low_input(raw,af)
    m=prep.foreground(xf)
    def take(a):return np.ascontiguousarray(a.transpose(2,1,0)[z,::-1,:],dtype='f4')
    arrays={'MSSE':take(x),'z':z,'roi_low':take(roi).astype('u1'),'raw':take(prep.warp(raw,grid,x.shape)),
            'nlm':take(prep.warp(xf,grid,x.shape))}
    info={'key':sid,'output_to_msse':grid.tolist(),'spacing_xyz':np.linalg.norm(af[:3,:3],axis=0).tolist()}
    records=[]
    for seq in ('FSE','FLAIR'):
        v,am=prep.load(Path('aux_raw')/sid/(seq+'.nii.gz'))
        *_,yf,st=prep.low_input(v,am)
        n=prep.foreground(yf)
        h,rec=register(xf,m,af,yf,n,am)
        norm,_=prep.normalize(yf,n)
        for suffix,transform in [('_before',grid),('',h@grid)]:
            a=resample(norm,transform,x.shape)
            fg=resample(n,transform,x.shape,mask=True)>0
            a[~fg]=0
            arrays[seq+suffix]=take(a)
        info[seq]={'msse_to_aux_voxel':h.tolist(),'mean_std':st,**rec}
        records.append(dict(id=sid,sequence=seq,**rec))
    assert len(z)==15 and np.all(np.diff(z)==1)
    for seq in ('MSSE','FSE','FLAIR'):
        q=arrays[seq]
        assert q.shape==(15,256,256) and np.isfinite(q).all() and q.min()>=0 and q.max()<=1
    np.savez(OUT/(sid+'.npz'),**arrays)
    (OUT/(sid+'.json')).write_text(json.dumps(info,indent=2))
    return records
if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(5) as pool:
        rows=[]
        for pair in pool.map(one,range(1,11)):
            rows.extend(pair)
            for r in pair:print(r['id'],r['sequence'],*[round(r[k],5) for k in ['mi_before','mi_after','dice_before','dice_after','stage']],flush=True)
    with (OUT/'registration.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
