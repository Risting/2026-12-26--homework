"""Keep the lab's BUPT MSSE and MPRAGE pairing, grids and MI transformations."""
import json,hashlib,csv,sys,shutil,os
from pathlib import Path as P
from concurrent.futures import ProcessPoolExecutor
import nibabel as nib
import numpy as np
from kcl_mri.data.prepare import process
from sources import pairs,verify
EXT=P(__file__).resolve().parents[1]
def stage(origin):
    rows=list(csv.DictReader((EXT/'data/bupt_40.csv').open()))
    assert len(rows)==40
    for r in rows:
        sid='BUPT'+r['subject'];k=r['sequence']
        src=origin/(r['subject']+'_'+k+'.nii.gz')
        dst=P('BUPT')/r['key'];dst.parent.mkdir(exist_ok=True,parents=True)
        if not dst.exists():shutil.copyfile(src,dst)
        assert hashlib.sha256(dst.read_bytes()).hexdigest()==r['sha256']
        if k in ['GE','MSSE']:
            ses='GE' if k=='GE' else 'HFC'
            link=P('input')/sid/('ses-'+ses)/'anat'/(sid+'_'+ses+'_T1w.nii.gz')
        else:link=P('aux_raw')/sid/(k+'.nii.gz')
        link.parent.mkdir(parents=True,exist_ok=True)
        if not link.exists():link.symlink_to(dst.resolve())
        assert link.resolve()==dst.resolve()
    for row in pairs('bupt'):verify(row,P(row[1]))
    for p in ['prep/status','prep/qc/T1','prep/cache/T1']:P(p).mkdir(parents=True,exist_ok=True)
    print('40 files audited, 20 shared BUPT files verified against group manifest')
def one(k):
    sid=f'BUPT{k:03d}'
    im=nib.as_closest_canonical(nib.load(next((P('input')/sid/'ses-HFC/anat').glob('*.nii.gz'))))
    rec=process((P('input')/sid,'T1',P('prep'),False))
    rec['spacing']=np.round(im.header.get_zooms(),3).tolist()
    with np.load('prep/cache/T1/'+sid+'.npz') as z:
        assert z['x'].shape==z['y'].shape==z['mask'].shape==(rec['slices'],256,256)
        assert np.isfinite(z['x']).all() and np.isfinite(z['y']).all() and z['mask'].sum()>1000
    (P('prep/status')/(sid+'.json')).write_text(json.dumps(rec,indent=2))
    return rec
if __name__=='__main__':
    stage(P(sys.argv[1]))
    with ProcessPoolExecutor(5) as pool:
        for r in pool.map(one,range(1,11)):print(r,flush=True)
