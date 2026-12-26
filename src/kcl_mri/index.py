"""Check paired files, protect the fixed split and preserve raw field labels."""
import json
from pathlib import Path
import numpy as np

def main():
    root=Path('../KCL')
    subs=sorted(p.name for p in root.glob('sub-*') if p.is_dir())
    assert len(subs)==23, len(subs)
    manifest=[]
    for sid in subs:
        for ses in ['HFC','GE']:
            for seq in ['T1','T2']:
                folder=root/sid/('ses-'+ses)/'anat'
                [image]=folder.glob('*_'+seq+'w.nii.gz')
                meta=json.loads(image.with_suffix('').with_suffix('.json').read_text())
                manifest.append(dict(subject=sid,session=ses,seq=seq,file=image.as_posix(),
                     field_raw=meta['MagneticFieldStrength'],field_T=.064 if ses=='HFC' else 3,
                     source='https://github.com/OpenNeuroDatasets/ds006557'))
    ids=np.random.default_rng(42).permutation(subs).tolist()
    split=dict(train=ids[:16],val=ids[16:19],test=ids[19:])
    path=Path('splits/kcl_v1.json')
    path.parent.mkdir(exist_ok=True)
    if path.exists():
        if json.loads(path.read_text())!=split: raise RuntimeError('Split mismatch')
    else:
        path.write_text(json.dumps(split,indent=2)+'\n')
    out=Path('artifacts/manifests')
    out.mkdir(exist_ok=True,parents=True)
    (out/'scans.json').write_text(json.dumps(manifest,indent=2))
    print(split)

if __name__=='__main__': main()
