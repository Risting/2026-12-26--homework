"""Recover group 1 using verified paired input arrays and the team's fixed split."""
from pathlib import Path
import hashlib,sys,shutil,json,csv
import numpy as np
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
repo=Path(__file__).resolve().parents[3]
base=Path(sys.argv[1]).resolve()
splitf=repo/'splits/kcl_v1.json'
split=json.loads(splitf.read_text(encoding='utf-8-sig'))
assert [len(split[k]) for k in ('train','val','test')]==[16,3,4]
assert len(set(sum(split.values(),[])))==23
Path('split.json').write_bytes(splitf.read_bytes())
expected=json.loads((repo/'artifacts/epoch100/D/config.json').read_text())['config']['cache_sha256']
orig={r['subject']:r for r in csv.DictReader((repo/'artifacts/qc/T1/summary.csv').open(encoding='utf-8-sig'))}
p=Path('prep');(p/'cache/T1').mkdir(parents=True,exist_ok=True);(p/'status').mkdir(exist_ok=True)
checks=[]
for group,sids in split.items():
    count=0
    for sid in sids:
        f=base/'cache/T1'/f'{sid}.npz'
        qc=json.loads((base/'qc/T1'/f'{sid}.json').read_text())
        data=qc['summary'];sha=digest(f)
        assert data['status']=='ok' and data['slices']==int(orig[sid]['slices'])
        if group!='test':assert sha==expected[sid],(sid,sha)
        with np.load(f) as v:
            assert v['x'].shape==v['y'].shape==v['mask'].shape==(data['slices'],256,256)
            assert (np.diff(v['z'])>0).all()
        count+=data['slices']
        dest=p/'cache/T1'/f.name
        if not dest.exists():dest.symlink_to(f)
        assert digest(dest)==sha
        (p/'status'/f'{sid}.json').write_text(json.dumps(data,indent=2))
        checks.append(dict(subject=sid,split=group,slices=data['slices'],sha256=sha,group_hash_verified=group!='test'))
    assert count==dict(train=548,val=107,test=134)[group]
    print(group,len(sids),count)
with open('provenance/kcl_cache.csv','w') as f:
    writer=csv.DictWriter(f,fieldnames=checks[0]);writer.writeheader();writer.writerows(checks)
