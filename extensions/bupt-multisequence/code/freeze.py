"""Pre-evaluation gate. Require complete, immutable weights and all subjects."""
from residual import *
ALL=ARMS+('R9',)
PRED=Path('results/predictions')
RES=Path('results')
TAB=RES/'tables'
FREEZE=Path('provenance/frozen_80.json')
METHODS=('input','zero',*ARMS,'Dflip','mix4','mix8','R9','R9flip','H2','H4')
def check_equiv():
    for table,current in [('geometry','bupt-r2/geometry/bupt.csv'),('geometry_initial','prep/geometry/bupt.csv')]:
        group=group_csv(TEAM/('raw/'+table+'.csv'));new=group_csv(current)
        k=['layers','input_xy_mm','through_mm','dice','mi_inside','mi_minus_best_4mm','mi_minus_mirror']
        def matrix(rows):return sorted([tuple(float(r[h]) for h in k) for r in rows])
        assert len(new)==10 and np.allclose(matrix(group),matrix(new),atol=1e-6,rtol=0)
    assert min(float(r['mi_minus_best_4mm']) for r in new if r['precheck']=='ok')>-.05
    for r in group_csv('bupt-r2/geometry/bupt.csv'):
        assert r['precheck']=='ok' and min(float(r[q]) for q in ('mi_minus_mirror','mi_minus_best_4mm'))>0
def freeze():
    assert not FREEZE.exists() and not PRED.exists()
    locked=js(LOCK);rlock=js(RLOCK)
    check_equiv()
    assert all(sha(REPO/k)==v for k,v in locked['files'].items())
    assert all(sha(k)==v for k,v in locked['data'].items())
    assert sha(RSRC)==rlock['source'] and sha(EXT/'code/residual.py')==rlock['code']
    assert sha(EXT/'supplement.md')==rlock['protocol'] and sha(LOCK)==rlock['main_lock']
    rows=[];history=[];shots=[]
    for sid in IDS:
        pairs=[]
        for arm in ALL:
            dst=OUT/arm/sid;info=js(dst/'done.json');h=js(dst/'history.json')
            assert info['holdout']==sid and info['arm']==arm
            assert info['lock']==sha(RLOCK if arm=='R9' else LOCK)
            assert info['source_sha256']==(rlock if arm=='R9' else locked)['source']
            assert info['seed']==42 and info['epochs']==40 and info['lr']==1e-4 and info['steps']==34
            assert info['anchor_train']==info['train'][0] and info['anchor_slice']==8
            validate_split(info['train'],sid)
            pairs.append((tuple(info['train']),info['foreground'],str(info['gpu'])))
            assert info['sha256']==sha(dst/'final.pth') and info['history_sha256']==sha(dst/'history.json')
            assert info['snapshot_sha256']==sha(dst/'train_snapshots.npz')
            assert [r['epoch'] for r in h]==list(range(1,41)) and all(np.isfinite(list(r.values())).all() for r in h)
            with np.load(dst/'train_snapshots.npz') as snaps:
                assert snaps.files==['e00','e01','e05','e10','e20','e30','e40']
                assert all(snaps[k].shape==(256,256) and np.isfinite(snaps[k]).all() for k in snaps.files)
                shots.append(dict(subject=sid,method=arm,anchor=info['anchor_train'],first=snaps['e00']))
            history.extend([dict(subject=sid,method=arm,**r) for r in h])
            rows.append(dict(subject=sid,method=arm,train=','.join(info['train']),weight=str(dst/'final.pth'),
                **{k:info[k] for k in ['seed','lr','batch','epochs','parameters','foreground','anchor_train','gpu','seconds',
                'peak_mib','started_utc','completed_utc','sha256','lock','history_sha256','snapshot_sha256','source_sha256']}))
        assert len(set(pairs))==1
        assert max(np.abs(s['first']-shots[-8]['first']).mean() for s in shots[-7:-1])<.001
    assert len(rows)==80 and len(set(r['sha256'] for r in rows))==80
    putcsv(TAB/'folds.csv',rows);putcsv(TAB/'history.csv',history)
    src=[]
    for m in ('W','M','R3'):
        base=SRC.parents[1]/m
        for rec in js(base/'history.json'):
            src.append(dict(method=m,**{k:rec.get(k,'') for k in ['epoch','loss','ssim','psnr','mae','lr','seconds','scale']}))
    putcsv(TAB/'source_epochs.csv',src)
    freeze_code=['freeze','infer','score','summarize']
    hcodes={f:sha(EXT/f'code/{f}.py') for f in freeze_code}
    store(FREEZE,dict(utc=stamp(),n_main=70,n_supplement=10,n_snapshots=len(shots)*7,methods=METHODS,
        run_lock=sha(LOCK),residual_lock=sha(RLOCK),eval_code=hcodes,manifest=sha(TAB/'folds.csv'),
        history_sha256=sha(TAB/'history.csv'),reference_qc='both tables matched, sorted without linking pseudonyms'))
    print(js(FREEZE)['utc'],'weights:',len(rows),'epochs:',len(history),'training snapshots:',len(shots)*7)
def checked(name):
    lock=js(FREEZE)
    assert lock['manifest']==sha(TAB/'folds.csv') and lock['run_lock']==sha(LOCK) and lock['residual_lock']==sha(RLOCK)
    assert lock['eval_code'][name]==sha(EXT/f'code/{name}.py')
    return lock
if __name__=='__main__':freeze()
