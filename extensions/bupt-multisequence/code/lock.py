"""Verify the fixed input files, sampling, transform and initial weights before BUPT LOO."""
from design import *
import datetime,platform
def check():
    assert (SRC.parent/'done.json').is_file() and not LOCK.exists()
    assert t.AMP
    codes=[EXT/'protocol.md',EXT/'data/bupt_40.csv',*[(EXT/'code'/f) for f in
            ('design.py','train_loo.py','lock.py','align.sh','prepare_team.py','align_aux.py','init_kcl.py')]]
    codes+=sorted((TEAM/'code').glob('*.py'))+sorted((REPO/'src/kcl_mri').rglob('*.py'))
    data=[Path('split.json'),SRC,SRC.parent/'done.json',Path('aux/registration.csv'),Path('bupt-r2/geometry/bupt.csv')]
    for sid in IDS:
        f=Path('aux')/(sid+'.npz');g=Path('bupt-r2/cache/T1')/f.name
        data.extend((f,g))
        with np.load(f) as a,np.load(g) as b:
            assert np.array_equal(a['MSSE'],b['x']) and np.array_equal(a['z'],b['z'])
            assert np.array_equal(a['z'],np.arange(15))
            for s in NAMES:
                v=a[s];assert v.shape==(15,256,256) and np.isfinite(v).all()
                assert v.min()>=-1e-5 and v.max()<=1.00001 and v.std((1,2)).min()>.01
        validate_split([s for s in IDS if s!=sid],sid)
    rows=group_csv('aux/registration.csv')
    assert len(rows)==20 and min(float(r['min_edge_coverage']) for r in rows)>=.5
    v=np.array([1,2,4,5],dtype='f')[:,None,None]
    assert context(v,v.ravel(),True).squeeze().tolist()==[[1,1,2],[1,2,2],[4,4,5],[4,5,5]]
    # Compare arithmetic in full float32 since TF32 convolution kernels differ for 1 and 9 input channels.
    torch.backends.cudnn.allow_tf32=False
    model=t.load(SRC);s=t.get_split()['val'][0]
    with np.load(Path('prep/cache/T1')/(s+'.npz')) as v:
        x=v['x'][:4,None].copy()
    rng=np.random.default_rng(42);eq={}
    for arm in ARMS:
        z=rng.random((4,9,256,256),dtype='f');z[:,1]=x[:,0]
        net=network(arm,model,init=True)
        p=predict(net,x if arm=='M' else z)
        if arm=='M':base=p
        eq[arm]=dict(max_initial_abs=float(abs(p-base).max()),parameters=sum(k.numel() for k in net.parameters()))
        assert eq[arm]['max_initial_abs']<1e-4,eq
        del net
    rec=dict(locked_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        parent=Path('provenance/commit.txt').read_text().strip(),source=sha(SRC),protocol=sha(EXT/'protocol.md'),
        subjects=IDS,arms=ARMS,initialization=eq,init_check='KCL validation, first four slices, randomized extra channels, FP32 no TF32',
        environment=dict(python=platform.python_version(),numpy=np.__version__,torch=str(torch.__version__),cuda=torch.version.cuda,
            cudnn=torch.backends.cudnn.version(),gpu=torch.cuda.get_device_name()),
        files={str(f.relative_to(REPO)):sha(f) for f in codes},data={str(f):sha(f) for f in data})
    store(LOCK,rec)
    print(rec['environment'],rec['initialization'],rec['source'],sha(LOCK),flush=True)
if __name__=='__main__':check()
