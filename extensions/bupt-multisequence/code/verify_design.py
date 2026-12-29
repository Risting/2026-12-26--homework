"""Low-input and transform tests. Uses synthetic data to check paired augmentation against the upstream code."""
from residual import *
def main():
    assert t.AMP
    small=np.arange(7*3*7*7,dtype='f4').reshape(7,3,7,7)
    for k in range(7):
        assert small[k].shape==(3,7,7)
    rng=np.random.default_rng(20261227)
    single=rng.random((9,3,256,256),dtype='f4');single[:,2]=single[:,2]>.25
    ext=np.concatenate([single[:,:1].repeat(9,1),single[:,1:]],axis=1)
    single,ext=(torch.from_numpy(u).cuda() for u in (single,ext))
    maxd=0
    for epoch in range(1,41):
        pairs=list(zip(batches(single,epoch,'M'),batches(ext,epoch,'M')))
        assert len(pairs)==3
        for (x,y,m),(xx,yy,mm) in pairs:
            maxd=max([maxd]+[(a-b).abs().max().item() for a,b in [(x,xx),(y,yy),(m,mm)]])
    assert maxd<1.e-6
    a=0
    for s in IDS:
        with np.load('aux/'+s+'.npz') as v:
            z=v['z'];raw=[v[k] for k in NAMES]
            assert set(v.files)==set(['MSSE','z','roi_low','raw','nlm','FSE_before','FSE','FLAIR_before','FLAIR'])
        for method in ALL_CONDS:
            x=r_inputs(s) if method=='R9' else inputs(s,method)
            if method=='M':
                assert np.array_equal(x[:,0],raw[0]);a+=len(z);continue
            order=[1,0,2] if method=='R9' else [0,1,2]
            for out,ch in enumerate(order):
                for slot in range(3):
                    xx=x[:,out*3+slot]
                    if ch not in CHANNELS['D' if method=='R9' else method]:assert not xx.any()
                    else:
                        indices=np.clip(z+slot-1,0,14) if method in (*REAL,'R9') else z
                        assert np.array_equal(xx,raw[ch][indices])
                    a+=len(z)
    status=dict(checks=a,subjects=10,conditions=ALL_CONDS,geometric_augment_epochs=40,
        max_abs_vs_upstream=maxd,strict_low_only=True,scope='channel mapping, same-person neighbours, synthetic target and mask sync')
    store('provenance/augmentation_check.json',status);print(status)
ALL_CONDS=ARMS+('R9',)
if __name__=='__main__':main()
