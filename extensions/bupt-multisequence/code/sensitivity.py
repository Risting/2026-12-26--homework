"""Descriptive registration sensitivity. Freeze before scoring. No refitting; never pick the best offset."""
from freeze import *
from concurrent.futures import ProcessPoolExecutor
from check_loo import measure
from scipy.ndimage import minimum_filter
OFFSETS=[(0,0)]+[(u,v) for s in (1,2) for u,v in ((s,0),(-s,0),(0,s),(0,-s))]
SMETH=('M','B','D','E','F','H4')
def one(s):
    y,m,z=label(s);common=minimum_filter(m.astype('u1'),size=(1,5,5),mode='constant')>0
    q=[]
    # +/-2 only; the 2-pixel buffer excludes wrapped pixels even at edges.
    for method in SMETH:
        x=np.load(PRED/s/(method+'.npy'))
        for dx,dy in OFFSETS:
            target=np.roll(y,(dy,dx),axis=(1,2))
            assert not np.any(common&(~np.roll(m,(dy,dx),axis=(1,2))))
            values=measure(x,target,common)
            q.append(dict(subject=s,method=method,mm=abs(dx)+abs(dy),dx=dx,dy=dy,n_mask=int(common.sum()),**values))
    print('Sensitivity checked',s,flush=True)
    return q
def main():
    log=js('provenance/sensitivity.json')
    assert log['utc']<js(FREEZE)['utc'] and log['file']==sha(__file__) and (RES/'summary.json').exists()
    with ProcessPoolExecutor(5) as ex:q=sum(ex.map(one,IDS),[])
    assert len(q)==540
    putcsv(TAB/'spatial_perturbations.csv',q)
    out=[]
    for k in SMETH:
        for offset in (0,1,2):
            matches=[v for v in q if v['method']==k and v['mm']==offset]
            assert len(matches)==(40 if offset else 10)
            out.append(dict(method=k,mm=offset,**{t:float(np.mean([v[t] for v in matches])) for t in ('ssim','psnr','mae')}))
    putcsv(TAB/'sensitivity.csv',out)
    print('Done',len(q),len(out))
if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='plan':
        assert not FREEZE.exists() and not PRED.exists() and not Path('provenance/sensitivity.json').exists()
        store('provenance/sensitivity.json',dict(utc=stamp(),file=sha(__file__),methods=SMETH,offsets=OFFSETS,
          purpose='secondary QC only, shift reference by one or two in-plane pixels on a common eroded support, average all four directions, no fitting'))
    else:main()
