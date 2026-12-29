"""Participant-level paired contrasts. No fold or slice is treated as a replicate."""
from freeze import *
METRICS=('ssim','psnr','mae','edge_mae','interior_mae','grad_mae','adj_diff_mae','adj_ratio','adj_dev','bias')
HIGH=('ssim','psnr')
COMPS=[('D','B'),('B','A'),('C','A'),('D','C'),('D','M'),('D','A'),('A','M'),('B','M'),
       ('E','B'),('F','B'),('D','E'),('D','F'),('F','E'),('E','M'),('F','M'),('M','zero'),('M','input'),
       ('Dflip','D'),('mix4','D'),('mix8','D'),('mix8','mix4'),('R9','D'),('R9flip','R9'),('H2','D'),
       ('H4','D'),('H4','Dflip'),('H4','H2'),('H4','M'),('H4','B'),('H4','R9flip'),('H4','mix8')]
def main():
    checked('summarize')
    score=js(RES/'scored.json')
    assert score['freeze']==sha(FREEZE) and sha(TAB/'person.csv')==score['tables']['person']
    rows=group_csv(TAB/'person.csv')
    dat={(r['subject'],r['method']):r for r in rows}
    assert len(dat)==len(rows)==len(METHODS)*10
    def vector(name,key):return np.array([float(dat[sid,name][key]) for sid in IDS])
    sel=np.random.default_rng(20261227).integers(0,10,size=(10000,10))
    def descr(x):
        assert np.isfinite(x).all() and x.shape==(10,)
        lo,hi=np.quantile(x[sel].mean(1),[.025,.975])
        return dict(mean=x.mean(),sd=x.std(ddof=1),median=np.median(x),ci_low=lo,ci_high=hi,min=x.min(),max=x.max())
    summary=[];long=[]
    for method in METHODS:
        rec=dict(method=method,n=10)
        for k in METRICS:
            stats=descr(vector(method,k));rec[k]=stats['mean'];rec[k+'_sd']=stats['sd']
            long.append(dict(method=method,metric=k,**stats))
        summary.append(rec)
    putcsv(TAB/'means.csv',summary);putcsv(TAB/'method_intervals.csv',long)
    diff=[];detail=[];jack=[]
    for a,b in COMPS+[('interaction','')]:
        name=a+'-'+b if b else 'interaction'
        d={}
        for k in METRICS:
            vec=lambda m:vector(m,k)
            x=vec(a)-vec(b) if b else (vec('D')-vec('C'))-(vec('B')-vec('A'))
            d[k]=x
            sign=1 if k in HIGH else (-1 if k not in ('adj_ratio','bias') else 0)
            diff.append(dict(comparison=name,metric=k,**descr(x),improved=int((sign*x>0).sum()) if sign else '',
                tied=int((x==0).sum()),decreased=int((x<0).sum()),increased=int((x>0).sum())))
        for j,s in enumerate(IDS):
            detail.append(dict(subject=s,comparison=name,**{k:float(x[j]) for k,x in d.items()}))
            jack.append(dict(excluded=s,comparison=name,**{k:np.delete(x,j).mean() for k,x in d.items()}))
    putcsv(TAB/'contrasts.csv',diff);putcsv(TAB/'subject_deltas.csv',detail);putcsv(TAB/'leave_one_result_out.csv',jack)
    delta=vector('D','ssim')-vector('B','ssim')
    median=float(np.median(delta))
    mi,hi=int(delta.argmin()),int(delta.argmax())
    mid=min(range(len(IDS)),key=lambda i:(round(abs(delta[i]-median),12),i))
    assert len({mi,mid,hi})==3
    picks=[dict(type=k,subject=IDS[i],slice=8,d_ssim=delta[i],median=median) for k,i in [('min',mi),('median',mid),('max',hi)]]
    putcsv(TAB/'cases.csv',picks)
    # Fixed spatial strata are descriptive only. Each person has the same weight.
    rr=group_csv(TAB/'slice.csv')
    group={(r['subject'],r['method'],int(r['slice'])):r for r in rr}
    rows=[]
    for method in METHODS:
        for title,indices in [('1-5',range(1,6)),('6-10',range(6,11)),('11-15',range(11,16)),('ends',[1,15]),('middle13',range(2,15))]:
            for sid in IDS:
                ss=[group[sid,method,i] for i in indices]
                def wavg(key,w):return np.average([float(r[key]) for r in ss],weights=[float(r[w]) for r in ss])
                rows.append(dict(subject=sid,method=method,band=title,ssim=wavg('ssim','n_ssim'),mae=wavg('mae','n_mask'),
                    psnr=-10*np.log10(wavg('mse','n_mask')),edge_mae=wavg('edge_mae','n_edge')))
    putcsv(TAB/'strata.csv',rows)
    store(RES/'summary.json',dict(utc=stamp(),seed=20261227,B=10000,n=10,main='D-B',cases=picks))
    for q in summary:print(q['method'],*[f"{q[k]:.6f}" for k in ['ssim','psnr','mae','edge_mae','adj_diff_mae','adj_ratio']])
    print('Primary',next(r for r in diff if r['comparison']=='D-B' and r['metric']=='ssim'))
    print(picks)
if __name__=='__main__':main()
