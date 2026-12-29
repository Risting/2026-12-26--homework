"""Locked scoring with the group's independent FP64 code, plus a separate full-map implementation."""
from freeze import *
from check_loo import measure
from individual import anatomy,gradients
from scipy.ndimage import minimum_filter
from skimage.metrics import structural_similarity
from concurrent.futures import ProcessPoolExecutor
def supports(y,m):
    valid=minimum_filter(m.astype('u1'),(1,11,11),mode='constant')>0
    safe=minimum_filter(m.astype('u1'),(1,7,7),mode='constant')>0
    gy=gradients(y)
    threshold=np.quantile(gy[safe],.8)
    edge=safe&(gy>=threshold)
    return valid,safe,edge,gy,float(threshold)
def verify_person(sid,method,x,y,m,z,v,safe,edge,gy):
    group=measure(x,y,m)
    extra=anatomy(x,y,m,z)
    err=x-y;a=np.abs(err);gp=gradients(x);intmask=safe&~edge
    scores=[];maps=[]
    for i in range(len(z)):
        _,ss=structural_similarity(x[i],y[i],data_range=1.,win_size=11,gaussian_weights=True,sigma=1.5,
                                    use_sample_covariance=False,full=True)
        vals=ss[v[i]]
        assert len(vals)>0
        maps.append(vals)
        errm=err[i][m[i]];ne=int(edge[i].sum());ni=int(intmask[i].sum())
        scores.append(dict(subject=sid,method=method,slice=int(z[i])+1,n_mask=int(len(errm)),n_ssim=int(len(vals)),
            ssim=vals.mean(),psnr=-10*np.log10(np.mean(errm**2)),mae=np.abs(errm).mean(),
            edge_mae=a[i][edge[i]].mean(),interior_mae=a[i][intmask[i]].mean(),n_edge=ne,n_interior=ni,
            grad_mae=np.abs(gp[i]-gy[i])[safe[i]].mean(),bias=errm.mean(),mse=np.mean(errm**2)))
    # Average only valid complete windows. Pixel-weight within person, person-weight across the sample.
    count=np.array([r['n_mask'] for r in scores])
    manual=dict(ssim=np.concatenate(maps).mean(),mae=np.average([r['mae'] for r in scores],weights=count),
        psnr=-10*np.log10(np.average([r['mse'] for r in scores],weights=count)),
        edge_mae=np.average([r['edge_mae'] for r in scores],weights=[r['n_edge'] for r in scores]),
        interior_mae=np.average([r['interior_mae'] for r in scores],weights=[r['n_interior'] for r in scores]),
        grad_mae=np.average([r['grad_mae'] for r in scores],weights=[r['n_interior']+r['n_edge'] for r in scores]))
    pairs=[]
    for i in np.nonzero(np.diff(z)==1)[0]:
        q=safe[i]&safe[i+1];true=(y[i+1]-y[i])[q];pred=(x[i+1]-x[i])[q]
        pairs.append(dict(subject=sid,method=method,start=int(z[i])+1,end=int(z[i+1])+1,n_pair=int(q.sum()),
            adj_diff_mae=np.abs(pred-true).mean(),reference=np.abs(true).mean(),prediction=np.abs(pred).mean(),
            adj_ratio=np.abs(pred).mean()/np.abs(true).mean()))
    assert len(pairs)==14
    def combine(k):return np.average([r[k] for r in pairs],weights=[r['n_pair'] for r in pairs])
    manual['adj_diff_mae']=combine('adj_diff_mae')
    manual['adj_ratio']=combine('prediction')/combine('reference')
    official={**group,**extra}
    diffs={k:float(abs(v-manual[k])) for k,v in official.items()}
    assert max(diffs.values())<1e-8,(sid,method,diffs)
    full=dict(subject=sid,method=method,**official,adj_dev=abs(1-extra['adj_ratio']),bias=err[m].mean(),
           n_mask=int(m.sum()),n_ssim=int(v.sum()),n_edge=int(edge.sum()),n_pair=sum(q['n_pair'] for q in pairs))
    return full,scores,pairs,dict(subject=sid,method=method,**diffs)
def one(sid):
    y,m,z=label(sid);y=y.astype(float)
    v,safe,edge,gy,threshold=supports(y,m)
    dest=RES/'maps'/sid;dest.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(dest/'supports.npz',mask=m,ssim=v,safe=safe,edge=edge,gy=gy.astype('f4'),threshold=threshold)
    subject=[];slices=[];adj=[];verify=[]
    rec=js(PRED/sid/'done.json')
    for method in METHODS:
        f=PRED/sid/(method+'.npy');assert sha(f)==rec['files'][f.name]
        x=np.load(f,allow_pickle=False).astype(float)
        full,scores,pairs,qa=verify_person(sid,method,x,y,m,z,v,safe,edge,gy)
        subject.append(full);slices+=scores;adj+=pairs;verify.append(qa)
        np.save(dest/(method+'_signed.npy'),np.where(m,x-y,0).astype('f4'))
        np.save(dest/(method+'_abs.npy'),np.where(m,abs(x-y),0).astype('f4'))
    print('Complete',sid,'methods',len(subject),'slices',len(slices),flush=True)
    return subject,slices,adj,verify
def main():
    checked('score')
    info=js(RES/'inferred.json')
    assert info['manifest']==sha(TAB/'prediction_hashes.csv') and info['freeze']==sha(FREEZE)
    assert all(sha(k)==v for k,v in js(LOCK)['data'].items())
    assert not (RES/'scored.json').exists()
    rows=[[],[],[],[]]
    with ProcessPoolExecutor(5) as pool:
        for block in pool.map(one,IDS):
            for out,arr in zip(rows,block):out+=arr
    tables={}
    for values,n,f in zip(rows,[1,15,14,1],['person','slice','adjacent','crosscheck']):
        assert len(values)==n*len(METHODS)*len(IDS)
        path=TAB/(f+'.csv')
        putcsv(path,values);tables[f]=sha(path)
    worst={k:max(q[k] for q in rows[3]) for k in list(rows[3][0])[2:]}
    store(RES/'scored.json',dict(utc=stamp(),freeze=sha(FREEZE),worst=worst,tables=tables))
    print('Worst discrepancy',worst,flush=True)
if __name__=='__main__':main()
