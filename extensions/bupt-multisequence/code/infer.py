"""Run after freeze.py. The only image tensors read by inference come from aux/."""
from freeze import *
def average(*arr):
    return np.mean(np.stack(arr),axis=0,dtype=np.float64).astype('f4')
def one(sid,source,cards,device='cuda'):
    start=stamp()
    root=PRED/sid;root.mkdir(exist_ok=True,parents=True)
    p={'input':inputs(sid,'M')[:,0]}
    p['zero']=predict(source,p['input'][:,None],device=device)
    mirror={}
    for arm in ALL:
        rec=cards[sid,arm];model_file=Path(rec['weight'])
        assert rec['sha256']==sha(model_file)
        state=t.load(model_file);validate_split(state['train'],sid)
        assert state['epochs']==40 and state['holdout']==sid and state['arm']==arm and state['lock']==rec['lock']
        if arm=='R9':
            net=r_net(state['model'],device=device);x=r_inputs(sid)
        else:
            net=network(arm,state['model'],device=device);x=inputs(sid,arm)
        p[arm]=predict(net,x,device=device)
        if arm in (*REAL,'R9'):
            mirror[arm]=predict(net,x,lr=True,device=device)
            np.save(root/(arm+'_mirrored.npy'),mirror[arm])
        del net,state,x
    p['Dflip']=average(p['D'],mirror['D'])
    p['mix4']=average(*[p[k] for k in REAL])
    p['mix8']=average(*[q[k] for k in REAL for q in (p,mirror)])
    p['R9flip']=average(p['R9'],mirror['R9'])
    p['H2']=average(p['D'],p['R9'])
    p['H4']=average(p['D'],mirror['D'],p['R9'],mirror['R9'])
    assert sorted(p)==sorted(METHODS)
    for k in METHODS:
        a=p[k];assert a.shape==(15,256,256) and np.isfinite(a).all() and a.dtype==np.float32 and a.std()>.001
        np.save(root/(k+'.npy'),a)
    store(root/'done.json',dict(sid=sid,freeze=sha(FREEZE),start=start,finished=stamp(),methods=METHODS,
        files={f.name:sha(f) for f in sorted(root.glob('*.npy'))},tf32=torch.backends.cudnn.allow_tf32,device=device))
    print(sid,stamp(),len(p),'methods')
def main(worker):
    assert worker in (0,1);checked('infer')
    assert not (RES/'inferred.json').exists()
    assert sha(SRC)==js(LOCK)['source']
    cards={(c['subject'],c['method']):c for c in group_csv(TAB/'folds.csv')}
    torch.set_num_threads(2)
    source=network('M',t.load(SRC)).eval()
    for sid in IDS[worker::2]:one(sid,source,cards)
def close():
    checked('infer')
    rows=[]
    for sid in IDS:
        doc=js(PRED/sid/'done.json')
        assert doc['sid']==sid and doc['freeze']==sha(FREEZE) and tuple(doc['methods'])==METHODS
        assert len(doc['files'])==len(METHODS)+5 and doc['start']>=js(FREEZE)['utc']
        for n,h in doc['files'].items():
            assert sha(PRED/sid/n)==h
            rows.append(dict(subject=sid,filename=n,sha256=h))
    putcsv(TAB/'prediction_hashes.csv',rows)
    store(RES/'inferred.json',dict(utc=stamp(),freeze=sha(FREEZE),total=len(rows),manifest=sha(TAB/'prediction_hashes.csv')))
    print('Verified low-input inference arrays',len(rows))
if __name__=='__main__':
    if sys.argv[1]=='close':close()
    else:main(int(sys.argv[1]))
