"""Paired 9+1 adaptation. Never evaluate the holdout here. Usage: train_loo.py <0|1>."""
from design import *
import datetime,time,fcntl,sys,os
def stamp():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def fit(sid,arm,lock,source):
    dst=OUT/arm/sid;dst.mkdir(exist_ok=True,parents=True)
    handle=(dst/'lock').open('a');fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
    train=[s for s in IDS if s!=sid];validate_split(train,sid)
    done=dst/'done.json';f=dst/'final.pth'
    if done.exists():
        d=js(done);assert d['lock']==sha(LOCK) and d['sha256']==sha(f)
        return
    print('START',stamp(),sid,arm,flush=True);start=time.monotonic()
    data=torch.from_numpy(np.concatenate([training(s,arm) for s in train])).cuda()
    assert len(data)==135 and torch.isfinite(data).all() and data.min()>=-1e-6 and data.max()<=1.00001
    frac=float(data[:,-1].mean());assert 0<frac<1
    st=t.StructuralLoss().cuda()
    t.seed_all(42);net=network(arm,source,init=True)
    opt,sc=optimizer(net,1e-4)
    cfg=dict(arm=arm,train=train,holdout=sid,seed=42,epochs=40,lr=0.0001,batch=4,steps=34,
        foreground=frac,source_sha256=lock['source'],lock=sha(LOCK),gpu=os.getenv('CUDA_VISIBLE_DEVICES'),
        started_utc=stamp(),anchor_train=train[0],anchor_slice=8,parameters=sum(p.numel() for p in net.parameters()))
    store(dst/'config.json',cfg)
    snapshots={};hist=[]
    @torch.inference_mode()
    def snap(e):
        net.eval();snapshots[f'e{e:02d}']=net(data[7:8,:-2])[0,0].cpu().numpy()
    snap(0)
    torch.cuda.reset_peak_memory_stats()
    for e in range(1,41):
        tick=time.monotonic()
        t.seed_all(1000+e);net.train();total=torch.zeros((),device='cuda')
        mae=torch.zeros((),device='cuda');npix=torch.zeros((),device='cuda');steps=0
        for x,y,m in batches(data,e,'M'):
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda'):pred=net(x)
            loss=objective('M',pred,y,m,st,frac)
            sc.scale(loss).backward();sc.step(opt);sc.update()
            total+=loss.detach()*len(x)
            mae+=((pred.detach().float()-y).abs()*m).sum();npix+=m.sum();steps+=1
        assert torch.isfinite(total) and steps==34
        hist.append(dict(epoch=e,loss=float(total)/len(data),masked_mae=float(mae/npix),
                        scale=float(sc.get_scale()),lr=1e-4,seconds=round(time.monotonic()-tick,3)))
        if e in (1,5,10,20,30,40):
            snap(e);store(dst/'history.json',hist)
            print(sid,arm,e,round(hist[-1]['loss'],5),round(hist[-1]['masked_mae'],5),flush=True)
    del opt,sc
    np.savez_compressed(dst/'train_snapshots.npz',**snapshots)
    t.save(dict(**cfg,model=net.state_dict()),f)
    record=dict(**cfg,sha256=sha(f),history_sha256=sha(dst/'history.json'),snapshot_sha256=sha(dst/'train_snapshots.npz'),
        seconds=round(time.monotonic()-start,3),peak_mib=torch.cuda.max_memory_allocated()/2**20,completed_utc=stamp())
    store(done,record);print('DONE',stamp(),sid,arm,record['seconds'],flush=True)
def main(worker):
    assert t.AMP and worker in (0,1)
    torch.cuda.set_per_process_memory_fraction(.35)
    torch.set_num_threads(2)
    lock=js(LOCK)
    assert list(ARMS)==lock['arms'] and list(IDS)==lock['subjects']
    assert all(sha(REPO/k)==v for k,v in lock['files'].items())
    assert all(sha(k)==v for k,v in lock['data'].items())
    source=t.load(SRC)
    # All seven arms for one held-out participant use the same physical card.
    for sid in IDS[worker::2]:
        for arm in ARMS:fit(sid,arm,lock,source)
if __name__=='__main__':main(int(sys.argv[1]))
