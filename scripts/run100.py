"""Finish four T1 branches and T2 at 100 epochs, without modifying source runs. Run from code/ with PYTHONPATH=src."""
from pathlib import Path
import csv
import json
import math
import time
import numpy as np
import torch
from kcl_mri.training import train as tr

BASE = Path("artifacts/epoch100")
TARGETS = ("D", "A", "T2", "B", "C")
LIMIT = 100
MIN_GAIN = .001

def read(path):
    return json.loads(path.read_text())

def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    tmp.replace(path)

def extend(stage, split):
    start = time.perf_counter()
    previous = tr.RUNS / stage
    out = BASE / stage
    out.mkdir(exist_ok=True, parents=True)
    cfg = read(previous/"config.json")
    seq = cfg["seq"]
    assert tr.digest(tr.SPLIT)==cfg["split_sha256"]
    assert all(tr.digest(tr.CACHE/seq/(s+".npz"))==h for s,h in cfg["cache_sha256"].items())
    source = Path("artifacts/continuation")/stage
    if not (source/"complete.json").exists():
        source = previous
    prev_meta=read(source/"complete.json")
    start_epoch = prev_meta.get("end",prev_meta.get("epochs"))
    original = source/"last.pth"
    settings = dict(original=tr.digest(original),start_epoch=start_epoch,limit=LIMIT,
                    source=str(source), config=cfg)
    if (out/"config.json").exists():
        assert read(out/"config.json")==settings
    write(out/"config.json",settings)
    if (out/"complete.json").exists():
        assert tr.digest(out/"best.pth")==read(out/"complete.json")["best_hash"]
        return
    tr.seed_all(tr.SEED)
    net = tr.Engine(stage,cfg["lr"])
    last=out/"last.pth"
    snap=tr.load(last if last.exists() else original)
    rows=snap["history"]
    assert snap["stage"]==stage and snap["epoch"]==len(rows)>=start_epoch
    net.restore(snap)
    assert math.isclose(net.opt.param_groups[0]["lr"],cfg["lr"])
    ref=snap.get("reference_ssim",max(r["ssim"] for r in rows if "ssim" in r))
    since=snap.get("since",start_epoch)
    elapsed=snap.get("extension_seconds",0.) if last.exists() else 0.
    del snap
    print("Resume",stage,len(rows),"lr",cfg["lr"],"base best SSIM",ref,flush=True)
    val={name:tr.read_subject(seq,name) for name in split["val"]}
    data=tr.train_cache(seq,split["train"])
    limit=LIMIT
    while len(rows)<limit:
        epoch=len(rows)+1
        tr.seed_all(1000+epoch)
        torch.cuda.reset_peak_memory_stats()
        t=time.perf_counter()
        total=torch.zeros(6, device=tr.DEVICE)
        for step,(x,y,mask) in enumerate(tr.batches(data,epoch,stage),1):
            total += net.step(x,y,mask)*len(x)
        losses=(total/len(data)).tolist()
        assert np.isfinite(losses).all()
        row=dict(epoch=epoch,steps=step,samples=len(data),
                 **dict(zip("loss l1 adv perc struct disc".split(),losses)))
        if epoch%2==0:
            scores,individual=tr.validate(net.gen,val)
            row.update(scores)
            write(out/f"val_{epoch:02d}.json",individual)
            if row["ssim"]>=ref+MIN_GAIN:
                ref,since=row["ssim"],epoch
        row["peak_mib"]=round(torch.cuda.max_memory_allocated()/2**20,1)
        row["seconds"]=round(time.perf_counter()-t,3)
        rows.append(row)
        tr.write_history(out/"history.csv",rows)
        if epoch%2==0:
            snapshot=dict(model=net.gen.state_dict(),epoch=epoch,stage=stage,metrics=scores)
            if epoch==limit or scores["ssim"]>=max(r["ssim"] for r in rows if "ssim" in r)-MIN_GAIN:
                tr.save(snapshot,out/f"candidate_{epoch}.pth")
            if epoch%20==0 or epoch==limit:
                tr.save(dict(**snapshot,**net.state(),history=rows,reference_ssim=ref,since=since,
                             extension_seconds=elapsed+time.perf_counter()-start),last)
            print(f'{stage} {epoch}/{limit} loss={row["loss"]:.5f} val_ssim={row["ssim"]:.6f} val_mae={row["mae"]:.6f} stale={epoch-since}',flush=True)
    best=tr.select_best(rows)
    if best["epoch"]<=start_epoch:
        chosen=source/"best.pth"
        if tr.load(chosen)["epoch"]!=best["epoch"]:
            raise RuntimeError(f"Missing validation-selected {stage} checkpoint at epoch {best['epoch']}")
    else:
        chosen=out/f"candidate_{best['epoch']}.pth"
    assert tr.load(chosen)["epoch"]==best["epoch"]
    tr.publish(chosen,out/"best.pth")
    tr.publish(out/f"candidate_{limit}.pth",out/"epoch100.pth")
    result=dict(best=best, start=start_epoch, end=len(rows),
                stop="fixed_100", epochs=len(rows),steps=sum(r["steps"] for r in rows),
                added_steps=sum(r["steps"] for r in rows[start_epoch:]),seconds=round(elapsed+time.perf_counter()-start,3),
                best_hash=tr.digest(out/"best.pth"))
    write(out/"complete.json",result)
    for f in out.glob("candidate_*.pth"):
        if f.stem.split("_")[-1].isdigit(): f.unlink()
    print("Finished",stage,result,flush=True)


def export_scores(split):
    from kcl_mri.evaluate import summary
    folder=BASE/'results'
    folder.mkdir(exist_ok=True)
    val={s:read(BASE/s/'complete.json')['best'] for s in TARGETS}
    t1=['A','B','C','D']
    high=max(val[s]['ssim'] for s in t1)
    win=min((s for s in t1 if val[s]['ssim']>=high-.001),key=lambda s:(val[s]['mae'],-val[s]['psnr'],s))
    hashes={str(p):tr.digest(p) for s in TARGETS for p in (BASE/s/'best.pth',BASE/s/'epoch100.pth')}
    record={'winner':win,'validation':val,'sha256':hashes,'split_sha256':tr.digest(tr.SPLIT)}
    if (folder/'freeze.json').exists():
        assert read(folder/'freeze.json')==record
    write(folder/'freeze.json',record)
    print("Selected on validation before testing:",win,flush=True)
    rows=[]
    panels={}
    for seq,stages in [('T1',t1),('T2',['T2'])]:
        people={sid:tr.read_subject(seq,sid) for sid in split['test']}
        centers=[len(d)//2 for d in people.values()]
        for i,k in enumerate(['x','y','mask']):
            panels[k+'_'+seq]=np.stack([d[j,i] for d,j in zip(people.values(),centers)])
        for s,kind in [('I','best')]+[(s,k) for s in stages for k in ('best','epoch100')]:
            epoch=0
            if s!='I':
                state=tr.load(BASE/s/(kind+'.pth'))
                epoch=state['epoch']
                assert epoch==(100 if kind=='epoch100' else val[s]['epoch'])
                model=tr.network(tr.UNet()).eval()
                model.load_state_dict(state['model'])
                del state
            images=[]
            for sid,d in people.items():
                with torch.inference_mode():
                    if s=='I':
                        pred=d[:,0]
                    else:
                        x=torch.from_numpy(d[:,:1]).to(tr.DEVICE)
                        pred=torch.cat([model(b) for b in x.split(tr.BATCH)]).cpu().numpy()[:,0]
                images.append(pred[len(d)//2].copy())
                from kcl_mri.metrics import subject_metrics
                scores=subject_metrics(pred,d[:,1],d[:,2].astype(bool))
                rows.append(dict(seq=seq,method=s,checkpoint=kind,epoch=epoch,
                                 subject=sid,**scores,slices=len(pred)))
                if s!='I':
                    pred_folder=folder/'predictions'/seq
                    pred_folder.mkdir(exist_ok=True,parents=True)
                    np.save(pred_folder/f'{sid}_{s}_{kind}.npy',pred)
            if s!='I' and kind=='best':
                panels[s]=np.stack(images)
    for name,tab in [('subjects',rows),('summary',summary(rows))]:
        with (folder/(name+'.csv')).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=tab[0].keys())
            w.writeheader()
            w.writerows(tab)
    np.savez_compressed(folder/'panels.npz',**panels)
    print('Summary rows',len(summary(rows)),flush=True)
    weights=BASE/'weights'
    weights.mkdir(exist_ok=True)
    for s in set([win,'C','T2']):
        tr.publish(BASE/s/'best.pth',weights/f'KCL-{s}.pth')
    with (weights/'SHA256SUMS').open('w') as f:
        for path in sorted(weights.glob('*.pth')):
            f.write(tr.digest(path)+'  '+path.name+'\n')

if __name__=='__main__':
    assert torch.cuda.is_available()
    torch.set_num_threads(3)
    split=tr.get_split()
    for stage in TARGETS:
        extend(stage,split)
        torch.cuda.empty_cache()
    export_scores(split)
