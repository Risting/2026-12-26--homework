"""Continue A, D, T2 in a separate folder. Run from code/ with PYTHONPATH=src."""
from pathlib import Path
import csv
import json
import math
import time
import numpy as np
import torch
from kcl_mri.training import train as tr

BASE = Path("artifacts/continuation")
TARGETS = ("D", "A", "T2")
MAX_EXTRA = 20
PATIENCE = 6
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
    start_epoch = read(previous/"complete.json")["epochs"]
    original = previous/"last.pth"
    settings = dict(original=tr.digest(original),start_epoch=start_epoch,extra=MAX_EXTRA,
                    patience=PATIENCE, min_gain=MIN_GAIN, config=cfg)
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
    elapsed=snap.get("extension_seconds",0.)
    del snap
    print("Resume",stage,len(rows),"lr",cfg["lr"],"base best SSIM",ref,flush=True)
    val={name:tr.read_subject(seq,name) for name in split["val"]}
    data=tr.train_cache(seq,split["train"])
    limit=start_epoch+MAX_EXTRA
    while len(rows)<limit and len(rows)-since<PATIENCE:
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
            if scores["ssim"]>=max(r["ssim"] for r in rows if "ssim" in r)-MIN_GAIN:
                tr.save(snapshot,out/f"candidate_{epoch}.pth")
            if epoch%6==0 or epoch==limit or epoch-since>=PATIENCE:
                tr.save(dict(**snapshot,**net.state(),history=rows,reference_ssim=ref,since=since,
                             extension_seconds=elapsed+time.perf_counter()-start),last)
            print(f'{stage} {epoch}/{limit} loss={row["loss"]:.5f} val_ssim={row["ssim"]:.6f} val_mae={row["mae"]:.6f} stale={epoch-since}',flush=True)
    best=tr.select_best(rows)
    if best["epoch"]<=start_epoch:
        chosen=previous/"best.pth"
    else:
        chosen=out/f"candidate_{best['epoch']}.pth"
    assert tr.load(chosen)["epoch"]==best["epoch"]
    tr.publish(chosen,out/"best.pth")
    result=dict(best=best, start=start_epoch, end=len(rows),
                stop="plateau" if len(rows)-since>=PATIENCE else "budget",
                added_steps=sum(r["steps"] for r in rows[start_epoch:]),seconds=round(elapsed+time.perf_counter()-start,3),
                best_hash=tr.digest(out/"best.pth"))
    write(out/"complete.json",result)
    for f in out.glob("candidate_*.pth"):
        if f.stem.split("_")[-1].isdigit(): f.unlink()
    print("Finished",stage,result,flush=True)

def evaluate(split):
    rec={s:read(BASE/s/"complete.json") for s in TARGETS}
    highest=max(rec[s]['best']['ssim'] for s in ('A','D'))
    win=min([s for s in ('A','D') if rec[s]['best']['ssim']>=highest-MIN_GAIN],
            key=lambda s:(rec[s]['best']['mae'],-rec[s]['best']['psnr']))
    frozen=dict(winner=win,selection=rec,rule="Validation only. SSIM within .001, then MAE and PSNR.")
    if (BASE/"freeze.json").exists():
        assert read(BASE/"freeze.json")==frozen
    else:
        write(BASE/"freeze.json",frozen)
    print("Frozen",win,flush=True)
    # A single descriptive follow-up on the same people, after all choices have been locked.
    rows=[]
    for s in TARGETS:
        path=BASE/s/"best.pth"
        assert tr.digest(path)==rec[s]["best_hash"]
        state=tr.load(path)
        model=tr.network(tr.UNet())
        model.load_state_dict(state["model"])
        seq="T2" if s=="T2" else "T1"
        people={sid:tr.read_subject(seq,sid) for sid in split["test"]}
        means,by_sub=tr.validate(model,people)
        print("Same-test",s,state['epoch'],means,flush=True)
        for sid,v in by_sub.items():
            rows.append(dict(stage=s,epoch=state['epoch'],subject=sid,**v))
    with (BASE/"subjects.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    with (BASE/"SHA256SUMS").open("w") as f:
        for s in TARGETS:
            f.write(rec[s]['best_hash']+"  "+s+"/best.pth\n")

if __name__=="__main__":
    assert torch.cuda.is_available()
    torch.set_num_threads(3)
    split=tr.get_split()
    for stage in TARGETS:
        extend(stage,split)
        torch.cuda.empty_cache()
    evaluate(split)
