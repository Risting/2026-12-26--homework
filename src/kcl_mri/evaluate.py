"""Freeze selection on validation scores, evaluate on held-out people, and plot."""
import argparse
import csv
import json
import hashlib
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from kcl_mri.training.train import get_split, digest, load, read_subject, BATCH, DEVICE, RUNS, CACHE
from kcl_mri.metrics import subject_metrics
from kcl_mri.models import UNet

OUT=Path('artifacts/results')
FIG=OUT/'figures'
METHODS=['A','B','C','D']
def write(name, rows):
    with (OUT/name).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def freeze():
    selected={}
    files={}
    split_sha=digest(Path('splits/kcl_v1.json'))
    for stage in METHODS+['T2']:
        run=RUNS/stage
        config=json.loads((run/'config.json').read_text())
        if split_sha != config['split_sha256']:
            raise RuntimeError('Split changed')
        for sid, expected in config['cache_sha256'].items():
            if digest(CACHE/config['seq']/(sid+'.npz')) != expected:
                raise RuntimeError(f'Changed input: {stage} {sid}')
        row=json.loads((run/'complete.json').read_text())['best']
        selected[stage]={k:row[k] for k in ('epoch','ssim','psnr','mae')}
        for kind in (['best','epoch12'] if stage!='T2' else ['best']):
            p=run/(kind+'.pth')
            files[p.as_posix()]=digest(p)
    top=max(selected[m]['ssim'] for m in METHODS)
    winner=min([m for m in METHODS if selected[m]['ssim']>=top-0.001],
               key=lambda m:(selected[m]['mae'],-selected[m]['psnr'],m))
    record=dict(winner=winner, validation=selected,sha256=files,split_sha256=split_sha,
                rule='T1 validation mean SSIM within 0.001 of maximum, then lower MAE, then higher PSNR.')
    path=OUT/'freeze.json'
    if path.exists() and json.loads(path.read_text())!=record:
        raise RuntimeError("Refusing to change frozen models")
    path.write_text(json.dumps(record,indent=2))
    print('Frozen validation selection:',winner,selected,flush=True)
    return record

def summary(rows):
    result=[]
    for key in dict.fromkeys((r['seq'],r['method'],r['checkpoint'],r['epoch']) for r in rows):
        group=[r for r in rows if (r['seq'],r['method'],r['checkpoint'],r['epoch'])==key]
        if len(set(x['subject'] for x in group))!=4 or len(group)!=4:
            raise RuntimeError("Incomplete held-out cohort")
        avg=dict(zip(('seq','method','checkpoint','epoch'),key))
        for col in ('ssim','psnr','mae'):
            v=[float(r[col]) for r in group]
            avg[col]=float(np.mean(v))
            avg[col+'_sd']=float(np.std(v,ddof=1))
        avg['n']=len(group)
        result.append(avg)
    return result

@torch.inference_mode()
def test(record):
    testids=get_split()['test']
    rows=[]
    for seq in ['T1','T2']:
        folder=OUT/'predictions'/seq
        folder.mkdir(parents=True,exist_ok=True)
        data={s:read_subject(seq,s) for s in testids}
        stages=METHODS if seq=='T1' else ['T2']
        tasks=[('I','best')]+[(s,'best') for s in stages]
        if seq=='T1': tasks+=[(s,'epoch12') for s in stages]
        for method,which in tasks:
            epoch=0
            model=None
            if method!='I':
                p=RUNS/method/(which+'.pth')
                if digest(p)!=record['sha256'][p.as_posix()]:
                    raise RuntimeError('Frozen weight mismatch')
                state=load(p)
                epoch=state['epoch']
                assert epoch==(12 if which=='epoch12' else record['validation'][method]['epoch'])
                model=UNet().eval()
                model.load_state_dict(state['model'])
                model=model.to(DEVICE,memory_format=torch.channels_last)
                del state
            for sid,arr in data.items():
                x,y,mask=arr[:,0],arr[:,1],arr[:,2].astype(bool)
                if model is None:
                    pred=x
                else:
                    tensor=torch.from_numpy(x[:,None]).to(DEVICE)
                    pred=torch.cat([model(b) for b in tensor.split(BATCH)]).cpu().numpy()[:,0]
                    np.save(folder/f'{sid}_{method}_{which}.npy',pred)
                scores=subject_metrics(pred,y,mask)
                rows.append(dict(seq=seq,method=method,checkpoint=which,epoch=epoch,
                                 subject=sid,**scores,slices=len(pred)))
            print('Finished',seq,method,which,epoch,flush=True)
            del model
    write('subjects.csv',rows)
    write('summary.csv',summary(rows))

def panel(seq,sid,idx,name,preds,ref,mask):
    titles=list(preds)+['3 T']
    n=len(titles)
    fig,axes=plt.subplots(2,n,figsize=(n*2.6,5.4),facecolor='#070f1b')
    fig.subplots_adjust(left=.009,right=.991,top=.92,bottom=.025,wspace=.022,hspace=.02)
    for j,(tag,vol) in enumerate(list(preds.items())+[('3 T',ref)]):
        axes[0,j].imshow(vol[idx],cmap='gray',vmin=0,vmax=1,interpolation='nearest')
        axes[0,j].set_title('64 mT' if tag=='I' else tag,fontsize=13,color='white')
        if j<n-1:
            err=np.where(mask[idx],np.abs(vol[idx]-ref[idx]),0.)
            heat=axes[1,j].imshow(err,cmap='inferno',vmin=0,vmax=.4,interpolation='nearest')
        else:
            box=axes[1,j]
            box.text(.5,.72,'Absolute error',fontweight='bold',color='white',ha='center',fontsize=12,transform=box.transAxes)
            cax=box.inset_axes([.12,.47,.76,.07])
            cb=fig.colorbar(heat,cax=cax,orientation='horizontal',ticks=[0,.1,.2,.3,.4])
            cb.ax.tick_params(colors='white',labelsize=9)
            cb.outline.set_visible(False)
            box.text(.5,.18,'Foreground only',color='#c9d7e3',ha='center',fontsize=10,transform=box.transAxes)
    for ax in axes.flat: ax.set_axis_off()
    fig.savefig(FIG/name,dpi=145,facecolor=fig.get_facecolor())
    plt.close(fig)

def figures(record):
    details=[]
    for seq in ['T1','T2']:
        worst=-1
        methods=METHODS if seq=='T1' else ['T2']
        main=record['winner'] if seq=='T1' else 'T2'
        for sid in get_split()['test']:
            with np.load(CACHE/seq/(sid+'.npz')) as data:
                x,y,m,z=[data[k] for k in ('x','y','mask','z')]
            preds={'I':x}
            for key in methods:
                preds[key]=np.load(OUT/'predictions'/seq/f'{sid}_{key}_best.npy')
            e=(np.abs(preds[main]-y)*m).sum((1,2))/m.sum((1,2)).clip(min=1)
            ix=len(z)//2
            name=f'{seq}_{sid}.png'
            panel(seq,sid,ix,name,preds,y,m)
            details.append(dict(file=name,subject=sid,z=int(z[ix]),method=main,mae=float(e[ix])))
            ix=int(e.argmax())
            if e[ix]>worst:
                worst=float(e[ix])
                worst_info=(sid,ix,int(z[ix]),preds,y,m)
        sid,ix,level,preds,y,m=worst_info
        name=f'{seq}_worst.png'
        panel(seq,sid,ix,name,preds,y,m)
        details.append(dict(file=name,subject=sid,z=level,method=main,mae=worst))
    write('figures.csv',details)

def curves():
    fig,axes=plt.subplots(1,3,figsize=(13.6,3.5),layout='constrained')
    for s,color in zip(METHODS,['#206c9d','#c37b27','#8658a9','#008574']):
        with (RUNS/s/'history.csv').open() as f:
            rows=[r for r in csv.DictReader(f) if r['ssim']]
        for ax,metric in zip(axes,['ssim','psnr','mae']):
            ax.plot([int(r['epoch']) for r in rows],[float(r[metric]) for r in rows],
                    label=s,c=color,lw=2.1,marker='o',markersize=4)
    for ax,title in zip(axes,['SSIM','PSNR (dB)','MAE']):
        ax.set_title('Validation '+title,loc='left',fontweight='bold',color='#16334b')
        ax.set_xticks(range(2,21,2))
        ax.set_xlabel('Epoch after warm-up')
        ax.spines[['top','right']].set_visible(False)
        ax.grid(True,color='#dde6ed',lw=.6)
    axes[0].legend(ncols=4,fontsize=9,loc='best')
    fig.savefig(FIG/'curves.png',dpi=170,bbox_inches='tight')
    plt.close(fig)

def verify():
    """Recheck saved outputs without changing the frozen model selection."""
    with (OUT/'subjects.csv').open() as f:
        rows=list(csv.DictReader(f))
    worst=0.
    for row in rows:
        sid,seq,method,kind=(row[k] for k in ['subject','seq','method','checkpoint'])
        with np.load(CACHE/seq/(sid+'.npz')) as d:
            p=d['x'] if method=='I' else np.load(OUT/'predictions'/seq/f'{sid}_{method}_{kind}.npy')
            values=subject_metrics(p,d['y'],d['mask'])
        worst=max(worst,max(abs(float(row[k])-v) for k,v in values.items()))
    assert worst < 1e-5,worst
    with (OUT/'summary.csv').open() as f:
        stored=list(csv.DictReader(f))
    recomputed=summary(rows)
    assert len(stored)==len(recomputed)
    for x,y in zip(stored,recomputed):
        assert all(abs(float(x[k])-float(y[k]))<1e-7 for k in ['ssim','mae','psnr','n','ssim_sd','psnr_sd','mae_sd'])
    print('Verified',len(rows),'case scores and',len(stored),'group rows. Maximum absolute error:',worst)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('mode',choices=['freeze','test','figures','verify','all'])
    args=ap.parse_args()
    torch.set_num_threads(3)
    OUT.mkdir(exist_ok=True,parents=True)
    FIG.mkdir(exist_ok=True)
    if args.mode in ('freeze','all'): freeze()
    if args.mode in ('test','all'):
        test(json.loads((OUT/'freeze.json').read_text()))
    if args.mode in ('figures','all'):
        figures(json.loads((OUT/'freeze.json').read_text()))
        curves()
    if args.mode in ('verify','all'): verify()
