"""Summarize the new checkpoints against the archived run, without retraining."""
from pathlib import Path
import csv, json, math
from statistics import mean,stdev
import zipfile

P=Path(__file__).resolve().parents[1]
A=P/'artifacts'
R=A/'continuation'
def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def chosen(rows):
    vals=[r for r in rows if r['ssim']]
    cutoff=max(float(r['ssim']) for r in vals)-.001
    return min([r for r in vals if float(r['ssim'])>=cutoff],key=lambda r:(float(r['mae']),-float(r['psnr']),int(r['epoch'])))
def run():
    old=read(A/'results/subjects.csv')
    new=read(R/'subjects.csv')
    frozen=json.loads((R/'freeze.json').read_text())
    test=json.loads((P/'splits/kcl_v1.json').read_text())['test']
    summary=[]
    for stage in ['A','D','T2']:
        base=read(A/'runs'/stage/'history.csv')
        history=read(R/stage/'history.csv')
        record=frozen['selection'][stage]
        assert history[:len(base)]==base
        assert len(history)==record['end']
        assert record['start']==len(base)
        best=chosen(history)
        assert int(best['epoch'])==record['best']['epoch']
        source=[r for r in old if r['method']==stage and r['checkpoint']=='best']
        current=[r for r in new if r['stage']==stage]
        assert all(int(r['epoch'])==int(best['epoch']) for r in current)
        assert sorted(r['subject'] for r in source)==sorted(r['subject'] for r in current)==sorted(test)
        out=dict(branch=stage,old_epoch=len(base),end_epoch=len(history),selected=int(best['epoch']),
                 stop=record['stop'],seconds=record['seconds'],old_loss=base[-1]['loss'],end_loss=history[-1]['loss'],
                 loss_4_epochs_earlier=history[-5]['loss'],val_ssim_4_epochs_earlier=history[-5]['ssim'],
                 end_val_ssim=history[-1]['ssim'])
        for key in ['ssim','mae','psnr']:
            out['old_val_'+key]=chosen(base)[key]
            out['new_val_'+key]=best[key]
            out['old_test_'+key]=mean(float(r[key]) for r in source)
            values=[float(r[key]) for r in current]
            assert all(math.isfinite(x) for x in values)
            out['new_test_'+key]=mean(values)
            out['new_test_'+key+'_sd']=stdev(values)
        summary.append(out)
        print(stage,json.dumps(out,ensure_ascii=False))
    with (R/'summary.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=summary[0].keys())
        w.writeheader()
        w.writerows(summary)
    print('Total extra epochs',sum(x['end_epoch']-x['old_epoch'] for x in summary),
          'seconds',sum(x['seconds'] for x in summary),'validation choice',frozen['winner'])

if __name__=='__main__': run()
