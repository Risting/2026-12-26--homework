"""Recompute subject aggregates and check selection and histories using standard Python."""
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev

P = Path(__file__).resolve().parents[1]
ROOT = P/'artifacts'/'epoch100'
RES = ROOT/'results'

def read(file):
    with file.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def pick(rows):
    high=max(float(r['ssim']) for r in rows)
    return min([r for r in rows if float(r['ssim'])>=high-.001],
               key=lambda r:(float(r['mae']),-float(r['psnr']),int(r['epoch'])))

def verify_validation(stage, rows, ids):
    # Every logged validation is the equal-weight average of the same three subjects.
    folders = [ROOT/stage, ROOT.parent/'continuation'/stage, ROOT.parent/'runs'/stage]
    for row in rows:
        filename = f"val_{int(row['epoch']):02d}.json"
        source = next((p/filename for p in folders if (p/filename).exists()), None)
        assert source is not None, (stage, filename)
        values = json.loads(source.read_text())
        assert set(values) == set(ids)
        for metric in ('ssim','psnr','mae'):
            expected = mean(float(values[s][metric]) for s in ids)
            assert abs(expected - float(row[metric])) < 1e-9, (source,metric)

def main():
    frozen=json.loads((RES/'freeze.json').read_text())
    split=json.loads((P/'splits'/'kcl_v1.json').read_text())
    ids=sorted(split['test'])
    assert [len(split[k]) for k in ['train','val','test']]==[16,3,4]
    assert len(set(sum(split.values(),[])))==23
    selected={}
    curves=[]
    for stage in ['A','B','C','D','T2']:
        rows=read(ROOT/stage/'history.csv')
        assert [int(r['epoch']) for r in rows]==list(range(1,101))
        assert set(int(r['steps']) for r in rows)=={137}
        assert set(int(r['samples']) for r in rows)=={548}
        assert all(math.isfinite(float(row[key])) for row in rows for key in ('loss','l1','adv','disc','struct','perc'))
        val=[r for r in rows if r['ssim']]
        assert [int(r['epoch']) for r in val]==list(range(2,101,2))
        verify_validation(stage,val,split['val'])
        best=pick(val)
        selected[stage]=best
        assert int(best['epoch'])==frozen['validation'][stage]['epoch']
        assert abs(float(best['ssim'])-frozen['validation'][stage]['ssim'])<1e-9
        line={'stage':stage,'best_epoch':int(best['epoch']),'best_val_ssim':float(best['ssim']),
              'best_val_mae':float(best['mae']),'final_val_ssim':float(val[-1]['ssim']),
              'final_val_mae':float(val[-1]['mae']),'final_train_loss':float(rows[-1]['loss'])}
        for col in ['loss','l1','ssim','mae']:
            for lo,hi in [(61,80),(81,100)]:
                seq=[float(r[col]) for r in rows[lo-1:hi] if r[col]]
                line[f'{col}_{lo}_{hi}']=mean(seq)
        curves.append(line)
        print(stage, 'best',line['best_epoch'], 'SSIM best,final,61-80,81-100',
              *(f"{line[k]:.5f}" for k in ['best_val_ssim','final_val_ssim','ssim_61_80','ssim_81_100']),
              'loss 61-80,81-100',*(f"{line[k]:.5f}" for k in ['loss_61_80','loss_81_100']))
    shortlist={s:r for s,r in selected.items() if s!='T2'}
    near=max(float(r['ssim']) for r in shortlist.values())-.001
    assert frozen['winner']==min((s for s,r in shortlist.items() if float(r['ssim'])>=near),
                                   key=lambda s:(float(shortlist[s]['mae']),-float(shortlist[s]['psnr']),s))
    with (RES/'convergence.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=curves[0].keys())
        w.writeheader()
        w.writerows(curves)
    people=read(RES/'subjects.csv')
    groups=read(RES/'summary.csv')
    assert len(groups)==12 and len(people)==48
    expected={('T1','I','best'),('T2','I','best')}
    expected.update(('T2' if s=='T2' else 'T1',s,t) for s in selected for t in ('best','epoch100'))
    assert {(r['seq'],r['method'],r['checkpoint']) for r in groups}==expected
    checks=set()
    for row in groups:
        fields=['seq','method','checkpoint','epoch']
        key=tuple(row[c] for c in fields)
        assert key not in checks
        checks.add(key)
        subset=[r for r in people if all(r[c]==row[c] for c in fields)]
        assert sorted(r['subject'] for r in subset)==ids
        assert int(row['n'])==len(ids)==4
        assert sum(int(r['slices']) for r in subset)==(134 if row['seq']=='T1' else 135)
        if row['method']!='I':
            expect=100 if row['checkpoint']=='epoch100' else int(selected[row['method']]['epoch'])
            assert int(row['epoch'])==expect
        for col in ['ssim','mae','psnr']:
            nums=[float(x[col]) for x in subset]
            assert abs(float(row[col])-mean(nums))<1e-7
            assert abs(float(row[col+'_sd'])-stdev(nums))<1e-7
        print(*key,'PSNR,SSIM,MAE',*(f'{float(row[k]):.5f}' for k in ['psnr','ssim','mae']))
    for line in (ROOT/'weights'/'SHA256SUMS').read_text().splitlines():
        value,file=line.split()
        local=ROOT/'weights'/file
        stage=local.stem.split('-')[-1]
        assert value==frozen['sha256'][f'artifacts/epoch100/{stage}/best.pth']
        if local.exists() and local.stat().st_size>0:
            assert hashlib.sha256(local.read_bytes()).hexdigest()==value
    print('Checked 5 x 100 epochs, 750 validation scores across 250 evaluations, 48 individual and 12 grouped test results.')

if __name__=='__main__': main()
