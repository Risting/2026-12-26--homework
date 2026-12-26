"""Verify summary rows using only Python's standard library and the released CSVs."""
from pathlib import Path
import csv
import json
import statistics

p=Path(__file__).resolve().parents[1]
root=p/'artifacts'/'results'
def read(path):
    with path.open(encoding='utf-8-sig',newline='') as file:
        return list(csv.DictReader(file))

ids=json.loads((p/'splits'/'kcl_v1.json').read_text())['test']
cases=read(root/'subjects.csv')
groups=read(root/'summary.csv')
assert len(groups)==11 and len(cases)==44
for g in groups:
    people=[r for r in cases if all(r[c]==g[c] for c in ['seq','method','checkpoint','epoch'])]
    assert sorted(r['subject'] for r in people)==sorted(ids)
    for metric in ['ssim','mae','psnr']:
        values=[float(row[metric]) for row in people]
        assert abs(statistics.mean(values)-float(g[metric]))<1e-7
        assert abs(statistics.stdev(values)-float(g[metric+'_sd']))<1e-7
    print(g['seq'], g['method'], g['checkpoint'], 'epoch',g['epoch'],
          *(f"{k}={float(g[k]):.5f}" for k in ['psnr','ssim','mae']))
print('Verified 44 subject rows and 11 means with sample standard deviations.')
for stage in ['W','A','B','C','D','T2']:
    run=p/'artifacts'/'runs'/stage
    summary=json.loads((run/'complete.json').read_text())
    hist=read(run/'history.csv')
    assert len(hist)==summary['epochs']
    assert sum(int(row['steps']) for row in hist)==summary['steps']
    print(stage,'epochs',summary['epochs'],'steps',summary['steps'],'seconds',summary.get('session_seconds'), 'peak_MiB',max(float(r['peak_mib']) for r in hist))
