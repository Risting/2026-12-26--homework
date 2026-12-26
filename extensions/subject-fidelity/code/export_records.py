"""Tabular evidence only. Run inside code/ after all stages, in a fresh copy."""
from pathlib import Path as P
from secrets import SystemRandom
import json,csv
out=P('local-records')
def read(p):return list(csv.DictReader(open(p)))
def obj(p):return json.loads(P(p).read_text())
def dump(name,o): (out/name).write_text(json.dumps(o,indent=2,sort_keys=True)+'\n')
def coarse_records(out):
 with (out/'coarse_losses.csv').open('w',newline='') as f:
  w=csv.writer(f,lineterminator='\n');w.writerow(['fold','train_size','held_size','epoch','loss'])
  for i in range(5):
   z=json.loads(P('runs/extend/coarse',str(i),'done.json').read_text())
   for j,l in enumerate(z['history']):w.writerow([i,len(z['train']),len(z['held']),j+1,float(l)])

def main():
 out.mkdir(exist_ok=True)
 if list(out.glob('*.csv')):raise SystemExit('Use a fresh empty local-records directory to avoid mixing case keys.')
 split=obj('split.json')
 keys={}
 for prefix,ids in [('V',split['val']),('T',split['test']),('B',[x['subject'] for x in read('runs/bupt-r2-M/heldout.csv')]),('E',sorted({x['subject'] for x in read('runs/leiden-derived/scores.csv')}))]:
  SystemRandom().shuffle(ids)
  keys.update({s:prefix+str(i+1).zfill(2) for i,s in enumerate(ids)})
 def write(name,rows):
  assert rows
  for r in rows:
   if 'subject' in r:r['case']=keys[r.pop('subject')]
  cols=list(dict.fromkeys(k for r in rows for k in r))
  if 'case' in cols:cols=['case']+[k for k in cols if k!='case']
  with (out/(name+'.csv')).open('w',newline='') as f:
   w=csv.DictWriter(f,cols,lineterminator='\n');w.writeheader()
   w.writerows(sorted(rows,key=lambda r:r.get('case','')))
  print(name,len(rows))
 for name,src in {'test':'final/subjects','failures':'final/failures','transfer':'bupt-r2-M/heldout','external':'leiden-derived/scores','external_delta':'leiden-derived/differences','validation':'selection/all/subject','perturbations':'main/validation','displacement':'main/half_pixel','timing':'extend/sampling/reference'}.items():
  write(name,read('runs/'+src+'.csv'))
 for i,path in enumerate(sorted(P('runs/extend').glob('drift-*.csv'))):
  write('drift'+str(i+1),read(path))
 for name,src in [('geometry_initial','prep/geometry/bupt'),('geometry','bupt-r2/geometry/bupt'),('edges','bupt-r2/geometry/edges')]:write(name,read(src+'.csv'))
 for name,header in [('bands','gap'),('anatomy','edge_mae'),('disagreement','proxy')]:
  write(name,[r for p in sorted(P('runs/identity').glob('*.csv')) for r in read(p) if header in r])
 arms='reg flow resreg resflow ddim bridge pyr_ind pyr_ar'.split()
 for name,files in [('sampling',arms),('pyramid',['pyr_ind_exposure','pyr_ar_exposure'])]:
  write(name,[r for a in files for r in read('runs/extend/sampling/'+a+'.csv')])
 cfg={};hist=[];vals=[];best=[]
 for group,methods in [('1','W A D M L F'.split()),('2','W D M C3 S3 R R3 N'.split()),('extend',arms)]:
  for arm in methods:
   d=(P('runs/extend') if group=='extend' else P('runs/main/group-'+group))/arm
   key=dict(group=group,arm=arm)
   c=obj(d/'config.json')
   cfg[group+'-'+arm]={k:c[k] for k in 'arm epochs seed batch lr adam_betas betas torch foreground parameters steps nfe eval_seed'.split() if k in c}
   v=obj(d/'done.json')
   best.append(dict(**key,epochs=v['ran'],selected_epoch=v['epoch'],**v['scores']))
   for h in obj(d/'history.json'):
    hist.append(dict(**key,**{k:h[k] for k in 'epoch loss lr scale train_sec seconds ssim psnr mae'.split() if k in h}))
    for s,scores in h.get('subjects',{}).items():
     vals.append(dict(**key,epoch=h['epoch'],subject=s,**{k:scores[k] for k in ['ssim','psnr','mae']}))
 write('epochs',hist);write('validation_epochs',vals);write('checkpoints',best)
 write('transfer_losses',[dict(subject=p.parent.name,method=p.stem,epoch=i+1,loss=l) for p in sorted(P('runs/bupt-r2-M').glob('*/*.json')) if p.stem in ('adapt','scratch') for i,l in enumerate(obj(p)['loss'])])
 coarse_records(out)
 dump('config.json',cfg)
 d=obj('runs/final/manifest.json')
 dump('selection.json',{k:d[k] for k in ['methods','selection','steps','seed_base','draws','sampler','torch']})
if __name__=='__main__':main()
