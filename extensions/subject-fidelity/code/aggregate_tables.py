"""Export named aggregate statistics only. Never traverse raw input directories."""
from pathlib import Path as P
import json,csv,statistics as st
from individual import export
dest=P('../tables')
dest.mkdir(exist_ok=True)
def read(p):return list(csv.DictReader(open(p)))
def table(name,rows):
 assert rows
 assert not {'subject','sid','participant','file','path'}&set(rows[0])
 for row in rows:
  for k,x in row.items():
   try:row[k]=round(float(x),6) if isinstance(x,str) and '.' in x or isinstance(x,float) else x
   except ValueError:pass
 export(dest/(name+'.csv'),rows)
def main():
 arms=[]
 for h,methods in [('1','W A D M L F'),('2','W D M C3 S3 R R3 N')]:
  for a in methods.split():
   d=P('runs/main/group-'+h)/a
   obj=json.loads((d/'done.json').read_text())
   arms.append(dict(group=h,arm=a,n=3,epochs=obj['ran'],selected_epoch=obj['epoch'],**obj['scores']))
 table('validation_baselines',arms)
 table('external_processed',read('runs/leiden-derived/summary.csv'))
 b=read('runs/bupt-r2-M/heldout.csv')
 assert len(b)==10
 table('transfer',[dict(method=a,n=len(b),**{k:st.mean(float(r[a+'_'+k]) for r in b) for k in ['ssim','mae','psnr']}) for a in ['zero','scratch','adapt','diff']])
 r=read('runs/main/half_pixel.csv')
 table('displacement',[dict(arm=a,opposite_mm=.5 if mode=='opposed' else 0.,n=3,**{k:st.mean(float(t[k]) for t in r if t['analysis']==a and t['setting']==mode) for k in ['ssim','mae','psnr']}) for a in ['A','D'] for mode in ['matched','opposed']])
 for item,name,size in [('runs/selection/all/summary.csv','validation_candidates',18),('runs/extend/sampling/summary.csv','sampling',43),('runs/extend/sampling/exposure_summary.csv','pyramid',9),('runs/final/summary.csv','test',16)]:
  if P(item).exists():
   rr=read(item);assert len(rr)==size
   table(name,rr)
 identity=[];edges=[];risk=[]
 for a in 'self wrong input M C3 S3 R3 reg flow ddim bridge resreg resflow pyr_ind pyr_ar selected'.split():
  path=P('runs/identity')/(a+'.csv')
  if not path.exists():continue
  values=read(path);assert len(values)==81
  for distance in (0,1,2):
   subset=[x for x in values if int(x['offset_mm'])==distance]
   identity.append(dict(method=a,offset_mm=distance,n=3,**{k:st.mean(float(x['gap']) for x in subset if x['band']==k) for k in ['low','mid','high']}))
  if a not in ['self','wrong']:
   rr=read(path.with_name(a+'_anatomy.csv'));assert len(rr)==3
   edges.append(dict(method=a,n=3,**{k:st.mean(float(x[k]) for x in rr) for k in ['edge_mae','interior_mae','grad_mae','adj_diff_mae','adj_ratio']}))
 for f in sorted(P('runs/identity').glob('risk_*.csv')):
  rr=read(f);assert len(rr)==18
  for region in ['valid','inner']:
   for signal in ['disagreement','input_gradient','output_gradient']:
    subset=[q for q in rr if q['region']==region and q['proxy']==signal]
    assert len(subset)==3
    risk.append(dict(pair=rr[0]['context'],region=region,signal=signal,n=3,**{k:st.mean(float(x[k]) for x in subset) for k in ['precision','lift','mae','flagged_mae','retained_mae']}))
 table('individual_match',identity);table('anatomy',edges);table('disagreement',risk)
 for p in sorted(dest.glob('*.csv')):print(p.name,len(read(p)))
if __name__=='__main__':main()
