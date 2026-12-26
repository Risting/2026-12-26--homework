"""Offline numerical audit. No GPU, data downloads or third-party imports."""
import csv,json,math
from pathlib import Path
from statistics import mean
from functools import lru_cache
root=Path(__file__).resolve().parent
metrics=('ssim','mae','psnr')
@lru_cache(None)
def rows(name,folder='raw'):
 with (root/folder/(name+'.csv')).open() as f:return list(csv.DictReader(f))
def require(ok,*why):
 if not ok:raise ValueError(why)
def match(src,**criteria):
 return [r for r in rows(src) if all(r[k]==str(v) for k,v in criteria.items())]
def avg(rs,k):return mean(float(r[k]) for r in rs)
def close(a,b,*label):
 require(math.isclose(float(a),float(b),rel_tol=0,abs_tol=5.01e-7),*label,a,b)
def evaluate(t,r):
 def by(src,*keys):return match(src,**{k:r[k] for k in keys})
 def check(rs,fields=metrics,prefix='',n=3):
  require(len(rs)==n,t,r,len(rs))
  if 'case' in rs[0]:require(len(set(x['case'] for x in rs))==n,t,r)
  if 'n' in r:close(r['n'],n,t)
  for k in fields:close(r[k],avg(rs,prefix+k),t,k,r)
 if t=='test':
  v=by('test','arm');check(v,metrics+tuple('vs_S3_'+k for k in metrics),n=4)
  close(r['ssim_wins'],sum(float(x['vs_S3_ssim'])>0 for x in v),t)
  for x in v:
   base,=match('test',arm='S3',case=x['case'])
   for k in metrics:close(x['vs_S3_'+k],float(x[k])-float(base[k]),t,k)
 elif t=='transfer':
  check(rows('transfer'),prefix=r['method']+'_',n=10)
  for x in rows('transfer'):
   for k in metrics:close(x['diff_'+k],float(x['adapt_'+k])-float(x['scratch_'+k]),t,k)
 elif t=='external_processed':check(by('external','region','method'),n=11)
 elif t=='validation_baselines':
  b,=by('checkpoints','group','arm')
  for k in ['selected_epoch','epochs']:close(r[k],b[k],t,k)
  check(match('validation_epochs',group=r['group'],arm=r['arm'],epoch=b['selected_epoch']))
 elif t=='validation_candidates':
  v=by('validation','arm');check(v)
  require(all(x['reference']==r['reference'] for x in v),t)
  close(r['delta_ssim'],avg(v,'diff_ssim'),t)
  close(r['wins'],sum(float(x['diff_ssim'])>0 for x in v),t)
 elif t=='sampling':
  v=by('sampling','arm','solver','steps','draws')
  if not v:
   v=by('timing','arm');check(by('validation','arm'))
   require(r['solver']=='direct' and r['steps']==r['draws']=='1',r)
  else:check(v)
  require(len(v)==3 and sum(int(x['layers']) for x in v)==107 and all(x['nfe']==r['nfe'] for x in v),r)
  close(r['ms_per_slice'],sum(float(x['total_ms']) for x in v)/107,t)
 elif t=='pyramid':check(by('pyramid','arm','level','previous'))
 elif t=='individual_match':
  v=by('bands','method','offset_mm')
  require(len(v)==(9 if int(r['offset_mm'])==0 else 36) and len(set(x['case'] for x in v))==int(r['n'])==3,t)
  for band in ('low','mid','high'):close(r[band],avg([x for x in v if x['band']==band],'gap'),t,band)
 elif t=='anatomy':check(by('anatomy','method'),list(r)[2:])
 elif t=='disagreement':check(match('disagreement',context=r['pair'],region=r['region'],proxy=r['signal']),list(r)[4:])
 elif t=='displacement':
  v=match('displacement',analysis=r['arm'],setting='opposed' if float(r['opposite_mm']) else 'matched')
  require(len(v)==12 and len(set(x['case'] for x in v))==int(r['n'])==3,t)
  for k in metrics:close(r[k],avg(v,k),t,k)
 else:raise KeyError(t)
def main():
 counts=dict(test=16,transfer=4,external_processed=6,validation_baselines=14,validation_candidates=18,sampling=43,pyramid=9,individual_match=48,anatomy=14,disagreement=30,displacement=4)
 for t,n in counts.items():
  table=rows(t,'tables');require(len(table)==n,t,len(table))
  for r in table:evaluate(t,r)
  print('PASS',t,n)
 for b in rows('checkpoints'):
  g=dict(group=b['group'],arm=b['arm'])
  require(len(match('epochs',**g))==int(b['epochs']),b)
  v=match('validation_epochs',epoch=b['selected_epoch'],**g)
  require(len(v)==3,b)
  for k in metrics:close(avg(v,k),b[k],g,k)
 selection=json.loads((root/'raw/selection.json').read_text())['selection']
 val=rows('validation_candidates','tables')
 best=max(val,key=lambda r:(float(r['ssim']),-float(r['mae'])))
 require(best['arm']==selection['choice'] and int(best['wins'])>=2 and float(best['delta_ssim'])>=.001,best)
 for src,n in dict(test=64,transfer=10,validation=54,sampling=117,coarse_losses=280,transfer_losses=800).items():require(len(rows(src))==n,src)
 gain=sum(float(x['diff_ssim'])>0 for x in rows('transfer'))
 wins=sum(float(x['vs_S3_ssim'])<0 for x in match('test',arm='C3'))
 require(gain==9 and wins==4 and len(rows('files','data'))==88,(gain,wins))
 print('Verified',sum(counts.values()),'rows in',len(counts),'tables. Selection:',best['arm'],'Neighbor wins:',wins,'Transfer wins:',gain)
if __name__=='__main__':main()
