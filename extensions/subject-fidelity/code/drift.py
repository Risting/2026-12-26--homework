"""Check inference replay on native and alternate torch environments, validation only."""
import torch,numpy as np,json,sys,socket
from pathlib import Path as P
from trial import t,build,read,subject_metrics
from individual import export
from sampler_eval import draw
from dynamics import Field,COARSE
from select_val import folder,EXT

@torch.inference_mode()
def main():
 torch.cuda.set_per_process_memory_fraction(.15)
 print(torch.__version__,torch.backends.cudnn.version(),torch.backends.cudnn.allow_tf32,torch.backends.cuda.matmul.allow_tf32)
 split=t.get_split()
 ids=split['val'];data={s:read('S3',s) for s in ids}
 rows=[]
 for arm in sys.argv[1:]:
  net=t.network(Field() if arm in EXT else build(arm)).eval()
  p=folder(arm);net.load_state_dict(t.load(p/'best.pth'))
  source=json.loads((p/'config.json').read_text())['torch']
  for j,s in enumerate(ids):
   a=data[s]
   x=torch.from_numpy(a[:,:3]).cuda()
   if arm in COARSE:
    c=np.load('runs/extend/coarse/4/'+s+'.npy')
    x=torch.cat([x,torch.from_numpy(c[:,None]).cuda()],1)
   if arm in EXT:
    y=draw(net,x,arm,1 if arm.endswith('reg') else 4,373+j,False)
   else:y=torch.cat([net(b) for b in x.split(4)])
   y=y[:,0].cpu().numpy()
   ref=np.load(p/(s+'.npy'))
   diff=np.abs(y-ref);m=a[:,-1]>0;truth=a[:,-2]
   metrics=subject_metrics(y,truth,m);base=subject_metrics(ref,truth,m)
   row=dict(method=arm,subject=s,native=source==str(torch.__version__),all_mean=float(diff.mean()),inside=float(diff[m].mean()),outside=float(diff[~m].mean()),max=float(diff.max()),**{k:metrics[k]-base[k] for k in base})
   print(arm,j,row['native'],*(round(row[k],8) for k in ('all_mean','inside','outside','max','ssim','mae','psnr')))
   rows.append(row)
  del net
 export(P('runs/extend')/('drift-'+str(torch.__version__).split('+')[0]+'.csv'),rows)
if __name__=='__main__':main()
