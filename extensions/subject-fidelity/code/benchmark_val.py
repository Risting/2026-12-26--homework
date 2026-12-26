"""Warm up and time the regressors on the same device used for generative sampling."""
import json,os,socket,fcntl,time
from pathlib import Path as P
import torch
import numpy as np
from sampler_eval import cases,cost,ROOT,run,ARMS
from trial import t,build,atomic,subject_metrics
from individual import export

@torch.inference_mode()
def regression(dest):
 mark=dest/'reference.json'
 if mark.exists():return
 items=list(cases());rows=[]
 for arm in ['M','C3','S3','R3']:
  p=P('runs/main/group-2')/arm
  assert (p/'done.json').exists()
  net=t.network(build(arm)).eval();net.load_state_dict(t.load(p/'best.pth'))
  for sid,x,truth,mask,_ in items:
   low=x[:,:3].contiguous()
   if arm=='C3':low=low[:,1:2].repeat(1,3,1,1)
   if arm=='M':low=low[:,1:2].contiguous()
   net(low[:4])
   pred,ms=cost(lambda:torch.cat([net(b) for b in low.split(4)]))
   p0=pred[:,0].cpu().numpy()
   original=np.load(p/(sid+'.npy'))
   delta=np.abs(p0-original)
   native=json.loads((p/'config.json').read_text())['torch']==str(torch.__version__)
   # Across cuDNN versions also measure background drift, but gate using the evaluated region.
   prev=subject_metrics(original,truth,mask)
   current=subject_metrics(p0,truth,mask)
   assert np.isfinite(delta).all() and (delta.mean() if native else delta[mask].mean())<.0001,(arm,sid,delta.mean())
   assert abs(prev['ssim']-current['ssim'])<.00005 and abs(prev['mae']-current['mae'])<.00001
   assert abs(prev['psnr']-current['psnr'])<.001 and delta.max()<.005
   rows.append(dict(arm=arm,subject=sid,nfe=1,layers=len(x),total_ms=ms,mean_abs_diff=float(delta.mean()),max_abs_diff=float(delta.max()),inside_diff=float(delta[mask].mean()),delta_ssim=current["ssim"]-prev["ssim"]))
  del net
 export(dest/'reference.csv',rows)
 atomic(mark,dict(rows=len(rows),version=str(torch.__version__),gpu=torch.cuda.get_device_name()))
 print('reference timings',len(rows))

def main():
 torch.cuda.set_per_process_memory_fraction(.15)
 dest=ROOT/'sampling';dest.mkdir(parents=True,exist_ok=True)
 lock=open(dest/'benchmark.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 print(time.ctime(),os.environ.get('RUN_GROUP','group-1'),os.getenv('CUDA_VISIBLE_DEVICES'),torch.__version__)
 regression(dest)
 run(ARMS)
 print('all validation sampling done',time.ctime())
if __name__=='__main__': main()
