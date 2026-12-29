"""Run one fold from preprocessed low-field channels. No target, reference mask or data loader is required."""
import argparse
from pathlib import Path
import sys,hashlib,json
import numpy as np
import torch
from torch import nn
HERE=Path(__file__).resolve().parent
if (HERE/'upstream').exists():
    sys.path.insert(0,str(HERE/'upstream'))
else:
    REPO=HERE.parents[2]
    sys.path[:0]=[str(REPO/'src'),str(REPO/'extensions/subject-fidelity/code')]
from kcl_mri.models import UNet
from models import Restore
SEQUENCES={'M':(0,),'A':(0,),'B':(0,),'C':(0,1,2),'D':(0,1,2),'E':(0,1),'F':(0,2),'R9':(1,0,2)}
def digest(f):
    with open(f,'rb') as h:
        d=hashlib.sha256()
        for t in iter(lambda:h.read(1048576),b''):d.update(t)
    return d.hexdigest()
def channels(f,arm):
    required=('MSSE','FSE','FLAIR')
    with np.load(f,allow_pickle=False) as data:
        if {'mask','y','ref','target','GE'}&set(data.files):raise ValueError('Only low field arrays are accepted')
        z=data['z'].astype('i4');x=data['MSSE']
        if x.shape!=(len(z),256,256) or len(z)<1 or np.any(np.diff(z)<=0):raise ValueError('Grid error')
        if arm=='M':
            if not np.isfinite(x).all() or x.min()<0 or x.max()>1:raise ValueError('Expected normalized low-field T1')
            return np.ascontiguousarray(x[:,None],dtype='f4')
        # Inactive channels must be 0 after UNet maps [0,1] to [-1,1].
        a=np.full((len(z),9,256,256),.5,'f4')
        adj=np.flatnonzero(np.diff(z)==1)
        for j,src in enumerate(SEQUENCES[arm]):
            off=3*(j if arm=='R9' else src)
            v=data[required[src]]
            if v.shape!=x.shape or not np.isfinite(v).all() or v.min()<0 or v.max()>1:raise ValueError('Invalid low-field input')
            a[:,off:off+3]=v[:,None]
            if arm not in ('A','C'):
                a[adj,off+2]=v[adj+1];a[adj+1,off]=v[adj]
    return a
def load_model(path,device):
    obj=torch.load(path,weights_only=True,map_location='cpu')
    k=obj['arm'];s=obj['holdout']
    assert s not in obj['train'] and len(set(obj['train']))==9 and obj['epochs']==40
    if k=='R9':net=Restore(9,False)
    else:
        net=UNet()
        if k!='M':net.down[0][0]=nn.Conv2d(9,64,4,2,1,bias=True)
    net.load_state_dict(obj['model'],strict=True)
    return net.to(device,memory_format=torch.channels_last).eval(),k,s
@torch.inference_mode()
def replay(inp,weights,device,flip):
    values=[];seen=[];held=None
    for path in weights:
        net,k,s=load_model(path,device)
        if held is not None and s!=held:raise ValueError('Cross-fold ensembles are forbidden')
        if k in seen:raise ValueError('Duplicate member')
        held=s;seen.append(k)
        x=torch.from_numpy(channels(inp,k)).to(device)
        def apply(v):return torch.cat([net(q) for q in v.split(4)])[:,0]
        values.append(apply(x).cpu().numpy())
        if flip:values.append(apply(x.flip(-1)).flip(-1).cpu().numpy())
        del net,x
    y=np.mean(np.stack(values),axis=0,dtype=np.float64).astype('f4')
    assert np.isfinite(y).all() and y.min()>=0 and y.max()<=1
    return y,dict(holdout=held,models=seen,flip=bool(flip),views=len(values),shape=list(y.shape),device=device)
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=HERE/'low.npz')
    parser.add_argument('--weights',type=Path,nargs='+',default=[HERE/'D.pth',HERE/'R9.pth'])
    parser.add_argument('--output',type=Path,default=Path('replayed_H4.npy'))
    parser.add_argument('--device',choices=['cuda','cpu'],default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--no-flip',action='store_true',help='One ordinary forward pass per supplied model')
    parser.add_argument('--expected',type=Path,help='Only compare after generation. This is a stored prediction, never a 3 T scan.')
    a=parser.parse_args();torch.set_num_threads(2)
    if a.output.suffix!='.npy':parser.error('Use an output path ending in .npy')
    if a.output.resolve() in {p.resolve() for p in (a.input,*a.weights,a.expected) if p}:parser.error('Output conflicts with an input file')
    test=HERE/'demo.json';rec=json.loads(test.read_text()) if test.exists() else None
    if rec and a.input.resolve()==(HERE/'low.npz').resolve():
        assert digest(a.input)==rec['sha256']['low.npz']
        for path in a.weights:
            if path.name not in rec['sha256'] or digest(path)!=rec['sha256'][path.name]:raise ValueError('Wrong checkpoint for this participant')
    p,r=replay(a.input,a.weights,a.device,not a.no_flip)
    a.output.parent.mkdir(parents=True,exist_ok=True);np.save(a.output,p)
    r['output_sha256']=digest(a.output)
    if a.expected is not None:
        expected=np.load(a.expected,allow_pickle=False);assert expected.shape==p.shape
        diff=np.abs(p-expected);r.update(max_abs=float(diff.max()),mean_abs=float(diff.mean()))
    a.output.with_suffix('.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
if __name__=='__main__':main()
