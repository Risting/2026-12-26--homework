"""Common architecture and leak-resistant low-input sampler. Run in the work directory."""
from pathlib import Path
import hashlib,json,csv
import torch
from torch import nn
import numpy as np
from kcl_mri.models import UNet
from trial import t,build,batches,optimizer,objective
EXT=Path(__file__).resolve().parents[1]
TEAM=EXT.parent/'subject-fidelity'
REPO=EXT.parents[1]
IDS=tuple('BUPT%03d'%i for i in range(1,11))
ARMS=tuple('MABCDEF')
REAL=('B','D','E','F')
CHANNELS={'M':(0,), 'A':(0,), 'B':(0,), 'C':(0,1,2), 'D':(0,1,2), 'E':(0,1), 'F':(0,2)}
NAMES=('MSSE','FSE','FLAIR')
SRC=Path('runs/main/group-1/M/best.pth')
OUT=Path('runs/loo')
LOCK=Path('provenance/locked.json')
def sha(f):
    h=hashlib.sha256()
    with open(f,'rb') as fp:
        for b in iter(lambda:fp.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def js(f):return json.loads(Path(f).read_text())
def store(f,v):
    f=Path(f);f.parent.mkdir(parents=True,exist_ok=True)
    p=f.with_suffix(f.suffix+'.part')
    p.write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False)+'\n');p.replace(f)
def putcsv(f,rows):
    f=Path(f);f.parent.mkdir(parents=True,exist_ok=True)
    with f.open('w',newline='',encoding='utf-8-sig') as fp:
        w=csv.DictWriter(fp,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def context(x,z,real):
    result=np.repeat(x[:,None],3,axis=1)
    if real:
        idx=np.flatnonzero(np.diff(z)==1)
        result[idx,2]=x[idx+1];result[idx+1,0]=x[idx]
    return result
def inputs(sid,arm):
    # The low-field-only archive deliberately contains neither a registered target nor a high-field mask.
    with np.load(Path('aux')/(sid+'.npz'),allow_pickle=False) as d:
        z=d['z'];x=d['MSSE']
        assert x.shape==(15,256,256) and not {'mask','target','y'}.intersection(d.files)
        if arm=='M':return x[:,None].copy()
        a=np.zeros((len(x),9,256,256),np.float32)
        for i in CHANNELS[arm]:
            a[:,3*i:3*i+3]=context(d[NAMES[i]],z,arm in REAL)
        return a
def label(sid):
    with np.load(Path('bupt-r2/cache/T1')/(sid+'.npz'),allow_pickle=False) as v:
        return v['y'].astype('f4'),v['mask'].astype(bool),v['z']
def training(sid,arm):
    x=inputs(sid,arm);y,m,z=label(sid)
    return np.concatenate([x,y[:,None],m.astype('f4')[:,None]],axis=1)
class Multi(UNet):
    def __init__(self,arm):
        super().__init__()
        self.down[0][0]=nn.Conv2d(9,64,4,2,1,bias=True)
        keep=[i//3 in CHANNELS[arm] for i in range(9)]
        self.register_buffer('active',torch.tensor(keep)[None,:,None,None],persistent=False)
    def forward(self,x):
        # UNet rescales [0,1] to [-1,1]. Inactive channels must be zero *after* that rescaling.
        return super().forward(torch.where(self.active,x,.5))
def network(arm,state,*,init=False,device='cuda'):
    n=build('M') if arm=='M' else Multi(arm)
    if init and arm!='M':
        state=dict(state);w=state['down.0.0.weight']
        first=w.new_zeros((64,9,4,4));first[:,1:2]=w
        state['down.0.0.weight']=first
    n.load_state_dict(state,strict=True)
    return n.to(device,memory_format=torch.channels_last)
@torch.inference_mode()
def predict(net,v,lr=False,device='cuda'):
    net.eval()
    arr=torch.from_numpy(v).to(device)
    if lr:arr=arr.flip(-1)
    pred=torch.cat([net(b) for b in arr.split(4)])[:,0]
    if lr:pred=pred.flip(-1)
    x=pred.cpu().numpy()
    assert np.isfinite(x).all() and x.min()>=0 and x.max()<=1 and x.std()>.001
    return x
def read_weight(f,device='cuda'):
    pack=t.load(Path(f))
    return network(pack['arm'],pack['model'],device=device).eval(),pack
def validate_split(train,test):
    assert len(train)==9 and test not in train and sorted(train+[test])==list(IDS)
def group_csv(path):
    with open(path,encoding='utf-8-sig') as f:return list(csv.DictReader(f))
