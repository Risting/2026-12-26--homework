"""Subject-level masked MRI evaluation, dynamic range 1.0."""
import numpy as np
import torch
from torch.nn import functional as F

@torch.inference_mode()
def subject_metrics(pred, target, mask):
    """Volume-wise MAE/PSNR, SSIM over fully covered 11x11 Gaussian windows."""
    if pred.shape != target.shape or pred.shape != mask.shape or pred.ndim != 3:
        raise ValueError("Expected paired arrays with shape (slices,height,width)")
    mask = mask.astype(bool)
    if not mask.any() or not np.isfinite(pred).all() or not np.isfinite(target).all():
        raise ValueError("Invalid evaluation data")
    diff = pred[mask].astype(np.float64) - target[mask]
    mse = np.mean(diff**2)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    radius = torch.arange(-5,6, dtype=torch.float32, device=device)
    g = torch.softmax(-0.5 * (radius / 1.5)**2, dim=0)
    kernel = torch.outer(g,g)[None,None]
    total = torch.zeros(2,dtype=torch.float64,device=device)
    for i in range(0,len(pred),8):
        x,y,m = [torch.as_tensor(np.ascontiguousarray(a[i:i+8]),device=device,dtype=torch.float32)[:,None]
                 for a in (pred, target, mask)]
        vals = torch.cat([x,y,x*x,y*y,x*y])
        a,b,c,d,e = F.conv2d(vals,kernel).chunk(5)
        vx,vy = (c-a*a).clamp_min(0), (d-b*b).clamp_min(0)
        s = ((2*a*b+.0001)*(2*(e-a*b)+.0009))/((a*a+b*b+.0001)*(vx+vy+.0009))
        valid = F.max_pool2d(1-m,11,1)==0
        total[0] += s.masked_fill(~valid,0).sum(dtype=torch.float64)
        total[1] += valid.sum()
    ss,count = total.tolist()
    if not count:
        raise ValueError("Empty SSIM region")
    return dict(ssim=ss/count,mae=float(np.abs(diff).mean()),
                psnr=float(-10*np.log10(mse)) if mse else float("inf"))
