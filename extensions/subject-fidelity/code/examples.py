"""Create a PRIVATE comparison sheet from saved predictions, with no new inference."""
import csv
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw,ImageFont
root=Path('runs/final')
def build():
 if not (root/'audit.ok').exists():raise RuntimeError('Run and review the final audit first')
 with (root/'failures.csv').open() as f:rows=sorted(csv.DictReader(f),key=lambda r:float(r['delta']))
 out=Image.new('RGB',(1616,722),'white')
 draw=ImageDraw.Draw(out)
 try:font=ImageFont.truetype('DejaVuSans.ttf',19)
 except OSError:font=ImageFont.load_default()
 def label(x,y,t):draw.text((x,y),t,font=font,fill='#142E40')
 for j,name in enumerate(['64 mT input','3 T reference','S3','50:50 fusion','S3 error','Fusion error']):label(18+264*j,8,name)
 for i,row in enumerate([rows[-1],rows[0]]):
  sid=row['subject'];y0=46+i*312
  with np.load(Path('prep/cache/T1')/(sid+'.npz')) as d:
   x,y,m=d['x'],d['y'],d['mask'].astype(bool)
  k=len(x)//2
  pred=[np.load(root/'test'/a/(sid+'.npy'))[k] for a in ('S3','selected')]
  for j,img in enumerate([x[k],y[k],*pred,*[np.abs(a-y[k])*m[k]/.4 for a in pred]]):
   assert img.shape==(256,256) and np.isfinite(img).all()
   out.paste(Image.fromarray(np.uint8(np.clip(img,0,1)*255)),(18+j*264,y0))
  label(18,y0+265,'Case %d  |  Middle slice  |  Whole-volume fusion minus S3 SSIM: %+.4f'%(i+1,float(row['delta'])))
 label(18,678,'Images: [0,1]. Absolute error: black = 0, white >= 0.40, outside mask black. Extremes selected by SSIM difference.')
 out.save(root/'examples-private.png')
 print('Generated local comparison sheet',out.size)
if __name__=='__main__':build()
