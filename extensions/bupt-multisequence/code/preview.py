"""Local visual QA. Convert PDF pages to a small review sheet without changing source pages."""
from PIL import Image,ImageDraw
from pathlib import Path
import sys,fitz,math
def make(inputs,out,cols=3,width=380):
    imgs=[]
    for p in inputs:
        if p.suffix=='.pdf':
            d=fitz.open(p)
            for i,page in enumerate(d):
                t=page.get_pixmap(matrix=fitz.Matrix(width/page.rect.width,width/page.rect.width))
                imgs.append(Image.frombytes('RGB',[t.width,t.height],t.samples))
            d.close()
        else:
            im=Image.open(p);im.thumbnail((width,round(width*1.5)));imgs.append(im.convert('RGB'))
    h=max(v.height for v in imgs)
    canvas=Image.new('RGB',(cols*(width+12)+6,math.ceil(len(imgs)/cols)*(h+12)+6),'#cfdae1')
    for j,im in enumerate(imgs):canvas.paste(im,(9+j%cols*(width+12),9+j//cols*(h+12)))
    canvas.save(out);print(out,len(imgs))
if __name__=='__main__':
    make([Path(f) for f in sys.argv[4:]],Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]))
