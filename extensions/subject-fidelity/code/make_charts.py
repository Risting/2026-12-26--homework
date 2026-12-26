"""Data-only vector graphics. No images or identifying values are read."""
import csv,html,math
from pathlib import Path as P
from xml.etree import ElementTree
base=P('..')
out=base/'figures';out.mkdir(exist_ok=True)
ink='#132D42';muted='#46647B';teal='#00796D';blue='#406BA0';sand='#A15B21';light='#E5EEEF'
def rows(name):return list(csv.DictReader((base/'tables'/(name+'.csv')).open()))
def tag(s):svg.append(s)
def text(x,y,s,size=22,color=ink,anchor='start',weight=400):
 tag(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}" font-weight="{weight}">{html.escape(str(s))}</text>')
def line(x,y,a,b,color=light,width=2):
 tag(f'<line x1="{x}" y1="{y}" x2="{a}" y2="{b}" stroke="{color}" stroke-width="{width}" stroke-linecap="round"/>')
def dot(x,y,r,c):tag(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{c}"/>')
def start(title,subtitle):
 global svg
 svg=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1160 680" width="1160" height="680" role="img">',f'<title>{html.escape(title)}</title>','<rect width="1160" height="680" fill="#FAFCFC"/>','<g font-family="Noto Sans CJK SC, Microsoft YaHei, PingFang SC, sans-serif">']
 text(50,65,title,35,ink,weight=700);text(50,112,subtitle,22,muted)
def finish(name,foot):
 line(50,606,1110,606);text(50,649,foot,19,muted)
 tag('</g></svg>');src='\n'.join(svg)
 ElementTree.fromstring(src);assert 'nan' not in src and 'inf' not in src
 (out/(name+'.svg')).write_text(src)
def validation():
 v={r['arm']:float(r['ssim']) for r in rows('validation_candidates')}
 start('真实邻层带来增益，等权融合进一步改善','KCL 验证集 · 3 人平均 SSIM，越高越好。每个点代表一种训练方案。')
 x=lambda a:320+(a-.43)*10000
 for i in range(8):
  a=.43+i*.01;line(x(a),173,x(a),583);text(x(a),161,f'{a:.2f}',18,muted,'middle')
 names=[('M','单层 U-Net'),('C3','重复中心层'),('S3','真实邻层 U-Net'),('reg','直接回归'),('flow','条件流'),('resreg','粗重建后回归'),('resflow','残差流'),('pyr_ind','独立多尺度流'),('pyr_ar','自回归多尺度流'),('S3_50_resreg','邻层与残差回归融合')]
 for i,(a,s) in enumerate(names):
  y=193+42*i;c=teal if a in ('S3','S3_50_resreg') else blue
  text(50,y+7,s,21,ink);line(320,y,x(v[a]),y,c,3);dot(x(v[a]),y,7,c);text(x(v[a])+18,y+7,f'{v[a]:.4f}',20,c,weight=700)
 finish('validation','横轴从 0.43 起。仅展示部分方案，完整候选及逐项指标见验证汇总表。')
def specificity():
 r=rows('individual_match')
 start('高频个体匹配对轻微错位敏感','KCL 验证集 · 本人 3T 与其他两人 3T 的高频相关系数之差，按受试者平均')
 y=lambda a:545-a*1340
 for j in range(6):
  v=j*.05;line(133,y(v),795,y(v));text(112,y(v)+7,f'{v:.2f}',20,muted,'end')
 for i in range(3):text(170+295*i,583,str(i)+' mm',21,ink,'middle')
 for name,label,c,ylab in [('selected','所选融合',teal,234),('S3','真实邻层',blue,285),('input','低场输入',sand,336)]:
  v=[float(next(a['high'] for a in r if a['method']==name and int(a['offset_mm'])==i)) for i in range(3)]
  for i in range(2):line(170+i*295,y(v[i]),465+i*295,y(v[i+1]),c,4)
  for i,z in enumerate(v):
   dot(170+i*295,y(z),7,c)
   text(170+i*295,y(z)+(29 if name=='S3' else -15),f'{z:.3f}',19,c,'middle',600)
  line(850,ylab,894,ylab,c,4);dot(872,ylab,6,c);text(910,ylab+8,label,21,ink)
 finish('specificity','位移为四个面内方向的均值。相关差同时受头位和配准影响，不能换算成解剖细节恢复百分比。')
def transfer():
 t={r['method']:r for r in rows('transfer')}
 start('从 64 mT 迁移到 0.2 T，需要在目标域微调','北邮 10 人逐人留一 · 每折 9 人训练，1 人评估。从头训练和微调均为 40 轮。')
 for j,(key,title,top) in enumerate([('ssim','SSIM ↑',.65),('mae','MAE ↓',.17),('psnr','PSNR ↑，dB',21)]):
  x=70+368*j;text(x,186,title,25,ink,weight=700)
  line(x,502,x+295,502,muted)
  for i,(label,name,c) in enumerate([('直接','zero',muted),('从头','scratch',blue),('微调','adapt',teal)]):
   v=float(t[name][key]);h=v/top*269;left=x+15+96*i
   tag(f'<rect x="{left}" y="{502-h}" width="70" height="{h}" rx="3" fill="{c}"/>')
   text(left+35,489-h,format(v,'.2f' if j==2 else '.4f'),20,c,'middle',700)
   text(left+35,539,label,20,ink,'middle')
 finish('transfer','微调相对从头训练的 SSIM 平均提高 0.0407，10 人中有 9 人改善。各折训练集有重叠。')
if __name__=='__main__':
 validation();specificity();transfer()
 print('verified',len(list(out.glob('*.svg'))),'SVG figures')
