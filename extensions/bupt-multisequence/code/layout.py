"""Common print layout for quantitative plots and anonymised comparison plates."""
from pathlib import Path
import os,sys,json,csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import matplotlib.colors as mc
from matplotlib.patches import Rectangle,FancyArrowPatch
from matplotlib.lines import Line2D
from matplotlib import colormaps
from scipy.ndimage import binary_erosion,gaussian_filter
from fontTools.ttLib import TTFont
from PIL import Image
from design import IDS,ARMS,group_csv,js,label,EXT,TEAM
from freeze import ALL,RES,TAB,PRED,METHODS
from summarize import METRICS
BASE=Path(os.environ.get('DELIVERY',str(EXT.parents[2]/'北邮小组实验'))).resolve()
SLIDES=BASE/'01_汇报与报告';FIG=BASE/'02_汇报主图';PANEL=BASE/'03_逐人图';DATA=BASE/'04_数据表'
RECORD=BASE/'05_过程记录';CODE=BASE/'06_复现与推断';WEIGHT=BASE/'07_权重与预测'
QA=Path('qa');TEMP=Path('local')
for d in [SLIDES,FIG,PANEL,DATA,RECORD,CODE,WEIGHT,QA,TEMP]:d.mkdir(exist_ok=True,parents=True)
for w in ['Regular','Bold']:
    path=TEMP/f'CN-{w}.otf'
    ttc=Path('/usr/share/fonts/opentype/noto')/f'NotoSansCJK-{w}.ttc'
    if ttc.exists() and not path.exists():TTFont(ttc,fontNumber=2).save(path)
    if path.exists():fm.fontManager.addfont(str(path))
CN='Noto Sans CJK SC'
matplotlib.rcParams.update({'font.sans-serif':[CN,'DejaVu Sans'],'font.family':'sans-serif','font.size':14,'axes.unicode_minus':False,
    'svg.fonttype':'path','pdf.fonttype':42,'ps.fonttype':42,'savefig.facecolor':'white','pdf.compression':6,'axes.formatter.useoffset':False})
INK='#102E40';TEXT='#35546A';NOTE='#546E81';MUTED='#7892A7';GRID='#DCE6EC';PALE='#F0F5F8';TEAL='#007367';MINT='#E5F4F1'
BLUE='#276299';SKY='#729CC0';ICE='#DFEDF8';WARM='#B24F27';SUN='#F3BC5D';SAND='#FCF0E6';RED='#A63E32';VIO='#6555A4'
COL={'input':MUTED,'zero':'#91A8BD','M':'#4D6475','A':'#7F91A0','B':BLUE,'C':'#67A8A0','D':TEAL,'E':'#8F612D','F':VIO,
     'Dflip':'#2F9182','mix4':'#487AA8','mix8':'#3E668B','R9':WARM,'R9flip':'#A86131','H2':'#856496','H4':'#773D78'}
LAB={'input':'低场 T1','zero':'KCL 直接推断','M':'单层 T1','A':'T1 重复中心层','B':'T1 三层','C':'三序列重复中心层',
     'D':'三序列各三层','E':'T1 ＋ T2','F':'T1 ＋ FLAIR','Dflip':'D 翻转均值','mix4':'四模型均值','mix8':'四模型含翻转',
     'R9':'三序列残差网络','R9flip':'R9 翻转均值','H2':'双路均值','H4':'双路含翻转'}
def short(s):return f"P{int(s[-3:]):02d}"
def rows(name):return group_csv(TAB/(name+'.csv'))
def num(r,k):return float(r[k])
def aux(sid,key):
    with np.load('aux/'+sid+'.npz') as f:return f[key]
def pred(sid,m):return np.load(PRED/sid/(m+'.npy'),mmap_mode='r')
def errors(sid,m):return np.load(RES/'maps'/sid/(m+'_abs.npy'),mmap_mode='r')
def grey(x):return np.repeat(np.clip(np.asarray(x),0,1)[...,None],3,axis=-1)
def rgb(c):return np.array(mc.to_rgb(c))
def normim(a):return Image.fromarray(np.rint(255*np.clip(a,0,1)).astype('uint8'))
def boundaries(a,mask,color=SUN,it=1):
    b=grey(a) if a.ndim==2 else a.copy()
    edge=mask&~binary_erosion(mask,iterations=it)
    b[edge]=rgb(color)
    return b
def mix(a,b):
    # Coincident structures appear grey, mismatches have a teal or red cast.
    a=np.clip(a,0,1);b=np.clip(b,0,1)
    return np.stack([b,a,.82*a+.18*b],-1)
def support_tint(x,m,alpha=.45,color=TEAL):
    a=grey(x)
    a[m]=(1-alpha)*a[m]+alpha*rgb(color)
    return a
def points(a):
    return np.asarray(a)
def box(x,y,w,h):return [x/1600,1-(y+h)/900,w/1600,h/900]
def sty(ax,ygrid=False):
    ax.spines[['top','right','left','bottom']].set_visible(False)
    ax.tick_params(axis='both',length=0,pad=9,colors=TEXT,labelsize=12.5)
    ax.set_axisbelow(True)
    if ygrid:ax.grid(axis='y',color=GRID,lw=.9,zorder=0)
    return ax
def axis_label(ax,x='',y=''):
    ax.set_xlabel(x,color=TEXT,fontsize=13,labelpad=10);ax.set_ylabel(y,color=TEXT,fontsize=13,labelpad=12)
def nice_stat(x,key):return f'{x:.2f}' if key=='psnr' else f'{x:.4f}'
class Sheet:
    def __init__(self,title,subtitle,part,tag='',footer='',section=True):
        self.f=plt.figure(figsize=(16,9),dpi=100,facecolor='white')
        self.check=[]
        if section:
            self.tx(65,46,'北邮 0.2 T → 3 T     /     '+part,13,TEAL,True)
            self.tx(1535,46,tag,12,NOTE,True,'right')
            self.tx(63,105,title,26,INK,True)
            self.tx(65,158,subtitle,15,TEXT)
            self.line(65,822,1535,822,GRID,1)
            self.tx(65,857,footer,11.5,NOTE)
            self.tx(1535,857,'公开配对数据     /     课程实验',11.5,NOTE,False,'right')
    def tx(self,x,y,t,s=14,c=INK,bold=False,ha='left',**kw):
        ob=self.f.text(x/1600,1-y/900,t,ha=ha,va='center',fontsize=s,color=c,weight='bold' if bold else 'normal',
                    fontfamily=CN,transform=self.f.transFigure,**kw)
        self.check.append(ob);return ob
    def line(self,x,y,x2,y2,color=GRID,lw=.8,**kw):
        self.f.add_artist(Line2D([x/1600,x2/1600],[1-y/900,1-y2/900],transform=self.f.transFigure,
                              color=color,linewidth=lw,**kw))
    def rect(self,x,y,w,h,c=PALE,edge='none',lw=.8,z=-1):
        self.f.add_artist(Rectangle((x/1600,1-(y+h)/900),w/1600,h/900,facecolor=c,edgecolor=edge,
                                    linewidth=lw,transform=self.f.transFigure,zorder=z))
    def ax(self,x,y,w,h):return self.f.add_axes(box(x,y,w,h))
    def im(self,x,y,w,data,label=None,caption=None,cmap='gray',low=0,high=1,h=None,s=14,lc=INK):
        h=w if h is None else h
        a=self.ax(x,y,w,h);a.set_axis_off()
        a.imshow(data,interpolation='nearest',cmap=cmap,vmin=low,vmax=high,aspect='equal')
        if label:self.tx(x+w/2,y-24,label,s,lc,True,'center')
        if caption:self.tx(x+w/2,y+h+24,caption,s-1,NOTE,False,'center')
        return a
    def bar(self,x,y,w,cmap='magma',vmin=0,vmax=.4,labels=('0','0.2','≥0.4')):
        a=self.ax(x,y,w,13)
        a.imshow(np.linspace(vmin,vmax,256)[None],cmap=cmap,vmin=vmin,vmax=vmax,aspect='auto');a.axis('off')
        for i,t in enumerate(labels):self.tx(x+w*i/(len(labels)-1),y+33,t,11,NOTE,False,('left' if i==0 else 'right' if i==len(labels)-1 else 'center'))
    def save(self,name,folder=FIG,vector=True,dpi=160):
        folder.mkdir(exist_ok=True,parents=True)
        self.f.canvas.draw();renderer=self.f.canvas.get_renderer()
        for ob in self.check:
            a=ob.get_window_extent(renderer)
            if a.x0<0 or a.x1>1600 or a.y0<0 or a.y1>900:raise ValueError((name,ob.get_text(),a))
        self.f.savefig(folder/(name+'.png'),dpi=dpi)
        if vector:
            v=folder/'矢量版';v.mkdir(exist_ok=True)
            self.f.savefig(v/(name+'.pdf'),dpi=185,metadata={'Creator':'跨场强 MRI 课程实验','Title':name})
            self.f.savefig(v/(name+'.svg'),dpi=160)
        plt.close(self.f)
        print('Figure',name,flush=True)
