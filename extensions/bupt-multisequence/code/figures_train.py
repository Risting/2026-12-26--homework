"""Plots of validation-only source histories and training-only target records."""
from layout import *
from design import SRC,OUT,js
def schematic():
    a=Sheet('先用 KCL 选预训练权重，再在北邮逐人留出','KCL 验证集只用于确定预训练起点。北邮每轮留出一人，其余九人训练，固定第 40 轮生成结果。','训练与验证','06    /    受试者划分',
      '扩展 A 至 F 和 R9 各训练 10 折。另有 10 折单层复核记录。汇报中的单层基线沿用小组原值。')
    a.tx(65,228,'KCL    /    64 mT → 3 T',17,INK,True)
    a.tx(787,228,'北邮    /    0.2 T → 3 T',17,INK,True)
    a.line(735,205,735,762,GRID,1.2)
    for i,c in enumerate([TEAL]*16+[BLUE]*3+[GRID]*4):
        a.rect(65+26*i,281,21,65,c)
    for i,(n,l,c,t) in enumerate([('16','人训练',TEAL,'548 层，学习低场到高场的映射'),('3','人验证',BLUE,'107 层，依据 SSIM 选轮'),('4','人测试',NOTE,'134 层，留给组内原测试')]):
        y=414+i*72
        a.tx(66,y,n,24,c,True);a.tx(136,y,l,16,INK,True);a.tx(271,y,t,15,TEXT)
    a.rect(65,637,601,117,MINT)
    a.tx(88,671,'主线    W 预热  →  单层 U-Net  →  A 至 F',15.5,TEAL,True)
    a.tx(88,721,'补充    R3 残差模型  →  三序列 R9',15.5,TEXT,True)
    x0=886
    for i in range(10):a.tx(x0+60*i+23,273,f'P{i+1:02d}',12,NOTE,True,'center')
    for i in range(10):
        y=297+i*37;a.tx(786,y+14,'第 %d 折'%(i+1),12.5,TEXT)
        for j in range(10):a.rect(x0+60*j,y,47,27,TEAL if i==j else '#B8CCE0')
    for j,(c,n) in enumerate([('#B8CCE0','9 人训练，135 层'),(TEAL,'1 人留出，15 层')]):
        a.rect(887+j*316,709,26,24,c);a.tx(925+j*316,721,n,14,INK,True)
    a.save('06_数据划分与训练流程')
def history():
    a=Sheet('用 KCL 验证集为扩展网络选择起点','扩展实验另行预训练。单层 U-Net 从 10 轮预热权重开始，残差网络 R3 从随机初始化开始。每两轮验证一次。','训练与验证','07    /    KCL 预训练',
       '验证集共 3 人，未查看 KCL 测试结果选轮。实心点为选中的轮次。不同模型的验证分数不能代替北邮的留出评价。')
    d={m:js(SRC.parents[1]/m/'history.json') for m in ['W','M','R3']}
    info={m:js(SRC.parents[1]/m/'done.json') for m in d}
    for j,m in enumerate(['M','R3']):
        color=TEAL if j==0 else WARM;xx=70+j*752
        a.tx(xx,228,'U-Net  ·  扩展实验起点' if not j else '残差网络  ·  R3 三层',16,INK,True)
        a.tx(xx+679,228,f"选中第 {info[m]['epoch']} 轮",15,color,True,'right')
        ax=sty(a.ax(xx+73,285,595,352),True)
        r=[q for q in d[m] if 'ssim' in q]
        ax.plot([q['epoch'] for q in r],[q['ssim'] for q in r],lw=2.2,color=color)
        b=info[m];x,y=b['epoch'],b['scores']['ssim']
        ax.vlines(x,.30,y,color=color,linestyles='dashed',lw=1.3)
        ax.scatter([x],[y],s=84,facecolors=color,edgecolors='white',linewidths=1.5,zorder=4)
        ax.text(x,y+.008,f'{y:.4f}',color=color,weight='bold',ha='center',fontsize=14)
        ax.set_ylim(.31,.511);ax.set_xlim(0,101);ax.set_xticks(np.arange(0,101,20));ax.set_yticks([.32,.36,.40,.44,.48])
        a.tx(xx+75,267,'验证 SSIM',12.5,NOTE);axis_label(ax,'训练轮次')
        a.tx(xx,764,f"实际训练 {info[m]['ran']} 轮     ·     PSNR  {b['scores']['psnr']:.2f} dB     ·     MAE  {b['scores']['mae']:.4f}",14,TEXT)
    a.save('07_KCL验证曲线与选轮')
def train_curves():
    def losses(sid,m):return np.array([v['loss'] for v in js(OUT/m/sid/'history.json')])
    a=Sheet('八种训练条件都按同一预算完成 40 轮','实线为 10 折的训练损失均值，阴影为各折均值上下一个样本标准差。每折 135 个训练位置，每轮 34 次更新。','训练与验证','08    /    北邮微调',
       '图中展示扩展实验的训练损失。首图记录单层复核过程，单层微调成绩取自小组原表。')
    curves={m:np.stack([losses(s,m) for s in IDS]) for m in ALL}
    ymin=min(v.min() for v in curves.values())-.05;ymax=max(v.max() for v in curves.values())+.1
    for i,m in enumerate(ALL):
        x0=66+(i%4)*375;y0=223+(i//4)*303
        c=COL[m];v=curves[m]
        a.tx(x0,y0,'单层训练复核' if m=='M' else m+'    '+LAB[m],14,c,True)
        ax=sty(a.ax(x0+44,y0+42,290,178),True)
        x=np.arange(1,41);p=v.mean(0);b=v.std(axis=0,ddof=1)
        ax.fill_between(x,p-b,p+b,alpha=.16,color=c,lw=0)
        ax.plot(x,p,color=c,lw=2)
        ax.scatter([40],[p[-1]],s=36,facecolors=c,edgecolors='white',zorder=5)
        ax.set_xlim(.5,41);ax.set_ylim(ymin,ymax);ax.set_xticks([1,10,20,30,40]);ax.set_yticks([v for v in range(0,16,2) if ymin<v<ymax])
        ax.tick_params(axis='both',labelsize=10.5,pad=6)
        a.tx(x0+330,y0+18,f'末轮 {p[-1]:.2f}',11,NOTE,False,'right')
    a.save('08_八组训练损失曲线')
def progress(sid,method,main=False):
    root=OUT/method/sid
    meta=js(root/'config.json');t=meta['anchor_train'];assert t!=sid
    caption='单层训练复核' if method=='M' else method
    a=Sheet(f'{caption} 的微调过程，同一训练样本的七次输出',f'展示 {short(t)} 的第 8 层，本折留出 {short(sid)}。所有阶段使用同一张未增强的训练输入，右下角为配准后的 3 T 参考。','训练与验证',
      ('09    /    ' if main else '')+f'{short(sid)} 留出    ·    {caption}',
      '训练集过程图仅用于观察学习过程。所有模型都在第 40 轮结束，留出者的预测和指标另列。')
    h=js(root/'history.json');y=label(t)[0][7]
    with np.load(root/'train_snapshots.npz') as snaps:
        for i,e in enumerate([0,1,5,10,20,30,40,-1]):
            x0=65+i%4*373;y0=236+i//4*307
            im=snaps[f'e{e:02d}'] if e>=0 else y
            a.im(x0+46,y0,257,im)
            a.tx(x0+45,y0-23,'KCL 起点' if e==0 else '3 T 参考' if e==-1 else f'第 {e} 轮',14.5,TEAL if e==40 else INK,True)
            if e>0:a.tx(x0+301,y0-23,"损失 %.3f"%h[e-1]['loss'],12,NOTE,False,'right')
    if main:a.save('09_D训练过程与参考')
    else:a.save(f'{short(sid)}_{method}_训练过程',PANEL/'02_训练快照',False,116)
def main():
    schematic();history()
    if len(sys.argv)>1 and sys.argv[1]=='pre':return
    train_curves();progress(IDS[0],'D',True)
    for s in IDS:
        for m in ALL:progress(s,m)
if __name__=='__main__':main()
