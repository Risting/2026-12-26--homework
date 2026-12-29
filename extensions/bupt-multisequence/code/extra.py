"""Evidence for the prespecified H2−D contrast and separate low-only foreground display copies."""
from insights import *
from design import putcsv,sha
import nibabel as nib
def two():
    v=vector('H2-D')
    a=Sheet('两路原向等权融合，10 人的 SSIM 都比 D 高',f"H2 将 D 与 R9 的输出取平均。平均配对差为 {signed(v.mean())}，95% 描述区间为 {ci('H2-D')}。",'补充实验','25    /    H2 − D',
       'H2 是预先列出的补充对照。H4 是预先指定的增强候选。最高观测分数不构成独立测试集上的模型选择证据。')
    a.tx(65,223,'每位受试者的 SSIM 变化',16,INK,True)
    ax=sty(a.ax(143,266,651,451));ax.grid(axis='x',color=GRID)
    ax.set_xlim(0,.022);ax.set_ylim(9.5,-.5)
    for i,val in enumerate(v):
        ax.plot([0,val],[i,i],lw=2.4,color='#9BC8C0')
        ax.scatter([val],[i],s=62,color=TEAL,zorder=5)
        ax.text(val+.00065,i,f'{val:+.4f}',ha='left',va='center',color=TEAL,weight='bold',fontsize=12)
    ax.set_yticks(range(10),[short(s) for s in IDS]);ax.set_xticks([0,.005,.010,.015,.020])
    a.line(852,210,852,772)
    for j,(label,x) in enumerate([('指标',904),('D',1268),('H2',1518)]):
        a.tx(x,226,label,14,NOTE,True,'left' if not j else 'right')
    a.line(902,262,1525,262,INK,1)
    for i,(k,n,d) in enumerate([('ssim','SSIM  ↑',4),('psnr','PSNR  ↑  /  dB',2),('mae','MAE  ↓',4),('edge_mae','强边缘 MAE  ↓',4),('adj_diff_mae','层间差分 MAE  ↓',4),('adj_ratio','层间幅度比  →  1',4)]):
        y=296+57*i
        a.tx(904,y,n,14,INK)
        for m,c,x in [('D',TEXT,1268),('H2',TEAL if i<5 else WARM,1518)]:
            a.tx(x,y,f'{avg(m,k):.{d}f}',15,c,True,'right')
        a.line(902,y+28,1525,y+28,GRID)
    a.tx(902,677,'9 人强边缘 MAE 降低，10 人层间差分误差降低。',14,TEAL,True)
    a.tx(902,721,'层间幅度比离 1 更远，提示相邻层变化减弱。',14,WARM,True)
    a.tx(902,764,'额外镜像后的 H4 平均 SSIM 为 0.5632。',13.5,TEXT)
    a.save('25_双路融合逐人结果')
def masked():
    d=WEIGHT/'仅供显示_低场前景遮罩';d.mkdir(exist_ok=True,parents=True)
    evidence=[]
    for sid in IDS:
        low=aux(sid,'roi_low').astype(bool)
        m=label(sid)[1];assert not (m&~low).any()
        for k in ['D','H2']:
            src=WEIGHT/'NIfTI'/short(sid)/(short(sid)+'_'+k+'.nii.gz')
            im=nib.load(src)
            v=pred(sid,k);p=np.where(low,v,0.).astype('f4')
            assert np.array_equal(p[m],v[m])
            new=nib.Nifti1Image(np.ascontiguousarray(p[:,::-1,:].transpose(2,1,0)),im.affine,im.header.copy())
            new.header['descrip']=('Display copy only / '+k+' / low MSSE foreground').encode()
            path=d/(short(sid)+'_'+k+'_display.nii.gz');nib.save(new,path)
            val=np.asanyarray(nib.load(path).dataobj).transpose(2,1,0)[:,::-1]
            assert np.array_equal(val,p)
            evidence.append(dict(subject=short(sid),method=k,kept=int(m.sum()),max_abs_change_inside=float(abs(val[m]-v[m]).max()),filename=path.name,sha256=sha(path)))
    putcsv(d/'display_only.csv',evidence)
    sid=examples['median'];x=pred(sid,'H2')[7];roi=aux(sid,'roi_low')[7].astype(bool)
    a=Sheet('仅用低场前景生成一份便于展示的副本','训练只约束有效区域，H2 在前景外仍有信号。下图将低场 T1 掩膜外置零，原始输出和该副本分开保存。','显示与质控',
         '27    /    '+short(sid)+'    ·    第 8 层',
         '遮罩来自低场 MSSE，可能保留非脑组织或遗漏边缘。该步骤只用于展示。10 人的 D 和 H2 共 20 份副本已检查，评分区内无像素变化。')
    for j,(q,t,c) in enumerate([(x,'H2 原始输出','未经遮罩'),(boundaries(x,roi,SUN,2),'低场 T1 前景','黄线标出处理范围'),(x*roi,'显示副本','只保留低场前景'),(label(sid)[0][7],'3 T 参考','仅供对照')]):
        a.im(65+j*373,276,351,q,t,c,s=16)
    a.rect(65,714,1470,70,MINT)
    a.tx(92,749,'正式评分全部使用原始预测。显示副本只改变前景外的像素，不会改变有效区内的 SSIM、PSNR 和 MAE。',15,TEAL,True)
    a.save('27_原始输出与前景显示副本')
def baseline():
    a=Sheet('从小组单层微调到双路融合',
        f"10 人平均 SSIM 从 {shown('M'):.4f} 升至 {shown('H2'):.4f}。PSNR 提高 {vs_group('H2','psnr'):.3f} dB，MAE 降低 {-vs_group('H2','mae'):.5f}。",
        '小组结果总览','28    /    单层基线',
        '前三行取自小组原始迁移表。扩展方法另行预训练，与 M 只比较 10 人均值。逐人对照见图 11 和图 25。')
    x=[77,651,901,1175,1504]
    for i,h in enumerate(['来源与设置','SSIM ↑','PSNR ↑  /  dB','MAE ↓','相对 M 的 SSIM 差']):
        a.tx(x[i],228,h,14,NOTE,True,'left' if i==0 else 'right')
    a.line(65,258,1535,258,INK)
    for i,(t,m) in enumerate([('小组   /   KCL 直接推断','zero'),('小组   /   北邮从头训练','scratch'),('小组   /   单层微调 M','M'),('扩展   /   三层 T1  B','B'),('扩展   /   三序列三层 D','D'),('扩展   /   T1 ＋ FLAIR  F','F'),('扩展   /   双路等权融合 H2','H2')]):
        y=291+i*65
        if m in ('M','H2'):a.rect(65,y-31,1470,62,MINT if m=='H2' else ICE)
        v=[t,f"{shown(m):.5f}",f"{shown(m,'psnr'):.3f}",f"{shown(m,'mae'):.5f}",signed(vs_group(m),4) if m!='M' else '基线']
        for j,z in enumerate(v):a.tx(x[j],y,z,14.5,TEAL if m=='H2' else BLUE if m=='M' else INK,m in ('M','H2'),'left' if not j else 'right')
        a.line(65,y+32,1535,y+32)
    a.tx(66,770,f"相对小组单层 M，双路融合的 SSIM 高 {vs_group('H2'):.4f}。与同一折的三序列 D 比，10 人均提高。",15,TEXT,True)
    a.save('28_小组单层基线与双路融合')
if __name__=='__main__':two();masked();baseline()
