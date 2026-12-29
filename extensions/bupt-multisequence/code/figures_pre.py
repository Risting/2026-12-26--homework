"""Preprocessing evidence independent of model outcomes."""
from layout import *
from scipy.ndimage import minimum_filter
from design import putcsv
def design():
    a=Sheet('把邻层和其他序列的作用分开检验','所有方法都生成中心位置的 3 T T1。先比较同看真实三层的 B 与 D，再用 E、F 拆分辅助序列。','实验设计','01    /    输入方案',
      'A 到 F 共享九通道结构和同一预训练起点。边界缺层时用中心层补齐。M 为小组原始单层模型。')
    col=[87,248,579,872,1165]
    for x,t in zip(col,['方法','低场信息','T1  ·  MSSE','T2  ·  FSE','FLAIR']):a.tx(x,218,t,15,NOTE,True)
    a.line(65,247,1535,247,INK,1)
    for i,arm in enumerate(ARMS):
        y=285+i*73
        if arm in ('B','D'):a.rect(65,y-35,1470,70,ICE if arm=='B' else MINT)
        a.tx(88,y,arm,19,COL[arm],True)
        a.tx(246,y,{'M':'小组单层基线','A':'T1 · 同层重复','B':'T1 · 真实邻层','C':'三序列 · 同层重复','D':'三序列 · 真实邻层','E':'仅加入 T2','F':'仅加入 FLAIR'}[arm],15,INK,arm in 'BD')
        for j,x in enumerate(col[2:]):
            active=j==0 or (j==1 and arm in 'CDE') or (j==2 and arm in 'CDF')
            if not active:
                a.tx(x+97,y,'未使用',13,'#8195A2',False,'center');continue
            for z in range(3):
                if arm=='M' and z!=1:continue
                l=['前','中','后'][z] if arm in 'BDEF' else '中'
                bg=COL[arm] if l=='中' else 'white'
                a.rect(x+z*69,y-20,60,40,bg,COL[arm],1)
                a.tx(x+z*69+30,y,l,13,'white' if l=='中' else COL[arm],True,'center')
        a.line(65,y+36,1535,y+36,GRID,.6)
    a.save('01_七组输入与对照')
def trio(sid,main=False):
    s=short(sid);x=aux(sid,'MSSE');t=aux(sid,'FSE');f=aux(sid,'FLAIR');y,m,z=label(sid)
    if main:
        a=Sheet('同一位置，三种低场输入和一张高场参考','三种低场扫描先对齐到 T1。3 T 参考图只用于训练监督和评价，折外推断全程只读取低场输入。','数据与预处理','02    /    '+s+'    ·    第 8 层',
          '图像均按本序列的前景强度归一化至 [0, 1]。参考图已配准并重采样到低场层面。图上方为前侧。')
        for j,(q,title,cap) in enumerate([(x,'0.2 T    /    T1','MSSE  ·  空间基准'),(t,'0.2 T    /    T2','FSE  ·  辅助输入'),(f,'0.2 T    /    FLAIR','FLAIR  ·  辅助输入'),(y,'3 T    /    T1','MPRAGE  ·  参考图像')]):
            a.im(65+j*373,275,351,q[7],title,cap,s=16,lc=TEAL if j<3 else INK)
        a.rect(65,712,1470,74,PALE)
        for j,text in enumerate(['10 人   ·   同人配对','每人 15 层   ·   共 150 个位置','面内 1 mm   ·   层中心距 9 mm']):
            a.tx(301+j*491,749,text,15,INK,True,'center')
        a.save('02_三序列与3T参考')
    a=Sheet(s+' 的多序列配对与首尾层覆盖','每行对应一次实测轴位采样。辅助序列只根据同一人的低场 T1 做刚性对齐，参照同一网格查看覆盖。','逐人质控',s+'    /    配对与覆盖',
      '低场 T1 前景和高场覆盖的交集为有效区。亮黄色为有效区边界。图中仅展示归一化后的信号。')
    for j,(q,title) in enumerate([(x,'低场 T1'),(t,'低场 T2'),(f,'低场 FLAIR'),(y,'3 T 参考'),(m,'有效区轮廓'),(None,'T1 与参考叠加')]):
        xx=234+j*213;a.tx(xx+93,210,title,13.5,TEXT,True,'center')
        for i,idx in enumerate([0,7,14]):
            yy=236+i*192
            if j==0:a.tx(76,yy+93,f'第 {idx+1} 层',14,INK,True)
            img=q[idx] if j<4 else boundaries(x[idx],m[idx],SUN,2) if j==4 else mix(x[idx],y[idx])
            a.im(xx,yy,184,img)
    a.save(s+'_配对与覆盖',PANEL/'01_配对质控',False,130)
def denoise(sid):
    with np.load('aux/'+sid+'.npz') as d:r,u,x=[d[k][7] for k in ('raw','nlm','MSSE')]
    y,m,z=label(sid);m=m[7]
    v=minimum_filter(m.astype('u1'),11,mode='constant')>0
    a=Sheet('从低场原始信号到统一评分区域','逐层使用非局部均值去噪。按低场前景做强度标准化，最后在低场前景和 3 T 有效覆盖的交集内评价。','数据与预处理','03    /    '+short(sid)+'    ·    第 8 层',
       '第 1、2 幅共用显示范围。有效区是头部前景，包含部分非脑组织。SSIM 只取 11 × 11 窗口完全落在有效区内的中心。')
    for j,(v1,n,cap) in enumerate([(r,'低场 T1','缩放至 [0, 1]'),(u,'非局部均值去噪','3 × 3 像素块'),(x,'归一化与裁剪','每人独立处理'),(boundaries(boundaries(x,m, '#59E3CC',2),v,SUN,2),'评分范围','青色为有效区，黄色为 SSIM 区')]):
        a.im(65+j*373,247,351,v1,n,cap,s=15)
    a.line(65,668,1535,668)
    a.tx(65,718,'该层有效像素',14,NOTE,True);a.tx(280,718,f'{int(m.sum()):,}',21,TEAL,True)
    a.tx(532,718,'完整 SSIM 窗口',14,NOTE,True);a.tx(780,718,f'{int(v.sum()):,}',21,TEAL,True)
    a.tx(1060,718,'可用于 SSIM 的比例',14,NOTE,True);a.tx(1375,718,f'{v.sum()/m.sum():.1%}',21,TEAL,True)
    a.tx(65,777,'所有方法共用同一有效区，图像外部的黑色背景不进入指标。',15,TEXT)
    a.save('03_去噪归一化与有效区')
def registration():
    q1={r['subject']:r for r in group_csv('prep/geometry/bupt.csv')}
    q2={r['subject']:r for r in group_csv('bupt-r2/geometry/bupt.csv')}
    sid=min(IDS,key=lambda k:float(q1[k]['dice']))
    with np.load('prep/cache/T1/'+sid+'.npz') as d:before=d['y'][7]
    x=aux(sid,'MSSE')[7];y=label(sid)[0][7]
    a=Sheet('三例重新配准后，前景重叠度均提高','沿用小组的二次刚性配准和质控。左侧展示初次前景重叠度最低的一例，右侧列出全部复核对象。','数据与预处理','04    /    '+short(sid)+'    ·    第 8 层',
       '叠图中低场 T1 显青色，3 T 参考显红色。对比度差异也会产生色差。Dice 衡量前景重叠，不能代替解剖定位精度。')
    for j,(f,title,r) in enumerate([(before,'首次配准',q1),(y,'二次配准',q2)]):
        a.im(65+404*j,266,390,mix(x,f),title,"前景 Dice   %.4f"%float(r[sid]['dice']),s=16)
    a.tx(920,242,'重新配准的三人',16,INK,True)
    for j,t in enumerate(['编号','初次 Dice','复核 Dice','变化']):
        a.tx([920,1160,1340,1525][j],322,t,13,NOTE,True,'left' if j==0 else 'right')
    a.line(920,353,1535,353,INK)
    ids=[s for s in IDS if q1[s]['dice']!=q2[s]['dice']]
    assert len(ids)==3
    for i,s in enumerate(ids):
        pre,post=float(q1[s]['dice']),float(q2[s]['dice']);yy=396+i*78
        if s==sid:a.rect(905,yy-35,638,70,MINT)
        for j,t in enumerate([short(s),f'{pre:.4f}',f'{post:.4f}',f'{post-pre:+.4f}']):
            a.tx([920,1160,1340,1525][j],yy,t,15,TEAL if j==3 else INK,True,'left' if j==0 else 'right')
        a.line(920,yy+39,1535,yy+39)
    a.tx(920,647,'10 人均通过位移和镜像对照检查。',15,TEAL,True)
    a.tx(920,696,'首次配准结果和修正后的变换均已保留。',13.5,TEXT)
    a.tx(65,772,'10 人最终前景 Dice 范围为 %.4f 至 %.4f。'%tuple(f(float(r['dice']) for r in q2.values()) for f in (min,max)),15,TEXT)
    a.save('04_配准前后与质控')
def aux_reg():
    reg=group_csv('aux/registration.csv')
    for sid in IDS:
        x=aux(sid,'MSSE')[7]
        a=Sheet(short(sid)+' 的辅助序列如何与 T1 对齐','左侧为同层 T1，两个叠图分别显示依据扫描坐标和低场刚性校正所得的配对。红青色差同时受局部对比度和位移影响。','逐人质控',short(sid)+'    /    第 8 层',
         '互信息的比较仅限同一人的同一序列。刚性配准只使用低场输入。首尾覆盖为首层和末层中较小的前景保留比例。')
        for i,t in enumerate(['低场 T1','校正前叠图','校正后叠图','校正后辅助序列']):a.tx(152+252*i+122,220,t,14,TEXT,True,'center')
        for j,k in enumerate(['FSE','FLAIR']):
            b=aux(sid,k+'_before')[7];c=aux(sid,k)[7];r=next(q for q in reg if q['id']==sid and q['sequence']==k)
            y=255+277*j
            a.tx(60,y+118,'T2' if not j else k,15,TEAL,True)
            for i,t in enumerate([x,mix(x,b),mix(x,c),c]):a.im(152+252*i,y,240,t)
            for i,(n,t) in enumerate([('互信息','%.3f → %.3f'%(float(r['mi_before']),float(r['mi_after']))),('前景 Dice','%.3f → %.3f'%(float(r['dice_before']),float(r['dice_after']))),('首尾覆盖',f"{float(r['min_edge_coverage']):.1%}")]):
                a.tx(1200,y+28+79*i,n,12.5,NOTE);a.tx(1200,y+59+79*i,t,16,INK,True)
        a.save(short(sid)+'_辅助序列配准',PANEL/'01_配对质控',False,130)
    a=Sheet('辅助序列的对齐只依赖低场扫描','在未参与拟合的低场采样点检查互信息。T2 有 8 人提高、2 人保留原位，FLAIR 有 10 人提高。','数据与预处理','05    /    多序列配准',
           '各轴上的点均为实际互信息。只比较同一序列内的前后变化。末端前景保留最少约 75%，层间重采样仍可能损失局部细节。')
    for j,k in enumerate(['FSE','FLAIR']):
        rs=[q for q in reg if q['sequence']==k];p,b=([float(q['mi_'+z]) for q in rs] for z in ('before','after'))
        xx=65+748*j
        a.tx(xx,224,('T2   /   FSE' if j==0 else 'FLAIR'),16,INK,True)
        a.tx(xx+690,224,f'平均   {np.mean(p):.3f} → {np.mean(b):.3f}',15,TEAL,True,'right')
        ax=sty(a.ax(xx+74,266,615,411))
        for i,(u,v) in enumerate(zip(p,b)):
            ax.plot([u,v],[i,i],lw=2.0,color=SKY);ax.scatter([u],[i],s=70,facecolors='white',edgecolors=MUTED,lw=2,zorder=3)
            ax.scatter([v],[i],s=42,facecolors=TEAL,zorder=5)
        ax.set_yticks(range(10),[short(s) for s in IDS]);ax.set_ylim(9.5,-.5);ax.grid(axis='x',color=GRID)
        ax.set_xlim((.14,.30) if not j else (.20,.55))
        ax.set_xticks(np.arange(.15,.301,.03) if not j else np.arange(.2,.551,.05))
    a.tx(65,771,'空心为校正前，实心为校正后。',14,TEXT,True)
    a.tx(790,771,'平均前景 Dice     T2   0.9205 → 0.9197       FLAIR   0.9254 → 0.9285',13.5,TEXT)
    a.save('05_辅助序列配准质控')
def main():
    design();denoise(IDS[0]);registration()
    for s in IDS:trio(s,s==IDS[0])
    aux_reg()
if __name__=='__main__':main()
