"""Fixed contrasts and patient-level exploratory uncertainty. Uses the signed D−B convention."""
from insights import *
from matplotlib.ticker import MaxNLocator,FormatStrFormatter
def mean_table(group,idx,title,subtitle,foot,name):
    a=Sheet(title,subtitle,'定量对照',idx+'    /    10 人等权',foot)
    xs=[80,236,707,882,1051,1271,1504]
    head=['模型','低场输入或推断方法','SSIM ↑','PSNR ↑','MAE ↓','强边缘 MAE ↓','层间误差 ↓']
    for j,(x,t) in enumerate(zip(xs,head)):a.tx(x,225,t,13.5,NOTE,True,'left' if j<2 else 'right')
    a.line(65,253,1535,253,INK,1)
    pitch=516/len(group)
    for i,m in enumerate(group):
        y=254+(i+.5)*pitch
        if m in ['D','B','H4']:a.rect(65,y-pitch*.48,1470,pitch*.96,{'D':MINT,'B':ICE,'H4':'#F4EDF4'}[m])
        names={'input':'低场原图','zero':'直接推断'}
        rr=[names.get(m,m),LAB[m] if m not in ['E','F','Dflip'] else {'E':'T1 ＋ T2，各三层','F':'T1 ＋ FLAIR，各三层','Dflip':'D 与翻转还原均值'}[m]]
        if m=='H4':rr[1]='D、R9 与各自翻转还原'
        if m=='H2':rr[1]='D 与 R9 等权平均'
        if m=='mix4':rr[1]='B、D、E、F 等权平均'
        if m=='mix8':rr[1]='四路与各自翻转还原'
        if m=='M':rr[1]='小组单层 T1 微调'
        rr+=shown3(m)+(['—','—'] if m=='M' else [f"{avg(m,k):.4f}" for k in ['edge_mae','adj_diff_mae']])
        for j,(x,t) in enumerate(zip(xs,rr)):a.tx(x,y,t,14.5 if len(group)<=8 else 13.5,COL[m] if j==0 else INK if j!=1 else TEXT,j==0 or m in ('D','B','H4'),'left' if j<2 else 'right')
        a.line(65,y+pitch*.5,1535,y+pitch*.5)
    a.save(idx+'_'+name)
def main_table():
    mean_table(ARMS,'10','小组单层基线与六种输入方案',
        f"与小组单层 M 相比，D 的平均 SSIM 高 {vs_group('D'):.4f}，PSNR 低 {-vs_group('D','psnr'):.3f} dB，MAE 低 {-vs_group('D','mae'):.5f}。",
        'M 取自小组迁移实验，原表未报告强边缘和层间误差。A 至 F 共享扩展实验的预训练起点。PSNR 单位为 dB。','七组主结果')
def primary():
    x=vector();a=Sheet(f"加入 T2 和 FLAIR 后，SSIM 平均{verb('D-B')}",f"同为真实三层输入，B 仅用 T1，D 使用三序列。每条线连接同一人，正差表示 D 的 SSIM 更高。",'主比较','11    /    D − B',
       '按人等权。区间来自对 10 人进行 10,000 次配对重采样，仅描述当前样本。不同留一折的训练集相互重叠。')
    a.tx(65,225,'每位受试者的 SSIM',16,INK,True)
    a.tx(754,225,'●  B   仅 T1',13,BLUE,True,'right');a.tx(928,225,'●  D   三序列',13,TEAL,True,'right')
    ax=sty(a.ax(139,264,654,458));ax.grid(axis='x',color=GRID)
    for i,sid in enumerate(IDS):
        u,v=who(sid,'B'),who(sid,'D')
        ax.plot([u,v],[i,i],lw=2.3,color='#ACC0CE',zorder=1)
        ax.scatter([u],[i],s=70,color=BLUE,edgecolor='white',lw=.7,zorder=3)
        ax.scatter([v],[i],s=70,color=TEAL,edgecolor='white',lw=.7,zorder=4)
        a.tx(932,264+45.8*(i+.5),signed(x[i]),13.5,TEAL if x[i]>0 else WARM,True,'right')
    ax.set_yticks(range(10),[short(s) for s in IDS]);ax.set_ylim(9.5,-.5)
    ax.xaxis.set_major_locator(MaxNLocator(6));ax.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    a.line(978,211,978,767)
    a.tx(1032,235,'10 人的平均 SSIM',15,NOTE,True)
    a.tx(1032,301,f"B  {avg('B'):.4f}",22,BLUE,True);a.tx(1290,301,f"D  {avg('D'):.4f}",22,TEAL,True)
    a.tx(1032,395,'平均配对差值',15,NOTE,True)
    a.tx(1030,467,signed(diff('D-B')),35,TEAL if diff('D-B')>0 else WARM,True)
    a.tx(1032,538,'95% 描述区间 '+ci(),14,TEXT)
    a.line(1032,583,1533,583)
    a.tx(1032,640,f"{win('D-B')} 人提高，{sum(x<0)} 人降低",18,INK,True)
    a.tx(1032,697,f"PSNR    {signed(diff('D-B','psnr'),2)} dB      /      MAE    {signed(diff('D-B','mae'))}",14.5,TEXT)
    a.tx(1032,748,f"强边缘 MAE    {signed(diff('D-B','edge_mae'),6)}",14.5,TEXT)
    a.save('11_主比较逐人配对')
def forest():
    a=Sheet('邻层、多序列和二者的交互效应','横线是逐人配对重采样的 95% 描述区间，圆点为 10 人均值。竖线表示两种输入的平均 SSIM 相同。','输入消融','12    /    SSIM 差值',
        '交互项为 (D−C)−(B−A)，正值表示加入多序列后邻层收益更大。此项只作探索，不据此改换主比较。')
    comps=['D-B','B-A','D-C','C-A','interaction'];labs=['三层时加入 T2 和 FLAIR','单序列时加入邻层','三序列时加入邻层','同层时加入 T2 和 FLAIR','两类信息的交互项']
    ax=sty(a.ax(598,270,575,436));ax.grid(axis='x',color=GRID);ax.axvline(0,color=INK,lw=1.2,ls='--')
    ax.set_yticks([]);ax.set_ylim(len(comps)-.5,-.5)
    for i,k in enumerate(comps):
        r=con[k,'ssim'];lo,hi,p=[num(r,u) for u in ('ci_low','ci_high','mean')]
        c=TEAL if i==0 else VIO if k=='interaction' else BLUE
        ax.plot([lo,hi],[i,i],color=c,lw=2.2);ax.scatter([p],[i],color=c,s=75,zorder=3,edgecolor='white')
        y=270+(i+.5)*436/len(comps)
        a.tx(70,y,k.replace('-',' − ') if k!='interaction' else '交互项',14,c,True)
        a.tx(211,y,labs[i],14,INK,i==0)
        a.tx(1355,y,signed(p,5),15,c,True,'right')
        a.tx(1515,y,str(win(k))+' / 10',14,TEXT,True,'right')
    ax.xaxis.set_major_locator(MaxNLocator(5));ax.xaxis.set_major_formatter(FormatStrFormatter('%.3f'))
    for xx,t in [(70,'比较'),(211,'所检验的因素'),(595,'配对 SSIM 差值'),(1355,'均值'),(1515,'正差人数')]:
        a.tx(xx,222,t,13,NOTE,True,'right' if xx>1200 else 'left')
    a.line(65,252,1535,252,INK,1)
    a.tx(65,781,'所有配对都在同一批扩展实验中进行。小组单层基线只作均值参照，见图 10 和图 28。',14,NOTE)
    a.save('12_邻层与多序列效应')
def two_seq():
    a=Sheet('单独加入 T2 或 FLAIR，效果有什么差别',f"以三层 T1 的 B 为对照，加入 T2 后平均 SSIM {verb('E-B')}，加入 FLAIR 后{verb('F-B')}。",'实验四','13    /    双序列对照',
           '每列只改变辅助序列，三层取法一致。表下的平均差先逐人配对再求均值。色块深浅表示差值绝对大小。')
    ks=['E-B','F-B','D-B','D-E','D-F']
    labs=['加入 T2','加入 FLAIR','同时加入两者','在 E 上加 FLAIR','在 F 上加 T2']
    matrix=np.stack([vector(c) for c in ks],1);r=np.abs(matrix).max()
    a.tx(65,248,'编号',14,NOTE,True)
    for i,(k,t) in enumerate(zip(ks,labs)):
        x=342+i*259;a.tx(x,216,k.replace('-',' − '),15,INK,True,'center');a.tx(x,250,t,12.5,NOTE,False,'center')
    for i,sid in enumerate(IDS):
        y=291+i*39;a.tx(68,y,short(sid),13,TEXT,True)
        for j,v in enumerate(matrix[i]):
            c=np.array(rgb(TEAL if v>0 else WARM));w=.045+.74*abs(v)/max(1e-8,r)
            x=342+j*259;a.rect(x-127,y-18,254,36,mc.to_hex((1-w)+w*c))
            a.tx(x,y,signed(v,5),13,'white' if w>.61 else INK,False,'center')
    a.line(65,677,1535,677,INK)
    for i,k in enumerate(ks):
        x=342+i*259
        a.tx(x,708,signed(diff(k)),15,TEAL if diff(k)>0 else WARM,True,'center')
        a.tx(x,752,f'{win(k)} / 10',14,TEXT,True,'center')
    a.tx(68,708,'平均差',13,INK,True);a.tx(68,752,'提高人数',13,INK,True)
    a.tx(1535,791,'青色代表提高，橙色代表降低',11.5,NOTE,False,'right')
    a.save('13_实验四双序列逐人热图')
def anatomy():
    a=Sheet('像素、强边缘与层间变化是否同时改善',f"相对 B，D 有 {win('D-B','edge_mae')} 人的强边缘误差降低，{win('D-B','adj_diff_mae')} 人的层间差分误差降低。",'结构保真分析','14    /    参考梯度与邻层',
     '强边缘按每人的参考梯度前 20% 确定。层间幅度比＝预测相邻层绝对差均值 / 参考对应均值。小于 1 提示层间变化偏弱。')
    methods=['C','B','D','E','F','R9','H2','H4']
    ks=['edge_mae','interior_mae','grad_mae','adj_diff_mae','adj_ratio']
    xx=[140,410,685,945,1210,1488]
    for j,t in enumerate(['方法','强边缘 MAE ↓','其余区域 MAE ↓','梯度 MAE ↓','层间差分 MAE ↓','幅度比 → 1']):
        a.tx(xx[j],232,t,14,NOTE,True,'center')
    a.line(65,262,1535,262,INK)
    for i,k in enumerate(methods):
        y=292+i*53.5
        if k in ['B','D','H4']:a.rect(65,y-25,1470,50,PALE)
        a.tx(xx[0],y,k,16,COL[k],True,'center')
        for j,metric in enumerate(ks):
            v=avg(k,metric);a.tx(xx[j+1],y,f'{v:.4f}',15,INK,k in ['B','D','H4'],'center')
        a.line(65,y+26.75,1535,y+26.75)
    a.tx(65,756,f"与 B 相比，D 的强边缘 MAE {verb('D-B','edge_mae',6)}，层间差分 MAE {verb('D-B','adj_diff_mae')}。",15,TEAL,True)
    a.save('14_结构与层间保真')
def sliced():
    a=Sheet('不同层面上的效果是否一致','横轴为实测层号，折线表示 10 人在同一层号上的平均值。虚线标出第 8 层，即本轮所有代表图使用的层面。','逐层分析','15    /    150 个位置',
     '不同人的同一层号未必对应相同解剖位置。仅用于检查首尾层表现。主表按每人完整有效区评分，不直接平均各层分数。')
    x=np.arange(1,16)
    for j,(metric,title) in enumerate([('ssim','SSIM  ↑'),('edge_mae','强边缘 MAE  ↓')]):
        x0=65+j*755;a.tx(x0,227,title,16,INK,True)
        ax=sty(a.ax(x0+90,275,598,385),True);ax.axvline(8,color=MUTED,lw=1.0,ls='--')
        for m in ('B','D','F','H2'):
            p=np.mean([[cut(s,m,i,metric) for i in x] for s in IDS],0)
            ax.plot(x,p,color=COL[m],lw=2,marker='o',ms=4.5)
        ax.set_xticks([1,3,5,7,8,9,11,13,15]);ax.set_xlim(.7,15.3);axis_label(ax,'实测层号')
        ax.yaxis.set_major_locator(MaxNLocator(6));ax.yaxis.set_major_formatter(FormatStrFormatter('%.3f'))
    for j,m in enumerate(['B','D','F','H2']):
        a.tx([65,412,785,1165][j],776,'●  '+m+'    '+LAB[m],14,COL[m],True)
    a.save('15_各层表现与边缘误差')
def inference():
    mean_table(['D','Dflip','mix4','mix8','R9','R9flip','H2','H4'],'16','双路融合和翻转推断带来多少变化',f"预设增强候选 H4 的 SSIM 为 {avg('H4'):.4f}。原向等权的 H2 为 {avg('H2'):.4f}，是本轮观察到的最高值。",'翻转预测先还原方向，再等权平均。只使用同一留出折的模型。模型融合不能单独说明某一序列的作用。','增强推断与残差网络')
def sensitivity():
    data={(q['method'],int(q['mm'])):q for q in rows('sensitivity')}
    a=Sheet('参考图轻微错位时，SSIM 会怎样变化','固定预测图，把 3 T 参考在面内分别向四个方向平移 1 或 2 mm。所有位移共用同一块收缩后的有效区。','补充质控','17    /    对齐敏感性',
     '各位移下平均四个方向的结果，未对单人挑选最有利位置。0 mm 也使用收缩区域，数值与主表可能略有差异。')
    ax=sty(a.ax(157,275,567,390),True)
    for m in ('B','D','F','H4'):
        v=[num(data[m,i],'ssim') for i in range(3)]
        ax.plot([0,1,2],v,lw=2.2,color=COL[m],marker='o',ms=6)
    ax.set_xticks([0,1,2],['原位','1 mm','2 mm']);ax.yaxis.set_major_formatter(FormatStrFormatter('%.3f'))
    a.tx(66,225,'平均 SSIM',16,INK,True)
    for i,m in enumerate(['B','D','F','H4']):a.tx(155+153*i,752,'●   '+m,14,COL[m],True)
    for i,t in enumerate(['方法','原位','1 mm','2 mm','2 mm 变化']):a.tx([837,1051,1199,1340,1531][i],231,t,13,NOTE,True,'left' if not i else 'right')
    a.line(832,261,1534,261,INK)
    for i,m in enumerate(['B','D','E','F','H4']):
        v=[num(data[m,u],'ssim') for u in range(3)]
        y=305+i*74
        for j,t in enumerate([m,*[f'{u:.4f}' for u in v],signed(v[2]-v[0])]):
            a.tx([837,1051,1199,1340,1531][j],y,t,14,COL[m] if j==0 else INK,j==0,'left' if j==0 else 'right')
        a.line(832,y+30,1534,y+30)
    a.tx(837,719,'该检查模拟参考错位，不能估计实际配准误差。',14,TEXT,True)
    a.save('17_参考错位敏感性')
if __name__=='__main__':
    main_table();primary();forest();two_seq();anatomy();sliced();inference();sensitivity()
