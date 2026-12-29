"""Consistent display range and ordering for every held-out case, including negative results."""
from insights import *
from design import putcsv
from scipy.ndimage import uniform_filter
from PIL import ImageFont,ImageDraw
DIVERGE=mc.LinearSegmentedColormap.from_list('gain',['#D46730','#F3C79D','#F9FAF7','#93D1C7','#007367'])
def gain(sid,z):
    return errors(sid,'B')[z]-errors(sid,'D')[z]
def display_gain(g,mask):
    rgba=DIVERGE(np.clip((g+.15)/.3,0,1))[...,:3]
    rgba[~mask]=0
    return rgba
def case(sid,idx=None):
    y,m,z=label(sid);p=pair(sid);delta8=cut(sid,'D',8)-cut(sid,'B',8)
    a=Sheet(f"{short(sid)} 的整人 SSIM 差为 {signed(p)}",f"本例{qlabel(sid)}。统一展示第 8 层，层内 SSIM 差为 {signed(delta8)}。D 与 B 使用完全相同的参考图和评分区域。" if sid in examples.values() else
       f"统一展示第 8 层，层内 SSIM 差为 {signed(delta8)}。D 与 B 使用完全相同的参考图和评分区域。",'主比较案例',
       (idx+'    /    ' if idx else '')+short(sid)+'    ·    第 8 层',
       '绝对误差统一显示 0–0.4，越亮表示误差越大。误差差值图显示 |B−参考| 减 |D−参考|，范围为 ±0.15。黑色为无效区。')
    for j,(k,name,c) in enumerate([('input','低场 T1',INK),('B','B    /    仅 T1 三层',BLUE),('D','D    /    三序列各三层',TEAL),('ref','3 T 参考',INK)]):
        x0=114+373*j
        a.im(x0,223,268,y[7] if k=='ref' else pred(sid,k)[7],name,s=14.5,lc=c)
        if k in 'BD':a.im(x0,538,268,errors(sid,k)[7],k+'    /    绝对误差',cmap='magma',high=.4,s=13.5,lc=c)
    a.im(1233,538,268,display_gain(gain(sid,7),m[7]),'青色改善，橙色加重',s=13.5)
    a.tx(90,545,'整人指标',14.5,INK,True)
    for j,k in enumerate(['B','D']):a.tx(296+102*j,545,k,14.5,COL[k],True,'right')
    for j,(name,k,fmt) in enumerate([('SSIM','ssim',4),('PSNR','psnr',2),('MAE','mae',4),('边缘误差','edge_mae',4)]):
        y1=592+41*j;a.tx(90,y1,name,13,TEXT)
        for i,method in enumerate(['B','D']):a.tx(296+102*i,y1,f'{who(sid,method,k):.{fmt}f}',13,COL[method],True,'right')
    a.bar(90,755,304)
    if idx:a.save(f'{idx}_{short(sid)}_{qlabel(sid)}')
    else:a.save(short(sid)+'_主比较与误差',PANEL/'03_主比较与误差',False,142)
def compare(sid,arms,target,part,idx=None):
    y,m,z=label(sid);s=short(sid)
    desc='所有输入均取真实三层。B 只用 T1，E 加 T2，F 加 FLAIR，D 同时加入两者。' if arms[1]=='E' else 'Dflip 对 D 加入左右翻转。mix4 平均 B、D、E、F 的输出，mix8 还加入四路翻转后还原的结果。'
    if arms[1]=='R9':desc='两条生成路径都使用三序列三层输入。H2 是 D 与 R9 的等权平均。H4 额外加入两条路径的左右翻转还原结果。'
    a=Sheet(s+' 的'+target+'与误差图',desc,part,(idx+'    /    ' if idx else '')+s+'    ·    第 8 层',
      '每列上方为方法，下方为对应的有效区绝对误差及第 8 层 SSIM。误差统一显示 0–0.4，越亮表示误差越大。')
    for j,k in enumerate(arms):
        x=65+296*j;a.im(x,241,273,pred(sid,k)[7],k+'   '+LAB[k],s=12.2 if k in ('Dflip','mix4','mix8') else 13.5,lc=COL[k])
        a.im(x+20,528,233,errors(sid,k)[7],cmap='magma',high=.4)
        # Error maps are centred below their predictions at the same scale across arms.
        a.tx(x+136,791,f"SSIM  {cut(sid,k,8):.4f}",13.5,COL[k],True,'center')
    a.im(1249,241,273,y[7],'3 T 参考',s=14)
    a.tx(1249,564,'绝对误差',14,INK,True);a.bar(1249,596,273)
    a.tx(1249,696,'同一受试者、同一层面',13,TEXT)
    a.tx(1249,734,'图像范围   [0, 1]',13,TEXT)
    a.tx(1249,772,'PSNR 和 MAE 见逐层表',12,NOTE)
    if idx:a.save(f'{idx}_{s}_{target}')
    else:a.save(s+'_'+target,PANEL/('04_实验四' if arms[1]=='E' else '05_增强推断'),False,142)
def select_roi(sid):
    y,m,z=label(sid);g=gain(sid,7).astype('f8');window=48
    valid=uniform_filter(m[7].astype('f8'),window,mode='constant')>.995
    assert valid.sum()>200
    delta=uniform_filter(g,window,mode='constant')
    chosen=[]
    for direction in [1,-1]:
        idx=np.unravel_index(np.argmax(np.where(valid,delta*direction,-np.inf)),valid.shape)
        iy,ix=map(int,idx);y0=iy-24;x0=ix-24
        t=np.s_[y0:y0+48,x0:x0+48];support=m[7][t]
        assert support.mean()>.995
        chosen.append(dict(subject=sid,slice=8,x0=x0,y0=y0,width=48,height=48,valid=int(support.sum()),
                 B_mae=float(errors(sid,'B')[7][t][support].mean()),D_mae=float(errors(sid,'D')[7][t][support].mean()),
                 gain=float(g[t][support].mean()),role='max_gain' if direction>0 else 'min_gain'))
    return chosen
def local(sid,idx=None):
    y,m,z=label(sid);loc=select_roi(sid)
    a=Sheet(short(sid)+' 的局部误差怎样变化','在第 8 层搜索 48 × 48 像素窗口，标出平均误差改善最多和最少的两处。局部结果仅用于定位，不用于选择模型。','局部结构检查',
      (idx+'    /    ' if idx else '')+short(sid)+'    ·    第 8 层',
      '选区要求有效覆盖超过 99.5%。每个局部按同一倍率显示。黄框和青框标出位置。无解剖分割标注，不能据此判断病灶或诊断一致性。')
    x=pred(sid,'input')[7];a.im(65,288,420,y[7],'3 T 参考与局部位置',s=15)
    for j,t in enumerate(['低场 T1','B    /    仅 T1','D    /    三序列','3 T 参考']):a.tx(685+209*j,233,t,14,INK,True,'center')
    for i,r in enumerate(loc):
        u,v=r['x0'],r['y0'];win=np.s_[v:v+48,u:u+48];q=420/256
        color='#51E6D2' if i==0 else '#FFBE3F'
        a.rect(65+u*q,288+v*q,48*q,48*q,'none',color,2.2,9)
        yy=264+i*275
        for j,t in enumerate([x,pred(sid,'B')[7],pred(sid,'D')[7],y[7]]):a.im(590+209*j,yy,191,t[win])
        a.rect(590,yy+220,24,9,color)
        a.tx(628,yy+224,('改善最多' if not i else '改善最少')+f"     MAE    {r['B_mae']:.4f} → {r['D_mae']:.4f}       误差减少值   {signed(r['gain'])}",13.5,TEXT,True)
    a.tx(275,756,'第 8 层  ·  两处极值示例',13,NOTE,False,'center')
    if idx:a.save(idx+'_'+short(sid)+'_局部放大')
    else:a.save(short(sid)+'_局部放大',PANEL/'06_局部放大',False,145)
    return loc
def contact(sid):
    dest=PANEL/'07_全层总览';dest.mkdir(exist_ok=True)
    ims={k:pred(sid,k) for k in ('input','B','D','E','F','H2')};y,m,z=label(sid)
    a=Image.new('RGB',(2252,4330),'white');d=ImageDraw.Draw(a)
    def txt(x,y,t,size=25,color=INK,bold=True,an='lm'):
        font=ImageFont.truetype(str(TEMP/('CN-Bold.otf' if bold else 'CN-Regular.otf')),size)
        d.text((x,y),t,font=font,fill=color,anchor=an)
    txt(48,56,short(sid)+'    /    15 层折外结果',39,INK)
    txt(2202,56,'0.2 T → 3 T     ·     北邮公开数据',25,TEAL,an='rm')
    for j,k in enumerate(['低场 T1','B  ·  T1','E  ·  加 T2','F  ·  加 FLAIR','D  ·  三序列','H2  ·  双路','3 T 参考','D 绝对误差']):
        txt(242+j*264,138,k,24,TEXT,an='mm')
    for i in range(15):
        top=174+i*268;txt(54,top+124,f'{i+1:02d}',22,NOTE,an='mm')
        for j,k in enumerate(['input','B','E','F','D','H2','ref','err']):
            img=ims[k][i] if k in ims else y[i] if k=='ref' else colormaps['magma'](np.clip(errors(sid,'D')[i]/.4,0,1))[...,:3]
            a.paste(normim(img),(114+j*264,top))
    txt(49,4252,'图像范围 0–1。误差范围 0–0.4，越亮表示误差越大。每行对应一个真实低场层位，参考图重采样至同一网格。',24,NOTE,False)
    a.save(dest/(short(sid)+'_15层总览.png'))
def main():
    for i,key in enumerate(['min','median','max']):case(examples[key],str(18+i))
    compare(examples['median'],'BEFD','双序列比较','实验四','21')
    compare(examples['median'],['D','Dflip','mix4','mix8'],'增强推断','补充实验','22')
    local(examples['min'],'23')
    compare(examples['median'],['D','R9','H2','H4'],'双路融合比较','补充实验','26')
    crops=[]
    for s in IDS:
        case(s);compare(s,'BEFD','双序列比较','实验四');compare(s,['D','Dflip','mix4','mix8'],'增强推断','补充实验')
        compare(s,['D','R9','H2','H4'],'双路融合比较','补充实验')
        crops.extend(local(s));contact(s)
    putcsv(TAB/'local_windows.csv',crops)
if __name__=='__main__':main()
