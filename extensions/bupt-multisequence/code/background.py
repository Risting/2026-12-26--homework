"""Training snapshots motivate an unscored, low-mask-only audit of residual background signal."""
from insights import *
from design import putcsv
def main():
    out=[]
    for s in IDS:
        roi=aux(s,'roi_low').astype(bool);target=label(s)[1]
        assert not (target&~roi).any()
        for method in METHODS:
            p=pred(s,method)
            bg=p[~roi]
            out.append(dict(subject=s,method=method,mean_signal=float(bg.mean()),p95_signal=float(np.quantile(bg,.95)),above_point1=float((bg>.1).mean()),
                     effective_area=int(target.sum()),outside_area=int((~roi).sum())))
    putcsv(TAB/'background.csv',out)
    q=examples['median'];roi=aux(q,'roi_low').astype(bool)[7]
    a=Sheet('评分区域外仍可能出现残余信号','上排为原始预测，下排仅为了观察背景，将低场头部前景遮黑。正式指标不使用任何后处理后的预测。','补充质控',
      '24    /    '+short(q)+'    ·    第 8 层',
      '前景只根据低场 T1 提取。图下数字是 10 人各自前景外平均信号的等权均值，无参考目标。下排显示范围为 0–0.20。')
    for i,k in enumerate(['M','B','D','H2','H4']):
        x=70+i*300
        v=pred(q,k)[7]
        a.im(x,236,257,v,k+'   '+LAB[k],s=13.5,lc=COL[k])
        a.im(x,511,257,np.where(roi,0,v),cmap='magma',high=.2)
        val=np.mean([r['mean_signal'] for r in out if r['method']==k])
        a.tx(x+128,789,f'背景均值  {val:.4f}',12.5,NOTE,True,'center')
    a.save('24_有效区外的残余信号')
if __name__=='__main__':main()
