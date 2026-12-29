"""Read-only access to the locked, full-precision results for all presentation products."""
from layout import *
from design import group_csv
assert (RES/'summary.json').exists()
means={r['method']:r for r in rows('means')}
intervals={(r['method'],r['metric']):r for r in rows('method_intervals')}
subjects={(r['subject'],r['method']):r for r in rows('person')}
slices={(r['subject'],r['method'],int(r['slice'])):r for r in rows('slice')}
con={(r['comparison'],r['metric']):r for r in rows('contrasts')}
delta={(r['subject'],r['comparison']):r for r in rows('subject_deltas')}
examples={r['type']:r['subject'] for r in rows('cases')}
strata={(r['subject'],r['method'],r['band']):r for r in rows('strata')}
repo={r['method']:r for r in group_csv(TEAM/'tables/transfer.csv')}
def avg(m,k='ssim'):return num(means[m],k)
def who(s,m,k='ssim'):return num(subjects[s,m],k)
def cut(s,m,j,k='ssim'):return num(slices[s,m,j],k)
def diff(c,k='ssim'):return num(con[c,k],'mean')
def win(c,k='ssim'):return int(con[c,k]['improved'])
def pair(s,c='D-B',k='ssim'):return num(delta[s,c],k)
def ci(c='D-B',k='ssim',places=4):
    return '［'+ '，'.join(f"{num(con[c,k],s):+.{places}f}" for s in ('ci_low','ci_high'))+'］'
def vector(c='D-B',k='ssim'):return np.array([pair(s,c,k) for s in IDS])
def direction(x,d=4,inc='提高',dec='降低'):
    if abs(x)<.5*10**(-d):return '基本持平'
    return (inc if x>0 else dec)+(' %.*f'%(d,abs(x)))
def verb(c='D-B',k='ssim',d=4):return direction(diff(c,k),d)
def signed(x,d=4):
    if abs(x)<.5*10**(-d):return f'{0:.{d}f}'
    return f'{x:+.{d}f}'.replace('-','−')
def range_str(a,d=4):return f'{min(a):.{d}f} 至 {max(a):.{d}f}'
def table3(m):return [f"{avg(m,k):.{d}f}" for k,d in [('ssim',4),('psnr',2),('mae',4)]]
def expname(k):return dict(min='差值最小',median='最接近中位数',max='差值最大')[k]
def qlabel(sid):
    return next((expname(k) for k,v in examples.items() if v==sid),'完整记录')
def plain(x):return str(x).replace('-','−')

# The archived fold results retain their original names. Reporting uses the
# group's published single-layer transfer means, never its anonymised IDs as
# substitutes for the identifiers in our imaging and paired tables.
GROUP_METHODS={'zero':'zero','scratch':'scratch','M':'adapt'}
GROUP_LABEL={'zero':'KCL 直接推断','scratch':'北邮从头训练','M':'单层 T1 微调'}
DISPLAY_METHODS=('zero','scratch','M','A','B','C','D','E','F','R9','Dflip','R9flip','mix4','mix8','H2','H4','input')
CORE_METRICS=('ssim','psnr','mae')
def shown(m,metric='ssim'):
    if m in GROUP_METHODS:
        if metric not in CORE_METRICS:raise ValueError('Unpublished group endpoint: '+metric)
        return num(repo[GROUP_METHODS[m]],metric)
    return avg(m,metric)
def vs_group(m,metric='ssim'):
    return shown(m,metric)-shown('M',metric)
def shown3(m):
    return [f'{shown(m,metric):.{places}f}' for metric,places in zip(CORE_METRICS,(4,2,4))]
def display_rows():
    for k in DISPLAY_METHODS:
        yield dict(method=k,description=GROUP_LABEL.get(k,LAB.get(k)),n=10,
               **{key:shown(k,key) for key in CORE_METRICS},
               **{'delta_'+key:vs_group(k,key) for key in CORE_METRICS},
               source='小组原始结果' if k in GROUP_METHODS else '低场输入' if k=='input' else '扩展实验')
def group_people():
    import statistics
    raw=group_csv(TEAM/'raw/transfer.csv')
    assert len(raw)==len({r['case'] for r in raw})==10
    output=[]
    for k,src in GROUP_METHODS.items():
        results=[dict(group_id=r['case'],method=k,description=GROUP_LABEL[k],layers=int(r['layers']),
                 **{t:float(r[src+'_'+t]) for t in CORE_METRICS}) for r in raw]
        for t in CORE_METRICS:
            assert abs(statistics.mean(row[t] for row in results)-shown(k,t))<5.01e-7
        output.extend(results)
    return output
