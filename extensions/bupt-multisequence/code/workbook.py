"""Traceable long tables and linked workbook. Means and differences retain full precision."""
from insights import *
import xlsxwriter as xw
import openpyxl
from design import putcsv
def make_inputs():
    putcsv(TAB/'team_original.csv',[dict(**r,origin='16b9a8f / subject-fidelity / tables/transfer.csv') for r in repo.values()])
    putcsv(TAB/'aux_registration.csv',group_csv('aux/registration.csv'))
    a,b=[{r['subject']:r for r in group_csv(k+'/geometry/bupt.csv')} for k in ('prep','bupt-r2')]
    edges={r['subject']:r for r in group_csv('bupt-r2/geometry/edges.csv')}
    q=[]
    for s in IDS:
        r=js('bupt-r2/qc/T1/'+s+'.json')['summary']
        q.append(dict(subject=s,layers=15,xy=float(b[s]['input_xy_mm']),spacing=float(b[s]['through_mm']),
          init_dice=float(a[s]['dice']),final_dice=float(b[s]['dice']),mi_initial=float(a[s]['mi_inside']),mi_final=float(b[s]['mi_inside']),
          vs4mm=float(b[s]['mi_minus_best_4mm']),vs_mirror=float(b[s]['mi_minus_mirror']),coverage=r['coverage'],edgecheck=float(edges[s]['mean_delta']),status=r['status']))
    putcsv(TAB/'registration.csv',q)
    papers=[]
    for s in IDS:
        papers.append(dict(subject=s,**{m:who(s,m) for m in ARMS},**{c:pair(s,c) for c in ['D-B','B-A','D-C','interaction','E-B','F-B']},
              H4=who(s,'H4'),H4_vs_D=pair(s,'H4-D'),case=qlabel(s)))
    putcsv(TAB/'ssim_wide.csv',papers)
    qc=js(RES/'scored.json')
    assert set(qc['tables'])=={'person','slice','adjacent','crosscheck'}
    re=sum([rows('replay_'+str(j)) for j in [0,1]],[])
    assert len(re)==80 and len(set((q['subject'],q['method']) for q in re))==80
    putcsv(TAB/'weight_replay.csv',sorted(re,key=lambda q:(q['subject'],q['method'])))
    putcsv(TAB/'sample_protocol.csv',[dict(method=k,input=LAB[k],category='参照' if k in ('input','zero') else '主实验' if k in ARMS else '增强推断' if k in ('Dflip','mix4','mix8') else '补充路径') for k in METHODS])
TR={'method':'方法','subject':'受试者','metric':'指标','ssim':'SSIM ↑','psnr':'PSNR (dB) ↑','mae':'MAE ↓','edge_mae':'强边缘 MAE ↓',
'interior_mae':'其余区域 MAE ↓','grad_mae':'梯度 MAE ↓','adj_diff_mae':'层间差分 MAE ↓','adj_ratio':'层间幅度比','adj_dev':'幅度比距 1','bias':'平均偏差',
'comparison':'配对比较','mean':'人均值','sd':'样本标准差','median':'中位数','ci_low':'95% 下限','ci_high':'95% 上限','min':'最小值','max':'最大值',
'improved':'改善人数','tied':'持平人数','decreased':'数值下降人数','increased':'数值上升人数','n':'人数','slice':'层号','n_mask':'有效像素','n_ssim':'有效窗口',
'n_edge':'强边缘像素','n_pair':'层间有效对','n_interior':'其余内部像素','mse':'均方误差','start':'起始层','end':'结束层','case':'选例状态','interaction':'交互项',
'train':'训练者清单','lr':'学习率','seed':'种子','batch':'批量','epoch':'轮次','epochs':'轮数','parameters':'参数量','seconds':'秒','peak_mib':'显存峰值 MiB',
'foreground':'有效区占比','gpu':'显卡号','anchor_train':'训练快照对象','loss':'训练损失','scale':'梯度缩放','masked_mae':'训练 MAE','layers':'层数',
'xy':'原始面内 mm','spacing':'层中心距 mm','init_dice':'初始 Dice','final_dice':'复核 Dice','mi_initial':'初始互信息','mi_final':'复核互信息','vs4mm':'互信息比移位高',
'vs_mirror':'互信息比镜像高','coverage':'覆盖率','status':'状态','sequence':'序列','mi_before':'初始互信息','mi_after':'最终互信息','dice_before':'初始 Dice','dice_after':'最终 Dice',
'min_edge_coverage':'首尾最小保留比','stage':'采用步骤','mm':'位移 mm','band':'层段','id':'受试者','excluded':'剔除的结果','weight':'本地权重路径','d_ssim':'SSIM 差','type':'类型',
'reference':'参考差分幅度','prediction':'预测差分幅度','input':'输入说明','category':'实验类别','max_abs':'最大绝对差','mean_abs':'平均绝对差','origin':'原始表来源','H4_vs_D':'H4−D',
'edgecheck':'叠图边缘检查','width':'宽度','height':'高度','valid':'有效像素','role':'位置','gain':'减少的误差','x0':'左上角横坐标','y0':'左上角纵坐标','B_mae':'B 的 MAE','D_mae':'D 的 MAE'}
for k in METRICS:TR[k+'_sd']=TR[k].rstrip(' ↓↑')+' 标准差'
TR.update(mean_signal="前景外均值",p95_signal="前景外 P95",above_point1="大于 0.1 比例",effective_area="评分像素数",outside_area="前景外像素数")
TR.update(description='方法说明',source='来源',group_id='组内编号',delta_ssim='ΔSSIM 对 M',delta_psnr='ΔPSNR 对 M (dB)',delta_mae='ΔMAE 对 M',H2_vs_D='H2−D')
TABS=[
('汇总','report_summary','M 为小组单层微调。差值为该行均值减去 M，按 10 人等权。各组来源见末列。'),
('小组逐人','group_people','小组原表 10 人 × 3 种方法。B 编号仅在本表使用，和扩展实验的 P 编号不作逐人匹配。'),
('按人对照','ssim_wide','扩展实验十人 SSIM。差值为左减右，正值代表提高。交互项为 (D−C)−(B−A)。'),
('配对差和区间','contrasts','指标差为左方法减右方法。误差降低表示改善。层间幅度比和平均偏差不指定方向。'),
('逐人指标','person','每行是一个人的完整留出结果。按有效像素或有效窗口汇总，不按切片简单平均。'),
('逐人变化','subject_deltas','同一人不同方法的有符号差。交互项只作探索。'),
('逐层指标','slice','逐层结果仅用于定位细节。每位受试者有 15 个层位，层号从 1 开始。'),
('相邻层','adjacent','对相邻实测层比较预测与参考差分，使用两层共同的内部区域。'),
('空间分层','strata','1–5、6–10、11–15 为实测层段。ends 为两端，middle13 为其余 13 层。'),
('剔除一人复核','leave_one_result_out','逐次剔除一人的已有结果，对余下 9 人求平均差。没有重新训练。'),
('各法区间','method_intervals','10 人的 10,000 次重采样均值百分位区间。留一训练集有重叠。'),
("背景复核","background","只看低场前景外的输出信号。比例为强度超过 0.1 的背景像素比例，未将此项计入正式评分。"),
('敏感性','sensitivity','参考图平移后在同一个收缩区域上计算。1、2 mm 是四个方向的等权平均。'),
('位移明细','spatial_perturbations','dx、dy 为空间像素位移，面内分辨率为 1 mm。未寻找最佳位移。'),
('高低场配准','registration','原始配准和小组二次配准结果。互信息检查在共同内部区域上完成。'),
('辅助序列配准','aux_registration','只使用低场序列。旋转为旋转向量分量。阶段 0 表示保留扫描坐标。'),
('KCL训练','source_epochs','扩展实验的预训练记录。W 为预热，单层网络为 A 至 F 的起点。每两轮验证一次。'),
('留一训练','history','本轮每折固定 40 轮。单层复核仅供检查训练过程，汇报基线 M 使用小组原始成绩。'),
('权重记录','folds','各权重只适用于相应的留出者。文件路径相对 work 工作目录。'),
('指标复算','crosscheck','各项为两种计算路径的最大或对应绝对差，采用双精度。'),
('权重复推','weight_replay','独立重建输入，重新载入每份权重。逐张输出与已保存的折外预测比较。'),
('局部窗口','local_windows','第 8 层的探索性窗口。原点为图像左上角，坐标从 0 开始。'),
('原仓库','team_original','小组原表。adapt 对应单层微调 M，scratch 为从头训练，diff 为两者的均值差。'),
('方法','sample_protocol','A、C 重复中心层，B、D、E、F 使用真实邻层。所有序列名称均指低场输入。')]
def is_number(t):
    try:return np.isfinite(float(t))
    except (ValueError,TypeError):return False
def display(t):
    if not isinstance(t,str):return t
    for s in IDS:t=t.replace(s,short(s))
    return t
def report_items(src):
    if src=='report_summary':return list(display_rows())
    if src=='group_people':return group_people()
    if src=='sample_protocol':
        return [dict(method=r['method'],input=r['description'],category=r['source']) for r in display_rows()]
    selected=[]
    for r in rows(src):
        if src=='ssim_wide':
            r.pop('M')
            ident=r['subject']
            r.update(H2=who(ident,'H2'),H2_vs_D=pair(ident,'H2-D'))
        if src!='team_original':
            if r.get('method') in ('M','zero'):
                if src in ('folds','weight_replay','history','source_epochs'):
                    r['method']='单层预训练' if src=='source_epochs' else '单层复核'
                else:continue
            if set(r.get('comparison','').split('-')).intersection({'M','zero'}):continue
        selected.append(r)
    return selected

def main():
    make_inputs()
    csvdir=DATA/'CSV';csvdir.mkdir(exist_ok=True)
    # CSV mirrors the presentation workbook. The original run tables stay in TAB.
    path=DATA/'北邮多序列实验.xlsx';book=xw.Workbook(str(path),{'strings_to_urls':False,'strings_to_formulas':False})
    book.set_properties({'title':'北邮 0.2 T 到 3 T 逐人比较','author':'智能医学影像技术实验'})
    def fmt(**kw):return book.add_format(dict(font_name='Microsoft YaHei',font_size=10,valign='vcenter',**kw))
    title=book.add_format(dict(font_name='Microsoft YaHei',font_size=14,bold=True,bg_color=INK,font_color='white',valign='vcenter',indent=1))
    note=fmt(bg_color=PALE,font_color=TEXT,indent=1)
    head=fmt(bg_color=TEAL,font_color='white',bold=True,align='center')
    link=fmt(font_color=TEAL,underline=True,bold=True,indent=1)
    index=book.add_worksheet('阅读索引')
    index.hide_gridlines(2);index.set_column('A:A',23);index.set_column('B:B',12);index.set_column('C:H',19)
    index.merge_range('A1:H1','北邮公开配对   /   多序列与邻层比较',title);index.set_row(0,36)
    comments=[
      f"小组单层 M   SSIM {shown('M'):.6f}，PSNR {shown('M','psnr'):.6f} dB，MAE {shown('M','mae'):.6f}。双路 H2 相对 M 的 SSIM 均值差为 {signed(vs_group('H2'))}。",
      f"主比较   B 的平均 SSIM 为 {avg('B'):.4f}，D 为 {avg('D'):.4f}。配对差 {signed(diff('D-B'))}，有 {win('D-B')} 人提高，95% 描述区间 {ci()}。",
      f"实验四   相对 B，E 的平均 SSIM 变化为 {signed(diff('E-B'))}，F 为 {signed(diff('F-B'))}。H4 为另列的增强候选。",
      'P01 至 P10 是本轮编号。与原仓库 B 编号不可直接对应。数据和指标只用于课程实验。',
      'SSIM、PSNR 越高越好，MAE 和差分误差越低越好。幅度比以 1 为参照，层间保真不能替代医学评价。']
    for i,t in enumerate(comments,1):index.merge_range(i,0,i,7,t,note);index.set_row(i,24)
    index.write(7,0,'点击打开工作表',head);index.write(7,1,'记录数',head);index.merge_range(7,2,7,7,'读表说明',head);index.set_row(7,25)
    index.freeze_panes(8,0);index.set_landscape();index.fit_to_pages(1,1)
    formats={}
    for style,bg in [('a','#FFFFFF'),('b','#F1F6F9'),('B',ICE),('D',MINT),('H4','#F5EDF4')]:
        for kind,nf in [('s','General'),('f','0.000000;[Red]-0.000000;0.000000'),('i','0'),('tiny','0.00E+00')]:
            formats[style,kind]=fmt(bg_color=bg,font_color=INK,align='left' if kind=='s' else 'right',indent=1,num_format=nf)
    counts={}
    for i,(name,src,helptext) in enumerate(TABS,8):
        rec=report_items(src);cols=list(rec[0]);n=len(cols);counts[name]=len(rec)
        putcsv(csvdir/(src+'.csv'),rec)
        index.write_url(i,0,"internal:'"+name+"'!A1",link,name);index.write(i,1,len(rec),formats[('a' if i%2 else 'b'),'i'])
        index.merge_range(i,2,i,7,helptext,formats['a' if i%2 else 'b','s']);index.set_row(i,22)
        ws=book.add_worksheet(name);ws.hide_gridlines(2);ws.freeze_panes(4,2);ws.set_zoom(90);ws.set_default_row(20)
        ws.set_landscape();ws.fit_to_pages(1,0);ws.repeat_rows(0,3);ws.set_tab_color(TEAL if i<13 else BLUE if i<21 else NOTE)
        ws.write_url(0,0,"internal:'阅读索引'!A1",link,'返回索引')
        ws.merge_range(0,1,0,max(n-1,5),name+'   /   '+format(len(rec),',')+' 条记录',title);ws.set_row(0,32)
        ws.merge_range(1,0,1,max(n-1,6),helptext,note);ws.set_row(1,25)
        ws.set_row(2,5);ws.set_row(3,28)
        for j,k in enumerate(cols):
            header=TR.get(k,k) if src!='crosscheck' else ({'subject':'受试者','method':'方法'}.get(k,k+' 绝对差'))
            w=16 if j else 18
            if k in ('started_utc','completed_utc'):w=41
            if k=='train':w=54
            if k in ('origin','weight'):w=58
            if k in ('input','description'):w=32
            if k in ('method','source','category'):w=22
            if k in ('metric','case'):w=21
            if 'sha256' in k or k=='lock':w=74
            w=max(w,6+sum(2 if ord(c)>255 else 1 for c in header))
            ws.set_column(j,j,w);ws.write(3,j,header,head)
        if n<7:ws.set_column(n,6,18)
        for irow,q in enumerate(rec,4):
            s='a' if irow%2==0 else 'b'
            if src=='report_summary' and q['method'] in ('M','D','H2'):s={'M':'B','D':'D','H2':'H4'}[q['method']]
            if src in ('subject_deltas','contrasts') and q['comparison']=='D-B':s='D'
            for j,k in enumerate(cols):
                v=q[k]
                if src=='report_summary' and k.startswith('delta_'):
                    address='DEF'[CORE_METRICS.index(k[6:])]
                    row0=5+DISPLAY_METHODS.index('M')
                    ws.write_formula(irow,j,'='+address+str(irow+1)+'-$'+address+'$'+str(row0),formats[s,'f'],float(v))
                elif is_number(v):
                    kind='tiny' if src in ('crosscheck','weight_replay') and k not in ('subject','method') else 'i' if str(v).lstrip('-').isdigit() else 'f'
                    ws.write_number(irow,j,float(v),formats[s,kind])
                else:
                    if k=='metric':v=TR.get(v,v)
                    v=display(v) if k in ('subject','train','anchor_train','excluded','id') else v
                    ws.write(irow,j,v,formats[s,'s'])
        ws.autofilter(3,0,3+len(rec),n-1)
        if src=='ssim_wide':
            for k in ['D-B','E-B','F-B','interaction','B-A','D-C','H4_vs_D','H2_vs_D']:
                j=cols.index(k)
                ws.conditional_format(4,j,3+len(rec),j,{'type':'3_color_scale','min_color':'#F2CBAA','mid_type':'num','mid_value':0,'mid_color':'#FFFFFF','max_color':'#91D4C6'})
    book.close()
    wb=openpyxl.load_workbook(path,read_only=True,data_only=True)
    assert all(wb[k].max_row==n+4 for k,n in counts.items())
    for i,k in enumerate(DISPLAY_METHODS,5):
        assert wb['汇总'].cell(i,1).value==k
        for j,t in enumerate(CORE_METRICS,4):
            assert abs(wb['汇总'].cell(i,j).value-shown(k,t))<1e-12
            assert abs(wb['汇总'].cell(i,j+3).value-vs_group(k,t))<1e-12
    assert wb['按人对照'].cell(5,1).value=='P01'
    wb.close();print('Workbook checked:',len(counts)+1,'tabs',sum(counts.values()),'data rows',flush=True)
if __name__=='__main__':main()
