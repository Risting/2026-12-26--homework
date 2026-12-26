import {page,note,pair,table,text,plot,chartStyle,theme} from "./layout.mjs";
import {f,names,stages,t1,highlight,axis,rule} from "./methods.mjs";
import {main,main2,baseline,baseline2,winner,fixed,selected,pm,val,delta,blockSeries} from "./statistics.mjs";
import {t1Images,t1Errors,t2Images} from "./visuals.mjs";
import {axial} from "./assets.mjs";
import {image} from "./layout.mjs";

const held="KCL 测试集共 4 人。每人先汇总全部有效层面，再等权计算均值和样本标准差。";
const selection="训练过程中每两轮验证一次，共 50 次。模型选择仅依据验证集，测试集不参与权重选择。";
const metrics="结构相似性指数（SSIM）与峰值信噪比（PSNR）越高越好，平均绝对误差（MAE）越低越好。";
const selectedSource="100 轮实验中各方法经验证集选定的权重及对应的受试者级评估结果。";
const curveColors=["#245FA2","#B6530C","#784D9B","#007468","#535F72"];
const seriesFor=key=>stages.map((m,i)=>({
    name:m==="T2"?"T2 微调":names[m],values:blockSeries(m,key),valuesFormatCode:"0.0000",
    marker:{symbol:"none"},line:{style:"solid",width:3,fill:curveColors[i]}
}));
function curve(p,x,title,key){
    const series=seriesFor(key);
    const values=series.flatMap(s=>s.values);
    const interval=key==="l1"?.005:.05;
    const lower=Math.max(0,Math.floor(Math.min(...values)/interval-.2)*interval);
    const upper=Math.ceil(Math.max(...values)/interval+.2)*interval;
    const majorUnit=(upper-lower)/interval>7?2*interval:interval;
    const source=key==="l1"?"每 10 轮取未加权的像素 L1 训练损失均值。":"每 10 轮取五次验证集 SSIM 均值，每次验证均包括同一组 3 名受试者。";
    plot(p,"line",{position:{left:x,top:174,width:566,height:405},title,
        series,categories:Array.from({length:10},(_,i)=>String((i+1)*10)),
        xAxis:{...axis,textStyle:chartStyle(12.5)},
        yAxis:{...axis,min:lower,max:upper,majorUnit,numberFormatCode:key==="l1"?"0.000":"0.00",majorGridlines:rule},
        lineOptions:{grouping:"standard",smooth:false},
        legend:{position:"bottom",overlay:false,textStyle:chartStyle(11.5)}
    },"KCL 100 轮训练逐轮记录。"+source+"横坐标为每个区间结束的轮次。");
}

function training(){
    const p=page("训练损失与验证集结构相似性",
        "横坐标为每 10 轮训练区间的末轮，曲线分别表示该区间的平均像素误差与平均结构相似性指数（SSIM）",
        "四种 T1 方法与 T2 迁移微调均训练 100 轮。每个区间包含 10 个训练损失值和 5 次验证结果。");
    curve(p,56,"训练集像素 L1 损失","l1");
    curve(p,656,"验证集 SSIM","ssim");
    const diff=key=>{const a=blockSeries(winner,key);return a.at(-1)-a[0];};
    highlight(p,names[winner]+"方法最后 10 轮较最初 10 轮的 L1 损失"+delta(diff("l1"))+"，验证集 SSIM "+delta(diff("ssim"))+"。",580);
    note(p,["不同方法的损失函数包含不同约束，因此左图仅比较各方法共有的像素损失项。曲线按互不重叠的 10 轮区间汇总。",
        "T2 微调采用 T1 像素重建模型的权重初始化。两种序列的图像对比度和目标分布不同，不宜直接按损失值高低进行跨序列排序。"],
        ["100 轮训练的逐轮 L1 损失与每两轮验证的 SSIM 记录。","区间均值仅用于展示趋势，未用于模型选择。"]);
}

function validation(){
    const p=page("模型选择与验证结果",
        "在 3 名验证受试者上按方法独立选择权重，再从四种 T1 方法中确定主模型",
        "验证集指标为受试者等权均值。候选模型的 SSIM 差距不超过 0.001 时，优先选取 MAE 更低、其次 PSNR 更高的权重。");
    const rows=stages.map(m=>[m==="T2"?"T2 迁移微调":"T1 "+names[m],String(val[m].epoch),f(val[m].ssim),f(val[m].psnr,2),f(val[m].mae)]);
    table(p,[["序列与方法","选定轮次","SSIM","PSNR（dB）","MAE"],...rows],
        [302,192,212,250,204],{y:175,rh:61,highlight:stages.indexOf(winner)+1});
    const early=t1.filter(m=>+val[m].epoch<20);
    const comparison=early.length===2 && val[early[0]].epoch===val[early[1]].epoch ?
        early.map(m=>names[m]).join("与")+"均选中第 "+val[early[0]].epoch+" 轮。" : "验证集 SSIM 为 "+f(val[winner].ssim)+"。";
    text(p,"Validation criterion","T1 主模型采用"+names[winner]+"方法的第 "+val[winner].epoch+" 轮权重。"+comparison,61,563,1158,84,{size:17.5,bold:true,color:theme.accent});
    note(p,[selection,metrics,"PSNR 以归一化灰度的动态范围 1 计算。SSIM 仅在完整落入有效前景的 11 × 11 高斯窗口内汇总。"],
        ["KCL 验证集每两轮的受试者平均指标与模型选择记录。"]);
}
function measure(row){return [names[row.method],pm(row,"ssim"),pm(row,"psnr",2),pm(row,"mae")];}
function terminal(){
    const ranked=fixed.slice(1).sort((a,b)=>b.ssim-a.ssim);
    const high=ranked[0],second=ranked[1];
    const identified=f(high.ssim)!==f(second.ssim);
    const p=page("固定第 100 轮的 T1 测试结果",
        "在相同的训练轮数下比较四种方法，以低场插值为参照，报告 4 名测试受试者的均值与标准差",
        "结构相似性指数（SSIM）和峰值信噪比（PSNR）越高越好，平均绝对误差（MAE）越低越好。");
    table(p,[["方法","SSIM","PSNR（dB）","MAE"],...fixed.map(measure)],
        [252,310,288,310],{y:175,rh:61,highlight:identified?fixed.indexOf(high)+1:-1});
    const [,a,b,c,d]=fixed;
    highlight(p,"相较 L1 重建，结构约束的 SSIM "+delta(d.ssim-a.ssim)+"。相较条件对抗，感知约束的 SSIM "+delta(c.ssim-b.ssim)+"。");
    note(p,["固定第 100 轮的比较控制了训练轮数。四种方法共用的 10 轮预训练另行计算。低场插值直接使用归一化低场影像。",
        "相较 L1 重建，条件对抗的平均 SSIM "+delta(b.ssim-a.ssim)+"。测试人数有限，结果描述样本内差异。"],
        [held,"KCL 独立测试的第 100 轮四种 T1 权重与低场插值对照。"]);
}
function chosen(){
    const rank=(key,order)=>selected.slice(1).sort((a,b)=>order*(a[key]-b[key]));
    const ps=rank("psnr",-1),ss=rank("ssim",-1),ma=rank("mae",1);
    const p=page("按验证集选择权重后的 T1 测试结果",
        "各方法独立选择训练轮次，"+names[winner]+"方法采用第 "+main.epoch+" 轮权重",
        held);
    table(p,[["方法","轮次","SSIM","PSNR（dB）","MAE"],
        ...selected.map(row=>[names[row.method],row.method==="I"?"—":String(row.epoch),...measure(row).slice(1)])],
        [195,110,291,273,291],{y:175,rh:61,highlight:selected.findIndex(r=>r.method===winner)+1});
    const first=(ranking,k,d)=>ranking.filter(r=>f(r[k],d)===f(ranking[0][k],d)).map(r=>names[r.method]).join("和");
    const s=first(ss,"ssim",4),pTop=first(ps,"psnr",2),m=first(ma,"mae",4);
    const claim=s===pTop && s===m?s+"的平均 SSIM 和 PSNR 最高，平均 MAE 最低。":
        pTop===m?s+"的平均 SSIM 最高。"+pTop+"的平均 PSNR 最高，平均 MAE 最低。":
        s+"的 SSIM 最高，"+pTop+"的 PSNR 最高，"+m+"的 MAE 最低。";
    highlight(p,claim);
    note(p,["验证集决定方法与轮次，不根据测试集各指标的排名重新选择模型。",
            "主模型相较低场插值的平均 SSIM "+delta(main.ssim-baseline.ssim)+"，PSNR "+delta(main.psnr-baseline.psnr,2)+" dB，MAE "+delta(main.mae-baseline.mae)+"。"],
         [selectedSource,held,"表中并列排序按各指标的显示精度判断。"]);
}
async function conclusion(){
    const p=page("研究结论与局限性",
        "本研究基于 23 名受试者的配对脑 MRI，测试集包含 4 人，结果仅适用于该数据划分",
        "KCL 公开数据集的 0.064 T 与 3 T 同日配对研究。右图为实测 3 T T2 加权影像。");
    pair(p,62,184,660,"相对于低场插值的变化","T1 "+names[winner]+"的平均 SSIM "+delta(main.ssim-baseline.ssim)+"。\nT2 迁移微调的平均 SSIM "+delta(main2.ssim-baseline2.ssim)+"。",94);
    pair(p,62,331,660,"重建精度的解释范围","低场层厚为 5 mm，部分层间细节无法直接观测。\n整体指标不能验证局部结构与病灶边界的保真度。",96);
    pair(p,62,478,660,"外部验证","对 0.2 T 影像的适用性仍需独立配对数据验证。\n后续研究可结合局部结构测量与影像科医生盲评。",110);
    image(p,await axial("sub-HYPE10","T2","GE",138),"实测 3 T T2 加权脑影像",758,168,462,466);
    note(p,["样本量有限，测试结果仅提供描述性证据，不能据此推断其他场强或临床人群的表现。",
        "评价区域包含头皮等组织。进一步验证可分别报告脑实质和特定脑区的指标。"],
        [selectedSource,"KCL 超低场脑 MRI 公开数据集，OpenNeuro ds006557。"]);
}
export async function results(){
    training();
    validation();
    terminal();
    chosen();
    await t1Images();
    await t1Errors();
    await t2Images();
    await conclusion();
}
