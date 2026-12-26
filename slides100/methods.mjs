import fs from "node:fs/promises";
import assert from "node:assert/strict";
import {cover,page,note,pair,table,text,theme,plot,chartStyle} from "./layout.mjs";
import {buildCover} from "./assets.mjs";

export const json=async p=>JSON.parse((await fs.readFile(p,"utf8")).replace(/^\uFEFF/,""));
export const csv=async p=>{
    const [header,...lines]=(await fs.readFile(p,"utf8")).trim().replace(/^\uFEFF/,"").split(/\r?\n/);
    const fields=header.split(",");
    return lines.map(line=>{
        const row=line.split(",");
        assert.equal(row.length,fields.length,p);
        return Object.fromEntries(fields.map((field,i)=>[field,row[i]]));
    });
};
export const f=(value,d=4)=>{
    assert(value!=="" && Number.isFinite(Number(value)),"Missing or nonfinite value: "+value);
    return Number(value).toFixed(d);
};
export const mean=values=>values.reduce((sum,n)=>sum+Number(n),0)/values.length;
export const split=await json("splits/kcl_v1.json");
export const q={T1:await csv("artifacts/qc/T1/summary.csv"),T2:await csv("artifacts/qc/T2/summary.csv")};
const ids=[...split.train,...split.val,...split.test];
assert.deepEqual([split.train.length,split.val.length,split.test.length],[16,3,4]);
assert.equal(new Set(ids).size,23);
for(const rows of Object.values(q)){
    assert.deepEqual(rows.map(row=>row.subject).sort(),[...ids].sort());
    assert(rows.every(row=>row.status==="ok"));
}
const slices=(seq,subset)=>q[seq].filter(row=>subset.includes(row.subject)).reduce((s,row)=>s+Number(row.slices),0);
export const names={I:"低场插值",A:"L1 重建",B:"条件对抗",C:"感知约束",D:"结构约束",T2:"迁移微调"};
export const t1=["A","B","C","D"];
export const stages=[...t1,"T2"];
export const highlight=(p,t,y=567)=>text(p,"Finding",t,61,y,1158,68,{size:18,bold:true,color:theme.accent});
export const heading=(p,t,x,y,w)=>text(p,"Panel heading",t,x,y,w,37,{size:18,bold:true,color:theme.ink});
export const rule={style:"solid",fill:"#D7E4E5",width:1};
export const axis={visible:true,textStyle:chartStyle(13.5),line:rule,majorGridlines:null};
const catalog="https://github.com/OpenNeuroDatasets/ds006557";
const paper="https://pmc.ncbi.nlm.nih.gov/articles/PMC12529345/";
const QC="KCL 数据集 T1、T2 各 23 对扫描的配准质量记录。";

export async function methods(){
    const title=cover(await buildCover());
    note(title,["本研究比较不同损失函数对跨场强脑磁共振图像合成的影响，并评估由 T1 加权影像向 T2 加权影像迁移的表现。"],
         [catalog,"封面为 KCL 数据集的实测 3 T T1 加权轴位影像。"]);
    {
        const p=page("研究对象与数据划分",
            "KCL 公开数据集包含 23 名受试者同日采集的 0.064 T 和 3 T 脑 MRI，每人均有 T1 和 T2 两种序列",
            "KCL 超低场脑 MRI 数据集，OpenNeuro ds006557（2025）。切片数按预处理后保留的配对层面统计。");
        const cells=[["数据集","受试者人数","T1 切片对","T2 切片对"]];
        for(const [subset,label] of [[split.train,"训练集"],[split.val,"验证集"],[split.test,"测试集"],[ids,"合计"]]){
            cells.push([label,String(subset.length),String(slices("T1",subset)),String(slices("T2",subset))]);
        }
        table(p,cells,[175,180,169,169],{y:201,rh:76,highlight:4});
        pair(p,795,190,418,"研究目标","以低场影像合成同层面的高场影像，\n以配准后的实测 3 T 影像为参照，\n比较不同训练目标的重建效果。",142);
        pair(p,795,395,418,"按受试者划分","同一人的全部切片归入同一集合。\n两种序列采用相同划分，以避免\n跨序列信息泄漏。",155);
        note(p,["研究对象按受试者独立划分，训练集用于参数优化，验证集用于选择模型，测试集用于比较合成结果。",
            "低场 T1 的采样层厚为 5 mm，高场 T1 的采样层厚为 1 mm。配准与插值能统一采样位置，无法补回缺失的层间信息。"],
            [catalog,paper+"，第 2.2 节","受试者划分清单与两种序列的有效切片统计。"]);
    }
    {
        const p=page("影像预处理与配准质量",
            "对低场影像进行非局部均值去噪，以互信息为目标完成六自由度刚性配准",
            "KCL 两种序列各含 23 对扫描。前景 Dice 衡量头部区域的重叠程度，不能直接反映脑内局部结构的配准精度。");
        const metric=k=>[q.T1,q.T2].map(rows=>mean(rows.map(v=>v[k])));
        const [d1,d2]=metric("foreground_dice");
        const series=[["中心对齐","mi_initial","#638593"],["刚性配准","mi_final","#00766C"]];
        plot(p,"bar",{position:{left:60,top:176,width:595,height:438},title:"两种序列的平均互信息",
            categories:["T1 加权影像","T2 加权影像"],
            series:series.map(([name,key,fill])=>({name,fill,values:metric(key),valuesFormatCode:"0.000"})),
            barOptions:{direction:"column",grouping:"clustered",gapWidth:90},
            dataLabels:{showValue:true,showLegendKey:false,showCategoryName:false,showSeriesName:false,showPercent:false,
                showBubbleSize:false,position:"outEnd",textStyle:chartStyle(13.5,true),numberFormatCode:"0.000",numberFormatSourceLinked:false},
            xAxis:axis,yAxis:{...axis,min:0,max:.8,majorUnit:.2,numberFormatCode:"0.0",majorGridlines:rule}
        },"KCL 配准质量统计。T1 与 T2 分别取 23 名受试者在中心对齐和刚性配准后的互信息均值。");
        pair(p,705,182,509,"空间与灰度标准化","按低场头部前景确定切片位置，面内采样\n间距统一为 1 mm。两种场强的影像分别\n按前景灰度均值和标准差归一化。",152);
        pair(p,705,396,509,"前景区域重叠度","配准后，T1 平均前景 Dice 为 "+f(d1,3)+"，\nT2 为 "+f(d2,3)+"。前景掩膜包含头皮等组织，\n评价范围超出脑实质。",152);
        note(p,["以最大连通域和形态学处理提取头部前景，保留前景占比达到 6% 的轴位切片。标准化灰度截断至正负 3 个标准差后线性映射到 0 至 1。",
            "配准采用两个分辨率层级。旋转幅度超过 25° 时限制搜索范围并重新优化，再检查互信息、覆盖率和前景重叠程度。"],
            [QC,"训练与验证阶段使用 256 × 256 的配对轴位切片。"]);
    }
    {
        const p=page("基于 U-Net 的四种 T1 图像合成方法",
            "先以像素重建损失共同预训练 10 轮，再从相同权重出发，分别训练 100 轮",
            "T1 训练方案。L1 损失权重为 100，条件对抗损失权重为 1，感知损失和结构相似性损失的权重均为 10。");
        table(p,[["方法","生成器的损失函数","比较目的"],
            ["L1 重建","像素 L1 损失","建立像素重建基线"],
            ["条件对抗","L1 损失与条件对抗损失","评估局部判别器的作用"],
            ["感知约束","在条件对抗基础上加入感知损失","评估 VGG16 特征约束的增量效应"],
            ["结构约束","L1 损失与结构相似性损失","评估局部结构相似性约束的作用"]],
            [187,494,479],{y:182,rh:65,alignFrom:3,first:true});
        text(p,"Training design","四种方法使用相同的样本次序与几何增强。条件对抗和感知约束方法均采用 PatchGAN 判别器，\n对 70 × 70 像素的局部区域进行判别。",61,537,1158,94,{size:17});
        note(p,["生成器采用八级 U-Net，通过跳跃连接保留空间信息。感知损失取自冻结的 VGG16 网络第三个卷积模块的末层激活。",
            "每批包含 4 对切片。输入、参照和掩膜采用相同的旋转、缩放与平移参数。结构相似性损失仅在前景完整覆盖的窗口计算。"],
            ["本研究的网络结构、训练目标与数据增强方案。"]);
    }
}
