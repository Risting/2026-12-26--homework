// Run this generator from code/. See slides/README.md for the runtime.
import fs from "node:fs/promises";
import assert from "node:assert/strict";
import {page,image,table,text,note,pair,finish,theme} from "./layout.mjs";
import {methods,split,csv,json,f,insight,caption} from "./methods.mjs";
import {sharp,axial} from "./assets.mjs";

const preview=process.argv.includes("--preview");
await methods({preview});
if(process.argv.includes("--methods")){
    if(!preview) throw Error("Use --preview --methods to render the methods pages.");
    await finish({preview:true});
    process.exit(0);
}
const base="artifacts/results/";
const freeze=await json(base+"freeze.json");
const winner=freeze.winner;
const rows=await csv(base+"subjects.csv");
const all=await csv(base+"summary.csv");
const files=await csv(base+"figures.csv");
const groups=["A","B","C","D"];
assert(groups.includes(winner));
const methods1=["I",...groups];
const Chinese={I:"低场插值",A:"A　像素重建",B:"B　对抗损失",C:"C　感知损失",D:"D　结构损失",T2:"T2 微调"};
const read=(seq,method,checkpoint="best")=>{
    const matches=r=>r.seq===seq&&r.method===method&&r.checkpoint===(method==="I"?"best":checkpoint);
    const list=all.filter(matches);
    assert.equal(list.length,1,JSON.stringify({seq,method,checkpoint}));
    const row=list[0];
    const bySubject=rows.filter(matches);
    assert.deepEqual(bySubject.map(v=>v.subject).sort(),[...split.test].sort());
    const keyed=Object.fromEntries(bySubject.map(v=>[v.subject,v]));
    for(const k of ["ssim","mae","psnr"]){
        const vals=bySubject.map(v=>Number(v[k]));
        const mean=vals.reduce((a,b)=>a+b)/vals.length;
        const sd=Math.sqrt(vals.reduce((a,b)=>a+(b-mean)**2,0)/(vals.length-1));
        assert(Math.abs(mean-Number(row[k]))<.00002,seq+method+k+" mean differs");
        assert(Math.abs(sd-Number(row[k+"_sd"]))<.00002,seq+method+k+" sd differs");
    }
    return {...row,keyed};
};
const I=read("T1","I"),main=read("T1",winner),I2=read("T2","I"),t2=read("T2","T2");
const plus=(val,d=4)=>(val>=0?"+":"−")+f(Math.abs(val),d);
const change=(delta,d=4)=>Math.abs(delta)<.5*10**(-d)?"基本持平":(delta>0?"上升 ":"下降 ")+f(Math.abs(delta),d);
const pm=(row,key,d)=>f(row[key],d)+" ± "+f(row[key+"_sd"],d);
const count=(model,base)=>split.test.filter(id=>Number(model.keyed[id].ssim)>Number(base.keyed[id].ssim)).length;
const metrics="测试集共 4 人。PSNR 和 SSIM 越高越好，MAE 越低越好。表中为受试者均值与样本标准差。";
const detail="artifacts/results/subjects.csv，按序列、模型和权重筛选，每个受试者等权。";
const averages="artifacts/results/summary.csv，受试者均值与样本标准差。";
const ref="artifacts/results/freeze.json，验证集选择的模型。";
const figRef="artifacts/results/figures.csv，受试者编号和切片索引。";
const fig=async name=>{
    const file=base+"figures/"+name;
    const r=files.find(item=>item.file.replaceAll("\\","/").split("/").at(-1)===name);
    if(!r) throw Error("Missing entry for "+name);
    const blob=await fs.readFile(file);
    return {blob,...r};
};
const label=v=>{const i=[...split.test].sort().indexOf(v);assert(i>=0);return "受试者 "+(i+1)};
const meanTable=r=>[Chinese[r.method],pm(r,"ssim",4),pm(r,"psnr",2),pm(r,"mae",4)];

{
    const equal=methods1.map(m=>read("T1",m,"epoch12"));
    const [i,a,b,c,d]=equal;
    assert(equal.slice(1).every(e=>Number(e.epoch)===12));
    const sorted=equal.slice(1).sort((v,w)=>Number(w.ssim)-Number(v.ssim));
    const high=sorted[0];
    const tie=f(high.ssim,4)===f(sorted[1].ssim,4);
    const p=page(tie?"同等训练轮数下的 T1 合成结果":"续训 12 轮后，"+high.method+" 组的 T1 结构相似性最高",
        "各组使用同一轮次的模型，比较结构相似性、峰值信噪比和平均绝对误差",metrics);
    table(p,[["T1 方法","SSIM","PSNR（dB）","MAE"],...equal.map(meanTable)],
          [259,306,288,307],{y:175,rh:61,highlight:tie?-1:equal.indexOf(high)+1});
    insight(p,"加入结构损失后，SSIM "+change(d.ssim-a.ssim)+"。在对抗训练上加入感知损失后，SSIM "+change(c.ssim-b.ssim)+"。",566);
    note(p,["固定 12 轮续训可以排除各组早停时间不同的影响。比较 A 与 B 可以看到对抗训练使平均 SSIM "+change(b.ssim-a.ssim)+"。",
        "SSIM 汇总完整落入评价区域的 11 × 11 高斯窗口。灰度范围固定在 0 到 1，PSNR 以各受试者的前景均方误差计算。"],
        [averages+" 使用 T1 的 epoch12 与低场插值基线。",detail,"src/kcl_mri/metrics.py。"]);
}

{
    const photo=await fig("T1_sub-HYPE20.png");
    const p=page("同一层面的 T1 生成结果与绝对误差",
        "各组分别使用验证集选出的权重。上排对比图像，下排显示与实测 3 T 参考的绝对误差",
        "T1 独立测试，"+label(photo.subject)+"，低场轴位层索引 "+photo.z+"。误差图沿用同一色标。");
    image(p,photo.blob,"低场输入、四种训练目标和实测 3 T 的同层对照与误差图",60,166,1160,405);
    insight(p,"这一层中，B 组可见竖向条纹，C 组颗粒感较强。A、D 两组的脑沟细节比实测 3 T 更平滑。",574);
    note(p,["先看输入与最右侧真实 3 T 图像，再比较四个模型在同一脑沟、脑室边缘的表现。下排用于定位差异，不应把边缘更锐利直接解释为更真实。",
         "前页固定续训轮次，本页使用每个分支在验证集上选出的模型。"],
         [figRef,"KCL 测试集 T1 同层对照图",ref]);
}
{
    const n=count(main,I);
    const p=page("T1 主模型在 "+n+" 名测试者上提高了结构相似性",
        "验证集选出 "+winner+" 组第 "+main.epoch+" 轮的权重。下表逐人比较该模型与低场插值的结果",
        "T1 独立测试。SSIM 差值等于主模型减去插值基线，各项按未舍入的原值计算。");
    const lines=[["受试者","插值 SSIM","模型 SSIM","SSIM 差值","模型 MAE"]];
    for(const id of [...split.test].sort()){
        const a=I.keyed[id],b=main.keyed[id];
        lines.push([label(id),f(a.ssim,4),f(b.ssim,4),plus(b.ssim-a.ssim),f(b.mae,4)]);
    }
    lines.push(["人均",f(I.ssim,4),f(main.ssim,4),plus(main.ssim-I.ssim),f(main.mae,4)]);
    table(p,lines,[222,229,230,234,245],{y:180,rh:62,highlight:5});
    const aBest=read("T1","A");
    insight(p,winner==="D" && +main.ssim>+aBest.ssim && +main.psnr<+aBest.psnr ?
        "D 组的 SSIM 高于 A 组（"+f(main.ssim,4)+" 比 "+f(aBest.ssim,4)+"），PSNR 略低（"+f(main.psnr,2)+" 比 "+f(aBest.psnr,2)+" dB）。" :
        "相较插值，主模型的平均 PSNR "+change(main.psnr-I.psnr,2)+" dB，平均绝对误差"+change(main.mae-I.mae)+"。",567);
    note(p,["主模型由独立验证集决定。表中每一行代表一名受试者，不能把同一人相邻层的相似表现当成独立证据。",
       "该模型平均结构相似性为 "+pm(main,"ssim",4)+"，插值基线为 "+pm(I,"ssim",4)+"。相较插值，主模型的平均 PSNR "+change(main.psnr-I.psnr,2)+" dB，平均绝对误差"+change(main.mae-I.mae)+"。"],
         [ref,detail,averages]);
}
{
    const sample=await fig("T1_worst.png");
    const p=page("主模型在哪一层偏差最大？",
        "在四名测试者的全部有效 T1 切片中，按 "+winner+" 组的层内平均绝对误差选出下例",
        "T1 测试，"+label(sample.subject)+"，低场轴位层索引 "+sample.z+"。该层的主模型 MAE 为 "+f(sample.mae,4)+"，不能代表整体均值。");
    image(p,sample.blob,"高误差案例的四个模型输出与绝对误差分布",60,166,1160,405);
    insight(p,"这张近颅顶切片的前景较小。主模型保留了环形轮廓，但沿内缘仍有明显偏差。",574);
    note(p,["这里特意展示偏差最大的有效层。结合输入和真实参考，分别检查结构位置和强度，再观察误差集中在头部轮廓还是内部。",
       "低场原始层厚为 5 mm。对应层的真实位置误差、部分容积效应和模型偏差都可能增加误差，单张图无法分离这些因素。"],
        [figRef,base+"figures/T1_worst.png",ref]);
}
{
    const sample=await fig("T2_sub-HYPE20.png");
    const p=page("与插值相比，T2 微调模型的平均 SSIM "+change(t2.ssim-I2.ssim),
        "用 T1 的 A 组权重初始化，在 T2 配对切片上微调，保留与 T1 相同的受试者划分",
        "T2 独立测试，左图为 "+label(sample.subject)+" 的轴位层索引 "+sample.z+"。表中为 4 人等权平均。");
    image(p,sample.blob,"T2 插值、微调结果与真实高场参考",60,173,597,458);
    const make=r=>[Chinese[r.method],f(r.ssim,4),f(r.psnr,2),f(r.mae,4)];
    table(p,[["T2 方法","SSIM","PSNR (dB)","MAE"],make(I2),make(t2)],[144,111,158,115],{x:692,y:211,rh:68,highlight:2,size:15.5});
    text(p,"Interpretation",count(t2,I2)+" 名测试者的 SSIM 均高于插值基线。\n本次未设置从零训练的对照组，\n无法单独判断迁移学习的贡献。",692,444,518,160,{size:17.5,top:true});
    note(p,["T2 采用像素重建目标和更低的学习率。我们用低场插值作为对照，确认这套流程在另一种序列上的表现。",
        "本例与 T1 展示的是同一受试者。序列分开评价，不直接比较两种序列之间的绝对数值。"],
        [detail,averages,"KCL 测试集 T2 同层对照图","artifacts/runs/T2/complete.json。"]);
}
{
    const p=page("生成图像能保留多少真实结构？",
        "本次比较限于 KCL 同日配对的 0.064 T 和 3 T 脑 MRI，测试集只有 4 人",
        "独立测试。右图为 KCL 数据集中的实测 3 T T2 加权切片，未使用生成模型。");
    pair(p,62,186,651,"结构相似性的变化","相比插值，T1 主模型的平均 SSIM "+change(main.ssim-I.ssim)+"。\nT2 微调模型的平均 SSIM "+change(t2.ssim-I2.ssim)+"。",94);
    pair(p,62,334,651,"像素相似性无法验证诊断价值","低场扫描层厚为 5 mm，部分层间细节会丢失。\n模型生成的清晰纹理也可能偏离真实结构。",96);
    pair(p,62,482,651,"下一步验证","补充独立的 0.2 T 配对扫描，逐例比对病灶边界。\n请影像科医生通过盲评检查结构保真度。",106);
    const img=await axial("sub-HYPE10","T2","GE",138);
    image(p,img,"真实 3 T T2 加权脑扫描",758,168,462,466);
    note(p,["评价区域来自头部前景，仍可能包含非脑组织。头部整体指标无法替代对特定脑区、病灶或细小结构的检查。",
        "合成影像只用于本次方法比较，不直接用于临床决策。"],
        [averages,ref,"KCL 数据集，ses-GE，T2w，轴位层索引 138。"]);
}
await finish({preview});
