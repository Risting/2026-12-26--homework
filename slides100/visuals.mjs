import assert from "node:assert/strict";
import fs from "node:fs/promises";
import {sharp} from "./assets.mjs";
import {page,text,table,note,pair,image,theme} from "./layout.mjs";
import {f,names,t1,heading} from "./methods.mjs";
import {base,selected,main,baseline,winner,baseline2,last2,main2,compare,delta,pm,signed} from "./statistics.mjs";

// Each raster begins and ends at the exact cell boundaries used by figures100.py.
// No pixel of a scan is replaced. Labels are placed outside the image in PowerPoint.
async function grid(p,kind){
    const error=kind==="T1_error",t2=kind==="T2_grid";
    const labels=t2?["低场插值","迁移微调","3 T 参照"]:
        ["低场插值",...t1.map(m=>names[m]),...(error?[]:["3 T 参照"])];
    const bytes=await fs.readFile(base+"figures/"+kind+".png");
    const meta=await sharp(bytes).metadata();
    const size=t2?458:390,gap=10;
    const r={left:179,top:236,width:(size+gap)*labels.length-gap,height:(size+gap)*4-gap};
    assert.equal(meta.width,r.left+r.width+42+(error?190:0),kind+" width");
    assert.equal(meta.height,r.top+r.height+42,kind+" height");
    const scale=440/r.height;
    const body=await sharp(bytes).extract(r).png().toBuffer();
    const desc=error?"四名测试受试者各方法的 T1 前景绝对误差":
        "四名测试受试者的 "+(t2?"T2":"T1")+" 低场影像、合成影像与高场参照";
    const x=61,y=205;
    image(p,body,desc,x,y,r.width*scale,r.height*scale);
    for(const [i,k] of labels.entries()){
        text(p,"Image label",k,x+i*(size+gap)*scale,164,size*scale,36,
            {size:t2?13.5:14.5,bold:true,color:theme.ink,alignment:"center"});
    }
    if(error){
        const ramp={left:r.left+r.width+38,top:r.top+32,width:39,height:r.height-64};
        const img=await sharp(bytes).extract(ramp).png().toBuffer();
        const bx=x+r.width*scale+21;
        image(p,img,"由深至浅表示绝对误差从 0 到 0.40 及以上",bx,y,ramp.width*440/ramp.height,440);
        for(const [i,t] of ["≥0.40","0.30","0.20","0.10","0.00"].entries())
            text(p,"Error legend",t,bx+18,y-13+i*110,64,26,{size:13});
    }
}

const cohort="KCL 测试集 4 人的中间轴位层。影像的灰度范围统一为 0 至 1，全部方法均按验证集选择权重。";
export async function t1Images(){
    const p=page("T1 加权影像的跨场强合成结果",
        "每行对应同一名受试者的同一层面。右侧汇总各方法相较低场插值的受试者内 SSIM 差值",
        "左图取全部 4 名测试受试者的中间轴位层。右表按全部有效层面计算，差值为各方法的 SSIM 减去低场插值的 SSIM。");
    await grid(p,"T1_grid");
    const hs=selected.slice(1).map(row=>{
        const eff=compare(row,baseline);
        return [names[row.method],signed(eff.average)+" ± "+f(eff.sd),String(eff.positive)+"/4"];
    });
    heading(p,"SSIM 配对差值",762,172,450);
    table(p,[["方法","均值 ± 标准差","提高人数"],...hs],[122,217,115],
        {x:762,y:221,rh:56,size:14.5,highlight:t1.indexOf(winner)+1});
    const eff=compare(main,baseline);
    text(p,"SSIM range",names[winner]+"方法的 SSIM 配对差值范围为\n"+signed(eff.min)+" 至 "+signed(eff.max)+"。",762,537,458,94,{size:17,top:true});
    note(p,["表中以同一名测试受试者的两次评价结果作差，再汇总四人的差值及其离散程度。配对差值的标准差不能通过相减两组边际标准差获得。",
        "所有方法展示相同位置的图像，切片由有效层面索引的中点确定。试验未依据模型表现挑选层面。"],
        [cohort,"KCL 测试集四种 T1 方法与低场插值的受试者级 SSIM 记录。"]);
}
export async function t1Errors(){
    const p=page("合成 T1 影像与实测 3 T 影像的绝对误差",
        "各列采用相同的误差色标，较亮区域代表较大的绝对偏差，受试者与层面顺序保持不变",
        "绝对误差按归一化灰度计算，色标上限为 0.40。右侧统计覆盖全部有效轴位层面，前景外区域不参与评价。");
    await grid(p,"T1_error");
    const effect=compare(main,baseline,"mae");
    const name=names[main.method];
    pair(p,761,182,455,"平均绝对误差",name+"方法的平均 MAE 为 "+f(main.mae)+"，\n低场插值为 "+f(baseline.mae)+"。\n"+effect.negative+" 名受试者的 MAE 低于低场插值。",136);
    pair(p,761,407,455,"误差来源","残余配准偏差、层厚差异与合成误差\n均可能影响局部灰度差异。仅凭差值图\n无法区分各因素的贡献。",141);
    note(p,["颜色由暗至亮表示与实测参考的偏差增大。为保证不同方法可比较，超过色标上限的误差统一使用最亮颜色表示，定量评价保留原始数值。",
        "每名受试者的 MAE 来自头部前景与高场扫描有效视野的交集。"],
        [cohort,"T1 合成影像与实测 3 T 影像的逐像素绝对差值及受试者级 MAE 记录。"]);
}
export async function t2Images(){
    const p=page("T2 加权影像的迁移微调结果",
        "以 T1 像素重建模型在第 20 轮的权重初始化，保持受试者划分不变，进行 100 轮 T2 微调",
        "左图采用验证集选定的权重，依次展示 4 名测试受试者的中间轴位层。右表报告全体测试者的均值与样本标准差。");
    await grid(p,"T2_grid");
    const metrics=(type,row)=>[type,+row.epoch?String(row.epoch):"—",pm(row,"ssim"),pm(row,"psnr",2),pm(row,"mae")];
    table(p,[["比较条件","轮次","SSIM","PSNR（dB）","MAE"],
        metrics("低场插值",baseline2),metrics("微调末轮",last2),metrics("验证集选定",main2)],
        [143,76,198,176,198],{x:429,y:193,rh:64,highlight:3,size:14});
    const diff=compare(main2,baseline2);
    text(p,"T2 results","与低场插值相比，验证集选定的微调模型平均 SSIM "+delta(diff.average)+"，\n平均 PSNR "+delta(main2.psnr-baseline2.psnr,2)+" dB，平均 MAE "+delta(main2.mae-baseline2.mae)+"。",430,472,782,80,
         {size:16.5,color:theme.accent,bold:true});
    text(p,"T2 limitation","未设置从零训练的 T2 对照，无法单独量化预训练权重的贡献。",430,565,787,74,{size:16.5});
    note(p,["T2 微调使用像素 L1 损失，初始学习率为 0.00005。所用 T1 权重来自共同预训练后的第 20 轮像素重建训练。",
        "T2 的评价方法与 T1 一致。选择权重后，"+diff.positive+" 名受试者的 SSIM 高于相应低场插值。"],
        [cohort,"T2 测试集的低场插值、固定第 100 轮及按验证集选择权重的指标。"]);
}
