import fs from "node:fs/promises";
import {cover, page, table, image, text, note, pair, theme} from "./layout.mjs";
import {cropQC, buildCover} from "./assets.mjs";

export const json=async p=>JSON.parse((await fs.readFile(p,"utf8")).replace(/^\uFEFF/,""));
export const csv=async p=>{
    const [columns,...lines]=(await fs.readFile(p,"utf8")).trim().replace(/^\uFEFF/,"").split(/\r?\n/);
    const headings=columns.split(",");
    return lines.map(line=>{
        const v=line.split(",");
        if(v.length!==headings.length)throw Error("Check CSV: "+p);
        return Object.fromEntries(headings.map((k,j)=>[k,v[j]]));
    })
};
export const split=await json("splits/kcl_v1.json");
export const q1=await csv("artifacts/qc/T1/summary.csv"),q2=await csv("artifacts/qc/T2/summary.csv");
const catalog="https://github.com/OpenNeuroDatasets/ds006557";
const paper="https://pmc.ncbi.nlm.nih.gov/articles/PMC12529345/";
const dataSrc="KCL 超低场脑 MRI 公开数据集，OpenNeuro ds006557";
const tech="研究记录，KCL 公开数据集的预处理与配准质量检查";
const sum=(q,ids)=>q.filter(s=>ids.includes(s.subject)).reduce((n,r)=>n+Number(r.slices),0);
const all=[...split.train,...split.val,...split.test];
if(all.length!==23 || new Set(all).size!==23 || ![q1,q2].every(q=>q.length===23&&all.every(id=>q.some(r=>r.subject===id)))) throw Error("Unexpected subjects");
export const f=(v,d=3)=>{if(!Number.isFinite(Number(v)))throw Error("Non-numeric "+v);return Number(v).toFixed(d)};
export const caption=(p,msg,x,y,w)=>text(p,"Image label",msg,x,y,w,37,{size:16,bold:true,color:theme.ink,alignment:"center"});
export const insight=(p,msg,y=577)=>text(p,"Finding",msg,61,y,1158,68,{size:18,bold:true,color:theme.accent});
const sid=id=>"sub-HYPE"+id;
const stage=(id,i)=>cropQC("artifacts/qc/T1/"+sid(id)+"_stages.png",i);
const overlay=(id,i)=>cropQC("artifacts/qc/T1/"+sid(id)+"_overlay.png",i);

export async function methods({preview=false}={}){
    const title=cover(await buildCover());
    note(title,["右侧是公开数据中的真实 3 T 切片。我们想知道，只给模型同一个人的超低场扫描，合成图像能在多大程度上接近高场参考？"],
         [catalog,"KCL 数据集，ses-GE，T1 MPRAGE，第 153 层（从零计数）。"]);
    {
        const p=page("同一受试者的两次扫描相差多少？",
            "KCL 对 23 名受试者进行了同日配对扫描，每人都有 T1 和 T2 两种序列",dataSrc+"（2025）");
        const w=347;
        image(p,await stage("00",3),"0.064 T T1 输入",60,194,w,w);
        image(p,await stage("00",4),"同一层面的 3 T T1 参考",421,194,w,w);
        caption(p,"0.064 T 输入",60,552,w);
        caption(p,"3 T 参考",421,552,w);
        pair(p,811,198,401,"低场采样更稀疏","低场 T1 层厚为 5 毫米，3 T 扫描为 1 毫米。右图中，脑沟的边界更清晰。",135);
        pair(p,811,408,401,"同一位置比较","给定低场切片，模型能否预测同一层面的高场灰度，并保留原有解剖结构？",127);
        note(p,["左侧两图已对齐并分别归一化。原始 T1 图像的层厚差了 5 倍，单纯放大矩阵无法补回采样时缺失的层间信息。",
            "低场元数据中的场强字段有误。这里按照数据集对 ses-HFC 的官方说明采用 64 mT。模型在 0.2 T 扫描中的适用性仍需独立验证。"],
            [catalog,paper+"，第 2.2 节","T1 预处理影像对照图，第 4、5 列。"]);
    }
    {
        const p=page("23 名受试者如何分到三个集合？",
            "每个人的两种序列和全部切片都留在同一个集合，避免相邻切片泄漏到测试集",
            "研究记录，固定受试者划分与有效切片清单。每一对切片包含一张输入图像和一张 3 T 参考。");
        const cells=[["数据用途","受试者人数","T1 切片对","T2 切片对"]];
        for(const [k,label] of [["train","训练"],["val","验证"],["test","独立测试"]]){
            cells.push([label,String(split[k].length),String(sum(q1,split[k])),String(sum(q2,split[k]))]);
        }
        table(p,cells,[216,180,150,150],{y:204,rh:80,highlight:3});
        pair(p,796,198,423,"按人计算指标","先汇总每个人的全部有效区域，再对四名测试者等权求平均，避免切片多的人占更高权重。",135);
        pair(p,796,408,423,"验证集决定权重","每两轮验证一次。结构相似性接近时，优先保留平均绝对误差更低的模型。",130);
        insight(p,"两种序列共保留 "+sum(q1,all)+" 对 T1 切片和 "+sum(q2,all)+" 对 T2 切片。");
        note(p,["使用固定种子 42 生成一次受试者划分，训练阶段只读取训练和验证对象的配对缓存。",
            "SSIM 距验证集最高值不超过 0.001 时，依次按 MAE、PSNR 和轮次选择权重。测试集只用于最终比较。"],
            ["splits/kcl_v1.json","artifacts/qc/T1/summary.csv 与 artifacts/qc/T2/summary.csv 的 slices 列。","src/kcl_mri/training/train.py，select_best。"]);
    }
    {
        const p=page("低场图像决定模型看到的区域",
            "从低场数据确定前景范围和切片位置，推理时不需要同一个人的 3 T 扫描",tech);
        for(const [j,label] of ["低场原图","非局部均值去噪","头部前景掩膜","归一化输入"].entries()){
            const x=60+j*294;
            image(p,await stage("03",j),label,x,190,278,278);
            caption(p,label,x,478,278);
        }
        text(p,"Preprocessing description","前景掩膜包含头皮等组织，不能等同于精确的脑组织分割。归一化时，低场输入和 3 T 参考各自使用本次扫描的前景均值与标准差。",61,541,1158,92,{size:17.5});
        note(p,["以最大连通域、形态学闭运算和逐层填孔提取前景。只保留低场前景占比达到 6% 的轴位层。",
            "将 Z 分数截断至正负 3 后映射到 0 至 1。图中低场原图还做了统一显示窗和采样网格变换。"],
            ["T1 预处理影像对照图，前 4 列。","src/kcl_mri/data/prepare.py，low_input、foreground、normalize。"]);
    }
    {
        const record=q1.find(r=>r.subject===sid("13"));
        const original="artifacts/slides/unconstrained_T1_sub-HYPE13";
        const failed=await json(original+".json").catch(()=>null);
        const changed=failed&&record.status==="ok"&&Number(record.foreground_dice)>Number(failed.summary.foreground_dice);
        if(!preview && [...q1,...q2].some(r=>r.status==="review"))throw Error("Unresolved alignment QC flags");
        const id=changed?"13":"06";
        const row=q1.find(r=>r.subject===sid(id));
        const p=page(changed?"互信息升高，为什么仍要检查配准？":"如何检查两种场强的影像是否对齐？",
            "红色来自低场图像，青色来自 3 T 参考。红青轮廓明显分离时，需检查空间位置",
            "配准质量检查，T1 同一受试者。前景 Dice 反映头部范围重叠程度，不能直接衡量脑内结构配准误差。");
        const keys=changed?["中心对齐","首次配准","复核后重新配准"]:["中心对齐","刚性配准","矢状位复核"];
        const imgs=changed?[await overlay(id,0),await cropQC(original+"_overlay.png",1),await overlay(id,1)]:[await overlay(id,0),await overlay(id,1),await overlay(id,5)];
        for(const [j,label] of keys.entries()){
            const x=70+390*j;
            image(p,imgs[j],label,x,176,349,349);
            caption(p,label,x,529,349);
        }
        insight(p,changed?"首次配准旋转了 "+f(Math.hypot(...failed.rotations_degrees_translations_mm.slice(0,3)),1)+"°。限制搜索范围后，前景 Dice 从 "+f(failed.summary.foreground_dice)+" 升至 "+f(row.foreground_dice)+"。":"这组影像配准前后的互信息分别为 "+f(row.mi_initial)+" 和 "+f(row.mi_final)+"，前景 Dice 为 "+f(row.foreground_dice)+"。",577);
        note(p,[changed?"初次搜索虽然提高了互信息，却把参考图像旋转到了错误角度。叠加图上可见额部轮廓和眼眶明显错位。重新估计变换后，我们保留同一受试者参加评测。":"优化采用两级分辨率、三轴旋转和三轴平移。通过正交视图检查全头轮廓，再检查局部结构。",
            "最终输出采用低场原始层中心，面内网格为 1 mm。对 3 T 参考重采样获得同位置的监督信号。"],
            ["KCL 数据集 T1 配准质检图与对应记录。",...(changed?["首轮配准附图与记录。"]:[]),"src/kcl_mri/data/prepare.py，rigid。"]);
    }
    {
        const p=page("四组模型共用同一套 U-Net 初始权重",
            "先用像素重建损失预训练 10 轮，再从同一检查点独立续训 12 轮，固定样本顺序和增强方式",
            "网络与训练配置。各组的 L1 权重均为 100，对抗损失权重为 1，感知和结构损失各为 10。");
        table(p,[["组别","训练目标","比较目的"],["A","L1 像素误差","建立 U-Net 重建基线"],
            ["B","L1 加对抗损失","与 A 比较局部纹理约束"],
            ["C","在 B 组基础上加入感知损失","与 B 比较 VGG16 特征约束"],
            ["D","L1 加结构相似性损失","与 A 比较显式结构约束"]],
            [115,480,565],{y:182,rh:65,alignFrom:3,first:true});
        text(p,"Generator and discriminator","U-Net 通过跳跃连接保留空间细节。B、C 两组训练时还使用 PatchGAN，逐个判断 70 × 70 像素的局部区域。推理时只运行生成器。",61,537,1158,94,{size:17.5});
        note(p,["我们在一张 RTX 4090 上以每批 4 对切片进行混合精度训练。所有组都保留八级 U-Net 以及 64 个起始通道。",
            "C 使用冻结的 ImageNet 预训练 VGG16 提取 relu3_3 特征，D 只在完整覆盖的前景窗口计算结构损失。"],
            ["src/kcl_mri/models/__init__.py","src/kcl_mri/training/train.py，Engine.step 与 batches。","src/kcl_mri/training/losses.py。"]);
    }
}
