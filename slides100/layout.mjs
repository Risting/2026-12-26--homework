import fs from "node:fs/promises";
import path from "node:path";
import {pathToFileURL} from "node:url";
import {spawnSync} from "node:child_process";
import {requireRuntime} from "./assets.mjs";

const skill=process.env.SKILL_DIR;
const helper=name=>path.join(skill,"container_tools",name);
const runtime=name=>import(pathToFileURL(helper(name)).href);
const {Presentation,PresentationFile,FileBlob}=await import(pathToFileURL(requireRuntime.resolve("@oai/artifact-tool")).href);
const {makeSpeakerNotesParagraphs,resolvePresentationFont,finalizePresentation}=await runtime("artifact_tool_utils.mjs");
const {defineLayoutSlot,fillLayoutSlot,addSlideNumber}=await runtime("native_layout_slots.mjs");

const font=resolvePresentationFont({fontFamily:"Microsoft YaHei"});
const fontPolicy={basis:"design",families:[font]};
export const theme={ink:"#102D3E",body:"#243F4D",muted:"#516E76",accent:"#006B64",aqua:"#75E4D0",white:"#FFFFFF"};
const {ink,body,muted,accent}=theme;
const fmt=(size,color,bold=false,alignment="left")=>({typeface:font,fontSize:size+"pt",color,bold,alignment,verticalAlignment:"middle",insets:0,autoFit:"none",wrap:"square"});
const rect=(left,top,width,height)=>({left,top,width,height});
const ppt=Presentation.create({slideSize:{width:1280,height:720}});
const owners=[];
const plots=[];
export const chartStyle=(size=13,bold=false)=>({typeface:font,fontSize:size+"pt",color:body,bold});
export function plot(p,kind,opts,source){
    const slide=ppt.slides.items.indexOf(p)+1;
    plots.push({slide,source,series:opts.series.map(s=>s.name),category:kind==="bar"?"序列":"区间末轮次"});
    const hidden={fill:"none",style:"solid",width:0};
    return p.charts.add(kind,{
        chartFill:"#FFFFFF",plotAreaFill:"#FFFFFF",chartLine:hidden,plotAreaLine:hidden,
        titlePlacement:"aboveChart",titleTextStyle:chartStyle(17,true),hasLegend:true,
        legend:{position:"bottom",overlay:false,textStyle:chartStyle(14)},
        ...opts,
        series:opts.series.map(s=>({...s,values:s.values.map(v=>Number(v.toFixed(8)))}))
    });
}
const bodyMaster=ppt.masters.add("KCL body");
const bodyLayout=ppt.layouts.add("KCL study");
bodyLayout.setParentLayoutId(bodyMaster.id);
const role=(layout,name,type,index,position,style)=>defineLayoutSlot(layout,{name,type,index,position,style});
const heading=role(bodyLayout,"Title","title",0,rect(60,38,1160,66),fmt(32,ink,true));
const sub=role(bodyLayout,"Subtitle","subtitle",1,rect(62,115,1156,48),fmt(17,muted));
const foot=role(bodyLayout,"Source","footer",2,rect(62,666,1098,30),{...fmt(11,muted),italic:true});
addSlideNumber(bodyMaster,{position:rect(1172,666,46,30),style:fmt(11,muted,false,"right")});
const cm=ppt.masters.add("KCL opening");
const cl=ppt.layouts.add("Cover");
cl.setParentLayoutId(cm.id);
const ct=role(cl,"Title","title",0,rect(62,213,576,182),fmt(43,"#FFFFFF",true));
const cs=role(cl,"Subtitle","subtitle",1,rect(65,427,566,74),fmt(20,theme.aqua));
const guard=value=>{if(/[。.]$/.test(value)||!value.trim()||value.includes("undefined"))throw Error("Heading issue: "+value);return value};
export function note(page,cues,sources) {page.speakerNotes.text=makeSpeakerNotesParagraphs({cues,sources})}
export function text(page,name,t,x,y,w,h,{size=17,color=body,bold=false,alignment="left",top=false}={}){
    if (name==="Panel heading") guard(t);
    if (!t||/NaN|undefined|\[object Object\]/.test(t)) throw Error("Bad text: "+t);
    const b=page.shapes.add({geometry:"textbox",name,position:rect(x,y,w,h),fill:"none",line:{style:"solid",width:0,fill:"none"}});
    b.text=t;
    b.text.style={...fmt(size,color,bold,alignment),...(top?{verticalAlignment:"top"}:{})};
    return b;
}
export function page(t,s,src){
    const p=ppt.slides.add({layoutId:bodyLayout.id});p.background.fill="#FFFFFF";
    fillLayoutSlot(p,heading,guard(t));fillLayoutSlot(p,sub,guard(s));fillLayoutSlot(p,foot,src);
    return p;
}
export function image(p,blob,alt,x,y,w,h){
    p.images.add({blob,contentType:"image/png",alt,fit:"contain",position:rect(x,y,w,h)});
}
export function cover(art){
    const p=ppt.slides.add({layoutId:cl.id});p.background.fill="#000000";
    fillLayoutSlot(p,ct,"超低场脑 MRI 的\n跨场强图像合成");
    fillLayoutSlot(p,cs,"0.064 T 至 3 T 的配对影像研究");
    image(p,art,"KCL 训练集的 3 T T1 加权原始轴位影像",640,0,640,720);
    return p;
}
export function table(p,rows,colWidths,{y=192,x=60,rh=62,alignFrom=1,highlight=-1,size=17,first=false}={}){
    owners.push(ppt.slides.items.indexOf(p)+1);
    const t=p.tables.add({rows:rows.length,columns:colWidths.length,left:x,top:y,width:colWidths.reduce((a,b)=>a+b,0),height:rh*rows.length,values:rows,columnWidths:colWidths});
    t.styleOptions={headerRow:false,firstColumn:false,bandedRows:false,bandedColumns:false};
    t.borders.assign({style:"solid",fill:"#FFFFFF",width:1.5});
    rows.forEach((r,i)=>{
        t.rows[i].height=rh;
        r.forEach((v,j)=>{
            if(v==null||v===""||/NaN|undefined/.test(v)) throw Error("Invalid cell "+JSON.stringify(v));
            const c=t.getCell(i,j);
            c.fill=i===0?ink:i===highlight?"#D0F1EB":i%2?"#F0F5F6":"#E8F0F1";
            c.margins={left:16,right:16,top:2,bottom:2};
            c.anchor="center";
            c.text.style=fmt(size,i===0?"#FFFFFF":i===highlight?accent:body,i===0||i===highlight||first&&j===0,j>=alignFrom?"right":"left");
        })
    });
    return t;
}
export function pair(p,x,y,w,label,bodyText,height=98){
    text(p,"Panel heading",label,x,y,w,41,{size:20,color:ink,bold:true});
    text(p,"Explanation",bodyText,x,y+49,w,height,{size:17,top:true});
}
export async function finish({preview=false}={}){
    const root=path.resolve("artifacts/epoch100/slides");
    const stage=await fs.mkdtemp(path.join(root,"build-"));
    const out=path.join(root,"checked");
    await fs.mkdir(out,{recursive:true});
    console.log(stage);
    const current=path.join(stage,"candidate.pptx");
    const exported=path.join(stage,"export.pptx");
    await (await PresentationFile.exportPptx(ppt)).save(exported);
    const withSources=path.join(stage,"chart-data.pptx");
    const scan=spawnSync(process.env.RUNTIME_PYTHON,["slides100/chart_sources.py",exported,withSources,font],
        {input:JSON.stringify(plots),encoding:"utf8"});
    if(scan.status!==0)throw Error(scan.stderr||scan.stdout);
    const clean=spawnSync(process.env.RUNTIME_PYTHON,["slides100/scrub.py",withSources,current],{encoding:"utf8"});
    if(clean.status!==0)throw Error(clean.stderr||clean.stdout);
    const result=path.join(out,path.basename(stage)+".pptx");
    const num=ppt.slides.items.length;
    await finalizePresentation({
        workspaceDir:root,candidatePath:current,finalPath:result,
        pythonExecutable:process.env.RUNTIME_PYTHON,
        integrityValidatorPath:helper("inspect_presentation_package_integrity.py"),
        layoutValidatorPath:helper("inspect_presentation_layout_geometry.py"),
        layoutArgs:["--expected-slide-size-emu","12192000,6858000","--validate-bullet-geometry",...owners.flatMap(i=>["--require-native-table-slide",String(i)])],
        requiredNativeTableOwnerSlides:owners,fontPolicy,explicitTotalSlideCount:preview?num:12,
        requiredNativeChartOwnerSlides:[...new Set(plots.map(p=>p.slide))],
        requiredEmbeddedWorkbookChartOwnerSlides:[...new Set(plots.map(p=>p.slide))],
        verifyArtifactToolImport:true, receiptPath:path.join(stage,"validation.json")
    });
    const deck=await PresentationFile.importPptx(await FileBlob.load(result));
    for (const [i,s] of deck.slides.items.entries()){
        const png=await deck.export({slide:s,format:"png",scale:1});
        await fs.writeFile(path.join(stage,"p"+(i+1)+".png"),new Uint8Array(await png.arrayBuffer()));
    }
    const test=spawnSync(process.env.RUNTIME_PYTHON,["slides100/check_notes.py",result,String(num)],{encoding:"utf8"});
    console.log(test.stdout);
    if(test.status!==0)throw Error(test.stderr||"Notes check failed");
    console.log("Checked",result);
    if(!preview){
        await fs.mkdir("artifacts/epoch100/submission",{recursive:true});
        await fs.copyFile(result,"artifacts/epoch100/submission/KCL-MRI-slides-100epochs.pptx");
    }
}
