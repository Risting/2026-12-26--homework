// Render the original study volumes without using a generative image model.
import fs from "node:fs/promises";
import path from "node:path";
import {gunzipSync} from "node:zlib";
import {createRequire} from "node:module";
export const requireRuntime=createRequire(path.join(process.env.RUNTIME_NODE_MODULES,"__init__.cjs"));
export const sharp=requireRuntime("sharp");

export async function axial(sid, seq, field, slice) {
    const cache=path.resolve("artifacts/slides",sid+"_"+field+"_"+seq+"_z"+slice+".png");
    // A lightweight delivery includes these original rendered slices. This
    // permits rebuilding the deck even when raw NIfTI files are unavailable.
    try {
        const saved=await fs.readFile(cache);
        await sharp(saved).metadata();
        return saved;
    } catch(err) {
        if(err.code!=="ENOENT") throw err;
    }
    const dir=path.resolve("../KCL",sid,"ses-"+field,"anat");
    const [name]=(await fs.readdir(dir)).filter(n=>n.endsWith("_"+seq+"w.nii.gz"));
    const d=gunzipSync(await fs.readFile(path.join(dir,name)));
    const [w,h,n]=[42,44,46].map(i=>d.readInt16LE(i));
    const [offset,slope,intercept]=[108,112,116].map(i=>d.readFloatLE(i));
    if (d.readInt16LE(70)!==4 || Math.min(slice,n-1-slice)<0) throw Error("Unexpected NIfTI layout");
    const raw=Buffer.alloc(w*h);
    const ii=offset+slice*w*h*2;
    const v=Array.from(raw,(_,i)=>Math.max(0,d.readInt16LE(ii+i*2)*slope+intercept));
    const cap=v.slice().sort((a,b)=>a-b)[Math.floor(v.length*.997)];
    for(let x=0;x<w;x++) for(let y=0;y<h;y++) raw[(h-1-y)*w+x]=Math.min(255,Math.round(v[y*w+x]*255/cap));
    const png=await sharp(raw,{raw:{width:w,height:h,channels:1}}).png().toBuffer();
    await fs.mkdir(path.dirname(cache),{recursive:true});
    await fs.writeFile(cache,png);
    return png;
}
export async function buildCover() {
    const p=path.resolve("artifacts/slides");
    await fs.mkdir(p,{recursive:true});
    const cover=await axial("sub-HYPE18","T1","GE",153);
    await sharp(cover).resize(640,720,{fit:"contain",background:"black"}).png().toFile(path.join(p,"cover.png"));
    return fs.readFile(path.join(p,"cover.png"));
}
export function cropQC(file, i) {
    return sharp(file).extract({left:i*256,top:23,width:256,height:256}).png().toBuffer();
}
