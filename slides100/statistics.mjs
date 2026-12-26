// All curves, means and effect sizes are derived solely from this study run.
import assert from "node:assert/strict";
import {csv,json,names,t1,stages,mean,split,f,q} from "./methods.mjs";

export const root="artifacts/epoch100/";
export const base=root+"results/";
const complete={};
export const history={};
export const subdirs=["T1","T2"];
export const val={};
const keys=["ssim","psnr","mae"];
const near=(a,b,tolerance=2e-7)=>assert(Math.abs(Number(a)-Number(b))<tolerance,String(a)+" != "+String(b));
const sd=values=>{
    const m=mean(values);
    return Math.sqrt(values.reduce((s,v)=>s+(v-m)**2,0)/(values.length-1));
};
const select=rows=>{
    const top=Math.max(...rows.map(r=>+r.ssim));
    return rows.filter(r=>Number(r.ssim)>=top-.001)
               .sort((r,s)=>r.mae-s.mae||s.psnr-r.psnr||r.epoch-s.epoch)[0];
};
for(const id of stages){
    const log=await csv(root+id+"/history.csv");
    const done=await json(root+id+"/complete.json");
    assert.equal(log.length,100,names[id]);
    assert.equal(+(done.end??done.epochs),100);
    const seq=id==="T2"?"T2":"T1";
    const n=q[seq].filter(v=>split.train.includes(v.subject)).reduce((s,v)=>s+Number(v.slices),0);
    for(const [i,row] of log.entries()){
        assert.equal(+row.epoch,i+1);
        assert.equal(+row.samples,n);
        for(const key of ["l1","loss",...(i%2===1?keys:[])]){
            assert(row[key]!=="" && Number.isFinite(+row[key]),names[id]+" "+row.epoch+" "+key);
        }
    }
    const chosen=select(log.filter(r=>+r.epoch%2===0));
    assert.equal(+chosen.epoch,+done.best.epoch,"Unexpected selected epoch for "+names[id]);
    for(const key of keys) near(done.best[key],chosen[key]);
    history[id]=log;
    complete[id]=done;
    val[id]=done.best;
}
export const winner=(await json(base+"freeze.json")).winner;
assert(t1.includes(winner));
const highest=Math.max(...t1.map(m=>val[m].ssim));
assert.equal(winner,t1.filter(m=>val[m].ssim>=highest-.001)
    .sort((m,n)=>val[m].mae-val[n].mae||val[n].psnr-val[m].psnr||m.localeCompare(n))[0]);

const rows=await csv(base+"subjects.csv");
const summary=await csv(base+"summary.csv");
export const read=(seq,id,which="best")=>{
    const stage=id==="I"?"best":which;
    const filter=r=>r.seq===seq&&r.method===id&&r.checkpoint===stage;
    const group=summary.filter(filter);
    const records=rows.filter(filter);
    assert.equal(group.length,1,[seq,id,stage].join(" "));
    assert.deepEqual(records.map(r=>r.subject).sort(),[...split.test].sort());
    const row=group[0];
    const expected=id==="I"?0:stage==="epoch100"?100:val[id].epoch;
    assert.equal(+row.epoch,+expected);
    assert.equal(+row.n,split.test.length);
    const people=Object.fromEntries(records.map(r=>[r.subject,r]));
    for(const person of records){
        assert.equal(+person.epoch,+expected);
        assert.equal(+person.slices,+q[seq].find(r=>r.subject===person.subject).slices);
        for(const k of keys) assert(person[k]!==""&&Number.isFinite(+person[k]));
    }
    for(const k of keys){
        const values=records.map(r=>+r[k]);
        near(row[k],mean(values));
        near(row[k+"_sd"],sd(values));
    }
    return {...row,people};
};
export const selected=["I",...t1].map(m=>read("T1",m));
export const fixed=["I",...t1].map(m=>read("T1",m,"epoch100"));
export const baseline=selected[0],main=read("T1",winner);
export const baseline2=read("T2","I"),last2=read("T2","T2","epoch100"),main2=read("T2","T2");
export const pm=(row,k,d=4)=>f(row[k],d)+" ± "+f(row[k+"_sd"],d);
export const signed=(v,d=4)=>(Math.abs(v)<.5*10**(-d)?"":v>0?"+":"−")+f(Math.abs(v),d);
export const delta=(v,d=4)=>Math.abs(v)<.5*10**(-d)?"基本相同":(v>0?"升高 ":"降低 ")+f(Math.abs(v),d);
export function compare(a,b,key="ssim"){
    const ds=split.test.map(sid=>a.people[sid][key]-b.people[sid][key]);
    near(mean(ds),a[key]-b[key]);
    return {average:mean(ds),sd:sd(ds),min:Math.min(...ds),max:Math.max(...ds),
        positive:ds.filter(v=>v>0).length,negative:ds.filter(v=>v<0).length};
}
export function blockSeries(stage,key){
    // Consecutive and non-overlapping windows labelled by the terminal epoch.
    return Array.from({length:10},(_,i)=>{
        const values=history[stage].slice(i*10,i*10+10)
           .filter(row=>key==="l1"||key==="loss"||+row.epoch%2===0).map(row=>+row[key]);
        assert(values.every(Number.isFinite));
        return mean(values);
    });
}
