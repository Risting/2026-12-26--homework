import {methods} from "./methods.mjs";
import {finish} from "./layout.mjs";
const preview=process.argv.includes("--preview");
await methods();
if(process.argv.includes("--methods")){
    if(!preview) throw Error("Use --preview with --methods");
    await finish({preview:true});
    process.exit(0);
}
const {results}=await import("./results.mjs");
await results();
await finish({preview});
