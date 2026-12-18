import {readFileSync} from "node:fs";
const [a,b]=process.argv.slice(2).map(p=>JSON.parse(readFileSync(p,"utf8")));
function cmp(x,y,p){
 if(typeof x==="number"&&typeof y==="number"){
  if(Number.isInteger(x)&&Number.isInteger(y)&&x===y)return;
  if(Math.abs(x-y)<=1e-9+1e-8*Math.max(Math.abs(x),Math.abs(y)))return;
  throw Error(p+": "+x+" != "+y);
 }
 if(x===y)return;
 if(x!==null&&y!==null&&typeof x==="object"&&typeof y==="object"){
  const k=Object.keys(x);if(k.join("|")!==Object.keys(y).join("|"))throw Error(p+": keys");
  for(const n of k)cmp(x[n],y[n],p+"."+n);return;
 }
 throw Error(p+": mismatch");
}
cmp(a,b,"receipt");
console.log("SE14 numerical receipt reproduced");
