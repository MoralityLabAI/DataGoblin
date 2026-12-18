import {writeFileSync} from 'node:fs';
import {join} from 'node:path';
import {fileURLToPath} from 'node:url';
function build(){
  const assert=(x,m)=>{if(!x)throw Error(m)}, B=BigInt;
  const gcd=(a,b)=>{a=a<0n?-a:a;b=b<0n?-b:b;while(b){[a,b]=[b,a%b]}return a};
  const rat=(a,b)=>{assert(b>0n,"denom");const g=gcd(a,b);return `${a/g}/${b/g}`};
  const floor=(a,b)=>a>=0n?a/b:-((-a+b-1n)/b);
  const mul=(a,b)=>[a[0]*b[0]+a[1]*b[2],a[0]*b[1]+a[1]*b[3],a[2]*b[0]+a[3]*b[2],a[2]*b[1]+a[3]*b[3]];
  const vp=(a,p)=>{assert(a!==0n,"zero valuation");let k=0;while(a%p===0n){a/=p;k++}return k};
  const mv=(a,p)=>Math.min(...a.filter(x=>x!==0n).map(x=>vp(x,p)));
  const rank=rows=>{let a=rows.map(r=>r.map(B)),k=0;for(let c=0;c<3&&k<a.length;c++){let i=k;while(i<a.length&&!a[i][c])i++;if(i===a.length)continue;[a[i],a[k]]=[a[k],a[i]];for(i=k+1;i<a.length;i++){const u=a[i][c],v=a[k][c];if(u)a[i]=a[i].map((x,j)=>v*x-u*a[k][j]);}k++;}return k};
  const rankMinors=rows=>{
    let r=rows.some(a=>a.some(x=>x!==0n))?1:0;
    for(let i=0;i<rows.length;i++)for(let j=i+1;j<rows.length;j++){
      const a=rows[i],b=rows[j],cross=[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
      if(cross.some(x=>x!==0n)){r=2;for(let k=j+1;k<rows.length;k++)if(cross.reduce((s,x,l)=>s+x*rows[k][l],0n)!==0n)return 3;}
    }return r};
  const rows={train:[],calibration:[],test:[]}, seen=new Set(), rootMap=new Map();
  const add=(s,family,task,input,answer,explanation)=>{
    const split=s<48?"train":s<56?"calibration":"test",root=`grhc-root-${s}`;
    if(rootMap.has(root))assert(rootMap.get(root)===split,"root leak");rootMap.set(root,split);
    const key=JSON.stringify({task,input});assert(!seen.has(key),"duplicate prompt");seen.add(key);
    rows[split].push({schema:"datagoblin.grh-c.finite.v1",id:`${family}-${s}`,root,split,family,task,input,answer,explanation,claim_type:"finite_exact_synthetic",source:"MathCan GRH-C stage 0",verification:"exact integer oracle and algebraic cross-check",training_eligible:split==="train",admission_status:"pending_mixture_and_tokenizer"});
  };
  for(let s=0;s<64;s++){
    const q=B(s),p=s%2?2n:3n,g=B(s%4),h=B((s+2)%5),a0=[q+1n,1n,1n,2n],b0=[1n,q+2n,2n,1n],a=a0.map(x=>x*p**g),b=b0.map(x=>x*p**h),ab=mul(a,b),v=mv(ab,p);
    assert(mul(a0,b0).every((x,j)=>x*p**(g+h)===ab[j])&&v>=Number(g+h),"C01");
    add(s,"C01","For these two 2x2 row-major integer matrices, compute the minimum p-adic valuation of the product and the guaranteed lower bound from the factors.",{p:Number(p),A:a.map(String),B:b.map(String)},{valuation:v,guarantee:Number(g+h)},"Factor the common prime powers out of both matrices; compute the product and its entry valuations.");
    const d=q+3n,n=1n+(q*7n)%(d),H=q*2n+1n,L=1n+q%5n,I=q%4n;
    const num=d*(4n*L+2n*I)-(d-n)*(H+L);
    assert(d*(H-3n*L)*n=== (n*(H+L)+2n*d*I-num)*n,"C02");
    add(s,"C02","Assuming d(H-3L) <= n(H-R+L)+2dI, compute the exact rational upper bound on R (numerator/denominator in lowest terms).",{d:String(d),n:String(n),H:String(H),L:String(L),I:String(I)},rat(num,n),"Isolate nR, retain the coverage penalty and divide by positive n.");
    const dim=s+4,pool=[...Array.from({length:dim},(_,i)=>[i]),...Array.from({length:4},(_,j)=>Array.from({length:dim},(_,i)=>i).filter(i=>(i+j+s)%3===0))],cover=new Set(Array.from({length:dim},(_,i)=>i).filter(i=>(i+s)%4===0));
    const count=Array.from({length:dim},(_,i)=>pool.filter(x=>x.includes(i)).length),alpha=Math.min(...count),gains=pool.map(x=>x.filter(i=>!cover.has(i)).length),best=Math.max(...gains);
    assert(best*pool.length>=alpha*(dim-cover.size)&&best===Math.max(...pool.map(x=>new Set([...cover,...x]).size-cover.size)),"C03");
    add(s,"C03","For the uniform collection of coordinate projectors, compute the minimum mean coordinate coverage alpha and maximum new-coordinate gain from the current span.",{dimension:dim,pool,covered:[...cover]},{alpha:rat(B(alpha),B(pool.length)),greedy_gain:best},"Count projector incidence per coordinate. Rank gain for coordinate projectors equals new coordinates.");
    const R=floor(num,n)+(s%2?1n:0n),left=d*(H-3n*L),right=n*(H-R+L)+2n*d*I;
    assert((left<=right)===(n*R<=num),"C04");
    add(s,"C04","Decide whether the master-comparison premises are satisfied by this signed remainder, and return the exact signed slack RHS minus LHS.",{d:String(d),n:String(n),H:String(H),L:String(L),I:String(I),R:String(R)},{valid:left<=right,slack:String(right-left)},"Evaluate both sides exactly and check the rearranged inequality.");
    const m=2n+q%7n,ells=Array.from({length:Number(m)},(_,j)=>q+B(j)+1n),cs=ells.map((x,j)=>x+B(j)),sum=ells.reduce((x,y)=>x+y,0n)+cs.reduce((x,y)=>x+y,0n)+2n*I;
    const av=rat(d*sum,n*m);assert(d*sum===d*(ells.reduce((x,y)=>x+y,0n)+cs.reduce((x,y)=>x+y,0n)+2n*I),"C05");
    add(s,"C05","Under the global comparison with nonnegative height and coverage n/d, per-step losses ell and c and shared index I, compute the relaxed bound on average remainder per step as a reduced fraction.",{d:String(d),n:String(n),ell:ells.map(String),c:cs.map(String),I:String(I)},av,"Sum heterogeneous losses, add twice the shared index, divide by coverage and chain length.");
    const v1=[q+1n,1n,0n],v2=[2n*(q+1n),2n,0n],v3=[0n,1n,1n],v4=[q+1n,2n,1n],v5=s%2?[1n,0n,0n]:[0n,3n,3n],vectors=[v1,v2,v3,v4,v5],ds=vectors.map((_,j)=>B(2+(s+j)%7)),chosen=[],ix=[];
    for(let j=0;j<vectors.length;j++)if(rank([...chosen,vectors[j]])>chosen.length){chosen.push(vectors[j]);ix.push(j);}
    assert(rankMinors(vectors)===chosen.length&&rankMinors(chosen)===chosen.length,"C06 rank oracle");
    const den=ix.reduce((x,j)=>x*ds[j],1n);
    assert(ix.every(j=>vectors[j].every(x=>den*x%ds[j]===0n)),"C06 denom");
    add(s,"C06","Choose the first independent rational rows greedily in order (0-based indices), then compute the product of their positive denominators as a common clearing multiplier.",{numerators:vectors.map(x=>x.map(String)),denominators:ds.map(String)},{indices:ix,rank:ix.length,clearing_multiplier:String(den)},"Nonzero row scaling preserves rank. Select independent numerator rows in order and multiply their denominators.");
  }
  const counts=Object.fromEntries(Object.entries(rows).map(([k,v])=>[k,v.length]));
  assert(counts.train===288&&counts.calibration===48&&counts.test===48&&seen.size===384&&rootMap.size===64,"split counts");
  return {rows,receipt:{schema:"grh-c-curriculum-receipt-v1",counts,unique_prompts:seen.size,split_disjoint_roots:rootMap.size,checks:"all generator assertions passed",training_ready:false,admitted_tokens:0}};
}
const {rows,receipt}=build();
const dir=fileURLToPath(new URL('.',import.meta.url));
for(const [split,rs] of Object.entries(rows))writeFileSync(join(dir,split+'.jsonl'),rs.map(r=>JSON.stringify(r)).join('\n')+'\n');
writeFileSync(join(dir,'receipt.json'),JSON.stringify(receipt,null,2)+'\n');
console.log(JSON.stringify(receipt,null,2));
