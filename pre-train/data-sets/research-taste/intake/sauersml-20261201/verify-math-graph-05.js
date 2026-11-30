'use strict';
// Independent bounded regressions; no original upstream code imported.
function verify(){
 const ok=(p,m)=>{if(!p)throw Error(m)};
 const gcd=(a,b)=>b===0n?a:gcd(b,a%b),frac=(n,d)=>{let g=gcd(n,d);return `${n/g}/${d/g}`};
 const w=[1,9,9,16,25],perms=[[0,1,2,3,4],[0,2,1,3,4]],collision=w.reduce((a,b)=>a+b*b,0);
 ok(w.reduce((a,b)=>a+b,0)===60&&collision===1044,"Plancherel");
 let cycleCases=0;for(let L=2;L<=5;L++)for(let mask=0;mask<(1<<L);mask++){let mass=0;for(let c=0;c<5;c++){let z=c,weight=w[z];for(let j=0;j<L-1;j++){z=perms[(mask>>j)&1][z];weight*=w[z]}if(perms[(mask>>(L-1))&1][z]===c)mass+=weight}ok(100*mass<=29*60**L,"cycle bound");cycleCases++}
 const eye=n=>Array.from({length:n},(_,i)=>Array.from({length:n},(_,j)=>+(i===j)));
 const mul=(a,b)=>a.map(r=>b[0].map((_,j)=>r.reduce((s,x,k)=>s+x*b[k][j],0)));
 const sub=(a,b)=>a.map((r,i)=>r.map((x,j)=>x-b[i][j]));
 const kron=(a,b)=>a.flatMap(r=>b.map(s=>r.flatMap(x=>s.map(y=>x*y))));
 const frob=a=>a.flat().reduce((s,x)=>s+x*x,0),tr=a=>a.reduce((s,r,i)=>s+r[i],0);
 let projectionCases=0;for(let p=0;p<16;p++)for(let q=0;q<16;q++){let P=eye(4).map((r,i)=>r.map(x=>x*((p>>i)&1))),Q=eye(4).map((r,i)=>r.map(x=>x*((q>>i)&1)));ok(frob(sub(P,Q))>=Math.abs(tr(P)-tr(Q)),"projection bound");projectionCases++}
 const X=[[0,1],[1,0]],Z=[[1,0],[0,-1]],I=eye(2),Y=kron(I,Z);
 ok([kron(X,I),kron(Z,I)].every(a=>frob(sub(mul(Y,a),mul(a,Y)))===0)&&frob(Y)===4&&tr(Y)===0,"spectator");
 const transpose=a=>a[0].map((_,j)=>a.map(r=>r[j])),U=[];for(const swap of [0,1])for(const a of [-1,1])for(const b of [-1,1])U.push(swap?[[0,a],[b,0]]:[[a,0],[0,b]]);
 let adjointCases=0;for(const a of U)for(const b of U){let t=tr(mul(transpose(a),b)),lhs=frob(sub(kron(a,a),kron(b,b)));ok(lhs===8-2*t*t&&lhs<=4*frob(sub(a,b)),"adjoint identity");adjointCases++}
 function field(N,mod){return (a,b)=>{let s=0;while(b){if(b&1)s^=a;b>>=1;a<<=1;if(a&N)a^=mod}return s}}
 const affineFields=[];for(const [N,mod] of [[4,7],[16,19],[64,67],[256,283]]){let f=field(N,mod),hist={},pairs=0,max=0;for(let a=1;a<N;a++)ok(new Set(Array.from({length:N},(_,b)=>f(a,b))).size===N,"field");for(let D=1;D<N;D++)for(let C=0;C<N;C++){let n=0;for(let b=1;b<N;b++){let z=C^f(D,f(b,b));if(z===0||z===b)n++}ok(n<=3,"common neighbors");hist[n]=(hist[n]||0)+1;max=Math.max(max,n);pairs++}affineFields.push({N,DC_pairs:pairs,hist,max})}
 const f=field(4,7),tuples=(m,n)=>Array.from({length:m**n},(_,i)=>Array.from({length:n},(_,j)=>Math.floor(i/m**j)%m));
 const cosets=b=>[...new Set(Array.from({length:4},(_,x)=>Math.min(x,x^b)))].sort((a,b)=>a-b);
 const proj=(u,b,a)=>{let x=a^f(u,f(b,b));return cosets(b).indexOf(Math.min(x,x^b))};
 let maxSat=0,labelings=0;for(const left of tuples(4,4)){let score=0;for(let b=1;b<4;b++){let counts=[0,0];for(let u=0;u<4;u++)counts[proj(u,b,left[u])]++;score+=Math.max(...counts)}maxSat=Math.max(maxSat,score);labelings++}
 const tests=[];for(const [m,num,den,expected] of [[2,1,2,"563/1024"],[2,3,4,"89593/131072"],[3,1,2,"923/2304"]]){
  const A=tuples(m,2),words=tuples(m,4),D=BigInt(m*den),kernel=(a,b)=>BigInt(den-num+(a===b?m*num:0));
  const dec=y=>{let best=-1,dir=0;for(let c=1;c<4;c++){let score=y.reduce((s,x,i)=>s+ +(x===y[i^c]),0);if(score>best){best=score;dir=c}}return dir};
  let foldChecks=0;for(let u=0;u<4;u++)for(const y of words)for(let t=0;t<m;t++){let d=dec(y),shift=y.map(x=>(x+t)%m),ds=dec(shift);ok(ds===d&&shift[f(u,f(ds,ds))]===(y[f(u,f(d,d))]+t)%m,"folding");foldChecks++}
  let numerator=0n;for(let b=1;b<4;b++){let distribution=A.map(a=>{let dist=Array(m).fill(0n);for(let u=0;u<4;u++){let pull=Array.from({length:4},(_,x)=>a[proj(u,b,x)]);for(const y of words){let mass=y.reduce((s,v,i)=>s*kernel(v,pull[i]),1n),d=dec(y);dist[y[f(u,f(d,d))]]+=mass}}ok(dist.reduce((s,x)=>s+x,0n)===4n*D**4n,"normalization");return dist});for(let i=0;i<A.length;i++)for(let j=0;j<A.length;j++){let vm=kernel(A[i][0],A[j][0])*kernel(A[i][1],A[j][1]),dot=distribution[i].reduce((s,x,k)=>s+x*distribution[j][k],0n);numerator+=vm*dot}}
  const acceptance=frac(numerator,3n*BigInt(m*m)*16n*D**10n);ok(acceptance===expected,"source match");tests.push({m,rho:`${num}/${den}`,acceptance,foldChecks});
 }
 const N=16384n,r=99n,s=100n;ok(N*r**4n>480n*32n*s**4n,"exponent");ok((N-1n)*(1n<<18n)<(1n<<480n),"error bound");const lowerNum=r**3n*(1n<<18n)-2n*s**3n,lowerDen=s**3n*(1n<<18n);ok(lowerNum*100n>97n*lowerDen,"finite lower bound");
 return {status:"PASS",plancherel:{collision:"29/100",hamming_gap:"71/100",cycle_twist_cases:cycleCases},projection_rank_regressions:projectionCases,adjoint_regressions:adjointCases,spectator:{dimension:4,commutator_squared_norms:[0,0],normalized_distance_squared:1},affine_fields:affineFields,affine_N4:{labelings,max_satisfied_edges:maxSat,edges:12,value:frac(BigInt(maxSat),12n)},folded_test_exhaustions:tests,finite_gap:{N:16384,rho:"99/100",source_upper:"1/64",decoder_error_upper:"1/262144",uniform_output_lower:frac(lowerNum,lowerDen),strictly_above:"97/100"}};
}
console.log(JSON.stringify(verify(),null,2));
