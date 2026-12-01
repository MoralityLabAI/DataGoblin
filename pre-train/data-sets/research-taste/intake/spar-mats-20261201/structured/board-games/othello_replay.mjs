// Independent Othello legal-placement validator; no source code execution or network.
const squares=Array.from({length:64},(_,i)=>i).filter(i=>![27,28,35,36].includes(i));
const directions=[[-1,-1],[-1,0],[-1,1],[0,-1],[0,1],[1,-1],[1,0],[1,1]];
function check(c,m){if(!c)throw Error(m)}

function initial(){let b=Array(64).fill(0);b[28]=b[35]=1;b[27]=b[36]=-1;return b}

function flips(b,i,side){if(i<0||i>=64||b[i]!==0)return [];let out=[];for(const [dr,dc] of directions){let r=Math.floor(i/8)+dr,c=i%8+dc,line=[];while(r>=0&&r<8&&c>=0&&c<8&&b[8*r+c]===-side){line.push(8*r+c);r+=dr;c+=dc}if(line.length&&r>=0&&r<8&&c>=0&&c<8&&b[8*r+c]===side)out.push(...line)}return out}

function legal(b,side){let a=[];for(let i=0;i<64;i++)if(flips(b,i,side).length)a.push(i);return a}

function apply(b,i,side){const f=flips(b,i,side);check(f.length>0,"illegal move");b[i]=side;for(const j of f)b[j]=side}

function transform(i,k){let r=Math.floor(i/8),c=i%8;if(k>=4)c=7-c;for(let j=0;j<k%4;j++)[r,c]=[c,7-r];return r*8+c}

function groupKey(moves){return Array.from({length:8},(_,k)=>moves.slice(0,12).map(i=>String(transform(i,k)).padStart(2,"0")).join("")).sort()[0]}

function replay(tokens,complete=true){check(Array.isArray(tokens)&&tokens.length>0&&tokens.length<=60,"bad sequence length");if(complete)check(tokens.length===60,"expected 60 recorded placements");const board=initial(),moves=[],events=[];let side=1,passes=0;for(const t of tokens){check(Number.isInteger(t)&&t>=1&&t<=60,"unrecognized token or explicit pass");const i=squares[t-1];if(!legal(board,side).length){check(legal(board,-side).length,"move after terminal");events.push({kind:"pass",side});passes++;side=-side}check(flips(board,i,side).length>0,"illegal move");apply(board,i,side);moves.push(i);events.push({kind:"move",side,square:String.fromCharCode(97+Math.floor(i/8))+(i%8+1)});side=-side}
 const black=board.filter(x=>x===1).length,white=board.filter(x=>x===-1).length;check(black+white===4+tokens.length,"occupancy invariant");if(complete)check(black+white===64&&!legal(board,side).length&&!legal(board,-side).length,"not complete");return {moves,events,passes,black,white,group:groupKey(moves),root:moves.map(x=>String(x).padStart(2,"0")).join(""),complete}}
export {replay,groupKey};
