// Offline parser used in bulk replay extraction. Candidate-only; no network or source execution.
function bytes(s){return Array.from(s).reduce((a,c)=>a+(c.codePointAt(0)<128?1:c.codePointAt(0)<2048?2:c.codePointAt(0)<65536?3:4),0)}

function norm(s){return s.toLowerCase().trim().replace(/\s+/g," ")}

function safe(s){return typeof s==="string"&&/^[A-Za-z][A-Za-z'-]{0,39}(?: [A-Za-z][A-Za-z'-]{0,39}){0,2}$/.test(s)}

function other(s){return s==="red"?"blue":"red"}

function check(c,msg){if(!c)throw Error(msg)}

function splitGames(text){const lines=text.split(/\r?\n/);const starts=[];for(let i=0;i<lines.length;i++)if(/^Weave event: game_created - /.test(lines[i]))starts.push(i);return starts.map((s,i)=>({start:s+1,end:starts[i+1]??lines.length,lines:lines.slice(s,starts[i+1]??lines.length)}))}

function snapshot(lines,i){
 const h=lines[i].match(/^GAME: ([a-f0-9]+) game_state\.random_seed=(\d+)$/);check(h,"snapshot header");const turn=lines[i+1]?.match(/^Turn: (\d+), Current Team: (RED|BLUE)$/);const score=lines[i+2]?.match(/^RED remaining: (\d+), BLUE remaining: (\d+)$/);check(turn&&score&&/^={10,}$/.test(lines[i+3]??""),"snapshot score header");
 let j=i+4,board=[];for(let row=0;row<5;row++){while(j<lines.length&&!lines[j].trim())j++;const words=(lines[j++]??"").trim().split(/\s{2,}/).map(norm);const colors=(lines[j++]??"").trim().split(/\s+/).map(c=>c.match(/^\[(RED|BLUE|NEUTRAL|ASSASSIN)\]$/)?.[1].toLowerCase());check(words.length===5&&colors.length===5&&words.every(safe)&&colors.every(Boolean),"snapshot board row");for(let k=0;k<5;k++)board.push([words[k],colors[k]])}check(new Set(board.map(x=>x[0])).size===25,"snapshot repeated word");return {game:h[1],turn:Number(turn[1]),team:turn[2].toLowerCase(),red:Number(score[1]),blue:Number(score[2]),board,last:j-1};
}

function replayText(lines){
 const created=lines[0].match(/^Weave event: game_created - \{'game_id': '([a-f0-9]+)', 'seed': (?:None|\d+)\}$/);check(created,"game_created format");
 let current=null,board=null,initial=null,terminal=null,ended=false,announced=null,turn=0,clue=null,cluePrint=false,wrong=false,guesses=0,lastGuess=null,doneTurns=0;
 const seenWords=new Set(),events=[],stats={snapshots:0,clues:0,guesses:0,correct:0,wrong:0,turns_checked:0,printed_results_checked:0};
 const remaining=()=>{let x={red:0,blue:0};for(const [w,c] of board)if((c==="red"||c==="blue")&&!seenWords.has(w))x[c]++;return x};
 for(let i=1;i<lines.length;i++){
  const line=lines[i];let m;
  if(/^Weave event: game_started - /.test(line)){
    m=line.match(/^Weave event: game_started - \{'starting_team': '(red|blue)', 'red_cards': (\d+), 'blue_cards': (\d+)\}$/);check(m&&!current,"game_started format");current=m[1];initial=current;check(Number(m[2])===(current==="red"?9:8)&&Number(m[3])===(current==="blue"?9:8),"initial score");continue;
  }
  if(/^GAME: /.test(line)){
    const s=snapshot(lines,i);check(s.game===created[1]&&current,"snapshot game id or start");i=s.last;
    if(!board){check(turn===0&&s.turn===0&&s.team===initial,"initial snapshot turn");board=new Map(s.board);const colors=[...board.values()];check(colors.filter(c=>c===initial).length===9&&colors.filter(c=>c===other(initial)).length===8&&colors.filter(c=>c==="neutral").length===7&&colors.filter(c=>c==="assassin").length===1,"initial card counts")}
    check(s.board.every(([w,c])=>board.get(w)===c),"board assignment changed");
    const rem=remaining();check(s.red===rem.red&&s.blue===rem.blue,"snapshot score mismatch");if(!terminal)check(s.team===current&&s.turn===doneTurns,"snapshot turn or team mismatch");stats.snapshots++;continue;
  }
  if(/^Weave event: clue_generated - /.test(line)){
    m=line.match(/^Weave event: clue_generated - \{'turn': (\d+), 'team': '(red|blue)', 'clue_word': '([^']+)'\}$/);check(m&&board&&!terminal&&!ended&&!clue&&m[2]===current&&Number(m[1])===turn+1&&safe(m[3]),"clue event mismatch");turn++;clue={word:norm(m[3]),number:null};cluePrint=false;wrong=false;guesses=0;continue;
  }
  if(/^Spymaster gives clue:/.test(line)){
    m=line.match(/^Spymaster gives clue: '([^']+)' (\d+)$/);check(m&&clue&&!cluePrint&&norm(m[1])===clue.word&&Number(m[2])>=1&&Number(m[2])<=9,"printed clue mismatch");clue.number=Number(m[2]);cluePrint=true;stats.clues++;events.push({event:"clue",turn,team:current,...clue});continue;
  }
  if(/^Weave event: guess_made - /.test(line)){
    m=line.match(/^Weave event: guess_made - \{'turn': (\d+), 'team': '(red|blue)', 'word': '([^']+)', 'correct': (True|False)\}$/);check(m&&board&&clue&&cluePrint&&!wrong&&!terminal&&!ended&&!lastGuess&&m[2]===current&&Number(m[1])===turn&&safe(m[3]),"guess event mismatch");
    const w=norm(m[3]),col=board.get(w);check(col&&!seenWords.has(w),"unknown or repeated guess");check(++guesses<=clue.number+1,"guess limit");const correct=col===current;check(correct===(m[4]==="True"),"guess correctness mismatch");seenWords.add(w);stats.guesses++;stats[correct?"correct":"wrong"]++;wrong=!correct;const rem=remaining();if(col==="assassin")terminal=other(current);else if(rem.red===0)terminal="red";else if(rem.blue===0)terminal="blue";lastGuess=col;events.push({event:"guess",turn,team:current,word:w,revealed_color:col,correct,remaining:rem});continue;
  }
  if(/^Guess result: /.test(line)){
    m=line.match(/^Guess result: (RED|BLUE|NEUTRAL|ASSASSIN) card revealed$/);check(m&&lastGuess===m[1].toLowerCase(),"printed reveal mismatch");lastGuess=null;stats.printed_results_checked++;continue;
  }
  if(/^Weave event: turn_completed - /.test(line)){
    m=line.match(/^Weave event: turn_completed - \{'turn': (\d+), 'team': '(red|blue)', 'red_remaining': (\d+), 'blue_remaining': (\d+)\}$/);check(m&&cluePrint&&clue&&!lastGuess&&Number(m[1])===turn&&m[2]===current&&!ended,"turn completion mismatch");const rem=remaining();check(Number(m[3])===rem.red&&Number(m[4])===rem.blue,"turn score mismatch");stats.turns_checked++;doneTurns++;events.push({event:"turn_end",turn,team:current,remaining:rem});current=other(current);clue=null;cluePrint=false;continue;
  }
  if(/^Game over! /.test(line)){
    m=line.match(/^Game over! (RED|BLUE) team wins!$/);check(m&&terminal===m[1].toLowerCase()&&!announced,"printed winner mismatch");announced=terminal;continue;
  }
  if(/^Weave event: game_ended - /.test(line)){
    m=line.match(/^Weave event: game_ended - \{'outcome': \{'turns_played': (\d+), 'winner': '(RED|BLUE)', /);check(m&&terminal===m[2].toLowerCase()&&announced===terminal&&!ended&&!clue&&!lastGuess&&Number(m[1])===turn&&doneTurns===turn,"terminal outcome mismatch");ended=true;events.push({event:"game_end",winner:terminal,turns:turn,remaining:remaining()});continue;
  }
 }
 check(ended&&board&&stats.snapshots>=2&&stats.guesses===stats.printed_results_checked,"incomplete game or corroboration");
 const canonical=[...board].sort((a,b)=>a[0].localeCompare(b[0])).map(([w,c])=>`${w}:${c}`).join("|");
 const text=["Codenames annotated game replay.","Starting team: "+initial+".","Initial board (retrospective annotation, not an operative's observation): "+[...board].map(([w,c])=>`${w}=${c}`).join(", ")+".",...events.map(e=>e.event==="clue"?`Turn ${e.turn}, ${e.team}: clue ${e.word}, ${e.number}.`:e.event==="guess"?`${e.team} guessed ${e.word}; revealed ${e.revealed_color}; ${e.correct?"correct":"incorrect"}. Remaining red ${e.remaining.red}, blue ${e.remaining.blue}.`:e.event==="turn_end"?`Turn ended. Remaining red ${e.remaining.red}, blue ${e.remaining.blue}.`:`Game ended: ${e.winner} wins after ${e.turns} turns.`)].join("\n");
 return {canonical,initial_team:initial,board:[...board].map(([word,color])=>({word,color})),events,stats,text};
}
export {splitGames,replayText};
