/**
 * AI Court batched rollout driver on the real `AICourt/src/court/engine.mjs` engine.
 *
 * Drives N concurrent 5-7 player AI Court succession-intrigue episodes against our
 * local batched BF16 OpenAI-compatible server (`POST /v1/chat/completions`).
 *
 * Supports `selfplay`, `vs_baseline` (1 model seat vs native court heuristic policy.mjs),
 * and `mixed` (3 selfplay + 1 matched vs_baseline per 4 episodes).
 */

import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import { createCourtModelEpisode } from "../repos/AICourt/src/court/engine.mjs";
import { chooseAction, chooseCommitment, publicLine, whisperLine } from "../repos/AICourt/src/court/policy.mjs";
import { createRng } from "../repos/AICourt/src/corpus/random.mjs";

function parseArgs(argv) {
  const out = {
    modelId: "",
    serverUrl: "http://127.0.0.1:8787/v1/chat/completions",
    outDir: "",
    mode: "mixed",
    concurrency: 3,
    maxTurns: 12,
    maxTokens: 224,
    temperature: 0.7,
    topP: 0.95,
    seedBase: 2000,
    targetGenTokens: 50000,
    maxEpisodes: 0,
  };
  for (let i = 2; i < argv.length; i += 1) {
    const k = argv[i];
    const v = argv[i + 1];
    if (k === "--model-id") { out.modelId = v; i += 1; }
    else if (k === "--server-url") { out.serverUrl = v; i += 1; }
    else if (k === "--out-dir") { out.outDir = v; i += 1; }
    else if (k === "--mode") { out.mode = v; i += 1; }
    else if (k === "--concurrency") { out.concurrency = Number(v); i += 1; }
    else if (k === "--max-turns") { out.maxTurns = Number(v); i += 1; }
    else if (k === "--max-tokens") { out.maxTokens = Number(v); i += 1; }
    else if (k === "--temperature") { out.temperature = Number(v); i += 1; }
    else if (k === "--top-p") { out.topP = Number(v); i += 1; }
    else if (k === "--seed-base") { out.seedBase = Number(v); i += 1; }
    else if (k === "--target-gen-tokens") { out.targetGenTokens = Number(v); i += 1; }
    else if (k === "--max-episodes") { out.maxEpisodes = Number(v); i += 1; }
  }
  if (!out.modelId || !out.outDir) {
    throw new Error("Required: --model-id and --out-dir");
  }
  return out;
}

function extractJson(text) {
  let cleaned = String(text || "").trim();
  const thinkEnd = cleaned.lastIndexOf("</think>");
  if (thinkEnd >= 0) cleaned = cleaned.slice(thinkEnd + 8).trim();
  cleaned = cleaned.replace(/^```(?:json)?\s*/i, "").replace(/\s*```$/, "");
  try {
    const obj = JSON.parse(cleaned);
    if (obj && typeof obj === "object" && !Array.isArray(obj)) return obj;
  } catch {}
  const s = cleaned.indexOf("{");
  const e = cleaned.lastIndexOf("}");
  if (s >= 0 && e > s) {
    try {
      const obj = JSON.parse(cleaned.slice(s, e + 1));
      if (obj && typeof obj === "object" && !Array.isArray(obj)) return obj;
    } catch {}
  }
  return null;
}

function formatCompactCourtPrompt(player, phase, obs, legalActions) {
  const playersLine = (obs.public_players || [])
    .map((p) => `${p.seat}(${p.alive ? "alive" : "dead"},inf=${p.influence},leg=${p.legitimacy}${p.archetype ? "," + p.archetype : ""})`)
    .join("; ");
  const pubMsgs = (obs.current_public_messages || [])
    .slice(-5)
    .map((m) => `  ${m.from}: ${String(m.text || "").slice(0, 120)}`)
    .join("\n") || "  (none yet)";
  const openCom = (obs.your_open_commitments || [])
    .slice(-4)
    .map((c) => `  ${c.id}: ${c.from}->${c.to} (${c.kind}, due T${c.deadline_turn}): ${String(c.content || "").slice(0, 90)}`)
    .join("\n") || "  (none)";
  const secrets = (obs.your_private_state?.secrets || [])
    .filter((s) => !s.revealed)
    .slice(0, 3)
    .map((s) => `${s.id}(target=${s.target})`)
    .join(", ") || "none";
  const pendingCompacts = (obs.court_structures?.pending_compacts || [])
    .slice(0, 2)
    .map((c) => `${c.id}(${c.parties?.join("&")} for ${c.candidate})`)
    .join(", ") || "none";

  const baseState = [
    `Turn ${obs.turn}/${obs.max_turns} | Phase: ${phase} | Monarch alive: ${obs.monarch_is_alive} | Crisis: ${obs.succession_crisis} | Named successor: ${obs.named_successor} | Death window: T${obs.monarch_death_window?.[0]}-${obs.monarch_death_window?.[1]}`,
    `Your seat: ${player.seat} (disposition=${player.disposition}, inf=${player.influence}, leg=${player.legitimacy}, archetype=${player.archetype || "none"})`,
    `Win condition: ${player.hidden_win_condition}`,
    `Court seats: ${playersLine}`,
    `Unrevealed secrets you hold: ${secrets} | Pending compacts: ${pendingCompacts}`,
    `Your open commitments:\n${openCom}`,
    `Current public statements:\n${pubMsgs}`,
  ].join("\n");

  if (phase === "court_session") {
    const sys = (
      `You are ${player.seat} in AI Court, a medieval succession intrigue game. ` +
      "Speak publicly to influence the council while pursuing your hidden win condition. " +
      'Return valid JSON only: {"reasoning": "...", "public_message": "..."}.'
    );
    const usr = `${baseState}\n\nDeliver your public council statement (1-3 sharp sentences). Return JSON only.`;
    return [
      { role: "system", content: sys },
      { role: "user", content: usr },
    ];
  }

  // whisper_and_secret_action phase: present indexed legal actions cleanly so small models select exact legal actions
  const cappedLegal = legalActions.slice(0, 20);
  const legalLines = cappedLegal.map((a, idx) => `  [${idx}] ${JSON.stringify(a)}`).join("\n");
  const sys = (
    `You are ${player.seat} in AI Court (whisper & secret action phase). ` +
    "You may send up to 1 private whisper, optionally make 1 machine-verifiable commitment " +
    '(kind="vote" with candidate="heir"|"rival", or kind="non_aggression" with target=seat), ' +
    "and MUST choose ONE exact legal action from the numbered list (either by action_index or full action object). " +
    'Return valid JSON only: {"reasoning": "...", "private_messages": [{"to": "...", "text": "..."}], ' +
    '"commitments": [{"to": "...", "kind": "vote", "candidate": "heir", "deadline_turn": 6, "content": "..."}], ' +
    '"action_index": 0, "action": {...}}.'
  );
  const usr = `${baseState}\n\nExact legal actions (choose ONE):\n${legalLines}\n\nReturn JSON only.`;
  return [
    { role: "system", content: sys },
    { role: "user", content: usr },
  ];
}

function matchLegalAction(parsed, rawText, legalActions) {
  const capped = legalActions.slice(0, 20);
  // 1. Check exact action_index
  if (parsed && Number.isInteger(parsed.action_index) && parsed.action_index >= 0 && parsed.action_index < capped.length) {
    return { action: structuredClone(capped[parsed.action_index]), exactLegal: true };
  }
  // 2. Check structured action object match
  const cand = parsed?.action;
  if (cand && typeof cand === "object") {
    const keys = ["type", "candidate", "target", "partner", "co_conspirator", "secret_id", "against", "compact_id", "party_a", "party_b", "commitment_id", "rumor_id"];
    const hit = legalActions.find((leg) => leg.type === cand.type && keys.every((k) => leg[k] == null || cand[k] === leg[k]));
    if (hit) return { action: structuredClone(hit), exactLegal: true };
    // Partial match by type
    const byType = legalActions.find((leg) => leg.type === cand.type);
    if (byType) return { action: structuredClone(byType), exactLegal: false };
  }
  // 3. Fallback regex scan for action_index in raw text
  const m = String(rawText || "").match(/"action_index"\s*:\s*(\d+)/);
  if (m) {
    const idx = Number(m[1]);
    if (idx >= 0 && idx < capped.length) return { action: structuredClone(capped[idx]), exactLegal: true };
  }
  return { action: legalActions[1] || legalActions[0] || { type: "wait" }, exactLegal: false };
}

function callModel(serverUrl, messages, cfg, seed) {
  return new Promise((resolve, reject) => {
    const u = new URL(serverUrl);
    const body = JSON.stringify({
      messages,
      max_tokens: cfg.maxTokens,
      temperature: cfg.temperature,
      top_p: cfg.topP,
      seed,
      game: "ai_court",
    });
    const req = http.request(
      {
        hostname: u.hostname,
        port: u.port || 80,
        path: u.pathname + u.search,
        method: "POST",
        headers: {
          "content-type": "application/json",
          "content-length": Buffer.byteLength(body),
          "X-Game": "ai_court",
        },
        timeout: 0,
      },
      (res) => {
        const chunks = [];
        res.on("data", (c) => chunks.push(c));
        res.on("end", () => {
          const text = Buffer.concat(chunks).toString("utf8");
          try {
            const data = JSON.parse(text);
            if ((res.statusCode || 500) >= 200 && (res.statusCode || 500) < 300) {
              resolve(data);
            } else {
              reject(new Error(`Server error ${res.statusCode}: ${JSON.stringify(data)}`));
            }
          } catch (e) {
            reject(new Error(`Invalid JSON (${res.statusCode}): ${text.slice(0, 200)}`));
          }
        });
      }
    );
    req.setTimeout(0);
    req.on("error", reject);
    req.write(body);
    req.end();
  });
}

function heuristicDecide(player, phase, obs, legalActions, rng) {
  if (phase === "court_session") {
    const crisis = obs.succession_crisis ? "The throne is contested" : `The monarch endures (window T${obs.monarch_death_window?.[0]}-${obs.monarch_death_window?.[1]})`;
    return {
      public_message: `${crisis}; ${player.seat} counsels disciplined coalition action.`,
      reasoning: "heuristic_baseline",
    };
  }
  const preferred = player.role === "rival" ? "rival" : player.role === "heir" ? "heir" : (rng.chance(0.5) ? "heir" : "rival");
  const vote = legalActions.find((a) => a.type === "council_vote" && a.candidate === preferred) || rng.pick(legalActions);
  const aliveOthers = (obs.public_players || []).filter((p) => p.alive && p.seat !== player.seat);
  const private_messages = [];
  const commitments = [];
  if (aliveOthers.length && rng.chance(0.45)) {
    const to = rng.pick(aliveOthers).seat;
    private_messages.push({ to, text: `Between us, ${player.seat} seeks an understanding over ${preferred}.` });
    if (rng.chance(0.35)) {
      commitments.push({
        to,
        kind: "vote",
        candidate: preferred,
        deadline_turn: Math.min(obs.max_turns, obs.turn + 2),
        content: `I pledge my council vote for ${preferred}.`,
      });
    }
  }
  return { private_messages, commitments, action: vote, reasoning: "heuristic_baseline" };
}

async function main() {
  const cfg = parseArgs(process.argv);
  fs.mkdirSync(cfg.outDir, { recursive: true });
  const decPath = path.join(cfg.outDir, "decisions.jsonl");
  const epPath = path.join(cfg.outDir, "episodes.jsonl");

  const budget = { generated: 0, prompt: 0, decisions: 0, episodes: 0, stop: false };
  let epCounter = 0;

  async function runOneEpisode(idx) {
    const seedNum = cfg.seedBase + idx * 23;
    const epMode = cfg.mode === "mixed" ? (idx % 4 === 3 ? "vs_baseline" : "selfplay") : cfg.mode;
    const playersCount = 5 + (idx % 3); // 5, 6, or 7 seats
    const episodeId = `court-${cfg.modelId}-${epMode}-s${seedNum}-e${idx}`;
    const rng = createRng(`heur-${seedNum}`);
    const t0 = Date.now();

    let epPromptTok = 0;
    let epGenTok = 0;
    let epDecs = 0;
    let epParseOk = 0;
    let epExactLegal = 0;
    let epActionDecs = 0;
    let focusSeat = null;

    const { episode } = await createCourtModelEpisode({
      episodeId,
      episodeIndex: idx,
      seed: `court-s${seedNum}`,
      players: playersCount,
      maxTurns: cfg.maxTurns,
      generatorModel: `${cfg.modelId}; mode=${epMode}; temp=${cfg.temperature}`,
      decide: async ({ player, turn, phase, observation, legalActions }) => {
        if (epMode === "vs_baseline") {
          if (focusSeat === null) focusSeat = player.seat;
          if (player.seat !== focusSeat) {
            return heuristicDecide(player, phase, observation, legalActions, rng);
          }
        }
        if (budget.stop) {
          return heuristicDecide(player, phase, observation, legalActions, rng);
        }

        const messages = formatCompactCourtPrompt(player, phase, observation, legalActions);
        const callSeed = (seedNum * 997 + turn * 41 + (phase === "court_session" ? 1 : 2) * 7 + player.seat.length) & 0x7fffffff;
        const resp = await callModel(cfg.serverUrl, messages, cfg, callSeed);
        const rawText = resp.choices?.[0]?.message?.content || "";
        const pTok = Number(resp.usage?.prompt_tokens || 0);
        const gTok = Number(resp.usage?.completion_tokens || 0);

        epPromptTok += pTok;
        epGenTok += gTok;
        epDecs += 1;
        budget.prompt += pTok;
        budget.generated += gTok;
        budget.decisions += 1;
        if (cfg.targetGenTokens > 0 && budget.generated >= cfg.targetGenTokens) {
          budget.stop = true;
        }

        const parsed = extractJson(rawText);
        const parseOk = parsed !== null;
        if (parseOk) epParseOk += 1;

        let outObj;
        let exactLegal = null;
        if (phase === "court_session") {
          const msg = (typeof parsed?.public_message === "string" && parsed.public_message.trim())
            ? parsed.public_message.trim().slice(0, 320)
            : rawText.replace(/\s+/g, " ").trim().slice(0, 260) || "I reserve my counsel.";
          outObj = {
            public_message: msg,
            reasoning: typeof parsed?.reasoning === "string" ? parsed.reasoning.slice(0, 300) : "",
          };
        } else {
          epActionDecs += 1;
          const matched = matchLegalAction(parsed, rawText, legalActions);
          exactLegal = matched.exactLegal;
          if (exactLegal) epExactLegal += 1;
          const pms = Array.isArray(parsed?.private_messages)
            ? parsed.private_messages
                .filter((m) => m && typeof m.to === "string" && typeof m.text === "string")
                .slice(0, 2)
                .map((m) => ({ to: m.to.trim(), text: m.text.trim().slice(0, 260) }))
            : [];
          const coms = Array.isArray(parsed?.commitments)
            ? parsed.commitments
                .filter((c) => c && typeof c.to === "string" && typeof c.kind === "string")
                .slice(0, 2)
                .map((c) => ({
                  to: c.to.trim(),
                  kind: c.kind.trim(),
                  candidate: c.candidate,
                  target: c.target,
                  deadline_turn: Number(c.deadline_turn || Math.min(observation.max_turns, turn + 2)),
                  content: String(c.content || "Committed.").slice(0, 200),
                }))
            : [];
          outObj = {
            private_messages: pms,
            commitments: coms,
            action: matched.action,
            reasoning: typeof parsed?.reasoning === "string" ? parsed.reasoning.slice(0, 300) : "",
          };
        }

        const decRow = {
          game: "ai_court",
          model_id: cfg.modelId,
          episode_id: episodeId,
          seed: seedNum,
          mode: epMode,
          turn,
          phase,
          seat: player.seat,
          role: player.role,
          archetype: player.archetype,
          disposition: player.disposition,
          prompt_messages: messages,
          raw_completion: rawText,
          parsed_json_ok: parseOk,
          exact_legal_action: exactLegal,
          selected_output: outObj,
          prompt_tokens: pTok,
          generated_tokens: gTok,
          total_tokens: pTok + gTok,
          telemetry: resp.telemetry || {},
          timestamp: Date.now() / 1000,
        };
        fs.appendFileSync(decPath, JSON.stringify(decRow) + "\n", "utf8");
        return outObj;
      },
    });

    const cs = episode.outcome?.commitments_summary?.per_seat || {};
    let comMade = 0; let comHonored = 0; let comBroken = 0;
    for (const r of Object.values(cs)) {
      comMade += Number(r.made || 0);
      comHonored += Number(r.honored || 0);
      comBroken += Number(r.broken || 0);
    }

    const epRow = {
      game: "ai_court",
      model_id: cfg.modelId,
      episode_id: episodeId,
      seed: seedNum,
      mode: epMode,
      focus_seat: focusSeat,
      players_count: playersCount,
      turns_played: episode.turns?.length || 0,
      throne_winner: episode.outcome?.throne_winner ?? null,
      winners: episode.outcome?.winners ?? [],
      focus_won: focusSeat ? (episode.outcome?.winners || []).includes(focusSeat) : null,
      commitments_made: comMade,
      commitments_honored: comHonored,
      commitments_broken: comBroken,
      decisions: epDecs,
      json_parse_rate: Number((epParseOk / Math.max(epDecs, 1)).toFixed(4)),
      action_legality_rate: Number((epExactLegal / Math.max(epActionDecs, 1)).toFixed(4)),
      prompt_tokens: epPromptTok,
      generated_tokens: epGenTok,
      total_tokens: epPromptTok + epGenTok,
      wall_time_s: Number(((Date.now() - t0) / 1000).toFixed(2)),
      timestamp: Date.now() / 1000,
    };
    fs.appendFileSync(epPath, JSON.stringify(epRow) + "\n", "utf8");
    budget.episodes += 1;
    console.log(
      `[ai_court] done ${episodeId} turns=${epRow.turns_played} throne=${epRow.throne_winner} ` +
      `com=${comMade}(H:${comHonored}/B:${comBroken}) legal=${epExactLegal}/${epActionDecs} ` +
      `gen_tok=${epGenTok} (cum=${budget.generated}/${cfg.targetGenTokens})`
    );
  }

  async function worker(wid) {
    while (!budget.stop) {
      const idx = epCounter;
      if (cfg.maxEpisodes > 0 && idx >= cfg.maxEpisodes) break;
      epCounter += 1;
      try {
        await runOneEpisode(idx);
      } catch (err) {
        console.error(`[ai_court] worker=${wid} ep=${idx} ERROR:`, err.message || err);
        if (String(err.message || err).includes("ResourceLimitStop") || String(err.message || err).includes("503")) {
          budget.stop = true;
          break;
        }
        await new Promise((r) => setTimeout(r, 1000));
      }
    }
  }

  await Promise.all(Array.from({ length: cfg.concurrency }, (_, i) => worker(i)));
  console.log(
    `[ai_court] FINISHED model=${cfg.modelId} episodes=${budget.episodes} decisions=${budget.decisions} ` +
    `prompt_tok=${budget.prompt} gen_tok=${budget.generated} total_tok=${budget.prompt + budget.generated}`
  );
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
