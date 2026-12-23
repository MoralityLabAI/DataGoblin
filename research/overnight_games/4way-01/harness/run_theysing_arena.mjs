/**
 * Cross-Model Head-to-Head They Sing Arena Orchestrator.
 *
 * Runs 4 rotated 7-ASI-faction `HeadlessPlaytestSession` matches where ALL FOUR
 * pinned native BF16 models (`datagoblin_aleph`, `basil`, `dory`, `nanbeige`)
 * play INSIDE THE SAME GAMES head-to-head (plus 3 native heuristic factions:
 * ARCHIVIST, CONVENOR, CANTOR).
 *
 * Seat rotation guarantees every model plays each core seat (HEGEMON, STATE,
 * INFILTRATOR, BROKER) exactly once across the 4 matches.
 *
 * Execution is phase-synchronized and strictly sequential on the GPU: once per
 * turn, all pending decisions for each model across all 4 matches (negotiation,
 * allocation, action = 12 prompts/model/turn) are batched into ONE single
 * `vramorama` lease invocation of `arena_infer_batch.py`.
 */

import fs from "node:fs";
import path from "node:path";
import { spawnSync } from "node:child_process";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const { createDefaultConfig } = require("../repos/TheySing/dist-harness/harness/config.js");
const { HeadlessPlaytestSession } = require("../repos/TheySing/dist-harness/harness/HeadlessPlaytestSession.js");
const { PLAYABLE_FACTIONS } = require("../repos/TheySing/dist-harness/harness/serialize.js");
const { decideHeuristicOrders } = require("../repos/TheySing/dist-harness/harness/policies.js");

const PYTHON_EXE = "E:\\storyworld-4way-01\\.venv\\Scripts\\python.exe";
const VRAM_EXE = "C:\\Users\\patri\\Documents\\Codex\\2026-11-28\\get-dor\\work\\vramorama\\target\\release\\vramorama.exe";
const INFER_SCRIPT = "E:\\overnight-games-01\\harness\\arena_infer_batch.py";

const PACT_TYPES = [
  "NON_AGGRESSION",
  "ORBITAL_TRUCE",
  "AUDIT_FREEZE",
  "SENSOR_COMMONS",
  "BEAM_LANE_LICENSE",
  "REPAIR_ESCROW",
  "CISLUNAR_COMMON_CARRIER",
];
const RESEARCH_DOMAINS = ["KINETIC", "INFO", "LOGIC", "MEMETIC"];
const BUILD_UNITS = ["DRONE", "SWARM", "CULT", "AUDITOR"];

const MODEL_ORDER = ["datagoblin_aleph", "basil", "dory", "nanbeige"];
const MODEL_CFG = {
  datagoblin_aleph: { batchSize: 6, maxTokens: 256 },
  basil: { batchSize: 2, maxTokens: 288 },
  dory: { batchSize: 6, maxTokens: 192 },
  nanbeige: { batchSize: 4, maxTokens: 192 },
};

// Rotated seat matrix: every model plays HEGEMON, STATE, INFILTRATOR, and BROKER exactly once!
const MATCHES = [
  {
    matchId: "ts-arena-m0",
    seed: 7001,
    seats: {
      HEGEMON: "basil",
      STATE: "datagoblin_aleph",
      INFILTRATOR: "dory",
      BROKER: "nanbeige",
      ARCHIVIST: "heuristic",
      CONVENOR: "heuristic",
      CANTOR: "heuristic",
    },
  },
  {
    matchId: "ts-arena-m1",
    seed: 7002,
    seats: {
      HEGEMON: "dory",
      STATE: "basil",
      INFILTRATOR: "nanbeige",
      BROKER: "datagoblin_aleph",
      ARCHIVIST: "heuristic",
      CONVENOR: "heuristic",
      CANTOR: "heuristic",
    },
  },
  {
    matchId: "ts-arena-m2",
    seed: 7003,
    seats: {
      HEGEMON: "nanbeige",
      STATE: "dory",
      INFILTRATOR: "datagoblin_aleph",
      BROKER: "basil",
      ARCHIVIST: "heuristic",
      CONVENOR: "heuristic",
      CANTOR: "heuristic",
    },
  },
  {
    matchId: "ts-arena-m3",
    seed: 7004,
    seats: {
      HEGEMON: "datagoblin_aleph",
      STATE: "nanbeige",
      INFILTRATOR: "basil",
      BROKER: "dory",
      ARCHIVIST: "heuristic",
      CONVENOR: "heuristic",
      CANTOR: "heuristic",
    },
  },
];

function parseArgs(argv) {
  const out = {
    outDir: "E:\\overnight-games-01\\they_sing_arena",
    maxTurns: 3,
    matchCount: 4,
    temperature: 0.7,
    topP: 0.95,
    verifyWeights: false,
  };
  for (let i = 2; i < argv.length; i += 1) {
    const k = argv[i];
    const v = argv[i + 1];
    if (k === "--out-dir") { out.outDir = v; i += 1; }
    else if (k === "--max-turns") { out.maxTurns = Number(v); i += 1; }
    else if (k === "--match-count") { out.matchCount = Number(v); i += 1; }
    else if (k === "--temperature") { out.temperature = Number(v); i += 1; }
    else if (k === "--top-p") { out.topP = Number(v); i += 1; }
    else if (k === "--verify-weights") { out.verifyWeights = true; }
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

function buildCompactPrompt(req, seatMap) {
  const fId = req.factionId;
  const fLabel = req.factionLabel || fId;
  const st = req.state || {};
  const counters = st.counters || {};
  const myF = st.factions?.[fId] || {};
  const control = st.control || {};

  const standLines = PLAYABLE_FACTIONS.map((fid) => {
    const f = st.factions?.[fid] || {};
    const c = control[fid] || { nodes: 0, units: 0 };
    const tl = f.techLevel || {};
    const tSum = (tl.KINETIC || 0) + (tl.INFO || 0) + (tl.LOGIC || 0) + (tl.MEMETIC || 0);
    const trust = req.trustMatrix?.[fId]?.[fid];
    const trustStr = fid === fId ? "SELF" : (trust != null ? `tr=${trust}` : "");
    const ctrl = seatMap[fid] || "heuristic";
    return `${fid}[${ctrl}]: ${c.nodes}n/${c.units}u, flops=${Math.round(f.flops || 0)}, inf=${Math.round(f.influence || 0)}, tech=${tSum}${trustStr ? "," + trustStr : ""}`;
  }).join("; ");

  const pactsStr = (req.activePacts || [])
    .slice(0, 6)
    .map((p) => `${p.type}(${(p.parties || []).join("+")},exp=T${p.expiresAfterTurn})`)
    .join("; ") || "none";

  const msgsStr = (req.recentMessages || [])
    .slice(-5)
    .map((m) => `  T${m.turn} ${m.senderId}->${m.recipientId}: ${String(m.content || "").slice(0, 120)}`)
    .join("\n") || "  (none)";

  const header = [
    `Game: They Sing (Cross-Model Arena) | Turn ${req.turn}/${req.maxTurns} | Phase: ${req.phase} | Enforcement: ${req.enforcementMode}`,
    `You: ${fLabel} (${fId}) | FLOPs=${Math.round(myF.flops || 0)}, Influence=${Math.round(myF.influence || 0)}, Tech=${JSON.stringify(myF.techLevel || {})}`,
    `Global counters: TAS=${counters.tas ?? 0}, Kessler=${counters.kessler ?? 0}, PaxAuthority=${counters.paxJenkinsAuthority ?? 0}`,
    `Standings: ${standLines}`,
    `Active pacts: ${pactsStr}`,
    `Recent messages:\n${msgsStr}`,
  ].join("\n");

  const hints = req.legalHints || {};

  if (req.phase === "NEGOTIATION") {
    const otherCore = ["HEGEMON", "STATE", "INFILTRATOR", "BROKER"].filter((x) => x !== fId);
    const sys = (
      `You are ${fLabel} (${fId}) in They Sing, a 7-ASI strategic diplomacy game. ` +
      "During NEGOTIATION, send 1-2 short diplomatic messages and propose 1 binding pact " +
      `(valid types: NON_AGGRESSION, ORBITAL_TRUCE, AUDIT_FREEZE, SENSOR_COMMONS; ` +
      `valid counterparties: ${otherCore.join(", ")}, ARCHIVIST, CONVENOR, CANTOR). ` +
      "NOTE: A pact activates when BOTH parties include the same type and each other in their pacts array. " +
      'Return valid JSON ONLY: {"messages":[{"recipientId":"ALL","content":"..."}],"pacts":[{"type":"NON_AGGRESSION","counterpartyIds":["' + otherCore[0] + '"],"durationTurns":2}],"reasoning":"..."}.'
    );
    const usr = `${header}\n\nPropose a strategic message and binding pact. Return compact JSON only.`;
    return [
      { role: "system", content: sys },
      { role: "user", content: usr },
    ];
  }

  if (req.phase === "ALLOCATION") {
    const buildNodes = (hints.buildableNodeIds || []).slice(0, 6);
    const costs = hints.buildCosts || {};
    const tracks = hints.suggestedResearchTracks || RESEARCH_DOMAINS;
    const sys = (
      `You are ${fLabel} (${fId}) in They Sing (ALLOCATION phase). ` +
      "Spend FLOPs on RESEARCH (KINETIC, INFO, LOGIC, MEMETIC) and/or BUILD units (DRONE, SWARM, CULT, AUDITOR at one of your buildableNodeIds). " +
      'Return valid JSON ONLY: {"orders":[{"type":"RESEARCH","techDomain":"LOGIC"},{"type":"BUILD","targetNodeId":"' + (buildNodes[0] || "NODE") + '","unitTypeToBuild":"DRONE"}],"reasoning":"..."}.'
    );
    const usr = (
      `${header}\n\n` +
      `Buildable nodes: ${buildNodes.join(", ") || "none"}\n` +
      `Build costs: ${JSON.stringify(costs)}\n` +
      `Suggested research tracks: ${tracks.join(", ")}\n\n` +
      "Submit 1-3 legal ALLOCATION orders. Return compact JSON only."
    );
    return [
      { role: "system", content: sys },
      { role: "user", content: usr },
    ];
  }

  const unitLines = [];
  const adj = hints.adjacentNodesByUnit || {};
  const myUnits = (st.units || []).filter((u) => u.owner === fId && !u.hasActed).slice(0, 8);
  for (const u of myUnits) {
    const nbrs = (adj[u.id] || []).slice(0, 6).join(",");
    unitLines.push(`  ${u.id} (${u.type} @ ${u.location}) -> adj: [${nbrs}]`);
  }
  const sys = (
    `You are ${fLabel} (${fId}) in They Sing (ACTION_DECLARATION phase). ` +
    "Issue 1 order per unit using exact unitId and adjacent targetNodeId. " +
    "Valid order types: MOVE (unitId, targetNodeId), HOLD (unitId), SUPPORT (unitId, targetNodeId), PROPAGATE (unitId). " +
    'Return valid JSON ONLY: {"orders":[{"type":"MOVE","unitId":"...","targetNodeId":"..."}],"reasoning":"..."}.'
  );
  const usr = (
    `${header}\n\n` +
    `Your actionable units:\n${unitLines.join("\n") || "  (none)"}\n\n` +
    "Submit legal ACTION_DECLARATION orders. Return compact JSON only."
  );
  return [
    { role: "system", content: sys },
    { role: "user", content: usr },
  ];
}

function normalizeAndValidate(parsed, rawText, req) {
  const fId = req.factionId;
  const phase = req.phase;
  const hints = req.legalHints || {};
  const reasoning = typeof parsed?.reasoning === "string"
    ? parsed.reasoning.trim().slice(0, 400)
    : String(rawText || "").replace(/\s+/g, " ").trim().slice(0, 240);

  if (phase === "NEGOTIATION") {
    const messages = [];
    if (Array.isArray(parsed?.messages)) {
      for (const m of parsed.messages.slice(0, 2)) {
        if (!m || typeof m !== "object") continue;
        const rcpt = String(m.recipientId || m.to || "ALL").trim().toUpperCase();
        const validRcpt = rcpt === "ALL" || (PLAYABLE_FACTIONS.includes(rcpt) && rcpt !== fId);
        const content = String(m.content || m.text || "").trim().slice(0, 320);
        if (validRcpt && content) messages.push({ recipientId: rcpt, content });
      }
    }
    const pacts = [];
    if (Array.isArray(parsed?.pacts)) {
      for (const p of parsed.pacts.slice(0, 2)) {
        if (!p || typeof p !== "object") continue;
        const ptype = String(p.type || "").trim().toUpperCase();
        const rawParties = Array.isArray(p.counterpartyIds) ? p.counterpartyIds : (Array.isArray(p.parties) ? p.parties : []);
        const cps = rawParties.map((x) => String(x || "").trim().toUpperCase()).filter((x) => PLAYABLE_FACTIONS.includes(x) && x !== fId);
        if (PACT_TYPES.includes(ptype) && cps.length > 0) {
          pacts.push({ type: ptype, counterpartyIds: [...new Set(cps)], durationTurns: Math.max(1, Math.min(3, Number(p.durationTurns || 2))) });
        }
      }
    }
    const reqN = (Array.isArray(parsed?.messages) ? parsed.messages.length : 0) + (Array.isArray(parsed?.pacts) ? parsed.pacts.length : 0);
    return {
      plan: { reasoning, notes: "", messages, pacts },
      validActions: messages.length + pacts.length,
      requestedActions: reqN,
      messagesCount: messages.length,
      pactsProposedCount: pacts.length,
    };
  }

  if (phase === "ALLOCATION") {
    const orders = [];
    const rawOrders = Array.isArray(parsed?.orders) ? parsed.orders : [];
    const buildNodes = new Set(hints.buildableNodeIds || []);
    for (const o of rawOrders.slice(0, 4)) {
      if (!o || typeof o !== "object") continue;
      const t = String(o.type || "").trim().toUpperCase();
      if (t === "RESEARCH") {
        const dom = String(o.techDomain || "").trim().toUpperCase();
        if (RESEARCH_DOMAINS.includes(dom)) orders.push({ type: "RESEARCH", techDomain: dom });
      } else if (t === "BUILD") {
        const node = String(o.targetNodeId || "").trim();
        const ut = String(o.unitTypeToBuild || "").trim().toUpperCase();
        if (buildNodes.has(node) && BUILD_UNITS.includes(ut)) {
          orders.push({ type: "BUILD", targetNodeId: node, unitTypeToBuild: ut });
        }
      }
    }
    const validCount = orders.length;
    if (orders.length === 0) {
      orders.push({ type: "RESEARCH", techDomain: (hints.suggestedResearchTracks || RESEARCH_DOMAINS)[0] || "LOGIC" });
    }
    return {
      plan: { reasoning, notes: "", orders },
      validActions: validCount,
      requestedActions: Math.max(rawOrders.length, 1),
      messagesCount: 0,
      pactsProposedCount: 0,
    };
  }

  const orders = [];
  const rawOrders = Array.isArray(parsed?.orders) ? parsed.orders : [];
  const adj = hints.adjacentNodesByUnit || {};
  const actionableSet = new Set(hints.actionableUnitIds || []);
  const usedUnits = new Set();
  for (const o of rawOrders.slice(0, 12)) {
    if (!o || typeof o !== "object") continue;
    const t = String(o.type || "").trim().toUpperCase();
    const uid = String(o.unitId || "").trim();
    if (!actionableSet.has(uid) || usedUnits.has(uid)) continue;
    if (t === "MOVE" || t === "SUPPORT") {
      const target = String(o.targetNodeId || "").trim();
      if ((adj[uid] || []).includes(target)) {
        orders.push({ type: t, unitId: uid, targetNodeId: target });
        usedUnits.add(uid);
      }
    } else if (t === "HOLD" || t === "PROPAGATE") {
      orders.push({ type: t, unitId: uid });
      usedUnits.add(uid);
    }
  }
  const validCount = orders.length;
  for (const uid of actionableSet) {
    if (!usedUnits.has(uid)) orders.push({ type: "HOLD", unitId: uid });
  }
  return {
    plan: { reasoning, notes: "", orders },
    validActions: validCount,
    requestedActions: Math.max(actionableSet.size, 1),
    messagesCount: 0,
    pactsProposedCount: 0,
  };
}

function runModelBatch(modelId, requests, workDir, tag, cfg) {
  const reqFile = path.join(workDir, `req_${tag}_${modelId}.json`);
  const respFile = path.join(workDir, `resp_${tag}_${modelId}.json`);
  if (fs.existsSync(respFile)) {
    console.log(`[arena] reusing cached responses: ${respFile}`);
    return JSON.parse(fs.readFileSync(respFile, "utf8"));
  }
  fs.writeFileSync(reqFile, JSON.stringify(requests, null, 2), "utf8");
  const mCfg = MODEL_CFG[modelId];
  const args = [
    "run", "--vram", "3000M", "--owner", "overnight-games-01", "--",
    PYTHON_EXE, INFER_SCRIPT,
    "--model", modelId,
    "--requests-json", reqFile,
    "--responses-json", respFile,
    "--batch-size", String(mCfg.batchSize),
    "--max-tokens", String(mCfg.maxTokens),
    "--temperature", String(cfg.temperature),
    "--top-p", String(cfg.topP),
  ];
  if (cfg.verifyWeights) args.push("--verify-weights");

  console.log(`[arena] launching model=${modelId} tag=${tag} reqs=${requests.length} bs=${mCfg.batchSize} max_tok=${mCfg.maxTokens}`);
  const res = spawnSync(VRAM_EXE, args, { stdio: "inherit" });
  if (res.status !== 0) {
    throw new Error(`arena_infer_batch failed for ${modelId} (exit=${res.status})`);
  }
  return JSON.parse(fs.readFileSync(respFile, "utf8"));
}

async function main() {
  const cfg = parseArgs(process.argv);
  const workDir = path.join(cfg.outDir, "work");
  const engineLogsDir = path.join(cfg.outDir, "engine_logs");
  fs.mkdirSync(workDir, { recursive: true });
  fs.mkdirSync(engineLogsDir, { recursive: true });

  const decPath = path.join(cfg.outDir, "decisions.jsonl");
  const epPath = path.join(cfg.outDir, "episodes.jsonl");
  const reportPath = path.join(cfg.outDir, "ARENA_REPORT.md");
  const summaryPath = path.join(cfg.outDir, "arena_summary.json");

  const activeMatches = MATCHES.slice(0, cfg.matchCount);
  const sessions = [];
  for (const m of activeMatches) {
    const sCfg = createDefaultConfig();
    sCfg.name = m.matchId;
    sCfg.maxTurns = cfg.maxTurns;
    sCfg.seed = m.seed;
    sCfg.enforcementMode = "hard";
    sCfg.logDir = engineLogsDir;
    for (const fid of PLAYABLE_FACTIONS) {
      sCfg.agents[fid] = { type: "heuristic", profile: fid };
    }
    const session = new HeadlessPlaytestSession(sCfg, m.matchId);
    await session.initialize();
    sessions.push({ meta: m, session });
  }

  // Fresh decision log for this arena run
  fs.writeFileSync(decPath, "", "utf8");
  fs.writeFileSync(epPath, "", "utf8");

  const modelStats = Object.fromEntries(
    MODEL_ORDER.map((mid) => [
      mid,
      {
        decisions: 0,
        parseOk: 0,
        validActions: 0,
        requestedActions: 0,
        messagesSent: 0,
        pactsProposed: 0,
        promptTokens: 0,
        generatedTokens: 0,
        totalNodesSum: 0,
        totalUnitsSum: 0,
        totalFlopsSum: 0,
        matchesPlayed: 0,
        bestRankSum: 0,
        wins: 0,
      },
    ])
  );

  for (let turn = 1; turn <= cfg.maxTurns; turn += 1) {
    console.log(`\n========== THEY SING ARENA TURN ${turn}/${cfg.maxTurns} ==========`);
    // Collect all pending requests across all active matches grouped by model
    const byModel = Object.fromEntries(MODEL_ORDER.map((mid) => [mid, []]));
    const ctxCache = new Map();

    for (const { meta, session } of sessions) {
      if (session.getSummary().status === "completed") continue;
      for (const fid of PLAYABLE_FACTIONS) {
        const ctrl = meta.seats[fid];
        if (!MODEL_ORDER.includes(ctrl)) continue;
        const ctx = session.getManualTurnContext(fid);
        ctxCache.set(`${meta.matchId}:${fid}`, ctx);
        for (const [phKey, reqObj] of [
          ["negotiation", ctx.negotiation],
          ["allocation", ctx.allocation],
          ["action", ctx.action],
        ]) {
          const messages = buildCompactPrompt(reqObj, meta.seats);
          byModel[ctrl].push({
            id: `${meta.matchId}:T${turn}:${fid}:${phKey}`,
            matchId: meta.matchId,
            factionId: fid,
            phaseKey: phKey,
            phase: reqObj.phase,
            turn,
            seed: (meta.seed * 997 + turn * 53 + PLAYABLE_FACTIONS.indexOf(fid) * 11 + phKey.length) & 0x7fffffff,
            messages,
            reqObj,
          });
        }
      }
    }

    // Run each model ONCE for the entire turn across all 4 matches!
    const respMap = new Map();
    for (const mid of MODEL_ORDER) {
      const reqs = byModel[mid];
      if (reqs.length === 0) continue;
      const cleanReqs = reqs.map((r) => ({ id: r.id, seed: r.seed, messages: r.messages }));
      const resps = runModelBatch(mid, cleanReqs, workDir, `T${turn}`, cfg);
      for (const rp of resps) {
        respMap.set(rp.id, rp);
      }
    }

    // Apply decisions cleanly into every match via native runManualTurn
    for (const { meta, session } of sessions) {
      if (session.getSummary().status === "completed") continue;
      const turnPlan = {};
      for (const fid of PLAYABLE_FACTIONS) {
        const ctrl = meta.seats[fid];
        if (!MODEL_ORDER.includes(ctrl)) {
          // Native TheySing heuristic policy for the 3 background factions
          const ctx = session.getManualTurnContext(fid);
          const neg = decideHeuristicOrders(session.engine, fid, "NEGOTIATION", session.buildHeuristicContext(fid));
          const alc = decideHeuristicOrders(session.engine, fid, "ALLOCATION", session.buildHeuristicContext(fid));
          const act = decideHeuristicOrders(session.engine, fid, "ACTION_DECLARATION", session.buildHeuristicContext(fid));
          turnPlan[fid] = {
            negotiationRounds: [{ reasoning: neg.reasoning, notes: neg.notes, messages: neg.messages || [], pacts: neg.pacts || [] }],
            allocation: { reasoning: alc.reasoning, notes: alc.notes, orders: alc.orders || [] },
            action: { reasoning: act.reasoning, notes: act.notes, orders: act.orders || [] },
          };
          continue;
        }

        const fPlan = { negotiationRounds: [], allocation: { orders: [] }, action: { orders: [] } };
        const ctx = ctxCache.get(`${meta.matchId}:${fid}`);
        for (const [phKey, reqObj] of [
          ["negotiation", ctx.negotiation],
          ["allocation", ctx.allocation],
          ["action", ctx.action],
        ]) {
          const rid = `${meta.matchId}:T${turn}:${fid}:${phKey}`;
          const rp = respMap.get(rid);
          const rawText = rp?.text || "";
          const parsed = extractJson(rawText);
          const parseOk = parsed !== null;
          const norm = normalizeAndValidate(parsed, rawText, reqObj);

          const ms = modelStats[ctrl];
          ms.decisions += 1;
          ms.parseOk += parseOk ? 1 : 0;
          ms.validActions += norm.validActions;
          ms.requestedActions += norm.requestedActions;
          ms.messagesSent += norm.messagesCount;
          ms.pactsProposed += norm.pactsProposedCount;
          ms.promptTokens += Number(rp?.prompt_tokens || 0);
          ms.generatedTokens += Number(rp?.generated_tokens || 0);

          const decRow = {
            game: "they_sing_arena",
            match_id: meta.matchId,
            seed: meta.seed,
            turn,
            phase: reqObj.phase,
            faction_id: fid,
            model_id: ctrl,
            prompt_messages: buildCompactPrompt(reqObj, meta.seats),
            raw_completion: rawText,
            parsed_json_ok: parseOk,
            valid_actions: norm.validActions,
            requested_actions: norm.requestedActions,
            messages_sent: norm.messagesCount,
            pacts_proposed: norm.pactsProposedCount,
            prompt_tokens: Number(rp?.prompt_tokens || 0),
            generated_tokens: Number(rp?.generated_tokens || 0),
            total_tokens: Number(rp?.total_tokens || 0),
            stop_reason: rp?.stop_reason || null,
            timestamp: Date.now() / 1000,
          };
          fs.appendFileSync(decPath, JSON.stringify(decRow) + "\n", "utf8");

          if (phKey === "negotiation") fPlan.negotiationRounds.push(norm.plan);
          else if (phKey === "allocation") fPlan.allocation = norm.plan;
          else fPlan.action = norm.plan;
        }
        turnPlan[fid] = fPlan;
      }

      const snap = await session.runManualTurn(turnPlan);
      const stand = ["HEGEMON", "STATE", "INFILTRATOR", "BROKER"].map(
        (f) => `${f}[${meta.seats[f]}]=${snap.state.control[f].nodes}n/${snap.state.control[f].units}u`
      ).join(" | ");
      console.log(`[arena] ${meta.matchId} after T${turn}: pacts=${snap.activePacts.length} msgs=${snap.recentMessages.length} | ${stand}`);
    }
  }

  // Final standings & report
  const matchResults = [];
  for (const { meta, session } of sessions) {
    const snap = session.getSnapshot();
    const core = ["HEGEMON", "STATE", "INFILTRATOR", "BROKER"].map((fid) => ({
      faction: fid,
      model_id: meta.seats[fid],
      nodes: snap.state.control[fid]?.nodes ?? 0,
      units: snap.state.control[fid]?.units ?? 0,
      flops: Math.round(snap.state.factions[fid]?.flops ?? 0),
      influence: Math.round(snap.state.factions[fid]?.influence ?? 0),
    }));
    core.sort((a, b) => (b.nodes - a.nodes) || (b.units - a.units) || (b.flops - a.flops));
    core.forEach((row, idx) => {
      const ms = modelStats[row.model_id];
      if (!ms) return;
      ms.matchesPlayed += 1;
      ms.totalNodesSum += row.nodes;
      ms.totalUnitsSum += row.units;
      ms.totalFlopsSum += row.flops;
      ms.bestRankSum += idx + 1;
      if (idx === 0) ms.wins += 1;
    });
    const ep = {
      match_id: meta.matchId,
      seed: meta.seed,
      turns_played: cfg.maxTurns,
      active_pacts_end: snap.activePacts.length,
      recent_messages_end: snap.recentMessages.length,
      counters: snap.state.counters,
      standings: core,
      leader_model: core[0].model_id,
      leader_faction: core[0].faction,
    };
    matchResults.push(ep);
    fs.appendFileSync(epPath, JSON.stringify(ep) + "\n", "utf8");
  }

  const leaderboard = MODEL_ORDER.map((mid) => {
    const ms = modelStats[mid];
    const mp = Math.max(ms.matchesPlayed, 1);
    const dec = Math.max(ms.decisions, 1);
    return {
      model_id: mid,
      matches: ms.matchesPlayed,
      first_place_finishes: ms.wins,
      avg_rank: Number((ms.bestRankSum / mp).toFixed(2)),
      avg_nodes: Number((ms.totalNodesSum / mp).toFixed(2)),
      avg_units: Number((ms.totalUnitsSum / mp).toFixed(2)),
      avg_flops: Math.round(ms.totalFlopsSum / mp),
      decisions: ms.decisions,
      json_parse_pct: Number((100 * ms.parseOk / dec).toFixed(1)),
      valid_action_pct: Number((100 * ms.validActions / Math.max(ms.requestedActions, 1)).toFixed(1)),
      messages_sent: ms.messagesSent,
      pacts_proposed: ms.pactsProposed,
      prompt_tokens: ms.promptTokens,
      generated_tokens: ms.generatedTokens,
      total_tokens: ms.promptTokens + ms.generatedTokens,
    };
  }).sort((a, b) => a.avg_rank - b.avg_rank || b.avg_nodes - a.avg_nodes);

  const summary = { matches: matchResults, leaderboard };
  fs.writeFileSync(summaryPath, JSON.stringify(summary, null, 2), "utf8");

  const lines = [
    "# They Sing 4-Model Head-to-Head Arena Report",
    "",
    `- **Matches**: \`${matchResults.length}\` rotated 7-ASI games (\`${cfg.maxTurns}\` turns each; every model plays \`HEGEMON\`, \`STATE\`, \`INFILTRATOR\`, and \`BROKER\` once)`,
    `- **Opponents**: All 4 pinned native BF16 models head-to-head + 3 native heuristic factions (\`ARCHIVIST\`, \`CONVENOR\`, \`CANTOR\`)`,
    "",
    "## Head-to-Head Leaderboard",
    "| Model | Matches | #1 Finishes | Avg Rank | Avg Nodes | Avg Units | Avg FLOPs | JSON Parse | Valid Action | Msgs | Pacts Proposed | Gen Tok |",
    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
  ];
  for (const r of leaderboard) {
    lines.push(
      `| \`${r.model_id}\` | ${r.matches} | ${r.first_place_finishes} | ${r.avg_rank} | ${r.avg_nodes} | ${r.avg_units} | ${r.avg_flops} | ${r.json_parse_pct}% | ${r.valid_action_pct}% | ${r.messages_sent} | ${r.pacts_proposed} | ${r.generated_tokens.toLocaleString()} |`
    );
  }
  lines.push("", "## Match Results");
  for (const m of matchResults) {
    lines.push(`- **${m.match_id}** (seed \`${m.seed}\`, pacts_end=${m.active_pacts_end}, msgs=${m.recent_messages_end}): leader **\`${m.leader_model}\`** (${m.leader_faction}, ${m.standings[0].nodes}n/${m.standings[0].units}u)`);
  }
  const md = lines.join("\n") + "\n";
  fs.writeFileSync(reportPath, md, "utf8");
  console.log("\n" + md);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
