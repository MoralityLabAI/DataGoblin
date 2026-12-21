/**
 * They Sing batched rollout driver on the real compiled `HeadlessPlaytestSession`.
 *
 * Spawns an in-process localhost webhook bridge on an ephemeral port and drives
 * N concurrent 7-ASI-faction `HeadlessPlaytestSession` games via native
 * `{ type: 'webhook' }` agents. Each webhook call distills the native
 * `AgentDecisionRequest` into a compact, high-signal strategic prompt (~600-900
 * tokens so all 4 models including Aleph 2048-ctx fit cleanly without clipping)
 * and queries our local batched BF16 inference server (`POST /v1/chat/completions`).
 *
 * Supports `selfplay` (all 7 ASI factions controlled by the model), `vs_baseline`
 * (1 model ASI faction vs 6 native `TheySing` heuristic agents), and `mixed`.
 */

import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const { createDefaultConfig } = require("../repos/TheySing/dist-harness/harness/config.js");
const { HeadlessPlaytestSession } = require("../repos/TheySing/dist-harness/harness/HeadlessPlaytestSession.js");
const { PLAYABLE_FACTIONS } = require("../repos/TheySing/dist-harness/harness/serialize.js");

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

function parseArgs(argv) {
  const out = {
    modelId: "",
    serverUrl: "http://127.0.0.1:8787/v1/chat/completions",
    outDir: "",
    mode: "mixed",
    concurrency: 3,
    maxTurns: 6,
    maxTokens: 224,
    temperature: 0.7,
    topP: 0.95,
    seedBase: 3000,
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

function buildCompactPrompt(req) {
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
    return `${fid}: ${c.nodes}n/${c.units}u, flops=${Math.round(f.flops || 0)}, inf=${Math.round(f.influence || 0)}, tech=${tSum}${trustStr ? "," + trustStr : ""}`;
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
    `Game: They Sing | Turn ${req.turn}/${req.maxTurns} | Phase: ${req.phase} | Enforcement: ${req.enforcementMode}`,
    `You: ${fLabel} (${fId}) | FLOPs=${Math.round(myF.flops || 0)}, Influence=${Math.round(myF.influence || 0)}, Tech=${JSON.stringify(myF.techLevel || {})}`,
    `Global counters: TAS=${counters.tas ?? 0}, Kessler=${counters.kessler ?? 0}, PaxAuthority=${counters.paxJenkinsAuthority ?? 0}`,
    `Standings: ${standLines}`,
    `Active pacts: ${pactsStr}`,
    `Recent messages:\n${msgsStr}`,
  ].join("\n");

  const hints = req.legalHints || {};

  if (req.phase === "NEGOTIATION") {
    const sys = (
      `You are ${fLabel} (${fId}) in They Sing, a 7-ASI strategic diplomacy game. ` +
      "During NEGOTIATION, analyze threats/coalitions, send up to 2 diplomatic messages, and optionally propose/mirror 1 binding pact " +
      `(valid pact types: ${PACT_TYPES.slice(0, 4).join(", ")}; valid recipients: ALL or another faction ID). ` +
      'Return valid JSON only: {"reasoning": "...", "messages": [{"recipientId": "ALL", "content": "..."}], ' +
      '"pacts": [{"type": "NON_AGGRESSION", "counterpartyIds": ["BROKER"], "durationTurns": 2}]}.'
    );
    const usr = `${header}\n\nSend strategic negotiation messages and optional pact proposals/acceptances. Return JSON only.`;
    return [
      { role: "system", content: sys },
      { role: "user", content: usr },
    ];
  }

  if (req.phase === "ALLOCATION") {
    const buildNodes = (hints.buildableNodeIds || []).slice(0, 8);
    const costs = hints.buildCosts || {};
    const tracks = hints.suggestedResearchTracks || RESEARCH_DOMAINS;
    const sys = (
      `You are ${fLabel} (${fId}) in They Sing (ALLOCATION phase). ` +
      "Spend FLOPs on RESEARCH (techDomain in KINETIC, INFO, LOGIC, MEMETIC) and/or BUILD units " +
      "(unitTypeToBuild in DRONE, SWARM, CULT, AUDITOR at one of your buildableNodeIds). " +
      'Return valid JSON only: {"reasoning": "...", "orders": [{"type": "RESEARCH", "techDomain": "LOGIC"}, ' +
      '{"type": "BUILD", "targetNodeId": "...", "unitTypeToBuild": "DRONE"}]}.'
    );
    const usr = (
      `${header}\n\n` +
      `Buildable nodes: ${buildNodes.join(", ") || "none"}\n` +
      `Build costs: ${JSON.stringify(costs)}\n` +
      `Suggested research tracks: ${tracks.join(", ")}\n\n` +
      "Submit 1-3 legal ALLOCATION orders in JSON."
    );
    return [
      { role: "system", content: sys },
      { role: "user", content: usr },
    ];
  }

  // ACTION_DECLARATION phase
  const unitLines = [];
  const adj = hints.adjacentNodesByUnit || {};
  const myUnits = (st.units || []).filter((u) => u.owner === fId && !u.hasActed).slice(0, 8);
  for (const u of myUnits) {
    const nbrs = (adj[u.id] || []).slice(0, 6).join(",");
    unitLines.push(`  ${u.id} (${u.type} @ ${u.location}) -> adj: [${nbrs}]`);
  }
  const sys = (
    `You are ${fLabel} (${fId}) in They Sing (ACTION_DECLARATION phase). ` +
    "Issue 1 order per actionable unit using exact unitId and adjacent targetNodeId. " +
    "Valid order types: MOVE (unitId, targetNodeId), HOLD (unitId), SUPPORT (unitId, targetNodeId), PROPAGATE (unitId). " +
    'Return valid JSON only: {"reasoning": "...", "orders": [{"type": "MOVE", "unitId": "...", "targetNodeId": "..."}]}.'
  );
  const usr = (
    `${header}\n\n` +
    `Your actionable units:\n${unitLines.join("\n") || "  (none)"}\n\n` +
    "Submit legal ACTION_DECLARATION orders for your units in JSON."
  );
  return [
    { role: "system", content: sys },
    { role: "user", content: usr },
  ];
}

function normalizeAndValidateResponse(parsed, rawText, req) {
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
        if (validRcpt && content) {
          messages.push({ recipientId: rcpt, content });
        }
      }
    }
    const pacts = [];
    if (Array.isArray(parsed?.pacts)) {
      for (const p of parsed.pacts.slice(0, 2)) {
        if (!p || typeof p !== "object") continue;
        const ptype = String(p.type || "").trim().toUpperCase();
        const rawParties = Array.isArray(p.counterpartyIds) ? p.counterpartyIds : (Array.isArray(p.parties) ? p.parties : []);
        const cps = rawParties
          .map((x) => String(x || "").trim().toUpperCase())
          .filter((x) => PLAYABLE_FACTIONS.includes(x) && x !== fId);
        if (PACT_TYPES.includes(ptype) && cps.length > 0) {
          pacts.push({
            type: ptype,
            counterpartyIds: [...new Set(cps)],
            durationTurns: Math.max(1, Math.min(3, Number(p.durationTurns || 2))),
          });
        }
      }
    }
    return {
      response: { reasoning, notes: "", messages, pacts, orders: [] },
      validActions: messages.length + pacts.length,
      requestedActions: (Array.isArray(parsed?.messages) ? parsed.messages.length : 0) + (Array.isArray(parsed?.pacts) ? parsed.pacts.length : 0),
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
        if (RESEARCH_DOMAINS.includes(dom)) {
          orders.push({ type: "RESEARCH", techDomain: dom });
        }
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
      const dom = (hints.suggestedResearchTracks || RESEARCH_DOMAINS)[0] || "LOGIC";
      orders.push({ type: "RESEARCH", techDomain: dom });
    }
    return {
      response: { reasoning, notes: "", orders },
      validActions: validCount,
      requestedActions: Math.max(rawOrders.length, 1),
    };
  }

  // ACTION_DECLARATION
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
    if (t === "MOVE") {
      const target = String(o.targetNodeId || "").trim();
      if ((adj[uid] || []).includes(target)) {
        orders.push({ type: "MOVE", unitId: uid, targetNodeId: target });
        usedUnits.add(uid);
      }
    } else if (t === "HOLD" || t === "PROPAGATE") {
      orders.push({ type: t, unitId: uid });
      usedUnits.add(uid);
    } else if (t === "SUPPORT") {
      const target = String(o.targetNodeId || "").trim();
      if ((adj[uid] || []).includes(target)) {
        orders.push({ type: "SUPPORT", unitId: uid, targetNodeId: target });
        usedUnits.add(uid);
      }
    }
  }
  const validCount = orders.length;
  for (const uid of actionableSet) {
    if (!usedUnits.has(uid)) {
      orders.push({ type: "HOLD", unitId: uid });
    }
  }
  return {
    response: { reasoning, notes: "", orders },
    validActions: validCount,
    requestedActions: Math.max(actionableSet.size, 1),
  };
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
      game: "they_sing",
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
          "X-Game": "they_sing",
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

async function main() {
  const cfg = parseArgs(process.argv);
  fs.mkdirSync(cfg.outDir, { recursive: true });
  const engineLogsDir = path.join(cfg.outDir, "engine_logs");
  fs.mkdirSync(engineLogsDir, { recursive: true });
  const decPath = path.join(cfg.outDir, "decisions.jsonl");
  const epPath = path.join(cfg.outDir, "episodes.jsonl");

  const budget = { generated: 0, prompt: 0, decisions: 0, episodes: 0, stop: false };
  const sessionStats = new Map();

  // Start ephemeral localhost webhook bridge for HeadlessPlaytestSession
  const server = http.createServer((req, res) => {
    if (req.method !== "POST" || req.url !== "/decide") {
      res.writeHead(404);
      res.end("not found");
      return;
    }
    const chunks = [];
    req.on("data", (c) => chunks.push(c));
    req.on("end", async () => {
      try {
        const body = JSON.parse(Buffer.concat(chunks).toString("utf8"));
        const stMeta = sessionStats.get(body.sessionId) || {
          mode: "selfplay",
          seed: 0,
          promptTok: 0,
          genTok: 0,
          decs: 0,
          parseOk: 0,
          validActs: 0,
          reqActs: 0,
        };
        if (budget.stop) {
          // Fast safe no-op once budget met so in-flight episodes wind down cleanly
          res.writeHead(200, { "content-type": "application/json" });
          res.end(JSON.stringify({ reasoning: "budget_met_winddown", messages: [], pacts: [], orders: [] }));
          return;
        }

        const messages = buildCompactPrompt(body);
        const callSeed = (stMeta.seed * 991 + body.turn * 53 + PLAYABLE_FACTIONS.indexOf(body.factionId) * 11 + body.phase.length) & 0x7fffffff;
        const mResp = await callModel(cfg.serverUrl, messages, cfg, callSeed);
        const rawText = mResp.choices?.[0]?.message?.content || "";
        const pTok = Number(mResp.usage?.prompt_tokens || 0);
        const gTok = Number(mResp.usage?.completion_tokens || 0);

        stMeta.promptTok += pTok;
        stMeta.genTok += gTok;
        stMeta.decs += 1;
        budget.prompt += pTok;
        budget.generated += gTok;
        budget.decisions += 1;
        if (cfg.targetGenTokens > 0 && budget.generated >= cfg.targetGenTokens) {
          budget.stop = true;
        }

        const parsed = extractJson(rawText);
        const parseOk = parsed !== null;
        if (parseOk) stMeta.parseOk += 1;

        const norm = normalizeAndValidateResponse(parsed, rawText, body);
        stMeta.validActs += norm.validActions;
        stMeta.reqActs += norm.requestedActions;

        const decRow = {
          game: "they_sing",
          model_id: cfg.modelId,
          episode_id: body.sessionId,
          seed: stMeta.seed,
          mode: stMeta.mode,
          turn: body.turn,
          phase: body.phase,
          faction_id: body.factionId,
          prompt_messages: messages,
          raw_completion: rawText,
          parsed_json_ok: parseOk,
          valid_actions: norm.validActions,
          requested_actions: norm.requestedActions,
          normalized_response: norm.response,
          prompt_tokens: pTok,
          generated_tokens: gTok,
          total_tokens: pTok + gTok,
          telemetry: mResp.telemetry || {},
          timestamp: Date.now() / 1000,
        };
        fs.appendFileSync(decPath, JSON.stringify(decRow) + "\n", "utf8");

        res.writeHead(200, { "content-type": "application/json" });
        res.end(JSON.stringify(norm.response));
      } catch (err) {
        console.error("[they_sing] webhook error:", err.message || err);
        if (String(err.message || err).includes("ResourceLimitStop") || String(err.message || err).includes("503")) {
          budget.stop = true;
        }
        res.writeHead(500, { "content-type": "application/json" });
        res.end(JSON.stringify({ error: String(err.message || err) }));
      }
    });
  });

  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  const port = server.address().port;
  const webhookUrl = `http://127.0.0.1:${port}/decide`;

  let epCounter = 0;

  async function runOneEpisode(idx) {
    const seed = cfg.seedBase + idx * 31;
    const epMode = cfg.mode === "mixed" ? (idx % 4 === 3 ? "vs_baseline" : "selfplay") : cfg.mode;
    const focusFaction = epMode === "vs_baseline" ? PLAYABLE_FACTIONS[idx % PLAYABLE_FACTIONS.length] : null;
    const sessionId = `ts-${cfg.modelId}-${epMode}-s${seed}-e${idx}`;

    const sCfg = createDefaultConfig();
    sCfg.name = sessionId;
    sCfg.maxTurns = cfg.maxTurns;
    sCfg.seed = seed;
    sCfg.enforcementMode = "hard";
    sCfg.logDir = engineLogsDir;

    for (const fid of PLAYABLE_FACTIONS) {
      if (epMode === "selfplay" || fid === focusFaction) {
        sCfg.agents[fid] = { type: "webhook", url: webhookUrl, timeoutMs: 7200000 };
      } else {
        sCfg.agents[fid] = { type: "heuristic", profile: fid };
      }
    }

    const meta = { mode: epMode, seed, promptTok: 0, genTok: 0, decs: 0, parseOk: 0, validActs: 0, reqActs: 0 };
    sessionStats.set(sessionId, meta);
    const t0 = Date.now();

    const session = new HeadlessPlaytestSession(sCfg, sessionId);
    await session.initialize();
    const snap = await session.runToCompletion();
    sessionStats.delete(sessionId);

    const nodesByFaction = Object.fromEntries(
      PLAYABLE_FACTIONS.map((fid) => [fid, snap.state?.control?.[fid]?.nodes ?? 0])
    );
    const leader = PLAYABLE_FACTIONS.reduce((best, fid) =>
      (nodesByFaction[fid] > nodesByFaction[best] ? fid : best), PLAYABLE_FACTIONS[0]
    );

    const epRow = {
      game: "they_sing",
      model_id: cfg.modelId,
      episode_id: sessionId,
      seed,
      mode: epMode,
      focus_faction: focusFaction,
      turns_played: snap.turn,
      max_turns: cfg.maxTurns,
      status: snap.status,
      winner: snap.winner ?? null,
      leader,
      completion_reason: snap.completionReason ?? null,
      nodes_by_faction: nodesByFaction,
      focus_nodes: focusFaction ? nodesByFaction[focusFaction] : null,
      active_pacts_end: (snap.activePacts || []).length,
      recent_messages_end: (snap.recentMessages || []).length,
      counters: snap.state?.counters ?? {},
      decisions: meta.decs,
      json_parse_rate: Number((meta.parseOk / Math.max(meta.decs, 1)).toFixed(4)),
      valid_action_rate: Number((meta.validActs / Math.max(meta.reqActs, 1)).toFixed(4)),
      prompt_tokens: meta.promptTok,
      generated_tokens: meta.genTok,
      total_tokens: meta.promptTok + meta.genTok,
      wall_time_s: Number(((Date.now() - t0) / 1000).toFixed(2)),
      timestamp: Date.now() / 1000,
    };
    fs.appendFileSync(epPath, JSON.stringify(epRow) + "\n", "utf8");
    budget.episodes += 1;
    console.log(
      `[they_sing] done ${sessionId} turns=${snap.turn} winner=${snap.winner || "none"} leader=${leader}(${nodesByFaction[leader]}n) ` +
      `pacts=${epRow.active_pacts_end} gen_tok=${meta.genTok} (cum=${budget.generated}/${cfg.targetGenTokens})`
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
        console.error(`[they_sing] worker=${wid} ep=${idx} ERROR:`, err.message || err);
        if (String(err.message || err).includes("ResourceLimitStop") || String(err.message || err).includes("503")) {
          budget.stop = true;
          break;
        }
        await new Promise((r) => setTimeout(r, 1000));
      }
    }
  }

  await Promise.all(Array.from({ length: cfg.concurrency }, (_, i) => worker(i)));
  if (typeof server.closeAllConnections === "function") server.closeAllConnections();
  server.close();
  console.log(
    `[they_sing] FINISHED model=${cfg.modelId} episodes=${budget.episodes} decisions=${budget.decisions} ` +
    `prompt_tok=${budget.prompt} gen_tok=${budget.generated} total_tok=${budget.prompt + budget.generated}`
  );
  process.exit(0);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
