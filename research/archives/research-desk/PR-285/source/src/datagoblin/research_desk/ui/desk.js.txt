"use strict";
const byId = id => document.getElementById(id);
const format = value => JSON.stringify(value, null, 2);
let current;
let proposal;

async function api(path, payload) {
  const response = await fetch(path, payload === undefined ? {} : {
    method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(payload)
  });
  const answer = await response.json();
  if (!response.ok) throw new Error(answer.error || "Request failed");
  return answer;
}

function write(id, value) { byId(id).textContent = value; }
function item(parent, text) {
  const li = document.createElement("li");
  li.textContent = text;
  byId(parent).append(li);
}
function option(id, value, label) {
  const entry = new Option(label, value);
  byId(id).append(entry);
  return entry;
}
async function refresh() {
  byId("episodes").replaceChildren();
  for (const row of await api("/api/episodes")) {
    option("episodes", row.id, `${row.gym} · ${row.id.slice(0, 8)} · ${row.events.length} actions`);
  }
  const exports = await api("/api/inventory");
  write("inventory", exports.length ? format(exports) : "No verified local exports.");
  if (current) byId("episodes").value = current.id;
}
function render(row) {
  current = row;
  proposal = undefined;
  write("observation", format({state: row.observation, legal: row.legal, remaining: row.remaining}));
  byId("ledger").replaceChildren();
  if (row.parent) item("ledger", `Parent receipt · ${row.parent.slice(0, 12)}`);
  if (row.proposer) item("ledger", `Provider · ${row.proposer.model} · ${row.proposer.source}`);
  for (const event of row.events) {
    item("ledger", `${event.optimal ? "Accepted" : "Suboptimal"} · ${event.certificate} · ${JSON.stringify(event.action)}`);
  }
  write("failures", row.localization ? format(row.localization) : "Replay the episode to inspect observable failures.");
  write("status", `${row.gym} · ${row.split} · ${row.done ? (row.passed ? "verified" : "failed") : "awaiting decision"}`);
  byId("apply").disabled = row.done;
  byId("propose").disabled = row.done;
  byId("export").disabled = row.split !== "train" || row.passed || !row.events.length;
}
function action(id, callback) {
  byId(id).addEventListener("click", async () => {
    byId(id).disabled = true;
    try { await callback(); } catch (error) { write("status", error.message); }
    finally {
      const done = current?.done && ["apply", "propose"].includes(id);
      const exportDenied = id === "export" && (!current || current.split !== "train" || current.passed || !current.events.length);
      byId(id).disabled = Boolean(done || exportDenied);
    }
  });
}
for (const tab of document.querySelectorAll("[data-view]")) {
  tab.addEventListener("click", () => {
    for (const other of document.querySelectorAll("[data-view]")) {
      const active = tab === other;
      other.setAttribute("aria-pressed", String(active));
      byId(other.dataset.view).hidden = !active;
    }
  });
}
byId("draft").value = localStorage.getItem("research-desk-draft") || "";
byId("draft").addEventListener("input", () => localStorage.setItem("research-desk-draft", byId("draft").value));
action("reset", async () => {
  render(await api("/api/reset", {gym: byId("gym").value, index: Number(byId("root").value)}));
  await refresh();
});
action("inspect", async () => render(await api("/api/inspect", {id: byId("episodes").value})));
action("apply", async () => {
  if (!current) throw new Error("Open an episode first.");
  const candidate = JSON.parse(byId("draft").value);
  render(await api("/api/action", {id: current.id, action: candidate,
    proposal: proposal && JSON.stringify(proposal.action) === JSON.stringify(candidate) ? proposal.proposal : undefined}));
  await refresh();
});
action("export", async () => {
  if (!current) throw new Error("Open an episode first.");
  write("inventory", format(await api("/api/export", {id: current.id})));
  write("status", "Native verification passed. Training records were exported locally.");
  await refresh();
});
action("propose", async () => {
  if (!current) throw new Error("Open an episode first.");
  proposal = await api("/api/propose", {id: current.id, provider: byId("provider").value});
  if (!proposal.action) {
    write("status", `Provider attempt recorded · ${proposal.model} · ${proposal.status}`);
    return;
  }
  byId("draft").value = format(proposal.action);
  write("status", `Proposal from ${proposal.model}. Verification is pending.`);
});
action("preview-aid", async () => {
  if (!current) throw new Error("Open a training episode first.");
  write("interventions", format(await api("/api/intervention", {id: current.id, arm: byId("arm").value})));
});
action("experiment", async () => write("interventions", format(await api("/api/synthetic", {}))));
api("/api/registry").then(async data => {
  for (const [level, title] of Object.entries(data.levels)) item("levels", `${level} · ${title}`);
  for (const [key, gym] of Object.entries(data.gyms)) {
    const status = gym.configured ? gym.difficulty : "unavailable";
    option("gym", key, `${gym.level} · ${key} · ${status}`).disabled = !gym.configured || key === "rlt-evidence-shift";
    if (gym.prerequisites.length) item("dependencies", `${gym.prerequisites.join(", ")} → ${key} · ${gym.difficulty}`);
  }
  for (const row of data.history) {
    const line = document.createElement("p");
    const a = document.createElement("a");
    a.href = row.url;
    a.target = "_blank";
    a.rel = "noopener";
    a.textContent = row.label;
    line.append(a, document.createTextNode(` · ${row.result} (${row.status})`));
    byId("history").append(line);
  }
  for (const entry of byId("provider").options) {
    if (entry.value !== "manual") entry.disabled = !data.providers[entry.value];
  }
  await refresh();
}).catch(error => write("status", error.message));
