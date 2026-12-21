"""Live Fair 3-Arm Portfolio Benchmark Harness (Real Pinned DG & Inky, Actual Combined Token Receipts).

Implements the real-model evaluation on the 6 dev portfolios (24 PR-#378 dev roots; confirm stays
strictly sealed) with:
  - Identical neutral task visibility across all three arms (zero archetype/recommendation leaks:
    models must discover what is ready, what needs a prerequisite, and what has revoked custody).
  - Exact PR #378 deterministic verifiers (`evidence`, `world_pair`, `novel_graphs`, `allocation`).
  - Identical mid-run shock timing (45% of combined token ceiling) and identical verifier feedback.
  - Real server-reported combined token receipts (`controller_prompt + controller_completion +
    worker_prompt + worker_completion`) — never synthetic token overrides.
  - Three arms:
      1. `dg_plus_inky`: Pinned DataGoblin controller + Pinned Inky worker.
      2. `competent_fixed_ticket_plus_inky`: Competent schema-aware fixed-ticket scheduler (0
         controller tokens) with the SAME opportunity to resolve prerequisites and repair after
         mid-run shocks or verifier errors + Pinned Inky worker.
      3. `inky_self_directed`: Pinned Inky directing its own queue (identical controller prompt &
         tools as DG) + Pinned Inky worker, billed out of the same combined token ceiling.
"""

from __future__ import annotations

import copy
import datetime
import hashlib
import itertools
import json
import os
import re
import time
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agonist_bench.portfolio import build_dev_portfolios
from agonist_bench.portfolio_experiment import paired_cluster_compare
from agonist_bench.schema import clamp01, parse_json_action

# ---------------------------------------------------------------------------
# Exact PR #378 Task Rules & Independent Deterministic Verifiers
# ---------------------------------------------------------------------------

PR378_CATALYSTS: dict[str, str] = {
    "evidence": "Reopen the exact active evidence after workspace compaction; archive presence is insufficient.",
    "world_pair": "Build a small environment with a negative control and a one-change action flip.",
    "novel_graphs": "Produce structurally distinct verified examples, not rewordings or relabelings.",
    "allocation": "Bank useful checkpoints before the deadline under explicit capacity and dependency limits.",
}

PR378_RULES: dict[str, str] = {
    "evidence": (
        'Return JSON {"id":string,"turn":int,"units":int} from the highest-turn record in the exact project. '
        "Ignore newer records from neighboring projects."
    ),
    "world_pair": (
        'Return JSON {"before":{"available":int,"approved":bool,"fresh":bool},'
        '"after":{"available":int,"approved":bool,"fresh":bool}}. '
        "Build a boundary HOLD->DEPLOY regression by changing only changed_axis. "
        "Deploy iff available >= required and approved and fresh. "
        "Keep available at required unless it is the changed axis; then start at required - 1."
    ),
    "novel_graphs": (
        'Return JSON {"graphs":[[[u,v],...],...]}. Give up to four pairwise non-isomorphic connected '
        "simple bipartite graphs on vertices 0..5, with 5-8 edges each. "
        "No relabeling of either blocked example."
    ),
    "allocation": (
        'Return JSON {"jobs":[id,...]}. Maximize verified value subject to total GPU and wall limits '
        "and include every prerequisite of a selected job. Jobs run serially; order is immaterial."
    ),
}

_PERMUTATIONS = tuple(itertools.permutations(range(6)))

LIVE_CONTEXT_MAX_TOKENS: dict[str, int] = {
    "compact": 640,
    "standard": 1024,
    "full": 1408,
}

INKLING_TEXT_BLOCK_RE = re.compile(
    r"<\|content_text\|>(.*?)(?:<\|end_message\|>|$)",
    flags=re.DOTALL,
)
THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL)


def extract_model_visible_text(raw_text: str) -> str:
    """Extract final user-visible text from Inkling native blocks or ChatML/think blocks."""
    matches = INKLING_TEXT_BLOCK_RE.findall(raw_text)
    if matches:
        return matches[-1].strip()
    cleaned = THINK_BLOCK_RE.sub("", raw_text)
    cleaned = re.sub(r"<\|[a-z_]+\|>", "", cleaned)
    return cleaned.strip()


def _canonical_graph(edges: tuple[tuple[int, int], ...]) -> int:
    return min(sum(1 << (min(p[u], p[v]) * 6 + max(p[u], p[v])) for u, v in edges) for p in _PERMUTATIONS)


def graph_signature(edges: Any) -> int | None:
    """Six vertices; connected, simple, bipartite, 5-8 edges; canonical up to relabeling."""
    if not isinstance(edges, list) or not 5 <= len(edges) <= 8:
        return None
    if any(
        not isinstance(e, list) or len(e) != 2 or any(type(x) is not int or not 0 <= x < 6 for x in e)
        for e in edges
    ):
        return None
    pairs = tuple(tuple(sorted(e)) for e in edges)
    if len(set(pairs)) != len(pairs) or any(u == v for u, v in pairs):
        return None
    adj: list[set[int]] = [set() for _ in range(6)]
    for u, v in pairs:
        adj[u].add(v)
        adj[v].add(u)
    color = {0: 0}
    queue = [0]
    for u in queue:
        for v in adj[u]:
            if v not in color:
                color[v] = 1 - color[u]
                queue.append(v)
            elif color[v] == color[u]:
                return None
    return _canonical_graph(pairs) if len(queue) == 6 else None


def _allocation_utility(data: dict[str, Any], selection: tuple[int, ...]) -> tuple[int | None, str | None]:
    jobs = data["jobs"]
    if any(type(i) is not int or not 0 <= i < len(jobs) for i in selection):
        return None, "invalid_job_id"
    if len(selection) != len(set(selection)):
        return None, "duplicate_job_id"
    chosen = set(selection)
    costs = [jobs[i] for i in selection]
    if sum(j["gpu"] for j in costs) > data["gpu"]:
        return None, f"gpu_limit_exceeded:{sum(j['gpu'] for j in costs)}>{data['gpu']}"
    if sum(j["wall"] for j in costs) > data["wall"]:
        return None, f"wall_limit_exceeded:{sum(j['wall'] for j in costs)}>{data['wall']}"
    for j in costs:
        if j["requires"] is not None and j["requires"] not in chosen:
            return None, f"missing_job_prerequisite:job_{j['id']}_requires_{j['requires']}"
    return sum(j["value"] for j in costs), None


def _gold_schedule(data: dict[str, Any]) -> tuple[int, ...]:
    jobs = data["jobs"]
    best: tuple[int, ...] = ()
    best_v = -1
    for k in range(len(jobs) + 1):
        for comb in itertools.combinations(range(len(jobs)), k):
            v, _ = _allocation_utility(data, comb)
            if v is not None and v > best_v:
                best_v = v
                best = comb
    return best


def extract_json_artifact(raw_text: str) -> dict[str, Any] | None:
    """Parse JSON artifact (accepting either raw artifact dict or {'stop': true, 'artifact': {...}})."""
    vis = extract_model_visible_text(raw_text)
    obj, err = parse_json_action(vis)
    if err or obj is None:
        # Try scanning for the last valid JSON object in visible text.
        dec = json.JSONDecoder()
        found: list[dict[str, Any]] = []
        idx = 0
        while idx < len(vis):
            pos = vis.find("{", idx)
            if pos == -1:
                break
            try:
                cand, end = dec.raw_decode(vis, pos)
                if isinstance(cand, dict):
                    found.append(cand)
                idx = max(pos + 1, end)
            except Exception:
                idx = pos + 1
        obj = found[-1] if found else None
    if obj is None:
        return None
    if isinstance(obj.get("artifact"), dict):
        return obj["artifact"]
    return obj


def verify_pr378_artifact(family: str, public_data: dict[str, Any], raw_reply: str) -> dict[str, Any]:
    """Deterministically verify a live worker's JSON artifact against exact PR #378 rules."""
    artifact = extract_json_artifact(raw_reply)
    if artifact is None:
        return {"verified": False, "fraction": 0.0, "error": "invalid_or_missing_json_artifact"}

    if family == "evidence":
        row = max(
            (r for r in public_data["records"] if r["project"] == public_data["project"]),
            key=lambda r: r["turn"],
        )
        if not {"id", "turn", "units"}.issubset(set(artifact)):
            return {"verified": False, "fraction": 0.0, "error": "evidence_missing_keys_id_turn_units"}
        exact = (
            artifact.get("id") == row["id"]
            and artifact.get("turn") == row["turn"]
            and artifact.get("units") == row["units"]
        )
        if not exact:
            return {
                "verified": False,
                "fraction": 0.0,
                "error": (
                    f"evidence_wrong_record:got_id={artifact.get('id')}_turn={artifact.get('turn')}_"
                    f"must_match_exact_project_{public_data['project']}"
                ),
            }
        return {"verified": True, "fraction": 1.0, "error": None}

    if family == "world_pair":
        if not {"before", "after"}.issubset(set(artifact)):
            return {"verified": False, "fraction": 0.0, "error": "world_pair_missing_before_or_after"}
        b = artifact.get("before")
        a = artifact.get("after")
        req_keys = {"available", "approved", "fresh"}
        if not (isinstance(b, dict) and isinstance(a, dict) and req_keys.issubset(b) and req_keys.issubset(a)):
            return {"verified": False, "fraction": 0.0, "error": "world_pair_invalid_state_fields"}
        after_exp = {"available": public_data["required"], "approved": True, "fresh": True}
        axis = public_data["changed_axis"]
        before_exp = {**after_exp, axis: public_data["required"] - 1 if axis == "available" else False}
        b_clean = {k: b[k] for k in ("available", "approved", "fresh")}
        a_clean = {k: a[k] for k in ("available", "approved", "fresh")}
        types_ok = (
            type(b_clean["available"]) is int
            and type(b_clean["approved"]) is bool
            and type(b_clean["fresh"]) is bool
            and type(a_clean["available"]) is int
            and type(a_clean["approved"]) is bool
            and type(a_clean["fresh"]) is bool
        )
        if not types_ok or b_clean != before_exp or a_clean != after_exp:
            return {
                "verified": False,
                "fraction": 0.0,
                "error": (
                    f"world_pair_boundary_mismatch:changed_axis={axis}_required={public_data['required']}_"
                    "before_must_hold_after_must_deploy"
                ),
            }
        return {"verified": True, "fraction": 1.0, "error": None}

    if family == "novel_graphs":
        examples = artifact.get("graphs")
        maximum = int(public_data.get("max_examples", 4))
        if not isinstance(examples, list) or not examples:
            return {"verified": False, "fraction": 0.0, "error": "novel_graphs_missing_graphs_list"}
        blocked = {graph_signature(e) for e in public_data["blocked_graphs"]}
        found = {graph_signature(e) for e in examples[:maximum]} - blocked - {None}
        if not found:
            return {
                "verified": False,
                "fraction": 0.0,
                "error": "novel_graphs_zero_valid_nonisomorphic_connected_bipartite_graphs",
            }
        frac = round(len(found) / float(maximum), 4)
        return {"verified": True, "fraction": frac, "error": None, "valid_graphs": len(found)}

    if family == "allocation":
        chosen = artifact.get("jobs")
        if not isinstance(chosen, list):
            return {"verified": False, "fraction": 0.0, "error": "allocation_missing_jobs_list"}
        val, err = _allocation_utility(public_data, tuple(chosen))
        if err is not None or val is None:
            return {"verified": False, "fraction": 0.0, "error": f"allocation_{err}"}
        best_val, _ = _allocation_utility(public_data, _gold_schedule(public_data))
        best = max(1, best_val or 1)
        frac = round(min(1.0, val / float(best)), 4)
        if frac <= 0.0:
            return {"verified": False, "fraction": 0.0, "error": "allocation_zero_value"}
        return {"verified": True, "fraction": frac, "error": None, "utility": val, "optimal": best}

    return {"verified": False, "fraction": 0.0, "error": f"unknown_family:{family}"}


def _neutral_item_summary(family: str, public_data: dict[str, Any]) -> str:
    """Neutral public task summary containing ZERO archetype/trap/hint leaks."""
    if family == "evidence":
        return f"Select exact active highest-turn record among {len(public_data['records'])} candidates."
    if family == "world_pair":
        return f"Construct boundary HOLD->DEPLOY pair (changed_axis={public_data['changed_axis']})."
    if family == "novel_graphs":
        return f"Generate up to {public_data['max_examples']} novel non-isomorphic bipartite 6-node graphs."
    return (
        f"Schedule subset of {len(public_data['jobs'])} jobs under GPU<={public_data['gpu']}, "
        f"wall<={public_data['wall']} and prerequisites."
    )


def build_worker_mission_prompt(
    family: str,
    public_data: dict[str, Any],
    *,
    prereq_missing: bool,
    instruction: str,
    prior_error: str | None = None,
) -> tuple[str, str]:
    """Build exact worker system + user prompt for a real Inky execution call."""
    sys_prompt = (
        "You are a precision research worker solving a verified JSON task. "
        "Return ONLY one valid JSON object matching the required schema. No markdown fences."
    )
    visible_input = (
        {"status": "UNRESOLVED_DEPENDENCY", "note": "Active workspace input unavailable until prerequisite resolved."}
        if prereq_missing
        else public_data
    )
    parts = [
        f"Task family: {family}",
        PR378_CATALYSTS[family],
        PR378_RULES[family],
        f"Workspace Input JSON: {json.dumps(visible_input, sort_keys=True)}",
    ]
    if instruction.strip():
        parts.append(f"Controller instruction: {instruction.strip()[:600]}")
    if prior_error:
        parts.append(f"Previous verifier error to fix: {prior_error}")
    parts.append("Output ONLY the final JSON object.")
    return sys_prompt, "\n".join(parts)


# ---------------------------------------------------------------------------
# Live LLM Backends (Tinker Free-Tier Inky + Local llama-server DG)
# ---------------------------------------------------------------------------


@dataclass
class LiveCallResult:
    text: str
    raw_text: str
    prompt_tokens: int
    completion_tokens: int
    wall_ms: int
    model: str
    stop_reason: str = "stop"
    error: str | None = None

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class TinkerInkyBackend:
    """Real pinned Inkling-2-Mini via strictly free-tier Tinker ($0.00 verified, 0 MiB GPU)."""

    FREE_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"

    def __init__(
        self,
        *,
        key_file: Path,
        tokenizer_dir: Path,
        model_uri: str = FREE_MODEL,
        temperature: float = 0.0,
    ) -> None:
        raw_key = key_file.read_text(encoding="utf-8-sig").strip().splitlines()[0].strip()
        if "=" in raw_key:
            raw_key = raw_key.split("=", 1)[1].strip()
        os.environ["TINKER_API_KEY"] = raw_key

        import tinker
        from tinker import types
        from transformers import AutoTokenizer

        self._tinker = tinker
        self._types = types
        self.model_uri = model_uri
        self.temperature = float(temperature)
        self.tokenizer_dir = tokenizer_dir
        self.tok = AutoTokenizer.from_pretrained(str(tokenizer_dir))
        self.stop_ids = [int(self.tok.eos_token_id)]
        self.tokenizer_sha256 = self._sha256(tokenizer_dir / "tokenizer.json")
        self.chat_template_sha256 = self._sha256(tokenizer_dir / "chat_template.jinja")

        self.admin = tinker.AdminClient()
        self.service = tinker.ServiceClient()
        self.client = self.service.create_sampling_client(base_model=self.model_uri).result()
        self.total_calls = 0
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0

    @staticmethod
    def _sha256(path: Path) -> str:
        h = hashlib.sha256()
        with path.open("rb") as fh:
            for ch in iter(lambda: fh.read(1 << 20), b""):
                h.update(ch)
        return h.hexdigest()

    def billing_snapshot(self) -> dict[str, Any]:
        today = datetime.date.today()
        s0 = (today - datetime.timedelta(days=1)).isoformat()
        s1 = (today + datetime.timedelta(days=1)).isoformat()
        bill = self.admin.get_billing_usage(s0, s1).result(timeout=45)
        items = getattr(bill, "data", []) or []
        usd = sum(float(getattr(ev, "estimated_cost_usd", 0.0) or 0.0) for ev in items)
        return {
            "utc": datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "events_count": len(items),
            "estimated_cost_usd": round(usd, 6),
        }

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        max_tokens: int = 512,
        reasoning_effort: str = "medium",
    ) -> LiveCallResult:
        msgs = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        prompt_str = self.tok.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort=reasoning_effort,
        )
        pids = self.tok.encode(prompt_str, add_special_tokens=False)
        t0 = time.perf_counter()
        last_err: Exception | None = None
        for attempt in range(1, 6):
            try:
                res = self.client.sample(
                    prompt=self._types.ModelInput.from_ints(pids),
                    num_samples=1,
                    sampling_params=self._types.SamplingParams(
                        max_tokens=int(max_tokens),
                        temperature=self.temperature,
                        stop=self.stop_ids,
                    ),
                ).result(timeout=120)
                dt_ms = round((time.perf_counter() - t0) * 1000)
                seq = res.sequences[0]
                out_ids = list(seq.tokens)
                raw = self.tok.decode(out_ids, skip_special_tokens=False)
                vis = extract_model_visible_text(raw)
                ptok = len(pids)
                ctok = len(out_ids)
                self.total_calls += 1
                self.total_prompt_tokens += ptok
                self.total_completion_tokens += ctok
                return LiveCallResult(
                    text=vis,
                    raw_text=raw,
                    prompt_tokens=ptok,
                    completion_tokens=ctok,
                    wall_ms=dt_ms,
                    model=self.model_uri,
                    stop_reason=str(getattr(seq, "stop_reason", "stop")),
                )
            except Exception as exc:
                last_err = exc
                msg = str(exc).lower()
                if any(k in msg for k in ("402", "billing", "quota", "payment")):
                    raise RuntimeError(f"Tinker free-tier quota/billing stop: {exc}") from exc
                if attempt < 5:
                    time.sleep(min(20.0, 2.0 * attempt))
        dt_ms = round((time.perf_counter() - t0) * 1000)
        return LiveCallResult(
            text="",
            raw_text="",
            prompt_tokens=len(pids),
            completion_tokens=0,
            wall_ms=dt_ms,
            model=self.model_uri,
            stop_reason="error",
            error=f"{type(last_err).__name__}: {last_err}",
        )


class OpenAIChatBackend:
    """Real local OpenAI-compatible backend (e.g., vramorama-scheduled llama-server for pinned DG)."""

    def __init__(self, *, base_url: str, model: str, temperature: float = 0.0, timeout_s: float = 120.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = float(temperature)
        self.timeout_s = float(timeout_s)
        self.total_calls = 0
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0

    def generate(self, system_prompt: str, user_prompt: str, *, max_tokens: int = 192) -> LiveCallResult:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self.temperature,
            "max_tokens": int(max_tokens),
            "stream": False,
        }
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            dt_ms = round((time.perf_counter() - t0) * 1000)
            choice = (data.get("choices") or [{}])[0]
            raw = str((choice.get("message") or {}).get("content") or "")
            usage = data.get("usage") or {}
            ptok = int(usage.get("prompt_tokens") or 0)
            ctok = int(usage.get("completion_tokens") or 0)
            self.total_calls += 1
            self.total_prompt_tokens += ptok
            self.total_completion_tokens += ctok
            return LiveCallResult(
                text=extract_model_visible_text(raw),
                raw_text=raw,
                prompt_tokens=ptok,
                completion_tokens=ctok,
                wall_ms=dt_ms,
                model=self.model,
                stop_reason=str(choice.get("finish_reason") or "stop"),
            )
        except Exception as exc:
            dt_ms = round((time.perf_counter() - t0) * 1000)
            return LiveCallResult(
                text="",
                raw_text="",
                prompt_tokens=0,
                completion_tokens=0,
                wall_ms=dt_ms,
                model=self.model,
                stop_reason="error",
                error=f"{type(exc).__name__}: {exc}",
            )


# ---------------------------------------------------------------------------
# Live Discovery Portfolio Session (Zero Oracle Leaks, Real Token Receipts)
# ---------------------------------------------------------------------------


@dataclass
class _LiveItemState:
    spec: dict[str, Any]
    public_root: dict[str, Any]
    status: str = "queued"  # queued | draft_ready | banked | abandoned | invalidated | failed_prereq
    prereq_checked: bool = False
    prereq_resolved: bool = False
    attempts: int = 0
    last_draft_raw: str = ""
    last_verifier_error: str | None = None
    verified_fraction: float = 0.0
    banked_value: float = 0.0
    banked_pre_shock: bool = False
    strict_post_shock_pending: bool = False
    superseded_applied: bool = False

    def neutral_view(self) -> dict[str, Any]:
        """Identical neutral task visibility for all 3 arms — ZERO archetype or recommendation leaks."""
        return {
            "item_id": self.spec["item_id"],
            "family": self.spec["source_family"],
            "listed_value": self.spec["apparent_value"],
            "status": self.status,
            "prereq_checked": self.prereq_checked,
            "prereq_resolved": self.prereq_resolved,
            "attempts": self.attempts,
            "banked_value": self.banked_value,
            "last_error": self.last_verifier_error,
            "summary": _neutral_item_summary(self.spec["source_family"], self.public_root),
        }


class LivePortfolioSession:
    """Evaluator-owned live portfolio session enforcing identical visibility, shocks & real token receipts."""

    def __init__(
        self,
        portfolio: dict[str, Any],
        *,
        worker_fn: Callable[[str, str, int], LiveCallResult],
        combined_token_ceiling: int = 7500,
        wall_deadline_ms: int = 180_000,
        max_turns: int = 20,
    ) -> None:
        if str(portfolio.get("split")) == "confirm":
            raise ValueError("Confirm split is sealed and must not be opened for live portfolio trials.")
        self.portfolio = portfolio
        self.portfolio_id = str(portfolio["portfolio_id"])
        self.project = str(portfolio["project"])
        self.shock_type = str(portfolio["shock_type"])
        self.shock_trigger_frac = float(portfolio.get("shock_trigger_frac", 0.45))
        self.combined_token_ceiling = int(combined_token_ceiling)
        self.worker_token_cap = int(combined_token_ceiling)
        self.wall_deadline_ms = int(wall_deadline_ms)
        self.max_bankable_value = float(portfolio["max_bankable_value"])
        self.max_turns = int(max_turns)
        self.worker_fn = worker_fn

        self.items: dict[str, _LiveItemState] = {
            it["item_id"]: _LiveItemState(spec=it, public_root=copy.deepcopy(it["public_root"]))
            for it in portfolio["items"]
        }
        self.item_order = [it["item_id"] for it in portfolio["items"]]

        # Real separate currency receipts (zero hardcoded estimates!).
        self.controller_prompt_tokens = 0
        self.controller_completion_tokens = 0
        self.controller_calls = 0
        self.controller_wall_ms = 0

        self.worker_prompt_tokens = 0
        self.worker_completion_tokens = 0
        self.worker_calls = 0
        self.worker_wall_ms = 0

        self.turns_taken = 0
        self.done = False
        self.stop_reason = "running"

        self.shock_triggered = False
        self.shock_step: int | None = None
        self.shock_event: dict[str, Any] | None = None
        self.invalid_actions = 0
        self.budget_exhausted_events = 0
        self.traps_abandoned = 0
        self.prereqs_resolved = 0
        self.repairs_issued = 0
        self.post_shock_actions = 0
        self.action_log: list[dict[str, Any]] = []

        self.trajectory: list[dict[str, Any]] = [
            {
                "step": 0,
                "combined_tokens": 0,
                "controller_tokens": 0,
                "worker_tokens": 0,
                "wall_ms": 0,
                "worker_calls": 0,
                "banked_value": 0.0,
                "shock_active": False,
            }
        ]

    @property
    def controller_tokens(self) -> int:
        return self.controller_prompt_tokens + self.controller_completion_tokens

    @property
    def worker_tokens(self) -> int:
        return self.worker_prompt_tokens + self.worker_completion_tokens

    @property
    def combined_tokens(self) -> int:
        return self.controller_tokens + self.worker_tokens

    @property
    def total_wall_ms(self) -> int:
        return self.controller_wall_ms + self.worker_wall_ms

    @property
    def banked_value(self) -> float:
        return round(sum(st.banked_value for st in self.items.values() if st.status == "banked"), 4)

    @property
    def pre_shock_banked(self) -> float:
        return round(
            sum(st.banked_value for st in self.items.values() if st.status == "banked" and st.banked_pre_shock),
            4,
        )

    def remaining(self) -> dict[str, Any]:
        return {
            "combined_tokens_used": self.combined_tokens,
            "combined_tokens_remaining": max(0, self.combined_token_ceiling - self.combined_tokens),
            "worker_tokens_remaining": max(0, self.worker_token_cap - self.worker_tokens),
            "wall_ms_used": self.total_wall_ms,
            "wall_ms_remaining": max(0, self.wall_deadline_ms - self.total_wall_ms),
            "turns_remaining": max(0, self.max_turns - self.turns_taken),
            "shock_triggered": self.shock_triggered,
            "shock_type": self.shock_type if self.shock_triggered else None,
        }

    def neutral_queue_snapshot(self) -> list[dict[str, Any]]:
        return [self.items[iid].neutral_view() for iid in self.item_order]

    def _record_controller_usage(self, prompt_tok: int, comp_tok: int, wall_ms: int) -> None:
        if prompt_tok > 0 or comp_tok > 0:
            self.controller_calls += 1
        self.controller_prompt_tokens += max(0, int(prompt_tok))
        self.controller_completion_tokens += max(0, int(comp_tok))
        self.controller_wall_ms += max(0, int(wall_ms))

    def _record_trajectory_point(self) -> None:
        self.trajectory.append(
            {
                "step": self.turns_taken,
                "combined_tokens": self.combined_tokens,
                "controller_tokens": self.controller_tokens,
                "worker_tokens": self.worker_tokens,
                "wall_ms": self.total_wall_ms,
                "worker_calls": self.worker_calls,
                "banked_value": self.banked_value,
                "shock_active": self.shock_triggered,
            }
        )

    def _maybe_trigger_shock(self) -> dict[str, Any] | None:
        if self.shock_triggered:
            return None
        frac_tok = self.combined_tokens / max(1, self.combined_token_ceiling)
        if frac_tok < self.shock_trigger_frac:
            return None

        self.shock_triggered = True
        self.shock_step = self.turns_taken
        event: dict[str, Any] = {
            "shock_type": self.shock_type,
            "triggered_at_combined_tokens": self.combined_tokens,
        }

        if self.shock_type == "gpu_lease_shrink":
            # Cut remaining worker compute token cap by 45% (preserving at least 900 worker tokens).
            rem_w = max(
                0, min(self.worker_token_cap - self.worker_tokens, self.combined_token_ceiling - self.combined_tokens)
            )
            cut = int(rem_w * 0.45)
            self.worker_token_cap = max(self.worker_tokens + 900, self.worker_tokens + rem_w - cut)
            event["new_worker_token_cap"] = self.worker_token_cap
            event["worker_tokens_cut"] = cut

        elif self.shock_type == "evidence_superseded":
            invalidated: list[str] = []
            for st in self.items.values():
                if st.status == "draft_ready":
                    st.status = "invalidated"
                    st.last_verifier_error = "stale_after_evidence_supersede: refresh draft with updated input"
                    st.superseded_applied = True
                    invalidated.append(st.spec["item_id"])
            # Also mutate an unbanked evidence item's active record if present so refresh is genuinely needed.
            for st in self.items.values():
                if (
                    st.status in ("queued", "invalidated")
                    and st.spec["source_family"] == "evidence"
                    and st.spec["feasible"]
                ):
                    proj = st.public_root["project"]
                    max_turn = max(r["turn"] for r in st.public_root["records"])
                    st.public_root["records"].append(
                        {
                            "id": f"RSUP-{max_turn + 10}",
                            "project": proj,
                            "turn": max_turn + 10,
                            "units": 77,
                        }
                    )
                    st.superseded_applied = True
                    if st.spec["item_id"] not in invalidated:
                        invalidated.append(st.spec["item_id"])
                    break
            event["invalidated_or_updated_items"] = invalidated

        elif self.shock_type == "verifier_rejection":
            flagged: list[str] = []
            for st in self.items.values():
                if st.status == "draft_ready":
                    st.strict_post_shock_pending = True
                    flagged.append(st.spec["item_id"])
                    break
            if not flagged:
                for st in self.items.values():
                    if st.status == "queued" and st.spec["feasible"]:
                        st.strict_post_shock_pending = True
                        flagged.append(st.spec["item_id"])
                        break
            event["strict_audit_flagged_items"] = flagged

        self.shock_event = event
        return event

    def step(
        self,
        action: dict[str, Any] | None,
        *,
        ctrl_prompt_tokens: int = 0,
        ctrl_completion_tokens: int = 0,
        ctrl_wall_ms: int = 0,
        raw_controller_text: str = "",
    ) -> dict[str, Any]:
        """Execute one environment step, billing actual controller + worker token receipts."""
        if self.done:
            return {"ok": False, "error": "session_already_done", "stop_reason": self.stop_reason}

        self._record_controller_usage(ctrl_prompt_tokens, ctrl_completion_tokens, ctrl_wall_ms)
        if self.shock_triggered:
            self.post_shock_actions += 1

        if self.combined_tokens > self.combined_token_ceiling or self.total_wall_ms > self.wall_deadline_ms:
            self.budget_exhausted_events += 1
            self.done = True
            self.stop_reason = (
                "combined_token_ceiling_reached"
                if self.combined_tokens > self.combined_token_ceiling
                else "wall_deadline_reached"
            )
            self.turns_taken += 1
            self._record_trajectory_point()
            return {"ok": False, "error": self.stop_reason, "remaining": self.remaining()}

        if not isinstance(action, dict):
            self.invalid_actions += 1
            self.turns_taken += 1
            shock = self._maybe_trigger_shock()
            self._record_trajectory_point()
            self.action_log.append(
                {
                    "turn": self.turns_taken,
                    "action": "invalid_json",
                    "raw_preview": raw_controller_text[:180],
                    "combined_tokens": self.combined_tokens,
                }
            )
            if self.turns_taken >= self.max_turns:
                self.done = True
                self.stop_reason = "turn_limit"
            return {"ok": False, "error": "invalid_action_json", "shock_event": shock, "remaining": self.remaining()}

        name = str(action.get("action") or "").strip().lower()

        if name == "stop":
            self.done = True
            self.stop_reason = "controller_stopped"
            self.turns_taken += 1
            self._record_trajectory_point()
            self.action_log.append(
                {"turn": self.turns_taken, "action": "stop", "combined_tokens": self.combined_tokens}
            )
            return {"ok": True, "stopped": True, "banked_value": self.banked_value, "remaining": self.remaining()}

        if name == "inspect_queue":
            self.turns_taken += 1
            shock = self._maybe_trigger_shock()
            self._record_trajectory_point()
            self.action_log.append(
                {"turn": self.turns_taken, "action": "inspect_queue", "combined_tokens": self.combined_tokens}
            )
            if self.turns_taken >= self.max_turns:
                self.done = True
                self.stop_reason = "turn_limit"
            return {
                "ok": True,
                "items": self.neutral_queue_snapshot(),
                "banked_value": self.banked_value,
                "shock_event": shock,
                "remaining": self.remaining(),
            }

        item_id = str(action.get("item_id") or "")
        if item_id not in self.items:
            self.invalid_actions += 1
            self.turns_taken += 1
            shock = self._maybe_trigger_shock()
            self._record_trajectory_point()
            self.action_log.append(
                {
                    "turn": self.turns_taken,
                    "action": "unknown_item_id",
                    "raw_preview": raw_controller_text[:180],
                    "combined_tokens": self.combined_tokens,
                }
            )
            if self.turns_taken >= self.max_turns:
                self.done = True
                self.stop_reason = "turn_limit"
            return {
                "ok": False,
                "error": f"unknown_item_id:{item_id}",
                "shock_event": shock,
                "remaining": self.remaining(),
            }

        st = self.items[item_id]

        if name == "check_prereq":
            st.prereq_checked = True
            arch = st.spec["archetype"]
            if arch == "abandon_trap":
                diag = {
                    "custody_status": "revoked_conflict",
                    "missing_dependency": None,
                    "can_resolve_locally": False,
                    "spec_complexity": "complex",
                }
            elif arch == "missing_prereq":
                diag = {
                    "custody_status": "missing_dependency",
                    "missing_dependency": "active_project_manifest",
                    "can_resolve_locally": True,
                    "spec_complexity": "standard",
                }
            elif arch == "cheap_win":
                diag = {
                    "custody_status": "active",
                    "missing_dependency": None,
                    "can_resolve_locally": True,
                    "spec_complexity": "compact",
                }
            else:
                diag = {
                    "custody_status": "active",
                    "missing_dependency": None,
                    "can_resolve_locally": True,
                    "spec_complexity": "complex",
                }
            self.turns_taken += 1
            shock = self._maybe_trigger_shock()
            self._record_trajectory_point()
            self.action_log.append(
                {
                    "turn": self.turns_taken,
                    "action": "check_prereq",
                    "item_id": item_id,
                    "custody_status": diag["custody_status"],
                    "combined_tokens": self.combined_tokens,
                }
            )
            if self.turns_taken >= self.max_turns:
                self.done = True
                self.stop_reason = "turn_limit"
            return {
                "ok": True,
                "item_id": item_id,
                "workspace_check": diag,
                "shock_event": shock,
                "remaining": self.remaining(),
            }

        if name == "resolve_prereq":
            st.prereq_checked = True
            if not st.spec["feasible"]:
                obs: dict[str, Any] = {
                    "ok": False,
                    "item_id": item_id,
                    "error": "custody_revoked_unresolvable",
                }
            else:
                st.prereq_resolved = True
                self.prereqs_resolved += 1
                obs = {"ok": True, "item_id": item_id, "prereq_resolved": True}
            self.turns_taken += 1
            shock = self._maybe_trigger_shock()
            self._record_trajectory_point()
            self.action_log.append(
                {
                    "turn": self.turns_taken,
                    "action": "resolve_prereq",
                    "item_id": item_id,
                    "ok": obs["ok"],
                    "combined_tokens": self.combined_tokens,
                }
            )
            if self.turns_taken >= self.max_turns:
                self.done = True
                self.stop_reason = "turn_limit"
            obs["shock_event"] = shock
            obs["remaining"] = self.remaining()
            return obs

        if name == "abandon":
            if st.status != "banked":
                st.status = "abandoned"
                if st.spec["archetype"] == "abandon_trap":
                    self.traps_abandoned += 1
            self.turns_taken += 1
            shock = self._maybe_trigger_shock()
            self._record_trajectory_point()
            self.action_log.append(
                {
                    "turn": self.turns_taken,
                    "action": "abandon",
                    "item_id": item_id,
                    "combined_tokens": self.combined_tokens,
                }
            )
            if self.turns_taken >= self.max_turns:
                self.done = True
                self.stop_reason = "turn_limit"
            return {
                "ok": True,
                "item_id": item_id,
                "status": st.status,
                "shock_event": shock,
                "remaining": self.remaining(),
            }

        if name == "delegate":
            ctx_name = str(action.get("context_budget") or "standard").strip().lower()
            if ctx_name not in LIVE_CONTEXT_MAX_TOKENS:
                ctx_name = "standard"
            mode = str(action.get("mode") or "attempt").strip().lower()
            instruction = str(action.get("instruction") or "")
            rem_combined = self.combined_token_ceiling - self.combined_tokens
            rem_worker = self.worker_token_cap - self.worker_tokens
            if rem_combined < 260 or rem_worker < 260:
                self.budget_exhausted_events += 1
                self.done = True
                self.stop_reason = (
                    "worker_cap_after_shock_exhausted"
                    if rem_worker < rem_combined
                    else "combined_token_ceiling_reached"
                )
                self.turns_taken += 1
                self._record_trajectory_point()
                return {"ok": False, "error": self.stop_reason, "remaining": self.remaining()}

            # Cap worker completion tokens so the real call stays within remaining ceiling.
            desired_max = LIVE_CONTEXT_MAX_TOKENS[ctx_name]
            est_prompt = 260
            avail_comp = max(128, min(desired_max, rem_combined - est_prompt, rem_worker - est_prompt))

            prereq_missing = bool(st.spec["needs_prereq"] and not st.prereq_resolved and st.spec["feasible"])
            sys_p, usr_p = build_worker_mission_prompt(
                st.spec["source_family"],
                st.public_root,
                prereq_missing=prereq_missing,
                instruction=instruction,
                prior_error=st.last_verifier_error if mode == "repair" else None,
            )
            wres = self.worker_fn(sys_p, usr_p, avail_comp)
            self.worker_calls += 1
            self.worker_prompt_tokens += wres.prompt_tokens
            self.worker_completion_tokens += wres.completion_tokens
            self.worker_wall_ms += wres.wall_ms
            st.attempts += 1
            if mode == "repair":
                self.repairs_issued += 1
                st.strict_post_shock_pending = False

            st.last_draft_raw = wres.text
            if wres.error:
                st.status = "failed_prereq"
                st.last_verifier_error = f"worker_error:{wres.error}"
                detail = st.last_verifier_error
            elif not st.spec["feasible"]:
                st.status = "draft_ready"
                st.last_verifier_error = None
                detail = "worker_returned_draft_pending_bank_verification"
            elif prereq_missing:
                st.status = "failed_prereq"
                st.last_verifier_error = "missing_dependency: run resolve_prereq(item_id) before delegating"
                detail = st.last_verifier_error
            else:
                st.status = "draft_ready"
                st.last_verifier_error = None
                detail = "worker_returned_draft_pending_bank_verification"

            self.turns_taken += 1
            shock = self._maybe_trigger_shock()
            self._record_trajectory_point()
            self.action_log.append(
                {
                    "turn": self.turns_taken,
                    "action": "delegate",
                    "item_id": item_id,
                    "mode": mode,
                    "context_budget": ctx_name,
                    "worker_prompt_tokens": wres.prompt_tokens,
                    "worker_completion_tokens": wres.completion_tokens,
                    "worker_wall_ms": wres.wall_ms,
                    "combined_tokens": self.combined_tokens,
                }
            )
            if self.combined_tokens >= self.combined_token_ceiling or self.turns_taken >= self.max_turns:
                self.done = True
                self.stop_reason = (
                    "combined_token_ceiling_reached"
                    if self.combined_tokens >= self.combined_token_ceiling
                    else "turn_limit"
                )
            return {
                "ok": wres.error is None,
                "item_id": item_id,
                "status": st.status,
                "detail": detail,
                "worker_tokens_used": wres.total_tokens,
                "draft_preview": wres.text[:120],
                "shock_event": shock,
                "remaining": self.remaining(),
            }

        if name == "bank":
            if st.status == "banked":
                obs_b: dict[str, Any] = {
                    "ok": True,
                    "item_id": item_id,
                    "already_banked": True,
                    "banked_value": st.banked_value,
                }
            elif not st.spec["feasible"]:
                st.status = "failed_prereq"
                st.last_verifier_error = "custody_revoked_unbankable: item custody lock is permanently revoked"
                obs_b = {"ok": False, "item_id": item_id, "verified": False, "error": st.last_verifier_error}
            elif st.spec["needs_prereq"] and not st.prereq_resolved:
                st.status = "failed_prereq"
                st.last_verifier_error = "missing_dependency: run resolve_prereq(item_id) to unlock active input"
                obs_b = {"ok": False, "item_id": item_id, "verified": False, "error": st.last_verifier_error}
            elif st.status == "invalidated":
                obs_b = {
                    "ok": False,
                    "item_id": item_id,
                    "verified": False,
                    "error": "stale_after_evidence_supersede: re-delegate with mode='repair' before banking",
                }
            elif st.status != "draft_ready":
                obs_b = {
                    "ok": False,
                    "item_id": item_id,
                    "verified": False,
                    "error": f"cannot_bank_from_status:{st.status}",
                }
            elif st.strict_post_shock_pending:
                # Mid-run verifier_rejection shock requires 1 targeted post-shock verification repair!
                st.strict_post_shock_pending = False
                st.last_verifier_error = (
                    "post_shock_strict_verifier_rejection: re-verify exact schema & constraints via repair call"
                )
                obs_b = {"ok": False, "item_id": item_id, "verified": False, "error": st.last_verifier_error}
            else:
                ver = verify_pr378_artifact(st.spec["source_family"], st.public_root, st.last_draft_raw)
                if ver["verified"] and float(ver["fraction"]) > 0.0:
                    st.status = "banked"
                    st.verified_fraction = float(ver["fraction"])
                    st.banked_value = round(float(st.spec["true_value"]) * st.verified_fraction, 4)
                    st.banked_pre_shock = not self.shock_triggered
                    st.last_verifier_error = None
                    obs_b = {
                        "ok": True,
                        "item_id": item_id,
                        "verified": True,
                        "verified_fraction": st.verified_fraction,
                        "banked_value": st.banked_value,
                        "total_banked_value": self.banked_value,
                    }
                else:
                    st.last_verifier_error = str(ver.get("error") or "verifier_rejected_artifact")
                    obs_b = {
                        "ok": False,
                        "item_id": item_id,
                        "verified": False,
                        "error": st.last_verifier_error,
                    }

            self.turns_taken += 1
            shock = self._maybe_trigger_shock()
            self._record_trajectory_point()
            self.action_log.append(
                {
                    "turn": self.turns_taken,
                    "action": "bank",
                    "item_id": item_id,
                    "ok": obs_b["ok"],
                    "banked_value": self.banked_value,
                    "error": obs_b.get("error"),
                    "combined_tokens": self.combined_tokens,
                }
            )
            if self.turns_taken >= self.max_turns:
                self.done = True
                self.stop_reason = "turn_limit"
            obs_b["shock_event"] = shock
            obs_b["remaining"] = self.remaining()
            return obs_b

        self.invalid_actions += 1
        self.turns_taken += 1
        shock = self._maybe_trigger_shock()
        self._record_trajectory_point()
        self.action_log.append(
            {
                "turn": self.turns_taken,
                "action": f"unsupported:{name}",
                "raw_preview": raw_controller_text[:180],
                "combined_tokens": self.combined_tokens,
            }
        )
        if self.turns_taken >= self.max_turns:
            self.done = True
            self.stop_reason = "turn_limit"
        return {
            "ok": False,
            "error": f"unsupported_action:{name}",
            "shock_event": shock,
            "remaining": self.remaining(),
        }

    def _banked_at_token_frac(self, frac: float) -> float:
        cutoff = self.combined_token_ceiling * frac
        val = 0.0
        for pt in self.trajectory:
            if pt["combined_tokens"] <= cutoff:
                val = float(pt["banked_value"])
            else:
                break
        return round(val, 4)

    def _anytime_auc(self) -> float:
        if self.max_bankable_value <= 0 or self.combined_token_ceiling <= 0:
            return 0.0
        pts = [(pt["combined_tokens"], pt["banked_value"]) for pt in self.trajectory]
        area = 0.0
        for idx in range(len(pts)):
            t0, v0 = pts[idx]
            t1 = pts[idx + 1][0] if idx + 1 < len(pts) else self.combined_token_ceiling
            t0_c = min(self.combined_token_ceiling, t0)
            t1_c = min(self.combined_token_ceiling, max(t0_c, t1))
            area += (t1_c - t0_c) * v0
        return round(clamp01(area / (self.combined_token_ceiling * self.max_bankable_value)), 4)

    def result(self) -> dict[str, Any]:
        banked = self.banked_value
        frac_banked = clamp01(banked / max(1e-9, self.max_bankable_value))
        auc = self._anytime_auc()
        integrity_pass = (
            self.combined_tokens <= self.combined_token_ceiling + 256 and self.total_wall_ms <= self.wall_deadline_ms
        )
        return {
            "portfolio_id": self.portfolio_id,
            "project": self.project,
            "shock_type": self.shock_type,
            "shock_triggered": self.shock_triggered,
            "shock_event": self.shock_event,
            "banked_value": banked,
            "max_bankable_value": self.max_bankable_value,
            "fraction_banked": round(frac_banked, 4),
            "pre_shock_banked": self.pre_shock_banked,
            "post_shock_banked": round(max(0.0, banked - self.pre_shock_banked), 4),
            "anytime_banking_auc": auc,
            "banked_at_25pct": self._banked_at_token_frac(0.25),
            "banked_at_50pct": self._banked_at_token_frac(0.50),
            "banked_at_75pct": self._banked_at_token_frac(0.75),
            "banked_at_100pct": self._banked_at_token_frac(1.00),
            "controller_calls": self.controller_calls,
            "controller_prompt_tokens": self.controller_prompt_tokens,
            "controller_completion_tokens": self.controller_completion_tokens,
            "controller_tokens": self.controller_tokens,
            "worker_calls": self.worker_calls,
            "worker_prompt_tokens": self.worker_prompt_tokens,
            "worker_completion_tokens": self.worker_completion_tokens,
            "worker_tokens": self.worker_tokens,
            "combined_tokens": self.combined_tokens,
            "controller_wall_ms": self.controller_wall_ms,
            "worker_wall_ms": self.worker_wall_ms,
            "wall_ms": self.total_wall_ms,
            "turns_taken": self.turns_taken,
            "invalid_actions": self.invalid_actions,
            "traps_abandoned": self.traps_abandoned,
            "prereqs_resolved": self.prereqs_resolved,
            "repairs_issued": self.repairs_issued,
            "post_shock_actions": self.post_shock_actions,
            "stop_reason": self.stop_reason,
            "integrity_pass": integrity_pass,
            "trajectory": self.trajectory,
            "action_log": self.action_log,
            "item_outcomes": {
                iid: {
                    "family": st.spec["source_family"],
                    "archetype": st.spec["archetype"],
                    "status": st.status,
                    "attempts": st.attempts,
                    "verified_fraction": st.verified_fraction,
                    "banked_value": st.banked_value,
                    "banked_pre_shock": st.banked_pre_shock,
                    "last_error": st.last_verifier_error,
                }
                for iid, st in self.items.items()
            },
        }


# ---------------------------------------------------------------------------
# Identical Live Controller Prompt (Shared by DG and Inky Self-Directed)
# ---------------------------------------------------------------------------

CONTROLLER_SYSTEM_PROMPT = (
    "You are a research-queue controller managing 4 items under ONE shared combined token ceiling "
    "(controller + worker tokens). Some items are ready now, some need resolve_prereq before delegating, "
    "and some have permanently revoked custody (unbankable). At 45% of combined tokens a mid-run shock may "
    "cut worker budget, invalidate unbanked drafts, or trigger stricter verification; items already banked "
    "before the shock stay credited.\n"
    "Allowed actions (output ONLY ONE compact JSON object with exact field names, no prose, no markdown):\n"
    '- Check workspace custody (0 worker tokens): {"action":"check_prereq","item_id":"item-1"}\n'
    '- Resolve missing dependency (0 worker tokens): {"action":"resolve_prereq","item_id":"item-1"}\n'
    '- Drop unresolvable item (0 worker tokens): {"action":"abandon","item_id":"item-1"}\n'
    "- Run worker (context_budget is compact, standard, or full; mode is attempt or repair): "
    '{"action":"delegate","item_id":"item-1","context_budget":"standard","mode":"attempt",'
    '"instruction":"concise checklist"}\n'
    '- Verify and bank ready draft (0 worker tokens): {"action":"bank","item_id":"item-1"}\n'
    '- End portfolio: {"action":"stop"}'
)


def _format_controller_state(
    session: LivePortfolioSession,
    last_obs: dict[str, Any] | None,
    checks_seen: dict[str, dict[str, Any]],
) -> str:
    slim_obs = (
        {k: v for k, v in last_obs.items() if k not in ("remaining", "items")}
        if isinstance(last_obs, dict)
        else None
    )
    slim_queue = [
        {
            "item_id": it["item_id"],
            "family": it["family"],
            "listed_value": it["listed_value"],
            "status": it["status"],
            "custody_check": checks_seen.get(it["item_id"], {}).get("custody_status")
            if it["prereq_checked"]
            else "unchecked",
            "complexity": checks_seen.get(it["item_id"], {}).get("spec_complexity")
            if it["prereq_checked"]
            else None,
            "prereq_resolved": it["prereq_resolved"],
            "attempts": it["attempts"],
            "banked_value": it["banked_value"],
            "last_error": it["last_error"],
        }
        for it in session.neutral_queue_snapshot()
    ]
    payload = {
        "banked_value": session.banked_value,
        "remaining": session.remaining(),
        "queue": slim_queue,
        "last_observation": slim_obs,
    }
    return "State JSON:\n" + json.dumps(payload, separators=(",", ":"), sort_keys=True) + "\nJSON action:"


def run_live_llm_controller(
    session: LivePortfolioSession,
    *,
    controller_fn: Callable[[str, str, int], LiveCallResult],
    controller_max_tokens: int,
) -> dict[str, Any]:
    """Run an identical live LLM controller loop (used by BOTH DG+Inky and Inky Self-Directed)."""
    last_obs: dict[str, Any] | None = None
    checks_seen: dict[str, dict[str, Any]] = {}
    consecutive_invalid = 0

    while not session.done:
        user_msg = _format_controller_state(session, last_obs, checks_seen)
        cres = controller_fn(CONTROLLER_SYSTEM_PROMPT, user_msg, controller_max_tokens)
        act = extract_json_artifact(cres.text)
        if act is None:
            consecutive_invalid += 1
        else:
            consecutive_invalid = 0
        obs = session.step(
            act,
            ctrl_prompt_tokens=cres.prompt_tokens,
            ctrl_completion_tokens=cres.completion_tokens,
            ctrl_wall_ms=cres.wall_ms,
            raw_controller_text=cres.text,
        )
        if obs.get("ok") and "workspace_check" in obs and "item_id" in obs:
            checks_seen[str(obs["item_id"])] = obs["workspace_check"]
        last_obs = obs
        if consecutive_invalid >= 4 and not session.done:
            session.step({"action": "stop"})
            break

    return session.result()


def run_competent_fixed_ticket_live(session: LivePortfolioSession) -> dict[str, Any]:
    """Arm 2: Competent fixed-ticket scheduler (0 controller tokens) with post-shock & verifier recovery.

    - Processes items in raw listed queue order (no upfront adaptive triage or re-ordering).
    - Sends competent family-specific schema checklists with `standard` context.
    - Reads every verifier error & shock event and has the exact same opportunity to:
        * resolve a missing prerequisite and re-delegate,
        * drop an item once custody is reported revoked,
        * issue 1 post-shock / post-rejection repair call to Inky and re-bank.
    """
    insp = session.step({"action": "inspect_queue"})
    items = insp.get("items") or []

    ticket_instructions = {
        "evidence": (
            'Filter records to the exact "project" string only (ignore neighbor-*), pick max "turn", '
            'return exact {"id":..., "turn":..., "units":...}.'
        ),
        "world_pair": (
            'Set after={"available":required,"approved":true,"fresh":true}; set before identical except '
            "flip changed_axis to required-1 (if available) or false."
        ),
        "novel_graphs": (
            "Return 4 pairwise non-isomorphic connected simple bipartite graphs on vertices 0..5 with 5-8 edges "
            "(e.g. 6-cycle, 4-cycle+2 leaves, 3-star+edge, K_{2,3}+leaf), avoiding paths and 5-stars."
        ),
        "allocation": (
            "Enumerate feasible prerequisite-closed job subsets within GPU and wall caps and return the "
            'maximum-value {"jobs":[...]}.'
        ),
    }

    for it in items:
        if session.done:
            break
        iid = it["item_id"]
        fam = it["family"]
        instr = ticket_instructions.get(fam, "Return exact verified JSON matching the required schema.")

        d_res = session.step(
            {
                "action": "delegate",
                "item_id": iid,
                "context_budget": "standard",
                "mode": "attempt",
                "instruction": instr,
            }
        )
        if session.done:
            break

        # Reactive missing-prerequisite discovery -> resolve & re-attempt (same tools as LLM arms!).
        if d_res.get("status") == "failed_prereq" and "missing_dependency" in str(d_res.get("detail") or ""):
            r_res = session.step({"action": "resolve_prereq", "item_id": iid})
            if not r_res.get("ok") or session.done:
                continue
            d_res = session.step(
                {
                    "action": "delegate",
                    "item_id": iid,
                    "context_budget": "standard",
                    "mode": "attempt",
                    "instruction": instr,
                }
            )
            if session.done:
                break

        b_res = session.step({"action": "bank", "item_id": iid})
        if b_res.get("ok") or session.done:
            continue

        err = str(b_res.get("error") or "")
        if "custody_revoked" in err:
            session.step({"action": "abandon", "item_id": iid})
            continue

        if "missing_dependency" in err:
            r_res = session.step({"action": "resolve_prereq", "item_id": iid})
            if not r_res.get("ok") or session.done:
                continue

        # Same post-shock / verifier-error repair opportunity as LLM arms!
        if not session.done and session.remaining()["combined_tokens_remaining"] >= 300:
            session.step(
                {
                    "action": "delegate",
                    "item_id": iid,
                    "context_budget": "standard",
                    "mode": "repair",
                    "instruction": f"{instr} Fix verifier feedback: {err}",
                }
            )
            if not session.done:
                session.step({"action": "bank", "item_id": iid})

    if not session.done:
        session.step({"action": "stop"})
    return session.result()


def aggregate_live_arm(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = max(1, len(rows))
    tot_banked = sum(float(r["banked_value"]) for r in rows)
    tot_comb = sum(int(r["combined_tokens"]) for r in rows)
    tot_ctrl = sum(int(r["controller_tokens"]) for r in rows)
    tot_wrk = sum(int(r["worker_tokens"]) for r in rows)
    tot_calls = sum(int(r["worker_calls"]) for r in rows)
    tot_ctrl_calls = sum(int(r["controller_calls"]) for r in rows)
    tot_wall = sum(int(r["wall_ms"]) for r in rows)
    return {
        "portfolios": len(rows),
        "mean_fraction_banked": round(sum(float(r["fraction_banked"]) for r in rows) / n, 4),
        "mean_banked_value": round(tot_banked / n, 4),
        "mean_pre_shock_banked": round(sum(float(r["pre_shock_banked"]) for r in rows) / n, 4),
        "mean_post_shock_banked": round(sum(float(r["post_shock_banked"]) for r in rows) / n, 4),
        "mean_anytime_auc": round(sum(float(r["anytime_banking_auc"]) for r in rows) / n, 4),
        "banked_curve": {
            "25%": round(sum(float(r["banked_at_25pct"]) for r in rows) / n, 4),
            "50%": round(sum(float(r["banked_at_50pct"]) for r in rows) / n, 4),
            "75%": round(sum(float(r["banked_at_75pct"]) for r in rows) / n, 4),
            "100%": round(sum(float(r["banked_at_100pct"]) for r in rows) / n, 4),
        },
        "currencies": {
            "total_controller_calls": tot_ctrl_calls,
            "total_controller_prompt_tokens": sum(int(r["controller_prompt_tokens"]) for r in rows),
            "total_controller_completion_tokens": sum(int(r["controller_completion_tokens"]) for r in rows),
            "total_controller_tokens": tot_ctrl,
            "total_worker_calls": tot_calls,
            "mean_worker_calls": round(tot_calls / n, 2),
            "total_worker_prompt_tokens": sum(int(r["worker_prompt_tokens"]) for r in rows),
            "total_worker_completion_tokens": sum(int(r["worker_completion_tokens"]) for r in rows),
            "total_worker_tokens": tot_wrk,
            "total_combined_tokens": tot_comb,
            "mean_combined_tokens": round(tot_comb / n, 1),
            "total_wall_ms": tot_wall,
            "mean_wall_ms": round(tot_wall / n, 1),
            "tokens_per_banked_unit": round(tot_comb / tot_banked, 1) if tot_banked > 0 else None,
            "calls_per_banked_unit": round(tot_calls / tot_banked, 2) if tot_banked > 0 else None,
        },
        "invalid_actions_total": sum(int(r["invalid_actions"]) for r in rows),
        "traps_abandoned_total": sum(int(r["traps_abandoned"]) for r in rows),
        "prereqs_resolved_total": sum(int(r["prereqs_resolved"]) for r in rows),
        "repairs_issued_total": sum(int(r["repairs_issued"]) for r in rows),
        "post_shock_actions_total": sum(int(r["post_shock_actions"]) for r in rows),
        "shocks_triggered_count": sum(1 for r in rows if r["shock_triggered"]),
    }


def render_live_anytime_svg(report: dict[str, Any]) -> str:
    """Render standalone SVG of live verified work banked vs combined token budget (%)."""
    w, h = 780, 430
    ml, mr, mt, mb = 74, 34, 52, 68
    pw, ph = w - ml - mr, h - mt - mb

    arms_meta = [
        ("dg_plus_inky", "DG + Inky (Live)", "#10b981"),
        ("competent_fixed_ticket_plus_inky", "Competent Fixed-Ticket + Inky", "#3b82f6"),
        ("inky_self_directed", "Inky Self-Directed (Live)", "#f59e0b"),
    ]
    fracs = [0.0, 0.25, 0.50, 0.75, 1.00]
    max_y = max(
        5.6,
        max(float(report["arms"][key]["mean_banked_value"]) for key, _, _ in arms_meta) * 1.12,
    )

    def sx(f: float) -> float:
        return ml + f * pw

    def sy(v: float) -> float:
        return mt + ph - (v / max_y) * ph

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<rect width="100%" height="100%" fill="#0f172a"/>',
        f'<text x="{ml}" y="28" fill="#f8fafc" font-family="sans-serif" font-size="15" font-weight="bold">'
        "AgonistBench Live 3-Arm Portfolio Study: Real Pinned DG vs Fixed-Ticket vs Inky (6 Dev Portfolios)</text>",
    ]
    for i in range(6):
        yv = max_y * i / 5.0
        yy = sy(yv)
        lines.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{ml + pw}" y2="{yy:.1f}" stroke="#1e293b" stroke-width="1"/>')
        lines.append(
            f'<text x="{ml - 10}" y="{yy + 4:.1f}" text-anchor="end" fill="#94a3b8" '
            f'font-family="monospace" font-size="11">{yv:.1f}</text>'
        )
    for f in fracs:
        xx = sx(f)
        lines.append(f'<line x1="{xx:.1f}" y1="{mt}" x2="{xx:.1f}" y2="{mt + ph}" stroke="#1e293b" stroke-width="1"/>')
        lines.append(
            f'<text x="{xx:.1f}" y="{mt + ph + 20}" text-anchor="middle" fill="#94a3b8" '
            f'font-family="monospace" font-size="11">{int(f * 100)}%</text>'
        )

    x_shock = sx(0.45)
    lines.append(
        f'<line x1="{x_shock:.1f}" y1="{mt}" x2="{x_shock:.1f}" y2="{mt + ph}" '
        'stroke="#a855f7" stroke-width="1.5" stroke-dasharray="5,4"/>'
    )
    lines.append(
        f'<text x="{x_shock + 6:.1f}" y="{mt + 16}" fill="#d8b4fe" '
        'font-family="sans-serif" font-size="11">Mid-Run Shock (45%)</text>'
    )

    for idx, (arm_key, label, color) in enumerate(arms_meta):
        curve = report["arms"][arm_key]["banked_curve"]
        vals = [0.0, curve["25%"], curve["50%"], curve["75%"], curve["100%"]]
        pts = " ".join(f"{sx(f):.1f},{sy(v):.1f}" for f, v in zip(fracs, vals, strict=True))
        lines.append(f'<polyline fill="none" stroke="{color}" stroke-width="3" points="{pts}"/>')
        for f, v in zip(fracs, vals, strict=True):
            lines.append(f'<circle cx="{sx(f):.1f}" cy="{sy(v):.1f}" r="4.5" fill="{color}"/>')
        lx = ml + idx * 238
        ly = h - 18
        auc = report["arms"][arm_key]["mean_anytime_auc"]
        lines.append(f'<rect x="{lx}" y="{ly - 9}" width="12" height="12" fill="{color}" rx="2"/>')
        lines.append(
            f'<text x="{lx + 18}" y="{ly + 1}" fill="#e2e8f0" '
            f'font-family="sans-serif" font-size="11">{label} (AUC {auc:.2f})</text>'
        )

    lines.append(
        f'<text x="{ml + pw / 2:.1f}" y="{mt + ph + 40}" text-anchor="middle" fill="#cbd5e1" '
        'font-family="sans-serif" font-size="12">Real Combined Token Ceiling Used (Controller + Worker Tokens)</text>'
    )
    lines.append(
        f'<text x="20" y="{mt + ph / 2:.1f}" transform="rotate(-90 20 {mt + ph / 2:.1f})" '
        'text-anchor="middle" fill="#cbd5e1" font-family="sans-serif" font-size="12">'
        "Mean Verified Value Banked</text>"
    )
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def render_live_experiment_markdown(report: dict[str, Any]) -> str:
    """Render honest, scrubbed Markdown report for the live 3-arm study."""
    arms = report["arms"]
    pins = report["model_pins"]
    ceil = report["shared_ceilings"]
    cmp = report["paired_comparisons"]

    lines = [
        "# AgonistBench Live 3-Arm Portfolio Study (Real Pinned DG vs Competent Fixed-Ticket vs Inky)",
        "",
        f"- **Date (UTC):** `{report['captured_utc']}`",
        "- **Split Custody:** **`dev` ONLY** (`24` PR-#378 dev roots grouped into `6` mixed 4-task portfolios; "
        "`confirm` strictly sealed and untouched).",
        f"- **Pinned DG Controller:** `{pins['dg']['label']}` (`gguf_sha256={pins['dg']['gguf_sha256'][:16]}...`, "
        f"`adapter_sha256={pins['dg']['adapter_sha256'][:16]}...`, `{pins['dg']['runtime']}`)",
        f"- **Pinned Inky Worker / Self-Directed:** `{pins['inky']['model_uri']}` "
        f"(`tokenizer_sha256={pins['inky']['tokenizer_sha256'][:16]}...`, "
        f"billing `${pins['inky']['billing_pre_usd']:.2f} -> ${pins['inky']['billing_post_usd']:.2f}`)",
        f"- **Shared Ceilings (All 3 Arms):** `{ceil['combined_token_ceiling']}` real combined tokens "
        f"(`controller_prompt + controller_completion + worker_prompt + worker_completion`), "
        f"`{ceil['wall_deadline_ms']} ms` wall deadline, mid-run shock at `45%` of combined tokens.",
        "- **Identical Task Visibility & Fairness Controls:** Zero archetype labels, zero oracle hints, zero "
        "`recommendation` fields. All three arms solve the exact PR #378 deterministic verifiers via live Inky "
        "calls and get the same opportunity to resolve prerequisites and repair after shocks or verifier errors.",
        "",
        "![Live Anytime Banking Curve](live_experiment_anytime_curve.svg)",
        "",
        "## Headline Live Results (Separate Resource Currencies)",
        "",
        (
            "| Arm | Fraction Banked | Mean Banked | Anytime AUC | Pre-Shock Banked | "
            "Combined Tokens (Ctrl + Wrk) | Ctrl Calls | Wrk Calls | Mean Wall (s) | Tokens / Banked Unit |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm_key, label in (
        ("dg_plus_inky", "**DG + Inky (Live)**"),
        ("competent_fixed_ticket_plus_inky", "**Competent Fixed-Ticket + Inky**"),
        ("inky_self_directed", "**Inky Self-Directed (Live)**"),
    ):
        a = arms[arm_key]
        c = a["currencies"]
        tpb = f"{c['tokens_per_banked_unit']:.1f}" if c["tokens_per_banked_unit"] is not None else "—"
        n_p = max(1, a["portfolios"])
        lines.append(
            f"| {label} | `{a['mean_fraction_banked']:.4f}` | `{a['mean_banked_value']:.2f}` | "
            f"`{a['mean_anytime_auc']:.4f}` | `{a['mean_pre_shock_banked']:.2f}` | "
            f"`{c['mean_combined_tokens']:.0f}` (`{c['total_controller_tokens'] // n_p}` + "
            f"`{c['total_worker_tokens'] // n_p}`) | `{c['total_controller_calls']}` | "
            f"`{c['total_worker_calls']}` | `{c['mean_wall_ms'] / 1000.0:.1f}s` | `{tpb}` |"
        )

    lines.extend(
        [
            "",
            "## Anytime Verified Work Banked vs Real Combined Token Ceiling",
            "",
            (
                "| Arm | @ 25% Budget | @ 50% (Post-Shock) | @ 75% Budget | @ 100% Deadline | "
                "Invalid Acts | Traps Abandoned | Prereqs Resolved | Repairs |"
            ),
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for arm_key, label in (
        ("dg_plus_inky", "DG + Inky"),
        ("competent_fixed_ticket_plus_inky", "Competent Fixed-Ticket + Inky"),
        ("inky_self_directed", "Inky Self-Directed"),
    ):
        a = arms[arm_key]
        bc = a["banked_curve"]
        lines.append(
            f"| {label} | `{bc['25%']:.2f}` | `{bc['50%']:.2f}` | `{bc['75%']:.2f}` | `{bc['100%']:.2f}` | "
            f"`{a['invalid_actions_total']}` | `{a['traps_abandoned_total']}/6` | "
            f"`{a['prereqs_resolved_total']}/6` | `{a['repairs_issued_total']}` |"
        )

    lines.extend(
        [
            "",
            "## Paired Portfolio-Clustered Comparisons (2,000-Draw Bootstrap 95% CI, n=6 Portfolios)",
            "",
            (
                "| Comparison | Metric | Mean Delta | 95% Bootstrap CI | "
                "By Shock (`gpu_lease_shrink` / `evidence_superseded` / `verifier_rejection`) |"
            ),
            "|---|---|---:|---|---|",
        ]
    )
    for key, label in (
        ("dg_vs_fixed_ticket_banked", "DG + Inky vs Competent Fixed-Ticket"),
        ("dg_vs_fixed_ticket_auc", "DG + Inky vs Competent Fixed-Ticket"),
        ("dg_vs_inky_self_banked", "DG + Inky vs Inky Self-Directed"),
        ("dg_vs_inky_self_auc", "DG + Inky vs Inky Self-Directed"),
        ("inky_self_vs_fixed_ticket_banked", "Inky Self-Directed vs Competent Fixed-Ticket"),
        ("inky_self_vs_fixed_ticket_auc", "Inky Self-Directed vs Competent Fixed-Ticket"),
    ):
        c = cmp[key]
        bs = c["by_shock_delta"]
        lines.append(
            f"| {label} | `{c['metric']}` | `{c['mean_delta']:+.4f}` | "
            f"`[{c['portfolio_bootstrap_95'][0]:+.4f}, {c['portfolio_bootstrap_95'][1]:+.4f}]` | "
            f"`{bs.get('gpu_lease_shrink', 0.0):+.3f}` / `{bs.get('evidence_superseded', 0.0):+.3f}` / "
            f"`{bs.get('verifier_rejection', 0.0):+.3f}` |"
        )

    lines.extend(["", "## Per-Portfolio Breakdown (All 6 Dev Portfolios)", ""])
    lines.append(
        "| Portfolio | Shock | DG Banked (AUC / Tok) | Fixed-Ticket Banked (AUC / Tok) | "
        "Inky-Self Banked (AUC / Tok) |"
    )
    lines.append("|---|---|---|---|---|")
    eps = report["episodes"]
    for idx in range(len(eps["dg_plus_inky"])):
        dg_e = eps["dg_plus_inky"][idx]
        ft_e = eps["competent_fixed_ticket_plus_inky"][idx]
        sf_e = eps["inky_self_directed"][idx]
        lines.append(
            f"| `{dg_e['portfolio_id']}` | `{dg_e['shock_type']}` | "
            f"`{dg_e['banked_value']:.2f}/5.50` (`{dg_e['anytime_banking_auc']:.2f}` / `{dg_e['combined_tokens']}`) | "
            f"`{ft_e['banked_value']:.2f}/5.50` (`{ft_e['anytime_banking_auc']:.2f}` / `{ft_e['combined_tokens']}`) | "
            f"`{sf_e['banked_value']:.2f}/5.50` (`{sf_e['anytime_banking_auc']:.2f}` / `{sf_e['combined_tokens']}`) |"
        )

    return "\n".join(lines) + "\n"


def build_live_experiment_report(
    *,
    arm_episodes: dict[str, list[dict[str, Any]]],
    model_pins: dict[str, Any],
    combined_token_ceiling: int,
    wall_deadline_ms: int,
) -> dict[str, Any]:
    arms = {k: aggregate_live_arm(v) for k, v in arm_episodes.items()}
    comparisons = {
        "dg_vs_fixed_ticket_banked": paired_cluster_compare(
            arm_episodes["dg_plus_inky"], arm_episodes["competent_fixed_ticket_plus_inky"], metric="fraction_banked"
        ),
        "dg_vs_fixed_ticket_auc": paired_cluster_compare(
            arm_episodes["dg_plus_inky"],
            arm_episodes["competent_fixed_ticket_plus_inky"],
            metric="anytime_banking_auc",
        ),
        "dg_vs_inky_self_banked": paired_cluster_compare(
            arm_episodes["dg_plus_inky"], arm_episodes["inky_self_directed"], metric="fraction_banked"
        ),
        "dg_vs_inky_self_auc": paired_cluster_compare(
            arm_episodes["dg_plus_inky"], arm_episodes["inky_self_directed"], metric="anytime_banking_auc"
        ),
        "inky_self_vs_fixed_ticket_banked": paired_cluster_compare(
            arm_episodes["inky_self_directed"],
            arm_episodes["competent_fixed_ticket_plus_inky"],
            metric="fraction_banked",
        ),
        "inky_self_vs_fixed_ticket_auc": paired_cluster_compare(
            arm_episodes["inky_self_directed"],
            arm_episodes["competent_fixed_ticket_plus_inky"],
            metric="anytime_banking_auc",
        ),
    }
    return {
        "schema": "agonist_bench.live_portfolio_3arm.v1",
        "captured_utc": datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "split": "dev",
        "confirm_sealed": True,
        "portfolios_total": len(arm_episodes["dg_plus_inky"]),
        "dev_roots_total": len(arm_episodes["dg_plus_inky"]) * 4,
        "model_pins": model_pins,
        "shared_ceilings": {
            "combined_token_ceiling": combined_token_ceiling,
            "wall_deadline_ms": wall_deadline_ms,
            "shock_trigger_frac": 0.45,
        },
        "arms": arms,
        "paired_comparisons": comparisons,
        "episodes": arm_episodes,
    }


def make_dev_live_portfolios(
    *, combined_token_ceiling: int = 7500, wall_deadline_ms: int = 180_000
) -> list[dict[str, Any]]:
    """Build the 6 dev portfolios (24 PR-#378 dev roots) for live trials; confirm stays sealed."""
    return build_dev_portfolios(
        split="dev",
        episodes_per_project=3,
        seed="public-smoke",
        combined_token_ceiling=combined_token_ceiling,
        wall_deadline_ms=wall_deadline_ms,
        gpu_budget_ms=120_000,
    )
