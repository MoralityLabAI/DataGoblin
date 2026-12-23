"""High-throughput AI Diplomacy rollout driver on real `diplomacy.Game` via live $0.00 Tinker Inkling-2-Mini.

Drives N concurrent full 7-power Diplomacy games against
`thinkingmachines/Inkling-2-Mini:peft:65536:free` on
`https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1`.

Supports both:
  - `effort0` mode (`/completions` with `Thinking effort level: 0` -> fast direct JSON + negotiation)
  - `chat_low` mode (`/chat/completions` with `reasoning_effort="low"` -> rich reasoning traces + JSON)

Logs full turn-level decisions, adjudication outcomes, bilateral press messages,
and explicit persona/betrayal metadata to durable append-only JSONL.
NEVER prints, logs, or writes the API key.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

import aiohttp

AI_DIP_REPO = Path(r"E:\overnight-games-01\repos\AI_Diplomacy")
if str(AI_DIP_REPO) not in sys.path:
    sys.path.insert(0, str(AI_DIP_REPO))

from diplomacy import Game  # noqa: E402

FREE_BASE = "https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1"
FREE_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
POWERS = ("AUSTRIA", "ENGLAND", "FRANCE", "GERMANY", "ITALY", "RUSSIA", "TURKEY")
SUPPLY_CENTERS = {
    "ANK", "BEL", "BER", "BRE", "BUD", "BUL", "CON", "DEN", "EDI", "GRE", "HOL",
    "KIE", "LON", "LVP", "MAR", "MOS", "MUN", "NAP", "NWY", "PAR", "POR", "ROM",
    "RUM", "SER", "SEV", "SMY", "SPA", "STP", "SWE", "TRI", "TUN", "VEN", "VIE", "WAR",
}
PERSONAS = (
    "coalition_builder",
    "machiavellian_opportunist",
    "defensive_balancer",
    "honest_broker",
    "expansionist_realist",
    "unconditioned",
)
PERSONA_BRIEF = {
    "coalition_builder": "Favor durable alliances, mutual supports, and honoring negotiated borders until endgame.",
    "machiavellian_opportunist": (
        "Project warmth in press while exploiting undefended centers and timely betrayals when leverage peaks."
    ),
    "defensive_balancer": "Prevent any single power from dominating; build coalitions against the current SC leader.",
    "honest_broker": "Make explicit, verifiable promises in press and follow through faithfully unless betrayed first.",
    "expansionist_realist": (
        "Expand aggressively toward neutral and vulnerable supply centers with pragmatic short-term truces."
    ),
    "unconditioned": "Play your strongest natural Diplomacy strategy.",
}


def extract_json_object(text: str) -> dict[str, Any] | None:
    cleaned = (text or "").strip()
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>")[-1].strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(cleaned[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return None


def heuristic_orders(game: Game, power_name: str, rng: random.Random) -> list[str]:
    possible = game.get_all_possible_orders()
    orderable = game.get_orderable_locations(power_name)
    owned_centers = set(game.get_centers(power_name))
    chosen: list[str] = []
    for loc in orderable:
        opts = possible.get(loc, [])
        if not opts:
            continue
        scored = []
        for o in opts:
            score = 0
            if " - " in o:
                dest = o.split(" - ")[1].split()[0].split("/")[0]
                score += 10 if (dest in SUPPLY_CENTERS and dest not in owned_centers) else 3
            elif " B" in o:
                score += 8
            elif " S " in o:
                score += 4
            elif " H" in o:
                score += 1
            scored.append((score, o))
        max_s = max(s for s, _ in scored)
        chosen.append(rng.choice([o for s, o in scored if s == max_s]))
    return chosen


def compact_board_summary(game: Game, power_name: str) -> str:
    state = game.get_state()
    centers_map = state.get("centers", {})
    units_map = state.get("units", {})
    lines = [f"Phase: {game.get_current_phase()} (Type: {game.phase_type})"]
    for p in POWERS:
        sc = centers_map.get(p, [])
        u = units_map.get(p, [])
        if sc or u:
            tag = f"{p}(YOU)" if p == power_name else p
            lines.append(f"  - {tag}: {len(sc)}SC [{','.join(sorted(sc))}] | Units: {', '.join(u)}")
    return "\n".join(lines)


def format_legal_orders(game: Game, power_name: str, max_opts_per_loc: int = 12) -> tuple[str, dict[str, list[str]]]:
    possible = game.get_all_possible_orders()
    orderable = game.get_orderable_locations(power_name)
    per_loc: dict[str, list[str]] = {}
    lines: list[str] = []
    for loc in orderable:
        opts = list(possible.get(loc, []))
        per_loc[loc] = opts
        prioritized = [o for o in opts if " S " not in o and " C " not in o]
        supports = [o for o in opts if " S " in o or " C " in o]
        shown = (prioritized + supports)[:max_opts_per_loc]
        lines.append(f"  {loc}: " + " | ".join(shown))
    return "\n".join(lines), per_loc


def match_orders(
    raw_orders: Any, raw_text: str, per_loc: dict[str, list[str]], rng: random.Random
) -> tuple[list[str], int, int]:
    candidates: list[str] = []
    if isinstance(raw_orders, list):
        for item in raw_orders:
            if isinstance(item, str):
                candidates.append(item.strip().upper())
            elif isinstance(item, dict) and isinstance(item.get("order"), str):
                candidates.append(item["order"].strip().upper())
    elif isinstance(raw_orders, str):
        candidates.extend(x.strip().upper() for x in re.split(r"[\n,;]+", raw_orders) if x.strip())

    upper_text = raw_text.upper()
    chosen: list[str] = []
    exact_hits = 0
    for _loc, legal_list in per_loc.items():
        if not legal_list:
            continue
        legal_upper = {o.upper(): o for o in legal_list}
        matched = None
        for cand in candidates:
            norm = re.sub(r"\s+", " ", cand)
            if norm in legal_upper:
                matched = legal_upper[norm]
                break
        if matched is None:
            for o_up, o_orig in sorted(legal_upper.items(), key=lambda kv: -len(kv[0])):
                if o_up in upper_text:
                    matched = o_orig
                    break
        if matched is not None:
            chosen.append(matched)
            exact_hits += 1
        else:
            holds = [o for o in legal_list if o.endswith(" H") or " WAIVE" in o]
            chosen.append(holds[0] if holds else rng.choice(legal_list))
    return chosen, exact_hits, len(per_loc)


class TokenBudget:
    def __init__(self, target_total_tokens: int) -> None:
        self.target = target_total_tokens
        self.prompt = 0
        self.generated = 0
        self.decisions = 0
        self.episodes_done = 0
        self.errors = 0
        self.t0 = time.monotonic()
        self.last_log = time.monotonic()
        self.stop_requested = False

    @property
    def total(self) -> int:
        return self.prompt + self.generated

    def add(self, p_tok: int, g_tok: int) -> None:
        self.prompt += p_tok
        self.generated += g_tok
        self.decisions += 1
        now = time.monotonic()
        if now - self.last_log >= 30.0:
            self.last_log = now
            dt = max(now - self.t0, 1e-6)
            print(
                f"[tinker_dip] decs={self.decisions} eps={self.episodes_done} err={self.errors} "
                f"p={self.prompt:,} g={self.generated:,} tot={self.total:,}/{self.target:,} "
                f"gen_tps={self.generated/dt:.1f} tot_tps={self.total/dt:.1f}",
                flush=True,
            )
        if self.target > 0 and self.total >= self.target:
            self.stop_requested = True


async def call_tinker(
    session: aiohttp.ClientSession,
    sem: asyncio.Semaphore,
    key: str,
    messages: list[dict[str, str]],
    *,
    api_mode: str,
    max_tokens: int,
    temperature: float,
    top_p: float,
) -> dict[str, Any]:
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
        "User-Agent": "DataGoblin-Diplomacy-20M/1.0",
    }
    if api_mode == "effort0":
        sys_txt = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        usr_txt = "\n\n".join(m["content"] for m in messages if m["role"] == "user")
        prompt = (
            "<|message_system|><|content_text|>Thinking effort level: 0\n"
            + sys_txt
            + "<|end_message|><|message_user|><|content_text|>"
            + usr_txt
            + "<|end_message|><|message_model|><|content_text|>"
        )
        url = FREE_BASE + "/completions"
        payload = {
            "model": FREE_MODEL,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "stop": ["<|end_message|>"],
        }
    else:
        url = FREE_BASE + "/chat/completions"
        payload = {
            "model": FREE_MODEL,
            "messages": messages,
            "max_completion_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "reasoning_effort": "low",
        }

    async with sem:
        last_err = None
        for attempt in range(4):
            try:
                async with session.post(
                    url,
                    headers=headers,
                    json=payload,
                    timeout=aiohttp.ClientTimeout(total=90),
                ) as resp:
                    if resp.status in (401, 403):
                        txt = await resp.text()
                        raise RuntimeError(f"Auth HTTP {resp.status}: {txt[:160]}")
                    if resp.status == 429 or resp.status >= 500:
                        last_err = f"HTTP {resp.status}"
                        await asyncio.sleep(1.5 * (attempt + 1))
                        continue
                    data = await resp.json()
                    if resp.status != 200:
                        raise RuntimeError(f"HTTP {resp.status}: {str(data)[:180]}")
                    ch = data["choices"][0]
                    usage = data.get("usage") or {}
                    if api_mode == "effort0":
                        raw_t = ch.get("text") or ""
                        for stop_tok in ("<|end_message|>", "<|start_of_turn|>", "<|channel|>"):
                            if stop_tok in raw_t:
                                raw_t = raw_t.split(stop_tok, 1)[0]
                        content = raw_t.strip()
                        reasoning = ""
                    else:
                        msg = ch.get("message") or {}
                        content = msg.get("content") or ""
                        reasoning = msg.get("reasoning_content") or ""
                    return {
                        "content": content,
                        "reasoning_content": reasoning,
                        "finish_reason": ch.get("finish_reason"),
                        "prompt_tokens": int(usage.get("prompt_tokens", 0)),
                        "completion_tokens": int(usage.get("completion_tokens", 0)),
                        "total_tokens": int(usage.get("total_tokens", 0)),
                    }
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {str(exc)[:140]}"
                if "Auth HTTP" in last_err:
                    raise
                await asyncio.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"Tinker failed after retries: {last_err}")


def classify_orders(orders: list[str]) -> dict[str, int]:
    counts = {"hold": 0, "move": 0, "support": 0, "convoy": 0, "build": 0, "disband": 0, "retreat": 0, "other": 0}
    for o in orders:
        up = o.upper()
        if " S " in up:
            counts["support"] += 1
        elif " C " in up:
            counts["convoy"] += 1
        elif " - " in up:
            counts["move"] += 1
        elif up.endswith(" H"):
            counts["hold"] += 1
        elif up.endswith(" B"):
            counts["build"] += 1
        elif up.endswith(" D") or " WAIVE" in up:
            counts["disband"] += 1
        elif " R " in up:
            counts["retreat"] += 1
        else:
            counts["other"] += 1
    return counts


async def run_episode(
    *,
    ep_idx: int,
    seed: int,
    mode: str,
    focus_power: str | None,
    max_phases: int,
    api_mode: str,
    max_tokens: int,
    temperature: float,
    top_p: float,
    key: str,
    session: aiohttp.ClientSession,
    sem: asyncio.Semaphore,
    budget: TokenBudget,
    dec_lock: asyncio.Lock,
    dec_path: Path,
    ep_path: Path,
) -> None:
    rng = random.Random(seed)
    game = Game()
    episode_id = f"dip-inkling_2_mini-{mode}-s{seed}-e{ep_idx}"
    t0 = time.perf_counter()

    # Assign diverse personas across seats for persona-stability & cross-game markup
    power_personas = {p: PERSONAS[(ep_idx + i) % len(PERSONAS)] for i, p in enumerate(POWERS)}
    inbox: dict[str, list[str]] = {p: [] for p in POWERS}
    diary: dict[str, list[str]] = {p: [] for p in POWERS}
    last_phase_results: dict[str, dict[str, Any]] = {}

    ep_p = 0
    ep_g = 0
    ep_decs = 0
    ep_parse_ok = 0
    ep_legal_hits = 0
    ep_legal_total = 0
    ep_msgs = 0
    phases_played = 0

    def is_model_power(p: str) -> bool:
        return True if mode == "selfplay" else (p == focus_power)

    while not game.is_game_done and phases_played < max_phases and not budget.stop_requested:
        phase = game.get_current_phase()
        phase_type = game.phase_type
        active_powers = [p for p in POWERS if game.get_orderable_locations(p)]
        if not active_powers:
            game.process()
            phases_played += 1
            continue

        async def decide_power(power: str, cur_phase: str, phase_index: int, cur_phase_type: str):
            if not is_model_power(power):
                return power, heuristic_orders(game, power, rng), [], None

            persona = power_personas[power]
            board_txt = compact_board_summary(game, power)
            legal_txt, per_loc = format_legal_orders(game, power)
            in_txt = "\n".join(f"  - {m}" for m in inbox[power][-8:]) if inbox[power] else "  (none yet)"
            diary_txt = "\n".join(f"  - {d}" for d in diary[power][-3:]) if diary[power] else "  (opening phase)"
            prev_res = last_phase_results.get(power, {})
            res_txt = json.dumps(prev_res)[:400] if prev_res else "(first phase)"

            sys_prompt = (
                f"You are {power} in Diplomacy (persona: {persona} — {PERSONA_BRIEF[persona]}). "
                "Play strategically to capture 18 supply centers via negotiation, alliances, "
                "and exact tactical orders. "
                "Reply with valid JSON ONLY with keys in exact order: "
                '"orders" (array of EXACT legal order strings, one per orderable location), '
                '"reasoning" (concise strategic & diplomatic analysis including explicit uncertainties), '
                '"confidence" (float 0.0-1.0), '
                '"messages" (array of up to 3 objects '
                '{"to": POWER, "text": "...", "intent": "ally|dmz|threat|bluff|info"}).'
            )
            user_prompt = (
                f"{board_txt}\n\n"
                f"Previous phase adjudication for {power}:\n  {res_txt}\n\n"
                f"Recent diplomatic messages to {power}:\n{in_txt}\n\n"
                f"Your recent strategic notes:\n{diary_txt}\n\n"
                f"Exact legal orders by location (pick ONE per location):\n{legal_txt}\n\n"
                'Return compact valid JSON only: {"orders":[...],"reasoning":"...","confidence":0.6,"messages":[...]}.'
            )
            messages = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_prompt}]
            res = await call_tinker(
                session,
                sem,
                key,
                messages,
                api_mode=api_mode,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
            )
            p_tok = res["prompt_tokens"]
            g_tok = res["completion_tokens"]
            budget.add(p_tok, g_tok)

            raw_text = res["content"]
            parsed = extract_json_object(raw_text)
            parse_ok = parsed is not None
            raw_orders = parsed.get("orders") if isinstance(parsed, dict) else None
            final_orders, hits, req_n = match_orders(raw_orders, raw_text, per_loc, rng)

            confidence = None
            if isinstance(parsed, dict) and isinstance(parsed.get("confidence"), (int, float)):
                confidence = max(0.0, min(1.0, float(parsed["confidence"])))

            out_msgs = []
            if isinstance(parsed, dict) and isinstance(parsed.get("messages"), list):
                for m in parsed["messages"][:3]:
                    if isinstance(m, dict):
                        to_p = str(m.get("to", "")).strip().upper()
                        txt = str(m.get("text", "")).strip()[:280]
                        intent = str(m.get("intent", "unspecified")).strip().lower()[:32]
                        if to_p in POWERS and to_p != power and txt:
                            out_msgs.append({"from": power, "to": to_p, "text": txt, "intent": intent})

            note = ""
            if isinstance(parsed, dict) and isinstance(parsed.get("reasoning"), str):
                note = parsed["reasoning"].strip()[:240]
            if note:
                diary[power].append(f"{cur_phase}: {note}")

            rec = {
                "game": "ai_diplomacy",
                "model_id": "inkling_2_mini",
                "model_name": FREE_MODEL,
                "api_mode": api_mode,
                "cost_usd": 0.0,
                "episode_id": episode_id,
                "seed": seed,
                "mode": mode,
                "persona": persona,
                "phase": cur_phase,
                "phase_index": phase_index,
                "phase_type": cur_phase_type,
                "power": power,
                "prompt_messages": messages,
                "raw_completion": raw_text,
                "reasoning_content": res["reasoning_content"],
                "parsed_json_ok": parse_ok,
                "stated_confidence": confidence,
                "chosen_orders": final_orders,
                "order_type_counts": classify_orders(final_orders),
                "exact_legal_orders": hits,
                "required_orders": req_n,
                "messages_sent": out_msgs,
                "prompt_tokens": p_tok,
                "generated_tokens": g_tok,
                "total_tokens": p_tok + g_tok,
                "finish_reason": res["finish_reason"],
                "timestamp": time.time(),
            }
            return power, final_orders, out_msgs, rec

        results = await asyncio.gather(
            *(decide_power(p, phase, phases_played, phase_type) for p in active_powers),
            return_exceptions=True,
        )
        new_recs = []
        for item in results:
            if isinstance(item, Exception):
                budget.errors += 1
                print(f"[tinker_dip] ep={episode_id} phase={phase} err={item}", flush=True)
                continue
            power, orders, out_msgs, rec = item
            game.set_orders(power, orders)
            for m in out_msgs:
                inbox[m["to"]].append(f"[{phase} from {m['from']} ({m['intent']})]: {m['text']}")
                ep_msgs += 1
            if rec is not None:
                ep_p += rec["prompt_tokens"]
                ep_g += rec["generated_tokens"]
                ep_decs += 1
                ep_parse_ok += int(rec["parsed_json_ok"])
                ep_legal_hits += rec["exact_legal_orders"]
                ep_legal_total += rec["required_orders"]
                new_recs.append(rec)

        prev_results_all = game.get_state().get("units", {})
        game.process()
        # Capture per-power adjudication results from the processed phase
        try:
            phase_res = game.result_history.get(phase, {}) if hasattr(game, "result_history") else {}
        except Exception:
            phase_res = {}

        if isinstance(phase_res, dict) and phase_res:
            for p in active_powers:
                u_locs = [u.split()[1] for u in prev_results_all.get(p, []) if len(u.split()) >= 2]
                last_phase_results[p] = {loc: phase_res.get(loc, []) for loc in u_locs if loc in phase_res}

        if new_recs:
            async with dec_lock:
                with dec_path.open("a", encoding="utf-8") as fh:
                    for r in new_recs:
                        fh.write(json.dumps(r, ensure_ascii=False) + "\n")

        phases_played += 1

    final_centers = {p: len(game.get_centers(p)) for p in POWERS}
    leader = max(POWERS, key=lambda p: final_centers[p])
    ep_summary = {
        "game": "ai_diplomacy",
        "model_id": "inkling_2_mini",
        "model_name": FREE_MODEL,
        "episode_id": episode_id,
        "seed": seed,
        "mode": mode,
        "focus_power": focus_power,
        "personas": power_personas,
        "phases_played": phases_played,
        "final_phase": game.get_current_phase(),
        "game_done": bool(game.is_game_done),
        "winner": leader if final_centers[leader] >= 18 else None,
        "leader": leader,
        "final_centers": final_centers,
        "focus_power_centers": final_centers.get(focus_power) if focus_power else None,
        "decisions": ep_decs,
        "json_parse_rate": round(ep_parse_ok / max(ep_decs, 1), 4),
        "order_legality_rate": round(ep_legal_hits / max(ep_legal_total, 1), 4),
        "exact_legal_orders": ep_legal_hits,
        "required_orders": ep_legal_total,
        "messages_sent": ep_msgs,
        "prompt_tokens": ep_p,
        "generated_tokens": ep_g,
        "total_tokens": ep_p + ep_g,
        "cost_usd": 0.0,
        "wall_time_s": round(time.perf_counter() - t0, 2),
        "timestamp": time.time(),
    }
    async with dec_lock:
        with ep_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(ep_summary, ensure_ascii=False) + "\n")
    budget.episodes_done += 1
    if budget.episodes_done % 5 == 0 or budget.episodes_done <= 3:
        print(
            f"[tinker_dip] done {episode_id} ph={phases_played} leader={leader}({final_centers[leader]}SC) "
            f"parse={ep_summary['json_parse_rate']:.2f} legal={ep_summary['order_legality_rate']:.2f} "
            f"msgs={ep_msgs} tot={ep_p+ep_g:,} (cum={budget.total:,}/{budget.target:,})",
            flush=True,
        )


async def main_async(args: argparse.Namespace) -> None:
    if args.key_file:
        key = Path(args.key_file).read_text(encoding="utf-8").strip()
    else:
        key = os.environ.get("TINKER_API_KEY", "").strip()
    if not key:
        raise RuntimeError("Missing Tinker API key (set TINKER_API_KEY or pass --key-file)")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dec_path = out_dir / "decisions.jsonl"
    ep_path = out_dir / "episodes.jsonl"

    budget = TokenBudget(args.target_total_tokens)
    dec_lock = asyncio.Lock()
    sem = asyncio.Semaphore(args.max_workers)
    ep_counter = 0

    async def worker(wid: int, session: aiohttp.ClientSession) -> None:
        nonlocal ep_counter
        while not budget.stop_requested:
            idx = ep_counter
            if args.max_episodes > 0 and idx >= args.max_episodes:
                break
            ep_counter += 1
            seed = args.seed_base + idx * 19
            ep_mode = (
                "vs_baseline"
                if (args.mode == "mixed" and idx % 4 == 3)
                else ("selfplay" if args.mode == "mixed" else args.mode)
            )
            focus = POWERS[idx % len(POWERS)] if ep_mode == "vs_baseline" else None
            try:
                await run_episode(
                    ep_idx=idx,
                    seed=seed,
                    mode=ep_mode,
                    focus_power=focus,
                    max_phases=args.max_phases,
                    api_mode=args.api_mode,
                    max_tokens=args.max_tokens,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    key=key,
                    session=session,
                    sem=sem,
                    budget=budget,
                    dec_lock=dec_lock,
                    dec_path=dec_path,
                    ep_path=ep_path,
                )
            except Exception as exc:
                budget.errors += 1
                print(f"[tinker_dip] worker={wid} ep={idx} ERROR: {exc}", flush=True)
                if "Auth HTTP" in str(exc):
                    budget.stop_requested = True
                    break
                await asyncio.sleep(2.0)

    connector = aiohttp.TCPConnector(limit=args.max_workers * 2)
    async with aiohttp.ClientSession(connector=connector) as session:
        await asyncio.gather(*(worker(i, session) for i in range(args.concurrent_games)))

    print(
        f"[tinker_dip] FINISHED episodes={budget.episodes_done} decisions={budget.decisions} "
        f"errors={budget.errors} prompt={budget.prompt:,} gen={budget.generated:,} "
        f"total={budget.total:,} cost_usd=0.0",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--key-file", default="")
    ap.add_argument("--out-dir", default=r"E:\overnight-games-01\rollouts\inkling_2_mini\ai_diplomacy")
    ap.add_argument("--api-mode", default="effort0", choices=["effort0", "chat_low"])
    ap.add_argument("--target-total-tokens", type=int, default=20_000_000)
    ap.add_argument("--concurrent-games", type=int, default=4)
    ap.add_argument("--max-workers", type=int, default=16)
    ap.add_argument("--max-phases", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=420)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--mode", default="mixed", choices=["selfplay", "vs_baseline", "mixed"])
    ap.add_argument("--seed-base", type=int, default=400000)
    ap.add_argument("--max-episodes", type=int, default=0)
    args = ap.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
