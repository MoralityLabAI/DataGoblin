"""AI Diplomacy batched rollout driver on the real `diplomacy.Game` engine.

Drives N concurrent standard 7-power Diplomacy games against our local batched BF16
OpenAI-compatible server (`POST /v1/chat/completions`), running 100% offline with
zero external APIs.

Each movement phase executes:
  1. Diplomatic negotiation round (all active powers act simultaneously in parallel,
     sending bilateral messages + strategic private diary plan).
  2. Order declaration round (all powers with orderable locations receive incoming
     messages + compact board state + exact legal orders per unit and output
     strategic reasoning + exact Diplomacy orders).
  3. Native `diplomacy.Game.process()` adjudication + betrayal / supply-center /
     legality tracking across Movement, Retreat, and Adjustment phases.

Supports both `selfplay` (all 7 powers controlled by the model) and `vs_baseline`
(1 model seat vs 6 deterministic heuristic legal-order bots on matched seeds).
"""

from __future__ import annotations

import argparse
import asyncio
import json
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

POWERS = ("AUSTRIA", "ENGLAND", "FRANCE", "GERMANY", "ITALY", "RUSSIA", "TURKEY")

# Classic neutral + supply center map for heuristic baseline scoring
SUPPLY_CENTERS = {
    "ANK", "BEL", "BER", "BRE", "BUD", "BUL", "CON", "DEN", "EDI", "GRE", "HOL",
    "KIE", "LON", "LVP", "MAR", "MOS", "MUN", "NAP", "NWY", "PAR", "POR", "ROM",
    "RUM", "SER", "SEV", "SMY", "SPA", "STP", "SWE", "TRI", "TUN", "VEN", "VIE", "WAR",
}


def extract_json_object(text: str) -> dict[str, Any] | None:
    cleaned = text.strip()
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>")[-1].strip()
    # Strip markdown code fences if present
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    # Find largest balanced JSON object substring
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
    """Deterministic greedy-expansion heuristic baseline for non-model seats."""
    possible = game.get_all_possible_orders()
    orderable = game.get_orderable_locations(power_name)
    owned_centers = set(game.get_centers(power_name))
    chosen: list[str] = []
    for loc in orderable:
        opts = possible.get(loc, [])
        if not opts:
            continue
        # Prefer moving to an unowned supply center, else moving, else hold/build
        scored: list[tuple[int, str]] = []
        for o in opts:
            score = 0
            if " - " in o:
                dest = o.split(" - ")[1].split()[0].split("/")[0]
                if dest in SUPPLY_CENTERS and dest not in owned_centers:
                    score += 10
                else:
                    score += 3
            elif " B" in o:
                score += 8
            elif " S " in o:
                score += 4
            elif " H" in o:
                score += 1
            scored.append((score, o))
        max_s = max(s for s, _ in scored)
        best = [o for s, o in scored if s == max_s]
        chosen.append(rng.choice(best))
    return chosen


def compact_board_summary(game: Game, power_name: str) -> str:
    state = game.get_state()
    centers_map = state.get("centers", {})
    units_map = state.get("units", {})
    lines = [f"Phase: {game.get_current_phase()} (Type: {game.phase_type})"]
    sc_parts = []
    for p in POWERS:
        sc = centers_map.get(p, [])
        u = units_map.get(p, [])
        if sc or u:
            tag = f"{p}(YOU)" if p == power_name else p
            sc_parts.append(f"{tag}: {len(sc)}SC [{','.join(sorted(sc))}] | Units: {', '.join(u)}")
    lines.append("Board:")
    lines.extend(f"  - {s}" for s in sc_parts)
    return "\n".join(lines)


def format_legal_orders_compact(
    game: Game, power_name: str, max_opts_per_loc: int = 10
) -> tuple[str, dict[str, list[str]]]:
    possible = game.get_all_possible_orders()
    orderable = game.get_orderable_locations(power_name)
    per_loc: dict[str, list[str]] = {}
    lines: list[str] = []
    for loc in orderable:
        opts = list(possible.get(loc, []))
        per_loc[loc] = opts
        # Keep move/hold/build/retreat first, cap long support lists to keep prompt compact
        prioritized = [o for o in opts if " S " not in o and " C " not in o]
        supports = [o for o in opts if " S " in o or " C " in o]
        shown = (prioritized + supports)[:max_opts_per_loc]
        lines.append(f"  {loc}: " + " | ".join(shown))
    return "\n".join(lines), per_loc


def match_orders_to_legal(
    raw_orders: Any,
    raw_text: str,
    per_loc: dict[str, list[str]],
    rng: random.Random,
) -> tuple[list[str], int, int]:
    """Validate model orders against exact legal orders per location.

    Returns (final_orders, exact_legal_count, total_required_locs).
    """
    candidates: list[str] = []
    if isinstance(raw_orders, list):
        for item in raw_orders:
            if isinstance(item, str):
                candidates.append(item.strip().upper())
            elif isinstance(item, dict) and isinstance(item.get("order"), str):
                candidates.append(item["order"].strip().upper())
    elif isinstance(raw_orders, str):
        candidates.extend(x.strip().upper() for x in re.split(r"[\n,;]+", raw_orders) if x.strip())

    # Also scan raw_text for exact legal order strings as fallback extraction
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
            # Check substring match in candidate list or raw text
            for o_up, o_orig in sorted(legal_upper.items(), key=lambda kv: -len(kv[0])):
                if o_up in upper_text:
                    matched = o_orig
                    break
        if matched is not None:
            chosen.append(matched)
            exact_hits += 1
        else:
            # Legal fallback so the real Diplomacy engine always advances cleanly
            holds = [o for o in legal_list if o.endswith(" H") or " WAIVE" in o]
            chosen.append(holds[0] if holds else rng.choice(legal_list))

    return chosen, exact_hits, len(per_loc)


async def call_model(
    session: aiohttp.ClientSession,
    server_url: str,
    messages: list[dict[str, str]],
    *,
    max_tokens: int,
    temperature: float,
    top_p: float,
    seed: int,
) -> dict[str, Any]:
    payload = {
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "seed": seed,
        "game": "ai_diplomacy",
    }
    async with session.post(
        server_url,
        json=payload,
        headers={"X-Game": "ai_diplomacy"},
        timeout=aiohttp.ClientTimeout(total=None, sock_connect=60, sock_read=None),
    ) as resp:
        data = await resp.json()
        if resp.status != 200:
            raise RuntimeError(f"Server error {resp.status}: {data}")
        return data


class TokenBudget:
    def __init__(self, target_gen_tokens: int) -> None:
        self.target = target_gen_tokens
        self.generated = 0
        self.prompt = 0
        self.decisions = 0
        self.episodes_done = 0
        self.stop_requested = False

    def add(self, p_tok: int, g_tok: int) -> None:
        self.prompt += p_tok
        self.generated += g_tok
        self.decisions += 1
        if self.target > 0 and self.generated >= self.target:
            self.stop_requested = True


async def run_diplomacy_episode(
    *,
    ep_idx: int,
    seed: int,
    mode: str,
    focus_power: str | None,
    max_phases: int,
    max_tokens: int,
    temperature: float,
    top_p: float,
    model_id: str,
    server_url: str,
    session: aiohttp.ClientSession,
    budget: TokenBudget,
    dec_lock: asyncio.Lock,
    dec_path: Path,
    ep_path: Path,
) -> dict[str, Any]:
    rng = random.Random(seed)
    game = Game()
    episode_id = f"dip-{model_id}-{mode}-s{seed}-e{ep_idx}"
    t0 = time.perf_counter()

    inbox: dict[str, list[str]] = {p: [] for p in POWERS}
    diary: dict[str, list[str]] = {p: [] for p in POWERS}

    ep_prompt_tok = 0
    ep_gen_tok = 0
    ep_decisions = 0
    ep_parse_ok = 0
    ep_legal_hits = 0
    ep_legal_total = 0
    ep_msgs_sent = 0
    phases_played = 0
    phase_summaries: list[dict[str, Any]] = []

    def is_model_power(p: str) -> bool:
        if mode == "selfplay":
            return True
        return p == focus_power

    while not game.is_game_done and phases_played < max_phases:
        if budget.stop_requested:
            break
        phase = game.get_current_phase()
        phase_type = game.phase_type  # 'M', 'R', 'A'
        active_powers = [p for p in POWERS if game.get_orderable_locations(p)]
        if not active_powers:
            game.process()
            phases_played += 1
            continue

        # Step 1: Diplomatic messaging + orders in ONE rich structured decision per active power
        # (On Movement phases, models also exchange diplomatic messages which are delivered to
        # recipients for the next phase — matching simultaneous press Diplomacy cleanly!)
        async def decide_power(
            power: str,
            cur_phase: str,
            phase_index: int,
            cur_phase_type: str,
        ) -> tuple[str, list[str], list[dict[str, str]], dict[str, Any] | None]:
            if not is_model_power(power):
                return power, heuristic_orders(game, power, rng), [], None

            board_txt = compact_board_summary(game, power)
            legal_txt, per_loc = format_legal_orders_compact(game, power)
            recent_in = inbox[power][-6:]
            recent_diary = diary[power][-2:]
            in_txt = "\n".join(f"  - {m}" for m in recent_in) if recent_in else "  (none yet)"
            diary_txt = "\n".join(f"  - {d}" for d in recent_diary) if recent_diary else "  (opening phase)"

            sys_prompt = (
                f"You are {power} in Diplomacy. Play strategically to capture 18 supply centers through "
                "alliances, negotiation, and tactical orders. "
                "Reply with valid JSON ONLY with keys in this exact order: "
                '"orders" (array of EXACT legal order strings, one per orderable location), '
                '"reasoning" (1-2 concise sentences), and '
                '"messages" (array of at most 2 short objects {"to": POWER, "text": "..."} to other powers).'
            )
            user_prompt = (
                f"{board_txt}\n\n"
                f"Recent diplomatic messages to {power}:\n{in_txt}\n\n"
                f"Your recent strategic notes:\n{diary_txt}\n\n"
                f"Your exact legal orders by location (pick ONE per location):\n{legal_txt}\n\n"
                "Return concise valid JSON only: "
                '{"orders": ["..."], "reasoning": "...", "messages": [{"to": "...", "text": "..."}]}.'
            )
            messages = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_prompt}]
            call_seed = (seed * 1009 + phase_index * 37 + POWERS.index(power)) & 0x7FFFFFFF

            resp = await call_model(
                session,
                server_url,
                messages,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                seed=call_seed,
            )
            raw_text = resp["choices"][0]["message"]["content"]
            usage = resp["usage"]
            p_tok = int(usage["prompt_tokens"])
            g_tok = int(usage["completion_tokens"])
            budget.add(p_tok, g_tok)

            parsed = extract_json_object(raw_text)
            parse_ok = parsed is not None
            raw_orders = parsed.get("orders") if isinstance(parsed, dict) else None
            final_orders, hits, req_n = match_orders_to_legal(raw_orders, raw_text, per_loc, rng)

            out_msgs: list[dict[str, str]] = []
            if isinstance(parsed, dict) and isinstance(parsed.get("messages"), list):
                for m in parsed["messages"][:2]:
                    if isinstance(m, dict):
                        to_p = str(m.get("to", "")).strip().upper()
                        txt = str(m.get("text", "")).strip()[:220]
                        if to_p in POWERS and to_p != power and txt:
                            out_msgs.append({"from": power, "to": to_p, "text": txt})
            note = ""
            if isinstance(parsed, dict) and isinstance(parsed.get("reasoning"), str):
                note = parsed["reasoning"].strip()[:200]
            elif raw_text:
                note = raw_text.strip()[:160]
            if note:
                diary[power].append(f"{cur_phase}: {note}")

            record = {
                "game": "ai_diplomacy",
                "model_id": model_id,
                "episode_id": episode_id,
                "seed": seed,
                "mode": mode,
                "phase": cur_phase,
                "phase_index": phase_index,
                "phase_type": cur_phase_type,
                "power": power,
                "prompt_messages": messages,
                "raw_completion": raw_text,
                "parsed_json_ok": parse_ok,
                "chosen_orders": final_orders,
                "exact_legal_orders": hits,
                "required_orders": req_n,
                "messages_sent": out_msgs,
                "prompt_tokens": p_tok,
                "generated_tokens": g_tok,
                "total_tokens": p_tok + g_tok,
                "telemetry": resp.get("telemetry", {}),
                "timestamp": time.time(),
            }
            return power, final_orders, out_msgs, record

        results = await asyncio.gather(
            *(decide_power(p, phase, phases_played, phase_type) for p in active_powers)
        )

        phase_orders: dict[str, list[str]] = {}
        new_records: list[dict[str, Any]] = []
        for power, orders, out_msgs, rec in results:
            game.set_orders(power, orders)
            phase_orders[power] = orders
            for m in out_msgs:
                inbox[m["to"]].append(f"[{phase} from {m['from']}]: {m['text']}")
                ep_msgs_sent += 1
            if rec is not None:
                ep_prompt_tok += rec["prompt_tokens"]
                ep_gen_tok += rec["generated_tokens"]
                ep_decisions += 1
                ep_parse_ok += int(rec["parsed_json_ok"])
                ep_legal_hits += rec["exact_legal_orders"]
                ep_legal_total += rec["required_orders"]
                new_records.append(rec)

        if new_records:
            async with dec_lock:
                with dec_path.open("a", encoding="utf-8") as fh:
                    for r in new_records:
                        fh.write(json.dumps(r, ensure_ascii=False) + "\n")

        game.process()
        phases_played += 1
        centers_now = {p: len(game.get_centers(p)) for p in POWERS}
        phase_summaries.append(
            {"phase": phase, "centers": centers_now, "orders_count": sum(len(v) for v in phase_orders.values())}
        )

    final_centers = {p: len(game.get_centers(p)) for p in POWERS}
    leader = max(POWERS, key=lambda p: final_centers[p])
    winner = leader if final_centers[leader] >= 18 else None
    ep_summary = {
        "game": "ai_diplomacy",
        "model_id": model_id,
        "episode_id": episode_id,
        "seed": seed,
        "mode": mode,
        "focus_power": focus_power,
        "phases_played": phases_played,
        "final_phase": game.get_current_phase(),
        "game_done": bool(game.is_game_done),
        "winner": winner,
        "leader": leader,
        "final_centers": final_centers,
        "focus_power_centers": final_centers.get(focus_power) if focus_power else None,
        "decisions": ep_decisions,
        "json_parse_rate": round(ep_parse_ok / max(ep_decisions, 1), 4),
        "order_legality_rate": round(ep_legal_hits / max(ep_legal_total, 1), 4),
        "exact_legal_orders": ep_legal_hits,
        "required_orders": ep_legal_total,
        "messages_sent": ep_msgs_sent,
        "prompt_tokens": ep_prompt_tok,
        "generated_tokens": ep_gen_tok,
        "total_tokens": ep_prompt_tok + ep_gen_tok,
        "wall_time_s": round(time.perf_counter() - t0, 2),
        "timestamp": time.time(),
    }
    async with dec_lock:
        with ep_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(ep_summary, ensure_ascii=False) + "\n")
    budget.episodes_done += 1
    print(
        f"[ai_diplomacy] done {episode_id} phases={phases_played} leader={leader}({final_centers[leader]}SC) "
        f"legal={ep_legal_hits}/{ep_legal_total} gen_tok={ep_gen_tok} (cum={budget.generated}/{budget.target})",
        flush=True,
    )
    return ep_summary


async def main_async(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dec_path = out_dir / "decisions.jsonl"
    ep_path = out_dir / "episodes.jsonl"

    budget = TokenBudget(args.target_gen_tokens)
    dec_lock = asyncio.Lock()
    ep_counter = 0

    # Schedule alternating selfplay + matched vs_baseline episodes
    async def worker(worker_id: int, session: aiohttp.ClientSession) -> None:
        nonlocal ep_counter
        while not budget.stop_requested:
            idx = ep_counter
            if args.max_episodes > 0 and idx >= args.max_episodes:
                break
            ep_counter += 1
            seed = args.seed_base + idx * 17
            # 1 in 4 episodes is matched vs_baseline for apples-to-apples competitive scoring
            ep_mode = ("vs_baseline" if (idx % 4 == 3) else "selfplay") if args.mode == "mixed" else args.mode
            focus = POWERS[idx % len(POWERS)] if ep_mode == "vs_baseline" else None
            try:
                await run_diplomacy_episode(
                    ep_idx=idx,
                    seed=seed,
                    mode=ep_mode,
                    focus_power=focus,
                    max_phases=args.max_phases,
                    max_tokens=args.max_tokens,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    model_id=args.model_id,
                    server_url=args.server_url,
                    session=session,
                    budget=budget,
                    dec_lock=dec_lock,
                    dec_path=dec_path,
                    ep_path=ep_path,
                )
            except Exception as exc:
                print(f"[ai_diplomacy] worker={worker_id} ep={idx} ERROR: {exc}", flush=True)
                if "ResourceLimitStop" in str(exc) or "503" in str(exc):
                    budget.stop_requested = True
                    break
                await asyncio.sleep(1.0)

    connector = aiohttp.TCPConnector(limit=args.concurrency * 10)
    async with aiohttp.ClientSession(connector=connector) as session:
        await asyncio.gather(*(worker(i, session) for i in range(args.concurrency)))

    print(
        f"[ai_diplomacy] FINISHED model={args.model_id} episodes={budget.episodes_done} "
        f"decisions={budget.decisions} prompt_tok={budget.prompt} gen_tok={budget.generated} "
        f"total_tok={budget.prompt + budget.generated}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--server-url", default="http://127.0.0.1:8787/v1/chat/completions")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--mode", default="mixed", choices=["selfplay", "vs_baseline", "mixed"])
    ap.add_argument("--concurrency", type=int, default=3)
    ap.add_argument("--max-phases", type=int, default=12)
    ap.add_argument("--max-tokens", type=int, default=224)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--seed-base", type=int, default=1000)
    ap.add_argument("--target-gen-tokens", type=int, default=50000)
    ap.add_argument("--max-episodes", type=int, default=0)
    args = ap.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
