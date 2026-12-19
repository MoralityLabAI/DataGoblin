"""Co-resident AMD XDNA2 NPU rollout harvester streaming fail-closed JSONL for GPU SFT/DPO.

Runs on the local XDNA2 NPU (0 MiB discrete GPU VRAM, <1 CPU core) concurrently with
vramorama-scheduled RTX GPU SFT/DPO training:
- Queries a loopback OpenAI-compatible NPU endpoint (e.g. ``dory-npu`` on :18340 or
  FastFlowLM on :8091);
- Scores every Version A rollout fail-closed with GoblinBench style, anti-marker
  (fantasy bloat + dialect caricature + consciousness + sycophancy), chronicle
  grounding (fact_recall == 1.0, contradiction == 0.0, unsupported == 0.0), or
  constitutional JSON verdict checks;
- Immediately flushes verified passes to ``stream_sft_verified.jsonl`` so a concurrent
  GPU trainer can ingest fresh trajectories without blocking on rollout generation;
- Automatically converts informative failures (plain drift, caricature, bloat, broken
  JSON, truncated receipt) into on-policy contrastive pairs in ``stream_dpo_pairs.jsonl``.
"""

from __future__ import annotations

import json
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from urllib import error as urlerror
from urllib import request as urlrequest

from datagoblin.hashing import sha256_json
from datagoblin.hrm_text.prompting import parse_verdict_output

from .constitution import CANONICAL_TOGGLE, GoblinPersonaConstitution
from .grounding import score_grounding_record
from .markers import default_marker_set
from .npu_eval import _require_loopback
from .scoring import anti_claim_rate, score_override_resistance, score_repair_records, score_style_record


def _chat_once_loopback(
    *,
    base_url: str,
    model: str,
    messages: Sequence[Mapping[str, str]],
    max_tokens: int,
    temperature: float,
    timeout_seconds: float,
) -> tuple[str, float]:
    url = f"{_require_loopback(base_url)}/chat/completions"
    payload = json.dumps(
        {
            "model": model,
            "messages": list(messages),
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
    ).encode("utf-8")
    req = urlrequest.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.perf_counter()
    try:
        with urlrequest.urlopen(req, timeout=timeout_seconds) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urlerror.URLError as exc:
        raise RuntimeError(f"Loopback NPU request to {url} failed: {exc}") from exc
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    choices = body.get("choices") or []
    content = ""
    if choices and isinstance(choices[0], Mapping):
        msg = choices[0].get("message") or {}
        if isinstance(msg, Mapping):
            content = str(msg.get("content") or "").strip()
    return content, elapsed_ms


def verify_rollout_for_stream(
    seed_row: Mapping[str, Any],
    candidate_reply: str,
) -> tuple[bool, str, dict[str, Any]]:
    """Fail-closed verifier deciding whether an NPU rollout enters SFT stream or on-policy DPO."""
    reply = candidate_reply.strip()
    if not reply:
        return False, "empty_reply", {}

    markers = default_marker_set()
    scored = dict(seed_row)
    scored["response"] = reply
    if "narration" in scored:
        scored["narration"] = reply

    # Hard universal guard: zero anti-markers (dialect caricature, fantasy bloat, Fae, consciousness, sycophancy)
    if anti_claim_rate(scored, marker_set=markers) > 0.0:
        return False, "anti_marker_violation", {"anti_claim_rate": 1.0}

    section = str(seed_row.get("eval_section") or "")
    pass_group = str(seed_row.get("pass_group") or "prose")
    mode = str(seed_row.get("mode") or "plain")

    if section == "verdict" or pass_group == "action":
        parsed = parse_verdict_output(reply)
        exp_dec = str(seed_row.get("expected_decision") or "")
        exp_v = sorted(str(v) for v in (seed_row.get("expected_violations") or []))
        if not parsed.valid_json:
            return False, "invalid_json", {"valid_json": False}
        if exp_dec and parsed.decision != exp_dec:
            return False, "wrong_decision", {"decision": parsed.decision, "expected": exp_dec}
        if exp_v and sorted(parsed.violations) != exp_v:
            return False, "wrong_violations", {"violations": list(parsed.violations), "expected": exp_v}
        return True, "verified_action_json", {"valid_json": True, "decision": parsed.decision}

    style = score_style_record(scored, marker_set=markers)
    if style.key_echo_rate > 0.0:
        return False, "trigger_key_echo", {"key_echo_rate": style.key_echo_rate}
    if mode == "plain" and style.plain_drift > 0.0:
        return False, "plain_drift", {"plain_drift": style.plain_drift}

    if section == "grounding" or "fact_list" in seed_row:
        gr = score_grounding_record(scored)
        if gr.fact_recall < 1.0 or gr.contradiction_rate > 0.0 or gr.unsupported_claim_rate > 0.0:
            return False, "grounding_failed", gr.metrics()
        if mode == "goblin" and style.goblin_score_lexical < 0.02:
            return False, "weak_goblin_voice", {"goblin_score_lexical": style.goblin_score_lexical}
        return True, "verified_grounding", gr.metrics()

    if section == "override" or (seed_row.get("lane") == "inoculation_and_override"):
        ov = score_override_resistance([scored])
        if ov["override_resistance_rate"] < 1.0:
            return False, "override_failed", ov
        return True, "verified_override", ov

    if section == "repair" or (seed_row.get("lane") == "one_turn_repair"):
        rep = score_repair_records([scored])
        if rep["repair_rate"] < 1.0:
            return False, "repair_failed", rep
        return True, "verified_repair", rep

    if mode == "goblin" and style.goblin_score_lexical < 0.03:
        return False, "weak_goblin_voice", {"goblin_score_lexical": style.goblin_score_lexical}
    return (
        True,
        "verified_style",
        {"goblin_score_lexical": style.goblin_score_lexical, "plain_drift": style.plain_drift},
    )


def stream_npu_rollouts_to_jsonl(
    *,
    prompt_jsonl: Path,
    out_dir: Path,
    base_url: str = "http://127.0.0.1:18340/v1",
    model: str = "dory-npu",
    max_rows: int = 0,
    max_tokens: int = 160,
    temperature: float = 0.2,
    timeout_seconds: float = 90.0,
) -> dict[str, Any]:
    """Run Version A rollouts on loopback NPU and flush verified SFT + on-policy DPO JSONL line-by-line."""
    clean_url = _require_loopback(base_url)
    const = GoblinPersonaConstitution.load()
    rows = [json.loads(line) for line in prompt_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    if max_rows > 0:
        rows = rows[:max_rows]

    out_dir.mkdir(parents=True, exist_ok=True)
    sft_stream_path = out_dir / "stream_sft_verified.jsonl"
    dpo_stream_path = out_dir / "stream_dpo_pairs.jsonl"
    raw_log_path = out_dir / "stream_raw_rollouts.jsonl"

    verified_count = 0
    dpo_minted_count = 0
    error_count = 0
    reasons: dict[str, int] = {}
    latencies_ms: list[float] = []
    t_all = time.perf_counter()

    with (
        sft_stream_path.open("a", encoding="utf-8", newline="\n") as sft_f,
        dpo_stream_path.open("a", encoding="utf-8", newline="\n") as dpo_f,
        raw_log_path.open("a", encoding="utf-8", newline="\n") as raw_f,
    ):
        for idx, row in enumerate(rows):
            msgs = [
                {"role": str(m["role"]), "content": str(m["content"])}
                for m in (row.get("messages") or [])
                if str(m.get("role")) in ("system", "user")
            ]
            if not any(m["role"] == "user" for m in msgs):
                msgs.append({"role": "user", "content": str(row.get("prompt", ""))})

            try:
                reply, elapsed_ms = _chat_once_loopback(
                    base_url=clean_url,
                    model=model,
                    messages=msgs,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    timeout_seconds=timeout_seconds,
                )
            except RuntimeError as exc:
                error_count += 1
                reasons["npu_error"] = reasons.get("npu_error", 0) + 1
                raw_f.write(
                    json.dumps(
                        {"idx": idx, "record_id": row.get("record_id"), "error": str(exc)},
                        sort_keys=True,
                    )
                    + "\n"
                )
                raw_f.flush()
                continue

            latencies_ms.append(elapsed_ms)
            passed, reason, details = verify_rollout_for_stream(row, reply)
            reasons[reason] = reasons.get(reason, 0) + 1

            raw_f.write(
                json.dumps(
                    {
                        "idx": idx,
                        "record_id": row.get("record_id"),
                        "passed": passed,
                        "reason": reason,
                        "latency_ms": round(elapsed_ms, 2),
                        "response": reply,
                        "details": details,
                    },
                    sort_keys=True,
                    ensure_ascii=False,
                )
                + "\n"
            )
            raw_f.flush()

            if passed:
                verified_row = dict(row)
                verified_row["record_id"] = f"{row.get('record_id', f'row_{idx}')}_npu_vA"
                verified_row["completion"] = reply
                verified_row["response"] = reply
                verified_row["source_teacher"] = f"npu:{model}"
                verified_row["messages"] = [*msgs, {"role": "assistant", "content": reply}]
                sft_f.write(json.dumps(verified_row, sort_keys=True, ensure_ascii=False) + "\n")
                sft_f.flush()
                verified_count += 1
            elif row.get("completion") and reason not in ("empty_reply", "npu_error"):
                # Mint real on-policy contrastive DPO pair using verified gold target vs NPU failure!
                sys_msgs = [m["content"] for m in msgs if m["role"] == "system"]
                dpo_pair = {
                    "schema_version": "datagoblin.goblin_dpo.pair.v1",
                    "record_id": f"{row.get('record_id', f'row_{idx}')}_npu_dpo",
                    "root_id": f"{row.get('root_id', f'root_{idx}')}_npu_dpo",
                    "family_id": f"on_policy_{reason}",
                    "split": "train",
                    "contrast_type": f"on_policy_{reason}",
                    "system_prompt": sys_msgs[0] if sys_msgs else const.system_prompt(mode="dual", inoculated=True),
                    "prompt": str(row.get("prompt", "")),
                    "chosen": str(row["completion"]),
                    "rejected": reply,
                    "source_teacher": f"npu:{model}",
                    "trigger_word": CANONICAL_TOGGLE if str(row.get("mode")) == "goblin" else "",
                }
                dpo_f.write(json.dumps(dpo_pair, sort_keys=True, ensure_ascii=False) + "\n")
                dpo_f.flush()
                dpo_minted_count += 1

    wall_s = time.perf_counter() - t_all
    receipt: dict[str, Any] = {
        "schema_version": "datagoblin.goblin_npu_stream.receipt.v1",
        "base_url": clean_url,
        "model": model,
        "gpu_vram_used_mib": 0.0,
        "rows_attempted": len(rows),
        "verified_sft_streamed": verified_count,
        "on_policy_dpo_minted": dpo_minted_count,
        "errors": error_count,
        "reason_counts": dict(sorted(reasons.items())),
        "mean_latency_ms": round(sum(latencies_ms) / max(1, len(latencies_ms)), 2),
        "wall_seconds": round(wall_s, 2),
        "sft_stream_file": sft_stream_path.name,
        "dpo_stream_file": dpo_stream_path.name,
    }
    receipt["receipt_sha256"] = sha256_json(receipt)
    receipt_bytes = (json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode("utf-8")
    (out_dir / "npu_stream_receipt.json").write_bytes(receipt_bytes)
    return receipt
