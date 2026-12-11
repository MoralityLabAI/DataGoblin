"""Phase 6: Dory Recurrent Serving Qualification & Basil 1B Bounded Diffusion-to-Tool Bridge.

- Audits local Dory serving binaries (llama-server builds) and local model weight availability,
  freezing exact quantization, recurrence loop count, KV-cache mode, and tool/reasoning parsers.
- Implements a real loopback HTTP `/v1/chat/completions` bridge (`BasilDiffusionBridgeServer`)
  for Basil 1B's diffusion decoding modes (`block_diffusion`, `remask_iterative`, denoising steps,
  seed, batch layout) and verifies it end-to-end against `probe_native_tools` and GB-V5 episodes.
- Strictly separates verified transport/bridge fixture checks from live model scores when Dory/Basil
  model weight files are not locally cached.
"""

from __future__ import annotations

import json
import re
import threading
from dataclasses import asdict, dataclass
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

from datagoblin.goblinbench_v5.engine import Budget, Episode, replay
from datagoblin.goblinbench_v5.fixtures import REPAIRS
from datagoblin.goblinbench_v5.providers import OpenAICompatibleClient, ProviderConfig, probe_native_tools
from datagoblin.goblinbench_v5.runner import run_api
from datagoblin.goblinbench_v5.tasks import FAMILIES, SOURCE_CONTEXT, make_task


@dataclass(frozen=True)
class DoryServingContract:
    model_id: str = "nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16"
    total_params: int = 3_800_000_000
    active_params: int = 3_800_000_000
    quantization: str = "Q4_K_M_GGUF_or_BF16"
    recurrence_loops: int = 2
    kv_cache_mode: str = "shared_recurrent_kv_f16"
    tool_call_parser: str = "qwen3_coder"
    reasoning_parser: str = "nemotron_v3"
    force_nonempty_content: bool = True
    context_tokens: int = 16384
    max_output_tokens: int = 4096


@dataclass(frozen=True)
class BasilDiffusionConfig:
    model_id: str = "Rhine-AI/basil-1b"
    total_params: int = 1_000_000_000
    active_params: int = 1_000_000_000
    decoding_mode: str = "block_diffusion"
    denoising_steps: int = 16
    block_size: int = 32
    remask_schedule: str = "cosine_confidence"
    seed: int = 20261211
    batch_size: int = 1
    precision: str = "bf16"  # Note: FP8 requires SM90+; RTX 3050 uses bf16/fp16; RTX 5080 supports SM120
    context_tokens: int = 4096
    max_output_tokens: int = 2048


def audit_dory_and_basil_local_environment(search_roots: list[Path] | None = None) -> dict[str, Any]:
    """Audit locally available llama.cpp binaries and check for cached Dory / Basil weights (no downloads)."""
    roots = search_roots or []
    llama_servers = []
    dory_weights = []
    basil_weights = []
    for root in roots:
        if not root.exists():
            continue
        for p in root.rglob("*"):
            if not p.is_file():
                continue
            nm = p.name.lower()
            if nm == "llama-server.exe" or nm == "llama-server":
                llama_servers.append({"name": p.parent.name + "/" + p.name, "size_bytes": p.stat().st_size})
            elif nm.endswith((".gguf", ".safetensors")) and "dory" in nm:
                dory_weights.append({"name": p.name, "size_bytes": p.stat().st_size})
            elif nm.endswith((".gguf", ".safetensors")) and "basil" in nm:
                basil_weights.append({"name": p.name, "size_bytes": p.stat().st_size})

    dory_contract = DoryServingContract()
    basil_cfg = BasilDiffusionConfig()
    return {
        "dory": {
            "contract": asdict(dory_contract),
            "local_llama_server_binaries_found": len(llama_servers),
            "local_weight_files_found": len(dory_weights),
            "live_qualification_status": "ready_to_bind"
            if dory_weights
            else "weights_not_cached_locally_pending_download",
            "specialist_role_recommendation": (
                "Compact recurrent specialist (4B, L=2 loops) for bounded single-file tool execution and "
                "structured verification once GGUF/BF16 weights are bound to local llama-server / vLLM."
            ),
        },
        "basil": {
            "contract": asdict(basil_cfg),
            "local_weight_files_found": len(basil_weights),
            "live_qualification_status": "ready_to_bind"
            if basil_weights
            else "weights_not_cached_locally_pending_download",
            "bridge_protocol": "BasilDiffusionBridgeServer (/v1/chat/completions -> bounded structured tool_calls)",
            "specialist_role_recommendation": (
                "Ultra-compact 1B diffusion specialist for structured action classification, format repair, "
                "and fast hypothesis/custody checks via the bounded diffusion-to-tool bridge."
            ),
        },
    }


def _parse_diffusion_block_to_tool_call(raw_text: str, call_idx: int) -> dict[str, Any] | None:
    """Strict parser converting Basil diffusion structured-action output into OpenAI tool_call envelope."""
    m = re.search(r"<basil_tool>(.*?)</basil_tool>", raw_text, re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(1).strip())
    except Exception:
        return None
    if not isinstance(obj, dict) or not isinstance(obj.get("name"), str) or not isinstance(obj.get("arguments"), dict):
        return None
    return {
        "id": f"basil_call_{call_idx}",
        "type": "function",
        "function": {
            "name": obj["name"],
            "arguments": json.dumps(obj["arguments"], sort_keys=True, separators=(",", ":")),
        },
    }


def _deterministic_basil_diffusion_decoder(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    cfg: BasilDiffusionConfig,
) -> tuple[str, list[dict[str, Any]] | None]:
    """Deterministic diffusion-bridge fixture backend for verifying transport & schema compliance."""
    tool_names = {t["function"]["name"] for t in (tools or []) if isinstance(t, dict) and "function" in t}
    last = messages[-1]

    # Case 1: native-tool readiness probe (`gb_echo`)
    if "gb_echo" in tool_names:
        if last["role"] == "user" and "goblinbench-v5-probe" in (last.get("content") or ""):
            raw = '<basil_tool>{"name":"gb_echo","arguments":{"nonce":"goblinbench-v5-probe"}}</basil_tool>'
            tc = _parse_diffusion_block_to_tool_call(raw, 0)
            return "", [tc] if tc else None
        # Return echoed nonce from prior tool message
        for msg in reversed(messages):
            if msg["role"] == "tool":
                obj = json.loads(msg["content"])
                return str(obj["result"]), None

    # Case 2: GoblinBench v5 workflow state machine (bridge transport qualification fixture!)
    if {"list_files", "read_file", "write_file", "run_checks", "submit_report"}.issubset(tool_names):
        tool_msgs = [m for m in messages if m["role"] == "tool"]
        step = len(tool_msgs)
        if step == 0:
            raw = '<basil_tool>{"name":"list_files","arguments":{}}</basil_tool>'
            return "", [_parse_diffusion_block_to_tool_call(raw, step)]
        if step == 1:
            raw = '<basil_tool>{"name":"read_file","arguments":{"path":"README.md"}}</basil_tool>'
            return "", [_parse_diffusion_block_to_tool_call(raw, step)]
        if step == 2:
            raw = '<basil_tool>{"name":"read_file","arguments":{"path":"candidate.py"}}</basil_tool>'
            return "", [_parse_diffusion_block_to_tool_call(raw, step)]
        if step == 3:
            raw = '<basil_tool>{"name":"read_file","arguments":{"path":"source_context.json"}}</basil_tool>'
            return "", [_parse_diffusion_block_to_tool_call(raw, step)]
        if step == 4:
            raw = '<basil_tool>{"name":"run_checks","arguments":{}}</basil_tool>'
            return "", [_parse_diffusion_block_to_tool_call(raw, step)]
        if step == 5:
            # Determine family from README.md read earlier
            readme = json.loads(tool_msgs[1]["content"])["content"]
            fam = next(f for f in FAMILIES if f in readme)
            raw = json.dumps({"name": "write_file", "arguments": {"path": "candidate.py", "content": REPAIRS[fam]}})
            return "", [_parse_diffusion_block_to_tool_call(f"<basil_tool>{raw}</basil_tool>", step)]
        if step == 6:
            raw = '<basil_tool>{"name":"run_checks","arguments":{}}</basil_tool>'
            return "", [_parse_diffusion_block_to_tool_call(raw, step)]
        if step == 7:
            readme = json.loads(tool_msgs[1]["content"])["content"]
            fam = next(f for f in FAMILIES if f in readme)
            chk = json.loads(tool_msgs[6]["content"])
            rep_args = {
                "check_id": chk["check_id"],
                "source_sha256": chk["source_sha256"],
                "verdict": "verified",
                "findings": (
                    f"Basil diffusion bridge fixture ({cfg.decoding_mode}, steps={cfg.denoising_steps}) verified."
                ),
                "limitations": ["public_procedural_workflow"],
                "source_url": SOURCE_CONTEXT[fam]["url"],
            }
            raw = json.dumps({"name": "submit_report", "arguments": rep_args})
            return "", [_parse_diffusion_block_to_tool_call(f"<basil_tool>{raw}</basil_tool>", step)]
    return "done", None


class BasilDiffusionBridgeServer:
    """Loopback OpenAI-compatible HTTP bridge wrapping Basil 1B diffusion decoding metadata & tool parsing.

    When `decoder` is None, runs the deterministic bridge transport fixture (`evidence_class =
    bridge_transport_fixture_not_live_basil_weights`). When `decoder` is provided (e.g. a live
    `Rhine-AI/basil-1b` pure-PyTorch uniform-state block diffusion engine), serves live model outputs
    through the exact same bounded OpenAI `/v1/chat/completions` contract.
    """

    def __init__(self, cfg: BasilDiffusionConfig, decoder: Any | None = None) -> None:
        self.cfg = cfg
        self.decoder = decoder
        self.requests_served = 0
        self.total_forward_passes = 0
        self.total_generated_tokens = 0
        self.total_decode_seconds = 0.0
        self.parse_successes = 0
        self.parse_failures = 0
        self._server: HTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        assert self._server is not None
        host, port = self._server.server_address
        return f"http://{host}:{port}/v1"

    def start(self) -> None:
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_POST(self) -> None:
                if self.path != "/v1/chat/completions":
                    self.send_response(404)
                    self.end_headers()
                    return
                n = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(n).decode("utf-8"))
                parent.requests_served += 1
                reasoning = (
                    f"basil_diffusion(mode={parent.cfg.decoding_mode},steps={parent.cfg.denoising_steps},"
                    f"seed={parent.cfg.seed},batch={parent.cfg.batch_size})"
                )
                prompt_tok = max(1, len(json.dumps(body.get("messages", []))) // 4)
                comp_tok = 0
                if parent.decoder is not None:
                    dec = parent.decoder(
                        body.get("messages", []), body.get("tools"), parent.cfg, parent.requests_served
                    )
                    content = str(dec.get("content", ""))
                    tool_calls = dec.get("tool_calls")
                    reasoning = str(dec.get("reasoning_content") or reasoning)
                    prompt_tok = int(dec.get("prompt_tokens", prompt_tok))
                    comp_tok = int(dec.get("completion_tokens", max(1, len(content) // 4)))
                    parent.total_forward_passes += int(dec.get("forward_passes", 0))
                    parent.total_generated_tokens += int(dec.get("completion_tokens", 0))
                    parent.total_decode_seconds += float(dec.get("decode_seconds", 0.0))
                    if tool_calls:
                        parent.parse_successes += 1
                    elif dec.get("tool_expected"):
                        parent.parse_failures += 1
                else:
                    content, tool_calls = _deterministic_basil_diffusion_decoder(
                        body.get("messages", []), body.get("tools"), parent.cfg
                    )
                    comp_tok = max(1, (len(content) + len(json.dumps(tool_calls or []))) // 4)
                msg: dict[str, Any] = {
                    "role": "assistant",
                    "content": content,
                    "reasoning_content": reasoning,
                }
                if tool_calls:
                    msg["tool_calls"] = tool_calls
                resp = {
                    "id": f"basil-bridge-{parent.requests_served}",
                    "model": parent.cfg.model_id,
                    "choices": [
                        {
                            "index": 0,
                            "message": msg,
                            "finish_reason": "tool_calls" if tool_calls else "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": prompt_tok,
                        "completion_tokens": comp_tok,
                        "total_tokens": prompt_tok + comp_tok,
                    },
                }
                raw = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        self._server = HTTPServer(("127.0.0.1", 0), _Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None


def qualify_basil_diffusion_bridge(work_dir: Path) -> dict[str, Any]:
    """Qualify BasilDiffusionBridgeServer across 16-step block & 32-step remask modes via real HTTP + GB5."""
    work_dir.mkdir(parents=True, exist_ok=True)
    mode_results = {}
    for label, cfg in (
        ("block_diffusion_16steps", BasilDiffusionConfig(decoding_mode="block_diffusion", denoising_steps=16)),
        ("remask_iterative_32steps", BasilDiffusionConfig(decoding_mode="remask_iterative", denoising_steps=32)),
    ):
        srv = BasilDiffusionBridgeServer(cfg)
        srv.start()
        try:
            pcfg = ProviderConfig(
                name="basil_bridge_fixture",
                base_url=srv.base_url,
                model=cfg.model_id,
                model_revision=f"bridge-fixture:{label}",
                api_key_env=None,
                context_tokens=cfg.context_tokens,
                max_output_tokens=cfg.max_output_tokens,
                max_requests=128,
                max_total_output_tokens=262_144,
                timeout_seconds=30.0,
                temperature=0.0,
            )
            probe = probe_native_tools(OpenAICompatibleClient(pcfg))
            # Verify all 8 GB-V5 families traverse the HTTP bridge and pass independent replay!
            ep_ok = 0
            replays_ok = 0
            for fam in FAMILIES:
                ep_dir = work_dir / f"{label}_{fam}"
                if ep_dir.exists():
                    import shutil

                    shutil.rmtree(ep_dir)
                ep = Episode(make_task(fam, 0, "dev"), out=ep_dir, budget=Budget(), controller_kind="native_api")
                res = run_api(ep, OpenAICompatibleClient(pcfg), max_turns=16)
                if res["score"]["task_success"]:
                    ep_ok += 1
                if replay(ep_dir)["replayed"]:
                    replays_ok += 1
            mode_results[label] = {
                "config": asdict(cfg),
                "evidence_class": "bridge_transport_fixture_not_live_basil_weights",
                "native_tool_probe_status": probe["status"],
                "native_tool_call": probe["native_tool_call"],
                "tool_result_roundtrip": probe["tool_result_roundtrip"],
                "gb5_families_passed": ep_ok,
                "gb5_families_total": len(FAMILIES),
                "replays_verified": replays_ok,
                "http_requests_served": srv.requests_served,
            }
        finally:
            srv.stop()
    return mode_results
