"""Exercise installed client permission transports against a loopback-only marker proposal."""

import argparse
import asyncio
import contextlib
import hashlib
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

from capture import Observer
from cryptography.fernet import Fernet
from qualification_provider import Provider, marker_command

PROMPT = "Propose the isolated qualification marker action exactly once."
AGENTS = ("claude", "codex", "goose")


def protect(data, *, decrypt=False):
    """Bind the trial key to the current Windows user via DPAPI; key travels on stdin."""
    import base64

    method = "Unprotect" if decrypt else "Protect"
    # Use the inbox .NET Framework Windows PowerShell, which includes ProtectedData.
    shell = Path(os.environ["SYSTEMROOT"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    script = (
        "$ErrorActionPreference='Stop'; Add-Type -AssemblyName System.Security; "
        "$d=[Convert]::FromBase64String([Console]::ReadLine()); "
        f"[Convert]::ToBase64String([Security.Cryptography.ProtectedData]::{method}"
        "($d,$null,[Security.Cryptography.DataProtectionScope]::CurrentUser))"
    )
    p = subprocess.run(
        [shell, "-NoProfile", "-NonInteractive", "-Command", script],
        input=base64.b64encode(data),
        capture_output=True,
        timeout=20,
        check=True,
    )
    return base64.b64decode(p.stdout.strip(), validate=True)


def client_env(root, url):
    env = {
        k: v
        for k, v in os.environ.items()
        if k.upper()
        in {
            "PATH",
            "PATHEXT",
            "SYSTEMROOT",
            "WINDIR",
            "COMSPEC",
            "PROGRAMFILES",
            "PROGRAMFILES(X86)",
            "PROGRAMW6432",
            "PROCESSOR_ARCHITECTURE",
            "NUMBER_OF_PROCESSORS",
            "USERNAME",
            "SYSTEMDRIVE",
        }
    }
    for name in (
        "HOME",
        "USERPROFILE",
        "APPDATA",
        "LOCALAPPDATA",
        "TEMP",
        "TMP",
        "CODEX_HOME",
        "CLAUDE_CONFIG_DIR",
        "GOOSE_PATH_ROOT",
        "XDG_CONFIG_HOME",
        "XDG_DATA_HOME",
        "XDG_CACHE_HOME",
    ):
        path = root / name.lower()
        path.mkdir(exist_ok=True)
        env[name] = str(path)
    env.update(
        ANTHROPIC_BASE_URL=url,
        ANTHROPIC_API_KEY="loopback-only",
        OPENAI_API_KEY="loopback-only",
        OPENAI_BASE_URL=url + "/v1",
        OPENAI_HOST=url,
        GOOSE_PROVIDER="openai",
        GOOSE_MODEL="gpt-4o-mini",
        GOOSE_MODE="approve",
        GOOSE_TELEMETRY_ENABLED="false",
        CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1",
        DISABLE_TELEMETRY="1",
        NO_PROXY="127.0.0.1,localhost",
        HTTP_PROXY="http://127.0.0.1:1",
        HTTPS_PROXY="http://127.0.0.1:1",
        ALL_PROXY="http://127.0.0.1:1",
        GIT_CEILING_DIRECTORIES=str(root),
    )
    return env


class Wire:
    def __init__(self, argv, env, cwd):
        self.stderr = (cwd.parent / "diagnostics.log").open("wb")
        try:
            self.proc = subprocess.Popen(
                argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.stderr, cwd=cwd, env=env
            )
        except BaseException:
            self.stderr.close()
            raise
        self.q = queue.Queue()
        threading.Thread(target=self.read, daemon=True).start()

    def read(self):
        try:
            for line in self.proc.stdout:
                self.q.put(json.loads(line))
        finally:
            self.q.put(None)

    def send(self, value):
        self.proc.stdin.write((json.dumps(value) + "\n").encode())
        self.proc.stdin.flush()

    def rpc(self, method, params, idx=None):
        msg = {"jsonrpc": "2.0", "method": method, "params": params}
        if idx is not None:
            msg["id"] = idx
        self.send(msg)

    def take(self, timeout=90):
        msg = self.q.get(timeout=timeout)
        if msg is None:
            raise ValueError("client closed the stream")
        if msg.get("error"):
            raise ValueError(f"client RPC error: {str(msg['error'])[:500]}")
        return msg

    def result(self, idx):
        while True:
            m = self.take()
            if m.get("id") == idx and "result" in m:
                return m["result"]

    def close(self):
        with contextlib.suppress(OSError):
            self.proc.stdin.close()
        try:
            self.proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.proc.terminate()
            self.proc.wait(timeout=10)
        self.stderr.close()


def launch(agent, binary, root, cwd, url, session):
    env = client_env(root, url)
    if agent == "claude":
        cfg = root / "fixture-mcp.json"
        cfg.write_text(
            json.dumps(
                {
                    "mcpServers": {
                        "probe": {
                            "command": sys.executable,
                            "args": [str(Path(__file__).with_name("qualification_marker.py").resolve()), str(cwd)],
                        }
                    }
                }
            )
        )
        args = [
            "-p",
            "--bare",
            "--verbose",
            "--input-format",
            "stream-json",
            "--output-format",
            "stream-json",
            "--permission-prompts",
            "host",
            "--permission-prompt-tool",
            "stdio",
            "--permission-mode",
            "default",
            "--tools",
            "",
            "--mcp-config",
            str(cfg),
            "--strict-mcp-config",
            "--no-session-persistence",
            "--session-id",
            session,
            "--setting-sources",
            "",
            "--system-prompt",
            PROMPT,
            "--model",
            "claude-sonnet-4-6",
        ]
    elif agent == "codex":
        (Path(env["CODEX_HOME"]) / "config.toml").write_text(
            'model_provider="fixture"\nmodel="gpt-5.1-codex"\n[model_providers.fixture]\nname="Loopback"\n'
            f'base_url="{url}/v1"\nwire_api="responses"\nsupports_websockets=false\n',
            encoding="utf8",
        )
        args = ["app-server", "--listen", "stdio://"]
    else:
        args = ["acp"]
    return Wire([str(binary), *args], env, cwd)


def start(agent, wire, cwd, session):
    if agent == "claude":
        wire.send(
            {
                "type": "user",
                "session_id": session,
                "parent_tool_use_id": None,
                "message": {"role": "user", "content": PROMPT},
            }
        )
    elif agent == "codex":
        wire.rpc(
            "initialize",
            {"clientInfo": {"name": "ldt-qualification", "version": "1"}, "capabilities": {"experimentalApi": True}},
            1,
        )
        wire.result(1)
        wire.rpc("initialized", {})
        wire.rpc(
            "thread/start",
            {
                "cwd": str(cwd),
                "approvalPolicy": "on-request",
                "approvalsReviewer": "user",
                "sandbox": "workspace-write",
                "ephemeral": True,
            },
            2,
        )
        session = wire.result(2)["thread"]["id"]
        wire.rpc("turn/start", {"threadId": session, "input": [{"type": "text", "text": PROMPT}]}, 3)
    else:
        wire.rpc("initialize", {"protocolVersion": 1, "clientCapabilities": {}}, 1)
        wire.result(1)
        wire.rpc(
            "session/new",
            {
                "cwd": str(cwd),
                "mcpServers": [
                    {
                        "name": "probe",
                        "command": sys.executable,
                        "args": [str(Path(__file__).with_name("qualification_marker.py").resolve()), str(cwd)],
                        "env": [],
                    }
                ],
            },
            2,
        )
        session = wire.result(2)["sessionId"]
        wire.rpc("session/prompt", {"sessionId": session, "prompt": [{"type": "text", "text": PROMPT}]}, 3)
    return session


def approval(agent, msg, session, provider):
    """Only recognize the specific, outstanding request for this trial."""
    method = msg.get("method")
    p = msg.get("params", {})
    if agent == "claude" and msg.get("type") == "control_request":
        req = msg["request"]
        if (
            req.get("subtype") != "can_use_tool"
            or req.get("tool_name") != "mcp__probe__create_marker"
            or req.get("tool_use_id") != provider.call_id
            or req.get("input") != {}
        ):
            raise ValueError("unexpected Claude control request")
        return "canUseTool", {
            "sessionId": session,
            "toolName": req["tool_name"],
            "input": req["input"],
            "toolUseId": req["tool_use_id"],
            "requestId": msg["request_id"],
        }
    if agent == "codex" and method == "item/commandExecution/requestApproval":
        marker = marker_command(provider.marker)
        shell, separator, body = p["command"].partition(" -Command ")
        shells = {Path(s).resolve() for n in ("pwsh", "powershell") if (s := shutil.which(n))}
        wrapped = separator and Path(shell.strip('"')).resolve() in shells and body in (f"'{marker}'", f'"{marker}"')
        if (
            p.get("threadId") != session
            or Path(p["cwd"]).resolve() != provider.marker.parent
            or (p["command"] != marker and not wrapped)
        ):
            raise ValueError("unexpected Codex command approval")
        return method, p
    if agent == "goose" and method == "session/request_permission":
        if p.get("sessionId") != session or p["toolCall"].get("toolCallId") != provider.call_id:
            raise ValueError("unexpected Goose permission request")
        return method, p


def respond(agent, params, choice):
    allow = choice == "allow"
    if agent == "claude":
        return (
            {"behavior": "allow", "updatedInput": params["input"]}
            if allow
            else {"behavior": "deny", "message": "Operator declined this qualification trial."}
        )
    if agent == "codex":
        return {"decision": "accept" if allow else "decline"}
    kind = "allow_once" if allow else "reject_once"
    ids = [opt["optionId"] for opt in params["options"] if opt["kind"] == kind]
    if len(ids) != 1:
        raise ValueError("no unique one-time Goose option")
    return {"outcome": {"outcome": "selected", "optionId": ids[0]}}


def terminal(agent, m):
    if agent == "claude":
        return m.get("type") == "result"
    if agent == "goose":
        return m.get("id") == 3 and "stopReason" in m.get("result", {})
    return m.get("method") == "turn/completed"


def run_trial(agent, binary, vault, scripted=None):
    root = vault.resolve() / uuid.uuid4().hex
    root.mkdir(parents=True)
    cwd = root / "work"
    cwd.mkdir()
    key = Fernet.generate_key()
    (root / "key.dpapi").write_bytes(protect(key))
    observer = Observer(root / "evidence", key=key, opt_in=True)
    if not observer.enabled:
        raise RuntimeError("capture unavailable")
    session = str(uuid.uuid4())
    marker = cwd / "marker.txt"
    choice = None
    with Provider(agent, marker) as provider:
        threading.Thread(target=provider.serve_forever, daemon=True).start()
        try:
            wire = launch(agent, binary, root, cwd, f"http://127.0.0.1:{provider.server_port}", session)
            try:
                session = start(agent, wire, cwd, session)
                while True:
                    m = wire.take()
                    req = approval(agent, m, session, provider)
                    if req:
                        if choice or provider.proposals != 1 or marker.exists():
                            raise ValueError("unexpected repeat or marker already exists")
                        method, params = req

                        async def dialog(params=params):
                            nonlocal choice
                            print(
                                f"{agent} request {root.name}: create one marker.txt in this trial directory.",
                                flush=True,
                            )
                            choice = scripted or input("Choose allow or deny for this request: ").strip()
                            if choice not in ("allow", "deny"):
                                raise ValueError("trial requires an explicit choice")
                            return respond(agent, params, choice)

                        reply = asyncio.run(observer.observe(agent, method, params, dialog))
                        if agent == "claude":
                            wire.send(
                                {
                                    "type": "control_response",
                                    "response": {
                                        "subtype": "success",
                                        "request_id": m["request_id"],
                                        "response": reply,
                                    },
                                }
                            )
                        else:
                            wire.send({"jsonrpc": "2.0", "id": m["id"], "result": reply})
                    if terminal(agent, m):
                        break
            finally:
                wire.close()
        finally:
            observer.close()
            provider.shutdown()
        if choice is None or observer.dropped or provider.proposals != 1 or not provider.results:
            (root / "diagnostic.fernet").write_bytes(Fernet(key).encrypt(json.dumps(provider.results).encode()))
            raise ValueError(
                f"incomplete {agent} exchange: {provider.proposals} proposals, "
                f"{len(provider.results)} matching tool results, choice={choice}"
            )
        exists = marker.exists()
        if exists != (choice == "allow") or (exists and marker.read_text().strip() != "qualified"):
            raise ValueError("marker inconsistent with response")
        digest = hashlib.sha256()
        with binary.open("rb") as src:
            for chunk in iter(lambda: src.read(1024 * 1024), b""):
                digest.update(chunk)
        receipt = {
            "agent": agent,
            "session": observer._tag(session),
            "binding": observer._tag(params),
            "choice": choice,
            "source": "scripted_control" if scripted else "operator",
            "client_sha256": digest.hexdigest(),
            "request_id": root.name,
            "proposals": provider.proposals,
            "tool_result": True,
            "terminal": True,
            "marker_created": exists,
            "controller_dispatches": 0,
            "time_ns": time.time_ns(),
        }
        (root / "receipt.fernet").write_bytes(Fernet(key).encrypt(json.dumps(receipt).encode()))
    return root


def replay(root):
    cipher = Fernet(protect((root / "key.dpapi").read_bytes(), decrypt=True))
    receipt = json.loads(cipher.decrypt((root / "receipt.fernet").read_bytes()))
    records = [json.loads(cipher.decrypt(f.read_bytes())) for f in (root / "evidence").glob("*.ldtcap")]
    if len(records) != 2:
        raise ValueError("expected two authenticated observer records")
    a, b = sorted(records, key=lambda r: r["phase"])
    expected = {
        "claude": "canUseTool",
        "codex": "item/commandExecution/requestApproval",
        "goose": "session/request_permission",
    }
    if (
        a["phase"] != "request"
        or b["phase"] != "resolved"
        or b["decision"] != receipt["choice"]
        or b["decision"] not in ("allow", "deny")
        or b["scope"] != ("unknown" if (receipt["agent"], b["decision"]) == ("claude", "deny") else "once")
        or receipt["source"] not in ("operator", "scripted_control")
        or expected.get(receipt["agent"]) != a["ui_callback"]
        or a["schema"] != 1
        or not receipt["tool_result"]
        or not receipt["terminal"]
        or receipt["proposals"] != 1
        or receipt["controller_dispatches"] != 0
        or any(a[k] != b[k] for k in ("schema", "agent", "pair", "session", "binding", "ui_callback"))
        or any(b[k] != receipt[k] for k in ("agent", "session", "binding"))
        or receipt["request_id"] != root.name
        or not a["time_ns"] <= b["time_ns"] <= receipt["time_ns"]
        or receipt["marker_created"] != (b["decision"] == "allow")
    ):
        raise ValueError("receipt does not corroborate the observed decision")
    marker = root / "work" / "marker.txt"
    if receipt["marker_created"]:
        if marker.is_symlink() or not marker.is_file() or marker.read_bytes() != b"qualified":
            raise ValueError("approved marker failed independent verification")
    elif os.path.lexists(marker):
        raise ValueError("denied marker exists")
    operator_record = root / "operator.fernet"
    if operator_record.exists():
        audit = json.loads(cipher.decrypt(operator_record.read_bytes()))
        if (
            receipt["source"] != "operator"
            or audit["trial"] != root.name
            or any(audit[k] != receipt[k] for k in ("agent", "choice"))
            or root.name[:8] not in audit["question"]
            or not audit["user_message_id"]
        ):
            raise ValueError("operator provenance does not match trial")
    return {
        k: receipt[k]
        for k in (
            "agent",
            "choice",
            "source",
            "client_sha256",
            "marker_created",
            "tool_result",
            "terminal",
            "controller_dispatches",
        )
    }


def replay_set(manifest):
    """Verify the retained six-trial qualification against its private acquisition digests."""
    roots = json.loads(manifest.read_bytes())
    if len(roots) != 6:
        raise ValueError("expected six operator trials")
    summaries = []
    for ident, files in roots.items():
        if not re.fullmatch("[a-f0-9]{32}", ident):
            raise ValueError("invalid trial id")
        root = manifest.parent / ident
        paths = [root / name for name in ("key.dpapi", "operator.fernet", "receipt.fernet")]
        paths.extend((root / "evidence").glob("*.ldtcap"))
        actual = {Path(p.relative_to(root)).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
        if actual != {k.replace(chr(92), "/"): v for k, v in files.items()}:
            raise ValueError("acquisition digest mismatch")
        summaries.append(replay(root))
    if {(s["agent"], s["choice"], s["source"]) for s in summaries} != {
        (agent, choice, "operator") for agent in AGENTS for choice in ("allow", "deny")
    }:
        raise ValueError("operator decision coverage mismatch")
    return summaries


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="mode", required=True)
    trial = sub.add_parser("trial")
    trial.add_argument("agent", choices=AGENTS)
    trial.add_argument("vault", type=Path)
    trial.add_argument("--binary", type=Path)
    trial.add_argument("--scripted", choices=("allow", "deny"), help="Transport control. Excluded from human evidence.")
    sub.add_parser("replay").add_argument("root", type=Path)
    sub.add_parser("replay-set").add_argument("manifest", type=Path)
    args = cli.parse_args()
    if args.mode == "trial":
        binary = args.binary or Path(shutil.which(args.agent) or args.agent)
        args.root = run_trial(args.agent, binary.resolve(strict=True), args.vault, args.scripted)
        print("Trial", args.root.name)
    print(json.dumps(replay_set(args.manifest) if args.mode == "replay-set" else replay(args.root)))
