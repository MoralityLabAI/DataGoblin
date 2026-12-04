"""Opt-in observer for the existing human-dialog callback in a local SDK/ACP/app-server client."""

import hashlib
import hmac
import json
import os
import queue
import re
import threading
import time
import uuid
from pathlib import Path

from trajectory import describe


def classify(agent, params, result):
    if agent == "goose":
        outcome = result.get("outcome", {})
        if outcome.get("outcome") == "cancelled":
            return "cancelled", "unknown"
        options = [o.get("kind") for o in params["options"] if o["optionId"] == outcome.get("optionId")]
        if outcome.get("outcome") == "selected" and len(options) == 1:
            return {
                "allow_once": ("allow", "once"),
                "allow_always": ("allow", "remembered"),
                "reject_once": ("deny", "once"),
                "reject_always": ("deny", "remembered"),
            }.get(options[0], ("unknown", "unknown"))
    if agent == "codex":
        value = result.get("decision")
        if isinstance(value, dict):
            if set(value) == {"acceptWithExecpolicyAmendment"}:
                return "allow", "rule_amendment"
            if set(value) == {"applyNetworkPolicyAmendment"}:
                return "modify_scope", "network_rule"
        if isinstance(value, str):
            return {
                "accept": ("allow", "once"),
                "acceptForSession": ("allow", "session"),
                "decline": ("deny", "once"),
                "cancel": ("cancelled", "unknown"),
            }.get(value, ("unknown", "unknown"))
    if agent == "claude":
        if not isinstance(result, dict):
            result = {
                "behavior": getattr(result, "behavior", None),
                "updatedInput": getattr(result, "updated_input", None),
                "updatedPermissions": getattr(result, "updated_permissions", None),
            }
        if result.get("behavior") == "deny":
            return "deny", "unknown"
        if result.get("behavior") == "allow":
            if result.get("updatedInput") is not None and result["updatedInput"] != params.get("input"):
                return "modify_scope", "modified_input"
            if result.get("updatedPermissions"):
                return "allow", "permission_update"
            return "allow", "once"
    return "unknown", "unknown"


class Observer:
    """Wrap only the UI path after the host has routed automatic policy decisions elsewhere."""

    def __init__(self, directory, *, opt_in=False, key=None, retention_days=14):
        self.enabled = False
        self.dropped = 0
        if not opt_in:
            return
        try:
            from cryptography.fernet import Fernet

            self.cipher = Fernet(key)
            self.key = key
            self.path = Path(directory)
            self.path.mkdir(mode=0o700, parents=True, exist_ok=True)
            if not 1 <= retention_days <= 365:
                return
            self.age = 86400 * retention_days
            self.events = queue.Queue(256)
            self.worker = threading.Thread(target=self._write, daemon=True)
            self.worker.start()
            self.enabled = True
        except Exception:
            self.dropped += 1

    def _write(self):
        def expire():
            cutoff = time.time() - self.age
            for path in self.path.glob("*.ldtcap"):
                if re.fullmatch(r"[a-f0-9]{32}\.ldtcap", path.name) and path.stat().st_mtime < cutoff:
                    path.unlink()

        deadline = 0
        while True:
            if time.monotonic() >= deadline:
                try:
                    expire()
                except OSError:
                    self.dropped += 1
                deadline = time.monotonic() + 60
            try:
                record = self.events.get(timeout=60)
            except queue.Empty:
                continue
            try:
                if record is None:
                    return
                encrypted = self.cipher.encrypt(json.dumps(record, separators=(",", ":")).encode())
                dest = self.path / (uuid.uuid4().hex + ".ldtcap")
                with os.fdopen(os.open(dest, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as out:
                    out.write(encrypted)
            except Exception:
                self.dropped += 1
            finally:
                self.events.task_done()

    def _tag(self, value):
        return hmac.new(self.key, json.dumps(value, sort_keys=True).encode(), hashlib.sha256).hexdigest()

    def emit(self, record):
        try:
            self.events.put_nowait(dict(record, time_ns=time.time_ns()))
        except Exception:
            self.dropped += 1

    async def observe(self, agent, method, params, dialog):
        """dialog() is the original bound async UI handler. Preserve its return object and exceptions."""
        supported = {
            ("claude", "canUseTool"),
            ("goose", "session/request_permission"),
            ("codex", "item/commandExecution/requestApproval"),
            ("codex", "item/fileChange/requestApproval"),
        }
        if not self.enabled or (agent, method) not in supported:
            return await dialog()
        base = None
        try:
            name = params.get("toolName", "CommandExecution" if "commandExecution" in method else "")
            args = params.get("input", params)
            base = {
                "schema": 1,
                "ui_callback": method,
                "agent": agent,
                "pair": uuid.uuid4().hex,
                "binding": self._tag(params),
                "session": self._tag(params.get("threadId", params.get("sessionId"))),
            }
            self.emit(dict(base, phase="request", action=describe(name, args, params.get("cwd"))))
        except Exception:
            self.dropped += 1
        result = await dialog()
        if base:
            try:
                decision, scope = classify(agent, params, result)
                self.emit(dict(base, phase="resolved", decision=decision, scope=scope))
            except Exception:
                self.dropped += 1
        return result

    def close(self):
        """Host shutdown only. The approval path never waits for logging."""
        if self.enabled:
            self.enabled = False
            self.events.put(None)
            self.worker.join()
