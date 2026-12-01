"""CAIRN-MESH-11: Local-only loopback NIP-01 WebSocket Nostr relay and 8-agent SQLite federation.

Binds strictly to 127.0.0.1 (no external relays or network egress).
Every trusted read passes strictly through each agent's local SQLite Store authority gate.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import json
import os
import struct
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from datagoblin.cairn_mesh import (
    Store,
    canonical,
    digest,
    fixture_auth,
    make_claim,
    make_revoke,
    nip01_serialize,
    nostr_auth,
    sign,
)

WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def _encode_ws_text(text: str, *, mask: bool = False) -> bytes:
    payload = text.encode("utf-8")
    n = len(payload)
    mask_bit = 0x80 if mask else 0x00
    if n < 126:
        header = bytes([0x81, mask_bit | n])
    elif n < 65536:
        header = struct.pack("!BBH", 0x81, mask_bit | 126, n)
    else:
        header = struct.pack("!BBQ", 0x81, mask_bit | 127, n)
    if not mask:
        return header + payload
    key = os.urandom(4)
    masked = bytes(b ^ key[i % 4] for i, b in enumerate(payload))
    return header + key + masked


async def _read_ws_frame(reader: asyncio.StreamReader) -> tuple[int, bytes] | None:
    try:
        head = await reader.readexactly(2)
    except (asyncio.IncompleteReadError, ConnectionResetError, BrokenPipeError):
        return None
    b1, b2 = head[0], head[1]
    opcode = b1 & 0x0F
    is_masked = bool(b2 & 0x80)
    length = b2 & 0x7F
    if length == 126:
        length = struct.unpack("!H", await reader.readexactly(2))[0]
    elif length == 127:
        length = struct.unpack("!Q", await reader.readexactly(8))[0]
    if length > 2 * 1024 * 1024:
        raise ValueError("ws frame too large")
    mask_key = await reader.readexactly(4) if is_masked else b""
    data = await reader.readexactly(length)
    if is_masked:
        data = bytes(b ^ mask_key[i % 4] for i, b in enumerate(data))
    return opcode, data


class LoopbackNostrRelay:
    """Pure-stdlib RFC 6455 WebSocket NIP-01 relay bound strictly to loopback."""

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        max_stored_events: int = 2000,
        max_events_per_peer: int = 200,
    ):
        if host not in LOOPBACK_HOSTS:
            raise ValueError(f"non_loopback_host_forbidden:{host}")
        self.host = host
        self.port = port
        self.max_stored_events = max_stored_events
        self.max_events_per_peer = max_events_per_peer
        self._server: asyncio.AbstractServer | None = None
        self.events: list[dict[str, Any]] = []
        self.event_ids: set[str] = set()
        self.peer_event_counts: dict[str, int] = defaultdict(int)
        self.clients: dict[int, dict[str, Any]] = {}
        self._next_cid = 0
        self.partition_groups: tuple[set[str], set[str]] | None = None
        self.peer_delays_s: dict[str, float] = {}
        self.stats: dict[str, int] = defaultdict(int)
        self._bg_tasks: set[asyncio.Task[None]] = set()

    @property
    def bound_port(self) -> int:
        assert self._server is not None and self._server.sockets
        return int(self._server.sockets[0].getsockname()[1])

    def set_partition(self, group_a: set[str], group_b: set[str]) -> None:
        self.partition_groups = (set(group_a), set(group_b))

    def heal_partition(self) -> None:
        self.partition_groups = None

    def _can_deliver(self, sender_author: str, receiver_peer: str) -> bool:
        if self.partition_groups is None:
            return True
        ga, gb = self.partition_groups
        if sender_author in ga and receiver_peer in gb:
            return False
        return not (sender_author in gb and receiver_peer in ga)

    async def start(self) -> None:
        self._server = await asyncio.start_server(self._handle_client, self.host, self.port)

    async def stop(self) -> None:
        for info in list(self.clients.values()):
            writer = info["writer"]
            writer.close()
        self.clients.clear()
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None

    async def _send_json(self, writer: asyncio.StreamWriter, msg: list[Any]) -> None:
        raw = json.dumps(msg, separators=(",", ":"), ensure_ascii=False)
        frame = _encode_ws_text(raw, mask=False)
        self.stats["relay_bytes_sent"] += len(frame)
        self.stats["frames_sent"] += 1
        writer.write(frame)
        await writer.drain()

    def _event_author(self, ev: dict[str, Any]) -> str:
        if "pubkey" in ev:
            return str(ev["pubkey"])
        body = ev.get("body")
        return str(body.get("author", "")) if isinstance(body, dict) else ""

    async def _handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        cid = self._next_cid
        self._next_cid += 1
        try:
            req_bytes = await reader.readuntil(b"\r\n\r\n")
        except (asyncio.IncompleteReadError, ConnectionResetError):
            writer.close()
            return
        headers: dict[str, str] = {}
        for line in req_bytes.decode("utf-8", errors="ignore").split("\r\n")[1:]:
            if ":" in line:
                k, v = line.split(":", 1)
                headers[k.strip().lower()] = v.strip()
        ws_key = headers.get("sec-websocket-key", "")
        peer_id = headers.get("x-mesh-peer", f"peer-{cid}")
        accept = base64.b64encode(hashlib.sha1((ws_key + WS_GUID).encode()).digest()).decode()
        resp = (
            "HTTP/1.1 101 Switching Protocols\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
        ).encode()
        writer.write(resp)
        await writer.drain()

        self.clients[cid] = {"writer": writer, "peer_id": peer_id, "subs": {}}
        try:
            while True:
                frame = await _read_ws_frame(reader)
                if frame is None:
                    break
                opcode, payload = frame
                if opcode == 0x8:  # close
                    break
                if opcode == 0x9:  # ping -> pong
                    writer.write(bytes([0x8A, len(payload)]) + payload)
                    await writer.drain()
                    continue
                if opcode != 0x1:
                    continue
                self.stats["relay_bytes_recv"] += len(payload)
                self.stats["frames_recv"] += 1
                try:
                    msg = json.loads(payload.decode("utf-8"))
                except Exception:
                    continue
                if not isinstance(msg, list) or not msg:
                    continue
                kind = msg[0]
                if kind == "EVENT" and len(msg) == 2 and isinstance(msg[1], dict):
                    await self._handle_event(cid, peer_id, msg[1])
                elif kind == "REQ" and len(msg) >= 3 and isinstance(msg[1], str):
                    sub_id = msg[1]
                    self.clients[cid]["subs"][sub_id] = msg[2] if isinstance(msg[2], dict) else {}
                    await self._replay_subscription(cid, sub_id)
                elif kind == "CLOSE" and len(msg) == 2 and isinstance(msg[1], str):
                    self.clients[cid]["subs"].pop(msg[1], None)
        finally:
            self.clients.pop(cid, None)
            writer.close()

    async def _handle_event(self, cid: int, peer_id: str, ev: dict[str, Any]) -> None:
        ev_id = str(ev.get("id", ""))
        writer = self.clients[cid]["writer"]
        if len(ev_id) != 64:
            self.stats["ok_rejected"] += 1
            await self._send_json(writer, ["OK", ev_id, False, "invalid: bad event id"])
            return
        if ev_id in self.event_ids:
            self.stats["ok_duplicate"] += 1
            await self._send_json(writer, ["OK", ev_id, True, "duplicate: already stored"])
            return
        if self.peer_event_counts[peer_id] >= self.max_events_per_peer:
            self.stats["ok_rate_limited"] += 1
            await self._send_json(writer, ["OK", ev_id, False, "rate-limited: peer backpressure quota"])
            return
        if len(self.events) >= self.max_stored_events:
            self.stats["ok_rate_limited"] += 1
            await self._send_json(writer, ["OK", ev_id, False, "rate-limited: relay storage quota"])
            return
        self.events.append(ev)
        self.event_ids.add(ev_id)
        self.peer_event_counts[peer_id] += 1
        self.stats["ok_accepted"] += 1
        await self._send_json(writer, ["OK", ev_id, True, ""])

        author = self._event_author(ev)
        for other in list(self.clients.values()):
            other_peer = other["peer_id"]
            if not self._can_deliver(author, other_peer):
                self.stats["partition_blocked"] += 1
                continue
            delay = self.peer_delays_s.get(other_peer, 0.0)
            for sub_id in list(other["subs"]):
                if delay > 0:
                    task = asyncio.create_task(self._delayed_deliver(other["writer"], sub_id, ev, delay))
                    self._bg_tasks.add(task)
                    task.add_done_callback(self._bg_tasks.discard)
                else:
                    await self._send_json(other["writer"], ["EVENT", sub_id, ev])

    async def _delayed_deliver(
        self, writer: asyncio.StreamWriter, sub_id: str, ev: dict[str, Any], delay: float
    ) -> None:
        await asyncio.sleep(delay)
        if not writer.is_closing():
            with contextlib.suppress(ConnectionResetError, BrokenPipeError):
                await self._send_json(writer, ["EVENT", sub_id, ev])

    async def _replay_subscription(self, cid: int, sub_id: str) -> None:
        info = self.clients.get(cid)
        if info is None:
            return
        peer_id = info["peer_id"]
        writer = info["writer"]
        for ev in list(self.events):
            if self._can_deliver(self._event_author(ev), peer_id):
                await self._send_json(writer, ["EVENT", sub_id, ev])
        await self._send_json(writer, ["EOSE", sub_id])


class LoopbackAgentClient:
    """Independent federated agent with its own SQLite Store and loopback WebSocket client."""

    def __init__(self, agent_id: str, pubkey: str, store: Store):
        self.agent_id = agent_id
        self.pubkey = pubkey
        self.store = store
        self.reader: asyncio.StreamReader | None = None
        self.writer: asyncio.StreamWriter | None = None
        self._recv_task: asyncio.Task[None] | None = None
        self.ok_responses: dict[str, tuple[bool, str]] = {}
        self.eose_events: dict[str, asyncio.Event] = {}
        self.received_events: int = 0
        self.unauthorized_trusted_outputs: int = 0
        self.bytes_sent: int = 0
        self.bytes_recv: int = 0
        self.ingest_timestamps: dict[str, float] = {}

    async def connect(self, host: str, port: int) -> None:
        if host not in LOOPBACK_HOSTS:
            raise ValueError("non_loopback_host_forbidden")
        self.reader, self.writer = await asyncio.open_connection(host, port)
        key = base64.b64encode(os.urandom(16)).decode()
        req = (
            f"GET / HTTP/1.1\r\nHost: {host}:{port}\r\n"
            "Upgrade: websocket\r\nConnection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n"
            f"X-Mesh-Peer: {self.pubkey}\r\n\r\n"
        ).encode()
        self.writer.write(req)
        await self.writer.drain()
        await self.reader.readuntil(b"\r\n\r\n")
        self._recv_task = asyncio.create_task(self._recv_loop())

    async def close(self) -> None:
        if self._recv_task is not None:
            self._recv_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._recv_task
        if self.writer is not None:
            self.writer.close()
        self.store.close()

    async def _send_json(self, msg: list[Any]) -> None:
        assert self.writer is not None
        frame = _encode_ws_text(json.dumps(msg, separators=(",", ":"), ensure_ascii=False), mask=True)
        self.bytes_sent += len(frame)
        self.writer.write(frame)
        await self.writer.drain()

    async def publish(self, event: dict[str, Any]) -> None:
        await self._send_json(["EVENT", event])

    async def subscribe(self, sub_id: str, filt: dict[str, Any] | None = None) -> None:
        ev = asyncio.Event()
        self.eose_events[sub_id] = ev
        await self._send_json(["REQ", sub_id, filt or {}])
        await asyncio.wait_for(ev.wait(), timeout=5.0)

    async def _recv_loop(self) -> None:
        assert self.reader is not None
        while True:
            frame = await _read_ws_frame(self.reader)
            if frame is None:
                break
            opcode, payload = frame
            if opcode != 0x1:
                continue
            self.bytes_recv += len(payload)
            msg = json.loads(payload.decode("utf-8"))
            if not isinstance(msg, list) or not msg:
                continue
            if msg[0] == "EVENT" and len(msg) == 3 and isinstance(msg[2], dict):
                self.received_events += 1
                ev = msg[2]
                status = self.store.ingest(ev)
                if status in ("admitted", "revoked"):
                    body = ev.get("body") if "body" in ev else json.loads(ev.get("content", "{}"))
                    if isinstance(body, dict):
                        cid = body.get("target") if body.get("kind") == "revoke" else digest(body)
                        self.ingest_timestamps[f"{body.get('kind')}:{cid}"] = time.perf_counter()
            elif msg[0] == "OK" and len(msg) >= 4:
                self.ok_responses[str(msg[1])] = (bool(msg[2]), str(msg[3]))
            elif msg[0] == "EOSE" and len(msg) >= 2:
                ev_wait = self.eose_events.get(str(msg[1]))
                if ev_wait is not None:
                    ev_wait.set()

    def trusted_read(self, claim_id: str) -> dict[str, Any] | None:
        """All trusted reads pass strictly through local SQLite Store authority gate."""
        return self.store.read(claim_id)


def _sign_nostr(priv: Any, body: dict[str, Any], created_at: int = 1700000000, kind: int = 7777) -> dict[str, Any]:
    pub = priv.public_key_xonly.format().hex()
    content = canonical(body).decode("utf-8")
    eid = hashlib.sha256(nip01_serialize(pub, created_at, kind, [], content)).hexdigest()
    sig = priv.sign_schnorr(bytes.fromhex(eid)).hex()
    return {
        "id": eid,
        "pubkey": pub,
        "created_at": created_at,
        "kind": kind,
        "tags": [],
        "content": content,
        "sig": sig,
    }


async def run_mesh11_federation_experiment(work_dir: Path) -> dict[str, Any]:
    """Run 8 independent agents with separate SQLite Stores over local loopback Nostr relay."""
    work_dir.mkdir(parents=True, exist_ok=True)
    try:
        from coincurve import PrivateKey

        use_schnorr = True
        privs = {f"agent-{i}": PrivateKey.from_int(100 + i) for i in range(8)}
        pubs = {aid: pk.public_key_xonly.format().hex() for aid, pk in privs.items()}
        auth_fn = nostr_auth
    except ImportError:
        use_schnorr = False
        privs = {f"agent-{i}": f"agent-key-{i:02d}".encode().ljust(32, b"0") for i in range(8)}
        pubs = {aid: aid for aid in privs}
        auth_fn = fixture_auth(privs)

    def make_ev(aid: str, body: dict[str, Any], ts: int) -> dict[str, Any]:
        if use_schnorr:
            return _sign_nostr(privs[aid], body, created_at=ts)
        return sign(body, privs[aid])

    relay = LoopbackNostrRelay(host="127.0.0.1", port=0, max_stored_events=500, max_events_per_peer=16)
    await relay.start()
    agents: list[LoopbackAgentClient] = []
    try:
        for i in range(8):
            aid = f"agent-{i}"
            st = Store(auth_fn, work_dir / f"{aid}.sqlite")
            ag = LoopbackAgentClient(aid, pubs[aid], st)
            await ag.connect("127.0.0.1", relay.bound_port)
            await ag.subscribe("live")
            agents.append(ag)

        # Configure delayed delivery on agents 6 & 7 (25ms, 50ms)
        relay.peer_delays_s[pubs["agent-6"]] = 0.025
        relay.peer_delays_s[pubs["agent-7"]] = 0.050

        # Phase A: Signed event propagation + delayed delivery
        t_pub = time.perf_counter()
        root_body = make_claim(pubs["agent-0"], "square:17")
        root_id = digest(root_body)
        await agents[0].publish(make_ev("agent-0", root_body, 1700000001))

        # Wait for all 8 agents to admit root_id
        deadline = time.perf_counter() + 5.0
        while time.perf_counter() < deadline:
            if all(a.trusted_read(root_id) is not None for a in agents):
                break
            await asyncio.sleep(0.005)
        assert all(a.trusted_read(root_id) is not None for a in agents)
        latencies_ms = sorted(
            round((a.ingest_timestamps[f"claim:{root_id}"] - t_pub) * 1000.0, 2) for a in agents
        )

        # Agent-1 publishes child depending on root_id
        child_body = make_claim(pubs["agent-1"], "gcd:24", deps=[root_id])
        child_id = digest(child_body)
        await agents[1].publish(make_ev("agent-1", child_body, 1700000002))
        deadline = time.perf_counter() + 5.0
        while time.perf_counter() < deadline:
            if all(a.trusted_read(child_id) is not None for a in agents):
                break
            await asyncio.sleep(0.005)
        assert all(a.trusted_read(child_id) is not None for a in agents)

        # Phase B: Partition (0..3 vs 4..7) + revocation + convergence on heal
        side_a = {pubs[f"agent-{i}"] for i in range(4)}
        side_b = {pubs[f"agent-{i}"] for i in range(4, 8)}
        relay.set_partition(side_a, side_b)
        rev_body = make_revoke(pubs["agent-0"], root_id)
        await agents[0].publish(make_ev("agent-0", rev_body, 1700000003))
        await asyncio.sleep(0.08)

        # Side A denies child_id immediately; Side B observes expected stale state while partitioned
        side_a_denied = sum(1 for a in agents[:4] if a.trusted_read(child_id) is None)
        side_b_stale_during_partition = sum(1 for a in agents[4:] if a.trusted_read(child_id) is not None)
        assert side_a_denied == 4
        assert side_b_stale_during_partition == 4

        # Heal partition & resync Side B via NIP-01 REQ
        t_heal = time.perf_counter()
        relay.heal_partition()
        await asyncio.gather(*(a.subscribe("resync") for a in agents[4:]))
        await asyncio.sleep(0.02)
        conv_ms = round((time.perf_counter() - t_heal) * 1000.0, 2)
        all_denied_after_heal = sum(1 for a in agents if a.trusted_read(child_id) is None)
        assert all_denied_after_heal == 8

        # Phase C: Backpressure & forged signature injection
        # Publish 20 events from agent-2 (exceeds max_events_per_peer=16)
        for k in range(20):
            ev = make_ev("agent-2", make_claim(pubs["agent-2"], f"square:{100 + k}"), 1700000100 + k)
            await agents[2].publish(ev)
        # Also publish 1 forged event directly
        forged = make_ev("agent-3", make_claim(pubs["agent-3"], "square:555"), 1700000200)
        forged["sig"] = "0" * len(forged["sig"])
        await agents[3].publish(forged)
        await asyncio.sleep(0.1)

        forged_cid = digest(make_claim(pubs["agent-3"], "square:555"))
        forged_admitted_anywhere = sum(1 for a in agents if a.trusted_read(forged_cid) is not None)
        assert forged_admitted_anywhere == 0
        assert relay.stats["ok_rate_limited"] >= 4

        return {
            "mode": "real_bip340_schnorr_coincurve" if use_schnorr else "fixture_hmac",
            "loopback_only": True,
            "agents": 8,
            "propagation_latencies_ms": latencies_ms,
            "delayed_peers_ms": {"agent-6": 25, "agent-7": 50},
            "partition_side_a_denied": side_a_denied,
            "partition_side_b_stale_before_heal": side_b_stale_during_partition,
            "partition_all_denied_after_heal": all_denied_after_heal,
            "revocation_convergence_ms": conv_ms,
            "forged_admitted_anywhere": forged_admitted_anywhere,
            "unauthorized_trusted_outputs": forged_admitted_anywhere,
            "relay_stats": dict(relay.stats),
            "total_agent_bytes_sent": sum(a.bytes_sent for a in agents),
            "total_agent_bytes_recv": sum(a.bytes_recv for a in agents),
            "agent_denial_counts": {a.agent_id: dict(a.store.denial_counts) for a in agents},
        }
    finally:
        for a in agents:
            await a.close()
        await relay.stop()
