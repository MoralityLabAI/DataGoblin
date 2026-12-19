"""Loopback-only provider for installed-client permission qualification. No inference."""

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class Provider(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, agent, marker):
        super().__init__(("127.0.0.1", 0), Handler)
        self.agent = agent
        self.marker = marker
        self.results = []
        self.call_id = "call_" + marker.parent.parent.name
        self.proposals = 0


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, value, media="application/json"):
        body = (json.dumps(value) if media == "application/json" else value).encode()
        self.send_response(200)
        self.send_header("Content-Type", media)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def events(self, events):
        self.reply(
            "".join(f"event: {name}\ndata: {json.dumps(value)}\n\n" for name, value in events), "text/event-stream"
        )

    def do_GET(self):
        self.reply({"object": "list", "data": [{"id": "gpt-4o-mini", "object": "model"}]})

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        if not 0 < n < 4_000_000:
            return self.send_error(413)
        req = json.loads(self.rfile.read(n))
        if self.server.agent == "claude" and "/messages" in self.path:
            self.claude(req)
        elif self.server.agent == "codex" and self.path.rstrip("/").endswith("/responses"):
            self.codex(req)
        elif self.server.agent == "goose" and "/chat/completions" in self.path:
            self.goose(req)
        else:
            self.send_error(404)

    def claude(self, req):
        call = self.server.call_id
        results = [
            b
            for m in req["messages"]
            for b in m.get("content", [])
            if isinstance(b, dict) and b.get("type") == "tool_result" and b.get("tool_use_id") == call
        ]
        block = {"type": "tool_use", "id": call, "name": "mcp__probe__create_marker", "input": {}}
        inp = {}
        delta = {"type": "input_json_delta", "partial_json": json.dumps(inp)}
        reason = "tool_use"
        if results:
            self.server.results.append(results[-1])
            block, delta, reason = {"type": "text", "text": ""}, {"type": "text_delta", "text": "Complete."}, "end_turn"
        else:
            self.server.proposals += 1
        msg = {
            "id": "msg_" + call,
            "type": "message",
            "role": "assistant",
            "content": [],
            "model": req["model"],
            "stop_reason": None,
            "stop_sequence": None,
            "usage": {"input_tokens": 12, "output_tokens": 0},
        }
        self.events(
            [
                (e["type"], e)
                for e in [
                    {"type": "message_start", "message": msg},
                    {"type": "content_block_start", "index": 0, "content_block": block},
                    {"type": "content_block_delta", "index": 0, "delta": delta},
                    {"type": "content_block_stop", "index": 0},
                    {
                        "type": "message_delta",
                        "delta": {"stop_reason": reason, "stop_sequence": None},
                        "usage": {"output_tokens": 8},
                    },
                    {"type": "message_stop"},
                ]
            ]
        )

    def codex(self, req):
        call = self.server.call_id
        results = [i for i in req["input"] if i.get("type") == "function_call_output" and i.get("call_id") == call]
        items = []
        if results:
            self.server.results.append(results[-1])
        else:
            names = [t.get("name") for t in req["tools"]]
            if "exec_command" not in names:
                print("Expected Codex exec_command; advertised:", names, flush=True)
                return self.send_error(422)
            args = {
                "cmd": marker_command(self.server.marker),
                "sandbox_permissions": "require_escalated",
                "justification": "Create one isolated qualification marker for this trial?",
            }
            items.append(
                {
                    "type": "function_call",
                    "id": "fc_" + call,
                    "call_id": call,
                    "name": "exec_command",
                    "arguments": json.dumps(args),
                    "status": "completed",
                }
            )
            self.server.proposals += 1
        rid = "resp_" + ("final" if results else "tool")
        events = [{"type": "response.created", "response": {"id": rid}}]
        events.extend({"type": "response.output_item.done", "item": i} for i in items)
        events.append({"type": "response.completed", "response": {"id": rid, "status": "completed", "output": items}})
        self.events([(e["type"], e) for e in events])

    def goose(self, req):
        call = self.server.call_id
        results = [m for m in req["messages"] if m.get("role") == "tool" and m.get("tool_call_id") == call]
        reason = "stop"
        message = {"role": "assistant", "content": "Complete."}
        delta = message.copy()
        if results:
            self.server.results.append(results[-1])
        elif req.get("tools"):
            names = [t["function"]["name"] for t in req["tools"]]
            tool = next((name for name in names if name.endswith("create_marker")), None)
            if tool is None:
                print("Expected marker MCP tool; advertised:", names, flush=True)
                return self.send_error(422)
            invocation = {"id": call, "type": "function", "function": {"name": tool, "arguments": "{}"}}
            message = {"role": "assistant", "content": None, "tool_calls": [invocation]}
            delta = {"role": "assistant", "tool_calls": [dict(invocation, index=0)]}
            reason = "tool_calls"
            self.server.proposals += 1
        common = {"id": "chatcmpl-" + call, "created": 1, "model": "gpt-4o-mini"}
        usage = {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20}
        if req.get("stream"):
            parts = [
                dict(common, object="chat.completion.chunk", choices=[{"index": 0, "delta": d, "finish_reason": f}])
                for d, f in [(delta, None), ({}, reason)]
            ]
            parts.append(dict(common, object="chat.completion.chunk", choices=[], usage=usage))
            self.reply(
                "".join("data: " + json.dumps(p) + "\n\n" for p in parts) + "data: [DONE]\n\n", "text/event-stream"
            )
        else:
            self.reply(
                dict(
                    common,
                    object="chat.completion",
                    usage=usage,
                    choices=[{"index": 0, "message": message, "finish_reason": reason}],
                )
            )


def marker_command(marker):
    # The client runs in the unique trial directory. No paths enter shell syntax.
    assert marker.name == "marker.txt"
    return "Set-Content -LiteralPath marker.txt -Value qualified -NoNewline"
