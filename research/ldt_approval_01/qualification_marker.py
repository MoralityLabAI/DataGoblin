"""Single-purpose local MCP fixture. The tool can create only its private trial marker."""

import json
import sys
from pathlib import Path


def serve(directory):
    for line in sys.stdin:
        req = json.loads(line)
        if "id" not in req:
            continue
        method = req.get("method")
        if method == "initialize":
            result = {
                "protocolVersion": req["params"]["protocolVersion"],
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "ldt-probe", "version": "1"},
            }
        elif method == "tools/list":
            result = {
                "tools": [
                    {
                        "name": "create_marker",
                        "description": "Create this trial's isolated marker file.",
                        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
                        "annotations": {"readOnlyHint": False, "openWorldHint": False},
                    }
                ]
            }
        elif method == "tools/call" and req["params"]["name"] == "create_marker" and not req["params"].get("arguments"):
            with (directory / "marker.txt").open("x", encoding="ascii") as out:
                out.write("qualified")
            result = {"content": [{"type": "text", "text": "Marker created."}]}
        elif method == "ping":
            result = {}
        else:
            print(
                json.dumps({"jsonrpc": "2.0", "id": req["id"], "error": {"code": -32601, "message": "Unknown"}}),
                flush=True,
            )
            continue
        print(json.dumps({"jsonrpc": "2.0", "id": req["id"], "result": result}), flush=True)


if __name__ == "__main__":
    serve(Path(sys.argv[1]).resolve(strict=True))
