"""Exercise the native read-only tool against the upstream loopback fixture."""

import argparse
import importlib.util
import json
import os
import subprocess
import tempfile
import threading
from pathlib import Path

from limit import cap


def smoke(binary, root, envelope):
    spec = importlib.util.spec_from_file_location("loopback_fixture", root / "apps/goose-gdk/tests/mock_provider.py")
    fixture = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixture)
    evidence = json.loads(envelope.read_bytes())
    if evidence.get("scope") != "synthetic_research_only" or "authorization_shadow" not in evidence:
        raise ValueError("missing synthetic shadow evidence")
    with tempfile.TemporaryDirectory() as tmp, fixture.Server(("127.0.0.1", 0), fixture.Handler) as server:
        server.requests, server.errors = [], []
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            env = dict(
                os.environ,
                OPENAI_API_KEY="mock-only",
                GOOSE_SELF_MODEL="gpt-4o-mini",
                GOOSE_SELF_BASE_URL=f"http://127.0.0.1:{server.server_port}",
                NO_PROXY="127.0.0.1",
            )
            result = subprocess.run(
                [str(binary.resolve()), str(envelope.resolve()), tmp, "Inspect the shadow evidence."],
                env=env,
                capture_output=True,
                timeout=110,
                check=True,
            )
            if server.errors or len(server.requests) != 2 or fixture.FINAL.encode() not in result.stdout:
                raise ValueError("loopback exchange failed")
            replies = [m for m in server.requests[-1]["messages"] if m["role"] == "tool"]
            if "authorization_shadow" not in json.dumps(replies):
                raise ValueError("missing shadow recommendation in tool response")
            files = list(Path(tmp).glob("*.jsonl"))
            with files[0].open(encoding="utf8") as src:
                records = [json.loads(line) for line in src]
            if len(files) != 1 or records[0]["evidence"] != evidence:
                raise ValueError("native receipt mismatch")
            return {
                "provider": "loopback_fixture",
                "provider_requests": 2,
                "receipt_records": len(records),
                "tool_replies": len(replies),
                "matched_envelope": True,
            }
        finally:
            server.shutdown()
            worker.join()


if __name__ == "__main__":
    cap()
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("binary", "root", "envelope"):
        cli.add_argument(k, type=Path)
    a = cli.parse_args()
    print(json.dumps(smoke(a.binary, a.root, a.envelope)))
