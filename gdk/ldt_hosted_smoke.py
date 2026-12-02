"""Offline public integration of the real GDK, authenticated adapter, verifier and export."""
from __future__ import annotations

import http.client
import json
import sys
import tempfile
import threading
from http.server import HTTPServer
from pathlib import Path
from unittest.mock import patch

import ci_smoke
import ldt_smoke

from datagoblin.hillclimb.resources import ResourceManager
from datagoblin.ldt.acquisition_transfer_gym import benchmark
from datagoblin.ldt.hosted_adapter import MAX_TURNS, MODEL, ROUTE, adapter
from datagoblin.ldt.hosted_capture import investigate
from datagoblin.ldt.hosted_custody import freeze
from datagoblin.ldt.rollout_audit import SCHEMA, semantic_fingerprint


def main(binary: Path, use_cap: bool) -> None:
    resources = ResourceManager(ci_smoke.ROOT) if use_cap else None
    with tempfile.TemporaryDirectory() as tmp, HTTPServer(("127.0.0.1", 0), ci_smoke.Endpoint) as provider:
        directory = Path(tmp)
        thread = threading.Thread(target=provider.serve_forever, daemon=True)
        thread.start()

        def offline(payload):
            assert payload["model"] == MODEL and payload["tools"]
            conn = http.client.HTTPConnection("127.0.0.1", provider.server_port, timeout=10)
            try:
                conn.request("POST", ROUTE, json.dumps(payload))
                return json.loads(conn.getresponse().read())
            finally:
                conn.close()

        cfg = {"task_id": "hosted-public-fixture", "version": "1", "split": "train", "alphabet": 2,
               "state_bound": 2, "teacher": ldt_smoke.TEACHER}
        config = directory / "task.json"
        cfg_hash = freeze(config, cfg)
        custody = directory / "custody.json"
        freeze(custody, {"schema": SCHEMA, "split_inventory_complete": True, "tasks": [{
            "task_id": cfg["task_id"], "version": "1", "split": "train", "lineage_id": "scripted-public",
            "config": config.name, "config_sha256": cfg_hash, "semantic_sha256": semantic_fingerprint(cfg)}]})
        packets = []
        try:
            for mode, script in (("clean", ldt_smoke.scripted), ("repair", ldt_smoke.repair_script)):
                state = directory / mode
                state.mkdir()
                with patch.object(ci_smoke, "native_script", script), adapter(offline, limit=MAX_TURNS) as bridge:
                    port, token = bridge
                    assert investigate(binary, config, state, port, token, recovery=mode == "repair",
                                       resources=resources) == 0
                raw = (state / "receipts.jsonl").read_bytes()
                assert token.encode() not in raw and json.loads(raw)["ldtOutcome"]["state"] == "verified"
                packets.append(raw)
        finally:
            provider.shutdown()
            thread.join()
        receipts = directory / "public-scripted.jsonl"
        receipts.write_bytes(b"".join(packets))
        result = benchmark(custody=custody, receipts=receipts)
        manifest = result["runs"][0]["manifest"]
        assert result["status"] == "pass" and result["byte_digest_parity"]
        assert manifest["counts"]["accepted"] == manifest["counts"]["repair_accepted"] == 1
        assert manifest["acquisition_candidate_rows"] > 0 and manifest["training_ready"] is False
        print("Public scripted GDK: clean and repaired proofs verified; all five export digests match.")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(strict=True), "--cap" in sys.argv[2:])
