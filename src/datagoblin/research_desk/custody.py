"""Register evaluator-owned CI-13 frontier cohorts before training export."""

import json

from datagoblin.hashing import sha256_json

from .desk import save_new

SCHEMAS = {"ci-inky-hill-v1", "ci-inky-route-v1"}


def register_ci13(state, suite_path, freeze_path):
    freeze = json.loads(freeze_path.read_bytes())
    suite = json.loads(suite_path.read_bytes())
    fingerprint = sha256_json(suite)
    rows = suite["confirmation"]
    if (freeze.get("schema") not in SCHEMAS or freeze.get("suite_sha256") != fingerprint
            or len(rows) != freeze["counts"]["confirmation"] or not rows):
        raise ValueError("suite does not match its frozen CI-13 registration")
    identities = set()
    for row in rows:
        if row["split"] != "confirmation" or not row["semantics"]:
            raise ValueError("expected native confirmation rows")
        for identity in row["semantics"]:
            if (not isinstance(identity, str) or len(identity) != 64
                    or any(char not in "0123456789abcdef" for char in identity)):
                raise ValueError("invalid CI-13 semantic fingerprint")
            identities.add(identity)
    store = state / "frontier-inventory"
    store.mkdir(parents=True, exist_ok=True)
    receipt = {"schema": "research-desk.frontier/v1", "suite_sha256": fingerprint,
               "count": len(rows), "semantic_identities": sorted(identities)}
    path = store / f"{fingerprint}.json"
    try:
        save_new(path, receipt)
    except FileExistsError:
        if json.loads(path.read_bytes()) != receipt:
            raise ValueError("frontier inventory differs from registered cohort") from None
    return {key: receipt[key] for key in ("schema", "suite_sha256", "count")}
