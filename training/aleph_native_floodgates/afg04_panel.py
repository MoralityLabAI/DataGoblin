"""AFG-04 token panel: 48 source documents, sealed final-test split.

Documents 1-8 of each category are the AFG-03 documents with the same
windows (same group names and seeds). Four new documents per category
are added. Per category: documents 1-4 train, 5-6 CAL, 7-9 development,
10-12 sealed test (2 windows each): 32/16/24 open rows and 24 sealed
rows. The sealed rows go to a separate file that the runners never
read; the open panel carries only their root and group digests, so a
runner can prove the open splits are disjoint from them without seeing
them. Both files and a hash-only inventory are written locally.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import sysconfig
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

import afg03_panel as P  # noqa: E402

PANEL_SCHEMA = "aleph.afg04.token_panel.v1"
SEALED_SCHEMA = "aleph.afg04.sealed_test.v1"
SPLIT_OF = {1: "train", 2: "train", 3: "train", 4: "train", 5: "cal", 6: "cal",
            7: "dev", 8: "dev", 9: "dev", 10: "test", 11: "test", 12: "test"}

GENERAL = [
    "The harbor town wakes slowly in winter. Fishing boats stay tied to the pier for days at a time, and "
    "the gulls gather on the roofs of the empty warehouses along the waterfront.\n"
    "Only the bakery and the post office open before eight. By mid-morning a few people walk their dogs "
    "along the seawall, and the ferry to the island runs twice a day if the wind allows it.\n",
    "Our neighbor started keeping bees three summers ago. At first she had a single wooden hive at the "
    "bottom of the garden, painted pale yellow and shaded by an old apple tree.\n"
    "Now there are five hives, and every September she sells jars of honey from a table by the gate. "
    "The honey from the clover field is light and sweet, while the late batch is darker and stronger.\n",
    "The museum reopened after two years of repairs to its roof and heating. Visitors now enter through "
    "a new glass hall that connects the old stone building with the gallery added in the sixties.\n"
    "The first exhibition shows maps of the region drawn over four centuries. Some are painted on "
    "parchment, and one large sea chart still shows the ink stains left by a ship's navigator.\n",
    "Cycling to work takes me about twenty minutes when the weather is dry. The route follows a canal "
    "for most of the way, then climbs a short hill past the hospital and the football ground.\n"
    "In autumn the path is covered with wet leaves, so I ride more slowly and leave home a little "
    "earlier. On the worst days of winter I take the bus and read a book instead.\n",
]

MATH = [
    "A train travels 180 kilometers in 2 hours. Its average speed is distance divided by time, so "
    "the speed is 180 / 2 = 90 kilometers per hour.\n"
    "At the same speed, the time needed for 315 kilometers is 315 / 90 = 3.5 hours. In minutes that is "
    "3 hours and 30 minutes, since half an hour is 30 minutes.\n",
    "Find the least common multiple of 12 and 18. The multiples of 12 are 12, 24, 36, 48 and the "
    "multiples of 18 are 18, 36, 54, so the first common multiple is 36.\n"
    "Another way uses the formula lcm(a, b) = a * b / gcd(a, b). Here gcd(12, 18) = 6, so the "
    "least common multiple is 12 * 18 / 6 = 216 / 6 = 36, which matches.\n",
    "Expand (x + 3)^2. By the square of a sum, (a + b)^2 = a^2 + 2ab + b^2, so with a = x and b = 3 "
    "the result is x^2 + 6x + 9.\n"
    "Check with x = 2: the left side is (2 + 3)^2 = 25 and the right side is 4 + 12 + 9 = 25. The two "
    "sides agree, so the expansion is correct for this value.\n",
    "A rectangle has a perimeter of 30 centimeters and a length of 9 centimeters. The perimeter is "
    "2 times the length plus 2 times the width, so 30 = 18 + 2w.\n"
    "Subtracting 18 gives 2w = 12, so the width is w = 6 centimeters. The area of the rectangle is "
    "length times width, which is 9 * 6 = 54 square centimeters.\n",
]

CODE = ["sched.py", "queue.py", "glob.py", "netrc.py"]
RESEARCH = ["training/aleph_next/ARCH_SPECTRAL_PROTOCOL.md", "training/aleph_next/CONFIRM14_PROTOCOL.md",
            "training/aleph_next/CONFIRM_REASON_PROTOCOL.md", "training/aleph_rlt_placement/RECEIPT_PROTOCOL.md"]


def documents():
    docs = list(P.documents())
    stdlib = Path(sysconfig.get_paths()["stdlib"])
    for i, text in enumerate(GENERAL, 9):
        docs.append(("general", i, f"general-{i:02d}", text, {"kind": "authored"}))
    for i, text in enumerate(MATH, 9):
        docs.append(("math", i, f"math-{i:02d}", text, {"kind": "authored"}))
    for i, name in enumerate(CODE, 9):
        docs.append(("code", i, f"code-{Path(name).stem}", P.lf(stdlib/name),
                     {"kind": "python_stdlib", "path": name, "python": sys.version.split()[0]}))
    for i, rel in enumerate(RESEARCH, 9):
        docs.append(("research", i, f"research-{Path(rel).stem.lower()}", P.lf(ROOT/rel),
                     {"kind": "repository_file", "path": rel}))
    return docs


def root(ids):
    """Same root identity as AFG-03, so shared documents keep their roots."""
    return P.A.N.digest([P.A.PANEL_SCHEMA, ids])


def group_digest(group):
    return P.A.N.digest(["aleph.afg04.group", group])


def build(tokenizer_path):
    from tokenizers import Tokenizer

    raw = Path(tokenizer_path).read_bytes()
    if P.sha(raw) != P.A.TOKENIZER:
        raise ValueError("tokenizer is not the pinned SmolLM2 tokenizer.json")
    tok = Tokenizer.from_str(raw.decode("utf-8"))
    if tok.encode(P.TOKEN_CHECK[0], add_special_tokens=False).ids != P.TOKEN_CHECK[1]:
        raise ValueError("tokenizer self-check")
    open_rows, sealed_rows, manifest = [], [], []
    for category, index, group, text, source in documents():
        rng = random.Random(f"{P.SEED}:{group}")
        lengths = [rng.randint(12, 32), rng.randint(12, 32)]
        split = SPLIT_OF[index]
        for w, (_offset, ids) in enumerate(P.windows(tok, text, P.starts_for(category, text), lengths)):
            row = {"split": split, "group": group, "ids": ids}
            (sealed_rows if split == "test" else open_rows).append(row)
            manifest.append({"split": split, "category": category, "window": w, "tokens": len(ids),
                             "group": group if split != "test" else None, "group_digest": group_digest(group),
                             "source": source if split != "test" else {"kind": source["kind"]},
                             "source_sha256": P.sha(text.encode("utf-8")), "root": root(ids)})
    sealed = {"schema": SEALED_SCHEMA, "tokenizer_sha256": P.A.TOKENIZER, "rows": sealed_rows}
    sealed_raw = (json.dumps(sealed, sort_keys=True, separators=(",", ":"))+"\n").encode()
    panel = {"schema": PANEL_SCHEMA, "tokenizer_sha256": P.A.TOKENIZER, "rows": open_rows,
             "sealed_test": {"file_sha256": P.sha(sealed_raw),
                             "root_digests": sorted(root(r["ids"]) for r in sealed_rows),
                             "group_digests": sorted({group_digest(r["group"]) for r in sealed_rows})}}
    import afg04_depth
    _, receipt = afg04_depth.parse_panel(panel, 49152)
    check_sealed_disjoint(open_rows, sealed_rows)
    return panel, sealed_raw, manifest, receipt


def check_sealed_disjoint(open_rows, sealed_rows):
    for a in open_rows:
        for b in sealed_rows:
            n = min(len(a["ids"]), len(b["ids"]))
            if a["ids"][:n] == b["ids"][:n] or a["group"] == b["group"]:
                raise ValueError("sealed test overlaps an open split")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="fresh local directory")
    a = p.parse_args()
    panel, sealed_raw, manifest, receipt = build(a.tokenizer)
    a.out.mkdir(parents=True, exist_ok=False)
    raw = (json.dumps(panel, sort_keys=True, separators=(",", ":"))+"\n").encode()
    (a.out/"afg04-panel.json").write_bytes(raw)
    (a.out/"afg04-sealed-test.json").write_bytes(sealed_raw)
    inventory = {"schema": "aleph.afg04.panel_inventory.v1", "panel_file_sha256": hashlib.sha256(raw).hexdigest(),
                 "sealed_file_sha256": hashlib.sha256(sealed_raw).hexdigest(), "panel_receipt": receipt,
                 "rows": manifest}
    (a.out/"panel_inventory.json").write_bytes((json.dumps(inventory, sort_keys=True, indent=2)+"\n").encode())
    print(json.dumps({"panel_file_sha256": inventory["panel_file_sha256"],
                      "sealed_file_sha256": inventory["sealed_file_sha256"], **receipt}, sort_keys=True))


if __name__ == "__main__":
    main()
