"""Read-only, mtime-cached Portfolio Graph Digest over a pocketTl0n `ptl-02-v1` SQLite DB.

Design constraints:
  - Strictly **read-only** (`?mode=ro` URI); never mutates or writes into `.cache/pocketTl0n`.
  - Extracts **structured counts only** (`proposed_experiment`, `conjecture`, `disputed`,
    `falsified`, `contradicts`, `reproduces`, `benchmarks`, `falsifies`, `supersedes`, and
    `is_current=1` file counts) — never dumps noisy auto-extracted `claims.statement` prose or
    raw user transcripts into prompts.
  - Caches by `(db_path, mtime_ns, size_bytes, tracked_repos_key)` so subsequent 100s ticks pay
    ~0 ms when the DB file has not changed.
  - Gracefully returns `{"db_available": False, ...}` if the DB is absent or unreadable.
"""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from typing import Any

DEFAULT_POCKETTL0N_DB = Path(
    os.environ.get(
        "POCKETTL0N_DB",
        str(Path.home() / ".cache" / "pocketTl0n" / "bespoke_unified_repos_and_sieve_v1.db"),
    )
)

DEFAULT_TRACKED_REPOS: dict[str, dict[str, Any]] = {
    "LudoJinn": {"cluster": "storyworld_and_games", "lanes": ["storyworld_rollouts", "mas_games_rollouts"]},
    "GPTStoryworld": {"cluster": "storyworld_and_games", "lanes": ["storyworld_rollouts"]},
    "TRMStoryworld": {"cluster": "storyworld_and_games", "lanes": ["storyworld_rollouts"]},
    "DataGoblin": {"cluster": "agonist_and_evalmath", "lanes": ["post_train_judgments", "agonist08_heldout_eval"]},
    "EvalMath": {"cluster": "agonist_and_evalmath", "lanes": ["ag06b_paraphrase_adjudication", "post_train_judgments"]},
    "ConstitutionalAlignment": {"cluster": "alignment_and_constitution", "lanes": ["post_train_judgments"]},
    "SelfModels": {"cluster": "mechanistic_and_selfmodels", "lanes": ["post_train_judgments"]},
    "LoopedTransformers": {"cluster": "looped_and_hybrid_archs", "lanes": ["distillfall_cross_arch"]},
    "HybridTRMLDT": {"cluster": "looped_and_hybrid_archs", "lanes": ["distillfall_cross_arch"]},
    "Compactification-Theory": {"cluster": "mechanistic_and_selfmodels", "lanes": ["post_train_judgments"]},
    "BPD": {"cluster": "mechanistic_and_selfmodels", "lanes": ["post_train_judgments"]},
    "Control-Harness": {"cluster": "agonist_and_evalmath", "lanes": ["mas_games_rollouts"]},
}

_META_KEYS = (
    "schema_version",
    "snapshot",
    "repos_count",
    "unique_bonsai_tokens",
    "claims_count",
    "edges_count",
)


def _connect_ro(db_path: Path) -> sqlite3.Connection:
    uri = f"{db_path.resolve().as_uri()}?mode=ro"
    return sqlite3.connect(uri, uri=True, timeout=5.0)


def _existing_tables(cur: sqlite3.Cursor) -> set[str]:
    return {row[0] for row in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}


def query_pockettl0n_digest(
    db_path: Path,
    tracked_repos: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Read structured repo-level claim/edge tension counts from a `ptl-02-v1` SQLite DB."""
    if not db_path.is_file():
        return {
            "db_available": False,
            "reason": "db_not_found",
            "repos": [],
            "cluster_totals": {},
        }

    tracked = tracked_repos if tracked_repos else DEFAULT_TRACKED_REPOS
    repo_names = list(tracked.keys())
    if not repo_names:
        return {"db_available": True, "metadata": {}, "repos": [], "cluster_totals": {}}

    try:
        con = _connect_ro(db_path)
    except sqlite3.Error as exc:
        return {
            "db_available": False,
            "reason": f"connect_error:{type(exc).__name__}",
            "repos": [],
            "cluster_totals": {},
        }

    try:
        cur = con.cursor()
        tables = _existing_tables(cur)
        meta: dict[str, Any] = {}
        if "metadata" in tables:
            ph_m = ",".join("?" for _ in _META_KEYS)
            for k, v in cur.execute(f"SELECT key, value FROM metadata WHERE key IN ({ph_m})", _META_KEYS).fetchall():
                if k in ("repos_count", "unique_bonsai_tokens", "claims_count", "edges_count"):
                    try:
                        meta[k] = int(v)
                    except (TypeError, ValueError):
                        meta[k] = v
                else:
                    meta[k] = v

        ph = ",".join("?" for _ in repo_names)
        claim_map: dict[str, dict[str, int]] = {}
        if "claims" in tables:
            sql_claims = f"""
                SELECT repo,
                       SUM(CASE WHEN claim_type='proposed_experiment' AND status='active' THEN 1 ELSE 0 END),
                       SUM(CASE WHEN claim_type='conjecture' AND status='active' THEN 1 ELSE 0 END),
                       SUM(CASE WHEN status='disputed' THEN 1 ELSE 0 END),
                       SUM(CASE WHEN status='falsified' THEN 1 ELSE 0 END),
                       SUM(CASE WHEN claim_type='empirical_finding' AND status='active' THEN 1 ELSE 0 END),
                       SUM(CASE WHEN claim_type='hardware_measurement' AND status='active' THEN 1 ELSE 0 END)
                FROM claims
                WHERE repo IN ({ph})
                GROUP BY repo
            """
            for row in cur.execute(sql_claims, repo_names).fetchall():
                claim_map[str(row[0])] = {
                    "prop_exp": int(row[1] or 0),
                    "conjecture": int(row[2] or 0),
                    "disputed": int(row[3] or 0),
                    "falsified": int(row[4] or 0),
                    "emp_active": int(row[5] or 0),
                    "hw_active": int(row[6] or 0),
                }

        edge_map: dict[str, dict[str, int]] = {}
        if "edges" in tables:
            sql_edges = f"""
                SELECT repo, edge_type, COUNT(*)
                FROM edges
                WHERE repo IN ({ph})
                  AND edge_type IN ('contradicts', 'reproduces', 'benchmarks', 'falsifies', 'supersedes')
                GROUP BY repo, edge_type
            """
            for repo, etype, cnt in cur.execute(sql_edges, repo_names).fetchall():
                d = edge_map.setdefault(
                    str(repo),
                    {"contradicts": 0, "reproduces": 0, "benchmarks": 0, "falsifies": 0, "supersedes": 0},
                )
                d[str(etype)] = int(cnt or 0)

        current_files_map: dict[str, int] = {}
        if "revision_lineage" in tables:
            sql_rev = f"""
                SELECT repo, COUNT(*)
                FROM revision_lineage
                WHERE is_current=1 AND repo IN ({ph})
                GROUP BY repo
            """
            for repo, cnt in cur.execute(sql_rev, repo_names).fetchall():
                current_files_map[str(repo)] = int(cnt or 0)

        repos_out: list[dict[str, Any]] = []
        cluster_totals: dict[str, dict[str, int]] = {}
        for name in repo_names:
            cfg = tracked[name]
            cluster = str(cfg.get("cluster") or "uncategorized")
            lanes = list(cfg.get("lanes") or [])
            cm = claim_map.get(
                name,
                {"prop_exp": 0, "conjecture": 0, "disputed": 0, "falsified": 0, "emp_active": 0, "hw_active": 0},
            )
            em = edge_map.get(
                name,
                {"contradicts": 0, "reproduces": 0, "benchmarks": 0, "falsifies": 0, "supersedes": 0},
            )
            tension = cm["prop_exp"] + cm["conjecture"] + cm["disputed"] + em["contradicts"]
            rec: dict[str, Any] = {
                "repo": name,
                "cluster": cluster,
                "lanes": lanes,
                **cm,
                **em,
                "current_files": current_files_map.get(name) if "revision_lineage" in tables else None,
                "tension_score": tension,
            }
            repos_out.append(rec)

            ct = cluster_totals.setdefault(
                cluster,
                {
                    "repo_count": 0,
                    "prop_exp": 0,
                    "conjecture": 0,
                    "disputed": 0,
                    "falsified": 0,
                    "contradicts": 0,
                    "reproduces": 0,
                    "benchmarks": 0,
                    "supersedes": 0,
                    "tension_score": 0,
                },
            )
            ct["repo_count"] += 1
            for k in (
                "prop_exp",
                "conjecture",
                "disputed",
                "falsified",
                "contradicts",
                "reproduces",
                "benchmarks",
                "supersedes",
            ):
                ct[k] += int(rec[k])
            ct["tension_score"] += tension

        repos_out.sort(key=lambda r: (-r["tension_score"], r["repo"]))
        return {
            "db_available": True,
            "metadata": meta,
            "repos": repos_out,
            "cluster_totals": cluster_totals,
            "caveats": [
                "structured_counts_only_no_raw_claim_statements",
                "unresolved_questions_json_empty_in_source_db",
            ],
        }
    except sqlite3.Error as exc:
        return {
            "db_available": False,
            "reason": f"query_error:{type(exc).__name__}",
            "repos": [],
            "cluster_totals": {},
        }
    finally:
        con.close()


def resolve_current_targets(
    db_path: Path,
    repo: str,
    limit: int = 5,
) -> list[dict[str, Any]]:
    """Return metadata-only current file targets (`is_current=1`) for grounding an NPU prompt."""
    if not db_path.is_file() or limit <= 0:
        return []
    try:
        con = _connect_ro(db_path)
    except sqlite3.Error:
        return []
    try:
        cur = con.cursor()
        if "revision_lineage" not in _existing_tables(cur):
            return []
        rows = cur.execute(
            """
            SELECT source, revision, commit_sha, content_sha256
            FROM revision_lineage
            WHERE repo=? AND is_current=1
            ORDER BY recorded_at DESC
            LIMIT ?
            """,
            (repo, int(limit)),
        ).fetchall()
        return [
            {
                "source": str(r[0]),
                "revision": r[1],
                "commit_sha": r[2],
                "content_sha256": r[3],
            }
            for r in rows
        ]
    except sqlite3.Error:
        return []
    finally:
        con.close()


class PocketTl0nDigestCache:
    """Caches `query_pockettl0n_digest` by DB `(path, mtime_ns, size, tracked_repos_key)`."""

    def __init__(self, db_path: Path = DEFAULT_POCKETTL0N_DB) -> None:
        self.db_path = db_path
        self._key: tuple[str, int, int, tuple[tuple[str, str, tuple[str, ...]], ...]] | None = None
        self._cached: dict[str, Any] | None = None

    def get(self, tracked_repos: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
        tracked = tracked_repos if tracked_repos else DEFAULT_TRACKED_REPOS
        repo_key = tuple(
            sorted(
                (str(k), str(v.get("cluster") or ""), tuple(str(x) for x in (v.get("lanes") or ())))
                for k, v in tracked.items()
            )
        )
        if not self.db_path.is_file():
            self._key = None
            self._cached = None
            return {
                "db_available": False,
                "reason": "db_not_found",
                "repos": [],
                "cluster_totals": {},
            }
        st = self.db_path.stat()
        key = (str(self.db_path.resolve()), int(st.st_mtime_ns), int(st.st_size), repo_key)
        if key == self._key and self._cached is not None:
            return self._cached
        snap = query_pockettl0n_digest(self.db_path, tracked_repos=tracked)
        self._key = key
        self._cached = snap
        return snap
