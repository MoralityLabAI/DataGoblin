# DataGoblin repository audit, 11 December 2026

**Commit audited:** `515dc9aa4b070d53f2f0b270f1ddb2de2eb921a2` (`master`, PR #319, 2026-12-11)
**Scope:** read-only review of packaging, CI, security, the core package, research claims, seal hygiene, licensing and repo hygiene.
**Execution:** clean venv (Python 3.12, `pip install -e ".[dev]"`), CPU only. No sealed or steward label files were opened, and no external parties were contacted.

## Verdict

**Better engineered than BPD. Its integrity guarantees are mostly convention.** The repo has:
- a real `[build-system]` and one repo-wide CI gate (`ci.yml`);
- LF normalization and top-level `permissions:` on every workflow;
- no tracked secrets, no `shell=True`/`exec`/`pickle`/unsafe `yaml.load`, and `torch.load(weights_only=True)` everywhere;
- a tracked tree of only 30.7 MB, with no weights binaries and no ignored-but-tracked files.

The headline research numbers match their documents, and negative results are reported plainly. However, three central claims are enforced by convention, not by code:
1. **"Independently verified" evidence authority.** Anyone in-process can mint a verification receipt.
2. **The "independent verifier".** It shares its label function with the generator.
3. **"Sealed" heldout sets.** Their seeds are public in tracked preregistrations.

The single LDT result labelled "confirmed" (v15) rests on n=16 with no interval and did not transfer.

| Area | Grade | One-line reason |
|---|---|---|
| Negative-result honesty / number fidelity | **A-** | v14 0.625, v15 0.8125, tournament 0/12 and v16's 12 receipts all match their docs |
| Packaging / CI baseline | **B** | Installable; repo-wide pytest+ruff gate; but no lockfile, actions not SHA-pinned, lint red on master |
| Code hygiene / safety primitives | **B+** | No dangerous deserialization or shell; hill-climb allowlist holds |
| Authority / verification model | **C-** | Self-minted receipts, a shared solver, fake property tests, a derivable eval seed |
| Seal enforcement / statistics | **C-** | Public heldout seeds, labels generated in-process, about 10 sequential joins with no correction, n=16 "confirmation" |
| Licensing / attribution | **C** | Vendored corpus is permissive and its LICENSE files are kept, but there is no root LICENSE and the notices are inaccurate |
| Type safety | **D** | `mypy --strict` is configured but cannot run; on `src/` it reports 2,560 errors in 166 files; it is not in CI |

## Verified by execution

| Check | Result |
|---|---|
| `pip install -e ".[dev]"` (clean venv) | OK |
| `python -m datagoblin demo --seed 7` | OK (42 files written, offline) |
| `pytest` (default) | **Aborts at collection on Windows.** `creative_induction/run.py` imports POSIX-only `fcntl`. |
| `pytest --continue-on-collection-errors` | 823 collected; **8 failed, 1 collection error**, the rest passed or skipped. All 9 are Windows-portability issues: `fcntl`/`resource` imports, `psutil` required on Windows but absent from `[dev]`, `tokens_per_second = total / elapsed` dividing by zero at Windows clock resolution (`creative_induction/teacher.py:179`, a latent crash on any platform), and a test that hashes LF text after `write_text` emitted CRLF. Linux CI was not re-run here. |
| `ruff check .` | **1 error on master:** F402 at `creative_induction/teacher.py:137`, present since 2026-12-03. Lint is in `ci.yml`, so either CI is red or ruff versions drift (ruff is unpinned). |
| `mypy` (configured) | Fails to start: `packages=["datagoblin"]` without `mypy_path=src` and without a `py.typed` marker. On `mypy src/datagoblin`: **2,560 errors in 166 files**. |
| Secrets scan | 0 hits (hf_/ghp_/github_pat_/sk-/AKIA/private keys); no tracked `.env`/`.pem` |

## Priority findings

### P0: integrity model (core)

1. **Verification receipts are self-minted.** `EvidenceVerification.issue()` (`research/membrane.py:59-85`) accepts any caller-chosen `verifier_id` and `evidence_type`.
   - The `receipt_hash` is an unkeyed sha256 of the receipt's own fields.
   - Trust is a string allowlist on `verifier_id` (`:148`).
   - The self-verification check compares that string with the free-text `asserted_by`.
   - `demo.py:108-114` issues the receipt from orchestration code, not from the verifier.
   - `tests/unit/test_domain.py:113-148` promotes a MODEL_INFERRED claim using a test-minted receipt.

   **Fix:** only the verifier issues receipts, through a capability object or keyed MAC, and receipts must reference artifacts that are checked to exist and pass.
2. **The independent verifier is not independent.** `environments/causal_switches/verifier.py:11` imports `exact_label` from `solver.py`, the same function `generator.py:10,63` uses to label rows. This catches post-hoc tampering only, never a wrong generator or solver. It also never checks `features` against `mechanics`.
3. **The build stage is disconnected and its tests are faked.**
   - `builders/template_builder.py:57` writes `{"boundary_cases_passed": True}` without running anything, and `BuildResult` is always accepted.
   - The harness regenerates training data with `seed+202` (`harness/runner.py:44-50`), so the learner never consumes the built artifact whose hash goes into `ExperimentRecord.build_artifact_hashes`.
4. **The "private" eval seed is derivable.** It is `seed + 900_001` (`harness/runner.py:51`), and `public_demo_seed` is published. Train manifests carry an unsalted `sha256({namespace, seed})`, which is brute-forceable for small ints.
5. **`evaluation_leakage` is a substring blacklist.** `constitution/validator.py:127-135` matches "hidden", "evaluation_seed" and "expected_answer", so `eval_seeds`, `test_labels` and `heldout_targets` all pass. Namespace separation is an exact-string inequality.

   Self-certification is blocked only for ENVIRONMENT_VERIFIED. INDEPENDENT_HARNESS with an empty or self-referential `verified_by` passes.

### P0: seals and statistics (research)

6. **The heldout seeds are public.**
   - Every LDT preregistration tracks `heldout_seed` (v2 911, v3 1429, v10 6263, v11 7349, v12 8297, v14 10211, v15 11213, v16 19333, and others).
   - The generators are deterministic, and `experiments/ldt_structured_array_v8.py:357` writes the heldout labels to `out_dir/private_steward/` in the same process as the development data.
   - Anyone with the checkout, agents included, can regenerate the labels, so "no label opened" is operator attestation.

   **Fix:** draw seeds from a steward-held secret, or commit only a salted hash and reveal it afterwards. Generate heldout data in a separate steward-only invocation.
7. **The orchestrator MCP can read steward data.** `mcp/errors.py:18-19` allows reads anywhere under `examples/`, `runs/` and `configs/` and writes anywhere under `runs/`, with no deny rule.
   - The demos write `runs/<out>/private_steward/sealed_labels.jsonl` and list that path back to the model.
   - `docs/data_collection_etiquette.md:101` tells users to keep real sealed labels under `runs/`.
   - The hill-climb `_resolve_path` (`hillclimb/service.py:377-397`) accepts any path in the checkout.
   - `.gitignore` covers `sealed_steward/` and `sealed_labels.jsonl` but not `private_steward/`, the directory the code actually uses.
8. **v15 is called "independently confirmed" at 13/16 with no interval.** The Wilson 95% interval is about [0.57, 0.93], whose low end is below the 0.65 gate. v14's 10/16 (about [0.39, 0.82]) is not statistically distinguishable. The next downstream test scored 0/12.

   About 10 sealed joins were spent sequentially (v1-v6, v10, v14, v15, tournament v2) on surfaces from one author-controlled generator family. Each later design was shaped by earlier heldout outcomes (v15 explicitly targeted v14's heldout weaknesses). There is no cross-version reveal ledger and no multiplicity correction.

### P1: security and supply chain

9. **The GDK loopback check is a prefix match.** `gdk/src/main.rs:58-60` (`starts_with("http://127.0.0.1:")`) accepts `http://127.0.0.1:1@evil.host/v1`. The URL is operator-supplied, not model-supplied. The Python `is_loopback_url` parses correctly.
10. **The two MCP servers share a writable `runs/`.** The orchestrator's write tools can overwrite `runs/hillclimb/ledger.jsonl` or the hill-climb run outputs that `record_result` reads metrics from.

   The ledger hash chain has no key and no external head anchor. Truncating its tail leaves a valid chain, contrary to the `hillclimb/ledger.py:3` docstring. `record_result` and `decide` read state outside the append lock (`service.py:588,617`).
11. **CI supply chain.**
   - 0 actions are SHA-pinned (checkout ×73, setup-python ×72, upload-artifact ×54, `dtolnay/rust-toolchain@stable`).
   - There is no lockfile, and 46 workflows run unpinned `pip install -e`.
   - 5 MeTTa workflows have `contents: write` and keep checkout credentials while installing unpinned packages.
   - `datagoblin-gdk.yml:54,57` run `cargo build --locked || cargo build`, which defeats the lock.
12. **Ingestion and provenance.**
   - `adapters/upstream_registry.py:167-213` records but never enforces the expected upstream commit.
   - `logical_name` and the globs are joined without a containment check.
   - The hill-climb imports code from unpinned sibling checkouts (`../vramorama/python`).
   - HRM `from_pretrained` has no `revision=` pin, though `trust_remote_code` and download are correctly off by default.

The hill-climb allowlist holds: commands are argv lists, the model never picks the executable, and paths are resolved and contained. No escape was found.

### P1: licensing and claims

13. **The repo has no root LICENSE** and no `license` in `pyproject.toml`, while it redistributes 1,375 third-party `.metta` files from 12 repos. Those files are MIT (1,162) or Apache-2.0 (213). No copyleft or unlicensed source was found, and all 12 LICENSE files plus 4 NOTICE files are kept in `MeTTa/training_data/licenses/`. The surrounding notices are wrong:
   - `THIRD_PARTY_NOTICES.md` omits the corpus and claims "clean-room implementations… rather than copied source";
   - `MeTTa/ATTRIBUTION.md` lists 3 repos;
   - `MeTTa/README.md` and the root README say "196 files from three MIT repositories";
   - `docs/upstream_inventory.md` has no MeTTa entries.
14. **The game-design source index admits a `.claude/settings.local.json` as `training_ready`.** That is a local agent-configuration file and should never be training data.

   `training/data/aleph_10b_mix.json` lists proprietary-model distillation datasets (Claude, GPT-5.5/Codex distills) as `candidate_pending_review`; review the provider terms before admission. No proprietary teacher outputs are committed.
15. **Stale documentation.**
   - `docs/non_claims.md` still describes only the v0.1 toy and does not cover the LDT chain, the tournaments, the Aleph pilot or the "confirmed" language.
   - `docs/model_training_roadmap.md` calls weight training "optional future work", contradicting the Aleph pilot.
   - README L163-249 is an 86-line run-on changelog with no status table.
   - README L167 and `training/README.md:18` contain literal `\n` sequences.
   - `papers/LoopedTransformers/2026-12-04-continuous-learning-chat.pdf` is an agent chat transcript.
   - All 84 checked relative links resolve.

**What is established:**
- a thorough custody, receipt and preregistration pipeline;
- honest negatives for v10-v14, tournament v2 and v16;
- a 1B training runner with exact restart parity (10M-token engineering pilot only; receipts are on the PR 74 branch, not master);
- RTA-03's finite-model results.

**Not established:**
- generalization of any LDT architecture;
- any real-model capability (the only real-model probe, Inkling via Tinker, returned 8/8 malformed);
- Aleph model quality;
- that seals held beyond attestation;
- anything outside author-generated synthetic surfaces.

### P2: hygiene

16. **Trained parameters are committed despite AGENTS.md:**
   - `training/rlt_gym/hypergame_taste/mtr02{a,b,c}_weights.json`, about 1.3-1.7 MB each;
   - many generated run receipts.

   Also:
   - `pre-train/data-sets/game-design/{manifests,hf-index}/source_index.jsonl` are byte-identical (2.3 MB each);
   - `tests/fixtures/dcf16/heldout.jsonl.gz` holds 2 "heldout sample" rows from an external set; confirm it is not real heldout data.
17. **Helpers are duplicated.** There are about 40 local `sha256*`/`canonical*` copies, while `datagoblin.hashing` and `serialization` exist. The redaction regexes are copied 4 times, and 6 near-identical `run_*_capped_wsl.ps1` wrappers exist.

   `pre-train/` (corpus) and `pre-trains/` (run reports) have confusingly close names.
18. **The wheel only works in editable mode.** `src` imports top-level `Agonist`, and `DEFAULT_LANES` resolves `configs/` via `parents[3]`. 34 tests rely on cwd being on `sys.path`.
19. **Branch sprawl:**
   - 428 remote branches, 357 unmerged;
   - 429 commits across branches in the last 7 days versus 18 on master;
   - a 480 MiB local pack versus a 30.7 MB tree.

   About 7 workflows cannot run from master, and 5 download hardcoded run IDs whose artifacts have likely expired.

## Recommended sequence

1. **Authority:**
   - make receipts verifier-issued, with a capability or MAC;
   - give the verifier its own label implementation;
   - make the harness consume builder outputs and run real property tests;
   - include the seed in `experiment_id`;
   - derive eval seeds from a secret.
2. **Seals:**
   - use steward-held or committed-hash heldout seeds and generate heldout data in a separate process;
   - add MCP and hill-climb deny rules for `**/private_steward/**` and `sealed*`, and ignore `private_steward/` in git;
   - keep a cross-version reveal ledger;
   - restate v15 as "passed the point-estimate gate on 13/16 arrays (Wilson 95% about 0.57-0.93); did not transfer".
3. **Repo health:**
   - fix F402;
   - pin ruff and add a constraints/lock file;
   - fix the mypy config (`mypy_path=src`, `py.typed`) and either adopt a baseline or drop `strict`;
   - SHA-pin actions;
   - remove `|| cargo build`;
   - parse URLs in the GDK;
   - guard `fcntl`, `resource` and `elapsed == 0`.
4. **Licensing:** add a root LICENSE, rewrite `THIRD_PARTY_NOTICES.md` to list all 12 vendored repos, purge the `.claude/settings.local.json` index entry, and record a ToS review for the distillation candidates.
5. **Docs:** replace the README changelog with a status table (tier, n, interval, reveal spent, outcome), and update `non_claims.md` and the roadmap.
