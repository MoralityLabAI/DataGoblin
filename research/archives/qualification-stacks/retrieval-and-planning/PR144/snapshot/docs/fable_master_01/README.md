# FABLE-MASTER-01

One portfolio entry point for the pinned Fable research campaigns. It preserves native task semantics, source commits, request IDs, and evaluator boundaries. All provider material is research-only; independent oracle data remains a separate pipeline.

## Coverage

The catalog includes the complete 25-adapter Distill registry and 19 campaign lanes:

| Path | Lanes |
| --- | --- |
| Native offline preparation | DISTILL-EXAMS, DG-COTP-02, LSA-WR-01, PROOF-COMPACT-BENCH |
| Import native public requests | DG-RPG-01, DG-RPG-02, DG-SRS-01, DG-LEAN-01, ESF-01, PROOF-COMPACT-REPAIR |
| Dependent public next-turn import | DISTILL-PROGRAMS |
| Bounded synchronous loopback bridge | GOBLINBENCH-SKILLS, GOBLINBENCH-RV21 |
| Offline/archival only | HG-EPD-01, GB-BF-02, HYPERGAME-TRILOGY, FABLE-ARCHIVE, DG-COTP-03, DISTILL-NEON-CAMPAIGN |

The registry stores exact repository commits and file blob hashes. Historical runs are references, not fresh jobs. This orchestrator does not silently call the old direct-payment entry points. It does not turn archived provider output into training data.

## Offline use

Run from the DataGoblin root after installing the project (or set PYTHONPATH=src):

    python -m datagoblin.fable_master catalog

Supply a JSON object mapping the four native preparation campaign IDs to **clean, pinned** local worktrees. Use separate DataGoblin worktrees for DG-COTP-02 and LSA-WR-01, because their pinned commits differ. Exact commits are in configs/fable_master_01/catalog.json. Existing private repos must already be authorized and cloned. The runner does not fetch private inputs or use an API key for preparation.

    python -m datagoblin.fable_master prepare-all --checkouts checkouts.json --out runs/fable_master/pilot

This produces one plan.json and each native bundle. Default pilot mode samples the original registered Distill families, 12 COTP public roots, eight LSA work problems, and 24 PCB packets. Use --profile full to expand the roster. Native LSA's request and host files are separate; only requests enter the master plan. PCB gold stays in the local native directory. Use --include to select preparation lanes, --limit to bound each selected lane, and --bundles to add previously prepared native imports. A plan is capped at 1024 requests; partition a larger portfolio.

    python -m datagoblin.fable_master import --campaign DG-SRS-01 --input reviewed-native-requests.json --out runs/srs.bundle.json
    python -m datagoblin.fable_master plan --bundles runs/srs.bundle.json runs/other.bundle.json --out runs/master-plan.json
    python -m datagoblin.fable_master inspect --plan runs/master-plan.json

Native imports accept a document with a requests list; each row has custom_id, system, user, optional root_id. PCB/repair imports accept native preview JSONL. The longitudinal program lane accepts a native external next-turn JSON containing prompt; run its original validator on the returned response before requesting the next turn. For RPG, SRS, Lean, and ESF, generate the public requests using the native campaign machinery, then import the reviewed request file. For native formats lacking that envelope, explicitly map the public request to it. This is a transport adapter, not an automatic replacement of each campaign's scientific verification. The wrapper does not execute actor-supplied code. Native public-packet preparation requires the corresponding local dependencies.

## Shared budget

Before any live call, reconcile every historical Fable ledger, batch, and synchronous campaign against provider billing. Stop other direct API runners. A reconciliation JSON must contain:

    {"all_prior_usage_reconciled":true,"legacy_runners_stopped":true,"historical_committed_micro_usd":0,"provider_limit_confirmed":true}

The zero above is a schema illustration, not an account estimate. Replace it with the reconciled committed usage in integer micro-USD, including ambiguous outstanding charges. Use an operator-reviewed rates JSON with model, api_version, rate_evidence, and standard and batch objects containing input, output, cache_creation, cache_read in USD per million tokens. No current pricing or balance is assumed. Do not reuse test fixture rates. Set an actual provider-side spending limit; local estimates and cached-token accounting cannot guarantee an external billing ceiling.

    python -m datagoblin.fable_master init --ledger runs/master.sqlite --cap-usd CAP --reserve-usd RESERVE --historical-usd RECONCILED --reconciliation reconciliation.json --rates reviewed-rates.json

Review the complete plan, not just its ID. A public-review JSON binds plan_sha256 and reviewer, with public_inputs_reviewed, no_gold_or_sealed, provider_use_authorized all explicitly true. Only then use the operator environment API key and:

    python -m datagoblin.fable_master submit --ledger runs/master.sqlite --plan runs/master-plan.json --archive runs/fable_master_private --approved-sha PLAN_SHA --public-review review.json --max-new-usd APPROVED_WAVE_CAP --execute

No generation takes place before approval, provider token counts, and an atomic reservation. Full request/response bytes are kept in a private archive, with native IDs and digests. A failed or ambiguous POST holds its reservation; no automatic retry or second generation. Batch errors with unknown cost hold their reservation. The runner does not release uncertain reservations on its own. Resolve these against provider billing before starting another account-wide ledger.

    python -m datagoblin.fable_master status --ledger runs/master.sqlite
    python -m datagoblin.fable_master collect --ledger runs/master.sqlite --submission PLAN_SHA
    python -m datagoblin.fable_master export-native --ledger runs/master.sqlite --submission PLAN_SHA --out runs/native-results

Collect is explicit, resumable, and can be repeated. Export retains the native request IDs and final visible response text, with exact raw archive copies. It does not manufacture a valid receipt or substitute for each gym's native checker. Use --mode standard for a single dependent turn. For batch results use the native graders after export. Keep all private archives out of git.

## Interactive bridge

Use the original Skill Factory / Research Verifiers evaluator with the loopback adapter. Review a grant JSON with campaign (one of the two interactive lanes), native_commit, reviewer, public_inputs_reviewed, no_gold_or_sealed, provider_use_authorized, max_calls, max_new_micro_usd, max_input_tokens, max_output_tokens, effort. The SHA-256 is the canonical JSON digest from packets.digest. A grant is single-use per archive. Only one trusted local harness should have access to the loopback endpoint; the bridge is not a multi-user service or a network sandbox.

    python -m datagoblin.fable_master bridge --ledger runs/master.sqlite --archive runs/fable_master_private --grant grant.json --approved-sha GRANT_SHA --port 18752 --execute

Endpoints /health, /tokenize, and /v1/chat/completions follow the original bridge contract for single public text observations. The bridge enforces its grant, archives every generation via the master, and stops on an ambiguous result. Terminate with Ctrl-C after the native harness finishes. Native actions, exact verification, and dependent state advancement remain in their owning repositories.

## Qualification and limits

The focused CI uses fake provider replies and no secret. Actual cross-repo preparation, native scientific checkers, and paid transport need the authorized pinned checkouts and operator runtime. The catalog pins the known campaigns, including archive-only ones; it is not a claim that every lane can be re-run unattended. This work does not spend credits or resume Aleph training.
