# LTS-05: MathCan recurrence research gym

Pinned source: [MathCan PR #309](https://github.com/patrickdugan/MathCan/pull/309), commit [f92bfdf](https://github.com/patrickdugan/MathCan/tree/f92bfdf1a4a21773823e962c6a48266ac0dce8de/research/lts_gym_01). The adapter verifies six upstream Git blob hashes before importing the original mathematical oracle from a temporary snapshot. It never changes MathCan. The upstream source is required locally, so no unlicensed third-party source is copied or fetched automatically.

This is a standalone research gym under training/rlt_gym, like BSAR-09, rather than a registered RLT suite or GDK hill-climb lane. The environment checks minimal backward linear recurrences using exact generating-function arithmetic. This is not Lean proof checking or real open-conjecture discovery.

## Prepare on the machine with Inkling

From the DataGoblin repository root, obtain the upstream worktree if the source is not already available. The pin is exact; use a detached worktree to avoid changing the active MathCan checkout.

    git -C ../MathCan fetch https://github.com/patrickdugan/MathCan.git research/lts-gym-01-20261130
    git -C ../MathCan worktree add --detach ../mathcan-lts05 f92bfdf1a4a21773823e962c6a48266ac0dce8de
    python -m training.rlt_gym.lts05.gym stage --source ../mathcan-lts05/research/lts_gym_01 --out runs/lts05/stage
    python -m training.rlt_gym.lts05.gym audit --stage runs/lts05/stage
    python -m pytest tests/unit/test_lts05_gym.py -q

Python 3.10+, SymPy and CPU PyTorch must be installed for full offline regeneration. No weights are needed. If the old MathCan experiment directory is available, add --prior PATH_TO_LTS_GYM_01 to the stage command; this reuses the three exact SHA-256-pinned evaluator files and avoids importing PyTorch. The source can also be an extracted LTS-GYM-05 source archive containing the six pinned files. There is no download/install in the adapter.

Stage and collection output directories must be fresh. Keep the private folder and model event files outside agent-accessible and corpus-indexed paths. Generated files are not committed.

## Outputs and custody

- private/train_source.jsonl: 120 original training roots; only these supply the factor bank.
- private/eval.jsonl: 48 replay evaluation roots, exact-prefix excluded from all earlier 490 roots.
- train/sft.jsonl: one independently certified, minimal recurrence target per original training root, at its first passing four-term observation checkpoint. Candidate SFT, tagged synthetic symbolic oracle, not human or model reasoning traces.
- manifest.json: frozen digests, symbolic baseline receipts and provenance.

The three staged file hashes are pinned in the adapter. Audit rejects altered manifests even when an injected file is rehashed. Collection additionally regenerates the training roots and independently reconstructs each training target before using the bank. There is no automatic corpus ingestion or promotion; only the train/sft.jsonl candidate file may be considered for the response-only training lane following a separate corpus deduplication and admission audit. All evaluation outputs and model events are ineligible for automatic export. The generator and prior experiment are public deterministic replay, so the held-out roots are grammar-disjoint in the benchmark sense, not a secret prospective cohort.

## Local model qualification

Use the already running local Inkling server; do not start another model, change its loop count, or download weights. Retrieve the exact served model ID from http://127.0.0.1:8000/v1/models (substitute the actual local port if needed). Record the checkpoint SHA-256 and llama.cpp or other server revision from the operator's runtime. They are operator-reported provenance, not attestation by the gym.

PowerShell on Windows:

    (Invoke-RestMethod http://127.0.0.1:8000/v1/models).data | Select-Object id

Run the training-root smoke first, with the actual model ID, checkpoint SHA-256 and runtime revision substituted:

    python -m training.rlt_gym.lts05.gym collect --source ../mathcan-lts05/research/lts_gym_01 --stage runs/lts05/stage --out runs/lts05/smoke --mode smoke --base-url http://127.0.0.1:8000/v1 --model MODEL_ID --weights-sha256 CHECKPOINT_SHA256 --runtime-revision SERVER_REVISION --max-requests 320 --max-wall-seconds 900

Four distinct TRAIN roots, one per original training family, paired across bare / verify / fit / retrieve. This smoke does not expose evaluation roots. Once it succeeds, the operator may separately collect the frozen 48-root replay evaluation:

    python -m training.rlt_gym.lts05.gym collect --source ../mathcan-lts05/research/lts_gym_01 --stage runs/lts05/stage --out runs/lts05/eval --mode eval --base-url http://127.0.0.1:8000/v1 --model MODEL_ID --weights-sha256 CHECKPOINT_SHA256 --runtime-revision SERVER_REVISION --max-requests 3840 --max-wall-seconds 21600

Each episode starts with eight observed terms, at most 64 terms, 20 model calls, 4096 server-reported completion tokens and 512 per call. The client requires numeric loopback HTTP, disables proxy and redirects, rejects an unexpected returned model ID, stops the collection on transport/usage error, and has a global request cap plus a soft wall deadline and per-request timeout. No remote-provider fallback. The endpoint must be controlled by the operator; loopback alone cannot prove that the server has no upstream forwarding. Use the existing resource-limited local server and an external hard process deadline when a hard wall cap is needed. The gym itself does not launch or control the model process or impose a server-side RAM/VRAM cap.

The smoke has 16 scheduled episodes; full eval 192. Missing episodes remain in the denominators. Partial collections, transport errors and blocked preflight exit nonzero. Inference wall time, reported prompt/completion tokens, verifier CPU time, fitting and retrieval CPU costs are retained in private events and aggregated. Do not publish private labels or individual eval trajectories.

## Qualification on the authoring CPU

- Two successful staging paths (original receipts and offline regeneration), same three frozen hashes.
- 490 unique earlier prefixes, 120 train roots, 48 eval roots, 120 oracle SFT targets.
- All three symbolic baseline policies solved 48/48. On receipt-reuse staging: every-stage 22.25 observed terms and 5.5625 checks per task; overdetermined 24.8333 terms and 1.0208 checks; modular factors only 22.75 terms and 1.0625 checks.
- New DataGoblin tests 8/8; upstream local adapter scripted fixture tests 10/10.
- Exact staged eval SHA-256: 3fae1a49dea37931744adb18c71618848e064460692b9ddb137b2c5afcac07e2.
- Train-only SFT SHA-256: fff2b41e68c47071b6cf1c1471d4a82859cbb18a62a1d38c637b63f988c72101.

No real model calls, no native TRM/LDT fits, no Lean checking. Whole DataGoblin checkout was unavailable in the authoring container, so full repository pytest and Ruff remain CI/operator gates. This is a prepared gym with local collection pending, not a measured learner uplift.
