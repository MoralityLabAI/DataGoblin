# P2RL-10 native bridge

Status: historical receipt arithmetic and fixture qualification completed; live checkpoint execution blocked by unavailable authorized weights, native manifests and local runtime. No paid calls or accelerators.

## Historical lineage evidence

The immutable 10M receipt is at master pin 1661b14bd63d2ce47db8d912b24407343a7c22b1, pre-trains/aleph-direct-a-10m-v2/README.md. Stage 1 receipt is in PR #122, pin 63e79f3b877ec9368db0b312f17ea38a92cfe34e, training/aleph_next/continuation10b/receipts/stage_100m_tpu_v5e1_dev_eval.json. Its paired development panel contains 1,006,090 positions and 1,003,191 labels. Recomputed label-weighted NLL is 8.68325023564705 at 10M and 4.547087306031454 at 100M; difference -4.136162929615596. This checks arithmetic and denominators of existing receipts, not the underlying model evaluation. The existing holdout is a development panel; audit contamination against subsequent corpus releases. Training handoff is reported at step 39 and step 383; 308.67M step 1179 is a candidate from later continuation reporting, pending its own custody receipt. The native FP32 10M export SHA256 is 2e40e32da6a6d975fbd7dc7bd56cd440321531e2e755b9bcc215a289c64232a8. Do not substitute the optimizer manifest hash for an exported weights hash.

## Native development baseline, local agent

1. Use the checkpoint inventory gate in this branch. Obtain local authorized immutable native exports (10M, 100M and later step 1179 if present) from existing storage; do not fetch private weights into GitHub CI. Verify actual native weight bytes, architecture, tokenizer and training receipt lineage. Preserve all source manifests. The original 10M weights and manifests are documented under the Aleph v2 Drive run; stage 100M checkpoints are in the private AlephFunk/aleph-10b-stage-100m-checkpoints repository. Do not infer availability from these names.
2. Prepare an isolated checkout of PR #143 at cfb4bf100c1104b4097a30cc2d5766f4505247b3; this branch already has the BF02 scorer and its worker. Run its existing fixture parity tests. Do not import this experimental branch into master solely for P2RL. Use operator-enforced CPU/RSS/wall caps, one checkpoint at a time, no network or teacher calls. Do not load optimizer shards just for inference. Run only the semantic probe first, on a small fixed development pack; enforce the same roots and option order for each checkpoint.
3. In the BF02 checkout:

    PYTHONPATH=src python -m datagoblin.goblinbench_bf02 generate --out runs/p2rl10-pack --count 256 --eval-count 64 --seed 20261209
    PYTHONPATH=src python -m datagoblin.goblinbench_bf02.native --weights /absolute/native/model.safetensors --weights-sha256 VERIFIED_WEIGHT_SHA --tokenizer /absolute/tokenizer.json --checkpoint aleph-10m --positions 10000000 --pack runs/p2rl10-pack --out runs/p2rl10-10m --per-family 2 --permutations 2 --depths 1 2 3 4 --decode-per-family 0 --threads 2

   Repeat with the actual exposure counts and distinct verified weight hashes. Per checkpoint, this registers 96 semantic probes (3 families x 2 roots x 2 representations x 2 permutations x 4 depths). Begin with a measured time/RSS preflight and stop if the cap is exceeded. Check the existing BF02 docs for native loader details. Use no sealed roots in this development step.
4. In the P2RL checkout, aggregate prior receipt and new probe outputs:

    python -m training.p2rl_tail.native_audit --historical /absolute/stage_100m_tpu_v5e1_dev_eval.json --runs /absolute/runs/p2rl10-10m /absolute/runs/p2rl10-100m /absolute/runs/p2rl10-1179 --out p2rl10-audit.json

   Omit --runs to audit historical NLL alone. Two verified model runs permit paired descriptive comparison; at least three same-lineage checkpoints required before the proposed exposure study. Conditional greedy accuracy uses a restricted menu; unmasked optimal-token mass = legal-token mass times conditional optimal mass. Both are scored with overflow counted as zero. Report the coverage separately and keep per-root receipts. The paired auditor validates receipt protocol alignment, not scorer authenticity, gold independence, or model custody. It ignores free/JSON decode rows. Block-token visits are a workload proxy; different recurrence depths are not compute matched. For genuine generation test, run separately with fixed free-decode budget and score invalid outputs as failures.
5. Advance to RUN_PROMPT.md's supervised/RL qualification only if fresh native development evidence and resource measurements support it. Fit loss-to-RL performance only after actual matched RL runs. Do not claim paper replication from a historical loss change or from the fixture.

## Tests

Local CPU: 9 tests passed across tests/test_p2rl_tail.py and tests/test_p2rl_native_audit.py. The three new tests cover historical arithmetic, full-vocabulary mass, and rejection of missing/changed panels. Fixture receipts are artificial, and no new Aleph inference has run. Prior synthetic receipts remain bound to the historical source commit; current tail changes include lint-only whitespace, list expansion and loss-variable rename. Hosted CI must still qualify the new head.
