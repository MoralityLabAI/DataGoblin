# DG-MESH-02A/B: controlled dyad and certificate audit

## Status

- MESH-02A evaluator implemented; fresh real-weight collection remains required.
- MESH-02B procedural quotient stress campaign executed: 40,000 source draws, 32,952 attempted remaps, 7,652 unsafe rank transfers, 13,215 rule-aware matches with zero unsafe transfers.
- Synthetic integration tests are supplied. They are not real-weight evidence.
- DG-MESH-01 receipts and implementation remain unchanged.

## Reproduce MESH-02A

Run from post-training/dg-decision-01 in the existing CPU engine environment. Use the *same* pinned checkpoint, Liquid file, tokenizer, engine, threads and collection method for fit and confirmation. Keep the fresh collection directory separate. Never run the old analysis script against these roots.

1. Reuse the step-1179 calls.jsonl for train/dev if available, or collect with collect.py --specs train:2:0:0 train:2:2:1 train:2:4:2 dev:2:0 and the original hardware/weight flags.
2. Freeze the policy before collecting/scoring fresh confirmation:

        python mesh02.py fit --fit-calls /path/to/fit/calls.jsonl --freeze mesh02_freeze.json

3. Use the same flags as in DG-MESH-01 for collect.py, change --run to a fresh directory, and use --specs confirm:32:1000 (352 roots, 32 per family). Retain collect_meta.jsonl and checkpoint SHA-256 receipts. Keep 6 GiB combined RSS cap, four CPU threads and zero GPU.
4. Score once:

        python mesh02.py score --fit-calls /path/to/fit/calls.jsonl \
          --confirm-calls /path/to/fresh/calls.jsonl \
          --freeze mesh02_freeze.json --out mesh02_report.json

5. Run the quarantine command before any adapter training:

        python mesh02.py quarantine --dataset verified_dyad_dataset.jsonl \
          --out mesh02_train_only.jsonl

The quarantine validates the train-root allowlist, verifier receipt, correct label, and reconstructs critic prompts with the original proposed answer. It deduplicates identical supervised input/output pairs. It excludes dev/confirmation and incorrect decisions. Do not add the quarantine outputs to any pretraining batch used for these evaluation roots.

## Frozen policy protocol

Train on 66 roots (three prior generations), choose all hyperparameters on 22 dev roots. Confirm on 352 fresh root IDs at offset 1000. Root and receipt disjointness are checked; structural similarity between independently sampled procedural tasks can still occur. The freeze includes fit-call digest, evaluator and dependency digests, NumPy version, exact root IDs, tau, lambda, and all thresholds. The fit stage has no access to the fresh call table. Score refuses an altered manifest.

Each A-I arm has raw and confidence-conditioned decline versions, including homogeneous ensembles. A constant decline control costs zero. J is evaluated with and without external decline. Native justified abstention remains a valid menu choice in its own family. Report coverage, conditional accuracy among answers, full accuracy, forbidden-answer rate, CPU, token and call costs, regret with multiple fixed-policy decline penalties, root-paired stratified bootstrap intervals and per-family metrics. The oracle lower bound chooses among all collected arm stages and controller decisions, including decline; it is clairvoyant and does not account for the cost of discovering those decisions. Budget tables truncate frozen offline paths and use a common decline fallback, not an independently optimized online budget policy. The 0.5 penalty remains the primary outcome. Multiple pairwise intervals are exploratory; promotion should predeclare a primary comparison before scoring.

Cross-fit family histories exclude every copy of the same root. The router still uses output readout trajectories, not actual BPD decomposition features. Fresh collection metadata must independently establish real-weight provenance; the offline scorer alone cannot authenticate the model weights.

## Reproduce MESH-02B

        python mesh02_quotient.py --n 10000 --seed 20261129 --out quotient.json
        pytest tests/test_dg_mesh02.py -q  # from repository root

All source menus are generated independently. Only sources with a unique feasible optimum are used; targets are not selected for utility preservation. Targets with ties or no feasible action remain in the denominator, and the former count as valid transports if the transported action is still optimal.

| Family | Attempted remaps | Invalid rank-only transport | Rule-aware hits | Invalid rule-aware hits |
|---|---:|---:|---:|---:|
| Budget | 8505 | 2494 | 3181 | 0 |
| Repair | 9182 | 1657 | 3303 | 0 |
| Replication | 9210 | 1757 | 3230 | 0 |
| Constitution | 6055 | 1744 | 3501 | 0 |
| Total | 32952 | 7652 | 13215 | 0 |

Receipt: results/mesh02_quotient.json. Executed with Python locally without weights or GPU.

### Soundness lemma (mathematical argument, not Lean checked)

Let the canonical action bijection preserve the menu's rank tuples. For threshold-constrained objectives whose score is the benefit column, require additionally that the feasibility mask is invariant under this bijection. The source maximizer is feasible in the target, and the relative benefit ordering of every feasible action is unchanged; hence its image is a target maximizer. For linear combination objectives, require equality of the canonical total utility rank tuple as well. Every pairwise score comparison is then preserved, so an optimum transports. Ties are allowed in the target if the transported action is still optimal. Duplicate rows are interchangeable and cannot be a unique optimum in the source.

The original rank-only key omits the feasibility mask and utility ordering. Independent increasing column remaps can change thresholds and weighted sums. The rule-aware key is sound for the four implemented public rules; computing it may cost as much as directly solving these small menus. Measure actual certificate checking, retrieval, and solver costs before claiming savings. In general, the semantic quotient is useful when compact proof certificates can be verified substantially more cheaply than searching for an optimum.

## Next checkpoints and promotion gates

- MESH-02C: repeat the frozen protocol independently for 100M, 308M, 500M, 1B positions on the same held-out roots; freeze the whole comparison before viewing outcomes. Record checkpoint and environment hashes, throughput and RSS; do not tune against earlier confirmation outcomes.
- MESH-02D: collect actual mechanistic BPD features with verified instrumentation. Compare family/cost/confidence only, plus readout trajectory, plus true BPD, plus root-shuffled BPD at matched compute. Hold features fixed at each decision node; no future-loop information.
- MESH-02E: train rank-8 adapters on quarantined correct and repair records. Retest on new roots and held-out problem structures; keep base and matched random/verified-only controls.
- MESH-02F: test candidates on joint failure roots, but use a separate fresh confirmation set for triad choice and verify simultaneous residency. Third model must pay its own cost and satisfy the 6 GiB cap or a separately predeclared cap.
- MESH-02G/H: native Lean and Storyworld verification; multistep controller value learning. Existing procedural menu families must remain separately labeled.

No promotion from this audit alone. Real-weight regret/coverage, cost and uncertainty must survive the controls and fresh confirmation. Do not confuse a proven toy-menu key with a general semantic equivalence oracle.
