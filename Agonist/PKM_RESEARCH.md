# DG-PKM-01 through DG-PKM-04: sparse recurrent memory

Source: [Scaling Laws for LLM Memory Sparsity](https://arxiv.org/abs/2611.37471). This is an independently designed synthetic mechanism pilot, not a replication of the paper or a language-model scaling-law fit.

## Reproduction

From the repository root, with Python and CPU PyTorch installed:

```sh
OMP_NUM_THREADS=1 python -m pytest -q tests/test_pkm01.py
python -m Agonist.pkm01 --protocol joint --aux 0 --steps 100 --out /tmp/pkm-joint.json
python -m Agonist.pkm01 --protocol ordered --aux 1 --steps 300 --out /tmp/pkm-ordered.json
python -m Agonist.pkm_route --value-init normal --out /tmp/pkm-routing.json
python -m Agonist.pkm_route --value-init zero --out /tmp/pkm-zero.json
python -m Agonist.pkm_route --arms separable_aux factor_aux mlp_shuffled_aux --value-init zero --out /tmp/pkm-topology.json
```

All five commands use seeds 11, 22, 33, batch size 64, one CPU thread. Local execution used torch 2.10.0+cpu. Outputs must be fresh paths. No external data, inference server, accelerator, or network access is needed. The 13 targeted tests passed locally. The git blob identities of tested source are:

- Agonist/pkm01.py: 25ebee653149ae06d4deeefebd4545cc52d2712c
- Agonist/pkm_route.py: 97b814b681dfa7dc108ef944edb3eb5014639ac9
- tests/test_pkm01.py: b147caf755523b7755706496d13bcb9864bca291

## Development results

Each world has 64 entities and eight relations (including identity). Nonidentity relations are independent seeded permutations. Test relation pairs are absent from training in the joint and ordered protocols. In the routing experiment every single-hop fact is seen during training; composed pairs are never supplied. There are 704 test examples per world and chance accuracy is 1/64. Seeds, not individual examples, are the independent experimental units.

75 completed model endpoints across five runs. Accuracy columns are fractions, in seed order 11, 22, 33.

| Run | Arm | Seed 11 | Seed 22 | Seed 33 | Mean |
|---|---|---:|---:|---:|---:|
| Joint | dense | .017045 | .009943 | .018466 | .015152 |
| Joint | stem | .015625 | .014205 | .011364 | .013731 |
| Joint | moe | .017045 | .017045 | .014205 | .016098 |
| Joint | fine_moe | .012784 | .012784 | .022727 | .016098 |
| Joint | pkm | .005682 | .019886 | .014205 | .013258 |
| Joint | pkm_phase | .015625 | .017045 | .015625 | .016098 |
| Ordered | dense | .025568 | .019886 | .014205 | .019886 |
| Ordered | stem | .160511 | .180398 | .171875 | .170928 |
| Ordered | moe | .075284 | .166193 | .082386 | .107955 |
| Ordered | fine_moe | .022727 | .036932 | .024148 | .027936 |
| Ordered | pkm | .011364 | .019886 | .015625 | .015625 |
| Ordered | pkm_phase | .012784 | .018466 | .017045 | .016098 |
| Normal | direct | .160511 | .149148 | .127841 | .145833 |
| Normal | cold | .203125 | .187500 | .254261 | .214962 |
| Normal | factorized | .210227 | .250000 | .255682 | .238636 |
| Normal | route_aux | .194602 | .178977 | .150568 | .174716 |
| Normal | shuffled_aux | .075284 | .083807 | .105114 | .088068 |
| Zero | direct | 1 | 1 | 1 | 1 |
| Zero | cold | .095170 | .119318 | .122159 | .112216 |
| Zero | factorized | .140625 | .227273 | .129261 | .165720 |
| Zero | route_aux | 1 | 1 | 1 | 1 |
| Zero | shuffled_aux | .275568 | .275568 | .296875 | .282670 |
| Topology | separable_aux | 1 | 1 | 1 | 1 |
| Topology | factor_aux | 1 | 1 | 1 | 1 |
| Topology | mlp_shuffled_aux | .917614 | .870739 | .941761 | .910038 |

The normal-initialization PKM gain over direct indexing disappears under zero initialization. Canonical and independently permuted product axes allow perfect composition on this task with address supervision. Arbitrary global permutations are hard for a linear joint router; nonlinear routing helps, at increased parameter count. The PKM result concerns an engineered, observed entity/relation factorization. It does not establish that such addresses emerge from next-token prediction.

All comparisons match examples and updates within each run. The joint and ordered runs differ in update budget and supervision. The six original architectures have different parameter counts, and the MLP topology arm has 53,952 registered parameters versus 41,536 in the other routing arms. Some registered parameters are unused in direct/factorized arms. The STEM arm is a token-indexed proxy. AdamW uses dense optimizer state; these are not sparse-optimizer or bandwidth measurements. No held-out world-family claim is made; these are development seeds. Reported per-seed endpoint fractions are rounded, and these tables do not substitute for full raw JSON receipts. Inference claims require a separate real-device benchmark.

## Follow-on research queue

Proceed in order; promotion requires passing each relevant negative control. Keep the active pretraining job and its weights untouched. No teacher calls, paid compute, or GPU jobs without separate approval.

| ID | Question and implementation | Promotion rule |
|---|---|---|
| PKM-05 | Factor discovery: learn independent product axes from visible metadata, augmentation consistency, and contrastive co-occurrence. Add shuffled metadata and no-aux controls. Compare fixed labels, annealed labels, and labels removed after warmup. | Outperform cold PKM on fresh roots with no hidden gold answers entering queries. |
| PKM-06 | Route stability: compare hard top-k, dense factor softmax warmup, straight-through top-k, load balancing, and collision penalties. Measure routing entropy, occupancy, effective row count, and repeated query agreement. | Improve held-out composition without simply memorizing every training fact in a unique supervised slot. |
| PKM-07 | Mechanistic recurrence: separate one-hop recall from 2/3/4-hop transport; compare discrete entity handoff, residual latent handoff, tied and untied queries, and read-before-update ordering. Intervene on novel rows with matched count AND removed weight mass, plus address shuffles, value swaps, and frozen-router controls. | Positive causal effect on successful held-out examples; report failure strata and selection bias. |
| PKM-08 | Interference: sequentially train independent relation families, measure backwards transfer, row reuse and catastrophic forgetting. Test shared versus disjoint banks, sparse optimizers, and selective row reset. | Improve retention at matched updates, memory and optimizer-state bytes. |
| PKM-09 | Scaling: cross active width, key-table size, top-k and recurrent passes. Separate equal tokens, measured CPU time, theoretical active FLOPs and total bytes. Include independently tuned dense, token-index and MoE controls. Fit held-out cells with root bootstrap. | No scaling exponent claim until held-out predictive fit and hardware cost audit pass. |
| PKM-10 | Verified curriculum: generate graph traversal, symbolic rewrite, modular arithmetic, proof repair and small game transitions; make train/dev/confirmation root families disjoint. Track verifier costs. | Transfer across generator families and against exact task verifiers. |
| PKM-11 | Agonist CPU runtime: prototype memory-mapped FP16/INT8 values with contiguous row reads, deterministic gather, cache-aware batching and resident query keys. Measure warm/cold p50/p95, bytes touched, RAM/RSS and throughput on CPU. | CPU oracle parity, latency improvement at equal output quality, no device displacement. |
| PKM-12 | Baby Goblin adapter: use a frozen or small trainable residual PKM adapter on a checkpoint COPY. Match LoRA, dense adapter, direct n-gram table and MoE on equal active/total budgets. Train on rights-cleared, deduped corpus only. | Held-out loss and verified reasoning gains; preserve checkpoint and keep corpus admission separate. |
| PKM-13 | Adaptive depth: calibrate halting against explicit per-pass verifier gains. Test fixed-depth, confidence, learned policy and shuffled policy under a matched CPU budget. | Pareto improvement in accuracy/cost on sealed roots. |
| PKM-14 | Compression and export: compare value-only, key-only and joint quantization; measure row-score rank flips, error bounds, cache and pointer locality. Export reproducible runtime manifests and model hashes. | No material regression against unquantized baseline and validated inference parity. |

Stop at the first unresolved falsification gate, exhausted resource budget, or plateau in downstream improvement. Retain failed runs and negative controls. Do not merge these synthetic outcomes into pretraining data or promote a new architecture on this evidence alone.
