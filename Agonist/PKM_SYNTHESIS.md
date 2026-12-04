# Sparse Recurrent Memory: Mechanisms, Certificates, and CPU Qualification

**DataGoblin PKM-01–50.** Development report and draft manuscript. Source inspiration: Stefaniak et al., [Scaling Laws for LLM Memory Sparsity](https://arxiv.org/abs/2611.37471). The experiments below are independently designed synthetic studies, not a replication of that paper. No external peer review, real language-model scaling law, or production checkpoint qualification is claimed.

## Abstract

Separating stored memory capacity from active computation and recurrent depth motivates a program of sparse-memory experiments. We examine learned product-key routing, explicit address sharing, behavioral quotients, recurrent composition, allocation and quantized retrieval. The campaign contains 385 distinct trained model endpoints, including 69 in PKM-41–50, with deterministic and native implementation probes reported separately. Supervised product addresses and explicit intermediate states support exact composition on small graph tasks. Cold learned routing often underperforms simpler controls. Deterministic domain overlays reduce storage when facts share semantics; a learned soft code can be decoded into a discrete output quotient. A finite-state reward approximation has an explicit discounted-value bound. Packed AVX2 retrieval preserves numerical parity on the Linux host. Parameter-matched synthetic adapters exhibit a transfer/retention trade-off. The evidence supports a modular engineering and verification program, with real checkpoint transfer and resource-matched scaling still open.

## 1. Definitions and experimental interpretation

Let N denote active model parameters per pass, M additional stored memory parameters, D training token positions and R recurrent passes. A first-order fully recurrent compute proxy is C approximately 6NDR, with stored capacity T approximately N+M. Routing, attention, optimizer traffic, data movement, and variable depth require explicit accounting. The idealized proxy does not describe measured wall time or all training FLOPs. Separately constrain tokens, parameter/optimizer bytes and measured compute. A comparison at fixed examples alone cannot rank scaling frontiers.

A product-key bank addresses rows by combinations of two key coordinates. With additive key scores and enough top-k candidates from each factor, exact Cartesian top-k scores can be recovered without searching the full product. Row utilization, optimizer state, selected versus registered parameters, collisions and shared addresses should be recorded. Routing supervision can supply strong extra information; it is an oracle-like control where canonical factor labels are known.

## 2. Campaign evidence through PKM-40

The detailed receipts and scope restrictions remain in PKM_RESEARCH.md, PKM_CAMPAIGN.md, PKM_OVERLAY.md, PKM_FRONTIER.md, PKM_NEXT.md and PKM_FINAL.md. Runs are small development cohorts; independent seeds are the unit of inference. Do not pool repeated evaluations or deterministic allocation cells with independent learned models.

| Mechanism | Main observed result | Scope |
|---|---|---|
| PKM-01–04: architecture and topology | Normal-initialization routing gain disappears under zero initialization; canonical and independently permuted product axes reach 100% two-hop composition | Synthetic one-hop facts, address supervision |
| PKM-05–14: routing and controls | Shuffled metadata beats structured metadata; shared bank forgets old facts; joint simulated INT8 preserves all tested predictions | Negative semantic control; conflicting-domain example; no real integer model execution |
| PKM-15–20: overlays and frontier | Exact conflict overlay; two shared permutation operators recover alignment with one correct anchor on eight roots; explicit evidence scheduler reduces simulated work | Supplied alignment/operator structure and perfect verifier; checkpoint intake only |
| PKM-21–30: alignment, allocation and kernels | Eight-domain overlay with seven shared relations models 23.1% of separate FP32 vector storage; policy quotients preserve permitted actions; AVX2 INT8 warm kernel at width 64 reaches 44.56 us | Modeled storage, exact finite states, one host |
| PKM-31–40: refinement and sequence modeling | Soft behavioral codes recover held-out responses; hard code assignments lose accuracy; fused AVX2 gives bit-identical outputs; causal sequence models fail exact free-running completion | Observed states, small synthetic grammar, warm cache |

## 3. PKM-41–50 protocol and results

Plan PKM_CONFIRMATION_PLAN.md was written before execution. Development seeds 401,409,419; fresh local confirmation roots 503,509,521. These were not externally stewarded or sealed. All outcomes including failures are retained. CPU-only PyTorch 2.10.0+cpu and NumPy 2.3.5. 129 mechanism/endpoint rows plus 36 Linux fused-kernel rechecks = 165 measured cells. Trained endpoints: six quotient models, 36 graph models, nine distillation students, six backbone fits (one per seed, underlying adapter rows), 12 adapter fits = 69. Six backbone fits are counted separately from the 165 measured cells because each pair shares its base. 65 targeted tests passed (59 prior, six new); full repository CI not run locally. Campaign process CPU time 24.4326 s, separate native benchmark wall timings. No GPU, paid service, corpus mutation, Windows/NPU qualification, or real Baby Goblin weights.

### 3.1 Exact output quotient (41)

Train the eight-slot soft-code model on five of six actions per state, with 128 observed states and eight planted output signatures. Decode all six predicted actions per state and assign a class to each distinct predicted signature. No held-out gold output is used to decode. All six seeds achieve exactly eight classes and reconstruct every action label, including 768 held-out labels across the roots. Hard argmax slot accuracy remains imperfect (per-root 85.94–95.31%). Logical packed storage is 128 one-byte IDs + 8*6 one-byte labels = 176 bytes, versus 768 bytes for a scalar table and 5632 bytes for learned FP32 code and bank parameters. No serialization overhead, unknown-state generalization, transition model or minimal learned latent dimension claim. This is the minimal exact output partition for the tested tables because all eight distinct signatures must remain distinguishable.

### 3.2 Approximate value certificate (42)

For deterministic transitions f, quotient map q, class transition fbar, rewards r and rbar, assume q(f(s,a))=fbar(q(s),a) for every permitted pair, and abs(r(s,a)-rbar(q(s),a))<=epsilon. For any stationary class-based policy, the lifted quotient value obeys the same successor-class relation as the full Bellman operator. Subtract fixed points and take sup norms: E<=epsilon+gamma E, hence E<=epsilon/(1-gamma) when 0<=gamma<1. The same bound extends to the optimal values under identical class action availability by the max operator's nonexpansiveness. A policy that uses extra within-class information is outside the class-policy statement. The implementation checks all state/action successor classes and the reward envelope. Each of six valid worlds passes, all six corrupted successor maps are rejected, and no bound violation occurs on the single sampled policy per valid world. Maximum observed valid value error 0.333652, bound about 0.5 at gamma=.9. The proof, not the finite tests, supplies the all-class-policy guarantee. Approximate transition equivalence is not certified.

### 3.3 Recurrent intermediate states and rollout (43–44)

16 entities, four permutation relations, all four-hop paths. Hold out odd-sum relation sequences, train on even-sum sequences; every relation remains accessible. 180 AdamW updates, batch 64, six seeds. Exact greedy four-hop completion: dense teacher and soft handoff 100%; PKM teacher, scheduled and differentiable soft handoff 100%; PKM final-loss-only soft handoff .0081% overall and 0% on confirmation roots. All supervised arms receive intermediate labels; final-only also follows soft feedback and uses only last loss. On fresh roots PKM teacher CE .007088, scheduled .006570, soft .029380, final-only 2.802653. Teacher-forced supervision itself hits the ceiling, so the registered +5-point rollout gain fails. Different mechanism sizes and CPU times; no scaling claim. This graph task has explicit intermediate IDs and is easier than PKM-39's causal token grammar.

### 3.4 Fixed payload teacher encoding and measured sparse gradient budget (45–46)

Synthetic teacher distribution over 16 tokens; 200*64 contexts per fit, same 8-bit nominal per-context label payload. Two samples KL .181652, top token plus quantized mass .381793, deterministic top-two IDs 1.587084. Three development seeds. Decoder ignores most probability mass for top-two; this is not a proof of optimal encoding or equal information. The time-budgeted linear interacting memory probe uses 75 ms of process CPU per arm on six roots, stopping after the first completed update crossing the threshold. Random/sample/full MSE .699511/.470631/.401695, mean updates 5728/4834.67/3918.67 rows (8 per step). Mean CPU seconds .075071/.075122/.075074. Timing-limited iteration counts are host-dependent; reruns need not reproduce exact results. No nonlinear BPD or hardware-independent claim.

### 3.5 Migration-aware allocation and native qualification (47–48)

Six roots, 12 shifted demand epochs, 32 of 128 resident rows. A causal decay estimator chooses top scores; the hysteresis arm adds charge/20 to resident row scores. Read miss cost 20; load charges 4,20,80. Mean costs ordinary decay 11.091363/12.414280/17.375217; hysteresis 11.097222/12.139214/14.269206. At charge 80 mean loads 508 versus 165. A two-tier migration-cost proxy, not actual RAM/SSD/VRAM traffic. Recheck of existing fused kernel: 36 warm Linux cases, bit-identical separate/fused, max NumPy error 4.7683716e-7. Windows AVX2 and AMD NPU devices absent; no claim of target qualification. Run the fused benchmark on the target with a verified compiler, CPU-feature guard, checked pointers/lengths and independent scalar reference; verify NPU operator support and physical execution receipts before timing or comparing. NPU acceleration of irregular lookup remains an open engineering question.

### 3.6 Parameter-matched frozen adapter (49)

Both adapters contain exactly 3361 trainable parameters, including a zero-initialized scalar gate. Dense uses biasless 32-to-52 projection, GELU and 52-to-32 projection with bias. PKM uses width 32 and 8x8 value rows. Same 150 updates, batch 16, identical frozen synthetic backbone within each seed. Evaluate original and changed lag-four token grammars on prefixes disjoint from both training sets. All frozen tensors stay unchanged. Across six roots original/new CE: baseline 1.414349/3.368825; dense 2.763880/1.730812; PKM 2.154935/2.289175. On three confirmation roots dense 2.858131/1.712839, PKM 2.221317/2.230137. PKM retains more old-task performance and learns less of the new task; registered transfer superiority fails. Parameter match is exact, CPU time differs (mean .158/.221 s per fit). Neither old-task retention nor real Baby Goblin is qualified. PKM-20 intake gate remains required for the user's authorized checkpoint copy.

### 3.7 Local confirmation (50)

| Frozen criterion | Result |
|---|---|
| Output quotient <=8 classes and exact every fresh root | PASS, 3/3 |
| Approximate certificate no valid violations, corrupt maps rejected | PASS, 3/3 valid and 3/3 corrupt |
| PKM rollout +5 percentage points over teacher with no CE increase | FAIL, ceiling at 100% teacher completion |
| Equal-size PKM transfer CE at least .02 below dense and old CE <= dense+.05 | FAIL, transfer CE higher by .517298 |

These are local confirmatory checks only. Independent external replication and family-level sealed confirmation are still needed. Do not use a selected success to claim superiority of PKM over dense architectures.

## 4. Conclusions and release gates

The strongest demonstrated mechanisms are discrete output decoding, exact finite-state quotient certification, explicit semantic address sharing, supervised intermediate-state transport, and packed sparse retrieval. The learned routing and scaling questions remain open. CPU qualification has been narrow and target-specific. An implementation on the real Baby Goblin copy requires pinned checkpoint/tokenizer, loader parity, approved RAM/storage/optimizer budgets, rights-reviewed disjoint data, matched dense/low-rank/MoE/PKM controls, old-task retention, and free-running verifier success. No active pretraining changes. Keep all experimental runs outside Git and retain negatives. Do not infer production or scaling-law claims from these synthetic receipts.

## Reproduction and artifact custody

Run from repository root; use fresh output paths and CPU-only torch.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m Agonist.pkm_confirm --out runs/pkm41-50/confirm.json
python -m Agonist.pkm_fused --out runs/pkm41-50/fused.json
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m pytest -q tests/test_pkm*.py
```

Raw confirm.json SHA-256 4cb2d607fdc25441d2d7e91f958388ecd35869d3d072744602eae4665364bd4d. Fused recheck JSON SHA-256 0b657e47f94404c0094e2f44a8290b6ef226e0a4796ae34af84ac315b8c52716. Prior cumulative archive contains the previous raw runs; new archive includes the frozen plan, exact source, test and report. Host timings and the measured-time gradient trajectories are not byte-reproducible. The current report is a research manuscript draft; independent review and production qualification remain open.
