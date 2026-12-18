# FILT-LDT-03 through 07: adaptive research filtration

This series follows FILT-LDT-01's admission/recovery qualification and FILT-LDT-02's local calibrated repair experiments. All new experiments are offline NumPy/Python synthetic diagnostics; no model calls or GPU training. The work credit budget is a simulated cost model, not CPU seconds, tokens or production latency.

## Reproduce

Run from an installed checkout with NumPy. Keep generated outputs in an operator-owned directory outside Git.

    export OPENBLAS_NUM_THREADS=1
    python -m datagoblin.hillclimb.filtration_branch --roots 64 --out /tmp/filt03
    python -m datagoblin.hillclimb.filtration_followup --roots 64 --out /tmp/filt04
    python -m datagoblin.hillclimb.filtration_distill --roots 64 --out /tmp/filt05
    python -m datagoblin.hillclimb.filtration_compact --roots 32 --out /tmp/filt06
    python -m datagoblin.hillclimb.filtration_joint --roots 32 --out /tmp/filt07
    python -m pytest tests/test_filtration.py tests/test_filtration_branch.py tests/test_filtration_joint.py
    ruff check .

GDK research_loop recipes match the module basenames. None produces a promotion metric. Use roots=8 for smoke. Public roots and seeds are reproducibility fixtures, not private confirmation. Do not fit on dev or test. The feature-based students train only on synthetic train roots.

## Executed local results

| Stage | Trials | Main outcome |
| --- | ---: | --- |
| 03 | 3200 | Myopic and delayed probes; two-step open-loop continuation overbuys evidence. 5827 targets, 19-parameter probe head. |
| 04 | 4480 | Test: robust2 1782, aware1 1779, cert_aware 1755, depth1 1725, greedy 1693, depth2 1685 admissions. |
| 05 | 3200 | 46547 train action values; 27 and 378 parameters. Test: teacher 1842, quadratic 1815, cert_aware 1789, linear 1743, greedy 1723 admissions. |
| 06 | 960 | Full 932, q2 915, q4 917, q8 927, q16 930, q32 931; q32 local agreement .91682. 80 exact value-bound checks. |
| 07 | 960 | Robust2 942, joint 938, weak_consistent 936, cert_aware 922, particle64 918, greedy 862. |

12800 new trials, all public synthetic diagnostic splits. Test root draws are paired across arms. Stage 04 robust2 versus greedy paired stratified bootstrap delta .0110521 admissions/credit, CI [.0069955,.0150757]; versus cert_aware .00324159, CI [.00029437,.00610233]. Stage 05 quadratic versus robust2 delta -.00340304, CI [-.00655491,-.00039570]. These are within-family intervals, not out-of-family generalization. Stage 06 compares policy input quantization only; full posterior is maintained by the environment. Stage 07's exact joint posterior has 16 hypotheses, including shared channel reliability. Particle64 uses multinomial resampling after every observation with static modes and no rejuvenation. It is an approximation diagnostic, not a claim of speedup.

## Formal contracts

For a count state consisting of inventory, probe history, budget and posterior, within each group/type the candidate identities are exchangeable under the specified generative model. The Bellman recursion acts on the count representation. Under the assumed independent Bernoulli latent modes, the posterior product distribution is sufficient. Correlated observations retain the relevant signal history. The exact small-state reference is a floating-point enumeration of all legal future actions; it is not a Lean proof.

For the same observation and transition model, fixed inventories/history and budget B, the value of any fixed history-dependent policy is bounded in [0, floor(B/C_v)]. Couple the product Bernoulli distributions with parameters p and q. The probability of a latent mismatch is at most sum_i |p_i-q_i|. Hence the difference of expected reward under any common policy is bounded by floor(B/C_v) times that sum. Supremizing over the common policy class preserves the bound for optimal values. A unique best action remains best under approximation if its action-value margin exceeds twice the uniform action-value error. The exact fixture checks this value bound, not the margin theorem or an end-to-end compression guarantee.

For a Feynman-Kac operator with normalized finite measure F(mu)=mu G K / (mu G K 1), if G is constant on quotient blocks and K is strongly lumpable, pushforward commutes with F for positive surviving mass. If potential sup error <= epsilon, block-kernel L1 error <= delta, and both masses >= m>0, normalized L1 error <= 2(epsilon+delta)/m. These are proof sketches; formalization remains open.

## Limitations and disposition

The conservative planner discounts the second delayed probe only in planning, while actual posterior updates use the nominal likelihood. The consistent joint and weak alternatives are evaluated separately. The 'shift' regime is known as a fixture label, but the planning likelihood does not use its true hidden channel; the joint prior is identical in delayed and shift. Exact enumeration is appropriate for the tiny model; scaling and nonstationary verifier calibration are untested. Synthetic certification outcomes stand in for an environment-owned verifier; they are not cryptographic or formal proof certificates. Probe and certificate costs exclude actual policy planning CPU overhead. No external execution or production safety guarantee. The eight new focused tests and the original three tests were run locally against matching source. Full repository Ruff, CI and Lean remain outstanding. FILT-LDT-02's previously delivered learned-repair bundle is separate from these new modules.

The strongest next move is a sealed, budget-matched test of the conservative teacher versus calibrated baselines and a small learned controller using actual executable research outcomes. See the operator prompt. Do not promote a model from this synthetic proxy.
