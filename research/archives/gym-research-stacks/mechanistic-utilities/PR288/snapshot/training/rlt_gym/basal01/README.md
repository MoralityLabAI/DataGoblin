# BASAL-01: finite basal-cognition calibration

Status: public synthetic development. The reference core was executed in a V8 JavaScript environment; no pretrained model, optimizer update, GPU, or paid API call was used. Node/CI audit status is separate. This is an original pilot inspired by Zhang, Goldstein and Levin, [Classical Sorting Algorithms as a Model of Morphogenesis](https://doi.org/10.1177/10597123241269740), and Levin's discussion of perturbations and bow-tie communication on Humans on the Loop episode 42. It is not a reproduction of the published sort algorithms.

## Run

From repository root, Node 20+:

    node training/rlt_gym/basal01/run.mjs --check
    node training/rlt_gym/basal01/run.mjs --rows > basal01.json
    node training/rlt_gym/basal01/audit.mjs

The runner has no external dependencies. An optional --seed=INTEGER changes the public development seed. Default 20261204 generates 96 train, 64 dev, 64 public_eval root bundles; D is an independent exhaustive structural fixture. Each bundle yields eight rows across B/C/E/F/G/H. E is a simulator latent-label prediction task, not an exact invertible observation task. A and D are metrics-only. Root IDs split by construction; duplicate semantic tasks across partitions are possible, especially on tiny state spaces. None of these partitions is sealed or qualifies as prospective evidence.

## Families and controls

| Family | Construct | Control / limitation |
| --- | --- | --- |
| A | Adjacent inversion swaps, directional policy tags, two passive agents | Same initialization and attempted schedule, type-blind directional policy; clean arm. Allowed comparisons differ; report actual attempts. No claim of Levin replication or significant aggregation. |
| B | Three-bit repetition state, single fault | Identity map, two-fault negative. Constructed redundancy, no learned recovery. |
| C | Unique directed detour with increasing first-step potential | Strictly potential-decreasing search. An explicit graph-search capability, no emergent planning claim. |
| D | Lo Shu mapping between board lines and sum-15 triples | Exhaustive 84 triples, identity numbering control. Fixed structure, no learned transfer. |
| E | Noisy binary emissions; cumulative signed evidence | Last emission only. Truth and error pattern are simulator-owned; pair both latent bits at the same error pattern. No parameter learning. |
| F | Two routes; remove an edge of the short route | Fixed clean route. Exact alternative path, not spontaneous reorganization. |
| G | One dereference per loop visit and a supplied stopping depth | 1/2/4/8/16 visits, independent sampled-permutation oracle. |
| H | Protected constant readout; delayed readout reveals one hidden bit | Paired hidden bit flip versus equal-Hamming nuisance flip. Exact Bayes risks under the declared paired prior, not fitted probes. |

## First public receipt (seed 20261204)

224 bundles, 1792 oracle-labelled examples. Exact core replay passed.

Public_eval (64 bundles): A mixed and blind both 30/64 sorted; clean 64/64.
Early mean same-tag adjacency mixed 0.465214, blind 0.472821, paired difference
-0.007607; exchangeable-tag expectation 9/19. No positive clustering effect in this pilot.
B single-fault full-state recovery 64/64, identity 0/64, double-fault negative 64/64.
C detour 64/64, monotone 0/64. D 84/84 triples transported, identity control 8 errors.
E 124/128 correct accumulated, 96/128 last-only (paired observations; independent unit is root).
F reroute 64/64, fixed 0/64. G 2/64, 7/64, 15/64, 34/64, 64/64 at 1,2,4,8,16 visits.
H external Bayes error 1/2, internal 0; protected readout changes 0/128, delayed target 128/128, sham 0/128.

## Data custody

The JSON envelope contains root-level metrics and optional oracle rows. Export only the observation as model input and the target as supervised label. Keep certificate, split, root, family metadata, oracle-only information and future outcomes out of the prompt unless the registered task explicitly provides them. Never train on public_eval. H is an instrument positive control, not a language-model task: its latent state is deliberately supplied. E labels can be ambiguous from finite emissions. A data-production adapter, token accounting, native capture and EvidenceGate integration remain future work.

## Native model handoff

BPD already has [causal observable quotient and dark-fiber infrastructure](https://github.com/MoralityLabAI/BPD/tree/main/mechinterp/dark_fiber_gyms) and [INK-BPD-06 component-to-reader instrumentation](https://github.com/MoralityLabAI/BPD/tree/main/mechinterp/bpd/experiments/inkling_component_flow). Use fresh roots; do not access the sealed ARG-03-N test. Capture actual checkpoint, token, physical layer, loop visit, writer, reader and patch provenance. Measure immediate readout and subsequent task outcomes, including recovery at multiple visits. Compare reachable same-visit target donor, nuisance donor, random rank/norm-matched sham, clean forward and fixed compute. Do not infer task sufficiency from a readout probe alone.

For the interiority estimator, compare out-of-root prediction risks given the same observable history, query and compute budget, with or without a bounded latent representation. Separate held-out predictive improvement from causal necessity and report both. H proves an exact 0.5 risk gap only in its specified toy system. The gap is a functional predictive statistic; it cannot establish phenomenal experience.

### Prospective training experiment

Before native runs, freeze distinct environment structures (not just RNG IDs), a verifier, independent-root effect floors, matched shams and sample sizes. Train a small recurrent learner in four matched-compute arms: A terminal task loss, B verified trajectories, C intermediate state targets, D recovery demonstrations after registered perturbations. Keep total label and token budgets explicit; compare both equal-compute and equal-label arms. Use fresh tasks across depths 1/2/4/8/16 and a compute-matched nonrecurrent baseline. Record final accuracy, recovery area over visits, protected-readout gap, targeted-minus-sham task effect, token cost, and transfer under unseen structures. For continuous learning, freeze the evaluation before each adaptive data-selection round and report independent prospective improvement, plus regression on earlier tasks. This protocol needs native model access and has not been executed.
