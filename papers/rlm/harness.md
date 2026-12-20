# When should a model delegate?

## Recursive workspaces for RL post-training in Prime Agent and Goose GDK

DataGoblin Research • Technical report 01 • 20 December 2026

### Abstract

A recursive language model can choose which records to read, what to retain, and which subtasks to delegate. These choices give a trainer observable actions with measurable costs. We examine how to use them without crediting every child for a correct final answer. We combine published fixed-weight results, three live INTELLECT-4 protocol trials, and a separate CPU simulation of a GDK routing policy. Each answers a different question.

The live agent executed the requested split and join three times. Two final answers satisfied the strict JSON contract. In the simulator, the learned selector saved 80 of 498 calls against an always-workspace policy on 240 development packets, with equal accuracy. Reducing the reading window by half reversed the utility ranking. The results support measuring the whole tree and testing the harness under changing constraints. Language-model uplift remains an open question.

### Why hold the weights fixed?

In the INTELLECT-4 report, the same weights were evaluated in three harnesses on a Terminal-Bench subset [1, §4.5]. Prime Agent exceeded Pi by 8.6 percentage points at a higher mean cached cost. It exceeded Claude Code by 4.9 points at a lower cost. The experiment changes the entire harness, so it cannot isolate recursion, workspace persistence or co-training as the cause.

| Published harness | Pass rate | Cached cost per episode |
|---|---:|---:|
| Pi | 63.0% | $0.054 |
| Claude Code | 66.7% | $0.192 |
| Prime Agent | 71.6% | $0.067 |

*Table 1. Prime Intellect’s Figure 14 [1]. The authors use a common reference price schedule. These are published estimates, separate from the free endpoint used in this study.*

### A break-even rule for delegation

Compare recursion with a workspace that has the same tools and no children. If recursion adds two calls at a penalty of 0.04 each, it needs more than 0.08 additional expected reward to win. On a binary task this means more than eight percentage points of pass rate. An already near-perfect workspace leaves little room for such a gain.

> Delegate when the expected improvement in verified reward exceeds the cost of the additional work.

---

## What a recursive workspace adds

The recursive language model (RLM) formulation treats a long prompt as part of an environment [2]. An agent can inspect a slice, transform it and call another model on selected data. A persistent interpreter lets it refer to exact values later. A child starts with a separate conversation, and the parent chooses what information crosses that boundary [3].

### Three opportunities for learning

**Selective observation.** A long record set need not appear in every prompt. The policy can learn which evidence to retrieve and how much to expose. A bounded preview can also hide the one disconfirming record. Measure accuracy against an arm with the same records in full, and count the cost of repeated previews.

**State across turns.** A named variable can preserve exact data while a short message describes it. This separates computation from what the model has to repeat. A training record must preserve the observation available at each decision. Reconstructing earlier prompts from the final workspace can leak future evidence.

**Conditional delegation.** A child can work on a difficult slice with a smaller context. This also introduces a second source of mistakes and another prompt. If the parent could do the same computation locally, delegation can reduce utility. A nonrecursive workspace arm makes that alternative observable.

| Harness operation | Prime Agent or nano-rlm [1, 3] | GDK implementation [6] |
|---|---|---|
| Read and retain | Python kernel with persistent variables | Typed cell, saved slices, bounded previews |
| Delegate | Spawn a child and collect a handle’s result | Synchronous call on selected records |
| Bound work | Shared rollout resources and turn limits | Tree-wide turns, depth and cell limits |
| Audit | Linked agent sessions and tool events | Nodes, parent call IDs and failed cells |

*Table 2. The mapping is deliberately partial. Prime’s training harness nano-rlm supports concurrency and compaction. The current GDK workspace has neither capability.*

### Where reward belongs

A terminal verifier can certify the answer to the root task. It cannot infer that a particular child was necessary or correct. For a learned delegation decision, compare matched runs with and without the child. For a child-level label, provide an independent subtask verifier or retain the label as unknown. A failed cell followed by recovery can still be useful for a separate repair objective.

Prime’s report describes masking selected malformed tool turns during supervised training and leaving infrastructure failures unscored during RL [1, §3.2]. These decisions give the trainer a way to distinguish recovery from a clean solution. The GDK prototype takes a stricter approach to failed cells, which can undervalue good recovery.

---

## A live split-and-join probe

We ran Prime Agent 0.10.10 in print mode with a private Linux network namespace, a disposable filesystem and a host-side proxy. The prompt prescribed three cells and a JSON answer. The proxy admitted only the exact free model after checking permission and four zero token rates. It serialized requests across the tree, capped each run at ten calls and stopped on denials, redirects or quota errors [4, 5]. The free endpoint permits retention, so we used only synthetic values.

### The task and its observable state

1. Store the four values 3, 8, 21 and 34. Print the count.
2. Send 21 and 34 to one child. Keep the handle and compute 3 + 8 locally.
3. Collect the child answer, add it to the local subtotal and return a JSON object with the numeric total.

| Trial | Root turns | Streams | Input tokens | Output tokens | Strict JSON |
|---|---:|---:|---:|---:|---|
| Initial | 4 | 6 | 69,280 | 752 | Fail |
| Diagnostic | 4 | 6 | 68,722 | 477 | Pass |
| Corrected check | 4 | 6 | 69,039 | 646 | Pass |

*Table 3. Provider-reported token counts summed across all requests. Every stream reported PrimeIntellect/INTELLECT-4-free. No prompt, private session or generated code is distributed.*

All three runs reported size 4 and subtotal 11, named the free child model, collected 55 and computed 66. The last run contained four requests carrying the root prompt and two others. That pattern and the handle are consistent with one child taking two turns. Only the requests and root events were observed. We cannot certify a clean child trace from them.

### When a verifier gets the protocol wrong

The original checker accepted the fixture tool name ipython. The live runtime calls it python_repl [4]. The second trial revealed three successful cells that the checker had mislabeled. After allowing exactly those two names and retaining the status and output checks, the third run passed end to end. We kept the first trial’s final-answer failure and left its discarded tool statuses unresolved.

An offline negative control forced the child to request the paid ID from a local fixture. The fixture rejected it. The scripted parent still returned 66, despite a failed collection cell. A separate simulated quota denial stopped the isolated client after one attempt. These controls show why both routing and reward need checks independent of the final text.

---

## Training the harness selector

The first GDK post-trainer learns a policy over three actions. The direct arm sends all records in one prompt. The workspace arm allows typed reads and saved values. The recursive arm additionally permits delegation. Each action chooses a harness for the whole packet. The underlying language model stays fixed.

### Objective and estimator

For a packet x and arm a, let R be the fraction of records exactly correct if all nodes completed with no failed cells, and zero otherwise. Let C be all model turns in the tree. Average repeated trials within each packet and arm. The utility subtracts a per-call penalty λ from reward for every turn.

> U(x,a) = mean[R(x,a) − λ C(x,a)]

For each observed packet width w, the trainer learns three logits z and converts them to probabilities π by softmax. Let V(w,a) be the average packet utility of arm a for that width. Because each training packet is evaluated under every action, the derivative of the empirical expected utility is available directly.

> ∂J / ∂z(a) = π(a) × [ V(w,a) − Σ_b π(b) V(w,b) ]

Starting from equal logits, we take 200 gradient-ascent steps of size one. The frozen policy chooses the highest-probability arm. Ties follow direct, workspace, recursive order. The estimator gives every packet equal influence within its width. The CLI refuses unseen widths. Call count is a transparent proxy for work, and it overlooks differences in context length, cache reuse and wall time.

### How this differs from token-level RL

Group-relative policy optimization uses several rollouts of a prompt to form a relative learning signal [7]. The INTELLECT-4 report describes within-prompt advantages, token masking and correction for sampler–trainer mismatch [1, §3.4]. Here the trainable object is the categorical selector. Its gradient needs a score for each arm and no token probabilities. This is a full-feedback contextual bandit.

A group with identical rewards contributes no reward contrast. A call penalty can still distinguish two equally accurate routes. Conversely, a policy that learns from successes alone loses the failed alternatives needed to estimate the value of delegation. The paired collector keeps those alternatives.

### Evidence boundary

The fit command reconstructs decision tasks from split, seed and registry, checks hashes, regrades terminal answers and rejects unpaired data, fixture runs and repeated views. It freezes policy parameters before evaluating development packets. This protects the split under the trusted local collector assumption. Hashes alone cannot authenticate the serving model. The app exports a routing policy and evaluation, with no language-model checkpoint or ledger promotion.

---

## A controlled test of routing cost

We generated 480 training packets and 240 separately seeded development draws, balanced across widths 4, 8, 12, 16, 24 and 32. Each row has a one-in-four chance of being tagged and a positive integer from 1 to 99. The target is the sum of tagged values. We fixed λ at 0.04 reward units per simulated call. No Prime text was used for training.

The simulator gives the direct reader one window of eight raw records. A workspace filters tagged records, reads each page and then answers. A recursive reader delegates one sum per page before joining. With P pages, including one page for an empty result, their costs are 1, P + 1 and 2P + 1. Both paged readers use exact arithmetic and have equal access to the evidence. Recursion therefore cannot improve their accuracy here. This is a negative control for needless delegation.

| Policy | Correct / 240 | Total calls | Mean utility |
|---|---:|---:|---:|
| Always direct | 99 | 240 | 0.3725 |
| Always workspace | 240 | 498 | 0.9170 |
| Always recursive | 240 | 756 | 0.8740 |
| Learned selector | 240 | 418 | 0.9303 |

*Table 4. Deterministic simulation. The selector used direct reading for widths 4 and 8 and the workspace for larger packets. It saved 80 calls, or 16.1%, against the best fixed arm by utility.*

### The same policy under a different window

| Records per window | Router accuracy | Router utility | Workspace utility |
|---|---:|---:|---:|
| 4 | 89.2% | 0.8065 | 0.9013 |
| 8 | 100% | 0.9303 | 0.9170 |
| 16 | 100% | 0.9333 | 0.9200 |

*Table 5. The policy is frozen and the same development draws are replayed. With four records per window, the router misses 26 packets while the workspace still solves all 240.*

A width-only policy learns a property of its reading environment. Lower capacity makes direct reading lossy for width eight. Higher capacity leaves avoidable workspace calls. Include the model’s effective context and preview sizes in a future policy or retrain whenever those limits change. The simulator imposes a hard direct window. The actual GDK direct arm supplies the full packet, so these numbers cannot predict its live accuracy.

---

## What would establish a training gain?

The three live trials establish protocol feasibility on one prescribed task. A larger study should let the model decide whether to delegate. Freeze the model, tool schema, token budget, renderer and sampling settings. Rotate arm order within matched packets. Use train data for fitting, dev data for selection and an untouched test split for the final comparison.

### A testable next experiment

**Separate access from delegation.** Estimate workspace minus direct, then recursive minus workspace on the same packets. Record the fraction that actually spawn children. Report paired differences in verified reward, exact accuracy, clean completion, total tokens, calls and latency. Bootstrap by packet, keeping all arms and samples together.

**Make the cost comparison falsifiable.** Predefine the price of additional work. Require positive held-out utility against the best fixed arm chosen on dev. Report an equal-token-budget comparison as a second check. Route denials and infrastructure faults need separate counts to avoid teaching the model that a provider outage is a reasoning error.

**Before updating language-model weights.** Capture exact token IDs, behavior log probabilities, policy revision, per-node observations, masks and termination causes. Exclude environment output from the action loss. Treat repair attempts separately and compare the trained checkpoint against the same base under the frozen harness. Neither a correct parent nor a successful router supplies those missing traces.

### A prediction that could fail

The strongest case for a child is a partitionable task with several independent, difficult subtasks and a cheap way to verify the join. If matched recursive runs fail to improve utility on that subset, retain the workspace baseline. If gains appear only at a larger budget, report the extra compute alongside the improvement.

### References and reproducibility

[1] Prime Intellect Team. INTELLECT-4 technical report. 2026. §§3.2–3.4, 4.5 and Appendix G. https://www.primeintellect.ai/papers/intellect-4.pdf

[2] A. L. Zhang, T. Kraska and O. Khattab. Recursive Language Models. 2025, revised 2026. https://arxiv.org/abs/2512.24601

[3] S. Karten et al. Prime Agent, a self-improving RLM agent. 2026. https://www.primeintellect.ai/blog/prime-agent

[4] Prime Agent 0.10.10. Python tool and print-mode child resolution. https://github.com/PrimeIntellect-ai/prime-agent/tree/f3a3acfa5daaf4018204d20a1c4bcd9b75e00e28/crates

[5] Prime Inference. Free model catalog entry, checked 20 December 2026. https://app.primeintellect.ai/dashboard/inference/serverless/PrimeIntellect/INTELLECT-4-free

[6] DataGoblin. GDK recursive workspace and paired benchmark, base fe3bf027. https://github.com/MoralityLabAI/DataGoblin/tree/fe3bf02731667e7d051983ebe7f98bc83ed194db/gdk

[7] Z. Shao et al. DeepSeekMath. 2024. https://arxiv.org/abs/2402.03300

Run `gdk-posttrain demo --out runs/router-demo` in a fresh directory after installing DataGoblin. See `gdk/RLM.md` for the guarded probe, paired collector and replay contracts.
