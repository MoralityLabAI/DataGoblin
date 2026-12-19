# SAE-MUON-03D — residual acquisition and fixed-dictionary pursuit

## Decision

The unlabeled normalized-residual sampler fails the advancement gate for
both optimizers. It selects rare examples at about twice their background
prevalence but adds too little rare exposure to the training stream.
Native Muon gains 6.11 percentage points in rare vector ablation error
and 22.61 points in conditional support recall, below the 10-point
ablation improvement requirement. AdamW degrades. Keep both results.

Fixed learned-dictionary pursuit is a useful independent secondary result:
on the random-sampled models it reduces natural-distribution reconstruction
NMSE by 53.0% (AdamW) and 46.2% (native Muon), without increasing the
maximum support size. Rare support precision improves, but causal vector
error remains close to 90%. This does not establish that all rare
information is absent from the learned decoder: greedy support search and
the one-to-one feature assignment remain limiting factors.

## Provenance and reproduction

DataGoblin PR #318, parent df4f46548b1722e9695aab17b39213353c34230b.
Local dependency Git blobs verified:
- sae_muon03b.py cdbbb7cb95ef8bb111ac1047e253b2d6029c5b5c
- sae_muon03c.py d6e05ccd2f7f41b0d7797796a3d2afafecaf66b7

Tested source:
- sae_muon03d.py 93dd360e1eae6d89fabd629290467509b9c74073
- test_sae_muon03d.py 35732d1a4b77336c9e4a3cf0f7c0bd6938ab106b

CPU Torch 2.10.0+cpu, SciPy 1.17.0, one Torch thread per worker,
deterministic algorithms. Code and gate specified locally before execution;
no independent preregistration. Two parallel development workers, four
parallel confirmation workers, each with a 160-second timeout.
All six workers produced complete inventories and empty stderr.
Raw receipts SHA256:
- dev_all.jsonl 0d2dd0414ec736e28c420d86a3ee1b501e2d43ee351f0018cee000abc38da7df
- conf_all.jsonl 652141e347a2662070dc68c09f693988353f535f6ae7a3e46628f0250e62de87

From the experiment directory with an existing fresh external RECEIPT_DIR:

    for w in 8623 8630; do
      timeout 160s python sae_muon03d.py --phase dev --world "$w" > "$RECEIPT_DIR/dev_$w.jsonl" 2> "$RECEIPT_DIR/dev_$w.err"
    done
    cat "$RECEIPT_DIR"/dev_8623.jsonl "$RECEIPT_DIR"/dev_8630.jsonl > "$RECEIPT_DIR/dev_all.jsonl"
    chmod a-w "$RECEIPT_DIR/dev_all.jsonl"
    python sae_muon03d.py --phase select --dev-rows "$RECEIPT_DIR/dev_all.jsonl"
    for w in 8641 8650 8663 8672; do
      timeout 160s python sae_muon03d.py --phase confirm --world "$w" --dev-rows "$RECEIPT_DIR/dev_all.jsonl" > "$RECEIPT_DIR/conf_$w.jsonl" 2> "$RECEIPT_DIR/conf_$w.err"
    done
    cat "$RECEIPT_DIR"/conf_8641.jsonl "$RECEIPT_DIR"/conf_8650.jsonl "$RECEIPT_DIR"/conf_8663.jsonl "$RECEIPT_DIR"/conf_8672.jsonl > "$RECEIPT_DIR/conf_all.jsonl"
    python sae_muon03d.py --phase summary --dev-rows "$RECEIPT_DIR/dev_all.jsonl" --confirm-rows "$RECEIPT_DIR/conf_all.jsonl"
    python -m pytest -q test_sae_muon03b.py test_sae_muon03c.py test_sae_muon03d.py

Keep raw receipts external per AGENTS.md. No real activations, production
checkpoint, GPU or TPU access. No complete replay in this round.

## Design

Two development and four fresh confirmation dictionary worlds, each crossed
with rare-neighbor correlation .6 and .9. Keep the rare support weight .032,
as the earlier low-frequency condition was hardest. The two optimizer LRs
are inherited from 03B (AdamW .02; native BF16 Muon .03; common bias .003).
No optimizer tuning or superiority comparison. SAE size D=24, K=36 planted,
H=72 learned; positive TopK=3; normalized decoder; common clipping.

Per world/correlation, generate separate natural 8192-example warm and
8192-example continuation streams, a shared 131072-example natural candidate
pool, a natural evaluation panel of 2048 and a rare-active conditional panel
of 512, each from distinct seeded RNG streams. Reuse the world random streams
across correlations to pair corresponding examples. One initialization per
world. Within each optimizer/cell, run 64 warm updates, save model/optimizer
state and Muon moments in memory, and branch all continuations from that
state. Select 12.5% or 25% replacement (1024 or 2048 continuation samples);
retain the same natural tail and permutation in every sampling comparison.
Random sampler uniformly chooses from the shared pool, residual sampler
sorts descending by relative squared reconstruction residual
||x-SAE(x)||^2 / max(||x||^2,1e-8), and privileged label sampler takes
rare-active rows first in the same random order, filling with inactive
rows if necessary. The residual and random selection logic ignores labels;
only the label sampler uses privileged labels. Labels are also used for
offline evaluation. They never enter the reconstruction loss.

Every branch has 128 effective updates and 16384 training presentations.
Physical execution reuses the warm prefix: 48 development branches and
48 confirmation branches, plus 24 unique warm starts. Total actual 7680
optimizer updates and 983040 example presentations; effective per-branch
total including repeated shared prefixes is 1572864 presentations.
There are 12 candidate pools across phases, each of 131072 rows, and
24 optimizer-specific score passes, totaling 3145728 scored examples.
All arms have the same candidate pool and continuation budget, but
acquisition computation differs. The implementation computes scores once
per warm model even for the random/label comparisons; timing is reported
as shared score time and individual selection time, not equal-cost
wall-clock comparison. Privileged label generation is not a practical
real-data acquisition method.

For each learned dictionary, compare the normal encoder to a fixed-decoder
pursuit with support <=3. Greedily choose an unused atom by residual dot
product and refit after each addition. FP64 subset-enumeration least squares
with 1e-10 ridge handles small-support degeneracy. Also refit the original
encoder support and retain the lowest residual of greedy proposal, refit
and original encoder. Thus reconstruction non-increase follows by
construction, up to numerical rounding; this is not an exhaustive search
over all learned atoms. Causal metrics and dictionary alignment follow 03C.
Re-encoding can use slightly fewer than three active codes. The planted
dictionary exhaustive oracle is repeated on all eight confirmation cells.

Development selection: prefer feasible fractions (NMSE ratio <=1.10 and
natural FPR increase <=.05); among feasible fractions select lowest
conditional ablation error, ties favor smaller fraction; if none feasible,
retain best error as diagnostic with feasibility false. Freeze per
optimizer before confirmation. Confirmation residual gate additionally
requires >=.10 mean ablation error reduction, >=.10 conditional recall
gain, >=3/4 world-mean wins and positive mean ablation gain at both
correlations, with the same NMSE and FPR vetoes. Re-encoding is a secondary
diagnostic, not an independently gated promotion.

## Development results

| Arm | Fraction | Ablation gain vs random | Recall gain | NMSE ratio | FPR change | Feasible |
|---|---:|---:|---:|---:|---:|---|
| AdamW | .125 | -.000304 | -.002427 | 1.0630 | -.001048 | yes |
| AdamW | .25 | -.000728 | -.007767 | 1.1665 | -.003577 | no |
| Native | .125 | .009265 | -.037966 | 1.0735 | -.026847 | yes |
| Native | .25 | .002911 | -.052136 | 1.2662 | -.027222 | no |

Both select .125 because the larger fraction breaches reconstruction
constraints. Development receipt made read-only before confirmation.

## Confirmation results

Means over eight world/correlation cells (four independent world clusters).
Candidate pool rare-active prevalence .019651.

| Arm | Sampler | Selected rare | Continuation rare | NMSE | Conditional recall | Ablation error | FPR |
|---|---|---:|---:|---:|---:|---:|---:|
| AdamW | random | .021484 | .019165 | .062008 | .199825 | .926125 | .031699 |
| AdamW | residual | .040161 | .021500 | .063977 | .154010 | .943697 | .024677 |
| AdamW | label | 1.000000 | .141479 | .065652 | .372640 | .827110 | .056538 |
| Native | random | .021484 | .019165 | .062157 | .140894 | .950678 | .017787 |
| Native | residual | .040527 | .021545 | .061209 | .367028 | .889559 | .065913 |
| Native | label | 1.000000 | .141479 | .063649 | .403051 | .852641 | .067130 |
| True dictionary exhaustive | oracle | NA | NA | .003837 | 1.000000 | .028631 | .000000 |

Average score time per pool in confirmation .146678 s AdamW and .138649 s
native. Residual sort .016051/.015653 s; random index selection
.000802/.000773 s. These are observed CPU timings under four-worker
concurrency; they exclude generation, training and evaluation time.

| Arm | Mean ablation gain | Recall gain | NMSE ratio | FPR increase | World wins | Gate |
|---|---:|---:|---:|---:|---:|---|
| AdamW | -.017572 | -.045815 | 1.031752 | -.007023 | 1/4 | FAIL |
| Native | .061119 | .226135 | .984751 | .048126 | 3/4 | FAIL |

Native's correlation-specific ablation means improve .919402 to .868435
at .6 and .981954 to .910683 at .9. Its absolute gain misses the .10
threshold. AdamW degrades at both correlations. The modest increase in
continuation rare exposure suggests ranking normalized residual energy
alone is too nonspecific. Label enrichment is a diagnostic, not a
deployable sampler, and is smaller here than 03C because only the second
half of training is enriched.

## Fixed-dictionary secondary result

| Optimizer | Sampler | Encoder NMSE | Pursuit NMSE | Encoder rare ablation | Pursuit rare ablation | Encoder precision | Pursuit precision |
|---|---|---:|---:|---:|---:|---:|---:|
| AdamW | random | .062008 | .029140 | .926125 | .894274 | .087024 | .319383 |
| AdamW | residual | .063977 | .030728 | .943697 | .928010 | .148799 | .227045 |
| AdamW | label | .065652 | .032392 | .827110 | .798207 | .099284 | .239639 |
| Native | random | .062157 | .033440 | .950678 | .910528 | .238274 | .414790 |
| Native | residual | .061209 | .032508 | .889559 | .862421 | .202557 | .386704 |
| Native | label | .063649 | .035381 | .852641 | .844914 | .102109 | .217222 |

Random-sampled AdamW conditional recall rises .199825 to .313564, and
native .140894 to .279614; their natural FPR changes -.005018 and
+.000494 respectively. Mean pursuit L0 stays between 2.9986 and 3.0
over all arms. At .9 correlation, pursuit slightly worsens AdamW random
ablation (.929130 to .931736); native improves only .981954 to .978270.
Reconstruction fidelity alone is a weak proxy for rare causal fidelity.
The true-dictionary oracle again demonstrates observability under that
privileged dictionary assumption, not unsupervised identifiability.

## Next compute action: SAE-MUON-03E

Separate decoder representation, support search, and single-feature
assignment. On new worlds, compare the learned decoder's best positive
one-, two-, and three-atom approximations to the planted rare directions,
then compare exhaustive learned-dictionary sparse inference to the greedy
pursuit and trained encoder on a bounded rare panel. Audit matched
reconstruction and true contribution recovery, including distributed
rare representations. Use a planted-rare-atom insertion control and a
matched random insertion to test whether the bottleneck is dictionary
coverage. If that control helps, try unlabeled directional residual
clustering and atom birth/recycling with a fixed latent budget, comparing
random residual directions and label-informed insertion. Calibrate only on
new development worlds before independent confirmation. No layer-23
paper claim, optimizer replacement, or real-data deployment from 03D.

## Verification

11 isolated pytest tests passed (8 inherited, 3 new); Python compilation
passed. Source hash verified against the remote commit at handoff.
Full repository checkout is blocked by direct Git DNS resolution
(Could not resolve host: github.com); full-repo pytest remains unrun.
Ruff unavailable (No module named ruff). No actual accelerator timing,
full replay, or original March capture reproduction. No generated runs
or model weights committed. Four independent confirmation worlds and
two correlations at a single low frequency limit generalization.
