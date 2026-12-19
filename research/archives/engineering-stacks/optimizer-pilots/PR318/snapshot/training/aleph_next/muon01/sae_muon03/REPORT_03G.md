# SAE-MUON-03G — retention of planted causal directions

## Decision

Decoder-only freezing passes the predeclared privileged retention gate for
both optimizers. Full-slot freezing and 0.1x slot updates fail. Geometry
retention is necessary for this intervention, but the trained encoder can
still stop activating a perfectly retained atom. The next compute should
target selective encoder support/amplitude recovery with the decoder
frozen. Do not promote an optimizer or claim real-model layer-23 recovery.

## Provenance

DataGoblin draft PR #318; parent 669bfd39d06ea29433549e9bcf9965ada11a1b47.
The five local dependencies from 03F were checked by Git blob hash against
the pinned previous handoff:
- sae_muon03b.py cdbbb7cb95ef8bb111ac1047e253b2d6029c5b5c
- sae_muon03c.py d6e05ccd2f7f41b0d7797796a3d2afafecaf66b7
- sae_muon03d.py 93dd360e1eae6d89fabd629290467509b9c74073
- sae_muon03e.py 548c03a851321659e6c861827efe81dc2cd08744
- sae_muon03f.py b828376dbcedb3f92daaa4c97f041598b31a2fbb

New locally executed source blobs:
- sae_muon03g.py 799bbfe9fc204ed0d41633d8ea78461056db2d4b
- test_sae_muon03g.py 335f15ce6ad66a4d8e501916f8129df35638bc7e

Torch 2.10.0+cpu, SciPy 1.17.0. Four workers, each one Torch
thread, deterministic algorithms, 240-second external timeout per
worker. All workers exited 0, stderr empty; 80 complete result rows.
Combined raw JSONL SHA256:
5e5d044e168ff2ea6f3beaebb1d4a8cd215289a5de5a33a2440dc2086ea46ad5.
Raw receipts remain outside Git per AGENTS.md. All modes, seeds and
gate fixed in local code before launching workers; no independent
external preregistration or second full replay.

Reproduce in this directory with a fresh external RECEIPT_DIR:

    for w in 8903 8910 8923 8930; do
      timeout 240s python sae_muon03g.py --world "$w" > "$RECEIPT_DIR/$w.jsonl" 2> "$RECEIPT_DIR/$w.err"
    done
    cat "$RECEIPT_DIR"/8903.jsonl "$RECEIPT_DIR"/8910.jsonl "$RECEIPT_DIR"/8923.jsonl "$RECEIPT_DIR"/8930.jsonl > "$RECEIPT_DIR/all.jsonl"
    python sae_muon03g.py --summary "$RECEIPT_DIR/all.jsonl"
    python -m pytest -q test_sae_muon03b.py test_sae_muon03c.py test_sae_muon03d.py test_sae_muon03e.py test_sae_muon03f.py test_sae_muon03g.py

## Experimental design

Four fresh synthetic dictionary worlds, each crossed with rare-neighbor
cosine .6 and .9 and the two inherited optimizer settings (AdamW matrix
LR .02; native BF16 Muon .03; AdamW bias .003). Rare support weight
.032, D=24, K=36 planted atoms, H=72 learned atoms, positive TopK=3.
Train on 16384 natural draws (128 updates of batch 128). Select the two
least-used encoder slots on a distinct natural 2048-example panel, with
ties broken by index. Both slots are unused on that panel in every base
fit. This is not a lifetime deadness certificate.

Construct identical planted insertions by replacing those decoder columns
and encoder rows with the two true rare unit vectors, biases set to zero.
Hold the remaining parameters fixed at insertion. Compare:
- unchanged, no insertion and free continuation;
- free, planted insertion then unrestricted continuation;
- decoder_freeze, planted decoder columns exactly retained, encoder rows
  and bias updated;
- slot_freeze, decoder/encoder/bias exactly retained in inserted slots;
- slow, 0.1x raw displacement in all inserted coordinates, followed by
  decoder unit normalization.

All five branches reset the full optimizer state, including unchanged.
Use the same continuation stream of 8192 natural examples, 64 updates.
No LR search; 0.1 is a fixed diagnostic choice. Apply projection AFTER
the raw optimizer update (including Muon orthogonalization and AdamW);
restore frozen coordinates bitwise, scale selected slow displacement
before decoder normalization. All moments continue to evolve from full
gradients; this is a projected optimizer, not a submatrix Muon variant.
At a given model state the rest of the raw optimizer update is computed
normally, but trajectories diverge and the unprotected coordinates can
adapt differently. Decoder-only and full-slot freeze are verified
bitwise at each step and final checkpoint.

Evaluate at steps 0,8,16,32,64 on a distinct natural 512-example panel
and rare-conditioned 128-example panel. The same panel is reused across
checkpoints without tuning. Primary causal intervention ablates the two
fixed physical insertion slots, with pure positive greedy support search
from 03F (no encoder proposal). Secondary rematched Hungarian evaluation
and the trained encoder are recorded. Cone coverage is independently
computed at each checkpoint by the FP64 enumerator from 03E. At 0 and
64 also exhaustively decode the same prefixes (128 natural,64 rare
examples), including greedy on those identical prefixes. Exhaustive
support search checks 62268 nonempty supports plus zero; no skipped
ill-conditioned supports. Per-example reconstruction non-increase vs
greedy checked at tolerance 2e-5 squared error. Exhaustive error is a
bounded-panel diagnostic rather than full-panel evaluation; greedy and
trained encoder are evaluated on the larger panels. Neither insertion
nor labels are deployable discoveries.

16 base fits, 80 continuations, 7168 actual optimizer updates and
917504 example presentations (shared base fit counted once).
80 branch records, 400 checkpoint entries, 352 actual assessed states
(initial planted metrics reused across four branches); 112 actual
exhaustive audit calls (32 initial and 80 final). Each call uses
192 examples, for 21504 exhaustive example decodes. No accelerator
or production model access.

Frozen diagnostic gate per optimizer vs free planted continuation:
mean fixed-slot greedy ablation gain >=.15; final exhaustive audit gain
>=.10; greedy NMSE ratio <=1.10; natural pair FPR increase <=.05;
mean positive cone-3 approximation error <=.10; positive gains in both
correlations and at least 3/4 world means. These gates measure retention
of known planted directions; no optimizer-superiority inference.

## Results

Mean over eight world/correlation cells per optimizer, four independent
world clusters. Errors are relative vector ablation errors; smaller
is better. Exact = exhaustive on the fixed audit prefix.

| Optimizer | Mode | Greedy error 0 | Greedy error 64 | Exact error 64 | Cone3 error 64 | Greedy NMSE 64 | Greedy pair FPR 64 |
|---|---|---:|---:|---:|---:|---:|---:|
| AdamW | unchanged | .995690 | .994632 | .996550 | .401787 | .042370 | .020952 |
| AdamW | free | .383097 | .627618 | .504769 | .223376 | .041506 | .080454 |
| AdamW | decoder freeze | .383097 | .372988 | .080836 | ~0 | .040108 | .038386 |
| AdamW | slot freeze | .383097 | .427425 | .401537 | ~0 | .067758 | .239779 |
| AdamW | slow | .383097 | .511338 | .438721 | .192103 | .043806 | .191473 |
| Native | unchanged | .995274 | .995322 | .991608 | .378454 | .049196 | .015445 |
| Native | free | .377899 | .991043 | .988650 | .387568 | .050569 | .031372 |
| Native | decoder freeze | .377899 | .397816 | .132098 | ~0 | .048956 | .027649 |
| Native | slot freeze | .377899 | .453863 | .418714 | ~0 | .078285 | .303521 |
| Native | slow | .377899 | .503019 | .437077 | .146995 | .052852 | .234300 |

At insertion exact error .081029 AdamW, .148623 native. At 64 decoder
freeze it is .080836/.132098. Greedy mean reconstruction improves 3.37%
and 3.19% relative to unrestricted planted continuation. Exact pair
recall .998047/.968750; exact natural pair FPR .017121/.015001.
Full-slot freezing preserves exact cone geometry but makes the rest of
the dictionary adapt around inappropriate encoder firing patterns,
with large reconstruction and false-activation penalties. The observed
tradeoff is consistent with that mechanism; this study does not
independently isolate the adaptation pathways.

| Optimizer | Mode | Greedy gain | Exact gain | World wins | NMSE ratio | FPR change | Gate |
|---|---|---:|---:|---:|---:|---:|---|
| AdamW | decoder freeze | .254629 | .423933 | 4/4 | .966318 | -.042069 | PASS |
| AdamW | slot freeze | .200193 | .103232 | 4/4 | 1.632478 | .159325 | FAIL |
| AdamW | slow | .116280 | .066049 | 4/4 | 1.055410 | .111019 | FAIL |
| Native | decoder freeze | .593227 | .856552 | 4/4 | .968097 | -.003723 | PASS |
| Native | slot freeze | .537181 | .569936 | 4/4 | 1.548082 | .272149 | FAIL |
| Native | slow | .488025 | .551573 | 4/4 | 1.045140 | .202928 | FAIL |

Decoder-freeze gains by rho .6/.9: .174942/.334316 AdamW,
.694126/.492327 native. Cone error <=1.5e-15 (FP64 roundoff),
bitwise equality of frozen columns and full-slot controls verified.
Slow arm breaches cone and FPR constraints for both optimizers,
and also gain thresholds for AdamW. Slot freeze breaches NMSE/FPR.

Native free continuation fixed-slot cosine curve:
1.00000,.98780,.95695,.80371,.10119. AdamW free:
1.00000,.96288,.93322,.92373,.93501. Geometry drifts substantially
and the rest of the dictionary does not repair the causal coverage
within the three-positive-atom budget.

## New bottleneck: encoder suppression despite intact geometry

Final decoder-only freeze:

| Optimizer | Inference | Pair recall | Pair FPR | Rare ablation error |
|---|---|---:|---:|---:|
| AdamW | trained encoder | .411133 | .036906 | .750304 |
| AdamW | greedy pursuit | .853516 | .038386 | .372988 |
| AdamW | exhaustive audit | .998047 | .017121 | .080836 |
| Native | trained encoder | .006836 | .004483 | 1.000783 |
| Native | greedy pursuit | .842773 | .027649 | .397816 |
| Native | exhaustive audit | .968750 | .015001 | .132098 |

The frozen geometry alone cannot ensure selective amortized inference.
Native encoder reconstruction NMSE after decoder freeze is .065009
(vs .064266 unrestricted), despite near-total loss of its rare-slot
activation. AdamW encoder NMSE .048902 vs .048244 unrestricted.
Full slot freezing preserves high recall for the trained encoder
(.955078 for both optimizers) but also FPR (.423797/.433805).
Thus selecting a causal direction and assigning its activation are
separate measurable problems. Exhaustive metrics use a smaller fixed
prefix; exact vs greedy on that same prefix for decoder freeze yields
.080836 vs .375195 AdamW and .132098 vs .381860 native. The inference
gap is not merely a panel-size effect. This is a planted synthetic
retention diagnostic, not evidence for the original March model.

## Next compute action — SAE-MUON-03H

Keep both inserted decoder columns fixed. On fresh development worlds,
test encoder-only training with sparse pursuit teacher codes and a
matched ordinary reconstruction baseline. Use natural training examples
plus a separately charged unlabeled acquisition pool; do not use true
feature labels in the loss. Include a privileged true-support teacher
as an explicit ceiling, a shuffled-teacher control and a full dictionary
reconstruction constraint. Calibrate support threshold and teacher
weight only on development, freeze before fresh confirmation, and
measure per-atom recall/precision, amplitude, fixed-slot causal error,
FPR and NMSE at equal support budgets. Audit both inference paths on
identical held-out samples. Consider encoder-slot competition rather
than further optimizer tuning. Real activation replication remains
outstanding.

## Verification and limitations

27 isolated pytest tests passed (19 inherited and 8 new); py_compile
passed. Direct git ls-remote failed with Could not resolve host:
github.com. Full repository pytest remains UNRUN; python -m ruff
check . failed (No module named ruff). Source and test remote blobs
checked at handoff. No complete replay, actual device timing, or
real March activation capture. No generated runs, weights, credentials
or protected data committed. This uses four independent worlds, one
fit per world, one rare frequency, two correlations, privileged
planted directions and an optimizer-state reset at continuation.
