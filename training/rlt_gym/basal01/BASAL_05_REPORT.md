# BASAL-05: compositional parity learning

Frozen [protocol](https://github.com/MoralityLabAI/DataGoblin/blob/e80cb12f0803927e2ea075c1763e515e132720ab/training/rlt_gym/basal01/BASAL_05_PROTOCOL.md). Primary CPU V8 execution: 18 fits, 177,984 optimizer updates, 3 paired seeds. Toy scalar recurrent cell, not a transformer. Six training recipes; 824 programs per epoch (16/56/240/256/256 at lengths 2/3/4/5/6), 12 epochs, 9,888 updates per fit. The local verifier independently recomputes parity of the negative active inputs at every prefix; all eight local truth-table entries occur in the training traces. Longer mixed programs contain both operation types; all-XOR programs excluded from training except length two. Public dev and eval, no tuning. Evaluation length is held out; primitives are shared. Train-length gate uses in-sample train accuracy (the primary protocol did not specify a separate same-length set); independently sampled 128 nontraining programs each at lengths five and six are also reported. The nonrecurrent models are intentionally simple, not compute-matched general alternatives. Direct slot weights beyond length six receive no data gradients and retain their initialization. Direct count receives the supplied active-negative count divided by six.

## Frozen primary outcomes

Accuracy averaged over 3 fit seeds, 256 public programs per length per fit (768 scores per length per arm; models and roots are reused across lengths). Whole-trace accuracy is the fraction of programs for which every decoded intermediate state is correct.

| Recipe | Parameters | Train exact | Dev length 7 | L8 | L12 | L16 | Whole trace L16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Terminal | 41 | 100 | 100 | 100 | 100 | 100 | 100 |
| Autonomous trace | 41 | 100 | 100 | 100 | 100 | 100 | 100 |
| Teacher forced | 41 | 82.69 | 74.48 | 74.74 | 69.01 | 66.41 | 37.76 |
| Product features | 65 | 87.30 | 68.49 | 97.27 | 94.14 | 91.28 | 66.67 |
| Direct slots | 273 | 74.96 | 55.34 | 47.79 | 51.56 | 52.47 | n/a |
| Direct count | 25 | 34.71 | 30.08 | 30.47 | 44.53 | 44.14 | n/a |

Terminal and autonomous trace solve every long mixed and all-XOR test program in each of the three seeds, with every prefix correct. They also achieve 100% on nontraining short programs at lengths 5 and 6. All-XOR exact for teacher 66.93/72.66/67.45, product 89.32/85.16/84.11 at lengths 8/12/16 respectively. The gate requiring a 10 pp trace gain fails (0 pp; train delta 0 pp). The endpoint-only loss mean for terminal is .02349 and the mixed trace objective mean is .0002776. These objectives differ, so their scalar values are not a matched accuracy or convergence comparison. Trace uses 47,712 supervised state targets per fit vs 9,888 for terminal; both use 47,712 recurrent cell executions in the training forward passes. Teacher forcing uses verifier states in place of recurrent predicted states during training, so its exposure and gradient paths differ. Gradients checked at sampled coordinates for all six recipes; largest absolute finite difference discrepancy 2.45e-9 (product). No formal statistical significance with three training seeds.

Local truth counts across three seeds: terminal 8/8/8, trace 8/8/8, teacher 8/7/7, product 8/8/0 (each denominator eight). The third product fit gets 91.80/82.42/73.83 percent on even lengths 8/12/16 despite every local truth-table entry having the wrong sign. This is an observed state/readout mismatch, not a proof of exact phase inversion.

## Post-result mechanistic diagnostic

basal05_diagnostic.mjs reproduces the same training schedule and records trained weights, odd-length programs, and numerical sufficient invariant-region checks. It exactly reproduces the primary aggregate in the V8 execution. The first diagnostic used a single 32-bit RNG output for a 34-bit length-17 program ID, restricting low digits; that sampler was corrected at 0ac6b41 to combine two draws, and all diagnostics rerun. Length 17 direct slots omitted because that model has 16 slots. The diagnostic is exploratory, not a preregistered confirmation. Two full diagnostic executions each repeat 18 fits/177,984 updates; the first superseded run is retained in the commit history and excluded from the reported final diagnostic receipt.

Odd-length 9/13/17, 256 programs each: terminal and trace each score 100% final and whole-trace in all seeds. The failed product seed 20261216 scores 8.20/16.80/29.69 percent and zero whole-trace. The other two product fits solve all odd-length programs. This illustrates the need for length-parity coverage as well as local state evaluation.

### Continuous invariant regions

Let F(a,x,o)=tanh(v^T tanh(W z(a,x,o)+b)+c), with z=[a,x,o] for the ordinary cell. For fixed x,o in {-1,+1}, derivative magnitude is bounded globally by L=sum_i |v_i| |W_i,0|, since each tanh derivative is at most one in absolute value. For product features, add the magnitudes of the three extra weights multiplying a to each corresponding input derivative bound. If for each s,x,o in {-1,+1}, every a in the signed interval I_s(r)={s u : r<=u<=1} satisfies g(s,x,o) F(a,x,o)>=r, where g(s,x,o)=s*x for XOR and s for identity, then F maps that entire interval into I_g(r). Induction from a0=+1 yields exact sign parity for every finite program under real arithmetic, independently of sequence length.

Sufficient numerical test: subdivide each interval into 2048 equal subintervals; at each midpoint calculate g F, subtract L*(1-r)/4096 and r. A positive minimum provides a sufficient margin modulo numerical rounding. The script requires margin >1e-8; this is a floating-point evaluation of an analytic Lipschitz bound, not an outward-rounded interval proof or Lean certificate.

| Recipe/seed | r=.5 minimum margin | r=.75 minimum margin | r=.9 minimum margin |
| --- | ---: | ---: | ---: |
| Terminal 14 | .15448 | .05068 | -.09903 |
| Terminal 15 | .14528 | .17226 | .05046 |
| Terminal 16 | .05251 | -.12745 | -.27723 |
| Trace 14 | -.01137 | .17144 | .06644 |
| Trace 15 | .14830 | .19600 | .07888 |
| Trace 16 | -.04673 | .17026 | .07301 |

All three terminal fits pass at r=.5. All three trace fits pass at r=.9. A larger r establishes invariance of a narrower high-confidence region; it does not prove a broader basin or stronger perturbation recovery. A failed sufficient test does not establish failure of invariance. Each of the six fits has at least one positive region certificate candidate, an explanation of length generalization tied to the learned scalar dynamics rather than just sampled test performance. The teacher and product seeds with failed truth tables have no passing tested region. Outward-rounded verification is the next mathematical step.

## BASAL-06 proposed: parity repair curriculum with a verified recurrent cell

Return to BASAL-04's original word reconstruction, rather than comparing more monolithic MLPs. Use a shared local transition per bit, frozen or initialized from BASAL-05, with explicit donor-high and anchor input and an independently verified local trace; compare terminal-only vs intermediate supervision at equal optimizer budgets and separately equal target-label budgets. Test structural high-nibble holdout and unseen word width, permute bit positions, include erased/donor anchors and the finite information ceiling. Use fresh training seeds, explicit held-out composition roots, a direct shared local XOR decoder (same local features and weight sharing), and the symbolic inverse. A one-step decoder is sufficient for the simple parity anchor; recurrence needs a multistep syndrome or sequentially revealed constraints to demonstrate added computational value. Register corruption recovery within the verified invariant region and outside it, with protected versus erased source information. Native RLT and BPD integration remain untested. No paid inference or GPU.

## Reproduce

    node training/rlt_gym/basal01/basal05.mjs --check > basal05.json
    node training/rlt_gym/basal01/basal05_diagnostic.mjs > basal05_diagnostic.json

Primary and final diagnostic receipts retain per-program predictions, source task definitions and training metrics; diagnostic also retains weights. Hosted replay pending at report writing. All public synthetic development.
