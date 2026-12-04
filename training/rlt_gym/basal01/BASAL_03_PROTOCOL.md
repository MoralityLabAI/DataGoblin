# BASAL-03: calibrated recovery pilot (prospective protocol)

Frozen before running the BASAL-03 training core. Public development only. The prior BASAL-02 result motivates retaining intermediate supervision as the baseline and reducing the perturbation burden. No native transformer or sealed data.

## Design

Autonomous weight-tied tanh RNN, 10 observed bits, 20 hidden units, six recurrent visits, same decoder at each visit. One initial input encoding; no input reinjection. All arms use half the loss at visit 6 and half spread over visits 1-5. Adam, LR .003, 18 epochs, 256 examples per epoch, identical initialization and stochastic schedule within seed. Four fresh fit seeds 20261207..10. Fixed partition seed 317593: pair groups defined by the high nine bits of 10-bit target words, with both low-bit values in each group. 128 train, 48 dev, 64 public eval groups (256/96/128 words); disjoint across split and shared across fits. Other groups unused. Evaluation noise and chosen bit fixed within seed across arms. Independent training seed is the model-level unit; overlapping evaluation roots across seeds are not independent evidence.

| Arm | Half the update episodes (other half clean) |
| --- | --- |
| A | Clean throughout |
| B | Random direction (normalized uniform cube) |
| C | Decoder row opposing the current selected-bit logit |
| D | Equal-probability mixture of B and C |

Every intervention after training visit 2 uses L2 dose 0.5 times clean prepatch hidden norm, with perturbation generation treated as stop-gradient. The schedule is Bernoulli 1/2 for B/C/D and shared; all arms run one trajectory per update. Evaluation uses fixed common relative dose 0.5 and a dev-calibrated target dose picked from [0.125,0.25,0.375,0.5,0.75,1,1.5] to minimize distance to 50% immediate selected-bit flips conditional on correct clean selected bit, tie lower dose. Fit-independent evaluation at visit 2 and unseen visit 4. Score endpoint at visit 6; also report immediate, one later, final and extrapolated visit 10. At each dose, compare targeted patch, normalized random patch, decoder-row-space-null patch, clean. Norm and readout closure checked. Full reachable donor replacement with same noisy offset and opposite low bit is a separate information-loss witness: a deterministic autonomous recurrence from identical state cannot output both different complete labels correctly.

## Primary gates

A baseline at fixed common relative dose 0.5, patch at visit 2, endpoint 6. For each B/C/D, mean clean exact accuracy at least A minus 5 percentage points and mean targeted exact at least A plus 10 points. Require both at unseen visit 4 as transfer gate, using the same baseline and dose. Report calibrated comparison separately; no gate shopping. Report per-seed results and conditional recovery, denominator and sustained recovery. Report all arms even failures. This is a four-seed exploratory screening, no powered significance claim. Further validation would require independent training runs and a compute-matched nonrecurrent control. The 5/10 pp values are provisional practical floors inherited from BASAL-02. Relative norms and dev calibration do not guarantee matched damage in evaluation.

## Limitations

Toy binary autoencoding and off-manifold interventions. Same recurrent visits and label schedule; perturbation generation adds small overhead. No explicit verified repair trajectories, donor-trained policy, or adaptive curriculum in this pilot. No inference about consciousness or native RLT mechanisms.
