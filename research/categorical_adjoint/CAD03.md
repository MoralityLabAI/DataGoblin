# CAD-03: optimizer hyperadjoints for data selection

## Reproduce

`python research/categorical_adjoint/cad03.py > cad03-receipt.json`

CPU, PyTorch 2.10.0+cpu, float64, one thread. Reuses CAD-02 tied transformer (width 8, MLP width 12, depth 4). Smooth Adam variant uses sqrt(v_hat+epsilon^2), epsilon=1e-6, to make the optimizer map differentiable at zero moment; this differs from ordinary Adam's sqrt(v_hat)+epsilon. Forty warm-up updates, batch 32, followed by one or four intervention-horizon updates with identical schedule and initialization. Candidate loss mass is 0.5 on the first intervention update, with background loss mass 0.5; subsequent updates use background only.

Split seed 603 partitions 256 worlds into 128 background, 32 candidate-reserved, 48 dev, 48 confirm. Select 16 distinct candidate worlds and one query per world; other candidate worlds unused. Dev and confirm each contain 192 queries from their own worlds. Same split and candidate pool across seeds and task families; confirmation is descriptive, with correlated settings. No production gym integration. Candidate weights are continuous simplex coordinates at uniform u. Exact intervention is a vertex e_i; all arms have equal total candidate weight and updates. Candidate selection uses dev only. Random baseline is exact uniform average over 16 vertex interventions. Highest-loss baseline uses pre-intervention candidate training loss; oracle minimizes exact dev loss.

## Optimizer pullback

For g=grad_p L(p,w), m'=b1*m+(1-b1)*g, v'=b2*v+(1-b2)*g^2, p'=p-eta*c1*m'/d with d=sqrt(c2*v'+eps^2) and c_i bias correction multipliers. Given output cotangents (a,b,c), componentwise:
- B=b-eta*c1*a/d
- C=c+eta*c1*c2*a*m'/(2*d^3)
- G=(1-b1)*B+2*(1-b2)*g*C
- input p cotangent = a + H_pp^T G; input m=b1*B; input v=b2*C; input w=(D_w g)^T G.

Compose these local pullbacks across the update trajectory. Local HVPs are computed with PyTorch autograd; no full optimizer graph is retained in the explicit arm, but optimizer states are saved. Full differentiable unroll is a separate reference. Directional score for candidate i is s_i=grad_w J(u) dot (e_i-u). This measures infinitesimal reallocations of mass; vertex interventions test extrapolation. A curvature bound M along the segment would imply |J(e_i)-J(u)-s_i| <= M*||e_i-u||^2/2; this pilot supplies no certified M.

## Observed local receipt

12 hypergradient vector parity checks, max component error 5.204170427930421e-18; 192 tangent finite differences, eps=0.001, maximum error 1.0951255716845631e-7. 192 exact vertex interventions; local runtime 20.36 s. Max-error checks pass at 1e-10 and 1e-6 respectively. The raw JSON is reproduced by CI; local receipt SHA-256 200b07191020dee38a6490a0f5ca5ca96b8f5ffbfb29de3f7f43f2b9ebbca23f includes machine-specific timing.

| Aggregate | Dev | Confirm |
|---|---:|---:|
| mean Spearman ranking correlation |0.9664215686|0.5872549020|
| hypergradient-selected loss delta | -0.0026416142 | -0.0014894883 |
| exact dev-oracle-selected loss delta | -0.0030064303 | -0.0016733173 |
| highest-training-loss-selected delta | -0.0010682663 | 0.0000394026 |
| random vertex expected delta | 0.0005119831 | 0.0008677884 |

Deltas relative to uniform weighting (lower is better). Hypergradient selection attained exact dev winner 7/12; mean dev rank 1.75/16; confirm loss below uniform 11/12 and below random expectation 12/12. Horizon 1 mean dev/confirm correlations 0.9853/0.5495; horizon 4 0.9475/0.6250. Results are small-sample, conditional on one fixed split, and do not establish sustained learning gains, wall-time efficiency, or generalization to new task families. Finite differences and discrete retrains use the same forward update equations.

## CAD-04 proposed preregistration

Freeze disjoint task-generator families, world seeds, model seeds, and training/selection/confirm manifests. Compare random, hardness, diversity, gradient alignment, one-step and longer-horizon hypergradients, and exact discrete oracle on small pools. Record candidate-generation and selection compute, gradient cost, final loss, exact task score, generalization, and selection regret. Test horizon and candidate mass on dev only, then freeze. Test multi-round selection with delayed evaluation, controls for reused dev feedback and selection overfit, and an equal-compute baseline. Estimate paired uncertainty clustered by world split and seed, not by candidate. Add a replayable example-weight/lineage receipt for DataGoblin corpus admission. Only then test model-scale/adapter variants. No paid rollouts.
