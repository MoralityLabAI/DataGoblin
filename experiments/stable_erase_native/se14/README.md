# SE14-JAC-01: full state-dependent write Jacobian and fixed-input halting

This is a synthetic mathematical qualification precursor to frozen-Aleph SE14, based on the exact `DGMem02Cell.write_step` source in SE13 commit 72d3db95ddd04b02e4b35bd9a7a572d66300a31d. It does not load a real checkpoint or run native training. The SE13 source uses a scalar sigmoid gate on the concatenation of input, old read norm, and residual norm. Aleph's tied-depth GQA backbone itself does not have this erase mechanism. Keep native backbone and Floodgates KV semantics unchanged.

## Complete Jacobian

Fix a unit key k, target v, decay alpha in (0,1], and effective input-dependent bias b. For memory S, define y=k^T S, residual r=v-alpha*y and gate c=sigmoid(b+u||y||+v_gate||r||). The read-space update is y'=alpha*y+c*r. Away from zero norms its gate gradient is g=c(1-c)(u*y/||y||-alpha*v_gate*r/||r||). The full write differential is alpha(I-c kk^T)Delta+k r^T Dc[Delta], where Dc[Delta]=g dot (k^T Delta). In the orthogonal complement of k it acts as alpha I, and the read-space block is J=alpha(1-c)I+r g^T. Consequently, for key dimension greater than one, the full spectral norm is max(alpha,||J||2). If the gate is state-independent, g=0. A frozen erase gain <=1 does not imply the complete map is nonexpansive.

For read dimension >=2, set a=alpha(1-c), d=r dot g, t=||r|| sqrt(max(0,||g||^2-(d/||r||)^2)). The two-dimensional restriction gives ||J||2=(hypot(2a+d,t)+hypot(d,t))/2, including the orthogonal a eigen/singular direction. Use the scalar absolute formula when read dimension is one. Degenerate zero residual/read norms require a separate derivative or Lipschitz treatment, not division by zero. This experiment explicitly excludes those nondifferentiable points.

A conservative neighborhood bound in exact arithmetic uses L=(|u|+alpha|v_gate|)/4, the global Lipschitz constant of the gate in read coordinates. On a ball of radius R centered at S, the read displacement is at most R, the residual norm is at most ||r||+alpha R, and the gate is at least sigmoid(logit-4LR). Therefore the gain bound is max(alpha, alpha(1-c_min)+(||r||+alpha R)L). It may be pessimistic and does not show contraction of a non-decaying orthogonal state. The floating numerical checks are diagnostics, not an interval-arithmetic proof or a certificate for trained weights.

## Executed qualification

Four gate sensitivity families, four seeds, 32 fixtures per family/seed. Unit keys, rank 2–5, value width 2–5, alpha 0.8/0.95/1. Bias is centered on each sampled state to vary active sigmoid sensitivities. Central finite differences of the entire state map are compared with analytic JVP; independent cyclic Jacobi diagonalization of the finite-difference Gram gives a spectral diagnostic. Sampled points in three radii are checked against the analytic neighborhood bound. These stress distributions do not estimate prevalence in the native checkpoints.

| Family | Fixtures | Frozen expansive | Full expansive | Maximum full gain | Max relative JVP error |
|---|---:|---:|---:|---:|---:|
| constant | 128 | 0 | 0 | 1.000000 | 2.347e-11 |
| weak | 128 | 0 | 0 | 1.000000 | 5.822e-11 |
| moderate | 128 | 0 | 27 | 1.645635 | 8.758e-11 |
| stress | 128 | 0 | 107 | 7.186768 | 3.310e-10 |

## Fixed-input readout stopping

For alpha=1, a fixed key and value, and an arbitrary scalar gate in [0,1], every subsequent read lies on the segment joining the current read and v. For an affine threshold observation, a strict common sign at both endpoints suffices to certify the observation for every future application of that same write. This does not preserve the full state, establish convergence rate, or allow a changed input, key, value, query, or policy. A state-dependent gate can be expansive and still preserve this segment. The synthetic test uses a sigmoid gate, 512 roots, and trajectories through 512 updates. The limiting endpoint label is also checked against naive observation stability, because a finite prefix can miss delayed change.

| Rule | Admitted roots | Future errors (tested trajectory or endpoint) |
|---|---:|---:|
| Two stable changes | 512 | 99 |
| Four stable changes | 512 | 89 |
| Segment guard | 491 | 0 |

The guard admitted 312 roots at depth zero; mean accepted entry 9.297 updates. Endpoint equality with a strict margin is a sufficient exact-arithmetic observation argument under fixed input. It is not an unrestricted Aleph halting theorem.

## Reproduce

```sh
node experiments/stable_erase_native/se14/jacobian.mjs /tmp/se14-jacobian.json
```

Compare integer counts exactly and floating metrics within a stated tolerance across runtimes. A native adapter pilot must extract actual coefficients and actual hidden-state trajectories, include gate derivatives and any state-dependent key/value/decay, compare full JVP/VJP to explicit small Jacobians, and charge all verifier and extraction costs. Never claim a sampled JVP is a spectral upper bound. No native rollout, checkpoint training or deployment has been performed here.

## Native Python integration helper

`src/datagoblin/research/se14_jacobian.py` implements the reduced full-state gain, JVP, VJP and conservative neighborhood bound with NumPy. The fixed-input contract is enforced; near nondifferentiable norm points the point derivative is withheld while the Lipschitz bound remains available. The helper requires a unit key in float64 diagnostic arithmetic. Normalize extracted keys deliberately and report the discrepancy from the native state before using the helper; compare the actual full write with autograd. The bound is evaluated in floating point and is not an outward-rounded interval certificate. Tests compare all columns against central finite differences, compare spectral norms with NumPy SVD, and test the transpose action and degeneracy. Dedicated CI qualifies the helper separately from the prior full campaign.
