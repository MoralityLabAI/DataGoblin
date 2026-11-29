# WR03 AdamW audit

The WR03 raw-gradient bound is an infinitesimal Euclidean SGD statement. AdamW changes the update through moving moments, coordinatewise scaling, decoupled decay and clipping. A raw descent guarantee does not transfer to the optimizer automatically.

For the terminal gradient g at parameters theta and a fixed optimizer state, compute counterfactual post-step parameters theta_a for terminal-only, fixed-weight and budgeted supervision. Measure D_a = <g, theta - theta_a>. When D_terminal > 0, report D_a / D_terminal; otherwise mark the ratio undefined. Also measure the actual same-minibatch terminal loss change. A ratio of 0.9 is an empirical diagnostic here, not a proved guarantee. Ratios can be unstable for tiny positive denominators; retain absolute descent values.

The audit snapshots/restores parameters and optimizer state before every trial, and restores both before the real trajectory step. It uses two fresh model seeds (607, 613), two training trajectories (terminal and budgeted), two architectures (belief and Horn), and three pre-update audit checkpoints (1, 25, 100). There are eight base trajectories, 24 matched optimizer states and 72 counterfactual steps. All use the existing WR03 training panel deliberately; this is an optimization diagnostic, with no independent held-out or generalization claim. No evaluator rows are used as targets in the audit. Same-minibatch loss changes are descriptive and the observations along one trajectory are correlated.

CPU-only, no external model calls or production training changes. Research-only custody. Workflow runs the state-restoration regression test before fitting and archives all counterfactual receipts.
