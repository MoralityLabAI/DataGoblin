# Engineering research archive

This archive preserves 31 draft PRs (514 exact file versions) as development records. It documents historical engineering results without installing their code, running their workflows, promoting their findings or changing their research gates.

Each `PR<n>/snapshot/` holds files changed relative to that PR’s own base. Stacked PR snapshots are not standalone checkouts. Use the pinned commits for historical replay. Historical source, CI and configuration files that could be discovered by tooling are stored as text copies. The manifest records each source and archive path, blob and mode.

## Index

### optimizer-pilots

- [PR #310](https://github.com/MoralityLabAI/DataGoblin/pull/310): [DG-MUON-01: bounded TPU optimizer engineering pilot](optimizer-pilots/PR310/) · [source commit](https://github.com/MoralityLabAI/DataGoblin/commit/5dd19b76d00aacfa7fca1d556727a31df906e880)
- [PR #317](https://github.com/MoralityLabAI/DataGoblin/pull/317): [DG-MUON-02A: qualify Prime-RL polynomial schedules on CPU](optimizer-pilots/PR317/) · [source commit](https://github.com/MoralityLabAI/DataGoblin/commit/f05efc0e7bf0eac68bd960c407430329fbdabe20)
- [PR #318](https://github.com/MoralityLabAI/DataGoblin/pull/318): [SAE-MUON-03/03B: move SAE optimizer research to DataGoblin and audit rare-feature recovery](optimizer-pilots/PR318/) · [source commit](https://github.com/MoralityLabAI/DataGoblin/commit/5e8b6563953023e505d5d1b1d96e8e1fc0282e83)
- [PR #334](https://github.com/MoralityLabAI/DataGoblin/pull/334): [DG-ATG-RL-01: CPU spectral and trajectory-width optimizer pilots](optimizer-pilots/PR334/) · [source commit](https://github.com/MoralityLabAI/DataGoblin/commit/b9920527c7a4ec60559d5aa9088520792f326c0b)

### recurrent-policy

- [PR #234](https://github.com/MoralityLabAI/DataGoblin/pull/234): [PLATO-DEV-01: developmental checkpoint geometry atlas](recurrent-policy/PR234/) · [source commit](https://github.com/MoralityLabAI/DataGoblin/commit/1c9b8da4850b4a8e05418626eeb43c7e648f1d23)
- [PR #259](https://github.com/MoralityLabAI/DataGoblin/pull/259): [SE14-JAC-01 + SE14-GYM-01: full-gate Jacobian and frozen-feature memory pilot](recurrent-policy/PR259/) · [source commit](https://github.com/MoralityLabAI/DataGoblin/commit/0258a15945732cec2a4836cc2ecf3fc842e49839)
- [PR #290](https://github.com/MoralityLabAI/DataGoblin/pull/290): [CAD-02–05: recurrent adjoints and budget-matched curriculum selection](recurrent-policy/PR290/) · [source commit](https://github.com/MoralityLabAI/DataGoblin/commit/b3e650e60a64da9fb816fd71569b237a5d568f89)
- [PR #302](https://github.com/MoralityLabAI/DataGoblin/pull/302): [RDA-01: exact research allocation gym and train-only candidate export](recurrent-policy/PR302/) · [source commit](https://github.com/MoralityLabAI/DataGoblin/commit/8c30336c6f2fab531f2c64c73f8250014c6dd3cb)
- [PR #321](https://github.com/MoralityLabAI/DataGoblin/pull/321): [DG-META-01: recurrence research manager pilot and ceiling result](recurrent-policy/PR321/) · [source commit](https://github.com/MoralityLabAI/DataGoblin/commit/957e4c9dff2f87274400fc1ad87b851b98cbccf7)
- [PR #323](https://github.com/MoralityLabAI/DataGoblin/pull/323): [DG-META-02: recurrent architecture gym and RTX 3050 development results](recurrent-policy/PR323/) · [source commit](https://github.com/MoralityLabAI/DataGoblin/commit/2283e635ee17a5d03e9fd42acb8e5efb2273701b)
- [PR #134](https://github.com/MoralityLabAI/DataGoblin/pull/134): [DG-CERTSTOP-01: five-family procedural certificate routing gym](recurrent-policy/PR134/) · [source commit](https://github.com/MoralityLabAI/DataGoblin/commit/2fe4a5959718acb0b233a7821542891bbb8bca63)

### npu-kernels

- [PR #188](https://github.com/MoralityLabAI/DataGoblin/pull/188): [XDNA-LOOP-01–11: compiled recurrent NPU kernels and native HRX dispatch](npu-kernels/PR188/) · [source commit](https://github.com/MoralityLabAI/DataGoblin/commit/133e9945e4156323d15786dd902efd30ca09d311)
- [PR #198](https://github.com/MoralityLabAI/DataGoblin/pull/198): [DG-NPU-01–06: recurrent Q4P16 streaming and exact-verified full projection](npu-kernels/PR198/) · [source commit](https://github.com/MoralityLabAI/DataGoblin/commit/7a5884f155176f2ea8a51c2c046e013ca18fe7a8)
- [PR #207](https://github.com/MoralityLabAI/DataGoblin/pull/207): [XDNA-WIN-01: native Windows HRX MCDM hardware qualification](npu-kernels/PR207/) · [source commit](https://github.com/MoralityLabAI/DataGoblin/commit/3a79d0bbb181258b3d8951744f68ce875df6a503)
- [PR #219](https://github.com/MoralityLabAI/DataGoblin/pull/219): [DG-NPU-WIN-01–04: trained full projection parity and exact SIMD candidate](npu-kernels/PR219/) · [source commit](https://github.com/MoralityLabAI/DataGoblin/commit/e4878298c31c1521dcd5b17afbbfe9bf9ab88a62)
- [PR #243](https://github.com/MoralityLabAI/DataGoblin/pull/243): [Goose GDK: native Windows XDNA HRX qualification console](npu-kernels/PR243/) · [source commit](https://github.com/MoralityLabAI/DataGoblin/commit/29c8ff002db315a9dcafbdb92ce884fbfaf5eb4a)

### native-inference

- [PR #129](https://github.com/MoralityLabAI/DataGoblin/pull/129): [CPU-LOOP-01: native threaded Aleph inference engine](native-inference/PR129/) · [source commit](https://github.com/MoralityLabAI/DataGoblin/commit/7017ba397f8f4ab04581fb4023a23094f35fcb09)
- [PR #153](https://github.com/MoralityLabAI/DataGoblin/pull/153): [CPU-LOOP-04: causal temporal speculative decoding](native-inference/PR153/) · [source commit](https://github.com/MoralityLabAI/DataGoblin/commit/c4be5d6bac554c771e9f9f7667efe981d97d7336)
- [PR #157](https://github.com/MoralityLabAI/DataGoblin/pull/157): [FG-X5 / BPD-INFER-02: parallel frontier drafting and adaptive cost control](native-inference/PR157/) · [source commit](https://github.com/MoralityLabAI/DataGoblin/commit/4bf772c0d3f5b69e6d95a5c9970ce78428e93a4f)
- [PR #163](https://github.com/MoralityLabAI/DataGoblin/pull/163): [BPD-INFER-03: paired shared-depth Rust inference latency qualification](native-inference/PR163/) · [source commit](https://github.com/MoralityLabAI/DataGoblin/commit/060e688af866769e618094778acebe6ca301c608)
- [PR #166](https://github.com/MoralityLabAI/DataGoblin/pull/166): [BPD-INFER-02 / 06B: frozen checkpoint policy transfer and continuation probes](native-inference/PR166/) · [source commit](https://github.com/MoralityLabAI/DataGoblin/commit/ec97f5bd5ab88bf439b72552ec428a6cc05bf1d3)
- [PR #167](https://github.com/MoralityLabAI/DataGoblin/pull/167): [BPD-INFER-04 / FG-X5.6: prefix-utility optimal speculation](native-inference/PR167/) · [source commit](https://github.com/MoralityLabAI/DataGoblin/commit/2b26e093abeb39d794fd97eca73ce40f69f8fd11)
- [PR #169](https://github.com/MoralityLabAI/DataGoblin/pull/169): [FG-X5.7: frontier-conditioned prefix survival reranking](native-inference/PR169/) · [source commit](https://github.com/MoralityLabAI/DataGoblin/commit/6d0c4e218a0b986f88569f174e538d692458dfcd)
- [PR #173](https://github.com/MoralityLabAI/DataGoblin/pull/173): [FG-X5.9: packed candidate scoring for recurrent prefix reranking](native-inference/PR173/) · [source commit](https://github.com/MoralityLabAI/DataGoblin/commit/f5f8e0fc81e77ef555833ed084df7550c759a1dd)
- [PR #175](https://github.com/MoralityLabAI/DataGoblin/pull/175): [FG-X5.10: compact native greedy IDs and recurrent projection](native-inference/PR175/) · [source commit](https://github.com/MoralityLabAI/DataGoblin/commit/31169956a35daef4265cbdff50e50640d3f1d222)
- [PR #177](https://github.com/MoralityLabAI/DataGoblin/pull/177): [FG-X5.11: last-readout prefill for compact native recurrence](native-inference/PR177/) · [source commit](https://github.com/MoralityLabAI/DataGoblin/commit/57d3f8ab59544c6d96d93b87618af7fe922e9db6)
- [PR #179](https://github.com/MoralityLabAI/DataGoblin/pull/179): [FG-X5.12: grouped speculative verification and accepted frontier](native-inference/PR179/) · [source commit](https://github.com/MoralityLabAI/DataGoblin/commit/6f9b39f4b90de88d4e868f39295f5c8b518005ec)
- [PR #182](https://github.com/MoralityLabAI/DataGoblin/pull/182): [FG-X5.13: calibration-only grouped verifier routing](native-inference/PR182/) · [source commit](https://github.com/MoralityLabAI/DataGoblin/commit/7fa62f5fdc0695d50019474a33dde4f57288b47d)
- [PR #185](https://github.com/MoralityLabAI/DataGoblin/pull/185): [FG-X5 integrated host qualification: fused and grouped frontier decoding](native-inference/PR185/) · [source commit](https://github.com/MoralityLabAI/DataGoblin/commit/1ec860032c5f956f064a29f7fa0d6bfe8d52e9e2)
- [PR #191](https://github.com/MoralityLabAI/DataGoblin/pull/191): [FG-X5: portable receipt export and integrity checks](native-inference/PR191/) · [source commit](https://github.com/MoralityLabAI/DataGoblin/commit/53e6e9f8d051e637f0db9a3c8ef41155d6b6dc0e)
- [PR #306](https://github.com/MoralityLabAI/DataGoblin/pull/306): [FG-SELFSPEC-01: Maya compatibility and incremental native benchmark](native-inference/PR306/) · [source commit](https://github.com/MoralityLabAI/DataGoblin/commit/c67589a9e3c490f7ea3c38ae5965bc0238109709)
