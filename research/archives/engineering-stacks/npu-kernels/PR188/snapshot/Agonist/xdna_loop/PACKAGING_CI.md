# XDNA-LOOP-09: final packaging gate

## Observed compiler evidence

Hosted run [46338043790](https://github.com/MoralityLabAI/DataGoblin/actions/runs/46338043790), head b4d7b25230ae8caba53f3ab90872a0d6029e6b6c, installed both pinned compiler wheels and imported IRON successfully. All four attempts progressed to aiecc edge design.xclbin at stage 48/49, then failed with "tool 'xclbinutil' not found in search paths or PATH." The compiler reported placement, per-core LLVM/Peano compilation, ELF generation, stack/data/bank checks, DMA and instruction lowering, CDO/PDI generation and partition generation before that packaging error. Both session256 attempts reported five core tasks. These are log-derived stage observations; the four compile receipts were failed, not successful artifacts, and no device executed them. All four other repository workflows passed.

| Design | NPU1 | NPU2 |
| --- | --- | --- |
| tile64 | Final packaging dependency missing | Final packaging dependency missing |
| session256 | Final packaging dependency missing | Final packaging dependency missing |

Prior artifact: [failed-run receipts](https://github.com/MoralityLabAI/DataGoblin/actions/runs/46338043790/artifacts/15340349706).

## Repair

The pinned IRON source already vendors the self-contained NPU-minimal XRT-free packager at third_party/hrx-xclbinutil. Build from the exact same upstream commit as the compiler wheel (86ca39d361d3b24bebfd2f699131fabb8fa47fc4). Check the fetched commit, record subtree identity and compiler version, run the upstream CTest suite (including section round-trip and PDI transformation), record packager binary SHA-256, and install it into a job-local PATH as xclbinutil. No XRT package, kernel module, driver installation or NPU execution. No upstream modification or vendored copy in DataGoblin.

The compiler job reruns all four builds. On each successful compile it also invokes the packager's --info parser on the produced container and requires AIE_PARTITION, MEM_TOPOLOGY and EMBEDDED_METADATA section names. This is a container-format smoke check, not independent semantic validation or evidence of hardware compatibility. The compile receipt alone does not cover this extra inspection; consult the workflow summary and xclbin-info.txt as well. The next workflow results and artifact hashes are the authority; this change was not locally built due to network/toolchain constraints.

References: [pinned packager README](https://github.com/Xilinx/mlir-aie/blob/86ca39d361d3b24bebfd2f699131fabb8fa47fc4/third_party/hrx-xclbinutil/README.md), [upstream standalone test workflow](https://github.com/Xilinx/mlir-aie/blob/86ca39d361d3b24bebfd2f699131fabb8fa47fc4/.github/workflows/buildAndTestHrxXclbinutil.yml).

Hardware gate remains: execute the prebuilt, hash-checked pair on a matching real XDNA target with the explicit operator opt-in and independent device trace. Actual timing, numerical parity on silicon and cross-submission residency remain unknown.
