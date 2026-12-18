# XDNA-LOOP-08: hosted compile-only qualification

The hosted workflow `.github/workflows/xdna-compile.yml` attempts both tile64 and session256 on explicit NPU1 and NPU2 targets. It runs on ordinary Ubuntu 24.04 x86-64 with Python 3.12 and no accelerator dispatch, without installing an NPU driver. The compile-only runner configures the compiler paths directly; upstream env_setup.sh also performs XRT device detection, so that script is inappropriate for this gate.

## Compiler provenance

- IRON/MLIR-AIE v1.4.5, upstream commit `86ca39d361d3b24bebfd2f699131fabb8fa47fc4`; Linux CPython 3.12 wheel SHA-256 `db95882eac71a3990d51bae15fa11e07eb8bf8548ed3438ec30975f4c1a2392b`.
- Peano pin from that release's [peano-requirements.txt](https://github.com/Xilinx/mlir-aie/blob/v1.4.5/utils/peano-requirements.txt): 22.0.0.2026102001+4f5df13d; Linux x86-64 wheel SHA-256 `63c988f06bd7359737f881443b5166ade847efd1e5d27d57d8481ee406e62d41`.
- Both wheel hashes come from the respective GitHub release asset metadata; verify before installation. Host packages and transitive Python dependencies are not fully hash-locked; preserve the pip freeze and host receipt.

Each compile is capped at 240 seconds plus process termination grace; the job is capped at 25 minutes. Each target/design has its own receipt and log. A nonzero exit or a receipt left started is not a pass. All four attempts are made when setup succeeds. Artifacts are retained for 14 days. The job never calls bringup.py run, and its success cannot establish hardware execution, numerical parity on silicon, persistent weights or performance. Review lowered MLIR and partition manifest when available before device bring-up. No secrets or write-token permissions.

## Existing CI repair

The previous commit's main CI completed pytest (699 passed, 14 skipped) but reported E501 in bringup.py and SIM117 in test_bringup.py. Fix both without changing the qualification semantics. The prior XDNA-specific workflow passed. Current hosted compile and lint results must be read from the new run; local compiler install remains blocked by lack of network access.

Upstream documentation: [v1.4.5 installation](https://xilinx.github.io/mlir-aie/1.4.5/getting-started/), [compilation stages](https://xilinx.github.io/mlir-aie/1.4.5/programming_guide/compilation_stages/).
