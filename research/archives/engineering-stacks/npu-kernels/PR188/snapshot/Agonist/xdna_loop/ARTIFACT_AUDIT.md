# XDNA-LOOP-10: compiled artifact audit and compact target

## Evidence from hosted run 46344151850

All five workflows passed at commit `2377487136e1928dff55945748507bbffe0a3905`. The standalone upstream packager passed both CTest tests. All four compiler attempts returned successful receipts and the required XCLBIN sections were present. Downloaded archive artifact 15343228403 matches the GitHub-published SHA-256 `6cebe7af7c69daf12d8177a3bab61bf2edf5b797ed2a967940ee78c06b899631` (292,713 bytes). All twelve primary artifact hashes were independently recomputed from the ZIP and matched their receipts. ZIP CRC, XCLBIN magic, instruction alignment, partition width, physical IR target, ELF count, ELF magic and core coordinate correspondence passed.

| Target | Design | Partition cols | Used tile cols in physical IR | Cores | MLIR bytes | XCLBIN bytes | Instruction bytes |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| npu1 | tile64 | 4 | 0 | 1 | 2290 | 10319 | 420 |
| npu1 | session256 | 4 | 0,1 | 5 | 8497 | 25359 | 420 |
| npu2 | tile64 | 8 | 0 | 1 | 2290 | 9726 | 420 |
| npu2 | session256 | 8 | 0,1 | 5 | 8497 | 29503 | 420 |

Both single-core builds placed the core at (0,2). Both distributed builds placed the coordinator at (0,2) and four shards at (1,2), (1,3), (1,4), (1,5), as checked against the actual physical IR and generated core ELF paths. The used-column observation is not a guarantee of smaller partition routability.

The archive audit rejected seven deliberate mutations: changed instruction bytes, wrong partition width, bad ELF magic, missing core ELF, wrong physical target, absent reported section, and wrong expected build set. This is independent offline structure and hash verification, not semantic validation of instructions or physical-device execution. The archive SHA is externally grounded in GitHub metadata; directory auditing alone checks internal consistency.

[Original workflow](https://github.com/MoralityLabAI/DataGoblin/actions/runs/46344151850) | [Artifact archive](https://github.com/MoralityLabAI/DataGoblin/actions/runs/46344151850/artifacts/15343228403) (retention through 2026-12-14).

## New gate

The original NPU2 binaries request eight partition columns despite physical tile placement within two columns. The new target `npu2_4col` uses the pinned IRON `NPU2Col4` descriptor. Both graphs will be compiled for this target in addition to the existing four builds. The workflow must pass all six builds and the structural audit. The pinned [device implementation](https://github.com/Xilinx/mlir-aie/blob/86ca39d361d3b24bebfd2f699131fabb8fa47fc4/python/iron/device/device.py) explicitly distinguishes device name from architecture. The hardware gate remains exact target-name matching; no implicit cross-target substitution. New four-column builds are pending and require actual compiler receipts.

```sh
python audit_compile.py xdna-compile-receipts.zip --targets npu1 npu2 \
  --sha256 6cebe7af7c69daf12d8177a3bab61bf2edf5b797ed2a967940ee78c06b899631
```

Use the original compiled commit when running the archived artifacts; the source-hash gate includes bringup.py, so this new revision requires new compile receipts. Preserve the ZIP outside the repository. Real NPU parity, power, performance and persistent cross-request weights remain unmeasured. This is a synthetic integer recurrence, not an integrated LLM.

