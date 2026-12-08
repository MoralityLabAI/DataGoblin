# DG-TPU-MUON-02 Smoke Report (2026-12-08)

- **Verdict:** **`HOLD`** (`HOLD_ALLOCATION_TIMEOUT` — Colab Pro+ account already holds an active `V5E1` TPU assignment; competing `colab new --tpu V5E1 -s dg-tpu-muon-02` timed out after `180.0 s`; `0.00 CU` billed to `dg-tpu-muon-02`; zero retries; existing workload untouched)
- **Repository / Branch / PR:** `MoralityLabAI/DataGoblin` — `research/aleph-2b-muon-tpu-plan-20261207` (PR #310)
- **Pinned Implementation Commit:** `37981491262723d705d490cce34504dcc5e7b86e`
- **Colab CUs Billed to `dg-tpu-muon-02`:** `0.00 CU` (`159.39 CU` before -> `159.39 CU` after)
- **Production Pointer Promoted:** `false`
- **Floodgates Extraction:** `disabled`

---

## 1. Phase A — Zero-CU Preparation (`PASS`)

### Newly Pinned Production Checkpoint & Admitted Corpus Release
Resolved from immutable Hugging Face revisions (not the earlier `400M` experimental fork):
- **Parent `v1` Checkpoint:**
  - Repo & Revision: `AlephFunk/aleph-10b-stage-100m-checkpoints@7c4ad2d8c847a4f786fea2ee010d93bb810a6a96`
  - Directory: `runs/stage_neon3110m_tpu_v5e1/shard_18/group_9903_2423cae8d86f`
  - `manifest_sha256`: `b915991de440a5136d7e8416ad20b754ec8c5d8066c9ab51856dab49ac9e1c2c`
  - `state.pt` SHA-256: `84ee93d42c3747aaafb9b2d39aa0b3dd68540409bd025c0ca1ef8f362dc8ad54`
  - Clocks: `step = 9903`, `absolute_positions = 2,595,456,000` (`128` parameter shards)
  - `recipe_sha256`: `58fd8c2805f04ed918b4547d5a177624f839648c6be98dc749426ba39cd32e87`
  - `tokenizer_sha256`: `9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c`
  - `handoff_sha256`: `6922fc0877bfa6f6c34b2268fea579f4e3e933a1e8c423a04c6a510f272b7532`
- **Admitted Corpus Release (`shard_18` — Same-Stage Continuation):**
  - Repo & Revision: `AlephFunk/aleph-neon-3110m-v1@143f7ed6b9bbdbb3d4040c170c3f02487a478110`
  - Subdir: `shard_18` (`66` files, `1,098.69 MB`)
  - `index_sha256`: `fe03c21663c4e3116da22fde54f9e336045060d82d172fd899e75cd815be15ec` (exact match to parent `identity.index`)
  - `replay_sha256`: `f81bea9ea5b41d121b8d38751c81a9a4fd7844bfbc2a04600b9ef0c727e59153` (exact match to parent `identity.replay`)
  - Stage range: `2,561,901,568 -> 2,662,564,864` (`384` total groups; `128` completed, **`256` remaining groups** — **same-stage continuation**, no `--allow-stage-transition` required).

### Zero-CU Verification Suite
- `ruff check .`: **PASS** (`0` errors)
- `pytest -q training/aleph_next/muon01/test_tpu_adapter_reference.py test_tpu_hybrid.py test_continuation_checkpoint.py test_optimizer_placement.py test_dg_cuda_04.py`: **38/38 PASS**
- `python -m pytest -q tests/unit/test_aleph_continuation10b.py`: **6/6 PASS**
- Full `python -m pytest -q`: **PASS** across all repository tests except the known pre-existing Windows CRLF failure in `tests/unit/test_rlt_gym_pretrained_exit_ingest.py::test_cross_split_leakage_rejected` (kept distinct, untouched).

---

## 2. Phase B — Single TPU `v5e-1` Allocation Attempts (`HOLD`)

### Attempt 1 (`2026-12-08T09:21:21Z`, competing allocation while prior `V5E1` active)
- **Colab CLI:** `colab v0.8.0` (Pro+ account)
- **Pre-Allocation Audit (`2026-12-08T09:21:21Z`):**
  - Current balance: **`159.39 CU`**
  - Live usage rate: **`3.43 CU/hr`** (`2.0 CU` hard cap = `2,099 s` total billed time, `1,979 s` watchdog wall before `120 s` disconnect reserve)
  - Active assignments: **`1`** (`tpu-v5e1-s-euw4b0-15zw54nqmd9ec`, `Hardware: V5E1 | Shape: Standard | Variant: TPU`, left untouched)
- **Outcome:** `colab new --tpu V5E1 -s dg-tpu-muon-02` timed out after `180.0 s`; post-timeout `colab stop` confirmed `Session 'dg-tpu-muon-02' not found.` Balance unchanged (`159.39 CU` -> `159.39 CU`; `0.00 CU` billed).

### Attempt 2 (`2026-12-08T11:50:03Z`, uncontested slot after `shard_18` completion)
- **Updated Production Pins (post-`shard_18` completion at `11:31:26Z`):**
  - Parent `v1`: `AlephFunk/aleph-10b-stage-100m-checkpoints@38f5d6228c84eca4c6c533ad239ac5478b71a42c` -> `runs/stage_neon3110m_tpu_v5e1/shard_18/group_10159_47197f52e40d` (`step = 10159`, `absolute_positions = 2,662,564,864`, `manifest_sha256 = 223ae9b5936016a1b62e2fdba13409598f59e18d52917601ec27d6ac0e68250d`)
  - Next admitted corpus (`shard_19`, registered stage transition `--allow-stage-transition`, `stage_start = 2,662,564,864`): `index_sha256 = 672ccbbee5ed06abc55092cbd2e23ef3c67f1557b6876415d55dfd4611725fcc`, `replay_sha256 = aaa21705f3485880555a41ea6228f7d2a24155a19c98fd5673b78af8c650f3a1`
- **Pre/Post Audit (`2026-12-08T11:50:03Z -> 11:53:10Z`):**
  - Current balance: **`151.96 CU` -> `151.96 CU`** (`0.00 CU` billed)
  - Live usage rate: `0.00 CU/hr`, `Active assignments: 0`, `eligibleTpus: ["V6E1", "V5E1"]`
- **Outcome:** `colab new --tpu V5E1 -s dg-tpu-muon-02` timed out after `180.0 s`. Inspecting `colab.log` confirmed Google Colab backend returned **`HTTP 503 Service Unavailable`** on `POST /tun/m/assign?...&variant=TPU&accelerator=V5E1` across every retry (transient Colab `V5E1` pool exhaustion). Post-timeout cleanup confirmed `Session 'dg-tpu-muon-02' not found.` Did not switch to `V6E1` because `run_tpu_continuation.py` pins single-chip `v5e`.

---

## 3. Phases C & D Status (Gated on Free `V5E1` Slot)

- **Phase B execution (2 groups + `v2` save + fresh-process restore + `compare_tpu_v2.py`):** **UNRUN** (`HOLD_ALLOCATION_TIMEOUT`).
- **Phase C (matched 4-group `muon/zero` vs `adamw` from `group_9903_2423cae8d86f`):** **UNRUN** (gated on Phase B `PASS`).
- **Phase D (durable `v2` upload/restore & remaining CU budget projection):** **UNRUN** — remaining live balance is **`159.39 CU`** (at `3.43 CU/hr`, `~157.39 CU` would remain after a `2.0 CU` smoke; actual realizable pretraining positions must be computed from measured TPU `pos/s` once Phase B/C execute on an uncontested `V5E1` slot).

### Immediate Resume Condition
Once the pre-existing `V5E1` assignment (`tpu-v5e1-s-euw4b0-15zw54nqmd9ec`) completes or is explicitly released by the operator (`Active assignments: 0`), re-run the already-staged 2-CU controller against the latest pinned `shard_18` (or subsequent shard) checkpoint without modifying any code.
