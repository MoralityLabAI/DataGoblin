# SE14-GYM-01: native-feature associative memory pilot

Standalone CPU gym, with optional read-only extraction from the pinned SE13 Aleph checkpoint. It trains five small adapters for 200 AdamW steps each and evaluates six arms (the hybrid shares the state-gate fit), with public deterministic synthetic feature banks or a private extracted bank. All results here are synthetic until the native run has its own receipt. No backbone training, model downloads, or real authorization.

The task is teacher-valued associative recall: each write includes a one-hot value for the current key, the oracle records last-write-wins labels, and query keys use earlier or later pass features. The bank shape is [16 roots,4 core passes,64 keys,width]; eight fit roots and eight confirmation roots. The public synthetic bank is not a blind prospective holdout. Training uses 12 writes/episode, batch four, 200 AdamW steps per fitted arm, same episode sampling and matched rank-64 initialization. The 128-rank equal-byte control has more trainable parameters, explicitly counted. Evaluation uses 12 initial durable writes and repeated plastic writes/overwrites up to 8,192; recent counts include repeated query IDs. Hybrid uses exact-ID cache routing, which is an oracle-valued structural advantage; it does not establish learned retrieval. The packed 4,096-byte cache includes record IDs, INT8 keys/values, float32 scales and 32-byte receipt digest. Python overhead and external verification logs are outside that persistent payload count. Optional --membrane exercises ResearchMembrane with synthetic oracle-verified payload receipts; no general security claim. The local authoring run used the exact payload oracle without the membrane.

At each horizon the runner samples the complete fixed-input aligned state Jacobian on eight confirmation writes (unit keys, alpha=1); this is neither a trajectory upper bound nor a complete asym-arm Jacobian. The regularizer penalizes a conservative read-block bound. Its results matched the ordinary state gate in the authoring run; no gain is established. Pass-3 margin and pass-2 agreement are calibrated on fit roots using pass-4 and oracle labels, then evaluated on confirmation roots. This empirical controller uses already-computed pass-4 memory and features; no actual native compute has been skipped. It is not the proposed learned halt head or a proof of future native answers. Use the separate exact Jacobian/segment precursor and KC-GYM for mathematically checked controls.

## Executed authoring run

CPU-only local Linux, two configured Torch threads, width 2048, 200 steps per fit. 13.88 seconds process wall, 21.23 seconds user+system CPU, 434,904 KiB peak RSS (424.7 MiB). No checkpoint loaded. All states finite at every checked update.

| Arm | Packed persistent bytes | Old facts /96 | Recent queries /64 | Accepted empirical exits /512 | Incorrect exit labels |
|---|---:|---:|---:|---:|---:|
| input_only | 4096 | 11 | 63 | 12 | 0 |
| state_gate | 4096 | 10 | 63 | 37 | 1 |
| hybrid | 8192 | 96 | 63 | 132 | 0 |
| regularized | 4096 | 10 | 63 | 37 | 1 |
| asym_stress | 4096 | 10 | 63 | 10 | 0 |
| equal_byte | 8192 | 47 | 63 | 27 | 0 |

All 192 genuine synthetic cache records accepted and 192 corrupted values rejected before mutation. This is not a test of general membrane tamper resistance. The receipt records the local full result hash; only summary metrics are committed. Numerical replication across CPU libraries may differ; do not require identical floating weights across versions.

## Run

From repository root, with the existing CPU PyTorch and installed DataGoblin:
```sh
python experiments/stable_erase_native/se14/gym.py --smoke --out /tmp/se14-smoke.json
python experiments/stable_erase_native/se14/gym.py --synthetic-width 2048 --out /tmp/se14-synthetic.json
python experiments/stable_erase_native/se14/gym.py --smoke --membrane --out /tmp/se14-membrane.json
```

Native extraction requires the original SE13 100M-token Aleph checkpoint SHA-256, the original four independent parity rows (tokenizers_ids, native_top1_id), and a private roots JSON object containing a roots list of 16 records {"split":"fit" or "confirmation","token_ids":[64 integers]}. Fit rows first, then confirmation rows, first tokens distinct. Freeze roots and configuration before confirmation. Extract all 64 token positions from core passes 1–4, before coda; 64-token sequence context is distinct from memory-update horizon. The existing streaming adapter is read-only; it also executes the coda in its current implementation, so charge that time. The extractor checks checkpoint hashes before and after, top-1 parity, root format, finite values and feature hash. The feature receipt is provenance metadata, not cryptographic attestation of external execution. Private root files and activations must stay local.

```sh
python experiments/stable_erase_native/se14/extract_native.py --checkpoint "$ALEPH" --roots "$ROOTS" --parity-checks "$PARITY" --features "$PRIVATE/features.npz" --receipt "$PRIVATE/features.json"
python experiments/stable_erase_native/se14/gym.py --features "$PRIVATE/features.npz" --feature-receipt "$PRIVATE/features.json" --membrane --out "$PRIVATE/se14-native.json"
```

Run extraction and fitting as separate processes under an external 1.5 GiB RSS limit; the scripts do not enforce a hard OS memory cap. If the cap, checkpoint or custody qualification fails, report blocked status. Actual native extraction, actual DG-MEM adapter loading, CausalSwitches integration, full gate-dependent native JVP/VJP, BPD routing, trained halt head, actual early-exit timing, and blinded confirmation remain separate local stages. See HANDOFF_GYM.md.